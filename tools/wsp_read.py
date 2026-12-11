"""Read the fight policy the way weight-space programming asks a model to read it.

Two things have to be in front of a reader at the same time or the technique is just statistics:

1. BEHAVIOUR -- for each board, what the shipped policy chose, what the solver's best candidate
   would have earned, and the gap classified (wrong spell / wrong target / wrong move / fallback).
   Without this there is no failure mode to localise.
2. WEIGHTS WITH MEANING -- `enc1` is [49, 96] and its 49 rows *are* the observation channels
   (same_team, alive, hp_ratio, ap_ratio, mp_ratio, dist, initiative, power, 5 resists, then 4 spell
   slots x [ap, rmin, rmax, log dmg, log heal, element, ally, log dmg/ap, log heal/ap]); `glob` is
   [9, 96] (allies, enemies, round, our hp, their hp, our dist, their dist, our ap, their ap); and
   `t_bias` is a [4 spells, 5 actors] target prior -- 20 numbers that are directly interpretable as
   "which body this spell aims at". Row influence and the bias table are what a reader edits.

Run:  python tools/wsp_read.py [--rows 384] [--checkpoint path] [--json out.json]

Board source is derived from the checkpoint, never assumed. A feat-49
checkpoint (the shipped selfplay policy) takes the plan_benchmark board
path above, bit-identical to before. A wider checkpoint (feat 81/99/...,
e.g. a cra/foggernaut warmstart whose top-level ``feat_dim``/``global_dim``
are 81/13 and whose ``data`` names ``enc_<cls>_default.npz``) cannot read
a selfplay board: `enc1` is [81, 96] while `board_encounter` defaults to
the legacy 49-wide layout, and the forward died in the enc1 matmul. Those
checkpoints take the encounter-pack path instead: resolve the pack named
by the checkpoint's ``data`` basename under
``dofus-network/kaggle/encounter_training/dataset/`` (override with
``--pack-dir`` or ``$WSP_ENCOUNTER_PACK_DIR``), load it the way
``combat.encounter.train.load_encounters`` loads training packs, and per
sampled row (seed 7, same sampling semantics) run the production bundle
(`LivePolicy._bundle`: `initial_state` + `observe` at acting team 0 +
``model.forward``) on that pack row's tables/spec with actor 0's AP/MP.
There is no solver teacher on a pack row, so encounter episodes carry
policy decisions + value only (``best_damage``/``best_kills`` are null,
``n_candidates`` 0) -- no gap class is invented. The JSON summary always
carries ``board_source`` plus flat ``feat_dim``/``global_dim``.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import random
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
BRAIN = REPO / "dofus-network"
os.environ.setdefault("DOFUS_FIGHT_BACKEND", "numpy")
if str(BRAIN) not in sys.path:
    sys.path.insert(0, str(BRAIN))

import numpy as np  # noqa: E402

BASE_CHANNELS = ["same_team", "alive", "hp_ratio", "ap_ratio", "mp_ratio", "dist",
                 "initiative", "power", "res0", "res1", "res2", "res3", "res4"]
SPELL_CHANNELS = ["ap", "range_min", "range_max", "log_damage", "log_heal", "element",
                  "is_ally", "log_dmg_per_ap", "log_heal_per_ap"]
GLOBAL_CHANNELS = ["allies_alive", "enemies_alive", "round", "our_hp", "their_hp",
                   "our_dist", "their_dist", "our_ap", "their_ap"]


def channel_labels(n_spells):
    labels = list(BASE_CHANNELS)
    for slot in range(n_spells):
        labels += ["spell%d.%s" % (slot, name) for name in SPELL_CHANNELS]
    return labels


# -- board source: selfplay (feat 49) vs encounter pack (feat != 49) -----------
# Shared by wsp_footprint/wsp_detector (they import these helpers); wsp_read
# is the home because its board pipeline is the one they mirror.

SELFPLAY_FEAT_DIM = 49
SELFPLAY_GLOBAL_DIM = 9
ENCOUNTER_PACK_REL = pathlib.Path("kaggle") / "encounter_training" / "dataset"
ENCOUNTER_PACK_DIR_ENV = ("WSP_ENCOUNTER_PACK_DIR", "DOFUS_ENCOUNTER_PACK_DIR")


def _pair_width(pair):
    try:
        return int(np.asarray(pair[0]).shape[0])
    except Exception:  # noqa: BLE001 - a malformed leaf is not a width
        return None


def checkpoint_obs_dims(payload=None, params=None):
    """(feat_dim, global_dim) a checkpoint's forward reads, or (None, None).

    The param tree is ground truth (`enc1`/`glob` row counts are what the
    matmul checks); the payload's top-level ``feat_dim``/``global_dim``
    stamps are the fallback for a payload read without its params.
    """
    feat = glob = None
    if params is None and isinstance(payload, dict):
        params = payload.get("params")
    if isinstance(params, dict):
        feat = _pair_width(params.get("enc1"))
        glob = _pair_width(params.get("glob"))
    if (feat is None or glob is None) and isinstance(payload, dict):
        if feat is None and payload.get("feat_dim") is not None:
            feat = int(payload["feat_dim"])
        if glob is None and payload.get("global_dim") is not None:
            glob = int(payload["global_dim"])
    return feat, glob


def resolve_encounter_pack(data=None, pack_dir=None, checkpoint=None):
    """Pack file named by a checkpoint's ``data`` basename, or None.

    Search order: explicit ``pack_dir`` argument, then
    ``$WSP_ENCOUNTER_PACK_DIR``/``$DOFUS_ENCOUNTER_PACK_DIR``, then the
    dataset dir under this checkout's dofus-network, the absolute ``data``
    path itself, then that dataset dir under every ancestor of this
    checkout / the checkpoint (a linked worktree whose packs are
    gitignored resolves through the main checkout, the same ancestor walk
    the footprint test uses for its checkpoint fixture).
    """
    basename = pathlib.Path(str(data)).name if data else ""
    explicit = pack_dir
    if not explicit:
        for name in ENCOUNTER_PACK_DIR_ENV:
            if os.environ.get(name):
                explicit = os.environ[name]
                break
    candidates = []
    if explicit:
        path = pathlib.Path(str(explicit)).expanduser()
        if path.is_file():
            return path.resolve()
        if basename:
            candidates.append(path / basename)
    if basename:
        candidates.append(BRAIN / ENCOUNTER_PACK_REL / basename)
        if pathlib.Path(str(data)).is_absolute():
            candidates.append(pathlib.Path(str(data)))
        roots = []
        for base in (BRAIN, REPO, pathlib.Path(checkpoint).resolve()
                     if checkpoint else None, pathlib.Path(__file__).resolve()):
            if base is None:
                continue
            for ancestor in base.parents:
                if ancestor not in roots:
                    roots.append(ancestor)
        for ancestor in roots:
            candidates.append(ancestor / "dofus-network" / ENCOUNTER_PACK_REL
                              / basename)
            candidates.append(ancestor / ENCOUNTER_PACK_REL / basename)
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return candidate.resolve()
    return None


def board_source_info(payload=None, params=None, pack_dir=None, checkpoint=None):
    """Which board source a checkpoint needs, derived from its own config.

    feat 49 -> ``selfplay`` (plan_benchmark boards, unchanged). Any other
    declared feat width (81 mech+summon, 99 boss+mech+summon, ...) ->
    ``encounter_pack``, with the pack resolved from the payload's ``data``
    basename. With no declared width at all, a non-legacy global width or
    an ``enc_*.npz`` data basename is the encounter signal.
    """
    feat, glob = checkpoint_obs_dims(payload, params)
    data = payload.get("data") if isinstance(payload, dict) else None
    basename = pathlib.Path(str(data)).name if data else ""
    if feat is not None:
        encounter = feat != SELFPLAY_FEAT_DIM
    elif glob is not None and glob != SELFPLAY_GLOBAL_DIM:
        encounter = True
    else:
        encounter = basename.startswith("enc_")
    pack = (resolve_encounter_pack(data, pack_dir=pack_dir,
                                   checkpoint=checkpoint)
            if encounter else None)
    return {
        "source": "encounter_pack" if encounter else "selfplay",
        "feat_dim": feat,
        "global_dim": glob,
        "data": str(data) if data is not None else None,
        "pack": str(pack) if pack else None,
        "pack_basename": basename or None,
    }


def load_encounter_pack(pack_path):
    """(tables, spec) for a pack, via the production training loader."""
    from combat.encounter.train import load_encounters
    return load_encounters(pathlib.Path(pack_path))


def encounter_row(tables, spec, row):
    """One pack row as batch-1 tables/spec (the train.py row shape)."""
    row = int(row)
    return ({k: v[row:row + 1] for k, v in tables.items()},
            {k: v[row:row + 1] for k, v in spec.items()})


def encounter_actor_resources(spec_row):
    """Actor 0's full AP/MP from a batch-1 pack spec row (its turn budget)."""
    return (float(max(0.0, float(np.asarray(spec_row["ap_max"])[0, 0]))),
            float(max(0.0, float(np.asarray(spec_row["mp_max"])[0, 0]))))


def behaviour(report_rows, params, cfg, policy, pb, solver, data, cells, seed, rows):
    """Ask the shipped decision path what it would play, and what it cost."""
    from combat.plan_value import board_encounter  # noqa: F401

    rng = random.Random(seed)
    sample = rng.sample(range(int(data["hp"].shape[0])), min(rows, int(data["hp"].shape[0])))
    from combat.live_policy import LivePolicy  # noqa: F401
    for row in sample:
        board = pb.make_board(data, row, cells, rng)
        if board is None:
            continue
        candidates = solver.plan_candidates(board, 8)
        if len(candidates) < 2:
            continue
        best = max(candidates, key=lambda plan: plan.score)
        # The policy's own choice, through the same bundle the live server runs.
        try:
            slots, player_rows = policy._bind_slots(board)
            targets = policy._bind_targets(board)
            plan = policy._current_plan(board)
            tables, spec = board_encounter(
                board, plan, cfg, first_team=0, player_rows=player_rows, as_jax=False)
            logits, masks = policy._bundle(policy.params, spec, tables,
                                           float(max(0, board.my_ap)), float(max(0, board.my_mp)),
                                           int(board.round or 0))
            move, spell_slot, target_slot, probability, value = policy._choose(logits, masks)
        except Exception as exc:  # noqa: BLE001 - localise, do not hide
            report_rows.append({"row": int(row), "error": "%s: %s" % (type(exc).__name__, exc)})
            continue
        report_rows.append({
            "row": int(row),
            "move": int(move), "spell_slot": int(spell_slot), "target_slot": int(target_slot),
            "probability": round(float(probability), 4), "value": round(float(value), 4),
            "best_damage": round(float(best.expected_damage), 1),
            "best_kills": int(len(best.kills)),
            "n_candidates": len(candidates),
            # Same indexing the shipped selector uses: batch 0, actor 0 (the player).
            "target_logits": [round(float(x), 3)
                              for x in np.asarray(logits["target"])[0, 0, spell_slot]],
            "spell_logits": [round(float(x), 3) for x in np.asarray(logits["spell"])[0, 0]],
            "move_logits": [round(float(x), 3) for x in np.asarray(logits["move"])[0, 0]],
        })
    return report_rows


def encounter_behaviour(report_rows, policy, tables, spec, seed, rows):
    """Pack-row decisions: the production bundle per row, no solver teacher.

    Sampling mirrors `behaviour` (Random(seed).sample without replacement);
    per row the bundle sees actor 0 at its pack AP/MP, round 0. Episodes
    carry the same decision/logit keys as the selfplay path; the solver
    fields are null/0 because a pack row has no beam teacher to gap
    against, and the value head value is the win proxy that survives.
    """
    rng = random.Random(seed)
    total = int(np.asarray(spec["hp"]).shape[0])
    sample = rng.sample(range(total), min(int(rows), total))
    first_teams = (np.asarray(spec["first_team"]) if "first_team" in spec
                   else None)
    for row in sample:
        tables_row, spec_row = encounter_row(tables, spec, row)
        ap, mp = encounter_actor_resources(spec_row)
        try:
            logits, masks = policy._bundle(policy.params, spec_row, tables_row,
                                           ap, mp, 0)
            move, spell_slot, target_slot, probability, value = policy._choose(
                logits, masks)
        except Exception as exc:  # noqa: BLE001 - localise, do not hide
            report_rows.append({"row": int(row), "error": "%s: %s"
                                % (type(exc).__name__, exc)})
            continue
        report_rows.append({
            "row": int(row),
            "source": "encounter_pack",
            "first_team": (int(first_teams[row]) if first_teams is not None
                           else None),
            "move": int(move), "spell_slot": int(spell_slot),
            "target_slot": int(target_slot),
            "probability": round(float(probability), 4),
            "value": round(float(value), 4),
            "best_damage": None,
            "best_kills": None,
            "n_candidates": 0,
            "target_logits": [round(float(x), 3)
                              for x in np.asarray(logits["target"])[0, 0, spell_slot]],
            "spell_logits": [round(float(x), 3)
                             for x in np.asarray(logits["spell"])[0, 0]],
            "move_logits": [round(float(x), 3)
                            for x in np.asarray(logits["move"])[0, 0]],
        })
    return report_rows


def weight_reading(params, n_spells, n_actors):
    """Per-channel influence and the semantic tables a reader would edit."""
    out = {}
    enc1 = np.asarray(params["enc1"][0], dtype=np.float64)
    labels = channel_labels(n_spells)
    if enc1.shape[0] > len(labels):  # wide encounter layout: name the rest by index
        labels += ["feat%d" % i for i in range(len(labels), enc1.shape[0])]
    labels = labels[:enc1.shape[0]]
    influence = [round(float(np.sqrt((enc1[index] ** 2).mean())), 4) for index in range(len(labels))]
    pairs = sorted(zip(labels, influence), key=lambda item: -item[1])
    out["enc1_row_rms"] = dict(zip(labels, influence))
    out["enc1_top10_channels"] = pairs[:10]
    out["enc1_bottom10_channels"] = pairs[-10:]
    glob = np.asarray(params["glob"][0], dtype=np.float64)
    glob_labels = list(GLOBAL_CHANNELS) + [
        "global%d" % i for i in range(len(GLOBAL_CHANNELS), glob.shape[0])]
    out["glob_row_rms"] = {glob_labels[i]: round(float(np.sqrt((glob[i] ** 2).mean())), 4)
                           for i in range(glob.shape[0])}
    t_bias = np.asarray(params["t_bias"], dtype=np.float64)
    out["t_bias_shape"] = list(t_bias.shape)
    out["t_bias"] = [[round(float(v), 3) for v in row] for row in t_bias]
    out["t_bias_row_spread"] = [round(float(row.max() - row.min()), 3) for row in t_bias]
    out["t_bias_flat"] = bool(np.allclose(t_bias, 0.0))
    for name in ("move", "spell", "t_q", "t_k", "value1", "value2"):
        leaf = params[name]
        weight = np.asarray(leaf[0], dtype=np.float64)
        bias = np.asarray(leaf[1], dtype=np.float64)
        out["head_%s_shape" % name] = [list(weight.shape), list(bias.shape)]
        out["head_%s_bias" % name] = [round(float(v), 4) for v in bias.reshape(-1)][:12]
    return out


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--rows", type=int, default=384)
    args.add_argument("--seed", type=int, default=7)
    args.add_argument("--checkpoint", default=str(BRAIN / "models" / "encounter_selfplay.pkl"))
    args.add_argument("--pack-dir", default=None,
                      help="encounter pack dir/file for a wide (feat != 49) checkpoint; "
                           "default: dataset dir named by the checkpoint's data basename")
    args.add_argument("--json", default=None)
    args = args.parse_args(argv)

    from combat import plan_benchmark as pb
    from combat.battle_solver import BattleSolver
    from combat.encounter.backend import BACKEND
    from combat.encounter.checkpoint import config_from_payload
    from combat.live_policy import LivePolicy

    payload = pickle.loads(pathlib.Path(args.checkpoint).read_bytes())
    cfg = config_from_payload(payload)
    policy = LivePolicy(checkpoint=pathlib.Path(args.checkpoint), beam_width=16, max_actions=3)
    source = board_source_info(payload, params=policy.params,
                               pack_dir=args.pack_dir, checkpoint=args.checkpoint)

    rows = []
    if source["source"] == "encounter_pack":
        if not source["pack"]:
            print(json.dumps({
                "error": "encounter pack not found for checkpoint data %r"
                         % (source["data"],),
                "board_source": source, "checkpoint": str(args.checkpoint),
                "hint": "pass --pack-dir <dataset dir> or set "
                        "$WSP_ENCOUNTER_PACK_DIR"}, indent=1), file=sys.stderr)
            return 2
        tables, spec = load_encounter_pack(source["pack"])
        encounter_behaviour(rows, policy, tables, spec, args.seed, args.rows)
    else:
        data = np.load(str(pb.DEFAULT_DATA))
        cells = pb.load_map(pathlib.Path(pb.DEFAULT_MAP))
        solver = BattleSolver(beam_width=16, max_actions=3)
        behaviour(rows, policy.params, cfg, policy, pb, solver, data, cells,
                  args.seed, args.rows)
    errors = [r for r in rows if "error" in r]
    chosen = [r for r in rows if "error" not in r]
    summary = {
        "backend": BACKEND,
        "board_source": source,
        "feat_dim": source["feat_dim"],
        "global_dim": source["global_dim"],
        "boards_attempted": len(rows),
        "policy_decisions": len(chosen),
        "binding_errors": len(errors),
        "first_error": (errors[0]["error"] if errors else None),
        "probability_mean": round(float(np.mean([r["probability"] for r in chosen])), 4) if chosen else None,
        "probability_at_max": sum(1 for r in chosen if r["probability"] > 0.999) if chosen else None,
        "value_at_extreme": sum(1 for r in chosen if abs(r["value"]) > 0.999) if chosen else None,
        "spell_slot_counts": {str(slot): sum(1 for r in chosen if r["spell_slot"] == slot)
                              for slot in range(cfg.spells)},
        "target_slot_counts": {str(slot): sum(1 for r in chosen if r["target_slot"] == slot)
                              for slot in range(cfg.enemies + 1)},
        "move_counts": {str(move): sum(1 for r in chosen if r["move"] == move) for move in (0, 1, 2)},
    }
    reading = weight_reading(policy.params, cfg.spells, cfg.enemies + 1)
    document = {"summary": summary, "weights": reading, "episodes": chosen[:6]}
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(document, indent=1), encoding="utf-8")
    print(json.dumps({"summary": summary, "weights": reading}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
