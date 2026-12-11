"""Footprint of a candidate weight edit, board by board -- no rollouts, no solver.

Port of the jpacifico `wsp footprint` idea (see
`/home/sao/kaggle-out/wsp-best-adapter/REPORT.md`, footprint-KL gap 1) to the
local suite: before an arm earns the expensive paired-duel run in
`wsp_fight.py`, show *where* it changes predictions -- per board, per head --
between the base checkpoint and the edited arm. This is cheap screening:
two production forwards per board, no generation, no duel, no solver.

Boards and bundles are the ones `wsp_read.py` already uses by default:
`combat.plan_benchmark` rows (`pb.DEFAULT_DATA`/`pb.DEFAULT_MAP`, seed 7,
sampled without replacement), `LivePolicy._bind_slots`/`_bind_targets`/
`_current_plan`, `board_encounter(..., as_jax=False)`, and
`LivePolicy._bundle(params, ...)` at actor 0. `wsp_read.behaviour` also loads
a `BattleSolver` per board, but it emits no solver-gap class (only best-plan
damage/kills), so footprint deliberately does not rebuild or call a solver:
there is no solver-gap column, by design, not by omission.

Board source follows the checkpoint (`wsp_read.board_source_info`): feat 49
keeps that selfplay path bit-identical; a wider checkpoint (feat 81/99)
samples rows (seed 7) from the encounter pack its ``data`` names, loaded
via `train.load_encounters`, and bundles each pack row's tables/spec at
actor 0 (its pack AP/MP) -- the legacy `board_encounter` default would
emit feat-49 obs and die in the wide `enc1` matmul. Encounter pick labels
are generic (`spell<slot>`/`target<slot>`: a pack row has no bound slot
names). The JSON config/summary carries ``board_source`` + feat/global
dims; `--pack-dir` overrides pack resolution.

Masks are the production `action_masks` returned by `_bundle`. They do not
depend on the weights, so base and edited masks are identical by
construction on a board (counted and reported as a sanity field); a head
with <=1 legal action is mask-forced -- no weight edit can move its pick.

Per board, all distributions are masked softmaxes (masked-out actions are
excluded from the support entirely -- editing a masked logit moves nothing):

* `spell` -- over `cfg.spells + 1` slots (last is pass), masked argmax pick.
* `move` -- over the move slots, masked argmax pick.
* `target` -- over actors, conditioned on the *base* spell pick, exactly as
  `model.factor_logp` conditions on the sampled spell and as
  `wsp_program.edit_target_bias` reads the board's chosen spell row. When
  the base pick is pass there is no target choice: KL 0, no flip, reported
  as not applicable rather than as a silent zero on a real distribution.
* `value` is a tanh scalar, not a distribution, so it carries no KL; the
  edited-minus-base delta is reported per board as an extra column and kept
  out of the KL total (`move + spell + target` over applicable heads).

KL is `KL(base || edited)` in nats over the legal support.

Arms use the representations the local suite already produces:

* `--arm ARM.pkl` -- a full checkpoint payload pickle, the exact file
  `wsp_program.py edit` writes (`payload["params"]` replaced head-for-head,
  plus `weight_space_program`/`wsp_source` stamps) and the file
  `wsp_fight.py --checkpoint` loads. Loaded with
  `combat.encounter.checkpoint.load_params_config`, the same loader
  `LivePolicy` uses; config and every leaf shape must match the base.
  A `wsp_fight.py` random-sign control arm is just such a file: its KL is
  a control distribution to report alongside a real edit, not a threshold
  the edit must beat, so footprint makes no pass/fail claim about it.
* `--edits` -- a leaf-diff spec applied to the base param tree without
  writing an arm file first. Each value is a JSON file path or an inline
  JSON list/object, repeatable. Entries look like
  `{"leaf": "spell.bias", "index": [2], "delta": 8.0}` or
  `{"leaf": "t_bias", "index": [1, 3], "value": -4.0}`: `leaf` is a dotted
  path into `params` (tuple pairs may be addressed `.0`/`.1` or
  `.weight`/`.bias`; `blocks.0.qkv.bias` works), `index` is optional
  (omitted = whole leaf), and exactly one of `delta`/`value` is required.
* Neither flag -- the arm *is* the base (identity / zero-law control).

    python tools/wsp_footprint.py --checkpoint BASE.pkl --arm ARM.pkl --boards 16 --json out.json
    python tools/wsp_footprint.py --checkpoint BASE.pkl --edits edits.json --boards 16
    python tools/wsp_footprint.py --boards 8   # identity: every KL 0, every flip False

Exit 0 on a completed sweep; the summary JSON is printed either way.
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
_TOOLS = str(pathlib.Path(__file__).resolve().parent)
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import numpy as np  # noqa: E402

CHECKPOINT = BRAIN / "models" / "encounter_selfplay.pkl"

# 3-move labels are the `_move_dest`/`env.step` order wsp_fight documents
# (0 approach, 1 hold, 2 retreat). The 5-move names are wsp_program's
# MOVE_INTENT_NAMES, quoted here so importing wsp_program (a script, not a
# package) is not needed to label a pick.
MOVE3_LABELS = ("approach", "hold", "retreat")
MOVE5_LABELS = ("close_to_optimal_range", "step_to_break_los",
                "lateral_flank_los", "hold", "kite_max_mp")


# -- masked distributions -----------------------------------------------------

def _legal(logits, mask):
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if logits.shape != mask.shape:
        raise ValueError("logits/mask shape mismatch: %s vs %s"
                         % (logits.shape, mask.shape))
    return logits, mask


def masked_softmax(logits, mask):
    """Softmax over the legal support only; masked entries get exactly 0."""
    logits, mask = _legal(logits, mask)
    out = np.zeros_like(logits)
    if not mask.any():
        return out
    z = logits[mask]
    z = z - z.max()
    e = np.exp(z)
    out[mask] = e / e.sum()
    return out


def _masked_log_softmax(logits, mask):
    logits, mask = _legal(logits, mask)
    out = np.full_like(logits, -np.inf)
    if not mask.any():
        return out
    z = logits[mask]
    z = z - z.max()
    out[mask] = z - np.log(np.exp(z).sum())
    return out


def kl_masked(base_logits, edited_logits, mask):
    """KL(base || edited) in nats over the legal support (both masked)."""
    _, mask = _legal(base_logits, mask)
    if not mask.any():
        return 0.0
    log_p = _masked_log_softmax(base_logits, mask)
    log_q = _masked_log_softmax(edited_logits, mask)
    p = np.exp(log_p[mask])
    kl = float(np.sum(p * (log_p[mask] - log_q[mask])))
    return max(kl, 0.0) if kl > -1e-9 else kl


def masked_argmax(logits, mask):
    """First legal argmax (production tie-break), or -1 when nothing is legal."""
    logits, mask = _legal(logits, mask)
    if not mask.any():
        return -1
    return int(np.argmax(np.where(mask, logits, -np.inf)))


def head_footprint(base_logits, edited_logits, mask):
    """One head on one board: KL(base||edited), picks, flip, legal count."""
    _, mask = _legal(base_logits, mask)
    legal = int(mask.sum())
    base_pick = masked_argmax(base_logits, mask)
    edited_pick = masked_argmax(edited_logits, mask)
    return {
        "kl": kl_masked(base_logits, edited_logits, mask),
        "base_pick": base_pick,
        "edited_pick": edited_pick,
        "flip": bool(base_pick != edited_pick),
        "legal": legal,
        "mask_forced": bool(legal <= 1),
    }


def footprint_board(base, edited, masks, spells, value_base=0.0, value_edited=0.0):
    """Footprint of one board at actor 0.

    `base`/`edited`/`masks` carry actor-0 slices: `move` [n_moves],
    `spell` [spells+1], `target` [spells+1, n_actors]. The target head is
    read on the base spell's row (see module docstring); `spells` is
    `cfg.spells`, so the base pick == `spells` means pass.
    """
    spell = head_footprint(base["spell"], edited["spell"], masks["spell"])
    move = head_footprint(base["move"], edited["move"], masks["move"])
    base_spell = spell["base_pick"]
    if 0 <= base_spell < int(spells):
        target = head_footprint(np.asarray(base["target"])[base_spell],
                                np.asarray(edited["target"])[base_spell],
                                np.asarray(masks["target"])[base_spell])
        target_applicable = True
    else:
        target = {"kl": 0.0, "base_pick": None, "edited_pick": None,
                  "flip": False, "legal": 0, "mask_forced": False}
        target_applicable = False
    total = spell["kl"] + move["kl"] + (target["kl"] if target_applicable else 0.0)
    return {
        "kl": {"move": move["kl"], "spell": spell["kl"],
               "target": target["kl"], "total": float(total)},
        "flips": {"move": move["flip"], "spell": spell["flip"],
                  "target": target["flip"]},
        "any_flip": bool(move["flip"] or spell["flip"] or target["flip"]),
        "picks": {"move": [move["base_pick"], move["edited_pick"]],
                  "spell": [spell["base_pick"], spell["edited_pick"]],
                  "target": [target["base_pick"], target["edited_pick"]]},
        "legal": {"move": move["legal"], "spell": spell["legal"],
                  "target": target["legal"]},
        "mask_forced": {"move": move["mask_forced"], "spell": spell["mask_forced"],
                        "target": bool(target["mask_forced"] and target_applicable)},
        "target_applicable": target_applicable,
        "target_spell_base": base_spell if target_applicable else None,
        "value_delta": float(value_edited) - float(value_base),
    }


def summarize(records, topk):
    """Aggregate per-board records into (summary, top-flipped boards)."""
    heads = ("move", "spell", "target")
    summary = {"boards_used": len(records)}
    summary["kl"] = {}
    for head in heads:
        values = [r["kl"][head] for r in records
                  if head != "target" or r.get("target_applicable")]
        summary["kl"][head] = {
            "mean": float(np.mean(values)) if values else 0.0,
            "max": float(np.max(values)) if values else 0.0,
            "n": len(values),
        }
    totals = [r["kl"]["total"] for r in records]
    summary["kl"]["total"] = {
        "mean": float(np.mean(totals)) if totals else 0.0,
        "max": float(np.max(totals)) if totals else 0.0,
        "n": len(records),
    }
    summary["flips"] = {head: int(sum(1 for r in records if r["flips"][head]))
                        for head in heads}
    summary["flips"]["any"] = int(sum(1 for r in records if r["any_flip"]))
    summary["mask_forced"] = {
        head: int(sum(1 for r in records if r["mask_forced"][head]))
        for head in heads}
    summary["mask_forced"]["boards"] = int(sum(
        1 for r in records if any(r["mask_forced"][h] for h in heads)))
    summary["masks_identical_boards"] = int(sum(
        1 for r in records if r.get("masks_identical")))
    summary["target_applicable_boards"] = int(sum(
        1 for r in records if r.get("target_applicable")))
    deltas = [abs(r.get("value_delta", 0.0)) for r in records]
    summary["value_delta_abs"] = {
        "mean": float(np.mean(deltas)) if deltas else 0.0,
        "max": float(np.max(deltas)) if deltas else 0.0,
    }
    flipped = [r for r in records if r["any_flip"]]
    flipped.sort(key=lambda r: (-r["kl"]["total"], r.get("board", 0)))
    top = flipped[:max(0, int(topk))]
    return summary, top


# -- arm / edits loading ------------------------------------------------------

def _leaf_shapes(node, prefix="params", out=None):
    out = {} if out is None else out
    if isinstance(node, dict):
        for key in sorted(node, key=str):
            _leaf_shapes(node[key], "%s.%s" % (prefix, key), out)
    elif isinstance(node, (list, tuple)):
        for i, value in enumerate(node):
            _leaf_shapes(value, "%s.%d" % (prefix, i), out)
    else:
        out[prefix] = tuple(np.asarray(node).shape)
    return out


def assert_same_geometry(base_params, edited_params):
    base = _leaf_shapes(base_params)
    edited = _leaf_shapes(edited_params)
    if base == edited:
        return
    diffs = ["%s: base %s vs arm %s" % (k, base.get(k), edited.get(k))
             for k in sorted(set(base) | set(edited)) if base.get(k) != edited.get(k)]
    raise ValueError("arm params geometry differs from base (%d leaves): %s"
                     % (len(diffs), "; ".join(diffs[:6])))


def _set_at(node, segments, leaf_path, fn):
    if not segments:
        return fn(node)
    seg, rest = segments[0], segments[1:]
    if isinstance(node, dict):
        if seg not in node:
            raise ValueError("leaf %r: no key %r (have %s)"
                             % (leaf_path, seg, sorted(node, key=str)))
        out = dict(node)
        out[seg] = _set_at(node[seg], rest, leaf_path, fn)
        return out
    if isinstance(node, (list, tuple)):
        key = seg
        if isinstance(node, tuple):
            key = {"weight": 0, "bias": 1}.get(seg, seg)
        try:
            index = int(key)
        except (TypeError, ValueError):
            raise ValueError("leaf %r: segment %r is not a sequence index"
                             % (leaf_path, seg)) from None
        if not -len(node) <= index < len(node):
            raise ValueError("leaf %r: index %d out of range for length %d"
                             % (leaf_path, index, len(node)))
        seq = list(node)
        seq[index] = _set_at(node[index], rest, leaf_path, fn)
        return tuple(seq) if isinstance(node, tuple) else seq
    raise ValueError("leaf %r: cannot descend into %r at %r"
                     % (leaf_path, type(node).__name__, seg))


def _edit_leaf(array, index, delta, value, leaf_path):
    original = np.asarray(array)
    if original.dtype == bool or not np.issubdtype(original.dtype, np.number):
        raise ValueError("leaf %r: not a numeric leaf (dtype %s)"
                         % (leaf_path, original.dtype))
    new = original.astype(np.float64, copy=True)
    try:
        if index is None:
            if value is not None:
                new = np.broadcast_to(np.asarray(value, dtype=np.float64),
                                      new.shape).copy()
            else:
                new = new + np.asarray(delta, dtype=np.float64)
        elif value is not None:
            new[tuple(index)] = value
        else:
            new[tuple(index)] = new[tuple(index)] + delta
    except (IndexError, ValueError, TypeError) as exc:
        raise ValueError("leaf %r: edit does not fit shape %s (%s)"
                         % (leaf_path, tuple(original.shape), exc)) from exc
    new = new.astype(original.dtype)
    try:
        from combat.encounter.backend import XP
        return XP.asarray(new)
    except Exception:  # noqa: BLE001 - numpy leaves are the default contract
        return new


def apply_edits(params, edits):
    """Return a new param tree with a leaf-diff spec applied (base untouched)."""
    out = params
    for edit in edits or []:
        if not isinstance(edit, dict) or "leaf" not in edit:
            raise ValueError("each edit needs a 'leaf' path, got %r" % (edit,))
        leaf = str(edit["leaf"])
        has_delta, has_value = "delta" in edit, "value" in edit
        if has_delta == has_value:
            raise ValueError("leaf %r: exactly one of 'delta'/'value' is required" % leaf)
        index = edit.get("index")
        if index is not None:
            if not isinstance(index, (list, tuple)) or not all(
                    isinstance(i, int) and not isinstance(i, bool) for i in index):
                raise ValueError("leaf %r: 'index' must be a list of ints" % leaf)
            index = list(index)
        delta = edit.get("delta")
        value = edit.get("value")
        out = _set_at(out, leaf.split("."), leaf,
                      lambda arr, _i=index, _d=delta, _v=value, _l=leaf:
                      _edit_leaf(arr, _i, _d, _v, _l))
    return out


def load_edits_spec(values):
    """Parse `--edits` values: JSON file paths or inline JSON, repeatable."""
    edits = []
    for value in values or []:
        path = pathlib.Path(value)
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
        elif value.strip().startswith(("[", "{")):
            data = json.loads(value)
        elif path.suffix == ".json":
            raise ValueError("--edits file not found: %s" % value)
        else:
            raise ValueError("--edits %r is neither an existing JSON file nor "
                             "inline JSON (expected e.g. "
                             '\'[{"leaf":"spell.bias","index":[2],"delta":8}]\')'
                             % value)
        if isinstance(data, dict) and "edits" in data:
            data = data["edits"]
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise ValueError("--edits %r: expected a JSON object or list of objects"
                             % value)
        edits.extend(data)
    return edits


def load_arm(base_params, base_cfg, arm_path=None, edits=None):
    """Edited params for `--arm` / `--edits` / identity, with an audit note."""
    if arm_path:
        from combat.encounter.checkpoint import load_params_config
        params, cfg = load_params_config(pathlib.Path(arm_path))
        if cfg != base_cfg:
            raise ValueError("arm config %r differs from base config %r; "
                             "boards are not comparable" % (cfg, base_cfg))
        assert_same_geometry(base_params, params)
        return params, "arm %s (full checkpoint payload, wsp_program format)" % arm_path
    if edits:
        params = apply_edits(base_params, edits)
        assert_same_geometry(base_params, params)
        return params, "%d leaf edit(s): %s" % (
            len(edits), "; ".join("%s%r%s" % (e.get("leaf"), e.get("index"),
                              ("+delta %r" % e.get("delta")) if "delta" in e
                              else ("= %r" % e.get("value"))) for e in edits[:6]))
    return base_params, "identity arm (base checkpoint)"


# -- board sweep (wsp_read board source, no solver) ---------------------------

def _move_label(index, n_moves):
    if n_moves == 3 and 0 <= index < 3:
        return MOVE3_LABELS[index]
    if n_moves == 5 and 0 <= index < 5:
        return MOVE5_LABELS[index]
    return "move%d" % index if index is not None and index >= 0 else None


def _pick_labels(record, slots, targets, spells, n_moves):
    picks = record["picks"]

    def spell_label(index):
        if index is None or index < 0:
            return None
        if index == int(spells):
            return "pass"
        if 0 <= index < len(slots):
            return slots[index].get("name") or "spell_slot%d" % index
        return "spell%d" % index

    def target_label(index):
        if index is None or index < 0:
            return None
        if 0 <= index < len(targets):
            entry = targets[index]
            if entry.get("fighter_id") is not None and entry.get("name"):
                return entry["name"]
            return "target%d" % index
        return "target%d" % index

    return {
        "move": [_move_label(p, n_moves) for p in picks["move"]],
        "spell": [spell_label(p) for p in picks["spell"]],
        "target": [target_label(p) for p in picks["target"]],
    }


def collect_footprint(checkpoint, edited_params, boards, seed=7,
                      data_path=None, map_path=None, pack_dir=None):
    """Run base and edited bundles over the wsp_read board sample.

    Returns (records, meta) with `attempted`/`errors`/`first_error` beside
    the usable per-board records, mirroring `wsp_read.behaviour`'s
    skip-and-record handling instead of dying on one board. Wide
    checkpoints (feat != 49) sample encounter-pack rows instead (see the
    module docstring); the sampling call is the same Random(seed).sample.
    """
    from combat import plan_benchmark as pb
    from combat.live_policy import LivePolicy
    from combat.plan_value import board_encounter
    import wsp_read as wr

    checkpoint = pathlib.Path(checkpoint)
    payload = pickle.loads(checkpoint.read_bytes())
    policy = LivePolicy(checkpoint=checkpoint, beam_width=16, max_actions=3)
    cfg = policy.cfg
    source = wr.board_source_info(payload, params=policy.params,
                                  pack_dir=pack_dir, checkpoint=checkpoint)
    encounter = source["source"] == "encounter_pack"
    pack_tables = pack_spec = None
    if encounter:
        if not source["pack"]:
            raise FileNotFoundError(
                "encounter pack not found for checkpoint data %r "
                "(feat_dim=%r); pass --pack-dir or set "
                "$WSP_ENCOUNTER_PACK_DIR" % (source["data"], source["feat_dim"]))
        pack_tables, pack_spec = wr.load_encounter_pack(source["pack"])
        total = int(np.asarray(pack_spec["hp"]).shape[0])
        data = cells = None
    else:
        data = np.load(str(data_path or pb.DEFAULT_DATA))
        cells = pb.load_map(pathlib.Path(map_path or pb.DEFAULT_MAP))
        total = int(data["hp"].shape[0])
    rng = random.Random(seed)
    sample = rng.sample(range(total), min(int(boards), total))
    records, errors = [], []
    for board_index, row in enumerate(sample):
        board = None
        if not encounter:
            board = pb.make_board(data, row, cells, rng)
            if board is None:
                continue
        try:
            if encounter:
                tables, spec = wr.encounter_row(pack_tables, pack_spec, row)
                slots, targets = [], []
                ap, mp = wr.encounter_actor_resources(spec)
                rnd = 0
            else:
                slots, player_rows = policy._bind_slots(board)
                targets = policy._bind_targets(board)
                tables, spec = board_encounter(
                    board, policy._current_plan(board), cfg, first_team=0,
                    player_rows=player_rows, as_jax=False)
                ap, mp, rnd = (float(max(0, board.my_ap)),
                               float(max(0, board.my_mp)), int(board.round or 0))
            logits_b, masks_b = policy._bundle(policy.params, spec, tables, ap, mp, rnd)
            logits_e, masks_e = policy._bundle(edited_params, spec, tables, ap, mp, rnd)
        except Exception as exc:  # noqa: BLE001 - localise, do not hide
            errors.append("%s: %s" % (type(exc).__name__, exc))
            continue

        def actor0(logits):
            return {
                "move": np.asarray(logits["move"])[0, 0],
                "spell": np.asarray(logits["spell"])[0, 0],
                "target": np.asarray(logits["target"])[0, 0],
            }

        masks0 = {
            "move": np.asarray(masks_b["move"])[0, 0].astype(bool),
            "spell": np.asarray(masks_b["spell"])[0, 0].astype(bool),
            "target": np.asarray(masks_b["target"])[0, 0].astype(bool),
        }
        masks_identical = all(
            np.array_equal(np.asarray(masks_b[h])[0, 0], np.asarray(masks_e[h])[0, 0])
            for h in ("move", "spell", "target"))
        base0, edited0 = actor0(logits_b), actor0(logits_e)
        record = footprint_board(
            base0, edited0, masks0, cfg.spells,
            value_base=float(np.asarray(logits_b["value"])[0]),
            value_edited=float(np.asarray(logits_e["value"])[0]))
        record["board"] = len(records)
        record["row"] = int(row)
        record["board_index_attempted"] = board_index
        record["masks_identical"] = bool(masks_identical)
        record["labels"] = _pick_labels(record, slots, targets, cfg.spells,
                                        base0["move"].shape[-1])
        records.append(record)
    meta = {"boards_attempted": len(sample), "boards_used": len(records),
            "errors": len(errors), "first_error": errors[0] if errors else None,
            "data": (source["pack"] if encounter
                     else str(data_path or pb.DEFAULT_DATA)),
            "map": (None if encounter
                    else str(map_path or pb.DEFAULT_MAP)),
            "board_source": source,
            "feat_dim": source["feat_dim"], "global_dim": source["global_dim"],
            "seed": int(seed)}
    return records, meta


def _rounded(obj):
    if isinstance(obj, dict):
        return {k: _rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rounded(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


def _print_table(top):
    if not top:
        print("top flipped boards: none")
        return
    print("top flipped boards (board row heads kl_move kl_spell kl_target "
          "kl_total | base -> edited)")
    for r in top:
        heads = ",".join(h for h in ("move", "spell", "target") if r["flips"][h])
        labels = r.get("labels") or {}
        picks = " ".join("%s:%s->%s" % (h, (labels.get(h) or [r["picks"][h][0]] * 2)[0],
                                        (labels.get(h) or [None] * 2)[1])
                         for h in ("move", "spell", "target") if r["flips"][h])
        print("%d %d %s %.6g %.6g %.6g %.6g | %s" % (
            r["board"], r["row"], heads, r["kl"]["move"], r["kl"]["spell"],
            r["kl"]["target"], r["kl"]["total"], picks))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(CHECKPOINT),
                    help="base checkpoint payload pickle")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--arm", default=None,
                       help="edited checkpoint payload pickle (wsp_program arm format)")
    group.add_argument("--edits", action="append", default=None,
                       help="leaf-diff JSON file or inline JSON; repeatable")
    ap.add_argument("--boards", type=int, default=384,
                    help="boards to sample (wsp_read --rows default)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--data", default=None, help="encounter table (default: plan_benchmark)")
    ap.add_argument("--map", default=None, help="map JSON (default: plan_benchmark)")
    ap.add_argument("--pack-dir", default=None,
                    help="encounter pack dir/file for a wide (feat != 49) checkpoint; "
                         "default: dataset dir named by the checkpoint's data basename")
    ap.add_argument("--json", default=None, help="write full document to this path")
    args = ap.parse_args(argv)
    if args.boards < 1 or args.topk < 0:
        ap.error("--boards must be >= 1 and --topk >= 0")

    try:
        from combat.encounter.checkpoint import load_params_config
        base_params, base_cfg = load_params_config(pathlib.Path(args.checkpoint))
        edits = load_edits_spec(args.edits) if args.edits else None
        edited_params, arm_note = load_arm(base_params, base_cfg,
                                           arm_path=args.arm, edits=edits)
        records, meta = collect_footprint(args.checkpoint, edited_params,
                                          args.boards, seed=args.seed,
                                          data_path=args.data, map_path=args.map,
                                          pack_dir=args.pack_dir)
    except FileNotFoundError as exc:
        # Missing-asset boundary (checkpoint/arm/data/pack): clean exit 2
        # naming the path, aligned with wsp_detector -- never a traceback.
        print(json.dumps({"error": f"FileNotFoundError: {exc}",
                          "checkpoint": str(args.checkpoint)}, indent=1),
              file=sys.stderr)
        return 2
    if not records:
        raise SystemExit("no usable boards (attempted %d, errors %d, first: %s)"
                         % (meta["boards_attempted"], meta["errors"],
                            meta["first_error"]))
    summary, top = summarize(records, args.topk)
    summary.update({"boards_attempted": meta["boards_attempted"],
                    "errors": meta["errors"], "first_error": meta["first_error"],
                    "board_source": meta["board_source"],
                    "feat_dim": meta["feat_dim"],
                    "global_dim": meta["global_dim"]})
    document = _rounded({
        "summary": summary,
        "config": {"checkpoint": str(args.checkpoint),
                   "arm": args.arm, "edits": edits, "arm_note": arm_note,
                   "boards_requested": args.boards, "seed": args.seed,
                   "topk": args.topk, "data": meta["data"], "map": meta["map"],
                   "board_source": meta["board_source"],
                   "feat_dim": meta["feat_dim"],
                   "global_dim": meta["global_dim"],
                   "backend": os.environ.get("DOFUS_FIGHT_BACKEND")},
        "topk": top,
        "boards": records,
    })
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(document, indent=1),
                                           encoding="utf-8")
    print(json.dumps({"summary": document["summary"]}, indent=1))
    _print_table(top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
