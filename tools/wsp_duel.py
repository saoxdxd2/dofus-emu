"""Paired greedy duel verification for encounter checkpoint edits.

The verify step after `wsp_footprint.py` screening: footprint says *where*
an edit changes predictions (KL / pick flips, no rollouts); this plays the
edit out to terminal outcomes -- base checkpoint vs edited arm on the same
pack boards with the same env seed -- and reports per-board win/loss/draw
flips. Identity (arm == base) must give exactly zero flips: both arms run
the same deterministic greedy-vs-heuristic rollout on identical inputs, so
any outcome difference is the edit, never sampling noise.

Design adaptations from the sibling harnesses (read before trusting a flip
count):

* **Paired by board + seed, not seat-neutral.** `wsp_fight.py`'s duel
  harness plays every matchup twice (network on each side) because duel
  boards are symmetric. Encounter packs are player-centric (player stats
  vs an enemy pack row, `winner` 0 = player), so there is no second seat
  to swap into: the control here is the same sampled rows, the same
  `initial_state`, and the same fixed env key for both arms. A symmetric
  side-swap would need pack mirroring (player/enemy slot + stats swap) --
  future work, deliberately not faked here.
* **Production eval policies.** Player = greedy (`model.greedy_actions`
  masked argmax, the train() eval-greedy gate) vs opponent = heuristic
  (`eval_heur_greedy`, the scripted policy training reports against),
  through `make_eval_chunked_rollout(player="greedy", opponent="heuristic")`.
  The rollout length mirrors `train()`: `2 * max_rounds`, times
  `n_actors * 2` for sequential casts -- the fixed-scan length `train()`
  feeds its chunked evals, so a sequential checkpoint is played to its
  round cap, not truncated mid-fight.
* **One fixed key, both arms (the train() gate convention).** `train()`'s
  greedy gate derives its legs with
  `greedy_eval_keys = split(PRNGKey((seed + 7919) & 0xFFFFFFFF))` and
  unpacks them as `_k_eval, _k_heur = greedy_eval_keys` -- the heuristic
  leg is element `[1]` of the split, reused at every eval -- because
  `make_eval_rollout`'s scan consumes a single key with no per-lane key
  axis. This duel uses exactly that heuristic leg,
  `split(PRNGKey((seed + 7919) & 0xFFFFFFFF))[1]`. Caveat: the duel's
  subset lanes draw from that shared stream over a sampled subset of
  boards, so its lanes differ from the full-corpus gate lanes in subset
  sampling (the gate plays the whole corpus lane-for-lane; the duel
  plays `Random(seed).sample` rows) -- a duel baseline is the same
  derivation, not the same per-board dice as a full-corpus gate row.
  Pairing is intact: the key is created once and both arms consume the
  identical key. A literal per-board batch-1 loop
  (`PRNGKey(seed + board_idx)` per row) was measured on fogg-low/CPU at
  ~320s first-compile + ~1.3s/board execution -- 256x2 boards cannot
  finish in minutes that way. Batched lanes instead draw independent
  per-lane dice substreams from the shared key stream inside `env.step`
  (jax.random over `[B, ...]` shapes), and both arms consume the
  identical key sequence lane-for-lane, so the pairing is by
  (board lane, seed): same rows, same initial states, same dice streams.
* **Pack resolution follows the checkpoint** (`wsp_read.board_source_info`):
  a wide encounter checkpoint resolves the pack its `data` names under the
  encounter dataset (ancestor walk included); `--pack` overrides with a
  file (or a dir containing the named basename), and an explicit `--pack`
  that does not resolve is a hard error naming that path -- it never falls
  back to the checkpoint pack. A feat-49 selfplay checkpoint is refused
  outright, regardless of `--pack` (`tools/wsp_fight.py` is the selfplay
  duel harness). Boards are sampled without replacement via
  `Random(seed).sample`, the `wsp_read` semantics.
  Arm loading reuses `wsp_footprint.load_arm` (`load_params_config` +
  config equality + leaf-geometry asserts), so duel and footprint can
  never disagree about what an arm is.

Outcomes are the env terminal `winner`: 0 player win, 1 enemy win (loss),
2 round-cap draw. The summary reports base/arm win rates, the full 3x3
transition matrix, discordant McNemar counts (b = baseW->armL,
c = armW->baseL) with the exact two-sided binomial p (n = b + c; p = 1.0
when n = 0), and mean rounds played/delta. Draw transitions are reported
in the matrix, not folded into b/c: a win->draw flip is an outcome change
the reader should see, not a McNemar discordance.

    python tools/wsp_duel.py --checkpoint BASE.pkl --arm ARM.pkl [--boards 256] [--seed 7] [--json out.json]
    python tools/wsp_duel.py --checkpoint BASE.pkl --arm BASE.pkl   # identity: zero flips exactly

Measured on fogg-low (feat 81, sequential+stochastic, CPU): a 256-board
identity duel (the default) took 69s wall including the ~60s first
compile -- execution is seconds per arm once compiled, so the default
stays at 256 (see a run's elapsed_s).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import pickle
import random
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
BRAIN = REPO / "dofus-network"
# Rollouts run through jax (train.make_eval_chunked_rollout); the backend is
# read once at the first combat.encounter import, so force jax here before
# any sibling tool (wsp_footprint/wsp_read default to numpy) is imported.
os.environ["DOFUS_FIGHT_BACKEND"] = "jax"
if str(BRAIN) not in sys.path:
    sys.path.insert(0, str(BRAIN))
_TOOLS = str(pathlib.Path(__file__).resolve().parent)
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import numpy as np  # noqa: E402

import wsp_footprint as fp  # noqa: E402  (load_arm / geometry asserts, reused)

OUTCOME_LABELS = {0: "win", 1: "loss", 2: "draw"}


def outcome_label(winner) -> str:
    """Env terminal winner -> outcome label (0 win / 1 loss / 2 draw)."""
    return OUTCOME_LABELS[int(winner)]


def duel_key(seed: int):
    """The fixed env key both arms consume (train() greedy-gate derivation).

    `train()` derives `greedy_eval_keys = split(PRNGKey((seed + 7919) &
    0xFFFFFFFF))` and unpacks `_k_eval, _k_heur = greedy_eval_keys`, so
    the heuristic leg is `split(...)[1]` -- this duel's key, not the
    pre-split `PRNGKey(...)`. Caveat: duel subset lanes draw from that
    shared stream over `Random(seed).sample` rows and differ from the
    full-corpus gate lanes in subset sampling, so this is the same
    derivation the greedy gate scored at --seed S, not the same
    per-board dice as a full-corpus gate row. Pairing is intact: the
    key is created once in `run_duel` and both arms consume it
    identically.
    """
    import jax

    return jax.random.split(
        jax.random.PRNGKey((int(seed) + 7919) & 0xFFFFFFFF))[1]


def eval_length(cfg) -> int:
    """Rollout micro-steps to the round cap, mirroring `train()` exactly."""
    length = 2 * int(cfg.max_rounds)
    if getattr(cfg, "sequential_casts", False):
        length = length * int(cfg.n_actors) * 2
    return length


def mcnemar_exact(b: int, c: int):
    """(n_discordant, exact two-sided binomial p) for discordant counts b/c.

    p = min(1, 2 * P(X <= min(b, c))) with X ~ Binomial(b + c, 1/2) --
    the same tail `wsp_fight.compare` uses for its sign test. n = 0
    (no discordant boards) is p = 1.0 by definition, not an error.
    """
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 0, 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2.0 ** n)
    return n, min(1.0, 2.0 * tail)


def summarize_pairs(records):
    """Aggregate paired per-board records into the duel summary.

    Each record carries `base_winner`/`arm_winner` in (0, 1, 2) and
    `base_rounds`/`arm_rounds`. Flips are read off the 3x3 transition
    matrix; McNemar discordants are the win<->loss cells only.
    """
    labels = ("win", "loss", "draw")
    transitions = {"%s->%s" % (b, a): 0 for b in labels for a in labels}
    counts = {"base": {label: 0 for label in labels},
              "arm": {label: 0 for label in labels}}
    rounds_base, rounds_arm = [], []
    changes = 0
    for record in records:
        base_label = outcome_label(record["base_winner"])
        arm_label = outcome_label(record["arm_winner"])
        transitions["%s->%s" % (base_label, arm_label)] += 1
        counts["base"][base_label] += 1
        counts["arm"][arm_label] += 1
        rounds_base.append(float(record["base_rounds"]))
        rounds_arm.append(float(record["arm_rounds"]))
        changes += int(base_label != arm_label)
    boards = len(records)
    b = transitions["win->loss"]
    c = transitions["loss->win"]
    n_discordant, p_two = mcnemar_exact(b, c)
    mean_base = float(np.mean(rounds_base)) if rounds_base else 0.0
    mean_arm = float(np.mean(rounds_arm)) if rounds_arm else 0.0
    return {
        "boards": boards,
        "base_wins": counts["base"]["win"],
        "base_losses": counts["base"]["loss"],
        "base_draws": counts["base"]["draw"],
        "arm_wins": counts["arm"]["win"],
        "arm_losses": counts["arm"]["loss"],
        "arm_draws": counts["arm"]["draw"],
        "base_win_rate": round(counts["base"]["win"] / boards, 6) if boards else None,
        "arm_win_rate": round(counts["arm"]["win"] / boards, 6) if boards else None,
        "flips": {"baseW_to_armL": b, "armW_to_baseL": c},
        "transitions": transitions,
        "outcome_changes": changes,
        "mcnemar": {"b": b, "c": c, "n_discordant": n_discordant,
                    "p_two_sided": p_two},
        "mean_rounds_base": round(mean_base, 3),
        "mean_rounds_arm": round(mean_arm, 3),
        "mean_rounds_delta": round(mean_arm - mean_base, 3),
    }


def resolve_pack(payload, base_params, checkpoint, pack_arg=None):
    """Pack file for a duel: `--pack`, else the checkpoint's own resolution.

    Reuses `wsp_read.board_source_info`/`resolve_encounter_pack` (the
    encounter-pack ancestor walk) so duel boards are the boards footprint
    screened. Returns (path, source_info); exits naming the fix when no
    pack resolves.

    A selfplay checkpoint (feat 49, `board_source_info` source
    `"selfplay"`) is refused outright regardless of `--pack`: an encounter
    duel cannot play it, and a supplied pack must not launder it into one.
    An explicit `--pack` that fails to resolve is likewise a hard error
    naming that path -- it never silently falls back to the checkpoint
    pack, which would duel the wrong boards under the user's `--pack`.
    Only the default path (no `--pack`) resolves via the checkpoint.
    """
    import wsp_read as wr

    checkpoint = pathlib.Path(checkpoint)
    source = wr.board_source_info(payload, params=base_params,
                                  checkpoint=checkpoint)
    data = payload.get("data") if isinstance(payload, dict) else None
    if source.get("source") == "selfplay":
        raise SystemExit(
            "unsupported checkpoint format for encounter duel; "
            "use tools/wsp_fight.py for selfplay models "
            "(board source %s, feat_dim=%r)"
            % (source["source"], source.get("feat_dim")))
    if pack_arg:
        # Explicit --pack is a file, or a dir holding the checkpoint's
        # named basename -- checked directly, without wsp_read's global
        # search, so an unresolvable --pack can never silently land on
        # the checkpoint pack (or any other same-basename pack).
        given = pathlib.Path(pack_arg).expanduser()
        if given.is_file():
            return given.resolve(), source
        basename = pathlib.Path(str(data)).name if data else ""
        candidate = given / basename if basename else None
        if candidate is not None and candidate.is_file():
            return candidate.resolve(), source
        raise SystemExit(
            "explicit --pack %s does not resolve to an encounter pack "
            "(checkpoint data %r, board source %s); refusing to fall back "
            "to the checkpoint pack" % (given, data, source["source"]))
    if source.get("pack"):
        return pathlib.Path(source["pack"]), source
    resolved = wr.resolve_encounter_pack(data, checkpoint=checkpoint)
    if resolved:
        return resolved, source
    if data and pathlib.Path(str(data)).is_file():
        return pathlib.Path(str(data)).resolve(), source
    raise SystemExit(
        "no encounter pack resolved for checkpoint data %r (board source %s); "
        "pass --pack <pack.npz|dataset dir> or set $WSP_ENCOUNTER_PACK_DIR"
        % (data, source["source"]))


def run_duel(checkpoint, arm_path, boards=256, seed=7, pack_arg=None):
    """Play base and arm greedily on the same sampled pack boards.

    Returns (records, meta). Both arms see the identical sampled
    tables/spec, one `initial_state`, and the identical fixed key; the
    opponent is the production heuristic on both arms.
    """
    import jax
    import jax.numpy as jnp

    from combat.encounter import backend
    if backend.BACKEND != "jax":
        raise SystemExit("the duel harness needs the jax backend (%s); run it "
                         "on the training interpreter (DOFUS_FIGHT_BACKEND=jax)"
                         % backend.JAX_IMPORT_ERROR)
    from combat.encounter.checkpoint import load_params_config
    from combat.encounter.env import initial_state
    from combat.encounter.train import (load_encounters,
                                        make_eval_chunked_rollout,
                                        require_stochastic_tables)

    checkpoint = pathlib.Path(checkpoint)
    payload = pickle.loads(checkpoint.read_bytes())
    base_params, base_cfg = load_params_config(checkpoint)
    arm_params, arm_note = fp.load_arm(base_params, base_cfg, arm_path=arm_path)
    blind = tuple(payload.get("blind") or ())
    pack_path, source = resolve_pack(payload, base_params, checkpoint, pack_arg)

    tables, spec = load_encounters(pack_path)
    require_stochastic_tables(tables, base_cfg,
                              source="pack %s" % pack_path.name)
    total = int(np.asarray(spec["hp"]).shape[0])
    if total == 0:
        raise ValueError("encounter pack %s is empty" % pack_path)
    if tuple(np.asarray(spec["hp"]).shape) != (total, int(base_cfg.n_actors)):
        raise ValueError("pack actor dimension %s does not match checkpoint "
                         "config n_actors=%d (allies+enemies)"
                         % (tuple(np.asarray(spec["hp"]).shape),
                            int(base_cfg.n_actors)))
    if "spell_ap" in tables and tuple(np.asarray(tables["spell_ap"]).shape) \
            != (total, int(base_cfg.n_actors), int(base_cfg.spells)):
        raise ValueError("pack spell dimension %s does not match checkpoint "
                         "config spells=%d"
                         % (tuple(np.asarray(tables["spell_ap"]).shape),
                            int(base_cfg.spells)))

    sample = random.Random(int(seed)).sample(
        range(total), min(int(boards), total))
    index = jnp.asarray(sample)
    sub_tables = {k: v[index] for k, v in tables.items()}
    sub_spec = {k: v[index] for k, v in spec.items()}
    state0 = initial_state(sub_spec, sub_tables, base_cfg)

    rollout = make_eval_chunked_rollout(
        base_cfg, eval_length(base_cfg), opponent="heuristic",
        player="greedy", blind=blind)
    key = duel_key(seed)

    outcomes = {}
    for arm_label, params in (("base", base_params), ("arm", arm_params)):
        final = rollout(params, state0, sub_tables, key)
        winner = np.asarray(final["winner"])
        unfinished = int((~np.asarray(final["done"])).sum()) \
            + int((~np.isin(winner, (0, 1, 2))).sum())
        if unfinished:
            raise ValueError("%s rollout left %d board(s) unfinished "
                             "(winner not in 0/1/2); the eval length does "
                             "not reach the round cap for this config"
                             % (arm_label, unfinished))
        outcomes[arm_label] = (
            [int(w) for w in winner],
            [int(r) for r in np.asarray(final["round"])])

    records = []
    for lane, row in enumerate(sample):
        records.append({
            "board": lane,
            "row": int(row),
            "base_winner": outcomes["base"][0][lane],
            "base_outcome": outcome_label(outcomes["base"][0][lane]),
            "base_rounds": outcomes["base"][1][lane],
            "arm_winner": outcomes["arm"][0][lane],
            "arm_outcome": outcome_label(outcomes["arm"][0][lane]),
            "arm_rounds": outcomes["arm"][1][lane],
        })
    meta = {
        "checkpoint": str(checkpoint),
        "arm": arm_path,
        "arm_note": arm_note,
        "pack": str(pack_path),
        "pack_boards_total": total,
        "boards_requested": int(boards),
        "seed": int(seed),
        "key_derivation": (
            "split(PRNGKey((seed + 7919) & 0xFFFFFFFF))[1] "
            "(train greedy-gate heuristic leg); duel subset lanes draw "
            "from the shared stream and differ from full-corpus gate "
            "lanes in subset sampling; key created once, both arms "
            "identical"),
        "length": eval_length(base_cfg),
        "opponent": "heuristic",
        "player": "greedy",
        "blind": list(blind),
        "board_source": source,
        "backend": backend.BACKEND,
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "config": base_cfg.__dict__,
    }
    return records, meta


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True,
                    help="base checkpoint payload pickle")
    ap.add_argument("--arm", required=True,
                    help="edited checkpoint payload pickle (pass the base "
                         "itself for the identity / zero-flip control)")
    ap.add_argument("--pack", default=None,
                    help="encounter pack .npz (or dataset dir); default: the "
                         "pack the checkpoint's data names, resolved like "
                         "wsp_read's encounter path")
    ap.add_argument("--boards", type=int, default=256,
                    help="pack boards to sample without replacement (seeded); "
                         "capped by the pack size")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", default=None, help="write full document to this path")
    args = ap.parse_args(argv)
    if args.boards < 1:
        ap.error("--boards must be >= 1")

    started = time.time()
    records, meta = run_duel(args.checkpoint, args.arm, boards=args.boards,
                             seed=args.seed, pack_arg=args.pack)
    document = {
        "summary": summarize_pairs(records),
        "config": meta,
        "boards": records,
        "elapsed_s": round(time.time() - started, 1),
    }
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(document, indent=1),
                                           encoding="utf-8")
    print(json.dumps({"summary": document["summary"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
