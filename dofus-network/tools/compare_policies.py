"""Paired policy comparison on boards neither policy trained on.

Why this exists: the first specialist/generalist comparison was wrong in three
ways -- it scored the specialists on their own training npz, it read a
policy-vs-policy match on an asymmetric board (one actor vs four) as evidence
about the policies rather than the seat, and it folded "the fight did not end
within the round cap" into "not a win", on a corpus where most boards hit the
cap. This harness removes all three:

* boards come from a corpus generated with a different seed than training
  (`tools/generate_encounters.py --seed`), and the path is printed in the report;
* every policy plays the SAME side (the solo player) against the SAME scripted
  opponent from the SAME initial state, so boards are paired by construction;
* outcomes are win / loss / undecided-at-cap, reported separately, plus rounds,
  HP differential and per-monster coverage (the ladder's actual gate metric).

Widths: `env.observe` is presence-gated (mech/summon table blocks, the rule
block, the summon pool globals, the power vector), so one pack emits a
different observation width per checkpoint layout -- 49/9 shipped-legacy,
69/9 mech, 81/13 mech+summon, 87/13 boss+mech, 99/17 boss+mech+summon at
4 spells. Each policy therefore observes through its own view (the blocks it
never trained on dropped) while `step`, `action_masks` and the heuristic
opponent keep the full pack tables: same boards, same physics, each policy's
own obs layout. A checkpoint whose required blocks the pack does not carry
(e.g. an 81-wide policy on a legacy pack) is refused via
`class_registry.admit_for_width` instead of crashing the first matmul.

Sampling arms use one numpy Generator seeded per (board, arm), shared across
policies: common random numbers, so a sampled comparison is paired too.

`stochastic_damage` only fires on the jax backend, so a numpy run measures the
deterministic-damage env. The report records which one it measured.

Run (from dofus-network/):
  PYTHONPATH=. DOFUS_FIGHT_BACKEND=numpy python3 tools/compare_policies.py \
      --boards /tmp/opencode/eval_masqueraider.npz \
      --policy generalist=models/encounter_selfplay.pkl \
      --policy specialist=models/encounter_policy_masqueraider.pkl \
      --arms greedy,sampled --sequential --out /tmp/opencode/compare_masqueraider.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.checkpoint import load_params_config
from combat.encounter.class_registry import (admit_for_width, layout_for_width,
                                             observation_width)
from combat.encounter.env import (MECH_TABLES, SUMMON_TABLES, Config, action_masks,
                                  initial_state, observe, step)
from combat.encounter.heuristic import heuristic_actions
from combat.encounter.model import forward, greedy_actions

SPEC_KEYS = ("hp", "max_hp", "ap_max", "mp_max", "power", "res", "dist", "initiative",
             "alive", "first_team", "level", "monster_id", "boss", "group",
             "rule_kind", "rule_p1", "rule_p2", "rule_p3",
             # Tackle columns (w49-tackleadmit2): optional [B,N] keys env
             # presence-gates on; legacy packs carry neither.
             "tackle_block", "tackle_evade")


def as_xp(tree):
    if isinstance(tree, dict):
        return {k: as_xp(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(as_xp(x) for x in tree)
    return XP.asarray(tree)


def load_boards(path: Path, boards: int):
    data = np.load(path, allow_pickle=True)
    take = min(boards, int(data["hp"].shape[0]))
    tables = {k: XP.asarray(data[k][:take]) for k in data.files if k.startswith("spell_")}
    spec = {k: XP.asarray(data[k][:take]) for k in SPEC_KEYS if k in data.files}
    monster_ids = np.asarray(data["monster_id"][:take])
    return spec, tables, monster_ids


def policy_view(params, spec, tables, cfg):
    """`(view_tables, layout, detail)` admitting `params` over this pack.

    The layout is the checkpoint's declared `(feat, glob)` width resolved at
    the pack's spell-slot count. The view drops exactly the optional blocks
    the layout does not carry (mech/summon table columns here; rule/pool
    state keys in `_view_state`), so `observe(state_view, view_tables)` emits
    the checkpoint's own width from the same state `step` advances with the
    full tables. Admitted iff the emitted view dims equal the declared dims
    -- i.e. iff the pack carries every block the checkpoint requires.
    Anything else raises ValueError with the registry detail: scoring a
    different observation than the trained one is the failure the gate
    exists to prevent, and a crashed matmul is a worse refusal than a named
    one.
    """
    spells = int(np.asarray(tables["spell_damage"]).shape[-1]) \
        if "spell_damage" in tables else int(cfg.spells)
    width = observation_width(params)
    layout = layout_for_width(width, spells=spells)
    if layout is None:
        raise ValueError(
            f"checkpoint width {width} matches no observation layout at "
            f"spells={spells}")
    rules, mech, summons, powervec = (bool(v) for v in layout)
    view_tables = dict(tables)
    if not mech:
        for key in MECH_TABLES:
            view_tables.pop(key, None)
    if not summons:
        for key in SUMMON_TABLES:
            view_tables.pop(key, None)
    spec_keys = {k for k in spec if rules or k != "rule_kind"}
    power_ndim = 2
    if "power" in spec:
        power_ndim = int(np.asarray(spec["power"]).ndim)
    if powervec:
        # A scalar power board broadcast to the vector the layout emits is
        # exact (scalar power applies to every element); the reverse --
        # inventing one scalar from five -- is not, and admission refuses it.
        power_ndim = 3
    admitted, detail = admit_for_width(width, view_tables.keys(), spec_keys,
                                       spells=spells, power_ndim=power_ndim)
    if not admitted:
        raise ValueError(
            f"checkpoint width {width} refused over this pack: {detail}")
    return view_tables, layout, detail


def _view_state(state, layout):
    """`state` as `observe` should see it for `layout`; `step` keeps the real one."""
    rules, _mech, summons, powervec = (bool(v) for v in layout)
    drop = set()
    if not rules:
        drop |= {"rule_kind", "rule_window", "rule_progress",
                 "rule_p1", "rule_p2", "rule_p3"}
    if not summons:
        drop |= {"pool_hp", "pool_dmg"}
    view = {k: v for k, v in state.items() if k not in drop}
    if powervec and int(np.asarray(view["power"]).ndim) == 2:
        power = np.asarray(view["power"])[..., None]
        view["power"] = XP.asarray(np.repeat(power, 5, axis=-1))
    return view


def _categorical(logit, mask, rng):
    masked = np.where(mask, logit, -1.0e9)
    masked = masked - masked.max(axis=-1, keepdims=True)
    prob = np.exp(masked)
    prob = prob / prob.sum(axis=-1, keepdims=True)
    flat = prob.reshape(-1, prob.shape[-1])
    draws = rng.random(flat.shape[0])
    chosen = (np.cumsum(flat, axis=1) < draws[:, None]).sum(axis=1)
    chosen = np.minimum(chosen, flat.shape[1] - 1)
    return chosen.reshape(prob.shape[:-1]).astype(np.int32)


def sample_from_logits(logits, masks, cfg, rng):
    """Categorical sample per head with the mask applied; numpy, seeded, backend-free.

    Mirrors `env.sample_actions`: the target distribution is the one belonging to the
    sampled spell, and a pass carries no target.
    """
    move = _categorical(np.asarray(logits["move"]), np.asarray(masks["move"]), rng)
    spell = _categorical(np.asarray(logits["spell"]), np.asarray(masks["spell"]), rng)
    target_logit = np.take_along_axis(
        np.asarray(logits["target"]), spell[..., None, None], axis=2)[:, :, 0, :]
    target_mask = np.take_along_axis(
        np.asarray(masks["target"]), spell[..., None, None], axis=2)[:, :, 0, :]
    target = _categorical(target_logit, target_mask, rng)
    return {"move": move, "spell": spell,
            "target": np.where(spell < cfg.spells, target, 0).astype(np.int32)}


def rollout(params, spec, tables, cfg, opponent, arm, seed, steps):
    """One policy as the player (team 0) against a fixed opponent. Returns per-board facts."""
    boards = int(np.asarray(spec["hp"]).shape[0])
    rng = np.random.default_rng(seed)
    view_tables, layout, _detail = policy_view(params, spec, tables, cfg)
    state = initial_state(spec, tables, cfg)
    for _ in range(steps):
        if bool(np.asarray(state["done"]).all()):
            break
        obs, glob, attention = observe(_view_state(state, layout), view_tables, cfg)
        masks = action_masks(state, tables, cfg)
        logits = forward(params, obs, glob, attention)
        if arm == "greedy":
            learned = greedy_actions(logits, masks, cfg)
        else:
            learned = sample_from_logits(logits, masks, cfg, rng)
        if opponent == "heuristic":
            scripted = heuristic_actions(state, tables, cfg)
        else:
            scripted = sample_from_logits(
                {k: np.zeros(np.asarray(masks[k]).shape, dtype=np.float32)
                 for k in ("move", "spell", "target")}, masks, cfg, rng)
        use = (np.asarray(state["acting_team"]) == 0)[:, None]
        acts = {k: XP.asarray(np.where(use, np.asarray(learned[k]), np.asarray(scripted[k])))
                for k in ("move", "spell", "target")}
        state = step(state, acts, tables, cfg)
    winner = np.asarray(state["winner"])
    hp = np.asarray(state["hp"])
    max_hp = np.asarray(state["max_hp"])
    alive = np.asarray(state["alive"])
    player_frac = hp[:, 0] / np.maximum(max_hp[:, 0], 1.0)
    enemy_frac = ((hp[:, 1:] * alive[:, 1:]).sum(axis=1)
                  / np.maximum((max_hp[:, 1:] * alive[:, 1:]).sum(axis=1), 1.0))
    return {
        "winner": winner,
        "round": np.asarray(state["round"]),
        "player_hp_frac": player_frac,
        "enemy_hp_frac": enemy_frac,
        "boards": boards,
        "obs_width": list(observation_width(params)),
        "layout": [bool(v) for v in layout],
    }


def _outcome_rates(winner):
    """Boards + win/loss/undecided rates for one subset of boards (0 when empty)."""
    size = int(np.asarray(winner).size)
    if size == 0:
        return {"boards": 0, "win": 0.0, "loss": 0.0, "undecided": 0.0}
    win = (winner == 0)
    loss = (winner == 1)
    return {
        "boards": size,
        "win": float(win.mean()),
        "loss": float(loss.mean()),
        "undecided": float((~win).mean() - loss.mean()),
        "win_count": int(win.sum()),
        "loss_count": int(loss.sum()),
        "undecided_count": int((~win & ~loss).sum()),
    }


def summarize(result, monster_ids, boss=None):
    winner = result["winner"]
    summary = {
        "boards": int(winner.size),
        "win": float((winner == 0).mean()),
        "loss": float((winner == 1).mean()),
        "undecided": float((winner != 0).mean() - (winner == 1).mean()),
        "undecided_explicit": float((winner == -1).mean() + (winner == 2).mean()),
        "mean_rounds": float(result["round"].mean()),
        "mean_hp_differential": float((result["player_hp_frac"] - result["enemy_hp_frac"]).mean()),
    }
    beaten, present = set(), set()
    per_monster_rows = {}
    for row_idx, (row, win) in enumerate(zip(monster_ids, winner)):
        for mid in np.unique(row[1:]):
            if mid <= 0:
                continue
            present.add(int(mid))
            per_monster_rows.setdefault(int(mid), []).append(row_idx)
            if win == 0:
                beaten.add(int(mid))
    summary["mobs_present"] = len(present)
    summary["mobs_beaten"] = len(beaten)
    summary["mobs_never_beaten"] = sorted(present - beaten)
    # Per-monster (per enemy species on the board) and boss/non-boss splits,
    # board-paired exactly like the headline rates: a board counts once for
    # each distinct enemy it carries, and once in its boss class.
    summary["per_monster"] = {
        str(mid): _outcome_rates(winner[np.asarray(rows, dtype=int)])
        for mid, rows in sorted(per_monster_rows.items())
    }
    if boss is not None:
        boss_board = np.asarray(boss).astype(bool).any(axis=1)
    else:
        boss_board = np.zeros(int(winner.size), dtype=bool)
    summary["boss_boards"] = _outcome_rates(winner[boss_board])
    summary["nonboss_boards"] = _outcome_rates(winner[~boss_board])
    if "obs_width" in result:
        summary["obs_width"] = list(result["obs_width"])
    if "layout" in result:
        summary["layout"] = list(result["layout"])
    return summary


def paired(a, b, iterations=4000, seed=7):
    """Paired bootstrap on the win-rate gap plus McNemar's discordant counts."""
    rng = np.random.default_rng(seed)
    n = int(a["winner"].size)
    a_win = (a["winner"] == 0).astype(float)
    b_win = (b["winner"] == 0).astype(float)
    gap = float(a_win.mean() - b_win.mean())
    draws = []
    for _ in range(iterations):
        idx = rng.integers(0, n, n)
        draws.append(float(a_win[idx].mean() - b_win[idx].mean()))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "win_rate_gap": gap,
        "bootstrap95": [float(lo), float(hi)],
        "mcnemar_a_win_b_not": int(((a["winner"] == 0) & (b["winner"] != 0)).sum()),
        "mcnemar_b_win_a_not": int(((b["winner"] == 0) & (a["winner"] != 0)).sum()),
        "undecided_gap": float((a["winner"] != 0).mean() - (b["winner"] != 0).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", required=True)
    ap.add_argument("--policy", action="append", required=True,
                    help="name=checkpoint.pkl (repeatable; first is the reference)")
    ap.add_argument("--arms", default="greedy")
    ap.add_argument("--opponent", default="heuristic", choices=["heuristic", "random"])
    ap.add_argument("--board-count", type=int, default=512)
    ap.add_argument("--seed", type=int, default=991)
    ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--max-rounds", type=int, default=24)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = Config(max_rounds=args.max_rounds, sequential_casts=args.sequential)
    spec, tables, monster_ids = load_boards(Path(args.boards), args.board_count)
    steps = 4 * cfg.max_rounds * cfg.n_actors
    report = {"boards_path": args.boards, "opponent": args.opponent,
              "sequential_casts": args.sequential, "max_rounds": args.max_rounds,
              "damage": "deterministic (numpy backend: stochastic_damage needs jax)",
              "arms": {}}
    for arm in args.arms.split(","):
        results = {}
        for i, item in enumerate(args.policy):
            name, path = item.split("=", 1)
            params, saved_cfg = load_params_config(Path(path))
            params = as_xp(params)
            try:
                _view, layout, _admission = policy_view(params, spec, tables, cfg)
            except ValueError as exc:
                raise SystemExit(f"policy {name} ({path}) refused: {exc}") from exc
            started = time.time()
            result = rollout(params, spec, tables, cfg, args.opponent, arm,
                             seed=args.seed + i, steps=steps)
            results[name] = result
            report["arms"].setdefault(arm, {})[name] = {
                "checkpoint": path, "seconds": round(time.time() - started, 1),
                "admitted_layout": [bool(v) for v in layout],
                **summarize(result, monster_ids, boss=spec.get("boss"))}
            print(f"[{arm}] {name}: {json.dumps(report['arms'][arm][name])[:240]}", flush=True)
        reference = args.policy[0].split("=", 1)[0]
        for name in results:
            if name == reference:
                continue
            report["arms"][arm][f"paired:{name}-minus-{reference}"] = paired(
                results[name], results[reference])
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
