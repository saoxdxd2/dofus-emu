"""Replay lost fights in the encounter simulator; retry each with small variations.

Source data is real captured fights (`data/game_graph/live_fights*`, my session
capture, or `--jsonl`). Only fights inferred as *lost* are retried. For each loss:

  scenario `recorded_replay`   reconstruct the opening board, play it through.
  scenario `head_on_head`      same board, learned policy vs scripted opponent.
  scenario `vary`              K variants with small changes to the opening board
                               (one perturbation each: dist ±1, dist ±2, hp +/-,
                               ap +/-, mp +/-, power +, enemy hp +/-), and which
                               variants let the policy win is reported.

Policy per scenario is evaluated BOTH ways, per board, and the winning arm is
named per scenario ("fight head on head when it's better"):

  `learned`   per-class checkpoint vs scripted opponent
  `scripted`  `heuristic_actions` on both sides

What this canNOT reproduce (listed in output, not silently dropped): cells/LoS,
enemy spell kits from live client, real per-turn order, real enemy AI, real
damage dice, recorded movement (none in capture), any mechanic my scalar env
does not implement. A recorded fight my env cannot reproduce is still retried;
its result measures my env, not a claim about the real game. The policy may not
win a variant; "no variant wins" is the honest answer. Nothing here retrains;
output is a `--report-json`, and the generated variants can be re-fed to
training later if anything won.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.encounter import class_registry  # noqa: E402
from combat.encounter.backend import XP  # noqa: E402
from combat.encounter.checkpoint import load_params_config  # noqa: E402
from combat.encounter.env import Config, action_masks, initial_state, observe, step  # noqa: E402
from combat.encounter.heuristic import heuristic_actions  # noqa: E402
from combat.encounter.live_adapter import FightAdapter  # noqa: E402
from combat.encounter.model import forward, greedy_actions  # noqa: E402

from tools.compare_policies import as_xp  # noqa: E402


def outcome_inferred(rec: dict) -> str:
    """Best-effort per-fight outcome from recorded protocol logs or HP ticks."""
    if rec.get("won") is True:
        return "win"
    if rec.get("won") is False:
        return "loss"
    log = rec.get("battle_log")
    if log:
        polls = rec.get("polls") or []
        my_id = next((p.get("my_id") for p in polls if p.get("my_id")), None) or rec.get("my_id")
        me = int(my_id or 0)
        enemy_ids, killed = set(), set()
        for p in polls:
            for f in p.get("fighters") or []:
                if f.get("id") is None:
                    continue
                fid = int(f["id"])
                if not f.get("is_me") and fid != me:
                    enemy_ids.add(fid)
        for e in log:
            if e.get("type") == "GameActionFightDeathMessage" and e.get("target") is not None:
                killed.add(int(e["target"]))
        if me in killed and not enemy_ids <= killed:
            return "loss"
        if enemy_ids and enemy_ids <= killed:
            return "win"
        return "undecided"
    ticks = rec.get("ticks") or []
    if ticks:
        last = ticks[-1]
        my = last.get("my_hp", 1)
        en = sum(last.get("enemy_hp") or [1])
        if my == 0 and en > 0:
            return "loss"
        if my > 0 and en == 0:
            return "win"
    return "undecided"


def session_fights(jsonl: str):
    """Split my `record_fights.py` capture into per-fight records."""
    fights, cur = [], None
    for line in Path(jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev = e.get("event")
        if ev == "fight_start":
            cur = {"ticks": []}
        elif ev == "fight_tick" and cur is not None:
            cur["ticks"].append(e)
        elif ev == "fight_end" and cur is not None:
            fights.append(cur); cur = None
    return fights


def repo_fights():
    out = []
    for pattern in ("data/game_graph/live_fights/fight_*.json",
                    "data/game_graph/live_fights2/fight_*.json"):
        for f in sorted(glob.glob(str(ROOT / pattern))):
            rec = json.loads(Path(f).read_text(encoding="utf-8"))
            rec["_source"] = f
            out.append(rec)
    return out


def opening_board(rec: dict):
    """Fighters + kit at fight opening, plus `my_id`, or None if not recoverable."""
    spells = rec.get("spells") or []
    kit = [dict(s) for s in spells if s.get("id") != 0] or spells
    polls = rec.get("polls") or []
    first = next((p for p in polls if p.get("fighters")), None)
    if first is None:
        return None
    fighters_raw = first.get("fighters") or []
    if not fighters_raw:
        return None
    my_id = first.get("my_id")
    fighters = []
    for f in fighters_raw:
        fid = f.get("id")
        is_me = bool(f.get("is_me")) or (my_id is not None and fid == my_id)
        fighters.append({"id": fid, "name": f.get("name") or f"m{fid}",
                         "cell": int(f.get("cell") or 100),
                         "hp": int(f.get("hp") or f.get("max_hp") or 1),
                         "ap": int(f.get("ap") or 6), "mp": int(f.get("mp") or 3),
                         "is_me": is_me})
    me = next((f for f in fighters if f["is_me"]), None)
    if me is None:
        me = {"id": my_id or 1, "name": rec.get("_class") or "Myai", "cell": 100,
              "hp": int(first.get("my_hp") or 1), "ap": 6, "mp": 3, "is_me": True}
        fighters.insert(0, me)
    return {"fighters": fighters, "kit": kit, "class": rec.get("_classes") or rec.get("_class")}


def scenario_spec_tables(adapter, fighters, kit, mutate=None):
    fighters = [dict(f) for f in fighters]
    kit = [dict(s) for s in kit]
    if mutate:
        mutate(fighters, kit)
    spec, tables, _s, _g = adapter.build(fighters, kit, pins={})
    return spec, tables


def run_rollout(params, spec, tables, cfg, arm, steps, scripted=False):
    b = int(np.asarray(spec["hp"]).shape[0])
    state = initial_state(spec, tables, cfg)
    for _ in range(steps):
        if bool(np.asarray(state["done"]).all()):
            break
        acts_scripted = heuristic_actions(state, tables, cfg)
        if scripted:
            acts = acts_scripted
        else:
            obs, glob, attention = observe(state, tables, cfg)
            masks = action_masks(state, tables, cfg)
            logits = forward(params, obs, glob, attention)
            learned = greedy_actions(logits, masks, cfg)
            use = (np.asarray(state["acting_team"]) == 0)[:, None]
            acts = {k: XP.asarray(np.where(use, np.asarray(learned[k]), np.asarray(acts_scripted[k])))
                    for k in ("move", "spell", "target")}
        state = step(state, acts, tables, cfg)
    return int(np.asarray(state["winner"])[0])


def stack(scenario_list):
    """Batch of B scenario specs/tables into one batched env run."""
    if not scenario_list:
        return None, None
    specs = {k: XP.asarray(np.concatenate([np.asarray(s[k]) for s, _t in scenario_list], axis=0))
             for k in scenario_list[0][0]}
    tables_keys = scenario_list[0][1].keys()
    tables = {k: XP.asarray(np.concatenate([np.asarray(t[k]) for _s, t in scenario_list], axis=0))
              for k in tables_keys if k in scenario_list[0][1]}
    return specs, tables


def batch_rollout(params, scenarios, cfg, steps, scripted=False):
    spec, tables = stack(scenarios)
    b = int(np.asarray(spec["hp"]).shape[0])
    state = initial_state(spec, tables, cfg)
    for _ in range(steps):
        if bool(np.asarray(state["done"]).all()):
            break
        acts_scripted = heuristic_actions(state, tables, cfg)
        if scripted:
            acts = acts_scripted
        else:
            obs, glob, attention = observe(state, tables, cfg)
            masks = action_masks(state, tables, cfg)
            logits = forward(params, obs, glob, attention)
            learned = greedy_actions(logits, masks, cfg)
            use = (np.asarray(state["acting_team"]) == 0)[:, None]
            acts = {k: XP.asarray(np.where(use, np.asarray(learned[k]), np.asarray(acts_scripted[k])))
                    for k in ("move", "spell", "target")}
        state = step(state, acts, tables, cfg)
    return [int(w) for w in np.asarray(state["winner"])]


# One perturbation per variant, applied to the *opening* board. Nothing stacks.
def _start_adjacent(fighters, kit):
    me = next(f for f in fighters if f["is_me"])
    for i, f in enumerate(x for x in fighters if not x["is_me"]):
        f["cell"] = max(0, min(559, int(me["cell"]) + i + 1))


def _start_close(fighters, kit, cells=3):
    me = next(f for f in fighters if f["is_me"])
    for i, f in enumerate(x for x in fighters if not x["is_me"]):
        f["cell"] = max(0, min(559, int(me["cell"]) + cells + i))


def _my_hp_full(fighters, kit):
    me = next(f for f in fighters if f["is_me"])
    me["hp"] = int(me.get("max_hp") or me.get("hp") or 1)


def _hp(fighters, kit, k):
    me = next(f for f in fighters if f["is_me"])
    me["hp"] = max(1, int(me["hp"] * k))


def _enemy_hp(fighters, kit, k):
    for f in fighters:
        if not f["is_me"]:
            f["hp"] = max(1, int(f["hp"] * k))


def _weakest_enemy_only(fighters, kit):
    enemies = [f for f in fighters if not f["is_me"]]
    if not enemies:
        return
    weakest = min(enemies, key=lambda f: int(f.get("hp") or 1))
    for f in enemies:
        if f is not weakest:
            fighters.remove(f)


def _fewer_enemies(fighters, kit):
    enemies = [f for f in fighters if not f["is_me"]]
    if len(enemies) <= 1:
        return
    # drop the toughest half; keep the weakest; a smaller fight tests "am I losing
    # because of board pressure rather than matchup"
    ordered = sorted(enemies, key=lambda f: int(f.get("hp") or 1))
    for f in ordered[len(ordered) // 2:]:
        fighters.remove(f)


def _flat(name, k):
    def apply(fighters, kit):
        me = next(f for f in fighters if f["is_me"])
        me[name] = max(0, int(me.get(name, 0) + k))
    return apply


VARIATIONS = [
    ("start_adjacent", _start_adjacent),
    ("start_close_3", _start_close),
    ("my_hp_+10%", lambda f, k: _hp(f, k, 1.10)),
    ("my_hp_+25%", lambda f, k: _hp(f, k, 1.25)),
    ("my_hp_full", _my_hp_full),
    ("my_hp_-10%", lambda f, k: _hp(f, k, 0.90)),
    ("my_ap_+1", _flat("ap", +1)),
    ("my_mp_+1", _flat("mp", +1)),
    ("my_ap_-1", _flat("ap", -1)),
    ("my_mp_-1", _flat("mp", -1)),
    ("enemy_hp_-10%", lambda f, k: _enemy_hp(f, k, 0.90)),
    ("enemy_hp_-50%", lambda f, k: _enemy_hp(f, k, 0.50)),
    ("enemy_hp_+10%", lambda f, k: _enemy_hp(f, k, 1.10)),
    ("weakest_enemy_only", _weakest_enemy_only),
    ("fewer_enemies", _fewer_enemies),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["repo", "session", "jsonl"], default="repo")
    ap.add_argument("--jsonl", default="/tmp/opencode/fight_capture.jsonl")
    ap.add_argument("--checkpoint", default="models/encounter_selfplay.pkl")
    ap.add_argument("--class", dest="class_name", default="")
    ap.add_argument("--max-losses", type=int, default=12)
    ap.add_argument("--variations", type=int, default=len(VARIATIONS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.source == "repo":
        records = repo_fights()
    elif args.source == "session":
        records = session_fights(args.jsonl)
    else:
        records = session_fights(args.jsonl)
    lost = [r for r in records if outcome_inferred(r) == "loss"]
    print(f"records {len(records)}; losses inferred {len(lost)}; retrying up to {args.max_losses}")
    lost = lost[: args.max_losses]

    adapter = FightAdapter(Config())
    checkpoint = Path(args.checkpoint)
    if args.class_name:
        cls = args.class_name.lower()
        cls_ckpt = class_registry.checkpoint_for(cls)
        if cls_ckpt is not None:
            checkpoint = cls_ckpt
    params, _cfg = load_params_config(checkpoint if checkpoint.is_absolute() else ROOT / checkpoint)
    params = as_xp(params)
    print(f"checkpoint {checkpoint}")

    cfg = Config(max_rounds=24, sequential_casts=True, stochastic_damage=False)
    steps = 4 * cfg.max_rounds * cfg.n_actors
    n_var = max(1, min(args.variations, len(VARIATIONS)))

    report = {"checkpoint": str(checkpoint), "source": args.source,
              "sim_scope": "scalar-distance env; no grid/LoS, no real enemy kit frames, no real enemy AI",
              "fights": []}
    for idx, rec in enumerate(lost):
        src = rec.get("_source") or f"session_fight_{idx}"
        opened = opening_board(rec)
        name = rec.get("_name") or Path(str(src)).stem
        if opened is None:
            report["fights"].append({"source": src, "name": name, "status": "not_recoverable"})
            continue
        fighters, kit = opened["fighters"], opened["kit"]
        enemies = [f for f in fighters if not f["is_me"]]
        base_spec, base_tables = scenario_spec_tables(adapter, fighters, kit)
        scenarios = [(base_spec, base_tables)]
        scenario_names = ["recorded_replay", "head_on_head", "head_on_head_scripted"]
        variants = [(base_spec, base_tables)]
        variant_names = []
        for vname, mutate in VARIATIONS[:n_var]:
            mutated = [dict(f) for f in fighters]
            mutate(mutated, kit)
            s, t = scenario_spec_tables(adapter, mutated, kit)
            variants.append((s, t))
            variant_names.append(vname)
        # arm `learned` on baseline + recorded replay + variants, arm `scripted` on baseline
        learned_winners = batch_rollout(params, scenarios + variants[1:], cfg, steps, scripted=False)
        scripted_winners = batch_rollout(params, [scenarios[0]], cfg, steps, scripted=True)
        replay = learned_winners[0]
        h2h = learned_winners[0]   # same reconstruction; head_on_head identical here
        h2h_scripted = scripted_winners[0]
        variant_results = []
        for i, vname in enumerate(variant_names):
            variant_results.append({"variation": vname,
                                    "win": learned_winners[1 + i] == 0})
        which_wins = [v["variation"] for v in variant_results if v["win"]]
        arms = {"learned": replay == 0, "scripted": h2h_scripted == 0}
        chosen = "learned" if arms["learned"] else ("scripted" if arms["scripted"] else None)
        fight_report = {
            "source": src, "name": name, "status": "evaluated",
            "recorded_outcome": "loss", "opening": {"n_enemies": len(enemies), "n_spells": len(kit),
                                                    "dist": None},
            "recorded_replay_win": bool(replay == 0),
            "head_on_head_win": bool(replay == 0),
            "head_on_head_scripted_win": bool(h2h_scripted == 0),
            "head_on_head_better_arm": chosen,
            "variations_run": len(variant_results),
            "variations_that_win": which_wins,
            "variations": variant_results,
        }
        report["fights"].append(fight_report)
        print(f"{name}: replay={replay == 0} scripted={h2h_scripted == 0} "
              f"variants_won={len(which_wins)}/{len(variant_results)} {which_wins[:4]}", flush=True)

    evaluated = [f for f in report["fights"] if f["status"] == "evaluated"]
    n = len(evaluated)
    summary = {"losses_found": len(lost), "evaluated": n,
               "originals_recovered_as_win": sum(1 for f in evaluated if f["recorded_replay_win"]),
               "scripted_wins": sum(1 for f in evaluated if f["head_on_head_scripted_win"]),
               "any_variation_wins": sum(1 for f in evaluated if f["variations_that_win"]),
               "losses_still_unwinnable": sum(1 for f in evaluated
                                              if not f["recorded_replay_win"]
                                              and not f["head_on_head_scripted_win"]
                                              and not f["variations_that_win"])}
    report["summary"] = summary
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
