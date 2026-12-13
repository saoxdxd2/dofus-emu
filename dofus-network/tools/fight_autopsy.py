"""Per-fight loss autopsy: where does the current policy never win, and is it
boss mechanics?

Runs the checkpoint (argmax policy) or the heuristic over an encounter set and
reports, per enemy mob: boards/wins/losses, how close losses get (enemy HP
left), and which spell mechanics (effect descriptions from the game's own
Effects table) the never-beaten mobs carry. A mechanic that appears mostly in
lost fights is a candidate for a counter-mechanic, not more iterations.

Run: PYTHONPATH=/tmp/opencode/pylibs python3 tools/fight_autopsy.py \
       --checkpoint models/encounter_selfplay.pkl \
       --data kaggle/encounter_training/dataset/enc_sram_real.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPO = ROOT.parent
GG = ROOT / "data/game_graph"

from combat.encounter import model as enc_model  # noqa: E402
from combat.encounter.checkpoint import load_params_config  # noqa: E402
from combat.encounter.env import action_masks, initial_state, observe, step  # noqa: E402
from combat.encounter.heuristic import heuristic_actions  # noqa: E402

TABLE_KEYS = ("spell_ap", "spell_damage", "spell_heal", "spell_rmin", "spell_rmax",
              "spell_element", "spell_ally")
SPEC_KEYS = ("hp", "max_hp", "ap_max", "mp_max", "power", "res", "dist",
             "initiative", "alive", "first_team",
             # Tackle columns (w49-tackleadmit2): optional [B,N] keys env
             # presence-gates on; legacy packs carry neither.
             "tackle_block", "tackle_evade")


def policy_actions(params, state, tables, cfg):
    obs, glob, attn = observe(state, tables, cfg)
    out = enc_model.forward(params, obs, glob, attn)
    masks = action_masks(state, tables, cfg)
    neg = -1.0e9
    move = np.argmax(np.where(masks["move"], out["move"], neg), axis=-1)
    spell = np.argmax(np.where(masks["spell"], out["spell"], neg), axis=-1)
    chosen_logits = np.take_along_axis(out["target"], spell[:, :, None, None], axis=2)[:, :, 0, :]
    chosen_mask = np.take_along_axis(masks["target"], spell[:, :, None, None], axis=2)[:, :, 0, :]
    target = np.argmax(np.where(chosen_mask, chosen_logits, neg), axis=-1)
    target = np.where(spell < cfg.spells, target, 0)
    return {"move": move, "spell": spell, "target": target}


def rollout(params, tables, spec, cfg, arm: str):
    """Whole batch to completion; returns final winner/round/hp arrays."""
    state = initial_state(spec, tables, cfg)
    for _ in range(cfg.max_rounds * 2 + 2):
        if bool(np.all(state["done"])):
            break
        masks_team = state["team"][0] == state["acting_team"][:, None]
        acts = {"move": np.ones_like(state["hp"], dtype=np.int32),
                "spell": np.full_like(state["hp"], cfg.spells, dtype=np.int32),
                "target": np.zeros_like(state["hp"], dtype=np.int32)}
        heur = heuristic_actions(state, tables, cfg)
        if arm == "policy" and int(state["acting_team"][0]) == 0:
            pol = policy_actions(params, state, tables, cfg)
            for k in acts:
                acts[k] = np.where(masks_team, pol[k], acts[k])
        else:
            for k in acts:
                acts[k] = np.where(masks_team, heur[k], acts[k])
        state = step(state, acts, tables, cfg)
    return {k: np.asarray(state[k]) for k in ("winner", "round", "hp", "max_hp")}


def load_monsters():
    out = {}
    p = GG / "monsters.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[int(r["monster_id"])] = r
    return out


def load_spell_mechanics():
    """spell_id -> {effect_description: count} over all levels/effects."""
    effects_raw = json.loads((REPO / "recon/static/raw/class_Effects.json").read_text(encoding="utf-8"))
    names = {int(k): (v.get("descriptionId") or f"effect{k}") for k, v in effects_raw.items()}
    out = {}
    for line in (GG / "spells.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sp = json.loads(line)
        mech = defaultdict(int)
        for lv in sp.get("levels") or []:
            for eff in (lv.get("effects") or []) + (lv.get("critical_effects") or []):
                eid = eff.get("effect_id")
                try:
                    eid = int(eid)
                except (TypeError, ValueError):
                    continue
                mech[names.get(eid, f"effect{eid}")] += 1
        out[int(sp["spell_id"])] = dict(mech)
    return out


def mob_mechanics(monster, spell_mech):
    mech = {}
    for sid in monster.get("spell_ids") or []:
        for desc, n in (spell_mech.get(int(sid)) or {}).items():
            mech[desc] = mech.get(desc, 0) + n
    return mech


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--arm", choices=("policy", "heuristic"), default="policy")
    ap.add_argument("--out", default=str(GG / "fight_autopsy.json"))
    args = ap.parse_args()

    params, cfg = load_params_config(Path(args.checkpoint))
    d = np.load(args.data, allow_pickle=True)
    tables = {k: jnp.asarray(d[k]) for k in TABLE_KEYS}
    spec = {k: jnp.asarray(d[k]) for k in SPEC_KEYS if k in d.files}
    monster_ids = np.asarray(d["monster_id"])
    n_boards = monster_ids.shape[0]

    final = rollout(params, tables, spec, cfg, args.arm)
    winner = final["winner"]
    rounds = final["round"]
    hp = final["hp"]
    max_hp = np.maximum(final["max_hp"], 1.0)
    player_hp_left = (hp[:, : cfg.allies] / max_hp[:, : cfg.allies]).sum(axis=1) / cfg.allies
    enemy_hp_left = (hp[:, cfg.allies:] / max_hp[:, cfg.allies:]).sum(axis=1) / np.maximum(
        np.asarray(spec["alive"])[:, cfg.allies:].sum(axis=1), 1.0)

    monsters = load_monsters()
    spell_mech = load_spell_mechanics()

    per_mob = defaultdict(lambda: {"boards": 0, "wins": 0, "draws": 0,
                                   "enemy_hp_left_sum": 0.0, "rounds_sum": 0.0})
    board_mobs = []
    board_mechs = []
    for b in range(n_boards):
        mids = [int(m) for m in monster_ids[b, cfg.allies:] if int(m) > 0]
        board_mobs.append(mids)
        mechs = set()
        for mid in mids:
            mon = monsters.get(mid) or {}
            mechs.update(mob_mechanics(mon, spell_mech))
            row = per_mob[mid]
            row["boards"] += 1
            row["wins"] += int(winner[b] == 0)
            row["draws"] += int(winner[b] == 2)
            row["enemy_hp_left_sum"] += float(enemy_hp_left[b])
            row["rounds_sum"] += float(rounds[b])
        board_mechs.append(mechs)

    mob_rows = []
    for mid, row in per_mob.items():
        mon = monsters.get(mid) or {}
        n = row["boards"]
        mob_rows.append({
            "monster_id": mid,
            "name": mon.get("name_id"),
            "is_boss": bool(mon.get("is_boss") or mon.get("is_mini_boss")),
            "boards": n,
            "wins": row["wins"],
            "win_rate": row["wins"] / n,
            "draws": row["draws"],
            "never_beaten": row["wins"] == 0,
            "avg_enemy_hp_left": row["enemy_hp_left_sum"] / n,
            "avg_rounds": row["rounds_sum"] / n,
            "mechanics": mob_mechanics(mon, spell_mech),
        })
    mob_rows.sort(key=lambda r: (r["never_beaten"], -r["boards"]), reverse=True)

    mech_rows = []
    all_mechs = sorted({m for ms in board_mechs for m in ms})
    for mech in all_mechs:
        with_m = np.array([mech in ms for ms in board_mechs])
        n_with = int(with_m.sum())
        if n_with < 10 or n_with == n_boards:
            continue
        win_with = float((winner[with_m] == 0).mean())
        win_without = float((winner[~with_m] == 0).mean())
        mech_rows.append({"mechanic": mech, "boards": n_with,
                          "win_with": win_with, "win_without": win_without,
                          "lift": win_without - win_with})
    mech_rows.sort(key=lambda r: -r["lift"])

    never = [r for r in mob_rows if r["never_beaten"]]
    summary = {
        "checkpoint": args.checkpoint, "data": args.data, "arm": args.arm,
        "boards": n_boards,
        "win_rate": float((winner == 0).mean()),
        "draw_rate": float((winner == 2).mean()),
        "avg_rounds": float(rounds.mean()),
        "mobs_seen": len(mob_rows),
        "mobs_never_beaten": len(never),
        "bosses_never_beaten": sum(1 for r in never if r["is_boss"]),
        "never_beaten": never[:40],
        "mechanic_loss_correlation": mech_rows[:30],
        "per_mob": mob_rows,
    }
    out = Path(args.out)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("boards", "win_rate", "draw_rate", "mobs_seen",
                       "mobs_never_beaten", "bosses_never_beaten")}, indent=2))
    print("\nTop never-beaten mobs (boards, avg enemy HP left, mechanics):")
    for r in never[:12]:
        mechs = sorted(r["mechanics"], key=r["mechanics"].get, reverse=True)[:4]
        print(f"  {r['name']} (id {r['monster_id']}, boss={r['is_boss']}): "
              f"{r['boards']} boards, enemy_hp_left={r['avg_enemy_hp_left']:.2f}, "
              f"rounds={r['avg_rounds']:.1f} | {', '.join(mechs)}")
    print("\nMechanics most correlated with losing:")
    for r in mech_rows[:12]:
        print(f"  {r['mechanic'][:80]}: win {r['win_with']:.2f} with vs "
              f"{r['win_without']:.2f} without (n={r['boards']})")
    print("wrote", out)
    return 0





if __name__ == "__main__":
    sys.exit(main())
