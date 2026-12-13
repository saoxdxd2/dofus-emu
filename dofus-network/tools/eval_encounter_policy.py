"""Shadow evaluation: trained encounter policy vs heuristic baseline.

Both arms play the SAME held-out generated encounters (generator seed
differs from training) in combat.encounter.env: player team = policy
(argmax) or heuristic, enemy team = heuristic. Win rates compared paired
by encounter. This is still simulation — live A/B remains the final gate.

Run: PYTHONPATH=/tmp/opencode/pylibs python3 tools/eval_encounter_policy.py \
       --checkpoint /tmp/opencode/enc_train_out/encounter_policy_gen.pkl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.encounter import model as enc_model  # noqa: E402
from combat.encounter.checkpoint import load_params_config  # noqa: E402
from combat.encounter.env import (action_masks, initial_state, observe,  # noqa: E402
                                  step)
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
    # target distribution of the chosen spell, per actor
    B, N = spell.shape
    chosen_logits = np.take_along_axis(out["target"], spell[:, :, None, None], axis=2)[:, :, 0, :]
    chosen_mask = np.take_along_axis(masks["target"], spell[:, :, None, None], axis=2)[:, :, 0, :]
    target = np.argmax(np.where(chosen_mask, chosen_logits, neg), axis=-1)
    target = np.where(spell < cfg.spells, target, 0)
    return {"move": move, "spell": spell, "target": target}


def rollout(params, tables, spec, cfg, player_arm: str):
    state = initial_state(spec, tables, cfg)
    n = cfg.n_actors
    for _ in range(cfg.max_rounds * 2 + 2):
        if bool(np.all(state["done"])):
            break
        masks_team = state["team"][0] == state["acting_team"][:, None]
        acts = {"move": np.ones_like(state["hp"], dtype=np.int32),
                "spell": np.full_like(state["hp"], cfg.spells, dtype=np.int32),
                "target": np.zeros_like(state["hp"], dtype=np.int32)}
        heur = heuristic_actions(state, tables, cfg)
        if player_arm == "policy" and int(state["acting_team"][0]) == 0:
            pol = policy_actions(params, state, tables, cfg)
            for k in acts:
                acts[k] = np.where(masks_team, pol[k], acts[k])
        else:
            for k in acts:
                acts[k] = np.where(masks_team, heur[k], acts[k])
        state = step(state, acts, tables, cfg)
    return np.asarray(state["winner"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/game_graph/encounters_heldout.npz"))
    args = ap.parse_args()
    params, cfg = load_params_config(Path(args.checkpoint))
    d = np.load(args.data, allow_pickle=True)
    tables = {k: d[k] for k in TABLE_KEYS}
    spec = {k: d[k] for k in SPEC_KEYS if k in d.files}
    groups = np.asarray(d["group"])

    results = {}
    for arm in ("policy", "heuristic"):
        winner = rollout(params, tables, spec, cfg, arm)
        results[arm] = {
            "win_rate": round(float(np.mean(winner == 0)), 4),
            "draw_rate": round(float(np.mean(winner == 2)), 4),
            "by_group": {int(g): round(float(np.mean(winner[groups == g] == 0)), 4)
                         for g in sorted(set(groups.tolist()))},
        }
        print(arm, results[arm], flush=True)
    report = {"checkpoint": args.checkpoint, "data": args.data,
              "n_encounters": int(len(groups)), "arms": results,
              "policy_minus_heuristic_win": round(
                  results["policy"]["win_rate"] - results["heuristic"]["win_rate"], 4)}
    out = ROOT / "data/game_graph/encounter_shadow_eval.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
