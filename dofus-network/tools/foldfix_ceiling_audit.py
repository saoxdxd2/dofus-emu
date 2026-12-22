"""Kit ceiling audit for the folded regime (w49-foldfix).

For every class present in the shipped boss packs, emit:
non_weapon_dmg_slots, repeatable_dpr_folded (theoretical, AP-only),
cooldown_realistic_dpr (min_cast_interval / global_cooldown /
max_cast_per_turn respected, 5797-minint3 pattern), and
worst_boss_ttk_rounds against the worst measurable team in that
class's shipped boss pack.

Folded damage per spell (documented static approximation of the
per-board sampled subset): sum_e dmg_elem[e] * (100 + elem_stat[e] +
power)/100 + fixed150, with elem_stat = 1500 on the kit-dominant
damage element only (the mono board sampling that element; real packs
sample per board, so this is the kit's best mono board, not an average),
power = 150, neutral priced through the earth slot (folds iff the
dominant element is earth). Resistances: the boss slot's per-element
resists from the
pack board, applied pre-flat per element; the flat 150 takes the
primary slot's resist. Adds take the boss slot's resists (documented
approximation). Boards whose boss resists zero the folded line entirely
(res >= 100 on every damaging element) are counted unkillable and
excluded from the worst; a class with no measurable board fails.

Gate (exit 1): any class with non_weapon_dmg_slots == 0, or
worst_boss_ttk_rounds > 35, or no measurable boss board.

Run: python3 tools/foldfix_ceiling_audit.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from combat.encounter.env import Config  # noqa: E402
from combat.encounter.live_adapter import (  # noqa: E402
    FightAdapter, _expanded_level_row, _level_resolver_for,
    _rank_damage, expected_damage_by_elem, spell_row_from_level)

DATASET = ROOT / "kaggle" / "encounter_training" / "dataset"
ELEMENT = 1500.0
POWER = 150.0
FIXED = 150.0
AP_PER_TURN = 12.0
MAX_CASTS = 4
TTK_GATE = 35.0


def _load_generator():
    spec = importlib.util.spec_from_file_location("foldfix_gen", ROOT / "tools" / "generate_encounters.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _class_kit(adapter, gen, class_name, level=150):
    """GE-shaped kit: breed book at `level` + harvested weapon row,
    player_kit_pins (post-gate/floor), apply_pins top-4."""
    breeds = [json.loads(l) for l in
              (ROOT / "data" / "game_graph" / "breeds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    breed = next(b for b in breeds if class_name.lower() in str(b.get("name") or "").lower())
    by_spell = {}
    for line in (ROOT / "data" / "game_graph" / "spells.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sp = json.loads(line)
        if sp["spell_id"] == 0:
            by_spell[0] = sp
            continue
        if int(sp["spell_id"]) in (breed.get("spells") or []):
            by_spell[sp["spell_id"]] = sp
    rows = []
    for sid in breed.get("spells") or []:
        sp = by_spell.get(sid)
        if not sp or not sp.get("levels"):
            continue
        elig = [lv for lv in sp["levels"] if (lv.get("min_player_level") or 0) <= level]
        lv = (max(elig, key=lambda x: x.get("min_player_level") or 0)
              if elig else sp["levels"][0])
        rows.append({"id": sid, "level": 1, "spell_level_id": lv["level_id"],
                     "ap_cost": lv.get("ap_cost"), "min_range": lv.get("min_range"),
                     "range": lv.get("range")})
    first = json.loads(sorted((ROOT / "data" / "game_graph" / "live_fights").glob("fight_*.json"))[0].read_text(encoding="utf-8"))
    weapon = next((dict(s) for s in first.get("spells") or []
                   if s.get("is_weapon") or s.get("id") == 0), None)
    if weapon is not None and all(r["id"] != 0 for r in rows):
        rows.append(dict(weapon))
    pins = adapter.player_kit_pins(rows)
    resolver = _level_resolver_for(adapter.levels)
    ranked = []
    for sp in rows:
        lv = adapter.levels.get(sp.get("spell_level_id"))
        if lv:
            r = spell_row_from_level(_expanded_level_row(lv, resolver), None)
            ranked.append((r["spell_id"], _rank_damage(r)))
    by_id = dict(ranked)
    rest = sorted((s for s in by_id if s not in pins), key=lambda s: -by_id[s])
    kit_ids = (list(pins) + rest)[:adapter.cfg.spells]
    trio = gen._class_elements(class_name)
    spells = []
    for sid in kit_ids:
        row = next(r for r in rows if r["id"] == sid)
        lv = adapter.levels.get(row.get("spell_level_id"))
        if lv is None:
            continue
        lvx = _expanded_level_row(lv, resolver)
        vec, _heal, _mn, _mx = expected_damage_by_elem(lvx, None, resolver)
        spells.append({
            "sid": int(sid),
            "ap": float(lv.get("ap_cost") or 0),
            "vec": [float(v) for v in vec],
            "minint": float(lv.get("min_cast_interval") or 0),
            "gcd": float(lv.get("global_cooldown") or 0),
            "max_turn": float(lv.get("max_cast_per_turn") or 0),
        })
    # Kit-dominant damage element (env order tie-break, neutral excluded
    # as a build element): the mono board this audit prices.
    totals = [0.0] * 5
    for sp in spells:
        for e in range(1, 5):
            totals[e] += sp["vec"][e]
    primary = max(range(1, 5), key=lambda e: totals[e])
    if totals[primary] <= 0.0:
        primary = gen.ELEMENT_INDEX[trio[0]]
    for sp in spells:
        sp["primary"] = primary
    return kit_ids, spells, trio, primary


def _folded(spell, res=None):
    """Folded damage vs optional resist vec [5] (None = res 0)."""
    total = 0.0
    for e in range(5):
        dmg = spell["vec"][e]
        if dmg <= 0:
            continue
        eff_e = 1 if e == 0 else e
        stat = ELEMENT if eff_e == spell["primary"] else 0.0
        priced = dmg * (100.0 + stat + POWER) / 100.0
        r = 0.0 if res is None else float(res[e])
        total += priced * max(0.0, 1.0 - r / 100.0)
    if total > 0:
        r = 0.0 if res is None else float(res[spell["primary"]])
        total += FIXED * max(0.0, 1.0 - r / 100.0)
    return total


def _simulate(spells, respects_limits, res=None, turns=30):
    total = 0.0
    next_ok = {}
    for turn in range(turns):
        ap = AP_PER_TURN
        casts = {}
        while sum(casts.values()) < MAX_CASTS:
            best = None
            best_ratio = 0.0
            for sp in spells:
                if sp["ap"] <= 0 or sp["ap"] > ap:
                    continue
                if respects_limits:
                    if turn < next_ok.get(sp["sid"], 0):
                        continue
                    cap = sp["max_turn"] if sp["max_turn"] > 0 else MAX_CASTS
                    if casts.get(sp["sid"], 0) >= cap:
                        continue
                dmg = _folded(sp, res)
                ratio = dmg / sp["ap"]
                if ratio > best_ratio:
                    best_ratio = ratio
                    best = sp
            if best is None:
                break
            ap -= best["ap"]
            casts[best["sid"]] = casts.get(best["sid"], 0) + 1
            total += _folded(best, res)
            if respects_limits:
                interval = max(best["minint"], best["gcd"])
                if interval > 0:
                    next_ok[best["sid"]] = turn + int(interval)
    return total / float(turns)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(ROOT.parent / "kaggle-out" / "foldfix"))
    ap.add_argument("--boards", type=int, default=128)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = _load_generator()
    adapter = FightAdapter(Config(), mech_tables=True)
    pack_files = sorted(p for p in DATASET.glob("enc_*_boss.npz"))
    classes = []
    for p in pack_files:
        stem = p.stem  # enc_<cls>_boss
        cls_slug = stem[len("enc_"):-len("_boss")]
        classes.append(cls_slug)
    print(f"classes present in boss packs: {len(classes)} {classes}")
    # Display-name tokens for breed lookup (slug -> breed substring).
    display = {}
    breeds = [json.loads(l) for l in
              (ROOT / "data" / "game_graph" / "breeds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for slug in classes:
        b = next((x for x in breeds if slug in str(x.get("name") or "").lower()), None)
        display[slug] = str(b.get("name") or slug) if b else slug
    results = {}
    failures = []
    for slug in classes:
        name = display[slug].split("'")[0]
        kit_ids, spells, trio, primary = _class_kit(adapter, gen, name)
        non_weapon = [s for s in spells if s["sid"] != 0 and _folded(s) > 0]
        dpr_th = _simulate(spells, respects_limits=False)
        dpr_cd = _simulate(spells, respects_limits=True)
        pack_path = DATASET / f"enc_{slug}_boss.npz"
        worst_ttk = None
        unkillable = 0
        measured = 0
        with np.load(pack_path) as pack:
            hp = np.asarray(pack["hp"])
            res = np.asarray(pack["res"])
            alive = np.asarray(pack["alive"])
            boss = np.asarray(pack["boss"]) if "boss" in pack.files else None
            n_boards = min(args.boards, hp.shape[0])
            for b in range(n_boards):
                enemy_slots = [i for i in range(1, hp.shape[1]) if alive[b, i]]
                if not enemy_slots:
                    continue
                team_hp = float(hp[b, enemy_slots].sum())
                boss_slot = enemy_slots[0]
                if boss is not None:
                    flagged = [i for i in enemy_slots if boss[b, i]]
                    if flagged:
                        boss_slot = flagged[0]
                dpr = _simulate(spells, respects_limits=True,
                                res=res[b, boss_slot])
                if dpr <= 0:
                    unkillable += 1
                    continue
                measured += 1
                ttk = team_hp / dpr
                if worst_ttk is None or ttk > worst_ttk:
                    worst_ttk = ttk
        row = {
            "kit": kit_ids,
            "trio": list(trio),
            "primary": next(n for n, i in gen.ELEMENT_INDEX.items() if i == primary),
            "non_weapon_dmg_slots": len(non_weapon),
            "repeatable_dpr_folded": round(dpr_th, 2),
            "cooldown_realistic_dpr": round(dpr_cd, 2),
            "worst_boss_ttk_rounds": (round(worst_ttk, 2) if worst_ttk is not None else None),
            "boss_boards_measured": measured,
            "boss_boards_unkillable_static": unkillable,
        }
        results[slug] = row
        if len(non_weapon) == 0:
            failures.append(f"{slug}: non_weapon_dmg_slots==0")
        if worst_ttk is None:
            failures.append(f"{slug}: no measurable boss board")
        elif worst_ttk > TTK_GATE:
            failures.append(f"{slug}: worst_boss_ttk {worst_ttk:.1f} > {TTK_GATE}")
        print(f"{slug:14s} kit={kit_ids} nonweap={len(non_weapon)} "
              f"dpr_th={dpr_th:.1f} dpr_cd={dpr_cd:.1f} worst_ttk={worst_ttk}")
    payload = {"classes": results, "failures": failures,
               "method": "mono primary=kit-dominant damage element; "
                         "flat150/cast; boss-slot resists; adds take boss resists"}
    (out_dir / "ceiling.json").write_text(json.dumps(payload, indent=1),
                                          encoding="utf-8")
    lines = ["| class | kit | nonweap | dpr_th | dpr_cd | worst_ttk |",
             "|---|---|---|---|---|---|"]
    for slug in classes:
        r = results[slug]
        lines.append(f"| {slug} | {r['kit']} | {r['non_weapon_dmg_slots']} | "
                     f"{r['repeatable_dpr_folded']} | {r['cooldown_realistic_dpr']} | "
                     f"{r['worst_boss_ttk_rounds']} |")
    (out_dir / "ceiling.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'ceiling.json'} and ceiling.md")
    if failures:
        print("CEILING GATE FAIL:")
        for f in failures:
            print("  -", f)
        return 1
    print("CEILING GATE PASS (all classes: non_weapon>=1, worst_ttk<=35)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
