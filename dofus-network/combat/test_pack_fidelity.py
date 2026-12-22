"""Pack fidelity gate (w53-gate-fidelity): pack VALUES == game-data SOURCE.

The 181-suite gate passed while enemy wisdom/pa_dodge/pm_dodge were
stamped 0.0 in 722/722 packs (w52 audit): every suite checked that
columns EXISTED, none compared a pack VALUE against its monsters.jsonl
source row. This suite is the gate's missing teeth. It builds real
generator packs and diffs EVERY enemy stat the pack carries -- hp,
max_hp, ap, mp, wisdom, all 5 resists, pa_dodge, pm_dodge -- against
the exact monsters.jsonl grade row the board claims, and it FAILS on
any enemy-stat mismatch. The default-tier player side is pinned to
the declared sheet (build_dataset.DEFAULT_REGIME) verbatim.

Method: the w52 audit productized (/home/sao/kaggle-out/audit52/
monsters/REPORT.md). A board claims its identity through the pack's
meta columns: `monster_id` is the species the generator drew, `level`
is the claimed grade's level, and `hp` is the claimed grade's
life_points. The exact source row is identified jointly by
(monster_id, level, hp): the species' grade row at that level whose
life_points equals the pack hp (the audit's ref rule -- 722/722
enemies resolved there). Where (level, hp) does not resolve, a
fallback ladder records the drift path instead of hiding it and the
fields still diff against the best available row; an identity that
does not resolve to the exact (level, hp) row is itself a mismatch.
When several grade rows tie on the ref rule (life_points collides
across grades of one species -- 1,588 such pairs in the table), a
field matches if ANY candidate row carries the pack value (the report
quotes the first tied row in grade order), and a full-row match
requires ONE candidate row carrying all 12 fields (the audit's
full-match-any-row rule).

Packs are built in-process through tools/generate_encounters.main()
with the exact invocation shape of test_generate_encounters._generate
(--samples/--seed/--class-name/--stats-preset/--boss-pack/--out), one
FightAdapter shared across the six builds. The shared-adapter harness
is bit-for-bit identical to the CLI subprocess shape: verified key by
key against the subprocess build of the same argv (the adapter carries
no per-build state beyond lazy read-only caches). Fixed seed 53:
deterministic board sampling across runs.

Tolerance: TOL = 1e-4 absolute. Pack arrays are float32; every
monsters.jsonl grade value is an integer far below 2^24, exactly
representable in float32, so a faithful pack compares EQUAL -- the
tolerance absorbs float32 storage rounding and nothing else.

Known state at authoring (main @ 579f4b8): commit 544b041 reverted
432a3c8 (w52-fix-monsters) -- claimed-grade stamping, the grade-real
wisdom/pa_dodge/pm_dodge carry and the sourced tackle pair are gone
from the enemy path again. This suite therefore FAILS on that tree by
design: the wisdom/pa_dodge/pm_dodge zero-stamps and the boss-pack
resist drift are listed in full in the failure report, and that report
is the deliverable until the revert is undone. Do not weaken the
assertion to make it pass.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

DN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DN))

from combat.encounter.build_dataset import DEFAULT_REGIME  # noqa: E402

GG = DN / "data" / "game_graph"
MONSTERS_JSONL = GG / "monsters.jsonl"
GENERATOR = DN / "tools" / "generate_encounters.py"

# The w52 audit's three classes (regenwave4 packs), so this suite's
# sample overlaps the audited enemy population.
CLASSES = ("Cra", "Iop", "Feca")
SEED = 53                # fixed: deterministic board sampling
SAMPLES_DEFAULT = 40     # boards per default-tier pack (~62 enemies each)
SAMPLES_BOSS = 20        # boards per boss-tier pack (~68 enemies each)
MIN_ENEMIES = 200        # the suite's coverage floor (audit sampled 722)
TOL = 1e-4               # float32 storage rounding only (see docstring)

# The 12 enemy fields the pack carries per grade row: (pack key,
# monsters.jsonl grade key). The res row is handled via RES_SLOTS.
ENEMY_FIELDS = (
    ("hp", "life_points"),
    ("max_hp", "life_points"),
    ("ap_max", "action_points"),
    ("mp_max", "movement_points"),
    ("wisdom", "wisdom"),
    ("pa_dodge", "pa_dodge"),
    ("pm_dodge", "pm_dodge"),
)
# Pack res row order is [neutral, earth, fire, water, air] (w52 audit,
# verified verbatim on Tengu Snowfoux 2967 b0).
RES_SLOTS = (
    ("neutral_res", 0),
    ("earth_res", 1),
    ("fire_res", 2),
    ("water_res", 3),
    ("air_res", 4),
)
ENEMY_FIELD_KEYS = ([k for k, _ in ENEMY_FIELDS]
                    + [f"res[{i}]" for _, i in RES_SLOTS])
PACK_TO_GRADE_KEY = dict(ENEMY_FIELDS)
RES_INDEX_TO_GRADE_KEY = {i: rk for rk, i in RES_SLOTS}

# Default-tier player side: the declared sheet verbatim. Every
# DEFAULT_REGIME key maps to a pack channel; `power` is the folded
# per-element row (scalar anchor on neutral, power+element on each
# sampled element), `res`/`element` ride their own pack keys.
_PLAYER_SCALAR_KEYS = (
    "ap_max", "mp_max", "wisdom", "crit_chance", "crit_damage",
    "hp", "fixed_damage", "collision", "heals", "lock", "dodge",
    "pa_dodge", "pm_dodge", "range_bonus", "max_summons",
    "ap_parry", "mp_parry", "ap_reduction", "mp_reduction",
)


def _load_monster_table():
    """monsters.jsonl -> {monster_id: record}. The fidelity ground truth."""
    table = {}
    for line in MONSTERS_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            table[int(rec["monster_id"])] = rec
    return table


def _grade_value(grade, key):
    """One grade row's field as float; an absent key reads 0.0 (the key
    set of all 14,203 shipped grades is uniform, but the comparison must
    not KeyError on a future partial row)."""
    return float(grade.get(key) or 0)


def _source_key(field):
    """The monsters.jsonl grade key for one compared field name."""
    if field.startswith("res["):
        return RES_INDEX_TO_GRADE_KEY[int(field[4:-1])]
    return PACK_TO_GRADE_KEY.get(field, field)


def _pack_value(pack, board, slot, field):
    if field.startswith("res["):
        return float(pack["res"][board, slot, int(field[4:-1])])
    return float(pack[field][board, slot])


def resolve_claimed(grades, level, hp):
    """The grade rows a board claims, by (monster_id, level, hp).

    Returns (candidates, rule). `level+hp` is the audit's ref rule --
    the exact row the pack claims. The fallbacks record identity drift
    instead of hiding it: `level-only` (pack hp matches no grade at the
    claimed level), `hp-only` (pack level matches no grade of that
    life), `nearest-life` (nothing ties at all -- diff against the
    nearest-life row), `no-grades` (unknown species).
    """
    if not grades:
        return [], "no-grades"
    exact = [g for g in grades
             if int(g.get("level") or 0) == int(level)
             and int(g.get("life_points") or 0) == int(hp)]
    if exact:
        return exact, "level+hp"
    at_level = [g for g in grades if int(g.get("level") or 0) == int(level)]
    if at_level:
        return at_level, "level-only(hp drift)"
    at_life = [g for g in grades if int(g.get("life_points") or 0) == int(hp)]
    if at_life:
        return at_life, "hp-only(level drift)"
    nearest = min(grades, key=lambda g: abs(
        int(g.get("life_points") or 0) - int(hp)))
    return [nearest], "nearest-life(identity unresolvable)"


class PackFidelityTests(unittest.TestCase):
    """The gate's fidelity teeth: every enemy value vs its source row."""

    # One FightAdapter shared across the six in-process builds (keyed by
    # the mech_tables flag); see _build for the equivalence proof.
    _ADAPTER_CACHE = {}

    @classmethod
    def setUpClass(cls):
        for needed in (MONSTERS_JSONL, GG / "spawn_pools.jsonl",
                       GG / "breeds.jsonl", GG / "spells.jsonl",
                       GG / "live_fights"):
            if not needed.exists():
                raise unittest.SkipTest(f"game-graph data not present: {needed}")
        cls.table = _load_monster_table()
        cls.tmp = tempfile.TemporaryDirectory(prefix="w53_fid_")
        tmp = Path(cls.tmp.name)
        cls.packs = {}       # (class, tier) -> npz dict
        t0 = time.time()
        for class_name in CLASSES:
            for tier in ("default", "boss"):
                out = tmp / f"enc_{class_name.lower()}_{tier}.npz"
                cls._build(class_name, tier, out)
                with np.load(out) as data:
                    cls.packs[(class_name, tier)] = {k: data[k]
                                                     for k in data.files}
        cls.build_seconds = time.time() - t0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        cls._ADAPTER_CACHE.clear()

    @classmethod
    def _build(cls, class_name, tier, out):
        """One pack through tools/generate_encounters.main(), in-process.

        The exact invocation shape of test_generate_encounters._generate:
        --samples/--seed/--class-name/--stats-preset plus --boss-pack on
        the boss tier. One FightAdapter is shared across the six builds
        (bit-for-bit identical to the subprocess shape -- verified key
        by key against the CLI build of the same argv; the adapter
        carries no per-build state beyond lazy read-only caches).
        """
        spec = importlib.util.spec_from_file_location(
            f"w53_gen_{class_name.lower()}_{tier}", GENERATOR)
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        real = gen.FightAdapter
        cache = cls._ADAPTER_CACHE

        def _shared(cfg, mech_tables=False, **kw):
            key = bool(mech_tables)
            if key not in cache:
                cache[key] = real(cfg, mech_tables=mech_tables, **kw)
            return cache[key]

        gen.FightAdapter = _shared
        argv = ["generate_encounters.py",
                "--samples",
                str(SAMPLES_BOSS if tier == "boss" else SAMPLES_DEFAULT),
                "--seed", str(SEED), "--class-name", class_name,
                "--stats-preset", "default", "--out", str(out)]
        if tier == "boss":
            argv.append("--boss-pack")
        old = sys.argv
        sys.argv = argv
        try:
            gen.main()
        finally:
            sys.argv = old

    # -- coverage ----------------------------------------------------------

    def test_coverage(self):
        """3 classes x {default, boss}, >= MIN_ENEMIES enemy actors."""
        self.assertEqual(len(self.packs), len(CLASSES) * 2)
        enemies = boards = 0
        for (class_name, tier), pack in self.packs.items():
            self.assertEqual(str(pack["boss_pack"]),
                             "True" if tier == "boss" else "False",
                             f"{class_name}/{tier} boss_pack flag")
            for board in range(len(pack["group"])):
                self.assertEqual(str(pack["_classes"][board]).lower(),
                                 class_name.lower())
                boards += 1
                enemies += sum(
                    1 for slot in range(1, 1 + int(pack["group"][board]))
                    if int(pack["monster_id"][board, slot]) != 0)
        self.assertGreaterEqual(
            enemies, MIN_ENEMIES,
            f"only {enemies} enemy actors sampled (need >= {MIN_ENEMIES})")
        self.assertGreater(boards, 0)

    # -- player side (default tier): declared sheet verbatim ----------------

    def test_default_pack_player_sheet_verbatim(self):
        """Every default-tier board's player slot == DEFAULT_REGIME."""
        for (class_name, tier), pack in self.packs.items():
            if tier != "default":
                continue
            for board in range(len(pack["group"])):
                where = f"{class_name}/default board {board}"
                for key in _PLAYER_SCALAR_KEYS:
                    self.assertIn(key, pack, where)
                    self.assertAlmostEqual(
                        float(pack[key][board, 0]), DEFAULT_REGIME[key],
                        delta=TOL, msg=f"{where}: player {key}")
                # hp pins both current and max (regime hp is the sheet hp)
                self.assertAlmostEqual(float(pack["max_hp"][board, 0]),
                                       DEFAULT_REGIME["hp"], delta=TOL,
                                       msg=f"{where}: player max_hp")
                # res: the declared 35 on all five elements
                np.testing.assert_allclose(
                    np.asarray(pack["res"][board, 0], dtype=np.float64),
                    np.full(5, DEFAULT_REGIME["res"]), atol=TOL,
                    err_msg=f"{where}: player res")
                # element: the declared 1500 primary-fold stat
                self.assertAlmostEqual(float(pack["element"][board, 0]),
                                       DEFAULT_REGIME["element"], delta=TOL,
                                       msg=f"{where}: player element")
                # power: the folded per-element row -- scalar 150 anchor
                # on neutral (folded_power_row never writes slot 0), 150
                # or 150+1500=1650 on the board's sampled elements, at
                # least one sampled.
                row = np.asarray(pack["power"][board, 0], dtype=np.float64)
                self.assertEqual(row.shape, (5,), f"{where}: power shape")
                self.assertAlmostEqual(row[0], DEFAULT_REGIME["power"],
                                       delta=TOL,
                                       msg=f"{where}: power neutral")
                folded = float(DEFAULT_REGIME["power"]
                               + DEFAULT_REGIME["element"])
                for elem in range(1, 5):
                    self.assertIn(
                        row[elem], (DEFAULT_REGIME["power"], folded),
                        f"{where}: power slot {elem} = {row[elem]}")
                self.assertTrue((row[1:] == folded).any(),
                                f"{where}: no sampled element folded into "
                                f"power")

    # -- enemy side: every value vs its claimed grade row --------------------

    def test_enemy_values_equal_claimed_grade_source(self):
        """The gate's teeth: FAIL on any enemy-stat mismatch.

        Every enemy actor of every sampled board (player slot and
        monster_id=0 padding excluded) is diffed on all 12 fields
        against the monsters.jsonl grade row its (monster_id, level, hp)
        claims. Any mismatch -- and any identity that does not resolve
        to the exact (level, hp) row -- fails the suite with the full
        mismatch table in the report.
        """
        mismatches = []          # (pack, board, slot, mid, grade, level,
        #                                field, pack_value, source, rule)
        field_stats = Counter()  # (pack, field) -> matches
        field_total = Counter()
        pack_enemies = Counter()
        pack_full = Counter()
        total_full = 0
        total_enemies = 0

        for (class_name, tier), pack in sorted(self.packs.items()):
            tag = f"{class_name}/{tier}"
            for board in range(len(pack["group"])):
                for slot in range(1, 1 + int(pack["group"][board])):
                    mid = int(pack["monster_id"][board, slot])
                    if mid == 0:
                        continue
                    total_enemies += 1
                    pack_enemies[tag] += 1
                    level = int(pack["level"][board, slot])
                    hp = int(round(float(pack["hp"][board, slot])))
                    record = self.table.get(mid) or {}
                    cands, rule = resolve_claimed(
                        record.get("grades") or [], level, hp)
                    grade_no = cands[0].get("grade") if cands else "?"
                    if rule != "level+hp":
                        mismatches.append(
                            (tag, board, slot, mid, grade_no, level,
                             "identity", f"level={level} hp={hp}",
                             f"{rule} ({len(cands)} candidate row(s))",
                             rule))
                    if not cands:
                        for key in ENEMY_FIELD_KEYS:
                            field_total[(tag, key)] += 1
                            mismatches.append(
                                (tag, board, slot, mid, grade_no, level,
                                 key, _pack_value(pack, board, slot, key),
                                 "<no grade row>", rule))
                        continue
                    # Per-candidate match matrix: field matches when ANY
                    # tied row carries the pack value; full-row requires
                    # ONE row carrying all 12 fields.
                    cand_ok = {}
                    for key in ENEMY_FIELD_KEYS:
                        field_total[(tag, key)] += 1
                        pv = _pack_value(pack, board, slot, key)
                        src_key = _source_key(key)
                        vals = [_grade_value(g, src_key) for g in cands]
                        per_cand = [abs(pv - v) <= TOL for v in vals]
                        cand_ok[key] = per_cand
                        if any(per_cand):
                            field_stats[(tag, key)] += 1
                        else:
                            mismatches.append(
                                (tag, board, slot, mid, grade_no, level,
                                 key, pv, vals[0], rule))
                    if any(all(cand_ok[key][ci] for key in ENEMY_FIELD_KEYS)
                           for ci in range(len(cands))):
                        pack_full[tag] += 1
                        total_full += 1

        # Summary table (also carried in the failure message).
        lines = [
            f"packs: {len(self.packs)} ({len(CLASSES)} classes x "
            f"default/boss), seed {SEED}, enemies {total_enemies}, "
            f"boards built in {self.build_seconds:.1f}s"]
        lines.append(
            f"{'pack':<14} {'enemies':>7} {'full-row':>9}  "
            + " ".join(f"{k:>8}" for k in ENEMY_FIELD_KEYS))
        for tag in sorted(pack_enemies):
            n = pack_enemies[tag]
            cells = []
            for key in ENEMY_FIELD_KEYS:
                tot = field_total[(tag, key)]
                cells.append(f"{field_stats[(tag, key)] * 100.0 / tot:7.2f}%"
                             if tot else "     n/a")
            lines.append(f"{tag:<14} {n:>7} "
                         f"{pack_full[tag] * 100.0 / n:>8.2f}%  "
                         + " ".join(cells))
        comparisons = sum(field_total.values())
        matched = sum(field_stats.values())
        report = "\n".join(lines) + (
            f"\nfield comparisons: {matched}/{comparisons} exact "
            f"({matched * 100.0 / comparisons:.2f}%)"
            f"\nfull-row matches: {total_full}/{total_enemies}"
            f"\nmismatches: {len(mismatches)}")
        print(report)

        if mismatches:
            table = ["pack board slot monster_id grade level field "
                     "pack_value source_value ref_rule"]
            for (tag, board, slot, mid, grade_no, level, key, pv, sv,
                 rule) in mismatches:
                table.append(
                    f"{tag} b{board} s{slot} mid={mid} g{grade_no} "
                    f"lvl{level} {key} pack={pv} source={sv} [{rule}]")
            self.fail(
                f"PACK FIDELITY: {len(mismatches)} enemy-stat mismatches "
                f"over {total_enemies} enemies / {comparisons} field "
                f"comparisons ({matched * 100.0 / comparisons:.2f}% "
                f"exact, full-row {total_full}/{total_enemies}).\n"
                + report + "\n\n" + "\n".join(table))


if __name__ == "__main__":
    unittest.main()