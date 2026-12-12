"""Round cap 60 everywhere (w49-cap60).

User directive: the fight round cap moves 24 -> 60; beyond 60 rounds a
fight is hanging/stalling -- erosion + damage must conclude by then.
Commit-only: running kernels keep their snapshot caps, the raise
applies at the next renders.

Governing layers (traced): `train.train()` builds its env `Config`
from the parser value (`max_rounds=args.max_rounds`), so the parser
default governs training and the entry bundles -- which omitted the
flag entirely -- inherited 24 from it. The env dataclass default
governs every direct `Config()` consumer, so it is aligned to the
same 60 (single value, three pins: parser default, env default, and
the explicit entry argv below) rather than left at 16 as a drift
source. The explicit `--max-rounds 24` override still wins wherever
a caller passes it.

Pins: parser default 60; explicit 24 override respected (parser and
env termination); rendered entry carries `--max-rounds 60` at BOTH
train_main argv sites (tier + boss); a pass-only fight that would
have drawn at the old cap now terminates at the 60 cap (winner 2,
stored round = cap-1 = 59 -- step() terminals on
`next_round >= cfg.max_rounds` while the stored round lags the
acting team's half-turn); an erosion fight whose damage line lands
between the old and new caps now plays out to a damage/erosion win
instead of a cap draw.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from combat.encounter import train
from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, step


def _board(hp=(1000.0, 1000.0), dmg=(0.0, 0.0)):
    """1v1 legacy-scalar board. Slot 0 slot-0 damage `dmg[0]`, slot 1
    damage `dmg[1]`; pass is spell index 2 (cfg.spells)."""
    spec = {
        "hp": XP.asarray([[hp[0], hp[1]]], dtype="float32"),
        "max_hp": XP.asarray([[hp[0], hp[1]]], dtype="float32"),
        "ap_max": XP.asarray([[12.0, 12.0]], dtype="float32"),
        "mp_max": XP.asarray([[6.0, 6.0]], dtype="float32"),
        "power": XP.zeros((1, 2)),
        "res": XP.zeros((1, 2, 5)),
        "dist": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "initiative": XP.asarray([[0, 1]], dtype="int32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }

    def slot(a, b, dtype="float32"):
        return XP.asarray([[[a, b], [a, b]]], dtype=dtype)

    tables = {
        "spell_ap": slot(3.0, 3.0),
        "spell_rmin": slot(1.0, 1.0),
        "spell_rmax": slot(6.0, 6.0),
        "spell_damage": slot(dmg[0], dmg[1]),
        "spell_heal": slot(0.0, 0.0),
        "spell_element": slot(0, 0, "int32"),
        "spell_ally": slot(False, False, "bool"),
    }
    return spec, tables


def _acts(spell0, spell1):
    return {"move": XP.asarray([[1, 1]], dtype="int32"),
            "spell": XP.asarray([[spell0, spell1]], dtype="int32"),
            "target": XP.asarray([[1, 0]], dtype="int32")}


def _run_pass_only(cfg, tables_spec):
    spec, tables = tables_spec
    state = initial_state(spec, tables, cfg)
    pas = _acts(cfg.spells, cfg.spells)
    for i in range(1, 400):
        state = step(state, pas, tables, cfg)
        if bool(np.asarray(state["done"])[0]):
            return i, int(np.asarray(state["round"])[0]), \
                int(np.asarray(state["winner"])[0])
    raise AssertionError("pass-only fight never terminated")


class ParserDefaultTests(unittest.TestCase):
    def test_parser_default_is_60(self):
        args = train.build_parser().parse_args(["--data", "x.npz"])
        self.assertEqual(args.max_rounds, 60)

    def test_explicit_24_override_still_respected(self):
        args = train.build_parser().parse_args(
            ["--data", "x.npz", "--max-rounds", "24"])
        self.assertEqual(args.max_rounds, 24)


class EntryPinTests(unittest.TestCase):
    def _builder(self):
        path = (Path(__file__).resolve().parent.parent
                / "tools" / "build_encounter_training.py")
        spec = importlib.util.spec_from_file_location(
            "build_encounter_training_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_rendered_entry_pins_max_rounds_60_at_both_train_sites(self):
        builder = self._builder()
        for tpu in (False, True):
            entry = builder._render_entry({"x": "e30="}, tpu=tpu)
            # Tier attempts and the boss stage: exactly two argv sites.
            self.assertEqual(entry.count('"--max-rounds", "60"'), 2,
                             msg=f"tpu={tpu}")
            self.assertNotIn('"--max-rounds", "24"', entry)


class EnvCapTerminationTests(unittest.TestCase):
    def test_env_default_is_60_and_pass_only_fight_terminates_at_cap(self):
        cfg = Config(allies=1, enemies=1, spells=2, max_dist=12,
                     casts_per_turn=1)
        self.assertEqual(cfg.max_rounds, 60)
        steps, rnd, winner = _run_pass_only(cfg, _board())
        # 2 team-turns per round: the old 24 cap drew at step 48.
        self.assertGreater(steps, 48)
        self.assertEqual(steps, 2 * 60)
        self.assertEqual(rnd, 59)
        self.assertEqual(winner, 2)

    def test_legacy_explicit_24_still_terminates_at_24(self):
        cfg = Config(allies=1, enemies=1, spells=2, max_rounds=24,
                     max_dist=12, casts_per_turn=1)
        steps, rnd, winner = _run_pass_only(cfg, _board())
        self.assertEqual(steps, 2 * 24)
        self.assertEqual(rnd, 23)
        self.assertEqual(winner, 2)

    def test_erosion_damage_win_between_old_and_new_caps(self):
        # Player lands 100/round on a 3000-HP enemy (slot 0); the enemy
        # casts the 0-damage slot. At the old cap this was a draw at
        # round 23 with the enemy still standing; at 60 it ends by
        # damage (erosion-accelerated) at round 29.
        cfg = Config(allies=1, enemies=1, spells=2, max_dist=12,
                     casts_per_turn=1)
        spec, tables = _board(hp=(1000.0, 3000.0), dmg=(100.0, 0.0))
        state = initial_state(spec, tables, cfg)
        for i in range(1, 400):
            # Row spell is [slot0, slot1] per actor; step spends the
            # acting team's row: player casts slot 0, enemy slot 1.
            state = step(state, _acts(0, 1), tables, cfg)
            if bool(np.asarray(state["done"])[0]):
                break
        else:
            self.fail("erosion fight never terminated")
        self.assertEqual(int(np.asarray(state["winner"])[0]), 0)
        rnd = int(np.asarray(state["round"])[0])
        self.assertGreater(rnd, 23)
        self.assertLess(rnd, 59)
        self.assertGreater(
            float(np.asarray(state["erosion_total"])[0][1]), 0.0)


if __name__ == "__main__":
    unittest.main()
