"""`spell_self_damage_elem` as per-element amounts in the encounter env.

Canonical contract: the table is [B, N, S, 5] amounts summing to the
`spell_self_damage` scalar. Env floors each element against the exec
caster's (parent target's) power slot and the caster's own per-element
resistance, then sums. A legacy 3-D scalar-index table [1, N, S] (the
live_adapter emission) expands at ingestion to the same amounts. Absent
self tables leave the legacy fight untouched.
"""

from __future__ import annotations

import unittest

import numpy as np

from combat.encounter.backend import XP
from combat.encounter.env import Config, _take_actor_spell, initial_state, step

CFG_KW = dict(allies=1, enemies=1, spells=2, casts_per_turn=1)


def _tables(self_damage=None, self_elem=None, self_heal=None, spell_damage=0.0):
    def a(values, dtype="float32"):
        return XP.asarray([values], dtype=dtype)

    tables = {
        "spell_ap": a([[3.0, 0.0], [0.0, 0.0]]),
        "spell_rmin": a([[0.0, 0.0], [0.0, 0.0]]),
        "spell_rmax": a([[10.0, 0.0], [0.0, 0.0]]),
        "spell_damage": a([[spell_damage, 0.0], [0.0, 0.0]]),
        "spell_heal": a([[0.0, 0.0], [0.0, 0.0]]),
        "spell_element": a([[0, 0], [0, 0]], "int32"),
        "spell_ally": a([[False, False], [False, False]], "bool"),
    }
    if self_damage is not None:
        tables["spell_self_damage"] = XP.asarray(self_damage, dtype="float32")
    if self_elem is not None:
        tables["spell_self_damage_elem"] = XP.asarray(self_elem)
    if self_heal is not None:
        tables["spell_self_heal"] = XP.asarray(self_heal, dtype="float32")
    return tables


def _run(tables, power, res, sequential=False):
    cfg = Config(sequential_casts=sequential, **CFG_KW)
    spec = {
        "hp": XP.asarray([[100.0, 100.0]], dtype="float32"),
        "max_hp": XP.asarray([[100.0, 100.0]], dtype="float32"),
        "ap_max": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "mp_max": XP.asarray([[3.0, 3.0]], dtype="float32"),
        "power": XP.asarray(power, dtype="float32"),
        "res": XP.asarray(res, dtype="float32"),
        "dist": XP.asarray([[1.0, 1.0]], dtype="float32"),
        "initiative": XP.asarray([[10.0, 0.0]], dtype="float32"),
        "alive": XP.asarray([[True, True]]),
        "first_team": XP.asarray([0], dtype="int32"),
    }
    state = initial_state(spec, tables, cfg)
    actions = {
        "move": XP.asarray([[1, 1]], dtype="int32"),
        "spell": XP.asarray([[0, 2]], dtype="int32"),
        "target": XP.asarray([[1, 0]], dtype="int32"),
    }
    out = step(state, actions, tables, cfg)
    return np.asarray(out["hp"])[0]


ZERO_RES = [[[0.0] * 5, [0.0] * 5]]


class SelfDamageElemTests(unittest.TestCase):
    def test_amounts_vector_prices_per_element_then_sums(self):
        # (a) Two nonzero elements, each floored against its own power slot
        # (target/exec-caster row) and the caster's own resistance:
        #   earth: floor(10 * (100+100)/100 * (100-35)/100) = 13
        #   fire:  floor(10 * (100+0)/100   * (100-25)/100) = 7
        # Total 20 off the caster; the target takes no normal damage.
        # Pin re-baselined (w51-fix-selfelem): actor 0 on this allies=1
        # board is the player side (`team_of`, env.py:909), and the
        # self-damage victim is the caster itself, so the Touch player
        # resist cap applies (`self_player` -> `_elem_total`,
        # env.py:6139/8667): its earth resist 50 caps at
        # MAX_PLAYER_RESIST=35 (env.py:4718, bf31490; client staged
        # order script.js L87093 `l = max(MAX_RESISTANCE, l)` for
        # FIGHT_CHARACTER_TYPE actors, Touch value 35 per
        # test_damageorder). The 50->35 correction re-pinned the
        # damageorder/env_mechanics pins but missed this fixture,
        # whose resist-50 input had passed under the old cap-50.
        amounts = np.zeros((1, 2, 2, 5), dtype=np.float32)
        amounts[0, 0, 0] = [0.0, 10.0, 10.0, 0.0, 0.0]
        tables = _tables(
            self_damage=np.array([[[20.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
            self_elem=amounts,
            self_heal=np.zeros((1, 2, 2), dtype=np.float32))
        # Caster power 900 everywhere (decoy), target earth 100 / fire 0;
        # neutral slot 555 is never read (neutral maps to earth).
        power = [[[900.0] * 5, [555.0, 100.0, 0.0, 0.0, 0.0]]]
        # Caster resists earth 50 / fire 25; target resists nothing.
        res = [[[0.0, 50.0, 25.0, 0.0, 0.0], [0.0] * 5]]
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                hp = _run(tables, power, res, sequential=sequential)
                self.assertEqual([80.0, 100.0], hp.tolist())

    def test_scalar_index_table_matches_amounts(self):
        # (b) Legacy [1, N, S] scalar-index emission (fire = 2) expands to
        # one-hot amounts x spell_self_damage and prices identically:
        #   floor(30 * (100+100)/100 * (100-20)/100) = 48
        # live_adapter emits this column float32 (`float(r.get(...))`).
        scalar_idx = np.array([[[2, 0], [0, 0]]], dtype=np.float32)
        amounts = np.zeros((1, 2, 2, 5), dtype=np.float32)
        amounts[0, 0, 0, 2] = 30.0
        self_damage = np.array([[[30.0, 0.0], [0.0, 0.0]]], dtype=np.float32)
        power = [[0.0, 100.0]]  # scalar board: target (exec caster) 100
        res = [[[77.0, 77.0, 20.0, 77.0, 77.0], [0.0] * 5]]
        for sequential in (False, True):
            for label, elem in (("scalar-idx", scalar_idx), ("amounts", amounts)):
                with self.subTest(sequential=sequential, table=label):
                    tables = _tables(self_damage=self_damage, self_elem=elem,
                                     self_heal=np.zeros((1, 2, 2), dtype=np.float32))
                    hp = _run(tables, power, res, sequential=sequential)
                    self.assertEqual([52.0, 100.0], hp.tolist())

    def test_scalar_index_expands_at_ingestion(self):
        tables = _tables(
            self_damage=np.array([[[30.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
            self_elem=np.array([[[2, 0], [0, 0]]], dtype=np.int32))
        f = _take_actor_spell(tables, 0, XP.asarray([0], dtype="int32"))
        np.testing.assert_array_equal(
            np.asarray(f["self_damage_elem"])[0], [0.0, 0.0, 30.0, 0.0, 0.0])

    def test_absent_self_tables_leave_legacy_result(self):
        # (c) No self tables at all: the normal 10-damage cast lands and
        # nothing else moves -- identical to present-but-zero self tables.
        power = [[0.0, 0.0]]
        absent = _tables(spell_damage=10.0)
        zeroed = _tables(
            self_damage=np.zeros((1, 2, 2), dtype=np.float32),
            self_elem=np.zeros((1, 2, 2, 5), dtype=np.float32),
            self_heal=np.zeros((1, 2, 2), dtype=np.float32),
            spell_damage=10.0)
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                hp_absent = _run(absent, power, ZERO_RES, sequential=sequential)
                hp_zeroed = _run(zeroed, power, ZERO_RES, sequential=sequential)
                self.assertEqual([100.0, 90.0], hp_absent.tolist())
                np.testing.assert_array_equal(hp_absent, hp_zeroed)


if __name__ == "__main__":
    unittest.main()
