"""`_emp_has_kit` must require kit x offered-spell overlap, not row mass alone.

Hell Mina (4318) has a kit row (spells 7488-7498) that never intersects the
spells its corpus boards offer (9253/9255/9279). Row-mass-only presence made
the empirical opponent degenerate to pass-only on those boards
(`log(1e-9)` on every offered spell loses to the pass logit -3.0) instead of
falling back to the heuristic opponent. The mask is precomputed once at
kits-load in `train()` from the same `spell_ids` table `empirical_actions`
gathers by; these pins cover the disjoint case, an overlapping species, and
the missing/empty kits matrix. The jax board pins use scaled ids (mid 2,
kit {21, 22} vs offered {31, 32}) mirroring the Hell Mina geometry so the
fixture stays small; the pure mask pin uses the real monster/spell ids.
"""

from __future__ import annotations

import unittest

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter import env, train


class EmpHasKitOverlapTest(unittest.TestCase):
    """`train._emp_has_kit(ids, kits, spell_ids)`: overlap-gated presence."""

    def test_hell_mina_disjoint_kit_is_no_kit(self):
        # Real ids: Hell Mina 4318, kit spells 7488-7498 (row mass > 0), but
        # the board offers only 9253/9255/9279 -> no usable kit.
        kits = np.zeros((4319, 9280), dtype=np.float32)
        kits[4318, 7488:7499] = 1.0 / 11.0
        mids = np.array([[4318]], dtype=np.int32)
        offered = np.array([[[9253, 9255, 9279]]], dtype=np.int32)
        np.testing.assert_array_equal(
            train._emp_has_kit(mids, kits, offered),
            np.array([[False]]))
        # Legacy row-mass call (no spell_ids) still reports the row exists.
        np.testing.assert_array_equal(
            train._emp_has_kit(mids, kits), np.array([[True]]))

    def test_overlapping_kit_species_stays_true(self):
        kits = np.zeros((4469, 9280), dtype=np.float32)
        kits[4318, 7488:7499] = 1.0 / 11.0
        kits[4468, 8305] = 1.0  # Count Harebourg-analogue row, offered below
        mids = np.array([[4318, 4468]], dtype=np.int32)
        offered = np.array([[[9253, 7490, 9279], [8305, 1, 2]]],
                           dtype=np.int32)
        np.testing.assert_array_equal(
            train._emp_has_kit(mids, kits, offered),
            np.array([[True, True]]))
        # Same ids, offered sets missing every kit spell -> both False.
        offered_miss = np.array([[[9253, 9255, 9279], [1, 2, 3]]],
                                dtype=np.int32)
        np.testing.assert_array_equal(
            train._emp_has_kit(mids, kits, offered_miss),
            np.array([[False, False]]))

    def test_missing_kits_matrix_is_all_false(self):
        mids = np.array([[0, 2, 999]], dtype=np.int32)
        offered = np.array([[[11, 12], [21, 22], [31, 32]]], dtype=np.int32)
        for empty in (np.zeros((0, 0), dtype=np.float32),
                      np.zeros((4, 64), dtype=np.float32)):
            np.testing.assert_array_equal(
                train._emp_has_kit(mids, empty, offered),
                np.array([[False, False, False]]))
        # Unknown species with a real kit row elsewhere still falls back.
        kits = np.zeros((4, 64), dtype=np.float32)
        kits[2, 21] = 1.0
        np.testing.assert_array_equal(
            train._emp_has_kit(mids, kits, offered),
            np.array([[False, True, False]]))

    def test_mismatched_spell_ids_shape_is_all_false(self):
        kits = np.zeros((4, 64), dtype=np.float32)
        kits[2, 21] = 1.0
        mids = np.array([[2]], dtype=np.int32)
        wrong = np.array([[[21, 22], [21, 22]]], dtype=np.int32)
        np.testing.assert_array_equal(
            train._emp_has_kit(mids, kits, wrong), np.array([[False]]))
        np.testing.assert_array_equal(
            train._emp_has_kit(mids, kits, np.array([21, 22])),
            np.array([[False]]))


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class EmpHasKitFallbackTest(unittest.TestCase):
    """Disjoint kit -> heuristic action through the `_opponent_actions`
    blend (not the empirical pass-only degenerate); overlap -> empirical."""

    def _board(self, offered_actor1):
        import jax.numpy as jnp

        B, N, S = 1, 2, 2
        tables = {k: np.zeros((B, N, S), dtype=np.float32)
                  for k in train.TABLE_KEYS}
        tables["spell_ap"][:] = 1.0
        tables["spell_damage"][:] = 10.0
        tables["spell_rmax"][:] = 9.0
        tables["spell_ally"] = np.zeros((B, N, S), dtype=bool)
        tables["spell_element"] = np.zeros((B, N, S), dtype=np.int32)
        tables["spell_ids"] = np.array(
            [[[11, 12], list(offered_actor1)]], dtype=np.int32)
        tables["monster_id"] = np.array([[0, 2]], dtype=np.int32)
        # Scaled Hell Mina analogue: mid 2's kit is {21, 22} (see header).
        kits = np.zeros((4, 64), dtype=np.float32)
        kits[2, 21] = 0.9
        kits[2, 22] = 0.1
        emp_has = train._emp_has_kit(
            tables["monster_id"], kits, tables["spell_ids"])
        tables["emp_has_kit"] = emp_has
        spec = {
            "hp": np.full((B, N), 6.0, dtype=np.float32),
            "max_hp": np.full((B, N), 6.0, dtype=np.float32),
            "ap_max": np.full((B, N), 3.0, dtype=np.float32),
            "mp_max": np.full((B, N), 3.0, dtype=np.float32),
            "power": np.zeros((B, N), dtype=np.float32),
            "res": np.zeros((B, N, 5), dtype=np.float32),
            "dist": np.ones((B, N), dtype=np.float32),
            "initiative": np.ones((B, N), dtype=np.float32),
            "alive": np.ones((B, N), dtype=bool),
            # Enemy (actor 1) acts first: masks only let the acting actor
            # cast, so the heuristic leg must be able to reach actor 1.
            "first_team": np.ones((B,), dtype=np.int32),
        }
        tables_j = {k: jnp.asarray(v) for k, v in tables.items()}
        spec_j = {k: jnp.asarray(v) for k, v in spec.items()}
        cfg = env.Config(allies=1, enemies=1, spells=2, max_rounds=4)
        state = dict(env.initial_state(spec_j, tables_j, cfg))
        # `initial_state` funds only the acting team; give both actors AP so
        # the heuristic leg can actually cast (else it legally passes).
        state["ap"] = state["ap_max"]
        return state, tables_j, cfg, jnp.asarray(kits), emp_has

    def _assert_actions_equal(self, got, want, actor):
        for k in ("move", "spell", "target"):
            np.testing.assert_array_equal(
                np.asarray(got[k])[:, actor], np.asarray(want[k])[:, actor])

    def test_disjoint_kit_uses_heuristic_not_pass(self):
        import jax
        from combat.encounter.heuristic import heuristic_actions

        state, tables, cfg, kits, emp_has = self._board((31, 32))
        np.testing.assert_array_equal(emp_has, np.array([[False, False]]))
        key = jax.random.PRNGKey(5)
        got, _mask = train._opponent_actions(
            state, tables, cfg, "empirical", key, kits_mat=kits)
        heur = heuristic_actions(state, tables, cfg)
        self._assert_actions_equal(got, heur, 1)
        # Heuristic casts on this board; the old pass-only degenerate would
        # have picked the pass slot (cfg.spells).
        self.assertLess(int(np.asarray(got["spell"])[0, 1]), cfg.spells)

    def test_overlapping_kit_uses_empirical(self):
        state, tables, cfg, kits, emp_has = self._board((21, 22))
        np.testing.assert_array_equal(emp_has, np.array([[False, True]]))
        import jax
        key = jax.random.PRNGKey(5)
        got, _mask = train._opponent_actions(
            state, tables, cfg, "empirical", key, kits_mat=kits)
        emp = train._empirical_actions(state, tables, cfg, key, kits)
        self._assert_actions_equal(got, emp, 1)


if __name__ == "__main__":
    unittest.main()
