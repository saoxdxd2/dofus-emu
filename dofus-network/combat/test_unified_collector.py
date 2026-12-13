"""S0 red-first pins for the w51 unified collector (design COLLECTOR.md
§§(a)-(d), base main@0754ca80abbb0fe9bce8452965d5bb846b0e8b27).

Pins only -- no behavior code is changed or exercised beyond the legacy
`initial_state` / `step` / `make_rollout` surfaces that exist at base.
S1 (GAE plumbing) and S2 (collector body: `_reset_where`, auto-reset,
enemy absorption) land against these contracts:

1. Tray-vs-step key-set equality: `initial_state(spec, tables, cfg)` keys
   == keys after k sequential `step()` calls, per fixture.
2. Static-key invariance: the COLLECTOR.md §(b) spec-static exclude list
   is byte-identical tray-vs-step-out, licensing S2 to skip those keys
   in `_reset_where`.
3. Golden legacy trajectory through `make_rollout`'s fixed-length
   `rollout` (train.py:1714-1724, factory train.py:1627): exact integer
   arrays, sha256 over obs/glob (exactly-represented env arithmetic,
   stable across thread caps), and 1e-6 float slices for
   logp/value/phi (XLA reduction order reorders ulps between the
   wrapper's thread caps and a bare interpreter -- verified at S0:
   logp sha differed while every value agreed <1e-6). S1/S2 flag-off
   identity checks reuse this fixture shape.
4. Reset-tray equivalence probe: a TEST-LOCAL replica of the design's
   `_reset_where(state, tray, done)` (COLLECTOR.md §(b) lines 171-181)
   applied to a done state -- dynamic keys come from the tray on done
   rows, static keys always from the carry state. S2 ships the real
   helper in train.py; this replica is deleted/retargeted then.

Fixture provenance (copied constructions, read at base):
  * Pairwise: `combat/test_forcedpass.py:25-26` CFG, `:30-63` `_board`,
    `:66-69` `_hold_pass` (imported, not re-typed).
  * Grid: `combat/test_cellobs.py:38-45` CFG/CELLS, `:48-79`
    `_tables`/`_spec` (imported), pass actions after
    `combat/test_cellobs.py:181-184`.
  * Presence-gated blocks ON (kitchen grid, sequential):
    erosion tables after `combat/test_erosion.py:202-207` (the
    `spell_erosion_pct`/`spell_erosion_duration` pair is
    `EROSION_TABLES`, env.py:313; erosion state itself is cfg-gated
    env.py:3375-3389); rule spec columns after
    `combat/test_env_rules.py:96-111`; mult tables after
    `combat/test_multipliers.py:78-95`; aura tables after
    `combat/test_aura.py:86-93` (aura state is grid+tables gated,
    env.py:3565-3592). Spec-static columns (level/push_*/heals/
    fixed_damage/flat_reduction/monster_id/tackle_*) follow the
    presence gates at env.py:3330-3347,3370-3374,3414-3420,
    3660-3685,3686-3695.
  * Golden: setup mirrors `combat/test_pbrs.py:490-527`
    (`CollectorRolloutPhiTest._setup`, jax guard included), driven
    sequential with the fixed-length rollout instead of `chunked`.

Golden regeneration (only after an intentional, reviewed semantics
change): run
    python3 -c "from combat.test_unified_collector import
    _golden_rollout, _sha; t = _golden_rollout();
    [print(k, _sha(t[k])) for k in ('obs','glob')]"
from dofus-network/, paste the new hashes/lists into the GOLDEN
constants below, and note the changing commit in the commit message.
Never regenerate to silence an unexplained drift.
"""

from __future__ import annotations

import hashlib
import unittest
from dataclasses import replace

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter.backend import XP
from combat.encounter.env import Config, initial_state, step
from combat.test_cellobs import CELLS, CFG as GRID_CFG
from combat.test_cellobs import _spec as _grid_spec
from combat.test_cellobs import _tables as _grid_tables
from combat.test_forcedpass import CFG as FP_CFG
from combat.test_forcedpass import _board as _fp_board
from combat.test_forcedpass import _hold_pass as _fp_hold_pass

# COLLECTOR.md §(b) spec-static exclude list, actual state key names
# (arena stacks carry the `_stack` suffix in state, env.py:3593-3599).
# S2's `_reset_where` must exclude exactly these from the tray where.
_STATIC_KEYS = (
    "team", "max_hp", "ap_max", "mp_max", "power", "res", "initiative",
    "level", "push_bonus", "push_reduction", "heals", "fixed_damage",
    "flat_reduction", "monster_id", "rule_kind", "rule_p1", "rule_p2",
    "rule_p3", "tackle_block", "tackle_evade", "arena_id",
    "arena_dist_stack", "arena_los_stack", "arena_walk_stack",
    "arena_neigh_stack", "arena_pool_ids", "cell_obs",
)
_STATIC_EXCLUDE = frozenset(_STATIC_KEYS)


def _assert_same_keys(test, tray, state, label):
    test.assertEqual(set(tray), set(state),
                     f"{label}: tray-only={sorted(set(tray) - set(state))} "
                     f"step-only={sorted(set(state) - set(tray))}")


def _assert_static_equal(test, tray, state, label):
    """Every listed static key present in the tray is exactly preserved
    by step. Returns the present static keys (fixture completeness)."""
    present = []
    for key in _STATIC_KEYS:
        if key not in tray:
            continue
        present.append(key)
        np.testing.assert_array_equal(
            np.asarray(state[key]), np.asarray(tray[key]),
            err_msg=f"{label}: static key {key!r} mutated by step")
    return present


def _pass_actions(batch, n, cfg):
    # After combat/test_cellobs.py:181-184 `_pass_actions`.
    return {"move": np.ones((batch, n), np.int32),
            "spell": np.full((batch, n), cfg.spells, np.int32),
            "target": np.zeros((batch, n), np.int32)}


def _kitchen_board():
    """Grid spec with every presence-gated block ON (see docstring).

    Base is the cellobs grid board (sequential twin) plus: erosion
    tables, rule spec columns, mult tables, aura tables (all zero /
    kind-none payloads -- presence, not payload physics, is the pin),
    and the full spec-static column set.
    """
    cfg = replace(GRID_CFG, sequential_casts=True)
    n, s = cfg.n_actors, cfg.spells
    spec = _grid_spec(CELLS, marker=True)
    spec["level"] = XP.asarray([[10.0, 20.0, 30.0]])
    spec["push_bonus"] = XP.asarray([[1.0, 2.0, 3.0]])
    spec["push_reduction"] = XP.asarray([[0.5, 1.5, 2.5]])
    spec["heals"] = XP.asarray([[5.0, 6.0, 7.0]])
    spec["fixed_damage"] = XP.asarray([[1.0, 2.0, 3.0]])
    spec["flat_reduction"] = XP.asarray(
        [[[1.0, 2.0, 3.0, 4.0, 5.0],
          [6.0, 7.0, 8.0, 9.0, 10.0],
          [11.0, 12.0, 13.0, 14.0, 15.0]]], dtype="float32")
    spec["monster_id"] = XP.asarray([[101, 202, 303]], dtype="int32")
    spec["tackle_block"] = XP.asarray([[1.0, 2.0, 3.0]])
    spec["tackle_evade"] = XP.asarray([[4.0, 5.0, 6.0]])
    # Rule columns after combat/test_env_rules.py:96-111 (kind 15
    # damage_aura with p1=4 on actor 1, kind 9 bodyguard actor 2).
    spec["rule_kind"] = XP.asarray([[0, 15, 9]], dtype="int32")
    spec["rule_p1"] = XP.asarray([[0.0, 4.0, 0.5]])
    spec["rule_p2"] = XP.asarray([[0.0, 0.0, 0.0]])
    spec["rule_p3"] = XP.asarray([[0.0, 0.0, 0.0]])

    tables = _grid_tables()
    # Erosion tables after combat/test_erosion.py:202-207 `extra=`.
    pct = np.zeros((1, n, s), np.float32)
    pct[0, :, 0] = 15.0
    dur = np.zeros((1, n, s), np.float32)
    dur[0, :, 0] = 3.0
    tables["spell_erosion_pct"] = XP.asarray(pct)
    tables["spell_erosion_duration"] = XP.asarray(dur)
    # Mult tables after combat/test_multipliers.py:78-95.
    md = np.zeros((1, n, s, 5), np.float32)
    md[:, :, 0, 3] = 10.0
    mr = np.zeros((1, n, s, 5), np.float32)
    mr[:, :, 1, 3] = -5.0
    tables["spell_mult_dealt"] = XP.asarray(md)
    tables["spell_mult_received"] = XP.asarray(mr)
    dd = np.zeros((1, n, s), np.float32)
    dd[:, :, 0] = -1.0
    tables["spell_mult_dealt_duration"] = XP.asarray(dd)
    rd = np.zeros((1, n, s), np.float32)
    rd[:, :, 1] = 2.0
    tables["spell_mult_received_duration"] = XP.asarray(rd)
    # Aura tables after combat/test_aura.py:86-93 (kind 0 = none;
    # ring width 13 as at test_aura.py:37).
    for key in ("spell_aura_kind", "spell_aura_radius",
                "spell_aura_delta", "spell_aura_elem",
                "spell_aura_spell", "spell_aura_duration",
                "spell_aura_stride", "spell_aura_blocks"):
        tables[key] = XP.zeros((1, n, s))
    tables["spell_aura_ring_dmg"] = XP.zeros((1, n, s, 13))
    tables["spell_aura_ring_heal"] = XP.zeros((1, n, s, 13))
    return spec, tables, cfg


def _damaging_pairwise(steps=2):
    """Forcedpass pairwise board made affordable (test_forcedpass.py:
    101-113 variant): every actor casts slot 0 at actor 3, so hp and
    erosion_total actually move under step."""
    spec, tables = _fp_board(batch=2)
    tables["spell_ap"] = XP.full((2, 4, 2), 2.0)
    tables["spell_damage"] = XP.full((2, 4, 2), 10.0)
    cast = {"move": XP.ones((2, 4), dtype="int32"),
            "spell": XP.zeros((2, 4), dtype="int32"),
            "target": XP.full((2, 4), 3, dtype="int32")}
    tray = initial_state(spec, tables, FP_CFG)
    state = tray
    for _ in range(steps):
        state = step(state, cast, tables, FP_CFG)
    return tray, state, tables


class TrayVsStepKeySetTests(unittest.TestCase):
    """Pin 1: tray key-set == step-out key-set on every fixture."""

    def test_pairwise_historical_board(self):
        # combat/test_forcedpass.py:30-63 board, B=2, 3 hold+pass
        # micros exactly as test_forcedpass.py:115-129 drives it.
        spec, tables = _fp_board(batch=2)
        tray = initial_state(spec, tables, FP_CFG)
        self.assertEqual(27, len(tray))
        state = tray
        for k in range(3):
            state = step(state, _fp_hold_pass(2), tables, FP_CFG)
            _assert_same_keys(self, tray, state, f"pairwise step {k + 1}")
        self.assertEqual([3, 3], np.asarray(state["turn_pos"]).tolist())
        self.assertEqual([1, 1], np.asarray(state["acting_team"]).tolist())

    def test_grid_spec_sequential(self):
        # combat/test_cellobs.py grid board (cells + arena_id=-1
        # fallback stacks + cell_obs marker), sequential twin, passes.
        cfg = replace(GRID_CFG, sequential_casts=True)
        tables = _grid_tables()
        tray = initial_state(_grid_spec(CELLS, marker=True), tables, cfg)
        self.assertEqual(39, len(tray))
        self.assertIn("cell", tray)
        self.assertIn("cell_obs", tray)
        state = tray
        for k in range(3):
            state = step(state, _pass_actions(1, cfg.n_actors, cfg),
                         tables, cfg)
            _assert_same_keys(self, tray, state, f"grid step {k + 1}")

    def test_presence_gated_blocks_on(self):
        # Kitchen grid: erosion + rule + mult + aura state all present
        # in the tray, and step adds/drops nothing.
        spec, tables, cfg = _kitchen_board()
        tray = initial_state(spec, tables, cfg)
        self.assertEqual(75, len(tray))
        for key in ("erosion_total", "erosion_bonus", "erosion_rounds",
                    "erosion_actor_src", "dealt_mult", "received_mult",
                    "dealt_mult_rounds", "received_mult_rounds",
                    "rule_window", "rule_progress", "res_strip",
                    "aura_active", "aura_radius", "aura_anchor",
                    "aura_triggered", "cell", "arena_dist_stack",
                    "cell_obs", "level", "monster_id", "tackle_block"):
            self.assertIn(key, tray, key)
        state = tray
        for k in range(3):
            state = step(state, _pass_actions(1, cfg.n_actors, cfg),
                         tables, cfg)
            _assert_same_keys(self, tray, state, f"kitchen step {k + 1}")


class StaticKeyInvarianceTests(unittest.TestCase):
    """Pin 2: spec-static keys are step-invariant (the S2 exclude list)."""

    def test_static_subset_pairwise_under_damage(self):
        tray, state, _tables = _damaging_pairwise(steps=4)
        # Dynamics really moved (non-vacuous): actor 3 took 4x10 hits.
        self.assertEqual([[100.0, 100.0, 100.0, 60.0]] * 2,
                         np.asarray(state["hp"]).tolist())
        self.assertEqual([[0.0, 0.0, 0.0, 4.0]] * 2,
                         np.asarray(state["erosion_total"]).tolist())
        present = _assert_static_equal(self, tray, state, "pairwise")
        self.assertEqual(
            {"team", "max_hp", "ap_max", "mp_max", "power", "res",
             "initiative"}, set(present))

    def test_static_kitchen_all_listed_keys_present_and_invariant(self):
        spec, tables, cfg = _kitchen_board()
        tray = initial_state(spec, tables, cfg)
        # The kitchen fixture carries every listed static key, so the
        # whole COLLECTOR.md §(b) exclude list is pinned here --
        # including full arena-stack equality ([1,560,560] included;
        # cheap enough that sampled-slice fallback is unnecessary).
        self.assertLessEqual(set(_STATIC_KEYS), set(tray))
        state = tray
        for _ in range(3):
            state = step(state, _pass_actions(1, cfg.n_actors, cfg),
                         tables, cfg)
        present = _assert_static_equal(self, tray, state, "kitchen")
        self.assertEqual(set(_STATIC_KEYS), set(present))

    def test_static_grid_plain_arena_and_cell_obs(self):
        cfg = replace(GRID_CFG, sequential_casts=True)
        tables = _grid_tables()
        tray = initial_state(_grid_spec(CELLS, marker=True), tables, cfg)
        state = step(tray, _pass_actions(1, cfg.n_actors, cfg),
                     tables, cfg)
        present = _assert_static_equal(self, tray, state, "grid")
        for key in ("arena_id", "arena_dist_stack", "arena_los_stack",
                    "arena_walk_stack", "arena_neigh_stack",
                    "arena_pool_ids", "cell_obs"):
            self.assertIn(key, present, key)


def _sha(array):
    arr = np.ascontiguousarray(np.asarray(array))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _golden_rollout():
    """Legacy fixed-length rollout fixture (see module docstring).

    Mirrors combat/test_pbrs.py:493-527 `_setup` (B=2, 1v1, spells=2,
    tables zeroed from train.TABLE_KEYS then ap=1/damage=10/rmax=9,
    params PRNGKey(0) hidden=8 layers=0), sequential, driven through
    make_rollout's fixed `rollout` (train.py:1714) for T=4 with
    opponent="self" and rollout key PRNGKey(1234).
    """
    import jax
    import jax.numpy as jnp
    from combat.encounter import env, model, train

    batch, n, s = 2, 2, 2
    tables = {k: np.zeros((batch, n, s), dtype=np.float32)
              for k in train.TABLE_KEYS}
    tables["spell_ap"][:] = 1.0
    tables["spell_damage"][:] = 10.0
    tables["spell_rmax"][:] = 9.0
    tables["spell_ally"] = np.zeros((batch, n, s), dtype=bool)
    tables["spell_element"] = np.zeros((batch, n, s), dtype=np.int32)
    cfg = Config(allies=1, enemies=1, spells=2, max_rounds=4,
                 sequential_casts=True)
    spec = {
        "hp": jnp.full((batch, n), 100.0),
        "max_hp": jnp.full((batch, n), 100.0),
        "ap_max": jnp.full((batch, n), 3.0),
        "mp_max": jnp.full((batch, n), 3.0),
        "power": jnp.zeros((batch, n)),
        "res": jnp.zeros((batch, n, 5)),
        "dist": jnp.ones((batch, n)),
        "initiative": jnp.zeros((batch, n)),
        "alive": jnp.ones((batch, n), dtype=bool),
        "first_team": jnp.zeros((batch,), dtype=np.int32),
    }
    tables_j = {k: jnp.asarray(v) for k, v in tables.items()}
    state0 = env.initial_state(spec, tables_j, cfg)
    obs0, glob0, _ = env.observe(state0, tables_j, cfg)
    params = model.init_params(jax.random.PRNGKey(0), obs0.shape[-1],
                               glob0.shape[-1], cfg, hidden=8, layers=0)
    rollout, _chunked, _pmap = train.make_rollout(
        cfg, 4, opponent="self")
    return rollout(params, state0, tables_j, jax.random.PRNGKey(1234))


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class GoldenLegacyTrajectoryTests(unittest.TestCase):
    """Pin 3: golden legacy trajectory (flag-off identity surface)."""

    def test_golden_rollout(self):
        traj = _golden_rollout()
        # Exact integer/bool trajectory, T=4 x B=2.
        self.assertEqual(
            [[[1, 0], [1, 0]], [[1, 0], [1, 0]], [[1, 0], [1, 0]],
             [[0, 1], [0, 1]]],
            np.asarray(traj["move"]).tolist())
        self.assertEqual(
            [[[1, 0], [1, 0]], [[0, 0], [0, 0]], [[0, 0], [1, 0]],
             [[0, 1], [0, 1]]],
            np.asarray(traj["spell"]).tolist())
        self.assertEqual(
            [[[1, 0], [1, 0]], [[1, 0], [1, 0]], [[1, 0], [1, 0]],
             [[0, 0], [0, 0]]],
            np.asarray(traj["target"]).tolist())
        self.assertEqual([[0, 0], [0, 0], [0, 0], [1, 1]],
                         np.asarray(traj["team"]).tolist())
        self.assertEqual([[False, False]] * 4,
                         np.asarray(traj["done_before"]).tolist())
        self.assertEqual([[True, True]] * 4,
                         np.asarray(traj["learned"]).tolist())
        self.assertEqual([-1, -1], np.asarray(traj["winner"]).tolist())
        self.assertEqual([[90.0, 70.0], [90.0, 70.0]],
                         np.asarray(traj["final_hp"]).tolist())
        # Float slices (rounded literals, atol 1e-6) ...
        np.testing.assert_allclose(
            np.asarray(traj["logp"]),
            np.array([[[-0.546584, -2.890372], [-0.546584, -2.890372]],
                      [[-0.818415, -2.890372], [-0.818415, -2.890372]],
                      [[-0.799195, -2.890372], [-2.45686, -2.890372]],
                      [[-2.890372, -0.5467], [-2.890372, -0.5467]]],
                     dtype=np.float32),
            atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.asarray(traj["value"]),
            np.array([[0.906042, 0.906042], [0.850632, 0.850632],
                      [0.768533, 0.768533], [0.890984, 0.890984]],
                     dtype=np.float32),
            atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.asarray(traj["phi"])[:, 0],
            np.array([0.0, 0.036364, 0.073469, 0.11134], dtype=np.float32),
            atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.asarray(traj["phi_comp"])[3, 0],
            np.array([1.0, 0.721649, 0.0, 0.03], dtype=np.float32),
            atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.asarray(traj["obs"])[0, 0, 0, :8],
            np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.083333, 0.0, 0.0],
                     dtype=np.float32),
            atol=1e-6, rtol=0)
        self.assertEqual((4, 2, 2, 31), np.asarray(traj["obs"]).shape)
        # ... and byte-exact sha256 over the full float arrays.
        self.assertEqual(
            "404512eda17770741700ff81f7f26086d9fea95c0233dbfb63ddd4ca6bfc258e",
            _sha(traj["obs"]))
        self.assertEqual(
            "7e975d3eb066ebac3b7e1a3d7744c7bc844c6e53ac2db7fe1c12665abfc3e703",
            _sha(traj["glob"]))
        # No sha over logp/value/phi/phi_comp: XLA CPU reduction order
        # (wrapper thread caps vs bare interpreter) reorders float ulps
        # there -- the 1e-6 slices above are the pin for those arrays.


def _reset_where_testlocal(state, tray, done):
    """TEST-LOCAL REPLICA of the COLLECTOR.md §(b) `_reset_where`
    (design lines 176-180) -- S2 ships the real helper in train.py.
    Per-key broadcast `where`: tray value on done rows, carry value
    otherwise; spec-static keys and keys absent from the tray always
    keep the carry value."""
    import jax.numpy as jnp

    out = {}
    for key, value in state.items():
        if key in _STATIC_EXCLUDE or key not in tray:
            out[key] = value
            continue
        d = done.reshape(done.shape + (1,) * (np.asarray(value).ndim - 1))
        out[key] = jnp.where(d, tray[key], value)
    return out


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class ResetWhereProbeTests(unittest.TestCase):
    """Pin 4: where(done, tray, state) contract on a stepped state."""

    def test_done_row_takes_tray_dynamic_state_static(self):
        import jax.numpy as jnp

        tray, stepped, _tables = _damaging_pairwise(steps=2)
        # Non-vacuous: dynamics moved, statics did not (pins 1-2).
        self.assertFalse(np.array_equal(np.asarray(stepped["hp"]),
                                        np.asarray(tray["hp"])))
        done = jnp.asarray([True, False])
        got = _reset_where_testlocal(stepped, tray, done)
        _assert_same_keys(self, stepped, got, "reset_where")
        for key in tray:
            if key in _STATIC_EXCLUDE:
                np.testing.assert_array_equal(
                    np.asarray(got[key]), np.asarray(stepped[key]),
                    err_msg=key)
            else:
                np.testing.assert_array_equal(
                    np.asarray(got[key])[0], np.asarray(tray[key])[0],
                    err_msg=f"done row {key!r}")
                np.testing.assert_array_equal(
                    np.asarray(got[key])[1], np.asarray(stepped[key])[1],
                    err_msg=f"live row {key!r}")
        # Concrete witnesses: board 0 resets to the tray, board 1
        # keeps its stepped hp/erosion.
        self.assertEqual([100.0, 100.0, 100.0, 100.0],
                         np.asarray(got["hp"])[0].tolist())
        self.assertEqual([100.0, 100.0, 100.0, 80.0],
                         np.asarray(got["hp"])[1].tolist())
        self.assertEqual([0.0, 0.0, 0.0, 2.0],
                         np.asarray(got["erosion_total"])[1].tolist())

    def test_no_done_is_identity_and_state_only_key_kept(self):
        import jax.numpy as jnp

        tray, stepped, _tables = _damaging_pairwise(steps=1)
        extra = jnp.zeros((2, 4), dtype=jnp.float32)
        state = {**stepped, "extra_dyn": extra}
        got = _reset_where_testlocal(
            state, tray, jnp.asarray([False, False]))
        for key in stepped:
            np.testing.assert_array_equal(
                np.asarray(got[key]), np.asarray(stepped[key]),
                err_msg=key)
        # Key absent from the tray keeps the carry value even on a
        # done row (design: `k not in tray` arm).
        got_done = _reset_where_testlocal(
            state, tray, jnp.asarray([True, True]))
        np.testing.assert_array_equal(np.asarray(got_done["extra_dyn"]),
                                      np.asarray(extra))


if __name__ == "__main__":
    unittest.main()
