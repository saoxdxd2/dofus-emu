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


# --- S2 unified collector body (w51-unifieds2) ----------------------
# Appended classes only; S0 pins above are untouched. Fixtures mirror
# _golden_rollout's setup (TABLE_KEYS tables, sequential, hidden=8
# layers=0 params PRNGKey(0)) with per-test table mutations; every
# expected array below was probed at base f3d17797 on the stated seeds.


def _uni_setup(batch=2, allies=1, enemies=1, spells=2, casts=4,
               first_team=0, spec_hp=None, ap=1.0, dmg=10.0, rmax=9.0,
               rmin=0.0, ap_max=3.0, dist_val=1.0, limit_cast_turn=None):
    """Unified-collector fixture: (cfg, tables_j, state0, params) with the
    golden setup shape. `limit_cast_turn` adds the LIMIT_TABLES bundle
    (env.py) with spell_max_cast_turn pinned per spell."""
    import jax
    import jax.numpy as jnp
    from combat.encounter import env, model, train

    n = allies + enemies
    tables = {k: np.zeros((batch, n, spells), dtype=np.float32)
              for k in train.TABLE_KEYS}
    tables["spell_ap"][:] = ap
    tables["spell_damage"][:] = dmg
    tables["spell_rmax"][:] = rmax
    tables["spell_rmin"][:] = rmin
    tables["spell_ally"] = np.zeros((batch, n, spells), dtype=bool)
    tables["spell_element"] = np.zeros((batch, n, spells), dtype=np.int32)
    if limit_cast_turn is not None:
        from combat.encounter.env import LIMIT_TABLES
        for k in LIMIT_TABLES:
            tables[k] = np.zeros((batch, n, spells), dtype=np.float32)
        tables["spell_max_cast_turn"][:] = float(limit_cast_turn)
    cfg = Config(allies=allies, enemies=enemies, spells=spells,
                 max_rounds=60, sequential_casts=True,
                 casts_per_turn=casts)
    hp_arr = (jnp.full((batch, n), 100.0) if spec_hp is None
              else jnp.asarray(spec_hp, dtype=jnp.float32))
    spec = {
        "hp": hp_arr,
        "max_hp": jnp.full((batch, n), 100.0),
        "ap_max": jnp.full((batch, n), ap_max),
        "mp_max": jnp.full((batch, n), 3.0),
        "power": jnp.zeros((batch, n)),
        "res": jnp.zeros((batch, n, 5)),
        "dist": jnp.full((batch, n), dist_val),
        "initiative": jnp.zeros((batch, n)),
        "alive": jnp.ones((batch, n), dtype=bool),
        "first_team": jnp.full((batch,), first_team, dtype=np.int32),
    }
    tables_j = {k: jnp.asarray(v) for k, v in tables.items()}
    state0 = env.initial_state(spec, tables_j, cfg)
    obs0, glob0, _ = env.observe(state0, tables_j, cfg)
    params = model.init_params(jax.random.PRNGKey(0), obs0.shape[-1],
                               glob0.shape[-1], cfg, hidden=8, layers=0)
    return cfg, tables_j, state0, params


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedResetWhereTests(unittest.TestCase):
    """Production `_reset_where`: done board takes tray dynamics, live
    board is byte-identical carry on every key (S0 fixture reused)."""

    def test_done_row_tray_live_row_untouched(self):
        import jax.numpy as jnp
        from combat.encounter import train

        tray, stepped, _tables = _damaging_pairwise(steps=2)
        got = train._reset_where(stepped, tray,
                                 jnp.asarray([True, False]))
        _assert_same_keys(self, stepped, got, "production reset_where")
        for key in tray:
            if key in _STATIC_EXCLUDE:
                np.testing.assert_array_equal(
                    np.asarray(got[key]), np.asarray(stepped[key]),
                    err_msg=key)
            else:
                np.testing.assert_array_equal(
                    np.asarray(got[key])[0], np.asarray(tray[key])[0],
                    err_msg=f"done row {key!r}")
                # Unfinished board: state untouched by the reset.
                np.testing.assert_array_equal(
                    np.asarray(got[key])[1], np.asarray(stepped[key])[1],
                    err_msg=f"live row {key!r}")
        self.assertEqual([100.0, 100.0, 100.0, 100.0],
                         np.asarray(got["hp"])[0].tolist())
        self.assertEqual([0.0, 0.0, 0.0, 2.0],
                         np.asarray(got["erosion_total"])[1].tolist())


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedAutoResetTests(unittest.TestCase):
    """Finished board resets in place (tray phi_comp / obs on the next
    row, cum-eroded back to 0); the live board's episode runs on."""

    def test_finished_board_resets_live_board_untouched(self):
        import jax
        import jax.numpy as jnp
        from combat.encounter import env, train

        cfg, tables, state0, params = _uni_setup(
            casts=2, spec_hp=[[15.0, 100.0], [100.0, 100.0]])
        # Ally pass-only (99 AP); the heuristic enemy (10 dmg, 2 casts)
        # kills board 0's 15-hp ally inside the first enemy turn.
        tables = dict(tables)
        tables["spell_ap"] = tables["spell_ap"].at[:, 0, :].set(99.0)
        _roll, chunked, _pmap = train.make_rollout(
            cfg, 4, opponent="heuristic", unified=True, pbrs=True)
        traj = chunked(params, state0, tables, jax.random.PRNGKey(1234))
        self.assertEqual([[False, False], [True, False],
                          [False, False], [True, False]],
                         np.asarray(traj["seg_end"]).tolist())
        self.assertEqual([[-1, -1], [1, -1], [-1, -1], [1, -1]],
                         np.asarray(traj["seg_winner"]).tolist())
        self.assertEqual([2, 0], np.asarray(traj["episodes_done"]).tolist())
        # Zero-progress elimination loss under PBRS ordering is exactly
        # 0.6 * (1 - enemy_frac) = 0.0 (enemy never took a hit).
        self.assertEqual([[0.0, 0.0]] * 4,
                         np.asarray(traj["seg_term"]).tolist())
        tray_phi = train._phi_components_from_state(state0, cfg)
        # Board 0, row 2 on: fresh tray episode -- phi_comp identical to
        # the tray's, cum-eroded exactly 0, obs identical to tray obs
        # (hp restored to tray), while board 1 carries its damage and
        # erosion forward untouched by board 0's resets.
        np.testing.assert_array_equal(np.asarray(traj["phi_comp"])[2, 0],
                                      np.asarray(tray_phi)[0])
        self.assertEqual(0.0, float(np.asarray(traj["phi_comp"])[2, 0, 2]))
        self.assertEqual(0.0, float(np.asarray(traj["phi_comp"])[2, 0, 3]))
        obs_tray, _g, _a = env.observe(state0, tables, cfg)
        # (1e-6, not bitwise: in-scan jit vs eager observe reorder ulps.)
        np.testing.assert_allclose(np.asarray(traj["obs"])[2, 0],
                                   np.asarray(obs_tray)[0],
                                   atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.asarray(traj["phi_comp"])[3, 1],
            np.array([0.721649, 1.0, 0.03, 0.0], dtype=np.float32),
            atol=1e-6, rtol=0)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedEnemyRowsTests(unittest.TestCase):
    """No enemy rows stamped: every row learned/ally, and the ally pass
    row spanning learn->enemy->learn stamps flips == 2 exactly.
    Length=4 with horizon=6 also pins the horizon override."""

    def test_enemy_turn_absorbed_flips_two(self):
        import jax
        from combat.encounter import train

        cfg, tables, state0, params = _uni_setup()
        tables = dict(tables)
        tables["spell_ap"] = tables["spell_ap"].at[:, 0, :].set(99.0)
        tables["spell_ap"] = tables["spell_ap"].at[:, 1, :].set(1.0)
        tables["spell_damage"] = tables["spell_damage"].at[:, 1, :].set(5.0)
        _roll, chunked, _pmap = train.make_rollout(
            cfg, 4, opponent="heuristic", unified=True, horizon=6,
            pbrs=True)
        traj = chunked(params, state0, tables, jax.random.PRNGKey(1234))
        self.assertEqual((6, 2), np.asarray(traj["team"]).shape)
        self.assertEqual([[True, True]] * 6,
                         np.asarray(traj["learned"]).tolist())
        self.assertEqual([[0, 0]] * 6, np.asarray(traj["team"]).tolist())
        self.assertEqual([[False, False]] * 6,
                         np.asarray(traj["done_before"]).tolist())
        self.assertEqual([[0, 0], [2, 2], [0, 0], [2, 2], [0, 0], [2, 2]],
                         np.asarray(traj["flips"]).tolist())
        self.assertEqual([[False, False]] * 6,
                         np.asarray(traj["seg_end"]).tolist())
        self.assertEqual([0, 0], np.asarray(traj["episodes_done"]).tolist())
        self.assertEqual((2,), np.asarray(traj["boot_value"]).shape)
        self.assertEqual((2, 4), np.asarray(traj["boot_phi_comp"]).shape)
        self.assertEqual([0, 0], np.asarray(traj["boot_team"]).tolist())
        self.assertTrue(np.all(np.isfinite(np.asarray(traj["boot_value"]))))


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedPrefixTerminalTests(unittest.TestCase):
    """Enemy opens (first_team=1) and kills the sole ally before any
    learned row: terminal-only rows (learned=False, seg_end, enemy-frame
    win seg_term=2.0), finite dummies, GAE ret=0 end-to-end."""

    def _traj(self, reset_state=None):
        import jax
        from combat.encounter import train

        cfg, tables, state0, params = _uni_setup(
            casts=2, first_team=1,
            spec_hp=[[5.0, 100.0], [5.0, 100.0]])
        factory_kw = ({} if reset_state is None
                      else {"reset_state": reset_state})
        _roll, chunked, _pmap = train.make_rollout(
            cfg, 99, opponent="heuristic", unified=True, horizon=3,
            pbrs=True, **factory_kw)
        return cfg, chunked(params, state0, tables,
                            jax.random.PRNGKey(5)), tables, state0

    def test_terminal_only_rows_and_zero_returns(self):
        from combat.encounter import train

        cfg, traj, _tables, _state0 = self._traj()
        self.assertEqual([[False, False]] * 3,
                         np.asarray(traj["learned"]).tolist())
        self.assertEqual([[True, True]] * 3,
                         np.asarray(traj["seg_end"]).tolist())
        self.assertEqual([[True, True]] * 3,
                         np.asarray(traj["done_before"]).tolist())
        self.assertEqual([[0, 0]] * 3, np.asarray(traj["flips"]).tolist())
        self.assertEqual([[1, 1]] * 3,
                         np.asarray(traj["seg_winner"]).tolist())
        # PBRS win for the acting (enemy) frame: shifted base 2.0.
        np.testing.assert_allclose(np.asarray(traj["seg_term"]),
                                   np.full((3, 2), 2.0, dtype=np.float32),
                                   atol=1e-6, rtol=0)
        self.assertTrue(np.all(np.isfinite(np.asarray(traj["obs"]))))
        self.assertTrue(np.all(np.isfinite(np.asarray(traj["value"]))))
        self.assertTrue(np.all(np.isfinite(np.asarray(traj["logp"]))))
        self.assertEqual([3, 3], np.asarray(traj["episodes_done"]).tolist())
        self.assertEqual([1, 1], np.asarray(traj["boot_team"]).tolist())
        # Post-scan carry is the reset tray: ally frac 5/100, ero 0.
        np.testing.assert_allclose(
            np.asarray(traj["boot_phi_comp"])[:, 0],
            np.full((2,), 0.05, dtype=np.float32), atol=1e-6, rtol=0)
        np.testing.assert_array_equal(
            np.asarray(traj["boot_phi_comp"])[:, 2:],
            np.zeros((2, 2), dtype=np.float32))
        # S1 prepare path end-to-end: hand expectation is ret=0 on every
        # row (terminal-only rows are inactive; GAE cuts carry there)
        # and no valid rows at all.
        flat = train.prepare_batch(traj, cfg, pbrs=True)
        np.testing.assert_array_equal(np.asarray(flat["ret"]),
                                      np.zeros((6,), dtype=np.float32))
        self.assertEqual(0, int(np.asarray(flat["valid"]).sum()))

    def test_explicit_reset_tray_is_threaded(self):
        import jax.numpy as jnp
        from combat.encounter import env

        cfg, tables, state0, _params = _uni_setup(
            casts=2, first_team=1,
            spec_hp=[[5.0, 100.0], [5.0, 100.0]])
        # Alt tray: same board with ally hp 20. The dummy row stamps and
        # boot_phi_comp must read the threaded tray (0.20), not state0.
        alt_spec_hp = jnp.asarray([[20.0, 100.0], [20.0, 100.0]])
        alt_state0 = dict(state0)
        alt_state0["hp"] = alt_spec_hp
        alt_tray = env.initial_state(
            {"hp": alt_spec_hp,
             "max_hp": state0["max_hp"], "ap_max": state0["ap_max"],
             "mp_max": state0["mp_max"], "power": state0["power"],
             "res": state0["res"], "dist": state0["dist"],
             "initiative": state0["initiative"],
             "alive": state0["alive"],
             "first_team": state0["acting_team"]},
            tables, cfg)
        _cfg, traj, _t, _s = self._traj(reset_state=alt_tray)
        np.testing.assert_allclose(
            np.asarray(traj["boot_phi_comp"])[:, 0],
            np.full((2,), 0.20, dtype=np.float32), atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.asarray(traj["phi_comp"])[:, :, 0],
            np.full((3, 2), 0.20, dtype=np.float32), atol=1e-6, rtol=0)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedBootstrapTests(unittest.TestCase):
    """Unfinished horizon: boot stamps present, and prepare/GAE
    bootstraps the last row from V(s_T) + Phi(s_T) (hand formula),
    which differs from the no-boot terminal path."""

    def test_unfinished_horizon_bootstraps(self):
        import jax
        from combat.encounter import train

        cfg, tables, state0, params = _uni_setup()
        tables = dict(tables)
        tables["spell_ap"] = tables["spell_ap"].at[:, 0, :].set(99.0)
        tables["spell_damage"] = tables["spell_damage"].at[:, 1, :].set(5.0)
        _roll, chunked, _pmap = train.make_rollout(
            cfg, 99, opponent="heuristic", unified=True, horizon=4,
            pbrs=True)
        traj = chunked(params, state0, tables, jax.random.PRNGKey(1234))
        self.assertEqual([[False, False]] * 4,
                         np.asarray(traj["seg_end"]).tolist())
        self.assertEqual([0, 0], np.asarray(traj["boot_team"]).tolist())
        self.assertTrue(np.all(np.isfinite(np.asarray(traj["boot_value"]))))
        self.assertEqual([[0, 0], [2, 2], [0, 0], [2, 2]],
                         np.asarray(traj["flips"]).tolist())
        # Hand last-row GAE (team 0 throughout, sign +1): the transition
        # spans flips[-1] team boundaries into s_T, so
        #   delta = gamma*Phi0(s_T) - Phi0(s_last)   (shaping, seg_term 0)
        #           + gamma*V(s_T) - V(s_last)
        #   ret   = delta + V(s_last)
        phi0_last, _phi1_last = train._potentials_from_components(
            np.asarray(traj["phi_comp"])[-1])
        phi0_boot, _phi1_boot = train._potentials_from_components(
            np.asarray(traj["boot_phi_comp"]))
        gamma = (np.float32(0.99)
                 ** np.asarray(traj["flips"])[-1].astype(np.float32))
        hand = ((gamma * phi0_boot - phi0_last)
                + gamma * np.asarray(traj["boot_value"]))
        flat = train.prepare_batch(traj, cfg, pbrs=True)
        ret = np.asarray(flat["ret"]).reshape(4, 2)
        np.testing.assert_allclose(ret[-1], hand, atol=1e-6, rtol=0)
        # The no-boot (terminal) path on the identical trajectory must
        # differ materially on the last row -- bootstrap, not terminal.
        traj_nb = {k: v for k, v in traj.items()
                   if k not in ("boot_value", "boot_team", "boot_phi_comp")}
        flat_nb = train.prepare_batch(traj_nb, cfg, pbrs=True)
        ret_nb = np.asarray(flat_nb["ret"]).reshape(4, 2)
        self.assertGreater(float(np.max(np.abs(ret[-1] - ret_nb[-1]))), 0.1)
        self.assertTrue(np.all(np.isfinite(ret_nb)))


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedSelfPlayTests(unittest.TestCase):
    """opponent="self": no absorption -- enemy-team rows are learned
    rows and flips come only from the learned micro (max 1)."""

    def test_self_play_no_absorption(self):
        import jax
        import jax.numpy as jnp
        from combat.encounter import train

        cfg, tables, state0, params = _uni_setup()
        tables = dict(tables)
        tables["spell_ap"] = jnp.full_like(tables["spell_ap"], 99.0)
        _roll, chunked, _pmap = train.make_rollout(
            cfg, 6, opponent="self", unified=True, pbrs=True)
        traj = chunked(params, state0, tables, jax.random.PRNGKey(1234))
        self.assertEqual([[0, 0], [0, 0], [1, 1], [1, 1], [0, 0], [0, 0]],
                         np.asarray(traj["team"]).tolist())
        self.assertEqual([[True, True]] * 6,
                         np.asarray(traj["learned"]).tolist())
        self.assertEqual([[0, 0], [1, 1], [0, 0], [1, 1], [0, 0], [1, 1]],
                         np.asarray(traj["flips"]).tolist())
        self.assertLessEqual(int(np.asarray(traj["flips"]).max()), 1)
        self.assertEqual([1, 1], np.asarray(traj["boot_team"]).tolist())


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedMaxEnemyTurnTests(unittest.TestCase):
    """Max-length enemy turn: limit-table board (spell_max_cast_turn=2,
    move + 2 casts + pass per enemy) drives a legacy enemy run of
    exactly 8 micros; the unified absorb completes it
    (flips==2, no truncation, acting back to ally for the next row).
    w51-unifieds2fix: the traced tray+tables bound at this fixture is
    12 (see the deviation note in the test body), so the legacy run
    now fits inside the bound instead of equalling it."""

    def test_bound_length_enemy_turn_absorbed(self):
        import jax
        import jax.numpy as jnp
        from combat.encounter import train

        cfg, tables, state0, params = _uni_setup(
            batch=1, enemies=2, casts=2, rmax=2.0, rmin=1.0,
            ap_max=4.0, dmg=5.0, dist_val=5.0, limit_cast_turn=2)
        tables = dict(tables)
        tables["spell_ap"] = tables["spell_ap"].at[:, 0, :].set(99.0)
        # DEVIATION (w51-unifieds2fix, flagged for reviewer): the traced
        # bound replaces the old enemies*(casts_per_turn+2) formula.
        # At this fixture max(ceil(ap_max/min_cost)=ceil(4/1)=4,
        # finite sum spell_max_cast_turn=2+2=4) = 4 casts/enemy, so
        # bound = 2*(2+4) = 12, not the old 2*(2+2) = 8 -- the call and
        # the two assertions below are the unavoidable edits.
        bound = train._enemy_absorb_bound(cfg, state0, tables)
        self.assertEqual(2 * (2 + 4), bound)
        # Legacy fixed rollout: longest consecutive enemy-team run.
        legacy_roll, _c, _p = train.make_rollout(
            cfg, 30, opponent="heuristic")
        legacy = legacy_roll(params, state0, tables,
                             jax.random.PRNGKey(1234))
        run = worst = 0
        for t in np.asarray(legacy["team"])[:, 0].tolist():
            run = run + 1 if t == 1 else 0
            worst = max(worst, run)
        self.assertEqual(8, worst)
        self.assertLessEqual(worst, bound)
        # Unified: the same turns absorb whole (flips 2 on pass rows).
        _roll, chunked, _pmap = train.make_rollout(
            cfg, 4, opponent="heuristic", unified=True, pbrs=True)
        traj = chunked(params, state0, tables, jax.random.PRNGKey(1234))
        self.assertEqual([[0]] * 4, np.asarray(traj["team"]).tolist())
        self.assertEqual([[True]] * 4,
                         np.asarray(traj["learned"]).tolist())
        self.assertEqual([[0], [2], [0], [2]],
                         np.asarray(traj["flips"]).tolist())
        self.assertEqual([[False]] * 4,
                         np.asarray(traj["seg_end"]).tolist())


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedPmapTests(unittest.TestCase):
    """pmap unified: tray sharded beside state in run_chunk in_axes,
    boot stamps per shard, prepare pmap path agrees with single."""

    def test_pmap_unified_matches_single(self):
        import jax
        from combat.encounter import train

        cfg, tables, state0, params = _uni_setup()
        tables = dict(tables)
        tables["spell_ap"] = tables["spell_ap"].at[:, 0, :].set(99.0)
        tables["spell_damage"] = tables["spell_damage"].at[:, 1, :].set(5.0)
        _roll, chunked, pmap_chunked = train.make_rollout(
            cfg, 99, opponent="heuristic", unified=True, horizon=4,
            pbrs=True)
        traj = chunked(params, state0, tables, jax.random.PRNGKey(1234))
        single_ret = np.asarray(
            train.prepare_batch(traj, cfg, pbrs=True)["ret"]).reshape(4, 2)
        n_dev = int(jax.device_count())
        shard = lambda x: np.broadcast_to(
            np.asarray(x)[None, ...], (n_dev,) + np.asarray(x).shape)
        state0_d = jax.tree_util.tree_map(shard, state0)
        tables_d = jax.tree_util.tree_map(shard, tables)
        key_d = jax.random.split(jax.random.PRNGKey(1234), n_dev)
        trajp = pmap_chunked(params, state0_d, tables_d, key_d)
        self.assertEqual((n_dev, 4, 2), np.asarray(trajp["team"]).shape)
        self.assertEqual((n_dev, 4, 2), np.asarray(trajp["flips"]).shape)
        self.assertEqual((n_dev, 2), np.asarray(trajp["boot_value"]).shape)
        self.assertEqual((n_dev, 2, 4),
                         np.asarray(trajp["boot_phi_comp"]).shape)
        self.assertEqual((n_dev, 2),
                         np.asarray(trajp["episodes_done"]).shape)
        flatp = train.prepare_batch(trajp, cfg, pbrs=True)
        retp = np.asarray(flatp["ret"]).reshape(n_dev, 4, 2)
        # Device 0 shard runs the identical single-device trajectory
        # (same key split[0] == PRNGKey(1234)'s first split child is NOT
        # assumed; compare against a fresh chunked run on split[0]).
        traj0 = chunked(params, state0, tables, key_d[0])
        ret0 = np.asarray(
            train.prepare_batch(traj0, cfg, pbrs=True)["ret"]).reshape(4, 2)
        np.testing.assert_allclose(retp[0], ret0, atol=1e-6, rtol=0)
        # And single-device prepare agrees on the shared seed path's
        # last-row bootstrap magnitude (finite, seg-free).
        self.assertTrue(np.all(np.isfinite(single_ret)))


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedTokenBootTests(unittest.TestCase):
    """Token mode: tok_* rows stamp as legacy and boot_value comes from
    the token forward on state_T (finite), flips stay micro-local."""

    def test_token_unified_boot(self):
        import jax
        from combat.encounter import model2, train

        cfg, tables, state0, _params = _uni_setup()
        params = model2.init_params(jax.random.PRNGKey(0), cfg,
                                    d_model=16, layers=0)
        _roll, chunked, _pmap = train.make_rollout(
            cfg, 3, opponent="self", token_model=True, unified=True,
            pbrs=True)
        traj = chunked(params, state0, tables, jax.random.PRNGKey(1))
        self.assertEqual((3, 2, 2, 42), np.asarray(traj["tok_actor"]).shape)
        self.assertEqual([[True, True]] * 3,
                         np.asarray(traj["learned"]).tolist())
        self.assertLessEqual(int(np.asarray(traj["flips"]).max()), 1)
        self.assertEqual((2,), np.asarray(traj["boot_value"]).shape)
        self.assertTrue(np.all(np.isfinite(np.asarray(traj["boot_value"]))))
        self.assertEqual((2, 4), np.asarray(traj["boot_phi_comp"]).shape)
        # prepare_batch consumes the token unified trajectory (tok_*
        # flatten beside obs, unified stamps excluded) without error.
        from combat.encounter import train as _train
        flat = _train.prepare_batch(traj, cfg, pbrs=True)
        self.assertEqual((6, 2, 42), np.asarray(flat["tok_actor"]).shape)


class UnifiedFlagOffTests(unittest.TestCase):
    """Flag-off identity surface: the S0 golden fixture carries no
    unified stamps (legacy key set byte-identical)."""

    def test_flag_off_no_unified_stamps(self):
        traj = _golden_rollout()
        for key in ("flips", "seg_end", "seg_term", "seg_winner",
                    "boot_value", "boot_phi_comp", "boot_team",
                    "episodes_done"):
            self.assertNotIn(key, traj)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedApRichBoundTests(unittest.TestCase):
    """AP-rich regression (w51-unifieds2fix): ap_max=12, min spell
    cost 1, casts_per_turn=4. Sequential mode enforces AP only (no
    aggregate cast cap), so one enemy turn runs 12 casts -- beyond
    the OLD bound enemies*(casts_per_turn+2) = 6. The traced bound
    is 1*(2 + ceil(12/1)) = 14; unified absorbs whole turns:
    flips==2 on learn->enemy->learn rows, zero team-1 learned rows,
    every row terminates acting!=1 (next row + boot_team ally)."""

    def _setup(self):
        import jax.numpy as jnp
        cfg, tables, state0, params = _uni_setup(
            batch=1, casts=4, ap_max=12.0, dmg=1.0)
        tables = dict(tables)
        # Ally pass-only (99 > ap_max 12: never castable); enemy cost 1.
        tables["spell_ap"] = tables["spell_ap"].at[:, 0, :].set(99.0)
        tables["spell_ap"] = tables["spell_ap"].at[:, 1, :].set(1.0)
        return cfg, tables, state0, params

    def test_ap_rich_turn_exceeds_old_bound_unified_absorbs(self):
        import jax
        from combat.encounter import train

        cfg, tables, state0, params = self._setup()
        old_bound = cfg.enemies * (cfg.casts_per_turn + 2)
        self.assertEqual(6, old_bound)
        self.assertEqual(1 * (2 + 12),
                         train._enemy_absorb_bound(cfg, state0, tables))
        # Legacy sequential run: one enemy turn exceeds the old bound.
        legacy_roll, _c, _p = train.make_rollout(
            cfg, 30, opponent="heuristic")
        legacy = legacy_roll(params, state0, tables,
                             jax.random.PRNGKey(1234))
        run = worst = 0
        for t in np.asarray(legacy["team"])[:, 0].tolist():
            run = run + 1 if t == 1 else 0
            worst = max(worst, run)
        self.assertEqual(12, worst)
        self.assertGreater(worst, old_bound)
        # Unified: whole turns absorbed, no enemy row ever stamped.
        _roll, chunked, _pmap = train.make_rollout(
            cfg, 4, opponent="heuristic", unified=True, pbrs=True)
        traj = chunked(params, state0, tables, jax.random.PRNGKey(1234))
        self.assertEqual([[0], [0], [0], [0]],
                         np.asarray(traj["team"]).tolist())
        self.assertEqual([[True]] * 4,
                         np.asarray(traj["learned"]).tolist())
        self.assertEqual(0, int(np.sum(
            np.asarray(traj["learned"]) & (np.asarray(traj["team"]) == 1))))
        self.assertEqual([[0], [2], [0], [2]],
                         np.asarray(traj["flips"]).tolist())
        self.assertEqual([[False]] * 4,
                         np.asarray(traj["seg_end"]).tolist())
        self.assertEqual([0], np.asarray(traj["boot_team"]).tolist())

    def test_refuses_when_no_finite_bound_derivable(self):
        import jax
        import jax.numpy as jnp
        from combat.encounter import train

        cfg, tables, state0, params = self._setup()
        tables = dict(tables)
        tables["spell_ap"] = jnp.zeros_like(tables["spell_ap"])
        with self.assertRaisesRegex(ValueError,
                                    "no finite enemy-turn bound"):
            train._enemy_absorb_bound(cfg, state0, tables)
        _roll, chunked, _pmap = train.make_rollout(
            cfg, 4, opponent="heuristic", unified=True, pbrs=True)
        with self.assertRaisesRegex(ValueError,
                                    "no finite enemy-turn bound"):
            chunked(params, state0, tables, jax.random.PRNGKey(1234))


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedZeroCostBoundTests(unittest.TestCase):
    """Mixed zero-cost hole (w51-unifieds2fix2): one enemy-usable
    spell with spell_ap=0 and no finite spell_max_cast_turn>0 for
    that slot, plus one positive-cost spell. The positive AP
    candidate exists, but the 0-cost slot casts unboundedly
    (ap >= 0 always, auto_done never fires), so every unified
    entry point must refuse: the host helper directly, chunked
    and pmap_chunked via the pre-scan `_refuse_unbounded_enemy_absorb`
    gate (option (b): no traced-raise pattern exists in train.py),
    and eager `rollout` via `_scan_chunk_unified` -> `_scan_enemy_bound`'s
    concrete branch. Positive control: the same 0-cost slot WITH a
    finite cap does not refuse and the traced bound equals the
    host bound."""

    def _setup(self, cap_zero_slot=None):
        cfg, tables, state0, params = _uni_setup(
            batch=1, casts=4, ap_max=12.0, dmg=1.0,
            limit_cast_turn=(2 if cap_zero_slot is not None else None))
        tables = dict(tables)
        # Ally pass-only (99 > ap_max 12); enemy slot 0 free, slot 1 cost 1.
        tables["spell_ap"] = tables["spell_ap"].at[:, 0, :].set(99.0)
        tables["spell_ap"] = tables["spell_ap"].at[:, 1, 0].set(0.0)
        tables["spell_ap"] = tables["spell_ap"].at[:, 1, 1].set(1.0)
        if cap_zero_slot is not None:
            tables["spell_max_cast_turn"] = (
                tables["spell_max_cast_turn"].at[:, 1, 0].set(
                    float(cap_zero_slot)))
        return cfg, tables, state0, params

    def test_mixed_zero_cost_uncapped_refused_helper_and_drivers(self):
        import jax
        from combat.encounter import train

        # Absent cap table, and cap table present but 0 for the
        # zero-cost slot (the other slot's finite cap must not cover it).
        for cap_zero_slot in (None, 0.0):
            cfg, tables, state0, params = self._setup(cap_zero_slot)
            with self.assertRaisesRegex(ValueError,
                                        "no finite enemy-turn bound"):
                train._enemy_absorb_bound(cfg, state0, tables)
            rollout, chunked, pmap_chunked = train.make_rollout(
                cfg, 4, opponent="heuristic", unified=True, pbrs=True)
            with self.assertRaisesRegex(ValueError,
                                        "no finite enemy-turn bound"):
                chunked(params, state0, tables, jax.random.PRNGKey(1234))
            # Eager rollout -> _scan_chunk_unified (concrete) host refuse.
            with self.assertRaisesRegex(ValueError,
                                        "no finite enemy-turn bound"):
                rollout(params, state0, tables, jax.random.PRNGKey(1234))
            # pmap driver: gate fires pre-scan, so sharded inputs are
            # only shaped (never pmap-compiled) on this path.
            n_dev = int(jax.device_count())
            shard = lambda x: np.broadcast_to(
                np.asarray(x)[None, ...], (n_dev,) + np.asarray(x).shape)
            state0_d = jax.tree_util.tree_map(shard, state0)
            tables_d = jax.tree_util.tree_map(shard, tables)
            key_d = jax.random.split(jax.random.PRNGKey(1234), n_dev)
            with self.assertRaisesRegex(ValueError,
                                        "no finite enemy-turn bound"):
                pmap_chunked(params, state0_d, tables_d, key_d)

    def test_zero_cost_with_finite_cap_not_refused(self):
        from combat.encounter import train

        cfg, tables, state0, _params = self._setup(cap_zero_slot=2.0)
        # max(ceil(12/1)=12 AP casts, finite sum 2+2=4) -> 1*(2+12).
        bound = train._enemy_absorb_bound(cfg, state0, tables)
        self.assertEqual(1 * (2 + 12), bound)
        self.assertEqual(bound,
                         train._scan_enemy_bound(cfg, state0, tables))
        # Traced twin does not understate the host bound (equal here).
        traced = int(np.asarray(
            train._traced_enemy_absorb_bound(cfg, state0, tables)))
        self.assertEqual(bound, traced)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedNoEnemyFallbackBoundTests(unittest.TestCase):
    """No-enemy fallback (w51-unifieds2fix3 reviewer counterexample):
    enemies=1, team=[[0,0]], costs=[[0,1],[0,1]],
    caps=[[2,2],[2,2]], ap_max=12. The 0-cost slots carry finite
    caps, so the host allows: budget_max=0 (no enemy rows) -> AP
    term ceil(0/1)=0, finite-sum 4 -> bound 1*(2+4)=6. Pre-fix the
    traced twin selected over enemy rows only (min_pos=inf,
    limit_bound=0 -> bound 2), understating the host. Shapes add
    the batch dim existing fixtures drive ((1,2,2) tables); values
    are exact."""

    def test_no_enemy_fallback_traced_matches_host(self):
        import jax
        import jax.numpy as jnp
        from combat.encounter import train

        cfg = Config(allies=1, enemies=1, spells=2)
        tray = {
            "ap_max": jnp.full((1, 2), 12.0),
            "team": jnp.zeros((1, 2), dtype=jnp.int32),
        }
        tables = {
            "spell_ap": jnp.asarray([[[0.0, 1.0], [0.0, 1.0]]],
                                    dtype=jnp.float32),
            "spell_max_cast_turn": jnp.asarray(
                [[[2.0, 2.0], [2.0, 2.0]]], dtype=jnp.float32),
        }
        host = train._enemy_absorb_bound(cfg, tray, tables)
        self.assertEqual(6, host)
        traced = int(np.asarray(
            train._traced_enemy_absorb_bound(cfg, tray, tables)))
        self.assertEqual(6, traced)
        scanned = int(np.asarray(jax.jit(
            lambda tr, ta: train._scan_enemy_bound(cfg, tr, ta))(
                tray, tables)))
        self.assertEqual(6, scanned)
        self.assertEqual(host, traced)
        self.assertEqual(host, scanned)


# --- w51 S3 additions: train() flags, validation, threading, metrics gate.
# Everything below is additive (S0-S2 pins above untouched). The
# train()-level smokes use a tiny on-disk corpus (B=4, allies=1,
# enemies=1, spells=2, max_rounds=2, hidden=8/layers=1, --devices 1
# single-dev, seed 3) built after the test_ladderbudget corpus shape;
# the wrapped `make_rollout` factory captures the exact kwargs
# train() threads and the chunked rollout's stamps, so threading and
# metrics assertions read the real traj without reaching into train().


class UnifiedS3ParserValidationTests(unittest.TestCase):
    """S3 CLI surface: parser defaults, horizon resolution semantics,
    refusals beside the token/+init refusal, segment-rate helper."""

    def test_parser_defaults_unified_off_horizon_none(self):
        from combat.encounter import train

        args = train.build_parser().parse_args(["--data", "x.npz"])
        self.assertFalse(args.unified_collector)
        self.assertIsNone(args.rollout_horizon)
        args = train.build_parser().parse_args(
            ["--data", "x.npz", "--unified-collector",
             "--rollout-horizon", "8"])
        self.assertTrue(args.unified_collector)
        self.assertEqual(8, args.rollout_horizon)
        # Parser-level raw default stays None flag-on; the 256 pilot
        # resolution is train()'s (pinned in the resolver test).
        args = train.build_parser().parse_args(
            ["--data", "x.npz", "--unified-collector"])
        self.assertTrue(args.unified_collector)
        self.assertIsNone(args.rollout_horizon)

    def test_resolver_horizon_semantics_pinned(self):
        from types import SimpleNamespace

        from combat.encounter import train

        def resolve(unified, horizon, sequential=True, pbrs=True):
            return train._resolve_unified_collector(
                SimpleNamespace(unified_collector=unified,
                                rollout_horizon=horizon),
                sequential, pbrs)

        # Flag-off: horizon ignored / validation-neutral (even <= 0).
        self.assertEqual((False, None), resolve(False, None))
        self.assertEqual((False, None), resolve(False, 0))
        self.assertEqual((False, None),
                         resolve(False, -3, sequential=False, pbrs=False))
        # Flag-on: None -> pilot 256; explicit passes through.
        self.assertEqual((True, 256), resolve(True, None))
        self.assertEqual((True, 8), resolve(True, 8))
        # Hand-built namespace without the attribute reads OFF.
        self.assertEqual((False, None),
                         train._resolve_unified_collector(
                             SimpleNamespace(), True, True))

    def test_resolver_refusals(self):
        from types import SimpleNamespace

        from combat.encounter import train

        def resolve(unified=True, horizon=None, sequential=True, pbrs=True):
            return train._resolve_unified_collector(
                SimpleNamespace(unified_collector=unified,
                                rollout_horizon=horizon),
                sequential, pbrs)

        with self.assertRaisesRegex(ValueError, "requires --sequential"):
            resolve(sequential=False)  # team mode refused v1
        with self.assertRaisesRegex(ValueError, "requires --pbrs"):
            resolve(pbrs=False)
        for bad in (0, -1):
            with self.assertRaisesRegex(
                    ValueError, "rollout-horizon must be positive"):
                resolve(horizon=bad)

    def test_train_validation_raises_before_load(self):
        # Dummy --data proves the refusal fires in train() before
        # load_encounters (mirrors the token+init refusal sites).
        from combat.encounter import train

        cases = [
            (["--unified-collector", "--pbrs"], "requires --sequential"),
            (["--unified-collector", "--sequential"], "requires --pbrs"),
            (["--unified-collector", "--sequential", "--pbrs",
              "--rollout-horizon", "0"], "rollout-horizon must be positive"),
        ]
        for extra, pattern in cases:
            args = train.build_parser().parse_args(
                ["--data", "x.npz", *extra])
            with self.assertRaisesRegex(ValueError, pattern):
                train.train(args)

    def test_segment_win_rates_synthetic(self):
        from combat.encounter import train

        # seg_winner != any single final winner: segments [0, 1, 0]
        # finished (the -1 cells are unfinished rows, not episodes).
        sw = np.array([[0, -1], [1, 0], [-1, -1]], dtype=np.int32)
        se = np.array([[True, False], [True, True], [False, False]])
        self.assertEqual((2 / 3, 1 / 3, 0.0),
                         train._segment_win_rates(sw, se))
        # Board subgroup: board 0 finished [0, 1]; board 1 finished [0].
        self.assertEqual((0.5, 0.5, 0.0), train._segment_win_rates(
            sw, se, board_mask=np.array([True, False])))
        self.assertEqual((1.0, 0.0, 0.0), train._segment_win_rates(
            sw, se, board_mask=np.array([False, True])))
        # No finished segment in the selection -> Nones (win_rate style).
        self.assertEqual((None, None, None), train._segment_win_rates(
            sw, np.zeros_like(se)))
        # Pmap [D, T, B]: boards flatten device-major.
        sw_p = np.broadcast_to(sw[None], (2, 3, 2))
        se_p = np.broadcast_to(se[None], (2, 3, 2))
        self.assertEqual((2 / 3, 1 / 3, 0.0),
                         train._segment_win_rates(sw_p, se_p))
        self.assertEqual((0.5, 0.5, 0.0), train._segment_win_rates(
            sw_p, se_p,
            board_mask=np.array([True, False, True, False])))
        with self.assertRaisesRegex(ValueError, "board_mask length"):
            train._segment_win_rates(sw, se, board_mask=np.array([True]))


def _s3_tiny_corpus(tmp):
    """Tiny train()-loadable corpus: B=4 boards, 1 ally + 1 enemy,
    2 spell slots (the test_ladderbudget corpus shape)."""
    from pathlib import Path

    from combat.encounter import train

    B, N, S = 4, 2, 2
    data = {k: np.zeros((B, N, S), dtype=np.float32)
            for k in train.TABLE_KEYS}
    data["spell_ap"][:] = 1.0
    data["spell_damage"][:] = 10.0
    data["spell_rmax"][:] = 9.0
    data["spell_rmin"][:] = 1.0
    data["spell_element"] = np.zeros((B, N, S), dtype=np.int32)
    data["spell_ally"] = np.zeros((B, N, S), dtype=bool)
    data.update({
        "hp": np.full((B, N), 20.0, dtype=np.float32),
        "max_hp": np.full((B, N), 20.0, dtype=np.float32),
        "ap_max": np.full((B, N), 3.0, dtype=np.float32),
        "mp_max": np.full((B, N), 3.0, dtype=np.float32),
        "power": np.zeros((B, N), dtype=np.float32),
        "res": np.zeros((B, N, 5), dtype=np.float32),
        "dist": np.ones((B, N), dtype=np.float32),
        "initiative": np.zeros((B, N), dtype=np.float32),
        "alive": np.ones((B, N), dtype=bool),
        "first_team": np.zeros((B,), dtype=np.int32),
        "monster_id": np.array([[0, 777]] * B, dtype=np.int32),
    })
    corpus = Path(tmp) / "enc.npz"
    np.savez(corpus, **data)
    return corpus


def _s3_run_train(tmp, extra, iters):
    """Run train() on the tiny corpus with make_rollout wrapped to
    capture the factory call + each training traj's stamp/winner
    arrays. Returns (rows, captured). Single-device (--devices 1)."""
    import contextlib
    import io
    import json
    from pathlib import Path
    from unittest import mock

    from combat.encounter import train

    captured = {}
    real_make = train.make_rollout

    def wrap(cfg, length, **kw):
        rollout_fn, chunked, pmap_chunked = real_make(cfg, length, **kw)
        captured["factory_length"] = int(length)
        captured["factory_kw"] = dict(kw)

        def wrapped_chunked(params, state0, tables, key, chunk=100,
                            reset_state=None):
            traj = chunked(params, state0, tables, key, chunk=chunk,
                           reset_state=reset_state)
            captured.setdefault("reset_passed", []).append(
                reset_state is not None)
            captured.setdefault("reset_is_state0", []).append(
                reset_state is state0)
            captured.setdefault("trajs", []).append({
                k: np.asarray(traj[k])
                for k in ("seg_winner", "seg_end", "seg_term", "flips",
                          "episodes_done", "winner", "learned", "team")
                if k in traj})
            return traj

        return rollout_fn, wrapped_chunked, pmap_chunked

    corpus = _s3_tiny_corpus(tmp)
    args = train.build_parser().parse_args([
        "--data", str(corpus), "--out", str(Path(tmp) / "out.pkl"),
        "--samples", "4", "--iters", str(iters), "--epochs", "1",
        "--eval-every", "5", "--devices", "1",
        "--allies", "1", "--enemies", "1", "--spells", "2",
        "--max-rounds", "2", "--hidden", "8", "--layers", "1",
        "--seed", "3", "--report-json", str(Path(tmp) / "report.json"),
        *extra])
    with mock.patch.object(train, "make_rollout", wrap), \
            contextlib.redirect_stdout(io.StringIO()):
        train.train(args)
    report = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
    return report["rows"], captured


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class UnifiedS3TrainSmokeTests(unittest.TestCase):
    """S3 train()-level wiring: factory threading (unified/horizon/
    pbrs/train_length + per-call tray), prepare consumption, and the
    metrics gate (seg-derived rates + additive episodes fields;
    flag-off legacy row shape)."""

    def test_unified_two_iter_threading_and_metrics_gate(self):
        import tempfile

        from combat.encounter import train

        with tempfile.TemporaryDirectory() as tmp:
            rows, captured = _s3_run_train(
                tmp, ["--sequential", "--pbrs", "--unified-collector",
                      "--rollout-horizon", "8"], iters=2)
        # Factory: train_length == horizon (8), resolved flags threaded.
        self.assertEqual(8, captured["factory_length"])
        kw = captured["factory_kw"]
        self.assertTrue(kw["unified"])
        self.assertEqual(8, kw["horizon"])
        self.assertTrue(kw["pbrs"])  # the single train()-resolved bool
        # Per-call tray: passed every iter, and it IS the rollout
        # start state (train_state0 single-dev, never full state0
        # divergence) -- the wrapped chunked received state0 arg.
        self.assertEqual([True, True], captured["reset_passed"])
        self.assertEqual([True, True], captured["reset_is_state0"])
        self.assertEqual(2, len(rows))
        self.assertEqual(2, len(captured["trajs"]))
        for row, traj in zip(rows, captured["trajs"]):
            # Stamps carried + consumed (prepare ran inside train()):
            # horizon rows/board, all learned, valid == collected.
            self.assertEqual((8, 4), np.asarray(traj["seg_winner"]).shape)
            self.assertTrue(np.all(np.asarray(traj["learned"])))
            self.assertEqual(8, row["sim_steps"])
            self.assertEqual(32, row["batch_steps"])
            self.assertEqual(32, row["valid_steps"])
            # Metrics gate: rates/episodes follow the SEGMENT stamps,
            # not the corrupt last-carry winner (final winner here
            # is the reset tray's -1s, verified below to differ).
            seg_rates = train._segment_win_rates(
                traj["seg_winner"], traj["seg_end"])
            self.assertEqual(seg_rates[0], row["player_win"])
            self.assertEqual(seg_rates[1], row["enemy_win"])
            self.assertEqual(seg_rates[2], row["draw"])
            seg_events = int(np.asarray(traj["seg_end"]).sum())
            self.assertGreater(seg_events, 0)
            self.assertEqual(seg_events, row["episodes_done"])
            self.assertEqual(seg_events, row["episodes"])
            self.assertEqual(
                seg_events,
                int(np.asarray(traj["episodes_done"]).sum()))
            winner_derived = float(
                (np.asarray(traj["winner"]).reshape(-1) == 0).mean())
            self.assertNotEqual(winner_derived, row["player_win"])
            # Gated final_* reads: no segment hp/round stamp exists.
            self.assertIsNone(row["rounds"])
            self.assertIsNone(row["player_hp_left"])
            self.assertIsNone(row["enemy_hp_left"])

    def test_flag_off_train_smoke_legacy_shape(self):
        # Golden-compatible at the make_rollout level (S0
        # GoldenLegacyTrajectoryTests above, untouched); here the
        # train()-level legacy contract: legacy train_length, no
        # threading kwargs' effect, old row fields, no episodes keys.
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            rows, captured = _s3_run_train(
                tmp, ["--sequential"], iters=1)
        # Legacy sequential length: 2*max_rounds * n_actors * 2 = 16.
        self.assertEqual(16, captured["factory_length"])
        kw = captured["factory_kw"]
        self.assertFalse(kw["unified"])
        self.assertIsNone(kw["horizon"])
        self.assertFalse(kw["pbrs"])
        self.assertEqual([False], captured["reset_passed"])
        self.assertEqual(1, len(rows))
        row = rows[0]
        traj = captured["trajs"][0]
        self.assertNotIn("seg_winner", traj)
        self.assertNotIn("episodes_done", traj)
        self.assertNotIn("episodes_done", row)
        self.assertNotIn("episodes", row)
        winner_derived = float(
            (np.asarray(traj["winner"]).reshape(-1) == 0).mean())
        self.assertEqual(winner_derived, row["player_win"])
        self.assertIsInstance(row["rounds"], float)
        self.assertIsInstance(row["player_hp_left"], float)

    def test_pbrs_seg_term_band_matches_train_resolution(self):
        # Honest level (per task): make_rollout-level with the
        # train()-resolved values, reusing the S2 prefix-terminal
        # fixture (enemy opens and kills the sole ally). The
        # resolved pbrs bool is the same single expression train()
        # computes once (`bool(getattr(args, "pbrs", False))`) and
        # passes to BOTH make_rollout and prepare_batch; the seg_term
        # band must follow it (PBRS win 2.0 vs legacy win 1.0), and
        # prepare_batch's S1 path consumes the PBRS stamps.
        import jax

        from combat.encounter import train

        args = train.build_parser().parse_args(
            ["--data", "x.npz", "--sequential", "--pbrs",
             "--unified-collector", "--rollout-horizon", "3"])
        unified_on, horizon = train._resolve_unified_collector(
            args, True, bool(getattr(args, "pbrs", False)))
        self.assertEqual((True, 3), (unified_on, horizon))
        cfg, tables, state0, params = _uni_setup(
            casts=2, first_team=1,
            spec_hp=[[5.0, 100.0], [5.0, 100.0]])

        def run(pbrs_flag):
            _r, chunked, _p = train.make_rollout(
                cfg, 99, opponent="heuristic", unified=unified_on,
                horizon=horizon, pbrs=pbrs_flag)
            return chunked(params, state0, tables,
                           jax.random.PRNGKey(5))

        traj_pbrs = run(True)
        np.testing.assert_allclose(
            np.asarray(traj_pbrs["seg_term"]),
            np.full((3, 2), 2.0, dtype=np.float32), atol=1e-6, rtol=0)
        traj_legacy_term = run(False)
        np.testing.assert_allclose(
            np.asarray(traj_legacy_term["seg_term"]),
            np.full((3, 2), 1.0, dtype=np.float32), atol=1e-6, rtol=0)
        # S1 prepare path on the PBRS-resolved stamps: terminal-only
        # rows are inactive, ret=0, no valid rows (S2 pin, re-derived
        # through the train()-resolved values).
        flat = train.prepare_batch(
            traj_pbrs, cfg, pbrs=bool(getattr(args, "pbrs", False)))
        np.testing.assert_array_equal(
            np.asarray(flat["ret"]), np.zeros((6,), dtype=np.float32))
        self.assertEqual(0, int(np.asarray(flat["valid"]).sum()))


if __name__ == "__main__":
    unittest.main()
