"""S5 dest-cell decode wiring: env mask/step/samplers + train
rollout/loss/blend + heuristic dual-decode.

STEP-0 decision (option (b), relative-offset decode): raw dest index
k denotes the point displacement POINTS[k] - POINTS[272] from the
acting actor's cell (see env._DEST_CENTER_CELL). `observe` emits no
cell/coordinate/arena feature, so absolute ids would be blind; widths
are unchanged, legacy/pairwise behaviour is bit-identical behind
`cfg.dest_cell=False`, and these tests pin both.
"""
import unittest

import numpy as np

from combat.encounter import grid_arenas as ga
from combat.encounter.backend import XP
from combat.encounter.env import (Config, _dest_abs_from_raw,
                                  _dest_abs_table, _dest_raw_from_abs,
                                  action_masks, initial_state, observe,
                                  sample_actions, sample_random_actions,
                                  step)


class DestBoard:
    """Synthetic open-field grid board (mirrors TeleportCarryEnvTests)."""

    def _install(self, mid, flags=None):
        if flags is None:
            flags = np.full(ga.NB_CELLS, 3, np.int32)
        arena = ga.build_arena(mid, flags=np.asarray(flags, dtype=np.int32),
                               with_los=True)
        ga._CACHE[(arena.map_id, True)] = arena
        ga._CACHE[(arena.map_id, False)] = arena
        return arena, mid

    @staticmethod
    def _pt(base, dx, dy):
        ox, oy = ga.cell_point(base)
        return ga.POINT_OF[(ox + dx, oy + dy)]

    def _board(self, cells, aid, *, dest=False, sequential=False, mp=None,
               zone=False):
        n = len(cells)
        cfg = Config(allies=1, enemies=n - 1, spells=3, max_rounds=8,
                     max_dist=12, casts_per_turn=4,
                     sequential_casts=sequential, dest_cell=dest)
        if mp is None:
            mp = [3.0] * n

        def col(values=(), dtype=np.float32, default=0.0):
            arr = np.full((1, n, 3), default, dtype)
            for (a, s), v in values:
                arr[0, a, s] = v
            return XP.asarray(arr)

        keys = [(a, s) for a in range(n) for s in (0, 1)]
        tables = {
            "spell_ap": col([(k, 12.0) for k in keys]),
            "spell_rmin": col([(k, 1.0) for k in keys]),
            "spell_rmax": col([(k, 10.0) for k in keys]),
            "spell_damage": col(()), "spell_heal": col(()),
            "spell_element": col((), np.int32),
            "spell_ally": col((), bool),
            "spell_push": col(()),
            "spell_teleport_kind": col(()), "spell_teleport_ref": col(()),
            "spell_swap": col(()), "spell_carry": col(()),
            "spell_throw": col(()),
        }
        if zone:
            tables.update({
                "spell_zone_kind": col(()), "spell_zone_radius": col(()),
                "spell_zone_damage": col(()), "spell_zone_elem": col(()),
                "spell_zone_spell": col(()), "spell_zone_duration": col(()),
                "spell_zone_endturn": col(()),
            })
        spec = {
            "hp": XP.asarray([[200.0] * n]),
            "max_hp": XP.asarray([[200.0] * n]),
            "ap_max": XP.asarray([[12.0] * n], dtype=np.float32),
            "mp_max": XP.asarray([mp], dtype=np.float32),
            "power": XP.zeros((1, n)),
            "res": XP.zeros((1, n, 5)),
            "dist": XP.asarray([[3.0] * n]),
            "initiative": XP.asarray([[3.0, 2.0, 1.0][:n]
                                      + [0.0] * max(0, n - 3)]),
            "alive": XP.asarray([[True] * n]),
            "first_team": XP.asarray([0], dtype=np.int32),
        }
        if aid is not None:
            spec["cell"] = XP.asarray([cells], dtype=np.int32)
            spec["arena_id"] = XP.asarray([aid], dtype=np.int32)
        return spec, tables, cfg

    @staticmethod
    def _set(tables, key, actor, slot, value):
        arr = np.asarray(tables[key]).copy()
        arr[0, actor, slot] = value
        tables[key] = XP.asarray(arr)

    @staticmethod
    def _acts(moves, spells, targets, dests=None):
        acts = {"move": XP.asarray([moves], dtype=np.int32),
                "spell": XP.asarray([spells], dtype=np.int32),
                "target": XP.asarray([targets], dtype=np.int32)}
        if dests is not None:
            acts["dest"] = XP.asarray([dests], dtype=np.int32)
        return acts

    @staticmethod
    def _cell(state, a):
        return int(np.asarray(state["cell"])[0, a])

    def _raw(self, actor_cell, abs_cell):
        raw = int(np.asarray(_dest_raw_from_abs(
            XP.asarray(actor_cell, dtype=np.int32),
            XP.asarray(abs_cell, dtype=np.int32))))
        self.assertGreaterEqual(raw, 0, "abs cell not representable")
        return raw

    def _pair(self, mid, a_off=(0, 0), b_off=(2, 0), **kw):
        arena, aid = self._install(mid)
        base = 210
        cells = [self._pt(base, *a_off), self._pt(base, *b_off)]
        spec, tables, cfg = self._board(cells, aid, **kw)
        return arena, aid, base, cells, spec, tables, cfg


class DestMaskTests(DestBoard, unittest.TestCase):
    def test_mask_legality_and_gates(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999891, dest=True)
        st = initial_state(spec, tables, cfg)
        masks = action_masks(st, tables, cfg)
        self.assertEqual((1, 2, 560), masks["dest"].shape)
        own = cells[0]
        raw_own = self._raw(own, own)
        raw_occ = self._raw(own, cells[1])
        raw_near = self._raw(own, self._pt(base, 1, 0))
        raw_far = self._raw(own, self._pt(base, 6, 0))
        m = np.asarray(masks["dest"])[0, 0]
        self.assertTrue(m[raw_own])
        self.assertFalse(m[raw_occ], "occupied cell must be masked")
        self.assertTrue(m[raw_near])
        self.assertFalse(m[raw_far], "beyond MP masked without teleport")
        # Off-lattice raw indices (decoded abs == -1) are masked.
        tab = np.asarray(_dest_abs_table(np.asarray([own])))[0]
        off = np.flatnonzero(tab < 0)
        self.assertGreater(off.size, 0)
        self.assertFalse(m[off].any())
        # Non-acting actor rows are all-False.
        self.assertFalse(np.asarray(masks["dest"])[0, 1].any())
        # A kind1 teleport spell in the kit opens teleport reach.
        self._set(tables, "spell_teleport_kind", 0, 0, 1.0)
        m2 = np.asarray(action_masks(st, tables, cfg)["dest"])[0, 0]
        self.assertTrue(m2[raw_far])
        self.assertFalse(m2[raw_occ], "teleport reach still excludes occupied")

    def test_mask_unwalkable_and_legacy_key_absence(self):
        base = 210
        flags = np.full(ga.NB_CELLS, 3, np.int32)
        flags[self._pt(base, 1, 0)] = 0
        arena, aid = self._install(999892, flags)
        cells = [self._pt(base, 0, 0), self._pt(base, 2, 0)]
        spec, tables, cfg = self._board(cells, aid, dest=True)
        st = initial_state(spec, tables, cfg)
        m = np.asarray(action_masks(st, tables, cfg)["dest"])[0, 0]
        self.assertFalse(m[self._raw(cells[0], self._pt(base, 1, 0))])
        # Flag off: legacy dict bit-identical (no dest key at all).
        spec2, tables2, cfg2 = self._board(cells, aid, dest=False)
        legacy = action_masks(initial_state(spec2, tables2, cfg2),
                              tables2, cfg2)
        self.assertEqual({"move", "spell", "target", "actor"}, set(legacy))

    def test_pairwise_dest_mask_inert(self):
        spec, tables, cfg = self._board([0, 0], None, dest=True)
        st = initial_state(spec, tables, cfg)
        masks = action_masks(st, tables, cfg)
        self.assertIn("dest", masks)
        self.assertFalse(np.asarray(masks["dest"]).any())


class DestStepTests(DestBoard, unittest.TestCase):
    def test_move_to_dest_exact_despite_hold(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999893, dest=True)
        want = self._pt(base, 1, 0)
        self.assertLessEqual(int(arena.dist[cells[0], want]), 3)
        raw = self._raw(cells[0], want)
        dests = [raw, 272]
        st = step(initial_state(spec, tables, cfg),
                  self._acts([1, 1], [3, 3], [0, 0], dests), tables, cfg)
        self.assertEqual(want, self._cell(st, 0))
        self.assertEqual(cells[0], int(np.asarray(st["prev_cell"])[0, 0]))

    def test_move_dest_beyond_mp_or_occupied_keeps_legacy_hold(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999894, dest=True)
        st0 = initial_state(spec, tables, cfg)
        for bad in (self._pt(base, 6, 0), cells[1]):
            with self.subTest(bad=bad):
                raw = self._raw(cells[0], bad)
                st = step(st0, self._acts([1, 1], [3, 3], [0, 0],
                                          [raw, 272]), tables, cfg)
                self.assertEqual(cells[0], self._cell(st, 0))

    def test_teleport_kind1_lands_dest_and_occupied_noops(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999895, dest=True)
        self._set(tables, "spell_teleport_kind", 0, 0, 1.0)
        far = self._pt(base, 0, 5)
        raw = self._raw(cells[0], far)
        st = step(initial_state(spec, tables, cfg),
                  self._acts([1, 1], [0, 3], [1, 0], [raw, 272]),
                  tables, cfg)
        self.assertEqual(far, self._cell(st, 0))
        # Occupied dest: teleport no-move (walk dest is also illegal).
        raw_occ = self._raw(cells[0], cells[1])
        st = step(initial_state(spec, tables, cfg),
                  self._acts([1, 1], [0, 3], [1, 0], [raw_occ, 272]),
                  tables, cfg)
        self.assertEqual(cells[0], self._cell(st, 0))

    def test_pre_s5_actions_and_flag_off_ignore_dest(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999896, dest=True)
        self._set(tables, "spell_teleport_kind", 0, 0, 1.0)
        # No dest key at all (pre-S5 resumed actions): kind1 no-ops.
        st = step(initial_state(spec, tables, cfg),
                  self._acts([1, 1], [0, 3], [1, 0]), tables, cfg)
        self.assertEqual(cells[0], self._cell(st, 0))
        # Dest handed in under cfg.dest_cell=False: ignored.
        spec2, tables2, cfg2 = self._board(cells, aid, dest=False)
        self._set(tables2, "spell_teleport_kind", 0, 0, 1.0)
        want = self._pt(base, 0, 2)
        # self._pt needs base=210 here (same base in _pair boards)
        raw = self._raw(cells[0], want)
        st = step(initial_state(spec2, tables2, cfg2),
                  self._acts([1, 1], [0, 3], [1, 0], [raw, 272]),
                  tables2, cfg2)
        self.assertEqual(cells[0], self._cell(st, 0))

    def test_zone_center_follows_dest(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999897, dest=True, zone=True)
        self._set(tables, "spell_zone_kind", 0, 0, 1.0)
        self._set(tables, "spell_zone_damage", 0, 0, 10.0)
        self._set(tables, "spell_zone_radius", 0, 0, 0.0)
        center = self._pt(base, 0, 3)
        raw = self._raw(cells[0], center)
        st = step(initial_state(spec, tables, cfg),
                  self._acts([1, 1], [0, 3], [1, 0], [raw, 272]),
                  tables, cfg)
        kinds = np.asarray(st["zone_kind_cell"])[0]
        self.assertEqual(1, int(kinds[center]))
        self.assertEqual(0, int(kinds[cells[1]]))

    def test_sequential_move_to_dest(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999898, dest=True, sequential=True)
        want = self._pt(base, -1, 0)
        raw = self._raw(cells[0], want)
        st = step(initial_state(spec, tables, cfg),
                  self._acts([0, 1], [3, 3], [1, 0], [raw, 272]),
                  tables, cfg)
        self.assertEqual(want, self._cell(st, 0))


class DestSamplingTests(DestBoard, unittest.TestCase):
    def _logits_masks(self):
        import jax
        from combat.encounter import model
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999899, dest=True)
        st = initial_state(spec, tables, cfg)
        obs, glob, amask = observe(st, tables, cfg)
        params = model.init_params(jax.random.PRNGKey(0), obs.shape[-1],
                                   glob.shape[-1], cfg, hidden=8, layers=1)
        self.assertIn("dest", params)  # cfg flag draws the head
        logits = model.forward(params, obs, glob, amask, dest_cell=True)
        masks = action_masks(st, tables, cfg)
        return arena, cells, spec, tables, cfg, st, obs, glob, amask, \
            params, logits, masks

    def test_sample_dest_legal_logp_and_legacy_draws(self):
        import jax
        (arena, cells, spec, tables, cfg, st, obs, glob, amask, params,
         logits, masks) = self._logits_masks()
        key = jax.random.PRNGKey(7)
        got = sample_actions(key, logits, masks, cfg)
        self.assertIn("dest", got)
        dm = np.asarray(masks["dest"])
        dest = np.asarray(got["dest"])
        act = np.asarray(masks["actor"])
        self.assertTrue(np.all(np.take_along_axis(
            dm, dest[..., None], axis=2)[..., 0][act]))
        self.assertTrue(np.all(np.isfinite(np.asarray(got["logp"]))))
        # Legacy draws identical with dest stripped (fold-in stream).
        legacy_logits = {k: v for k, v in logits.items() if k != "dest"}
        legacy_masks = {k: v for k, v in masks.items() if k != "dest"}
        leg = sample_actions(key, legacy_logits, legacy_masks, cfg)
        self.assertNotIn("dest", leg)
        for k in ("move", "spell", "target"):
            np.testing.assert_array_equal(np.asarray(got[k]),
                                          np.asarray(leg[k]))
        # Random sampler also emits legal dest.
        rnd = sample_random_actions(key, masks, cfg)
        self.assertTrue(np.all(np.take_along_axis(
            dm, np.asarray(rnd["dest"])[..., None], axis=2)[..., 0][act]))

    def test_greedy_and_factor_dest_consistent(self):
        from combat.encounter import model
        (arena, cells, spec, tables, cfg, st, obs, glob, amask, params,
         logits, masks) = self._logits_masks()
        greedy = model.greedy_actions(logits, masks, cfg, dest_cell=True)
        want = np.argmax(np.where(np.asarray(masks["dest"]),
                                  np.asarray(logits["dest"]), -1.0e9), axis=-1)
        np.testing.assert_array_equal(np.asarray(greedy["dest"]), want)
        import jax
        acts = sample_actions(jax.random.PRNGKey(3), logits, masks, cfg)
        lp, ent = model.factor_logp(logits, masks, acts, cfg, dest_cell=True)
        self.assertTrue(np.all(np.isfinite(np.asarray(lp))))
        self.assertTrue(np.all(np.isfinite(np.asarray(ent))))
        # Numeric (not finiteness-only): the sampled total logp equals
        # factor_logp's, and the dest delta equals on both sides.
        np.testing.assert_allclose(np.asarray(acts["logp"]), np.asarray(lp),
                                   rtol=1e-5, atol=1e-5)
        leg_logits = {k: v for k, v in logits.items() if k != "dest"}
        leg_masks = {k: v for k, v in masks.items() if k != "dest"}
        leg = sample_actions(jax.random.PRNGKey(3), leg_logits, leg_masks, cfg)
        lp_leg, _ = model.factor_logp(leg_logits, leg_masks, leg, cfg)
        np.testing.assert_allclose(
            np.asarray(acts["logp"]) - np.asarray(leg["logp"]),
            np.asarray(lp) - np.asarray(lp_leg), rtol=1e-5, atol=1e-5)

    def test_observe_width_unchanged_by_dest_flag(self):
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999900, dest=True)
        st = initial_state(spec, tables, cfg)
        on, _, _ = observe(st, tables, cfg)
        spec2, tables2, cfg2 = self._board(cells, aid, dest=False)
        off, _, _ = observe(initial_state(spec2, tables2, cfg2),
                            tables2, cfg2)
        self.assertEqual(on.shape, off.shape)
        np.testing.assert_array_equal(np.asarray(on), np.asarray(off))


class DestTrainTests(DestBoard, unittest.TestCase):
    def test_loss_dest_term_and_legacy_batch(self):
        import jax
        from combat.encounter import model
        from combat.encounter.train import make_loss
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999901, dest=True)
        st = initial_state(spec, tables, cfg)
        obs, glob, amask = observe(st, tables, cfg)
        params = model.init_params(jax.random.PRNGKey(0), obs.shape[-1],
                                   glob.shape[-1], cfg, hidden=8, layers=1)
        masks = action_masks(st, tables, cfg)
        logits = model.forward(params, obs, glob, amask, dest_cell=True)
        acts = sample_actions(jax.random.PRNGKey(5), logits, masks, cfg)
        batch = {
            "obs": obs, "glob": glob, "amask": amask,
            "move": acts["move"], "spell": acts["spell"],
            "target": acts["target"], "dest": acts["dest"],
            "logp": acts["logp"], "value": logits["value"],
            "ret": XP.zeros((1,)),
            "valid": XP.ones((1,), dtype=bool),
            "move_mask": masks["move"], "spell_mask": masks["spell"],
            "target_mask": masks["target"], "dest_mask": masks["dest"],
            "actor_mask": masks["actor"],
        }
        loss_fn = make_loss(cfg)
        (loss, aux), grads = jax.value_and_grad(
            loss_fn, has_aux=True)(params, batch)
        self.assertTrue(np.isfinite(float(loss)))
        dg = np.asarray(grads["dest"][0])
        self.assertGreater(float(np.abs(dg).sum()), 0.0)
        # Legacy batch (no dest keys): dest grads exactly zero.
        legacy_batch = {k: v for k, v in batch.items()
                        if k not in ("dest", "dest_mask")}
        legacy_batch["logp"] = acts["logp"]  # stored logp differs; loss still finite path
        (loss2, _), grads2 = jax.value_and_grad(
            loss_fn, has_aux=True)(params, legacy_batch)
        self.assertTrue(np.isfinite(float(loss2)))
        np.testing.assert_array_equal(np.asarray(grads2["dest"][0]),
                                      np.zeros_like(dg))

    def test_resumed_pre_s5_params_default_fill(self):
        import jax
        from combat.encounter import model
        from combat.encounter.train import _ensure_dest_head
        cfg_off = Config(dest_cell=False)
        cfg_on = Config(dest_cell=True)
        legacy = model.init_params(jax.random.PRNGKey(0), 40, 9, cfg_off,
                                   hidden=8, layers=1)
        self.assertNotIn("dest", legacy)
        filled = _ensure_dest_head(legacy, cfg_on, seed=3)
        w, b = filled["dest"]
        self.assertEqual((8, 560), w.shape)
        self.assertEqual((560,), b.shape)
        for k in ("enc1", "move", "spell"):
            for got, want in zip(filled[k], legacy[k]):
                np.testing.assert_array_equal(np.asarray(got),
                                              np.asarray(want))
        # Flag off: untouched.
        self.assertNotIn("dest", _ensure_dest_head(legacy, cfg_off, 3))

    def test_rollout_stores_dest_and_prepare_batch_flattens(self):
        import jax
        from combat.encounter import model
        from combat.encounter.train import make_rollout, prepare_batch
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999902, dest=True)
        st0 = initial_state(spec, tables, cfg)
        obs, glob, amask = observe(st0, tables, cfg)
        params = model.init_params(jax.random.PRNGKey(0), obs.shape[-1],
                                   glob.shape[-1], cfg, hidden=8, layers=1)
        _, chunked, _ = make_rollout(cfg, 4, opponent="heuristic")
        traj = chunked(params, st0, tables, jax.random.PRNGKey(11))
        self.assertIn("dest", traj)
        self.assertIn("dest_mask", traj)
        dm = np.asarray(traj["dest_mask"])
        dest = np.asarray(traj["dest"])
        self.assertTrue(np.all(np.take_along_axis(
            dm, dest[..., None], axis=3)[..., 0][np.asarray(traj["actor_mask"])]))
        batch = prepare_batch(traj, cfg)
        self.assertEqual((4, 2), batch["dest"].shape)
        self.assertEqual((4, 2, 560), batch["dest_mask"].shape)

    def test_checkpoint_roundtrip_serves_dest_and_legacy_off(self):
        # A saved dest checkpoint must reload with cfg.dest_cell=True
        # (mask/logits live), a pre-dest payload with False untouched.
        import pickle
        import tempfile
        from pathlib import Path

        import jax
        from combat.encounter import model
        from combat.encounter.checkpoint import (load_params_config,
                                                 save_params_config)
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999904, dest=True)
        st = initial_state(spec, tables, cfg)
        obs, glob, amask = observe(st, tables, cfg)
        params = model.init_params(jax.random.PRNGKey(0), obs.shape[-1],
                                   glob.shape[-1], cfg, hidden=8, layers=1)
        self.assertIn("dest", params)
        cfg_off = Config(allies=1, enemies=1, spells=3, max_rounds=8,
                         dest_cell=False)
        legacy = model.init_params(jax.random.PRNGKey(0), obs.shape[-1],
                                   glob.shape[-1], cfg_off, hidden=8,
                                   layers=1)
        self.assertNotIn("dest", legacy)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_params_config(Path(tmp) / "dest.pkl", params, cfg)
            loaded, got_cfg = load_params_config(path)
            # Pre-S5 payload shape: no dest head, no dest_cell key anywhere.
            old_cfg = {k: v for k, v in dict(cfg.__dict__).items()
                       if k != "dest_cell"}
            old_path = Path(tmp) / "legacy.pkl"
            old_path.write_bytes(pickle.dumps({
                "params": jax.tree_util.tree_map(np.asarray, legacy),
                "config": old_cfg}))
            loaded_leg, got_leg = load_params_config(old_path)
        self.assertTrue(got_cfg.dest_cell)
        for got, want in zip(loaded["dest"], params["dest"]):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        masks = action_masks(st, tables, got_cfg)
        self.assertIn("dest", masks)
        self.assertTrue(np.asarray(masks["dest"])[0, 0].any())
        logits = model.forward(loaded, obs, glob, amask,
                               dest_cell=got_cfg.dest_cell)
        self.assertIn("dest", logits)
        got_acts = sample_actions(jax.random.PRNGKey(7), logits, masks,
                                  got_cfg)
        self.assertTrue(np.all(np.take_along_axis(
            np.asarray(masks["dest"]), np.asarray(got_acts["dest"])[..., None],
            axis=2)[..., 0][np.asarray(masks["actor"])]))
        self.assertFalse(got_leg.dest_cell)
        self.assertNotIn("dest", loaded_leg)
        self.assertNotIn("dest", action_masks(st, tables, got_leg))

    def test_train_init_dest_ckpt_without_flag_resumes_dest(self):
        # --init a dest checkpoint WITHOUT --dest-cell: the run must
        # enable cfg.dest_cell from the payload, keep the checkpoint's
        # head verbatim (no graft redraw), and re-stamp dest on save.
        import pickle
        import tempfile
        from pathlib import Path

        import jax
        from combat.encounter import model, train
        from combat.encounter.checkpoint import load_params_config
        B, N, S = 1, 2, 2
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
            "initiative": np.ones((B, N), dtype=np.float32),
            "alive": np.ones((B, N), dtype=bool),
            "first_team": np.zeros((B,), dtype=np.int32),
        })
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            corpus = tmp / "enc.npz"
            np.savez(corpus, **data)
            tables, spec = train.load_encounters(corpus, 1)
            cfgd = Config(allies=1, enemies=1, spells=2, max_rounds=2,
                          dest_cell=True)
            st0 = initial_state(spec, tables, cfgd)
            obs, glob, _ = observe(st0, tables, cfgd)
            init_params = model.init_params(
                jax.random.PRNGKey(0), obs.shape[-1], glob.shape[-1], cfgd,
                hidden=8, layers=1)
            init = tmp / "init.pkl"
            init.write_bytes(pickle.dumps({
                "params": jax.tree_util.tree_map(np.asarray, init_params),
                "config": dict(cfgd.__dict__), "hidden": 8, "layers": 1,
                "dest_cell": True}))
            out = tmp / "out.pkl"
            args = train.build_parser().parse_args([
                "--data", str(corpus), "--out", str(out),
                "--init", str(init), "--allies", "1", "--enemies", "1",
                "--spells", "2", "--max-rounds", "2", "--hidden", "8",
                "--layers", "1", "--iters", "0", "--samples", "1",
                "--seed", "3"])  # deliberately no --dest-cell
            self.assertFalse(args.dest_cell)
            payload = train.train(args)
            loaded, loaded_cfg = load_params_config(out)
        self.assertTrue(payload["dest_cell"])
        self.assertTrue(payload["config"]["dest_cell"])
        self.assertEqual(set(init_params), set(payload["params"]))
        for got, want in zip(payload["params"]["dest"], init_params["dest"]):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        self.assertTrue(loaded_cfg.dest_cell)
        for got, want in zip(loaded["dest"], init_params["dest"]):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_empirical_kit_row_dest_is_own_cell(self):
        # Empirical blend: kit rows take own-cell raw dest (no
        # instruction); only non-kit rows ride the heuristic dest.
        import jax
        from combat.encounter.heuristic import heuristic_actions
        from combat.encounter.train import _opponent_actions
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999905, dest=True)
        for a in (0, 1):
            self._set(tables, "spell_damage", a, 0, 50.0)
            self._set(tables, "spell_teleport_kind", a, 0, 1.0)
        tables["monster_id"] = XP.asarray(np.array([[2, 0]], dtype=np.int32))
        tables["spell_ids"] = XP.asarray(
            np.array([[[21, 22, 23], [11, 12, 13]]], dtype=np.int32))
        tables["emp_has_kit"] = XP.asarray(np.array([[True, False]]))
        kits = np.zeros((3, 32), dtype=np.float32)
        kits[2, 21] = 0.9
        kits[2, 22] = 0.1
        st = initial_state(spec, tables, cfg)
        heur = heuristic_actions(st, tables, cfg)
        own0 = self._raw(cells[0], cells[0])
        # Discriminator: the heuristic's kind1 dest for the kit actor
        # is not its own cell, so own-cell below cannot be the gold.
        self.assertNotEqual(own0, int(np.asarray(heur["dest"])[0, 0]))
        got, _ = _opponent_actions(st, tables, cfg, "empirical",
                                   jax.random.PRNGKey(5),
                                   kits_mat=XP.asarray(kits))
        self.assertEqual(own0, int(np.asarray(got["dest"])[0, 0]))
        self.assertEqual(int(np.asarray(heur["dest"])[0, 1]),
                         int(np.asarray(got["dest"])[0, 1]))

    def test_pairwise_inert_identity(self):
        import jax
        from combat.encounter import model
        spec, tables, cfg_off = self._board([0, 0], None, dest=False)
        cfg_on = Config(allies=1, enemies=1, spells=3, max_rounds=8,
                        max_dist=12, casts_per_turn=4, dest_cell=True)
        st = initial_state(spec, tables, cfg_off)
        a = step(st, self._acts([0, 1], [3, 3], [0, 0]), tables, cfg_off)
        b = step(st, self._acts([0, 1], [3, 3], [0, 0], [3, 4]),
                 tables, cfg_on)
        for k in ("hp", "ap", "mp", "dist", "alive"):
            np.testing.assert_array_equal(np.asarray(a[k]),
                                          np.asarray(b[k]), err_msg=k)
        # Sampling move/spell/target identical with dest head present.
        obs, glob, amask = observe(st, tables, cfg_on)
        params = model.init_params(jax.random.PRNGKey(0), obs.shape[-1],
                                   glob.shape[-1], cfg_on, hidden=8,
                                   layers=1)
        logits = model.forward(params, obs, glob, amask, dest_cell=True)
        masks_on = action_masks(st, tables, cfg_on)
        masks_off = action_masks(st, tables, cfg_off)
        got = sample_actions(jax.random.PRNGKey(9), logits, masks_on, cfg_on)
        leg = sample_actions(jax.random.PRNGKey(9),
                             {k: v for k, v in logits.items() if k != "dest"},
                             masks_off, cfg_off)
        for k in ("move", "spell", "target"):
            np.testing.assert_array_equal(np.asarray(got[k]),
                                          np.asarray(leg[k]))


class DestHeuristicTests(DestBoard, unittest.TestCase):
    def test_heuristic_dest_kind1_adjacent_to_target(self):
        from combat.encounter.heuristic import heuristic_actions
        arena, aid, base, cells, spec, tables, cfg = self._pair(
            999903, dest=True)
        self._set(tables, "spell_damage", 0, 0, 50.0)
        self._set(tables, "spell_teleport_kind", 0, 0, 1.0)
        st = initial_state(spec, tables, cfg)
        out = heuristic_actions(st, tables, cfg)
        self.assertIn("dest", out)
        raw = int(np.asarray(out["dest"])[0, 0])
        abs_cell = int(np.asarray(_dest_abs_from_raw(
            XP.asarray([cells[0]]), XP.asarray([raw])))[0])
        self.assertNotEqual(cells[1], abs_cell)
        self.assertNotEqual(cells[0], abs_cell)
        d = int(arena.dist[abs_cell, cells[1]])
        self.assertEqual(1, d)
        # Flag off: legacy return unchanged.
        spec2, tables2, cfg2 = self._board(cells, aid, dest=False)
        self._set(tables2, "spell_damage", 0, 0, 50.0)
        out2 = heuristic_actions(initial_state(spec2, tables2, cfg2),
                                 tables2, cfg2)
        self.assertEqual({"move", "spell", "target"}, set(out2))

    def test_heuristic_zone_far_corner_not_at_caster_feet(self):
        # Aligned pair (26,7)->(19,0): displacement (-7,-7) is absent
        # from the 560-offset set, so the zone intended centre (the
        # target cell) is unrepresentable from the caster. The
        # heuristic must return a dest_mask-masked raw decoding to
        # abs -1 (the zone spawn's absent representation), and the
        # cast must spawn nothing at the caster's cell.
        from combat.encounter.heuristic import heuristic_actions
        self.assertEqual((26, 7), ga.cell_point(7))
        self.assertEqual((19, 0), ga.cell_point(0))
        arena, aid = self._install(999906)
        cells = [7, 0]
        self.assertLess(int(np.asarray(_dest_raw_from_abs(
            XP.asarray(cells[0]), XP.asarray(cells[1])))), 0)
        spec, tables, cfg = self._board(cells, aid, dest=True, zone=True)
        self._set(tables, "spell_damage", 0, 0, 50.0)
        self._set(tables, "spell_zone_kind", 0, 0, 1.0)
        self._set(tables, "spell_zone_damage", 0, 0, 10.0)
        self._set(tables, "spell_zone_radius", 0, 0, 0.0)
        self._set(tables, "spell_rmax", 0, 0, 60.0)
        st = initial_state(spec, tables, cfg)
        out = heuristic_actions(st, tables, cfg)
        self.assertEqual(0, int(np.asarray(out["spell"])[0, 0]))
        self.assertEqual(1, int(np.asarray(out["target"])[0, 0]))
        raw = int(np.asarray(out["dest"])[0, 0])
        self.assertNotEqual(self._raw(cells[0], cells[0]), raw)
        decoded = int(np.asarray(_dest_abs_from_raw(
            XP.asarray([cells[0]]), XP.asarray([raw])))[0])
        self.assertEqual(-1, decoded)
        masks = action_masks(st, tables, cfg)
        self.assertFalse(bool(np.asarray(masks["dest"])[0, 0, raw]))
        st2 = step(st, out, tables, cfg)
        kinds = np.asarray(st2["zone_kind_cell"])[0]
        self.assertEqual(0, int(kinds[cells[0]]))


class DestBenchmarkConfigTests(unittest.TestCase):
    def test_benchmark_config_from_saved_dest_and_legacy(self):
        # benchmark.config_from_saved dropped dest_cell (the silently-dead
        # dest class fixed for checkpoint.config_from_payload in S5fix1):
        # a dest checkpoint benchmarked through it served with dest off.
        from combat.encounter.benchmark import config_from_saved
        # Declared in the saved config dict (train writes cfg.__dict__).
        got = config_from_saved({"dest_cell": True},
                                Config(allies=2, dest_cell=False))
        self.assertTrue(got.dest_cell)
        self.assertEqual(2, got.allies)  # fallback geometry untouched
        # Full payload: param-tree presence wins even when undeclared,
        # exactly checkpoint.dest_cell_from_payload's contract.
        dest_payload = {
            "params": {"dest": (np.zeros((8, 560), np.float32),
                                np.zeros((560,), np.float32))},
            "config": {},
        }
        self.assertTrue(config_from_saved(dest_payload, Config()).dest_cell)
        # Declared top-level on a full payload also counts.
        declared = {"params": {}, "config": {}, "dest_cell": True}
        self.assertTrue(config_from_saved(declared, Config()).dest_cell)
        # Legacy payloads: no head, no declaration -> False unchanged,
        # even under a dest-on fallback (dest is a fact about the params,
        # not a benchmark override knob like the dice flags).
        self.assertFalse(config_from_saved({}, Config()).dest_cell)
        legacy = {"params": {"enc1": (np.zeros((1, 1), np.float32),)},
                  "config": {"allies": 3}}
        got = config_from_saved(legacy, Config(dest_cell=True))
        self.assertFalse(got.dest_cell)
        self.assertEqual(3, got.allies)


if __name__ == "__main__":
    unittest.main()
