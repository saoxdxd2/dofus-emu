"""Dest-cell head contract layer (heads48): flag-gated parallel head.

Pins, per the scout design (train/env decoding of the dest choice deferred):
(a) default init carries no dest params and every legacy entry point is
    byte-identical when the flag is off -- even if dest logits/actions are
    present in the dicts it is handed;
(b) `dest_cell=True` init adds exactly one head, `dest` [H, 560], drawn
    after every legacy head (same key -> identical legacy weights), and
    `forward(..., dest_cell=True)` emits it as [B, N, 560] -- only when
    params carry it *and* the caller asks;
(c) greedy/factor gain the dest term only behind `dest_cell=True`;
(d) checkpoint save/load round-trips `dest_cell` and `moves` (the latter
    was dropped on load until now), validates the dest shape, and old
    payloads without either key load with legacy defaults;
(e) registry admission refuses a dest-head checkpoint under the default
    legacy serving layout and admits it under `action_layout="dest_cell"`,
    with `layout_for_width` untouched.
"""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import jax
import numpy as np

from combat.encounter import class_registry, model
from combat.encounter.checkpoint import (config_from_payload,
                                         dest_cell_from_payload,
                                         load_params_config,
                                         save_params_config,
                                         validate_dest_params)
from combat.encounter.env import Config

HIDDEN = 8
FEAT, GLOB = 49, 9
# ACTORS must be cfg.n_actors: forward's t_bias is [n_spells, n_actors].
BATCH, ACTORS = 2, 5


def _params(cfg, dest_cell=False):
    return model.init_params(jax.random.PRNGKey(0), FEAT, GLOB, cfg,
                             hidden=HIDDEN, layers=1, dest_cell=dest_cell)


def _obs(cfg):
    rng = np.random.default_rng(48)
    obs = rng.normal(size=(BATCH, ACTORS, FEAT)).astype(np.float32)
    glob = rng.normal(size=(BATCH, GLOB)).astype(np.float32)
    mask = np.ones((BATCH, ACTORS), dtype=bool)
    return obs, glob, mask


def _masks(cfg, with_dest=True):
    masks = {
        "move": np.ones((BATCH, ACTORS, cfg.n_moves), dtype=bool),
        "spell": np.ones((BATCH, ACTORS, cfg.n_spells), dtype=bool),
        "target": np.ones((BATCH, ACTORS, cfg.n_spells, ACTORS), dtype=bool),
    }
    if with_dest:
        masks["dest"] = np.ones((BATCH, ACTORS, model.DEST_CELLS), dtype=bool)
    return masks


def _actions(cfg):
    shape = (BATCH, ACTORS)
    return {"move": np.zeros(shape, dtype=np.int32),
            "spell": np.zeros(shape, dtype=np.int32),
            "target": np.zeros(shape, dtype=np.int32),
            "dest": np.full(shape, 7, dtype=np.int32)}


def _manual_dest_lp_ent(dest_logits, dest_mask, chosen):
    """Independent numpy recomputation of the dest factor."""
    masked = np.where(dest_mask, dest_logits, -1.0e9)
    z = masked - masked.max(axis=-1, keepdims=True)
    e = np.exp(z)
    lp_all = z - np.log(e.sum(axis=-1, keepdims=True))
    chosen_lp = np.take_along_axis(
        lp_all, chosen[..., None].astype(np.int64), axis=-1)[..., 0]
    ent = -np.sum(np.exp(lp_all) * lp_all, axis=-1)
    return chosen_lp, ent


def _synthetic_params(feat=FEAT, glob=GLOB, dest=False):
    params = {"enc1": [np.zeros((feat, HIDDEN), dtype=np.float32),
                       np.zeros(HIDDEN, dtype=np.float32)],
              "glob": [np.zeros((glob, HIDDEN), dtype=np.float32),
                       np.zeros(HIDDEN, dtype=np.float32)]}
    if dest:
        params["dest"] = [np.zeros((HIDDEN, model.DEST_CELLS), dtype=np.float32),
                          np.zeros(model.DEST_CELLS, dtype=np.float32)]
    return params


class DestAbsentByDefaultTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.params = _params(self.cfg)
        self.obs, self.glob, self.mask = _obs(self.cfg)

    def test_no_dest_params_by_default(self):
        self.assertNotIn("dest", self.params)
        self.assertNotIn("dest_cell", self.params)

    def test_forward_default_output_is_legacy(self):
        out = model.forward(self.params, self.obs, self.glob, self.mask)
        self.assertEqual({"move", "spell", "target", "value"}, set(out))
        self.assertEqual((BATCH, ACTORS, self.cfg.n_moves), out["move"].shape)
        self.assertEqual((BATCH, ACTORS, self.cfg.n_spells), out["spell"].shape)
        self.assertEqual((BATCH, ACTORS, self.cfg.n_spells, ACTORS),
                         out["target"].shape)
        self.assertEqual((BATCH,), out["value"].shape)

    def test_greedy_and_factor_ignore_dest_when_flag_off(self):
        # Even with dest logits/mask/actions handed in, flag off == legacy.
        rich = model.forward(_params(self.cfg, dest_cell=True),
                             self.obs, self.glob, self.mask, dest_cell=True)
        legacy = model.forward(self.params, self.obs, self.glob, self.mask)
        masks = _masks(self.cfg)
        greedy_rich = model.greedy_actions(rich, masks, self.cfg)
        greedy_legacy = model.greedy_actions(legacy, _masks(self.cfg, False),
                                             self.cfg)
        self.assertEqual({"move", "spell", "target"}, set(greedy_rich))
        for key in greedy_legacy:
            np.testing.assert_array_equal(np.asarray(greedy_legacy[key]),
                                          np.asarray(greedy_rich[key]))
        lp_rich, ent_rich = model.factor_logp(rich, masks, _actions(self.cfg),
                                              self.cfg)
        lp_leg, ent_leg = model.factor_logp(
            legacy, _masks(self.cfg, False),
            {k: v for k, v in _actions(self.cfg).items() if k != "dest"},
            self.cfg)
        np.testing.assert_array_equal(np.asarray(lp_leg), np.asarray(lp_rich))
        np.testing.assert_array_equal(np.asarray(ent_leg), np.asarray(ent_rich))


class DestPresentWhenRequestedTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.params = _params(self.cfg, dest_cell=True)
        self.obs, self.glob, self.mask = _obs(self.cfg)

    def test_dest_head_shape_and_legacy_draws_unchanged(self):
        w, b = self.params["dest"]
        self.assertEqual((HIDDEN, model.DEST_CELLS), w.shape)
        self.assertEqual((model.DEST_CELLS,), b.shape)
        legacy = _params(self.cfg)  # same key, flag off
        for key in ("move", "spell", "value1", "value2"):
            for got, want in zip(self.params[key], legacy[key]):
                np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_forward_dest_only_when_params_and_request(self):
        out = model.forward(self.params, self.obs, self.glob, self.mask,
                            dest_cell=True)
        self.assertEqual((BATCH, ACTORS, model.DEST_CELLS), out["dest"].shape)
        # Params carry it but caller did not ask: legacy dict, identical legs.
        off = model.forward(self.params, self.obs, self.glob, self.mask)
        self.assertNotIn("dest", off)
        on = model.forward(_params(self.cfg), self.obs, self.glob, self.mask,
                           dest_cell=True)
        self.assertNotIn("dest", on)
        for key in off:
            np.testing.assert_array_equal(np.asarray(off[key]), np.asarray(out[key]))

    def test_forward_refuses_misshaped_dest_head(self):
        bad = dict(self.params)
        bad["dest"] = (np.zeros((HIDDEN, 559), dtype=np.float32),
                       np.zeros(559, dtype=np.float32))
        with self.assertRaises(ValueError):
            model.forward(bad, self.obs, self.glob, self.mask, dest_cell=True)

    def test_greedy_dest_argmax(self):
        logits = model.forward(self.params, self.obs, self.glob, self.mask,
                               dest_cell=True)
        masks = _masks(self.cfg)
        got = model.greedy_actions(logits, masks, self.cfg, dest_cell=True)
        want = np.argmax(np.where(masks["dest"], np.asarray(logits["dest"]),
                                  -1.0e9), axis=-1)
        np.testing.assert_array_equal(np.asarray(got["dest"]), want)
        self.assertEqual({"move", "spell", "target", "dest"}, set(got))

    def test_greedy_dest_requires_logits(self):
        logits = model.forward(self.params, self.obs, self.glob, self.mask)
        with self.assertRaises(ValueError):
            model.greedy_actions(logits, _masks(self.cfg), self.cfg,
                                 dest_cell=True)

    def test_factor_dest_term_matches_manual(self):
        logits = model.forward(self.params, self.obs, self.glob, self.mask,
                               dest_cell=True)
        masks, actions = _masks(self.cfg), _actions(self.cfg)
        lp, ent = model.factor_logp(logits, masks, actions, self.cfg,
                                    dest_cell=True)
        lp0, ent0 = model.factor_logp(logits, masks, actions, self.cfg)
        dest_lp, dest_ent = _manual_dest_lp_ent(np.asarray(logits["dest"]),
                                                masks["dest"], actions["dest"])
        np.testing.assert_allclose(np.asarray(lp), np.asarray(lp0) + dest_lp,
                                   atol=1e-5)
        np.testing.assert_allclose(np.asarray(ent), np.asarray(ent0) + dest_ent,
                                   atol=1e-5)

    def test_dest_cell_alias_keys_accepted(self):
        logits = model.forward(self.params, self.obs, self.glob, self.mask,
                               dest_cell=True)
        masks = _masks(self.cfg)
        actions = _actions(self.cfg)
        aliased = ({**{k: v for k, v in logits.items() if k != "dest"},
                    "dest_cell": logits["dest"]},
                   {**{k: v for k, v in masks.items() if k != "dest"},
                    "dest_cell": masks["dest"]},
                   {**{k: v for k, v in actions.items() if k != "dest"},
                    "dest_cell": actions["dest"]})
        lp_a, ent_a = model.factor_logp(*aliased, self.cfg, dest_cell=True)
        lp_b, ent_b = model.factor_logp(logits, masks, actions, self.cfg,
                                        dest_cell=True)
        np.testing.assert_array_equal(np.asarray(lp_a), np.asarray(lp_b))
        np.testing.assert_array_equal(np.asarray(ent_a), np.asarray(ent_b))


class CheckpointRoundTripTests(unittest.TestCase):
    def test_round_trip_preserves_dest_and_moves(self):
        cfg = Config(moves=5)
        params = _params(cfg, dest_cell=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_params_config(Path(tmp) / "ckpt.pkl", params, cfg)
            raw = pickle.loads(path.read_bytes())
            loaded, got_cfg = load_params_config(path)
        self.assertTrue(raw["dest_cell"])
        self.assertTrue(raw["config"]["dest_cell"])
        self.assertEqual(5, raw["config"]["moves"])
        self.assertTrue(dest_cell_from_payload(raw))
        self.assertEqual(5, got_cfg.moves)
        self.assertEqual(5, got_cfg.n_moves)
        for got, want in zip(loaded["dest"], params["dest"]):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_moves_survive_load_without_save_helper(self):
        got = config_from_payload({"config": {"moves": 5}})
        self.assertEqual(5, got.moves)

    def test_old_checkpoint_defaults(self):
        got = config_from_payload({"config": {"allies": 1, "enemies": 4}})
        self.assertEqual(3, got.moves)
        self.assertFalse(dest_cell_from_payload({"config": {"allies": 1}}))
        self.assertFalse(validate_dest_params(_synthetic_params()))
        payload = {"params": {"w": np.zeros((2, 2), dtype=np.float32)},
                   "config": {"allies": 1, "enemies": 4}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pkl"
            path.write_bytes(pickle.dumps(payload))
            _params_loaded, got_cfg = load_params_config(path)
        self.assertEqual(3, got_cfg.moves)

    def test_declared_dest_without_head_refused_on_load(self):
        payload = {"params": _synthetic_params(), "config": dict(Config().__dict__),
                   "dest_cell": True}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "liar.pkl"
            path.write_bytes(pickle.dumps(payload))
            with self.assertRaises(ValueError):
                load_params_config(path)

    def test_bad_dest_shape_refused_on_load_and_validate(self):
        params = _synthetic_params(dest=True)
        params["dest"] = [np.zeros((HIDDEN, 559), dtype=np.float32),
                          np.zeros(559, dtype=np.float32)]
        with self.assertRaises(ValueError):
            validate_dest_params(params)
        cfg = Config()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pkl"
            path.write_bytes(pickle.dumps(
                {"params": params, "config": dict(cfg.__dict__)}))
            with self.assertRaises(ValueError):
                load_params_config(path)

    def test_save_refuses_flag_param_disagreement(self):
        cfg = Config()
        with self.assertRaises(ValueError):
            save_params_config(Path("/nonexistent/dest48/never.pkl"),
                               _synthetic_params(dest=True), cfg,
                               dest_cell=False)
        with self.assertRaises(ValueError):
            save_params_config(Path("/nonexistent/dest48/never.pkl"),
                               _synthetic_params(), cfg, dest_cell=True)


class RegistryActionLayoutTests(unittest.TestCase):
    # Empty table/spec key sets emit the legacy (False, False, False, False)
    # layout, i.e. 49/9 at 4 spells -- the synthetic params' declared width.
    def test_layout_for_width_unchanged(self):
        self.assertEqual((False, False, False, False),
                         class_registry.layout_for_width((49, 9)))

    def test_legacy_checkpoint_admitted_by_default(self):
        admitted, detail = class_registry.admit_checkpoint(
            _synthetic_params(), {}, {})
        self.assertTrue(admitted, detail)
        self.assertEqual("legacy", detail["action_layout"])
        self.assertEqual("legacy", detail["checkpoint_action_layout"])

    def test_dest_checkpoint_refused_under_legacy_admission(self):
        with self.assertLogs("combat.encounter.class_registry", level="WARNING"):
            admitted, detail = class_registry.admit_checkpoint(
                _synthetic_params(dest=True), {}, {})
        self.assertFalse(admitted)
        self.assertEqual("action_layout_mismatch", detail["reason"])
        self.assertEqual("dest_cell", detail["checkpoint_action_layout"])
        self.assertEqual("legacy", detail["action_layout"])

    def test_dest_checkpoint_admitted_under_dest_layout(self):
        for layout in ("dest_cell", "dest"):
            with self.subTest(layout=layout):
                admitted, detail = class_registry.admit_checkpoint(
                    _synthetic_params(dest=True), {}, {},
                    action_layout=layout)
                self.assertTrue(admitted, detail)
                self.assertEqual("dest_cell", detail["checkpoint_action_layout"])
                self.assertEqual("dest_cell", detail["action_layout"])

    def test_legacy_checkpoint_admitted_under_dest_serving(self):
        admitted, detail = class_registry.admit_checkpoint(
            _synthetic_params(), {}, {}, action_layout="dest_cell")
        self.assertTrue(admitted, detail)

    def test_width_refusal_keeps_its_reason_ahead_of_action_check(self):
        with self.assertLogs("combat.encounter.class_registry", level="WARNING"):
            admitted, detail = class_registry.admit_checkpoint(
                _synthetic_params(feat=69, dest=True), {}, {})
        self.assertFalse(admitted)
        self.assertEqual("width_mismatch", detail["reason"])

    def test_unknown_action_layout_refused(self):
        with self.assertLogs("combat.encounter.class_registry", level="WARNING"):
            admitted, detail = class_registry.admit_checkpoint(
                _synthetic_params(dest=True), {}, {}, action_layout="warp")
        self.assertFalse(admitted)
        self.assertEqual("unknown_action_layout", detail["reason"])

    def test_admit_for_width_reads_params_dict_layout(self):
        admitted, detail = class_registry.admit_for_width(
            _synthetic_params(dest=True), {}, {})
        self.assertFalse(admitted)
        self.assertEqual("action_layout_mismatch", detail["reason"])
        admitted, _detail = class_registry.admit_for_width(
            _synthetic_params(dest=True), {}, {}, action_layout="dest_cell")
        self.assertTrue(admitted)


if __name__ == "__main__":
    unittest.main()
