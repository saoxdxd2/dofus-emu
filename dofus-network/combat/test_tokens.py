"""Token-model schema, kill-gate derivation, model2 heads, legacy pin.

Spike contract (kaggle-out/transpike/REPORT.md §1/§2/§7): 44-token
sequence (global 1 + actors 5 + spells 25 + summon pools 5 + zones 8),
widths actor42/spell59/summon8/zone12/global10, spell-as-token pointer
head with head shapes identical to the legacy net, d128/L4/4heads,
behind `--token-model` (default OFF = legacy path bit-identical).

Pins, each against the number a wrong implementation moves:
  schema      widths/names, canonical class order, PASS token
  pack build  shapes/dtypes on real iop_default (feat81) +
              foggernaut_boss (feat99) rows; monster_id value never
              fed (mutating ids changes no token); absent tables ->
              zeros + presence bits 0, never a crash
  killgate    foggernaut 3212 (mask a,F3287) derives enemy permit 0
              while pack spell_kill stays raw 1; A-permit spells
              (incl. an A,F-shaped mask) derive enemy 1; 5471 (a,P,..
              ) derives enemy 0 (unpriced P-only rows contribute no
              priced summoner permit either)
  parity      live-state builder == pack builder at t0 (float noise)
  model2      param-count pins (649,732 / 721,972 with dest), head
              shapes == legacy model.forward, dest contract,
              sequential mover rows == full rows (others zero),
              pad tokens do not move mover/valid logits, one CE
              Adam step finite and decreasing
  legacy      --token-model default False; legacy init draw order and
              geometry unchanged; legacy rollout trajectories carry
              no tok_* keys and keep obs widths, token rollouts do
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from combat.encounter import model, model2, tokens, train
from combat.encounter.backend import HAS_JAX
from combat.encounter.env import Config, initial_state

PACKS2 = Path("/home/sao/kaggle-out/regenwave3/packs2")
IOP_PACK = PACKS2 / "enc_iop_default.npz"
FOG_PACK = PACKS2 / "enc_foggernaut_boss.npz"
SPELLS_JSONL = tokens.SPELLS_JSONL
PACKS_OK = IOP_PACK.is_file() and FOG_PACK.is_file() and SPELLS_JSONL.is_file()

CFG = Config(allies=1, enemies=4, spells=4, max_rounds=60)


def _pack(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _feat_index(table):
    return {name: i for i, (name, _t) in enumerate(table)}


class SchemaTest(unittest.TestCase):
    def test_widths_are_spike_exact(self):
        self.assertEqual(tokens.FEATURE_WIDTHS,
                         {"actor": 42, "spell": 59, "summon": 8,
                          "zone": 12, "global": 10})
        self.assertEqual(len(tokens.TOKEN_CLASSES), 16)
        for table in (tokens.ACTOR_FEATURES, tokens.SPELL_FEATURES,
                      tokens.SUMMON_FEATURES, tokens.ZONE_FEATURES,
                      tokens.GLOBAL_FEATURES):
            names = [n for n, _ in table]
            self.assertEqual(len(names), len(set(names)), names)

    def test_class_order_mirrors_registry(self):
        from combat.encounter.class_registry import BREED_SLUGS
        # BREED_SLUGS maps breed id -> slug; token order mirrors slug order.
        self.assertEqual(tokens.TOKEN_CLASSES, tuple(BREED_SLUGS.values()))
        self.assertEqual(tokens.CLASS_VOCAB["iop"], 7)
        self.assertEqual(tokens.CLASS_VOCAB["foggernaut"], 14)

    def test_every_feature_source_tagged(self):
        prefixes = ("pack:", "pack/state:", "state:", "derived",
                    "killgate", "1 iff", "constant", "tables:")
        for table in (tokens.ACTOR_FEATURES, tokens.SPELL_FEATURES,
                      tokens.SUMMON_FEATURES, tokens.ZONE_FEATURES,
                      tokens.GLOBAL_FEATURES):
            for _name, tag in table:
                self.assertTrue(tag.startswith(prefixes), tag)


@unittest.skipUnless(PACKS_OK, "packs2 fixtures / spells.jsonl absent")
class PackBuilderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = tokens.load_spells_index()

    def build(self, path, rows=np.arange(4)):
        return tokens.build_tokens(_pack(path), rows, spells_index=self.index)

    def test_shapes_dtypes_feat81_and_feat99(self):
        for path, cls_id in ((IOP_PACK, 7), (FOG_PACK, 14)):
            out = self.build(path)
            self.assertEqual(out["shapes"]["actor"], (4, 5, 42))
            self.assertEqual(out["shapes"]["spell"], (4, 5, 5, 59))
            self.assertEqual(out["shapes"]["spell_flat"], (4, 25, 59))
            self.assertEqual(out["shapes"]["summon"], (4, 5, 8))
            self.assertEqual(out["shapes"]["zone"], (4, 8, 12))
            self.assertEqual(out["shapes"]["global"], (4, 10))
            self.assertEqual(out["actor"].dtype, np.float32)
            self.assertEqual(out["spell"].dtype, np.float32)
            self.assertTrue(np.all(out["class_ids"] == cls_id))
            # flat is the spell tensor reshaped, PASS included
            np.testing.assert_array_equal(
                out["spell_flat"].reshape(4, 5, 5, 59), out["spell"])

    def test_pass_token_and_masks(self):
        out = self.build(FOG_PACK)
        si = _feat_index(tokens.SPELL_FEATURES)
        pas = out["spell"][:, :, 4, :]
        self.assertTrue(np.all(pas[..., si["is_pass"]] == 1.0))
        self.assertTrue(np.all(pas[..., si["spell_valid"]] == 1.0))
        rest = [i for i in range(59) if i not in (si["is_pass"], si["spell_valid"])]
        self.assertTrue(np.all(pas[..., rest] == 0.0))
        # fog slot0 slot2 is id 0 (pad): mask False; PASS always True
        self.assertEqual(int(out["spell_ids"][0, 0, 2]), 0)
        sm = out["spell_mask"].reshape(4, 5, 5)
        self.assertFalse(bool(sm[0, 0, 2]))
        self.assertTrue(bool(sm[:, :, 4].all()))
        # v18 packs: no zone_shape/eroded/aura tables anywhere
        for name in ("zone_shape_src_present", "eroded_src_present",
                     "aura_src_present"):
            self.assertTrue(np.all(out["spell"][..., si[name]] == 0.0), name)
        self.assertTrue(np.all(out["zone"] == 0.0))
        self.assertFalse(bool(out["zone_mask"].any()))

    def test_monster_id_value_never_fed(self):
        pack = _pack(IOP_PACK)
        base = tokens.build_tokens(pack, np.arange(3), spells_index=self.index)
        mutated = dict(pack)
        # Same >0 pattern, wildly different id values (0 stays 0).
        mutated["monster_id"] = np.where(
            pack["monster_id"][:3] > 0, pack["monster_id"][:3] * 7919 + 13, 0)
        # build_tokens slices rows itself; hand it the mutated full pack
        out2 = tokens.build_tokens(mutated, np.arange(3), spells_index=self.index)
        np.testing.assert_array_equal(out2["actor"], base["actor"])
        ai = _feat_index(tokens.ACTOR_FEATURES)
        self.assertTrue(set(np.unique(
            base["actor"][..., ai["monster_present"]])) <= {0.0, 1.0})


@unittest.skipUnless(PACKS_OK, "packs2 fixtures / spells.jsonl absent")
class KillgateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = tokens.load_spells_index()

    def test_3212_enemy_zero_a_positive_p_summoner(self):
        ids = np.array([[[3212, 415, 5471, 600]]], dtype=np.int32)
        enemy, summoner, cov = tokens.killgate_arrays(ids, spells_index=self.index)
        self.assertEqual(float(enemy[0, 0, 0]), 0.0)   # 3212 a,F3287
        self.assertEqual(float(cov[0, 0, 0]), 1.0)
        self.assertEqual(float(enemy[0, 0, 1]), 1.0)   # 415 mask A
        self.assertEqual(float(enemy[0, 0, 3]), 1.0)   # 600 mask A
        self.assertEqual(float(enemy[0, 0, 2]), 0.0)   # 5471 a,P,F4230
        # kill_mask_columns reads PRICED rows only (require_enemy), and
        # no shipped spell mixes A/M with P -- so the summoner permit
        # of an unpriced P-only kill contributes 0 by construction.
        self.assertEqual(float(summoner[0, 0, 2]), 0.0)
        self.assertEqual(float(cov[0, 0, 2]), 1.0)

    def test_an_a_f_positive_example_derives_enemy_one(self):
        found = None
        for sid, rec in self.index.items():
            for lv in rec.get("levels") or []:
                for e in lv.get("effects") or []:
                    m = str(e.get("target_mask", ""))
                    if e.get("effect_id") == 141 and m.startswith("A,") and ",F" in m:
                        found = sid
                        break
                if found:
                    break
            if found:
                break
        self.assertIsNotNone(found, "no A,F-shaped 141 row in spells.jsonl")
        enemy, _s, cov = tokens.killgate_arrays(
            np.array([[[found]]]), spells_index=self.index)
        self.assertEqual(float(enemy[0, 0, 0]), 1.0)
        self.assertEqual(float(cov[0, 0, 0]), 1.0)

    def test_fog_pack_slot0_gated_zero_raw_one(self):
        out = tokens.build_tokens(_pack(FOG_PACK), np.arange(2),
                                  spells_index=self.index)
        si = _feat_index(tokens.SPELL_FEATURES)
        self.assertEqual([int(x) for x in out["spell_ids"][0, 0]],
                         [3212, 3219, 0, 3215])
        self.assertEqual(float(out["spell"][0, 0, 0, si["kill_raw"]]), 1.0)
        self.assertEqual(float(out["spell"][0, 0, 0, si["kill_gated_enemy"]]), 0.0)
        self.assertEqual(float(out["spell"][0, 0, 0, si["killgate_src_present"]]), 1.0)

    def test_no_index_no_gated_columns_is_honest_zero(self):
        enemy, summoner, cov = tokens.killgate_arrays(
            np.array([[[3212]]]), spells_index=None)
        self.assertEqual((float(enemy.max()), float(summoner.max()),
                          float(cov.max())), (0.0, 0.0, 0.0))


def _minimal_pack(B=2, N=5, S=4, **extra):
    rng = np.random.default_rng(0)
    pack = {
        "hp": np.full((B, N), 1000.0, np.float32),
        "max_hp": np.full((B, N), 1000.0, np.float32),
        "alive": np.ones((B, N), bool),
        "ap_max": np.full((B, N), 8.0, np.float32),
        "mp_max": np.full((B, N), 4.0, np.float32),
        "res": np.zeros((B, N, 5), np.float32),
        "power": np.zeros((B, N), np.float32),
        "dist": np.broadcast_to(np.abs(np.arange(N)[:, None] - np.arange(N)[None, :]) * 3.0,
                                (B, N, N)).copy().astype(np.float32),
        "initiative": np.arange(N, dtype=np.float32)[None, :].repeat(B, 0),
        "first_team": np.zeros(B, np.int32),
        "spell_ids": np.full((B, N, S), 100, np.int32),
    }
    pack.update(extra)
    return pack


class AbsentTablesTest(unittest.TestCase):
    def test_minimal_pack_builds_with_presence_zero(self):
        out = tokens.build_tokens(_minimal_pack(), np.arange(2),
                                  spells_index={})
        self.assertEqual(out["actor"].shape, (2, 5, 42))
        si = _feat_index(tokens.SPELL_FEATURES)
        for name in ("zone_shape_src_present", "eroded_src_present",
                     "aura_src_present", "killgate_src_present"):
            self.assertTrue(np.all(out["spell"][..., si[name]] == 0.0), name)
        ai = _feat_index(tokens.ACTOR_FEATURES)
        self.assertTrue(np.all(out["actor"][..., ai["zone_live_src_present"]] == 0.0))

    def test_zone_shape_table_flips_presence_bit(self):
        pack = _minimal_pack(spell_zone_shape=np.ones((2, 5, 4), np.float32))
        out = tokens.build_tokens(pack, np.arange(2), spells_index={})
        si = _feat_index(tokens.SPELL_FEATURES)
        # Real slots only: the appended PASS token is all-zero here.
        self.assertTrue(np.all(
            out["spell"][:, :, :-1, si["zone_shape_src_present"]] == 1.0))
        self.assertTrue(np.all(
            out["spell"][:, :, :-1, si["eroded_src_present"]] == 0.0))


@unittest.skipUnless(PACKS_OK, "packs2 fixtures / spells.jsonl absent")
class StateParityTest(unittest.TestCase):
    def test_live_builder_matches_pack_builder_at_t0(self):
        from combat.encounter.train import load_encounters, _inject_token_static_tables
        index = tokens.load_spells_index()
        for path in (IOP_PACK, FOG_PACK):
            tables, spec = load_encounters(path, 4)
            _inject_token_static_tables(tables, spec, path)
            state = initial_state(spec, tables, CFG)
            live = tokens.build_tokens_from_state(state, tables, CFG)
            pack = _pack(path)
            rows = np.arange(int(pack["hp"].shape[0]) - 4, int(pack["hp"].shape[0]))
            ref = tokens.build_tokens(pack, rows, spells_index=index)
            for key in ("actor", "spell", "summon", "global"):
                np.testing.assert_allclose(
                    np.asarray(live[key], dtype=np.float32), ref[key],
                    atol=1e-5, err_msg=f"{path.name} {key}")
            np.testing.assert_array_equal(
                np.asarray(live["spell_mask"]), ref["spell_mask"])
            np.testing.assert_array_equal(
                np.asarray(live["class_ids"]), ref["class_ids"])


class Model2Test(unittest.TestCase):
    def test_param_count_pins(self):
        from combat.encounter.backend import random as brandom
        import jax
        p = model2.init_params(jax.random.PRNGKey(0), CFG)
        self.assertEqual(model2.param_count(p), 649732)
        pd = model2.init_params(jax.random.PRNGKey(0), CFG, dest_cell=True)
        self.assertEqual(model2.param_count(pd), 721972)
        self.assertLess(model2.param_count(pd), 1_000_000)
        # dest drawn last: every non-dest leaf identical to the no-dest tree
        for k in p:
            for a, b in zip(jax.tree_util.tree_leaves(p[k]),
                            jax.tree_util.tree_leaves(pd[k])):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def _toks(self, B=3):
        rng = np.random.default_rng(1)
        return {
            "global": rng.normal(size=(B, 10)).astype(np.float32),
            "actor": rng.normal(size=(B, 5, 42)).astype(np.float32),
            "spell": rng.normal(size=(B, 5, 5, 59)).astype(np.float32),
            "spell_flat": rng.normal(size=(B, 25, 59)).astype(np.float32),
            "summon": rng.normal(size=(B, 5, 8)).astype(np.float32),
            "zone": rng.normal(size=(B, 8, 12)).astype(np.float32),
            "actor_mask": np.ones((B, 5), bool),
            "spell_mask": np.ones((B, 25), bool),
            "zone_mask": np.zeros((B, 8), bool),
            "class_ids": np.zeros(B, np.int32),
        }

    def test_head_shapes_match_legacy(self):
        import jax
        toks = self._toks()
        # spell_flat must be the flattened spell tensor for coherence
        toks["spell_flat"] = toks["spell"].reshape(3, 25, 59)
        p = model2.init_params(jax.random.PRNGKey(0), CFG,
                               d_model=32, layers=2)
        out = model2.forward(p, toks)
        self.assertEqual(tuple(out["move"].shape), (3, 5, 3))
        self.assertEqual(tuple(out["spell"].shape), (3, 5, 5))
        self.assertEqual(tuple(out["target"].shape), (3, 5, 5, 5))
        self.assertEqual(tuple(out["value"].shape), (3,))
        self.assertNotIn("dest", out)
        lp = model.init_params(jax.random.PRNGKey(0), 81, 13, CFG,
                               hidden=32, layers=2)
        lout = model.forward(lp, np.zeros((3, 5, 81), np.float32),
                             np.zeros((3, 13), np.float32),
                             np.ones((3, 5), bool))
        for k in ("move", "spell", "target", "value"):
            self.assertEqual(tuple(out[k].shape), tuple(lout[k].shape), k)
        pd_ = model2.init_params(jax.random.PRNGKey(0), CFG, d_model=32,
                                 layers=2, dest_cell=True)
        outd = model2.forward(pd_, toks, dest_cell=True)
        self.assertEqual(tuple(outd["dest"].shape), (3, 5, 560))
        # dest flag alone (no head in params) emits nothing, legacy-style
        out2 = model2.forward(p, toks, dest_cell=True)
        self.assertNotIn("dest", out2)

    def test_sequential_rows_equal_full_rows_and_pad_invariance(self):
        import jax
        toks = self._toks()
        toks["spell_flat"] = toks["spell"].reshape(3, 25, 59)
        toks["spell_mask"][0, 17] = False   # one pad spell slot (board0)
        p = model2.init_params(jax.random.PRNGKey(0), CFG,
                               d_model=32, layers=2)
        full = model2.forward(p, toks)
        mover = np.array([0, 2, 4], np.int32)
        sliced = model2.forward(p, toks, mover_idx=mover)
        for k in ("move", "spell", "target"):
            f = np.asarray(full[k]); s = np.asarray(sliced[k])
            # Batched-vs-row matmul reduction order differs in float32;
            # observed max row delta ~8e-6 at these magnitudes.
            np.testing.assert_allclose(
                s[np.arange(3), mover], f[np.arange(3), mover], atol=1e-4)
            other = np.ones((3, 5), bool); other[np.arange(3), mover] = False
            self.assertTrue(np.all(s[other] == 0.0), k)
        # Pad tokens (zone pad + masked spell pad) must not move the
        # mover's move logits or any valid spell logit.
        t2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in toks.items()}
        t2["zone"][:] = 7.0
        t2["spell_flat"][0, 17] = 9.0
        t2["spell"] = t2["spell_flat"].reshape(3, 5, 5, 59)
        pert = model2.forward(p, t2)
        np.testing.assert_allclose(
            np.asarray(pert["move"]), np.asarray(full["move"]), atol=1e-5)
        sm = np.asarray(toks["spell_mask"]).reshape(3, 5, 5)
        d = np.abs(np.asarray(pert["spell"]) - np.asarray(full["spell"]))
        self.assertLess(float(d[sm].max()), 1e-6)

    @unittest.skipUnless(HAS_JAX, "jax backend required for grad smoke")
    def test_one_ce_step_finite_and_decreasing(self):
        import jax
        import jax.numpy as jnp
        toks = self._toks(B=4)
        toks["spell_flat"] = toks["spell"].reshape(4, 25, 59)
        jb = {k: jnp.asarray(v) for k, v in toks.items()}
        tgt = jnp.asarray(np.array([1, 4, 0, 4], np.int32))  # slot/PASS mix

        def loss_fn(pp):
            o = model2.forward(pp, jb)
            lp = jax.nn.log_softmax(o["spell"][:, 0], axis=-1)
            return -lp[jnp.arange(4), tgt].mean() + 0.01 * jnp.mean(o["value"] ** 2)

        p = model2.init_params(jax.random.PRNGKey(0), CFG,
                               d_model=32, layers=2)
        (loss0, grads) = jax.value_and_grad(loss_fn)(p)
        self.assertTrue(np.isfinite(float(loss0)))
        leaves = jax.tree_util.tree_leaves(grads)
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(g))) for g in leaves))
        self.assertGreater(float(jnp.sqrt(sum(jnp.sum(g * g) for g in leaves))), 0.0)
        # one bias-corrected Adam step (spike smoke recipe, lr 3e-3)
        def adam1(pp, gg, lr=3e-3):
            m = jax.tree_util.tree_map(lambda x: 0.1 * x, gg)
            v = jax.tree_util.tree_map(lambda x: 0.001 * x * x, gg)
            mh = jax.tree_util.tree_map(lambda x: x / 0.1, m)
            vh = jax.tree_util.tree_map(lambda x: x / (1 - 0.999), v)
            return jax.tree_util.tree_map(
                lambda x, a, b: x - lr * a / (jnp.sqrt(b) + 1e-8), pp, mh, vh)
        loss1 = loss_fn(adam1(p, grads))
        self.assertTrue(np.isfinite(float(loss1)))
        self.assertLess(float(loss1), float(loss0))


class LegacyPinTest(unittest.TestCase):
    def test_parser_token_model_defaults_off(self):
        args = train.build_parser().parse_args(["--data", "x.npz"])
        self.assertFalse(args.token_model)
        args2 = train.build_parser().parse_args(
            ["--data", "x.npz", "--token-model"])
        self.assertTrue(args2.token_model)

    def test_token_init_from_legacy_checkpoint_refused(self):
        import argparse
        args = argparse.Namespace(
            hidden=96, layers=2, allies=1, enemies=4, max_rounds=60,
            spells=4, sequential=False, stochastic_damage=False,
            dest_cell=False, token_model=True, init="legacy.pkl",
            data="unused.npz")
        with self.assertRaisesRegex(ValueError, "token-model"):
            train.train(args)

    def test_legacy_init_geometry_and_param_count_unchanged(self):
        import jax
        # feat81/glob13 (mob mech+summon) and feat99/glob17 (boss) at the
        # shipped hidden=96/layers=2: pin the leaf shapes+total so any
        # draw-order/width drift in model.init_params fails here.
        for feat, glob, total in ((81, 13, 206338), (99, 17, 208450)):
            p = model.init_params(jax.random.PRNGKey(1), feat, glob, CFG)
            self.assertEqual(model2.param_count(p), total, (feat, glob))
            self.assertEqual(tuple(p["enc1"][0].shape), (feat, 96))
            self.assertEqual(tuple(p["glob"][0].shape), (glob, 96))
            self.assertEqual(len(p["blocks"]), 2)

    def test_legacy_loss_equals_default_loss_on_fixed_batch(self):
        import jax
        import jax.numpy as jnp
        p = model.init_params(jax.random.PRNGKey(1), 81, 13, CFG,
                              hidden=32, layers=2)
        batch = {
            "obs": jnp.zeros((4, 5, 81)), "glob": jnp.zeros((4, 13)),
            "amask": jnp.ones((4, 5), dtype=bool),
            "move": jnp.zeros((4, 5), jnp.int32),
            "spell": jnp.full((4, 5), 4, jnp.int32),
            "target": jnp.zeros((4, 5), jnp.int32),
            "logp": jnp.zeros((4, 5)),
            "move_mask": jnp.ones((4, 5, 3), dtype=bool),
            "spell_mask": jnp.ones((4, 5, 5), dtype=bool),
            "target_mask": jnp.ones((4, 5, 5, 5), dtype=bool),
            "actor_mask": jnp.ones((4, 5), dtype=bool),
            "valid": jnp.ones((4,), dtype=bool),
            "ret": jnp.zeros((4,)),
            "value": jnp.zeros((4,)),
        }
        legacy = train.make_loss(CFG)(p, batch)
        explicit = train.make_loss(CFG, token_model=False)(p, batch)
        self.assertEqual(float(legacy[0]), float(explicit[0]))


class TrainerRolloutTest(unittest.TestCase):
    """Rollout-level pin on a tiny real-pack slice: legacy trajectories
    carry obs (81 or 99 wide) and no tok_* keys; token trajectories
    carry tok_* at spike widths. One scan step each, CPU-bounded."""

    def _run(self, token_model):
        import jax
        path = IOP_PACK
        tables, spec = train.load_encounters(path, 4)
        if token_model:
            train._inject_token_static_tables(tables, spec, path)
        cfg = Config(allies=1, enemies=4, spells=4, max_rounds=2)
        state0 = initial_state(spec, tables, cfg)
        from combat.encounter.env import observe as _observe
        obs0, glob0, _ = _observe(state0, tables, cfg)
        if token_model:
            params = model2.init_params(jax.random.PRNGKey(0), cfg,
                                        d_model=32, layers=2)
        else:
            params = model.init_params(
                jax.random.PRNGKey(0), obs0.shape[-1], glob0.shape[-1], cfg,
                hidden=32, layers=2)
        _roll, _chunk, _pmap = train.make_rollout(
            cfg, 3, opponent="self", token_model=token_model)
        return _roll(params, state0, tables, jax.random.PRNGKey(0)), obs0

    @unittest.skipUnless(PACKS_OK, "packs2 fixtures absent")
    @unittest.skipUnless(HAS_JAX, "jax backend required")
    def test_legacy_rollout_has_no_token_keys(self):
        traj, obs0 = self._run(False)
        self.assertEqual(int(obs0.shape[-1]), 81)
        self.assertFalse(any(k.startswith("tok_") for k in traj))
        self.assertEqual(tuple(traj["obs"].shape), (3, 4, 5, 81))

    @unittest.skipUnless(PACKS_OK, "packs2 fixtures absent")
    @unittest.skipUnless(HAS_JAX, "jax backend required")
    def test_token_rollout_carries_spike_widths(self):
        traj, obs0 = self._run(True)
        self.assertEqual(tuple(traj["tok_actor"].shape), (3, 4, 5, 42))
        self.assertEqual(tuple(traj["tok_spell"].shape), (3, 4, 5, 5, 59))
        self.assertEqual(tuple(traj["tok_summon"].shape), (3, 4, 5, 8))
        self.assertEqual(tuple(traj["tok_zone"].shape), (3, 4, 8, 12))
        self.assertEqual(tuple(traj["tok_global"].shape), (3, 4, 10))
        self.assertEqual(tuple(traj["tok_class_ids"].shape), (3, 4))
        # prepare_batch flattens tokens beside obs for the PPO loss
        cfg = Config(allies=1, enemies=4, spells=4, max_rounds=2)
        batch = train.prepare_batch(traj, cfg)
        self.assertEqual(tuple(batch["tok_actor"].shape), (12, 5, 42))
        self.assertEqual(tuple(batch["tok_spell"].shape), (12, 5, 5, 59))
        self.assertEqual(tuple(batch["tok_class_ids"].shape), (12,))


if __name__ == "__main__":
    unittest.main()
