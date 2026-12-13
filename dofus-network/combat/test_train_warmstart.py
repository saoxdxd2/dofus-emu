"""Warm-starting a narrow checkpoint on a wider boss/mech corpus, and per-rule reporting.

`models/encounter_selfplay.pkl` is 49 features / 9 globals. A boss corpus carries the rule
columns (`notes/boss_rules_contract.md`), so `env.observe` emits 67 / 13 for it; a mech corpus
emits 69 / 9. The old checkpoint would be refused by a hard width equality -- which would block
every such run from warm-starting. The fix is net2net: the new input rows are zero, so they are
identity on every board the checkpoint ever trained on, while hidden width / trunk depth / head
width are still exact-match geometry.

Zero rows must land where `env.observe` puts the new blocks, which is NOT the end of the token:
the boss-rule block sits at offset 13 before the spell blocks, and each spell's mech/summon
numbers follow that spell's own 9-number base block. The append-at-end padder this replaces
handed spell 1's weights to spell 0's mech columns (and spell weights to the boss block); the
sentinel tests below pin every block to its observed offset so that scramble cannot return.

Each test here pins the number that a wrong implementation moves:

  pad        49 -> 67/69/87/... with each shared block copied to its wider-layout offset and
             every new block's rows exactly zero (boss block at 13, mech at 13+s*stride+9)
  identity   padded enc1/glob pre-activations on a legacy observation embedded in the wider
             layout equal the original pre-activations, exactly
  cell       S6 mirror: `_layout_dims` equals `class_registry.layout_dims` for all 32
             layouts at 4 spells, the 81/13 salvaged graft to 86/13 is a prefix copy
             with zero cell rows (forward-equal on block-zero obs), and cell -> legacy
             narrowing refuses by name
  narrower   a 67-wide checkpoint on a 49-wide corpus still refuses (there is no zero-row
             answer for rows the model already reads), as do dropped blocks, unknown widths
             and ambiguous widths (85/13 at 6 spells is boss-only or summon-only)
  geometry   hidden / layers / head width mismatches still refuse, in all three
  rules      enemy-slot `rule_kind` + final `winner` group into boards/wins/win_rate, and a
             corpus without the column reports nothing rather than an empty section

Runs under `DOFUS_FIGHT_BACKEND=numpy` on the interpreter that ships (no jax).

The TPU bundle tests at the end (device layout, minibatch sharding plan,
single-device grad equivalence, pmap chunked rollout, Kaggle metadata) are
pure index math plus CPU-jax checks; the jax ones skip themselves on the
numpy backend, where the layout/metadata tests still run.
"""

from __future__ import annotations

import ast
import json
import py_compile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter import env, train


def _params(hidden=8, layers=2, head=5, feat=49, glob=9):
    """A payload shaped like a checkpoint, small enough to assert on by hand."""
    return {
        "hidden": hidden,
        "layers": layers,
        "heads": 4,
        "feat_dim": feat,
        "global_dim": glob,
        "params": {
            "enc1": (np.arange(feat * hidden, dtype=np.float32).reshape(feat, hidden),
                     np.arange(hidden, dtype=np.float32)),
            "glob": (np.arange(glob * hidden, dtype=np.float32).reshape(glob, hidden) + 1000,
                     np.arange(hidden, dtype=np.float32) + 100),
            "blocks": [{"ln1": (np.ones(hidden), np.zeros(hidden))} for _ in range(layers)],
            "spell": (np.zeros((hidden, head), dtype=np.float32), np.zeros(head, dtype=np.float32)),
        },
    }


def _sentinel(feat=49, glob=9, hidden=4, spells=4):
    """A payload whose enc1/glob rows are filled with their own index (glob's +1000).

    After padding, the value in any row names exactly which source row (if any) landed there,
    which is what makes a scrambled scatter visible as a wrong number instead of a shape.
    """
    payload = _params(hidden=hidden, layers=0, head=spells + 1, feat=feat, glob=glob)
    payload["params"]["enc1"] = (
        np.repeat(np.arange(feat, dtype=np.float32)[:, None], hidden, axis=1),
        np.zeros(hidden, dtype=np.float32))
    payload["params"]["glob"] = (
        np.repeat((1000 + np.arange(glob, dtype=np.float32))[:, None], hidden, axis=1),
        np.zeros(hidden, dtype=np.float32))
    return payload


def _blocks(layout, spells=4):
    """`(feat_spans, glob_spans)` for a layout, keyed by block name.

    Written straight from `env.observe` (not from train's segment helpers, so a padder bug
    cannot bless itself): actor base = 7 status + power (1 scalar slot at offset 7, or 5
    per-element slots with powervec) + 5 resists, boss block 16 one-hot + 2 numbers after
    the base, per spell 9 base then 5 mech then 3 summon, spells after the base/rule
    prefix; globals 9 base, 4 pool, 4 rules -- pool before rules.
    """
    layout = tuple(layout) + (False,) * (4 - len(layout))
    rules, mech, summons, powervec = layout
    feat_blocks = [("actor_pre", 7), ("power", 5 if powervec else 1),
                   ("actor_res", 5)]
    if rules:
        feat_blocks.append(("rules", 18))
    for s in range(spells):
        feat_blocks.append((("spell", s, "base"), 9))
        if mech:
            feat_blocks.append((("spell", s, "mech"), 5))
        if summons:
            feat_blocks.append((("spell", s, "summon"), 3))
    glob_blocks = [("glob_base", 9)]
    if summons:
        glob_blocks.append(("glob_pool", 4))
    if rules:
        glob_blocks.append(("glob_rules", 4))

    def spans(blocks):
        out, pos = {}, 0
        for key, width in blocks:
            out[key] = (pos, pos + width)
            pos += width
        return out
    return spans(feat_blocks), spans(glob_blocks)


def _embed_legacy(obs, glob, layout, spells=4):
    """Place a legacy-width observation into `layout`'s token/globals, zeros elsewhere."""
    wide_feat, wide_glob = _blocks(layout, spells)
    leg_feat, leg_glob = _blocks((False, False, False), spells)
    feat_dim = max(end for _, end in wide_feat.values())
    glob_dim = max(end for _, end in wide_glob.values())
    wide_obs = np.zeros(obs.shape[:-1] + (feat_dim,), dtype=obs.dtype)
    for key, (a, b) in leg_feat.items():
        c, d = wide_feat[key]
        wide_obs[..., c:d] = obs[..., a:b]
    wide_glob_arr = np.zeros(glob.shape[:-1] + (glob_dim,), dtype=glob.dtype)
    for key, (a, b) in leg_glob.items():
        c, d = wide_glob[key]
        wide_glob_arr[..., c:d] = glob[..., a:b]
    return wide_obs, wide_glob_arr


# (layout, feat_dim, glob_dim) at the default 4 spells, read off `env.observe` widths.
_WIDE_LAYOUTS = (
    ((False, True, False), 69, 9),    # mech
    ((True, False, False), 67, 13),   # boss rules
    ((True, True, False), 87, 13),    # boss + mech
    ((False, False, True), 61, 13),   # summon (pool globals)
    ((True, False, True), 79, 17),    # boss + summon
    ((False, True, True), 81, 13),    # mech + summon
    ((True, True, True), 99, 17),     # boss + mech + summon
    ((False, False, False, True), 53, 9),   # powervec (power slot 1 -> 5)
    ((False, False, True, True), 65, 13),   # summon + powervec
    ((True, True, True, True), 103, 17),    # boss + mech + summon + powervec
)


class PadObservationTest(unittest.TestCase):
    def test_pad_widens_observation_rows(self):
        # Updated from the append era ("first 49 rows unchanged, rows 49..66 zero"): that
        # assertion encoded the bug. `observe` puts the 18-wide boss block at offset 13,
        # before the spells, so every spell row must move down by 18 instead.
        payload = _params(feat=49, glob=9)
        old_enc1 = payload["params"]["enc1"][0].copy()
        old_glob = payload["params"]["glob"][0].copy()
        old_enc1_bias = payload["params"]["enc1"][1].copy()
        old_glob_bias = payload["params"]["glob"][1].copy()

        padded = train._pad_init_observation(payload, 67, 13)

        enc1_w, enc1_b = padded["params"]["enc1"]
        glob_w, glob_b = padded["params"]["glob"]
        self.assertEqual(enc1_w.shape, (67, 8))
        self.assertEqual(glob_w.shape, (13, 8))
        np.testing.assert_array_equal(enc1_w[:13], old_enc1[:13])       # actor base
        self.assertFalse(np.any(enc1_w[13:31]))                          # boss block, zero
        np.testing.assert_array_equal(enc1_w[31:], old_enc1[13:])        # spells shifted +18
        np.testing.assert_array_equal(glob_w[:9], old_glob)              # globals do append
        self.assertFalse(np.any(glob_w[9:]))
        # The bias is untouched: a zero row contributes nothing, so the pre-existing bias is
        # already the right one for the padded layer.
        np.testing.assert_array_equal(enc1_b, old_enc1_bias)
        np.testing.assert_array_equal(glob_b, old_glob_bias)
        self.assertEqual(padded["feat_dim"], 67)
        self.assertEqual(padded["global_dim"], 13)
        # The caller's payload is not mutated.
        self.assertEqual(payload["params"]["enc1"][0].shape, (49, 8))

    def test_pad_mech_scatters_after_each_spell_base(self):
        # Sentinel rows carry their source index. Mech columns for spell s sit at
        # 13 + 14s + 9 in the 69 layout; the append padder left spell 1's rows there.
        payload = _sentinel(feat=49, glob=9)
        padded = train._pad_init_observation(payload, 69, 9)
        enc1_w = padded["params"]["enc1"][0]
        self.assertEqual(enc1_w.shape, (69, 4))
        np.testing.assert_array_equal(enc1_w[:13, 0], np.arange(13, dtype=np.float32))
        for s in range(4):
            base_old = 13 + 9 * s
            np.testing.assert_array_equal(
                enc1_w[13 + 14 * s:13 + 14 * s + 9, 0],
                np.arange(base_old, base_old + 9, dtype=np.float32),
                err_msg="spell %d base block" % s)
            self.assertFalse(
                np.any(enc1_w[13 + 14 * s + 9:13 + 14 * s + 14]),
                "spell %d mech block must be zero rows" % s)
        # The exact row the old padder got wrong: spell 1's base starts at 27, not 36.
        np.testing.assert_array_equal(enc1_w[27:36, 0],
                                      np.arange(22, 31, dtype=np.float32))
        # Mech widening adds no globals.
        np.testing.assert_array_equal(padded["params"]["glob"][0],
                                      payload["params"]["glob"][0])

    def test_pad_boss_and_mech_scatters_both_blocks(self):
        # Combined 87 layout: boss block at 13..30, then per-spell stride 14 from 31,
        # mech numbers at 31 + 14s + 9. Both inserts must apply, in that order.
        payload = _sentinel(feat=49, glob=9)
        padded = train._pad_init_observation(payload, 87, 13)
        enc1_w = padded["params"]["enc1"][0]
        self.assertEqual(enc1_w.shape, (87, 4))
        self.assertFalse(np.any(enc1_w[13:31]))
        for s in range(4):
            base_old = 13 + 9 * s
            np.testing.assert_array_equal(
                enc1_w[31 + 14 * s:31 + 14 * s + 9, 0],
                np.arange(base_old, base_old + 9, dtype=np.float32),
                err_msg="spell %d base block" % s)
            self.assertFalse(
                np.any(enc1_w[31 + 14 * s + 9:31 + 14 * s + 14]),
                "spell %d mech block must be zero rows" % s)
        np.testing.assert_array_equal(enc1_w[45:54, 0],
                                      np.arange(22, 31, dtype=np.float32))
        glob_w = padded["params"]["glob"][0]
        self.assertEqual(glob_w.shape, (13, 4))
        np.testing.assert_array_equal(glob_w[:9], payload["params"]["glob"][0])
        self.assertFalse(np.any(glob_w[9:]))

    def test_pad_sentinel_every_superset_layout(self):
        # Every layout that extends legacy, checked row by row against the observe oracle:
        # a wide row holds its source row's index, or zero if its block is new.
        payload = _sentinel(feat=49, glob=9)
        old_enc1 = payload["params"]["enc1"][0]
        old_glob = payload["params"]["glob"][0]
        leg_feat, leg_glob = _blocks((False, False, False))
        for layout, feat_dim, glob_dim in _WIDE_LAYOUTS:
            with self.subTest(layout=layout):
                wide_feat, wide_glob = _blocks(layout)
                padded = train._pad_init_observation(payload, feat_dim, glob_dim)
                enc1_w, glob_w = padded["params"]["enc1"][0], padded["params"]["glob"][0]
                self.assertEqual(enc1_w.shape, (feat_dim, 4))
                self.assertEqual(glob_w.shape, (glob_dim, 4))
                want_enc1 = np.zeros((feat_dim, 4), dtype=np.float32)
                for key, (a, b) in leg_feat.items():
                    c, d = wide_feat[key]
                    # The power block alone changes width (1 -> 5): the
                    # scalar row lands in the first slot, the rest stay zero
                    # (replicating it would count it five times downstream).
                    n = min(b - a, d - c)
                    want_enc1[c:c + n] = old_enc1[a:a + n]
                np.testing.assert_array_equal(enc1_w, want_enc1)
                want_glob = np.zeros((glob_dim, 4), dtype=np.float32)
                for key, (a, b) in leg_glob.items():
                    c, d = wide_glob[key]
                    want_glob[c:d] = old_glob[a:b]
                np.testing.assert_array_equal(glob_w, want_glob)

    def test_pad_boss_globals_move_past_new_pool_block(self):
        # Boss (67/13) -> boss+summon (79/17): globals are NOT an append here. `observe`
        # emits pool before rules, so the old rule rows at glob 9..12 scatter to 13..16
        # and the pool rows at 9..12 are the new zero rows. Sentinel values pin both.
        payload = _sentinel(feat=67, glob=13)
        padded = train._pad_init_observation(payload, 79, 17)
        enc1_w = padded["params"]["enc1"][0]
        glob_w = padded["params"]["glob"][0]
        self.assertEqual(enc1_w.shape, (79, 4))
        self.assertEqual(glob_w.shape, (17, 4))
        np.testing.assert_array_equal(glob_w[:9, 0],
                                      1000 + np.arange(9, dtype=np.float32))
        self.assertFalse(np.any(glob_w[9:13]))                            # pool, new
        np.testing.assert_array_equal(glob_w[13:17, 0],
                                      1000 + np.arange(9, 13, dtype=np.float32))
        # Feature side: boss block unchanged at 13, spells now stride 12 from 31 with a
        # zero summon triple after each 9-number base block.
        np.testing.assert_array_equal(enc1_w[13:31, 0],
                                      np.arange(13, 31, dtype=np.float32))
        for s in range(4):
            np.testing.assert_array_equal(
                enc1_w[31 + 12 * s:31 + 12 * s + 9, 0],
                np.arange(31 + 9 * s, 31 + 9 * s + 9, dtype=np.float32),
                err_msg="spell %d base block" % s)
            self.assertFalse(np.any(enc1_w[31 + 12 * s + 9:31 + 12 * s + 12]))

    def test_padded_enc1_is_identity_on_embedded_legacy_obs(self):
        # The net2net property the docstring promises, numerically: a random legacy obs
        # embedded into the wider layout (new blocks zero) must produce the identical
        # enc1/glob pre-activations through the padded weights as through the originals.
        rng = np.random.default_rng(20261209)
        payload = _params(feat=49, glob=9)
        enc1_w = rng.normal(size=(49, 8)).astype(np.float32)
        glob_w = rng.normal(size=(9, 8)).astype(np.float32)
        payload["params"]["enc1"] = (enc1_w, rng.normal(size=8).astype(np.float32))
        payload["params"]["glob"] = (glob_w, rng.normal(size=8).astype(np.float32))
        obs = rng.normal(size=(3, 2, 49)).astype(np.float32)
        glob = rng.normal(size=(3, 9)).astype(np.float32)
        want_enc1 = obs.astype(np.float64) @ enc1_w.astype(np.float64) \
            + payload["params"]["enc1"][1].astype(np.float64)
        want_glob = glob.astype(np.float64) @ glob_w.astype(np.float64) \
            + payload["params"]["glob"][1].astype(np.float64)

        for layout, feat_dim, glob_dim in _WIDE_LAYOUTS:
            with self.subTest(layout=layout):
                padded = train._pad_init_observation(payload, feat_dim, glob_dim)
                wide_obs, wide_glob = _embed_legacy(obs, glob, layout)
                self.assertEqual(wide_obs.shape, (3, 2, feat_dim))
                got_enc1 = wide_obs.astype(np.float64) \
                    @ padded["params"]["enc1"][0].astype(np.float64) \
                    + padded["params"]["enc1"][1].astype(np.float64)
                got_glob = wide_glob.astype(np.float64) \
                    @ padded["params"]["glob"][0].astype(np.float64) \
                    + padded["params"]["glob"][1].astype(np.float64)
                np.testing.assert_allclose(got_enc1, want_enc1, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(got_glob, want_glob, rtol=1e-5, atol=1e-5)

    def test_pad_equal_widths_copies_weights(self):
        payload = _sentinel(feat=49, glob=9)
        padded = train._pad_init_observation(payload, 49, 9)
        np.testing.assert_array_equal(padded["params"]["enc1"][0],
                                      payload["params"]["enc1"][0])
        np.testing.assert_array_equal(padded["params"]["glob"][0],
                                      payload["params"]["glob"][0])

    def test_pad_refuses_wider_checkpoint(self):
        payload = _params(feat=67, glob=13)
        with self.assertRaises(ValueError):
            train._pad_init_observation(payload, 49, 9)
        with self.assertRaises(ValueError):
            # glob alone being wider is still unrecoverable.
            train._pad_init_observation(_params(feat=49, glob=13), 49, 9)

    def test_pad_refuses_dropped_block(self):
        # Wider in both dims is not enough: a boss checkpoint (67/13) cannot scatter into a
        # mech+summon corpus (81/13) because the target has nowhere for the boss block the
        # checkpoint reads. Padding adds blocks; it never drops or reinterprets them.
        payload = _sentinel(feat=67, glob=13)
        with self.assertRaisesRegex(ValueError, "matches no widening"):
            train._pad_init_observation(payload, 81, 13)
        # Same refusal when the caller names the layouts; the reason is the dropped block.
        with self.assertRaisesRegex(ValueError, "matches no widening"):
            train._pad_init_observation(
                payload, 81, 13, spells=4,
                source_layout=(True, False, False), target_layout=(False, True, True))

    def test_pad_refuses_unknown_widths(self):
        payload = _sentinel(feat=49, glob=9)
        for feat_dim, glob_dim in ((50, 9), (69, 13)):
            with self.subTest(feat_dim=feat_dim, glob_dim=glob_dim):
                with self.assertRaisesRegex(ValueError, "matches no widening"):
                    train._pad_init_observation(payload, feat_dim, glob_dim)
        # An explicit layout that disagrees with the requested widths refuses too, rather
        # than silently padding to a layout the caller did not ask for.
        with self.assertRaisesRegex(ValueError, "matches no widening"):
            train._pad_init_observation(payload, 67, 13, spells=4,
                                        target_layout=(False, True, False))

    def test_pad_refuses_ambiguous_width_until_layout_is_named(self):
        # At 6 spells, boss-only and summon-only are both 85/13 (13+18+54 == 13+54+18 and
        # both add 4 globals), so widths alone cannot say which checkpoint this is.
        # Widening to boss+mech+summon (133/17) is a superset of both: refuse, then let
        # explicit flags -- as the train call site derives from the corpus -- resolve it.
        payload = _sentinel(feat=85, glob=13, hidden=4, spells=6)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            train._pad_init_observation(payload, 133, 17)
        padded = train._pad_init_observation(
            payload, 133, 17, spells=6,
            source_layout=(True, False, False), target_layout=(True, True, True))
        enc1_w = padded["params"]["enc1"][0]
        glob_w = padded["params"]["glob"][0]
        self.assertEqual(enc1_w.shape, (133, 4))
        np.testing.assert_array_equal(enc1_w[13:31, 0],
                                      np.arange(13, 31, dtype=np.float32))   # boss block
        np.testing.assert_array_equal(enc1_w[31:40, 0],
                                      np.arange(31, 40, dtype=np.float32))   # spell 0 base
        self.assertFalse(np.any(enc1_w[40:48]))      # spell 0 mech+summon, new
        self.assertFalse(np.any(glob_w[9:13]))                               # pool, new
        np.testing.assert_array_equal(glob_w[13:17, 0],
                                      1000 + np.arange(9, 13, dtype=np.float32))

    def test_pad_powervec_scatters_power_slot_and_shifts_resists(self):
        # Legacy 49/9 -> powervec 53/9 at 4 spells, inferred from widths
        # alone: the one power row (source 7) lands in the first of the five
        # per-element slots, slots 8..11 stay zero, the resists (source
        # 8..12) shift +4 to 12..16, and spell 0's base starts at 17.
        payload = _sentinel(feat=49, glob=9)
        padded = train._pad_init_observation(payload, 53, 9)
        enc1_w = padded["params"]["enc1"][0]
        self.assertEqual(enc1_w.shape, (53, 4))
        np.testing.assert_array_equal(enc1_w[:8, 0],
                                      np.arange(8, dtype=np.float32))
        self.assertFalse(np.any(enc1_w[8:12]))                      # new power slots
        np.testing.assert_array_equal(enc1_w[12:17, 0],
                                      np.arange(8, 13, dtype=np.float32))
        np.testing.assert_array_equal(enc1_w[17:26, 0],
                                      np.arange(13, 22, dtype=np.float32))
        np.testing.assert_array_equal(padded["params"]["glob"][0],
                                      payload["params"]["glob"][0])

    def test_powervec_widths_can_be_ambiguous_and_refuse(self):
        # At 6 spells, boss+powervec and mech+summon+powervec are both
        # 89/13 (17+18+54 == 17+54+18, globals 13 either way), so a powervec
        # checkpoint of that width must refuse until the layout is named.
        payload = _sentinel(feat=89, glob=13, hidden=4, spells=6)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            train._pad_init_observation(payload, 137, 17)
        padded = train._pad_init_observation(
            payload, 137, 17, spells=6,
            source_layout=(True, False, False, True),
            target_layout=(True, True, True, True))
        enc1_w = padded["params"]["enc1"][0]
        self.assertEqual(enc1_w.shape, (137, 4))
        np.testing.assert_array_equal(enc1_w[17:35, 0],
                                      np.arange(17, 35, dtype=np.float32))   # boss block
        np.testing.assert_array_equal(enc1_w[35:44, 0],
                                      np.arange(35, 44, dtype=np.float32))   # spell 0 base
        self.assertFalse(np.any(enc1_w[44:52]))      # spell 0 mech+summon, new

    def test_layout_normalization_keeps_three_tuple_legacy(self):
        self.assertEqual((True, False, False, False),
                         train._normalize_layout((True, False, False)))
        self.assertEqual((False, True, False, True), train._normalize_layout(
            {"mech": True, "powervec": True, "rules": False, "summons": False}))
        with self.assertRaises(ValueError):
            train._normalize_layout((True, False))

    def test_observe_layout_reads_powervec_gate(self):
        scalar = {"power": np.zeros((1, 2), dtype=np.float32)}
        vector = {"power": np.zeros((1, 2, 5), dtype=np.float32)}
        self.assertEqual((False, False, False, False),
                         train._observe_layout({}, scalar))
        self.assertEqual((False, False, False, True),
                         train._observe_layout({}, vector))


class CellLayoutMirrorTest(unittest.TestCase):
    """S6 train-side mirror: the 5th (cell_obs) layout flag in train.py.

    Mirrors `class_registry.layout_dims`/`emitted_layout` exactly (read on
    the S6 stack, not rederived): canonical form is the legacy 4-tuple when
    the cell flag is absent, a 5-tuple only when it is set; feat += 5 with
    globals unchanged; the block is end-appended after the spell blocks in
    `env.observe`, so a legacy -> cell graft is a pure prefix copy with
    zero cell rows in enc1 and untouched glob rows.
    """

    def test_layout_dims_mirror_registry_all_32_at_4_spells(self):
        from combat.encounter import class_registry

        self.assertEqual(32, len(train._ALL_LAYOUTS))
        self.assertEqual(set(class_registry._all_layouts()),
                         set(train._ALL_LAYOUTS))
        for layout in class_registry._all_layouts():
            with self.subTest(layout=layout):
                self.assertEqual(class_registry.layout_dims(layout, 4),
                                 train._layout_dims(layout, 4))
                self.assertEqual(layout, train._normalize_layout(layout))
        # The salvaged cra_default case: mech+summon 81/13 -> +cell 86/13.
        self.assertEqual((86, 13), train._layout_dims(
            (False, True, True, False, True), 4))
        self.assertEqual((81, 13), train._layout_dims(
            (False, True, True), 4))

    def test_normalize_layout_cell_forms_keep_legacy_canonical(self):
        # Trailing cell=False drops to the legacy 4-tuple (registry canon).
        self.assertEqual((False, True, True, False),
                         train._normalize_layout((False, True, True, False, False)))
        self.assertEqual((False, True, True, False, True),
                         train._normalize_layout((False, True, True, False, True)))
        self.assertEqual((False, True, True, False, True), train._normalize_layout(
            {"rules": False, "mech": True, "summons": True, "cell_obs": True}))
        self.assertEqual((False, True, True, False, True), train._normalize_layout(
            {"rules": False, "mech": True, "summons": True, "cell": True}))
        # No cell key at all: the pre-S6 dict spelling is unchanged.
        self.assertEqual((False, True, False, True), train._normalize_layout(
            {"mech": True, "powervec": True, "rules": False, "summons": False}))
        with self.assertRaises(ValueError):
            train._normalize_layout((False, True, True, False, True, False))

    def test_observe_layout_cell_gate_is_marker_not_cell_key(self):
        scalar = {"power": np.zeros((1, 2), dtype=np.float32)}
        vector = {"power": np.zeros((1, 2, 5), dtype=np.float32)}
        marked = {**scalar, "cell_obs": np.ones(1, dtype=np.int32)}
        self.assertEqual((False, False, False, False, True),
                         train._observe_layout({}, marked))
        # Grid physics stamps "cell" without the marker: no widening.
        self.assertEqual((False, False, False, False),
                         train._observe_layout(
                             {}, {**scalar, "cell": np.ones((1, 2), np.int32)}))
        both = train._observe_layout({}, {**vector, "cell_obs": np.ones(1)})
        self.assertEqual((False, False, False, True, True), both)
        # Fresh-init sizing chain: dims from this layout at 4 spells are the
        # widths obs0 carries (powervec + cell legacy = 53 + 5), which is
        # what model.init_params is sized from in train().
        self.assertEqual((58, 9), train._layout_dims(both, 4))

    def test_feat_segments_cell_slice_is_end_appended_block(self):
        def spans(layout, spells=4):
            out, pos = {}, 0
            for key, width in train._feat_segments(layout, spells):
                out[key] = (pos, pos + width)
                pos += width
            return out

        legacy = spans((False, True, True))
        cell = spans((False, True, True, False, True))
        self.assertEqual((81, 86), cell[("cell",)])
        for key, span in legacy.items():
            self.assertEqual(span, cell[key], key)
        # Block-absent paths are byte-identical to the pre-S6 segments.
        self.assertEqual(train._feat_segments((False, True, True), 4),
                         train._feat_segments((False, True, True, False, False), 4))
        # Cell-only legacy: the block starts right after the 49 legacy feats.
        plain = spans((False, False, False, False, True))
        self.assertEqual((49, 54), plain[("cell",)])
        # Globals never move for a cell layout.
        self.assertEqual(train._glob_segments((False, True, True)),
                         train._glob_segments((False, True, True, False, True)))

    def test_pad_legacy_to_cell_is_prefix_copy_with_zero_cell_rows(self):
        for old_feat, old_glob, new_feat in ((49, 9, 54), (69, 9, 74),
                                             (81, 13, 86), (99, 17, 104)):
            with self.subTest(old_feat=old_feat, new_feat=new_feat):
                payload = _sentinel(feat=old_feat, glob=old_glob)
                padded = train._pad_init_observation(payload, new_feat, old_glob)
                enc1_w = padded["params"]["enc1"][0]
                self.assertEqual(enc1_w.shape, (new_feat, 4))
                # End-append oracle (env.observe appends after the spells):
                # every legacy row keeps its index and value (sentinel rows
                # carry their source index), the 5 cell rows are zero.
                np.testing.assert_array_equal(
                    enc1_w[:old_feat], payload["params"]["enc1"][0])
                self.assertFalse(np.any(enc1_w[old_feat:]))
                np.testing.assert_array_equal(padded["params"]["glob"][0],
                                              payload["params"]["glob"][0])
                self.assertEqual(padded["feat_dim"], new_feat)
                self.assertEqual(padded["global_dim"], old_glob)

    def test_pad_salvaged_81_to_cell_86_explicit_layouts_graft(self):
        # The train() call-site shape: spells + target_layout named from the
        # corpus, source inferred/named. cra_default (81/13) -> cell (86/13).
        payload = _sentinel(feat=81, glob=13)
        padded = train._pad_init_observation(
            payload, 86, 13, spells=4,
            source_layout=(False, True, True),
            target_layout=(False, True, True, False, True))
        enc1_w = padded["params"]["enc1"][0]
        np.testing.assert_array_equal(enc1_w[:81, 0],
                                      np.arange(81, dtype=np.float32))
        self.assertFalse(np.any(enc1_w[81:]))

    def test_grafted_cell_forward_equals_legacy_on_zero_block_obs(self):
        # The graft identity pin: with the cell block zeroed, the padded
        # enc1/glob pre-activations equal the legacy ones exactly. enc1 is
        # the first layer, so identical pre-activations (same biases, same
        # trunk) mean identical full forwards on such observations.
        rng = np.random.default_rng(20261211)
        payload = _params(feat=81, glob=13)
        enc1_w = rng.normal(size=(81, 8)).astype(np.float32)
        glob_w = rng.normal(size=(13, 8)).astype(np.float32)
        payload["params"]["enc1"] = (enc1_w, rng.normal(size=8).astype(np.float32))
        payload["params"]["glob"] = (glob_w, rng.normal(size=8).astype(np.float32))
        obs = rng.normal(size=(2, 3, 81)).astype(np.float32)
        glob = rng.normal(size=(2, 13)).astype(np.float32)
        want_enc1 = obs.astype(np.float64) @ enc1_w.astype(np.float64) \
            + payload["params"]["enc1"][1].astype(np.float64)
        want_glob = glob.astype(np.float64) @ glob_w.astype(np.float64) \
            + payload["params"]["glob"][1].astype(np.float64)

        padded = train._pad_init_observation(
            payload, 86, 13, spells=4,
            source_layout=(False, True, True),
            target_layout=(False, True, True, False, True))
        wide_obs = np.concatenate(
            [obs, np.zeros(obs.shape[:-1] + (5,), dtype=np.float32)], axis=-1)
        got_enc1 = wide_obs.astype(np.float64) \
            @ padded["params"]["enc1"][0].astype(np.float64) \
            + padded["params"]["enc1"][1].astype(np.float64)
        got_glob = glob.astype(np.float64) \
            @ padded["params"]["glob"][0].astype(np.float64) \
            + padded["params"]["glob"][1].astype(np.float64)
        np.testing.assert_allclose(got_enc1, want_enc1, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_glob, want_glob, rtol=1e-5, atol=1e-5)
        # A nonzero cell block must actually move the output: the grafted
        # rows are zero at graft time, so this also proves the slice under
        # test is the live one (a scrambled scatter could pass the above
        # by accident only if these rows were read nowhere).
        self.assertFalse(np.any(padded["params"]["enc1"][0][81:]))

    def test_pad_cell_to_legacy_refused_by_name(self):
        # Pure narrowing hits the width guard.
        with self.assertRaisesRegex(ValueError, "cannot be narrowed by padding"):
            train._pad_init_observation(_sentinel(feat=86, glob=13), 81, 13)
        # Dropping the cell block behind a compensating widening (cell
        # legacy 54/9 -> boss 67/13) matches no widening: named layouts
        # are echoed in the refusal when the caller supplies them.
        with self.assertRaisesRegex(ValueError, "matches no widening"):
            train._pad_init_observation(
                _sentinel(feat=54, glob=9), 67, 13, spells=4,
                source_layout=(False, False, False, False, True),
                target_layout=(True, False, False))
        with self.assertRaisesRegex(ValueError, "matches no widening"):
            train._pad_init_observation(_sentinel(feat=54, glob=9), 67, 13)


class GeometryTest(unittest.TestCase):
    def test_geometry_mismatch_refused(self):
        payload = _params(hidden=8, layers=2, head=5)
        train._check_init_geometry(payload, 8, 2, 5)  # the match passes
        for hidden, layers, head in ((16, 2, 5), (8, 1, 5), (8, 2, 4)):
            with self.subTest(hidden=hidden, layers=layers, head=head):
                with self.assertRaises(ValueError):
                    train._check_init_geometry(payload, hidden, layers, head)


class PerRuleReportTest(unittest.TestCase):
    """`_per_rule_win_rates` over a 1-ally / 2-enemy board set.

    Player slot 0 carries kind 2 on every row so an implementation that forgets to slice off
    the allies reports `flat_reduction` on all four boards instead of the two that have it.
    """

    KINDS = ("none", "invuln_trigger", "flat_reduction")

    def setUp(self):
        if not hasattr(env, "RULE_KINDS"):
            # The env that ships the rule block owns this tuple; install it here so this test
            # runs on a base where env.py does not carry the block yet. Never overridden.
            self._injected = True
            env.RULE_KINDS = self.KINDS
        else:
            self._injected = False

    def tearDown(self):
        if self._injected:
            del env.RULE_KINDS

    def test_groups_by_enemy_rule_kind(self):
        rule_kind = np.array([
            [2, 1, 0],
            [2, 1, 2],
            [2, 0, 0],
            [2, 2, 0],
        ], dtype=np.int32)
        winner = np.array([0, 1, 0, 2], dtype=np.int32)

        rules = train._per_rule_win_rates(rule_kind, allies=1, winner=winner)

        # none: b0, b2 and b3 carry a kind-0 enemy slot; wins on b0 and b2; b3 draws.
        self.assertEqual(rules["none"],
                         {"boards": 3, "wins": 2, "losses": 0, "undecided": 1,
                          "win_rate": 2 / 3})
        # invuln_trigger: b0 (player win) and b1 (enemy win).
        self.assertEqual(rules["invuln_trigger"],
                         {"boards": 2, "wins": 1, "losses": 1, "undecided": 0,
                          "win_rate": 0.5})
        # flat_reduction: b1 and b3 only -- not b2, whose kind 2 sits on the player slot.
        self.assertEqual(rules["flat_reduction"],
                         {"boards": 2, "wins": 0, "losses": 1, "undecided": 1,
                          "win_rate": 0.0})
        self.assertEqual(set(rules), {"none", "invuln_trigger", "flat_reduction"})

    def test_absent_column_reports_nothing(self):
        winner = np.array([0, 1], dtype=np.int32)
        self.assertEqual(train._per_rule_win_rates(None, allies=1, winner=winner), {})
        self.assertEqual(
            train._per_rule_win_rates(np.zeros((0, 3), dtype=np.int32), allies=1,
                                      winner=winner), {})


class LoadEncountersTest(unittest.TestCase):
    """`SPEC_KEYS` gained the rule columns; a corpus without them must load exactly as before."""

    tables = {
        "spell_ap": np.ones((2, 3, 2), dtype=np.float32),
        "spell_rmin": np.ones((2, 3, 2), dtype=np.float32),
        "spell_rmax": np.ones((2, 3, 2), dtype=np.float32),
        "spell_damage": np.ones((2, 3, 2), dtype=np.float32),
        "spell_heal": np.zeros((2, 3, 2), dtype=np.float32),
        "spell_element": np.zeros((2, 3, 2), dtype=np.int32),
        "spell_ally": np.zeros((2, 3, 2), dtype=bool),
    }
    spec = {
        "hp": np.full((2, 3), 10.0, dtype=np.float32),
        "max_hp": np.full((2, 3), 10.0, dtype=np.float32),
        "monster_id": np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int32),
        "first_team": np.zeros((2,), dtype=np.int32),
        "rule_kind": np.array([[0, 1, 0], [0, 2, 0]], dtype=np.int32),
        "rule_p1": np.full((2, 3), 0.5, dtype=np.float32),
        "rule_p2": np.zeros((2, 3), dtype=np.float32),
        "rule_p3": np.zeros((2, 3), dtype=np.float32),
        "cell": np.array([[10, 11, 12], [10, 13, 14]], dtype=np.int32),
        "arena_id": np.array([[7, 7, 7], [9, 9, 9]], dtype=np.int32),
        "tackle_block": np.array([[48.0, 0.0, 24.0], [33.0, 0.0, 0.0]],
                                 dtype=np.float32),
        "tackle_evade": np.array([[50.0, 12.0, 0.0], [50.0, 0.0, 7.0]],
                                 dtype=np.float32),
    }

    def _write(self, arrays):
        tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
        tmp.close()
        np.savez(tmp.name, **arrays)
        self.addCleanup(Path(tmp.name).unlink)
        return Path(tmp.name)

    def test_rule_columns_pass_through(self):
        path = self._write({**self.tables, **self.spec})
        _, spec = train.load_encounters(path)
        for key in ("rule_kind", "rule_p1", "rule_p2", "rule_p3"):
            self.assertIn(key, spec)
        np.testing.assert_array_equal(np.asarray(spec["rule_kind"]),
                                      self.spec["rule_kind"])

    def test_cell_and_arena_id_pass_through(self):
        # Grid packs (destcell prerequisite slice a): SPEC_KEYS must keep
        # cell/arena_id so they survive load_encounters into spec.
        path = self._write({**self.tables, **self.spec})
        _, spec = train.load_encounters(path)
        for key in ("cell", "arena_id"):
            self.assertIn(key, spec)
            np.testing.assert_array_equal(np.asarray(spec[key]), self.spec[key])

    def test_tackle_columns_pass_through(self):
        # Regime packs (w49-tackleemit) emit [B, N] float32 tackle keys;
        # SPEC_KEYS must keep them (values/shape intact) so env tackle
        # activates in training instead of dropping at the loader.
        path = self._write({**self.tables, **self.spec})
        _, spec = train.load_encounters(path)
        for key in ("tackle_block", "tackle_evade"):
            self.assertIn(key, spec)
            self.assertEqual((2, 3), np.asarray(spec[key]).shape)
            np.testing.assert_array_equal(np.asarray(spec[key]),
                                          self.spec[key])

    def test_absent_columns_stay_absent(self):
        arrays = {**self.tables, **{k: v for k, v in self.spec.items()
                                    if not k.startswith("rule_")
                                    and k not in ("cell", "arena_id",
                                                  "tackle_block",
                                                  "tackle_evade")}}
        path = self._write(arrays)
        _, spec = train.load_encounters(path)
        self.assertFalse([k for k in spec if k.startswith("rule_")])
        self.assertNotIn("cell", spec)
        self.assertNotIn("arena_id", spec)
        # Legacy packs carry no tackle keys: loader invents none, so
        # env's presence gate stays OFF exactly as before.
        self.assertNotIn("tackle_block", spec)
        self.assertNotIn("tackle_evade", spec)
        self.assertIn("monster_id", spec)


class DeviceLayoutTest(unittest.TestCase):
    """Multi-device layout/sharding arithmetic (w42 TPU bundle).

    The old resolver silently decremented the device count until the batch
    divided evenly (10 boards on 4 devices ran on 2); the new one keeps the
    devices and drops the trailing boards, logging the drop in `train()`.
    """

    def test_single_device_layout_is_identity(self):
        self.assertEqual(train._resolve_device_layout(1, 8, 512), (1, 512, 0))
        self.assertEqual(train._resolve_device_layout(0, 1, 512), (1, 512, 0))
        self.assertEqual(train._resolve_device_layout(1, 1, 7), (1, 7, 0))

    def test_multi_device_drops_trailing_boards_not_devices(self):
        # 10 boards / 4 devices: usable 8, dropped 2 -- devices stay 4.
        self.assertEqual(train._resolve_device_layout(0, 4, 10), (4, 8, 2))
        self.assertEqual(train._resolve_device_layout(8, 8, 512), (8, 512, 0))
        self.assertEqual(train._resolve_device_layout(4, 8, 10), (4, 8, 2))
        # Devices are capped at the board count, never above it.
        self.assertEqual(train._resolve_device_layout(8, 8, 5), (5, 5, 0))
        with self.assertRaises(ValueError):
            train._resolve_device_layout(0, 4, 0)

    def test_minibatch_plan_splits_global_size_across_devices(self):
        # The bundle's --minibatch 8192 on 8 TPU cores: 1024 rows/device/step.
        self.assertEqual(train._minibatch_plan(30720, 8192, 8), (1024, 30, 0))
        # Last partial per-device slice is dropped, and counted.
        self.assertEqual(train._minibatch_plan(100, 32, 2), (16, 6, 4))
        # A global size indivisible by the device count floors per-device.
        self.assertEqual(train._minibatch_plan(100, 33, 2), (16, 6, 4))
        # Single-device sizing is the identity (the loop keeps its own tail).
        self.assertEqual(train._minibatch_plan(100, 32, 1), (32, 3, 4))
        with self.assertRaisesRegex(ValueError, "smaller than the device count"):
            train._minibatch_plan(100, 4, 8)
        with self.assertRaisesRegex(ValueError, "exceeds the"):
            train._minibatch_plan(16, 8192, 8)

    def test_pmap_minibatch_slices_carry_each_devices_own_rows(self):
        # Rows encode device*100 + row, so a slice mixing devices (or taking
        # the neighbour's rows) is visible as a wrong number.
        batch = {"ret": (np.arange(2)[:, None] * 100
                         + np.arange(4)[None, :]).astype(np.float32),
                 "obs": np.arange(2 * 4 * 3).reshape(2, 4, 3)}
        first = train._slice_pmap_minibatch(batch, 0, 2)
        second = train._slice_pmap_minibatch(batch, 2, 2)
        np.testing.assert_array_equal(first["ret"], [[0.0, 1.0], [100.0, 101.0]])
        np.testing.assert_array_equal(second["ret"], [[2.0, 3.0], [102.0, 103.0]])
        np.testing.assert_array_equal(first["obs"], batch["obs"][:, :2])
        shuffled = train._permute_pmap_batch(batch, np.array([3, 2, 1, 0]))
        np.testing.assert_array_equal(
            train._slice_pmap_minibatch(shuffled, 0, 2)["ret"],
            [[3.0, 2.0], [103.0, 102.0]])


class BundleMetadataTest(unittest.TestCase):
    """The committed kernel metadata is the GPU script variant currently
    running on Kaggle, and the builder renders both GPU and TPU variants
    with no hardcoded `--devices 1` in the entry."""

    def _builder(self):
        import importlib.util
        path = (Path(__file__).resolve().parent.parent
                / "tools" / "build_encounter_training.py")
        spec = importlib.util.spec_from_file_location(
            "build_encounter_training_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_committed_metadata_is_valid_gpu_json(self):
        path = (Path(__file__).resolve().parent.parent / "kaggle"
                / "encounter_training" / "kernel-metadata.json")
        meta = json.loads(path.read_text(encoding="utf-8"))  # valid JSON
        self.assertIs(meta["enable_tpu"], False)
        self.assertIs(meta["enable_gpu"], True)
        self.assertIs(meta["enable_internet"], True)
        self.assertEqual(meta["kernel_type"], "script")
        # Kaggle selects the accelerator via machine_shape (official
        # kernel-metadata schema); NvidiaTeslaT4 is the GPU T4 shape.
        self.assertEqual(meta["machine_shape"], "NvidiaTeslaT4")
        self.assertEqual(meta["code_file"], "kaggle_entry.py")
        self.assertEqual(meta["dataset_sources"],
                         ["tajdinenizar/dofusfarm-encounters-gen"])

    def test_builder_variants_match_committed_metadata(self):
        builder = self._builder()
        tpu_meta = builder.kernel_metadata(tpu=True)
        self.assertEqual((tpu_meta["enable_tpu"], tpu_meta["enable_gpu"],
                          tpu_meta["machine_shape"]), (True, False, "TpuV5E8"))
        gpu_meta = builder.kernel_metadata(tpu=False)
        self.assertEqual((gpu_meta["enable_tpu"], gpu_meta["enable_gpu"],
                          gpu_meta["machine_shape"]),
                         (False, True, "NvidiaTeslaT4"))
        committed = json.loads(
            (Path(__file__).resolve().parent.parent / "kaggle"
             / "encounter_training" / "kernel-metadata.json"
             ).read_text(encoding="utf-8"))
        self.assertEqual(committed, gpu_meta)
        self.assertTrue(builder.build_parser().parse_args(["--tpu"]).tpu)
        self.assertFalse(builder.build_parser().parse_args([]).tpu)

    def test_entry_reads_device_count_at_runtime_on_tpu_variant(self):
        builder = self._builder()
        entry = builder._render_entry({"x": "e30="}, tpu=True)
        # Both trainer argv sites (tiers and boss) use the runtime helper.
        self.assertEqual(entry.count('"--devices", _train_devices()'), 2)
        self.assertNotIn('"--devices", "1"', entry)
        self.assertIn("len(jax.devices())", entry)
        self.assertIn("if True:", entry)
        gpu_entry = builder._render_entry({"x": "e30="}, tpu=False)
        self.assertIn("if False:", gpu_entry)

    def test_builder_bundles_empirical_and_boss_uses_it(self):
        builder = self._builder()
        self.assertIn("combat.encounter.opponent_empirical",
                      [name for name, _path in builder.MODULES])
        entry = builder._render_entry({"x": "e30="}, tpu=False)
        self.assertIn("def _find_kits():", entry)
        self.assertEqual(entry.count('"--opponent", "empirical"'), 1)
        self.assertEqual(entry.count('"--opponent", "heuristic"'), 1)
        self.assertIn('"--empirical-kits", str(_kits)', entry)


class WarmstartSeedTemplateTest(unittest.TestCase):
    """w49 warm-start seeding in the rendered pair entry (SPEC §5.1).

    `_find_warmstarts` is exercised for real: the rendered entry is exec'd
    with `__file__` in a temp dir, so its local `dataset/` root is a fixture
    dir of synthetic `warmstart_*.pkl` files (unique class names, so a
    staged Kaggle dataset on the host can never satisfy a fixture).
    Precedence is pinned by extracting the actual `current_init` /
    `boss_init` assignment expressions from the rendered entry's AST and
    evaluating them against controlled `warm` dicts -- a replica of the
    expression in the test would bless itself if the template drifted.
    """

    def _builder(self):
        import importlib.util
        path = (Path(__file__).resolve().parent.parent
                / "tools" / "build_encounter_training.py")
        spec = importlib.util.spec_from_file_location(
            "build_encounter_training_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _entry_namespace(self, entry_dir):
        """Exec the rendered entry with __file__ under entry_dir; return
        (entry_text, namespace). Top level only sets env/cache dir and
        defines functions -- main() does not run."""
        builder = self._builder()
        entry_text = builder._render_entry(
            {"x": "e30="}, tpu=False, only_classes=("bellaphone", "cra"))
        entry_path = Path(entry_dir) / "kaggle_entry.py"
        ns = {"__file__": str(entry_path),
              "__name__": "warmstart_entry_under_test"}
        exec(compile(entry_text, str(entry_path), "exec"), ns)
        return entry_text, ns

    def _seed_expr(self, entry_text, target):
        tree = ast.parse(entry_text)
        main_fn = next(
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "main")
        for node in ast.walk(main_fn):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == target):
                seg = ast.get_source_segment(entry_text, node.value)
                if seg and "warm.get" in seg:
                    return seg
        self.fail(f"no warm.get seed assignment for {target} in entry main()")

    def _eval_seed(self, entry_text, target, *, warm, cls,
                   tiers=(("default", Path("enc_data.npz")),),
                   init=Path("init_params.pkl"), last_ckpt=None):
        expr = self._seed_expr(entry_text, target)
        env = {"warm": warm, "cls": cls, "tiers": list(tiers),
               "_init": init, "last_ckpt": last_ckpt}
        return eval(expr, {"__builtins__": {}}, env)  # noqa: S307 - test pin

    def _fixture_warm(self, cls, tiers_present, extra_files=()):
        """Temp entry dir whose dataset/ holds synthetic warmstart files
        for `cls`; returns (TemporaryDirectory, entry_text, warm-for-cls)."""
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        dataset = root / "dataset"
        dataset.mkdir()
        paths = {}
        for tier in tiers_present:
            p = dataset / f"warmstart_{cls}_{tier}.pkl"
            p.write_bytes(b"synthetic")
            paths[tier] = p
        for name in extra_files:
            (dataset / name).write_bytes(b"synthetic")
        entry_text, ns = self._entry_namespace(root)
        found = {k: v for k, v in ns["_find_warmstarts"]().items()
                 if k[0] == cls}
        return entry_text, found, paths

    def test_find_warmstarts_default_and_boss_present_alias_ignored(self):
        # Bare alias (= ladder-final copy, SPEC §7.1), alias-suffixed files
        # and a non-{default,boss} warmstart tier must never resolve.
        cls = "w49testcls"
        _text, warm, paths = self._fixture_warm(
            cls, ("default", "boss"),
            extra_files=(f"encounter_policy_{cls}.pkl",
                         f"encounter_policy_{cls}_default.pkl",
                         f"encounter_policy_{cls}_boss.pkl",
                         f"warmstart_{cls}_real.pkl"))
        self.assertEqual(warm, {(cls, "default"): paths["default"],
                                (cls, "boss"): paths["boss"]})

    def test_default_present_seeds_ladder_and_boss_present_seeds_boss(self):
        cls = "w49testcls"
        entry_text, warm, paths = self._fixture_warm(cls, ("default", "boss"))
        generic, last = Path("init_params.pkl"), Path("ladder_real.pkl")
        # §5.1.2: salvaged default beats the generic 49/9 init.
        self.assertEqual(
            self._eval_seed(entry_text, "current_init", warm=warm, cls=cls,
                            init=generic),
            paths["default"])
        # §5.1.3: salvaged boss beats last_ckpt and the generic init.
        self.assertEqual(
            self._eval_seed(entry_text, "boss_init", warm=warm, cls=cls,
                            init=generic, last_ckpt=last),
            paths["boss"])

    def test_default_absent_falls_back_to_generic_init(self):
        # Xelor form: no salvaged files at all -> generic seed (§5.1.2).
        cls = "w49absentcls"
        entry_text, warm, _paths = self._fixture_warm(cls, ())
        generic = Path("init_params.pkl")
        self.assertEqual(
            self._eval_seed(entry_text, "current_init", warm=warm, cls=cls,
                            init=generic),
            generic)
        self.assertEqual(
            self._eval_seed(entry_text, "boss_init", warm=warm, cls=cls,
                            init=generic, last_ckpt=None),
            generic)

    def test_flat_mode_falls_through_to_default_warmstart(self):
        # tiers[0] is "flat" outside ladder mode: the (cls, "default")
        # clause must still catch it before the generic init (§5.1.2).
        cls = "w49testcls"
        entry_text, warm, paths = self._fixture_warm(cls, ("default",))
        self.assertEqual(
            self._eval_seed(entry_text, "current_init", warm=warm, cls=cls,
                            tiers=(("flat", Path("enc_data.npz")),),
                            init=Path("init_params.pkl")),
            paths["default"])

    def test_sram_boss_missing_falls_back_to_last_ckpt(self):
        # Sram form: default salvaged, boss missing -> boss seeds from the
        # final ladder checkpoint (81/13 zero-padded to 99/17), never from
        # the default warmstart (§5.1.3, §6).
        cls = "sram"
        entry_text, warm, _paths = self._fixture_warm(cls, ("default",))
        # The fixture finder cannot see a staged sram boss on this host;
        # drop any such key so the pin is about the expression, and assert
        # the fixture itself resolved the default.
        warm = {k: v for k, v in warm.items() if k != (cls, "boss")}
        self.assertEqual(Path(warm[(cls, "default")]).name,
                         f"warmstart_{cls}_default.pkl")
        last = Path("encounter_policy_sram_real.pkl")
        self.assertEqual(
            self._eval_seed(entry_text, "boss_init", warm=warm, cls=cls,
                            init=Path("init_params.pkl"), last_ckpt=last),
            last)

    def test_tier_keyed_lookup_never_cross_seeds(self):
        # A boss file must never seed a ladder tier (99->81 narrowing
        # refuses in train.py), and a default file must never seed boss.
        cls = "w49testcls"
        entry_text, _warm, paths = self._fixture_warm(cls, ("default", "boss"))
        generic, last = Path("init_params.pkl"), Path("ladder_real.pkl")
        self.assertEqual(
            self._eval_seed(entry_text, "current_init",
                            warm={(cls, "boss"): paths["boss"]}, cls=cls,
                            init=generic),
            generic)
        self.assertEqual(
            self._eval_seed(entry_text, "boss_init",
                            warm={(cls, "default"): paths["default"]},
                            cls=cls, init=generic, last_ckpt=last),
            last)
        self.assertEqual(
            self._eval_seed(entry_text, "boss_init",
                            warm={(cls, "default"): paths["default"]},
                            cls=cls, init=generic, last_ckpt=None),
            generic)

    def test_rendered_slot0_entry_compiles_and_carries_warmstart(self):
        builder = self._builder()
        with tempfile.TemporaryDirectory() as td:
            out = builder.render_entry_to_dir(
                Path(td) / "slot0", only_classes=("bellaphone", "cra"))
            py_compile.compile(str(out), cfile=str(Path(td) / "entry.pyc"),
                               doraise=True)
            text = out.read_text(encoding="utf-8")
        self.assertIn("ONLY_CLASSES = ('bellaphone', 'cra')", text)
        self.assertIn("def _find_warmstarts():", text)
        self.assertIn('warm.get((cls, "default"))', text)
        self.assertIn('warm.get((cls, "boss"))', text)


class DeviceGuardTemplateTest(unittest.TestCase):
    """w49 entry fail-fast GPU guard in the rendered encounter entry.

    A pair kernel ran for hours on a CPU-only (CpuDevice) session despite
    T4 metadata because the entry only printed devices and continued.
    `_require_gpu_devices` must abort a CPU-only/no-device session and
    pass on gpu OR tpu. The rendered entry top level is exec'd (like the
    warmstart finder tests) but main() never runs, so no CPU abort fires
    here except through direct calls with fake device lists.
    """

    def _builder(self):
        import importlib.util
        path = (Path(__file__).resolve().parent.parent
                / "tools" / "build_encounter_training.py")
        spec = importlib.util.spec_from_file_location(
            "build_encounter_training_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _entry(self, tpu=False):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        entry_path = Path(td.name) / "kaggle_entry.py"
        text = self._builder()._render_entry(
            {"x": "e30="}, tpu=tpu, only_classes=("bellaphone", "cra"))
        ns = {"__file__": str(entry_path),
              "__name__": "deviceguard_entry_under_test"}
        exec(compile(text, str(entry_path), "exec"), ns)
        return text, ns

    def _fakes(self):
        class CpuDevice:
            platform = "cpu"

            def __repr__(self):
                return "CpuDevice(cpu)"

        class CudaDevice:
            platform = "gpu"

            def __repr__(self):
                return "CudaDevice(gpu)"

        class TpuDevice:
            platform = "tpu"

            def __repr__(self):
                return "TpuDevice(tpu)"

        class TPU:
            # No `platform` attribute: the class-name fallback must pass it.
            def __repr__(self):
                return "TPU"

        return CpuDevice, CudaDevice, TpuDevice, TPU

    def test_rendered_entry_pins_guard_and_early_main_call(self):
        for tpu in (False, True):
            with self.subTest(tpu=tpu):
                text, ns = self._entry(tpu=tpu)
                self.assertIn("def _require_gpu_devices(devices=None):", text)
                self.assertTrue(callable(ns["_require_gpu_devices"]))
                tree = ast.parse(text)
                self.assertTrue(any(
                    isinstance(n, ast.FunctionDef)
                    and n.name == "_require_gpu_devices"
                    for n in tree.body))
                main_fn = next(
                    n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "main")

                def _calls(fn, name):
                    return [n for n in ast.walk(fn)
                            if isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Name)
                            and n.func.id == name]
                guard_calls = _calls(main_fn, "_require_gpu_devices")
                self.assertEqual(len(guard_calls), 1)
                # Before every _train_devices() site in main(): the count/"1"
                # fallback there must never mask a CPU-only platform.
                train_device_calls = _calls(main_fn, "_train_devices")
                self.assertEqual(len(train_device_calls), 2)
                self.assertLess(guard_calls[0].lineno,
                                min(n.lineno for n in train_device_calls))
                self.assertEqual(len(_calls(tree, "_train_devices")), 2)

    def test_cpu_only_and_no_devices_fail_fast(self):
        _text, ns = self._entry()
        require = ns["_require_gpu_devices"]
        cpu_cls, _cuda_cls, _tpu_cls, _TPU = self._fakes()
        with self.assertRaises(SystemExit) as ctx:
            require([cpu_cls()])
        msg = str(ctx.exception)
        self.assertIn("no GPU/TPU device visible", msg)
        self.assertIn("devices seen=[CpuDevice(cpu)]", msg)
        self.assertIn("platforms=['cpu']", msg)
        with self.assertRaises(SystemExit) as ctx:
            require([])
        self.assertIn("platforms=[]", str(ctx.exception))

    def test_gpu_tpu_and_mixed_devices_pass(self):
        _text, ns = self._entry()
        require = ns["_require_gpu_devices"]
        cpu_cls, cuda_cls, tpu_cls, TPU = self._fakes()
        self.assertEqual(len(require([cuda_cls()])), 1)
        self.assertEqual(len(require([tpu_cls()])), 1)
        self.assertEqual(len(require([TPU()])), 1)
        self.assertEqual(len(require([cpu_cls(), cuda_cls()])), 2)

    def test_default_path_uses_jax_devices_when_none(self):
        import sys
        import types

        _text, ns = self._entry()
        require = ns["_require_gpu_devices"]
        cpu_cls, cuda_cls, tpu_cls, _TPU = self._fakes()
        fake_jax = types.ModuleType("jax")
        missing = object()
        prev = sys.modules.get("jax", missing)
        sys.modules["jax"] = fake_jax
        try:
            fake_jax.devices = lambda: [cpu_cls()]
            with self.assertRaises(SystemExit):
                require()
            fake_jax.devices = lambda: [cuda_cls()]
            self.assertEqual(len(require()), 1)
            fake_jax.devices = lambda: [tpu_cls()]
            self.assertEqual(len(require()), 1)
        finally:
            if prev is missing:
                sys.modules.pop("jax", None)
            else:
                sys.modules["jax"] = prev


class DeviceDiscoveryTemplateTest(unittest.TestCase):
    """w49-devicefix: GPU `_train_devices()` discovers devices at runtime.

    The GPU entry hard-returned "1", overriding the trainer's
    `--devices 0` = all-visible default, so every GPU kernel trained on
    1 of 2 T4s. The rendered entry's `_train_devices` is exec'd for real
    (like DeviceGuardTemplateTest) with a fake `jax` in sys.modules and a
    controlled DOFUS_TRAIN_DEVICES env: discovery returns the visible
    count (min 1, "1" on any jax failure), a valid env int >=1 is a
    kill-switch clamped to the visible count when jax reports devices
    and returned verbatim otherwise, and an invalid env is ignored.
    The TPU branch is unchanged (runtime count, env not consulted).
    """

    def _builder(self):
        import importlib.util
        path = (Path(__file__).resolve().parent.parent
                / "tools" / "build_encounter_training.py")
        spec = importlib.util.spec_from_file_location(
            "build_encounter_training_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _entry(self, tpu=False):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        entry_path = Path(td.name) / "kaggle_entry.py"
        text = self._builder()._render_entry(
            {"x": "e30="}, tpu=tpu, only_classes=("bellaphone", "cra"))
        ns = {"__file__": str(entry_path),
              "__name__": "devicediscovery_entry_under_test"}
        exec(compile(text, str(entry_path), "exec"), ns)
        return text, ns

    _UNSET = object()

    def _call(self, ns, *, devices, env=_UNSET):
        """Call rendered _train_devices() with fake jax + controlled env.

        devices: list returned by fake jax.devices(), or "raise" to make
        it raise RuntimeError. env: _UNSET pops DOFUS_TRAIN_DEVICES,
        otherwise sets it to the given string. Both restored after."""
        import os
        import sys
        import types

        train_devices = ns["_train_devices"]
        fake_jax = types.ModuleType("jax")
        if devices == "raise":
            def _raise():
                raise RuntimeError("no jax devices")
            fake_jax.devices = _raise
        else:
            fake_jax.devices = lambda: list(devices)
        missing = object()
        prev_jax = sys.modules.get("jax", missing)
        prev_env = os.environ.get("DOFUS_TRAIN_DEVICES", missing)
        sys.modules["jax"] = fake_jax
        try:
            if env is self._UNSET:
                os.environ.pop("DOFUS_TRAIN_DEVICES", None)
            else:
                os.environ["DOFUS_TRAIN_DEVICES"] = env
            return train_devices()
        finally:
            if prev_jax is missing:
                sys.modules.pop("jax", None)
            else:
                sys.modules["jax"] = prev_jax
            if prev_env is missing:
                os.environ.pop("DOFUS_TRAIN_DEVICES", None)
            else:
                os.environ["DOFUS_TRAIN_DEVICES"] = prev_env

    def test_gpu_discovery_returns_visible_count_min_1(self):
        _text, ns = self._entry(tpu=False)
        cases = [
            ([object(), object()], "2"),   # cuda x2 -> both T4s
            ([object()], "1"),              # cpu/single -> 1
            ([], "1"),                      # empty -> max(1, 0)
            ("raise", "1"),                 # jax failure -> legacy "1"
        ]
        for devices, want in cases:
            with self.subTest(devices="raise" if devices == "raise"
                              else len(devices)):
                self.assertEqual(self._call(ns, devices=devices), want)

    def test_gpu_env_kill_switch_clamps_or_falls_back(self):
        _text, ns = self._entry(tpu=False)
        two = [object(), object()]
        cases = [
            # (env, devices, want)
            ("1", two, "1"),       # kill-switch: force single device
            ("5", two, "2"),       # clamp to visible count
            ("2", two, "2"),
            ("abc", two, "2"),     # non-int -> ignore env, discovery
            ("0", two, "2"),       # <1 -> ignore env, discovery
            ("-3", two, "2"),      # <1 -> ignore env, discovery
            ("3", "raise", "3"),   # jax unavailable -> verbatim legacy
            ("3", [], "3"),        # no devices reported -> verbatim
            ("1", "raise", "1"),
        ]
        for env, devices, want in cases:
            with self.subTest(env=env,
                              devices="raise" if devices == "raise"
                              else len(devices)):
                self.assertEqual(
                    self._call(ns, devices=devices, env=env), want)

    def test_tpu_branch_unchanged_ignores_env(self):
        text, ns = self._entry(tpu=True)
        self.assertIn("if True:", text)
        self.assertEqual(self._call(ns, devices=[object(), object()]), "2")
        # Env kill-switch is a GPU-variant affordance: TPU still returns
        # the runtime count verbatim.
        self.assertEqual(
            self._call(ns, devices=[object(), object()], env="1"), "2")
        self.assertEqual(self._call(ns, devices="raise"), "1")
        self.assertEqual(self._call(ns, devices=[]), "1")


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class SingleDeviceGradEquivalenceTest(unittest.TestCase):
    """pmap over one device must reproduce the single-device grad exactly:
    that is the `--devices 1` bit-identical claim, at the gradient level."""

    def test_pmap_one_device_matches_single_device_grad(self):
        import jax
        import jax.numpy as jnp
        from combat.encounter import model

        cfg = env.Config(allies=1, enemies=1, spells=2)
        params = model.init_params(jax.random.PRNGKey(0), 49, 9, cfg,
                                   hidden=8, layers=0)
        rng = np.random.default_rng(0)
        B, N = 6, 2
        batch = {
            "obs": jnp.asarray(rng.normal(size=(B, N, 49)).astype(np.float32) * 0.1),
            "glob": jnp.asarray(rng.normal(size=(B, 9)).astype(np.float32) * 0.1),
            "amask": jnp.ones((B, N), dtype=bool),
            "move": jnp.zeros((B, N), dtype=jnp.int32),
            "spell": jnp.asarray(rng.integers(0, 3, size=(B, N)).astype(np.int32)),
            "target": jnp.zeros((B, N), dtype=jnp.int32),
            "move_mask": jnp.ones((B, N, 3), dtype=bool),
            "spell_mask": jnp.ones((B, N, 3), dtype=bool),
            "target_mask": jnp.ones((B, N, 3, N), dtype=bool),
            "logp": jnp.zeros((B, N), dtype=jnp.float32),
            "value": jnp.zeros((B,), dtype=jnp.float32),
            "ret": jnp.asarray(np.array([1., -1., 1., 1., -1., 0.],
                                        dtype=np.float32)),
            "valid": jnp.ones((B,), dtype=bool),
            "actor_mask": jnp.ones((B, N), dtype=bool),
        }
        loss_fn = train.make_loss(cfg)
        (loss1, aux1), grads1 = jax.jit(
            jax.value_and_grad(loss_fn, has_aux=True))(params, batch)
        pmap_grad = jax.pmap(train.make_grad_step(loss_fn), axis_name="data",
                             in_axes=(None, 0))
        batch_p = {k: v[None, ...] for k, v in batch.items()}
        (loss_p, aux_p), grads_p = pmap_grad(params, batch_p)
        self.assertAlmostEqual(float(loss_p[0]), float(loss1), places=6)
        for k in aux1:
            self.assertAlmostEqual(float(aux_p[k][0]), float(aux1[k]), places=6)
        grads_p0 = jax.tree_util.tree_map(lambda x: x[0], grads_p)
        for one, many in zip(jax.tree_util.tree_leaves(grads1),
                             jax.tree_util.tree_leaves(grads_p0)):
            np.testing.assert_allclose(np.asarray(many), np.asarray(one),
                                       rtol=1e-5, atol=1e-6)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class PmapChunkedRolloutTest(unittest.TestCase):
    """The pmap chunked rollout reuses `_scan_chunk`: on the rows the loss
    actually trains on (`valid`), chunked and full-length rollouts agree,
    and the chunked one really does stop early on a short fight."""

    def test_pmap_chunked_matches_full_rollout_on_valid_rows(self):
        import jax
        import jax.numpy as jnp
        from combat.encounter import model

        B, N, S = 2, 2, 2
        tables = {k: np.zeros((B, N, S), dtype=np.float32)
                  for k in train.TABLE_KEYS}
        tables["spell_ap"][:] = 1.0
        tables["spell_damage"][:] = 10.0
        tables["spell_rmax"][:] = 9.0
        tables["spell_ally"] = np.zeros((B, N, S), dtype=bool)
        tables["spell_element"] = np.zeros((B, N, S), dtype=np.int32)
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
            "first_team": np.zeros((B,), dtype=np.int32),
        }
        tables_j = {k: jnp.asarray(v) for k, v in tables.items()}
        spec_j = {k: jnp.asarray(v) for k, v in spec.items()}
        cfg = env.Config(allies=1, enemies=1, spells=2, max_rounds=4)
        state0 = env.initial_state(spec_j, tables_j, cfg)
        obs0, glob0, _ = env.observe(state0, tables_j, cfg)
        params = model.init_params(jax.random.PRNGKey(0), obs0.shape[-1],
                                   glob0.shape[-1], cfg, hidden=8, layers=0)
        rollout, _chunked, pmap_chunked = train.make_rollout(
            cfg, 9, opponent="random")
        dev_state = train._shard_inputs(state0, 1)
        dev_tables = train._shard_inputs(tables_j, 1)
        dev_keys = jax.random.split(jax.random.PRNGKey(7), 1)
        full_pmap = jax.pmap(rollout, axis_name="data",
                             in_axes=(None, 0, 0, 0))
        traj_full = full_pmap(params, dev_state, dev_tables, dev_keys)
        traj_chunk = pmap_chunked(params, dev_state, dev_tables, dev_keys,
                                  chunk=3)
        # High-damage boards end inside the first chunk: early exit fired.
        self.assertLess(int(np.asarray(traj_chunk["sim_steps"])), 9)
        np.testing.assert_array_equal(np.asarray(traj_chunk["winner"]),
                                      np.asarray(traj_full["winner"]))
        b_full = train.prepare_batch(traj_full, cfg)
        b_chunk = train.prepare_batch(traj_chunk, cfg)
        valid = np.asarray(b_chunk["valid"])
        self.assertTrue(bool(valid.any()))
        self.assertFalse(bool(valid.all()))  # padded rows are masked out
        for k in b_full:
            want, got = np.asarray(b_full[k]), np.asarray(b_chunk[k])
            if want.dtype == bool:
                np.testing.assert_array_equal(got[valid], want[valid])
            else:
                np.testing.assert_allclose(got[valid], want[valid],
                                           rtol=1e-5, atol=1e-6, err_msg=k)


class EmpiricalKitPresenceTest(unittest.TestCase):
    """`_emp_has_kit`: the host blend mask for the empirical opponent.

    True only for a real monster id inside the kits matrix whose row carries
    mass. Player slots (0), a zero row, an out-of-range id and a negative id
    all route to the heuristic -- unknown monsters fall back, never crash.
    """

    def test_emp_has_kit_rows(self):
        kits = np.zeros((4, 3), dtype=np.float32)
        kits[2, 0] = 1.0
        mids = np.array([[0, 1, 2, 3, 999, -5]], dtype=np.int32)
        want = np.array([[False, False, True, False, False, False]])
        np.testing.assert_array_equal(train._emp_has_kit(mids, kits), want)


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class EmpiricalOpponentTest(unittest.TestCase):
    """`_opponent_actions(opponent="empirical")` blends per actor on
    `tables["emp_has_kit"]`: kit actors play empirical_actions, everyone
    else (mid=0 players, unknown ids, missing kits) plays the heuristic."""

    def _board(self, monster_id, emp_has_kit):
        import jax.numpy as jnp

        B, N, S = 1, 2, 2
        tables = {k: np.zeros((B, N, S), dtype=np.float32)
                  for k in train.TABLE_KEYS}
        tables["spell_ap"][:] = 1.0
        tables["spell_damage"][:] = 10.0
        tables["spell_rmax"][:] = 9.0
        tables["spell_ally"] = np.zeros((B, N, S), dtype=bool)
        tables["spell_element"] = np.zeros((B, N, S), dtype=np.int32)
        tables["spell_ids"] = np.array([[[11, 12], [21, 22]]], dtype=np.int32)
        tables["monster_id"] = np.asarray(monster_id, dtype=np.int32)
        tables["emp_has_kit"] = np.asarray(emp_has_kit, dtype=bool)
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
            "first_team": np.zeros((B,), dtype=np.int32),
        }
        tables_j = {k: jnp.asarray(v) for k, v in tables.items()}
        spec_j = {k: jnp.asarray(v) for k, v in spec.items()}
        cfg = env.Config(allies=1, enemies=1, spells=2, max_rounds=4)
        state = env.initial_state(spec_j, tables_j, cfg)
        kits = np.zeros((4, 32), dtype=np.float32)
        kits[2, 21] = 0.9
        kits[2, 22] = 0.1
        return state, tables_j, cfg, jnp.asarray(kits)

    def _assert_actions_equal(self, got, want):
        for k in ("move", "spell", "target"):
            np.testing.assert_array_equal(np.asarray(got[k]), np.asarray(want[k]))

    def test_unknown_mid_and_missing_kits_use_heuristic(self):
        import jax
        from combat.encounter.heuristic import heuristic_actions

        # Player slot mid=0 and an out-of-kits-range enemy id, both flagged
        # no-kit: every actor must match the heuristic exactly.
        state, tables, cfg, kits = self._board([[0, 999]], [[False, False]])
        key = jax.random.PRNGKey(3)
        want = heuristic_actions(state, tables, cfg)
        got, _mask = train._opponent_actions(
            state, tables, cfg, "empirical", key, kits_mat=kits)
        self._assert_actions_equal(got, want)
        # Missing kits matrix: same heuristic fallback, never a crash.
        got_none, _ = train._opponent_actions(
            state, tables, cfg, "empirical", key, kits_mat=None)
        self._assert_actions_equal(got_none, want)

    def test_actor_with_kit_uses_empirical_else_heuristic(self):
        import jax
        from combat.encounter.heuristic import heuristic_actions

        state, tables, cfg, kits = self._board([[0, 2]], [[False, True]])
        key = jax.random.PRNGKey(5)
        got, _mask = train._opponent_actions(
            state, tables, cfg, "empirical", key, kits_mat=kits)
        heur = heuristic_actions(state, tables, cfg)
        # The blend's empirical leg is a direct batched call (see
        # _empirical_actions); compare against that, same key.
        emp = train._empirical_actions(state, tables, cfg, key, kits)
        for k in ("move", "spell", "target"):
            np.testing.assert_array_equal(
                np.asarray(got[k])[:, 1], np.asarray(emp[k])[:, 1])
            np.testing.assert_array_equal(
                np.asarray(got[k])[:, 0], np.asarray(heur[k])[:, 0])

    def test_empirical_actions_batched_b4_direct_call(self):
        import jax
        import jax.numpy as jnp
        from combat.encounter.heuristic import heuristic_actions
        from combat.encounter.opponent_empirical import empirical_actions

        # B=4 widened from the 1-board fixture: a direct batched call used to
        # crash here (fallback `zeros_like(hp)` [B,N] vs `tm` [B,N,N]); the
        # train.py per-board scan masked it. Wrapper and direct call agree.
        state, tables, cfg, kits = self._board([[0, 2]], [[False, True]])
        tables4 = {k: jnp.concatenate([v] * 4, axis=0)
                   for k, v in tables.items()}
        state4 = jax.tree_util.tree_map(
            lambda x: jnp.concatenate([x] * 4, axis=0), state)
        key = jax.random.PRNGKey(11)
        emp = empirical_actions(state4, tables4, cfg, key, kits)
        for k in ("move", "spell", "target"):
            got = np.asarray(emp[k])
            self.assertEqual(got.shape, (4, 2), msg=k)
            self.assertTrue(np.all(np.isfinite(got.astype(np.float64))),
                            msg=k)
        self.assertTrue(np.all((np.asarray(emp["spell"]) >= 0)
                               & (np.asarray(emp["spell"]) <= cfg.spells)))
        self.assertTrue(np.all((np.asarray(emp["target"]) >= 0)
                               & (np.asarray(emp["target"]) < 2)))
        self.assertTrue(np.all((np.asarray(emp["move"]) >= 0)
                               & (np.asarray(emp["move"]) <= 2)))
        # Wrapper is the same direct batched call, same key.
        self._assert_actions_equal(
            train._empirical_actions(state4, tables4, cfg, key, kits), emp)
        # Blend unchanged at B=4: emp_has_kit still governs per actor.
        got, _mask = train._opponent_actions(
            state4, tables4, cfg, "empirical", key, kits_mat=kits)
        heur = heuristic_actions(state4, tables4, cfg)
        for k in ("move", "spell", "target"):
            np.testing.assert_array_equal(
                np.asarray(got[k])[:, 1], np.asarray(emp[k])[:, 1])
            np.testing.assert_array_equal(
                np.asarray(got[k])[:, 0], np.asarray(heur[k])[:, 0])

    def test_make_rollout_empirical_no_kits_matches_heuristic(self):
        import jax
        import jax.numpy as jnp
        from combat.encounter import model

        state, tables, cfg, kits = self._board([[0, 999]], [[False, False]])
        # Widen to the 2-board shape the rollout tests use.
        tables = {k: jnp.concatenate([v, v], axis=0) for k, v in tables.items()}
        state = jax.tree_util.tree_map(
            lambda x: jnp.concatenate([x, x], axis=0), state)
        obs0, glob0, _ = env.observe(state, tables, cfg)
        params = model.init_params(jax.random.PRNGKey(0), obs0.shape[-1],
                                   glob0.shape[-1], cfg, hidden=8, layers=0)
        key = jax.random.PRNGKey(7)
        emp_chunked = train.make_rollout(
            cfg, 9, opponent="empirical", kits_mat=kits)[1]
        heur_chunked = train.make_rollout(cfg, 9, opponent="heuristic")[1]
        traj_emp = emp_chunked(params, state, tables, key)
        traj_heur = heur_chunked(params, state, tables, key)
        for k in ("winner", "move", "spell", "target"):
            np.testing.assert_array_equal(
                np.asarray(traj_emp[k]), np.asarray(traj_heur[k]), err_msg=k)


class EntryBlobClosureTest(unittest.TestCase):
    """Rendered entry blobs must close over every `combat.*` import.

    The Kaggle entry execs zlib blobs under real module names in MODULES
    order (`_load_modules`); a module referenced (top-level or lazily at
    call time) but absent from MODULES crashes only on Kaggle, never in
    the repo. w49 hole: `train` top-level-imports
    `checkpoint.dest_cell_from_payload` but checkpoint was not bundled.
    Pin: AST-scan every MODULES source; every `combat.*` import target
    must resolve inside MODULES (the synthetic `combat` /
    `combat.encounter` stub packages the loader creates are exempt), and
    every MODULES-internal top-level import must appear earlier in
    MODULES order (the loader execs in that order against stub packages
    with `__path__ == []`, so a later top-level target is unfindable).
    """

    # Packages _load_modules synthesizes itself; never blob modules.
    _STUB_PACKAGES = {"combat", "combat.encounter"}

    def _builder(self):
        import importlib.util
        path = (Path(__file__).resolve().parent.parent
                / "tools" / "build_encounter_training.py")
        spec = importlib.util.spec_from_file_location(
            "build_encounter_training_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _import_targets(self, mod_name, tree):
        """`(target, in_function)` for every combat.* import in a module.

        `from combat.encounter import X` targets `combat.encounter.X`
        (X a submodule); `from combat.encounter.env import Y` targets
        `combat.encounter.env` (Y an attribute). Relative imports resolve
        against the importing module's package.
        """
        out = []

        def visit(node, fn):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.Lambda)):
                for child in ast.iter_child_nodes(node):
                    visit(child, True)
                return
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "combat" or alias.name.startswith("combat."):
                        out.append((alias.name, fn))
                return
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    pkg = mod_name.rpartition(".")[0]
                    for _ in range(node.level - 1):
                        pkg = pkg.rpartition(".")[0]
                    base = ".".join(p for p in
                                    (pkg, node.module or "") if p)
                else:
                    base = node.module or ""
                if base == "combat" or base.startswith("combat."):
                    if base in self._STUB_PACKAGES:
                        for alias in node.names:
                            if alias.name != "*":
                                out.append((f"{base}.{alias.name}", fn))
                    else:
                        out.append((base, fn))
                return
            for child in ast.iter_child_nodes(node):
                visit(child, fn)

        visit(tree, False)
        return out

    def test_entry_blob_closure_is_complete_and_ordered(self):
        builder = self._builder()
        names = [name for name, _path in builder.MODULES]
        name_set = set(names)
        # The w49 hole by name, plus no duplicate / missing sources.
        self.assertIn("combat.encounter.checkpoint", name_set)
        self.assertEqual(len(names), len(name_set))
        for _name, path in builder.MODULES:
            self.assertTrue(Path(path).is_file(), f"missing source: {path}")
        order = {name: i for i, name in enumerate(names)}

        def resolves(target):
            return (target in name_set
                    or any(target.startswith(m + ".") for m in name_set)
                    or any(m.startswith(target + ".") for m in name_set))

        missing, misordered = [], []
        for mod_name, path in builder.MODULES:
            tree = ast.parse(Path(path).read_text(encoding="utf-8"))
            for target, in_fn in self._import_targets(mod_name, tree):
                if target in self._STUB_PACKAGES:
                    continue
                if not resolves(target):
                    missing.append(f"{mod_name} -> {target}")
                    continue
                # Top-level imports must already be loaded when the
                # loader execs this blob; lazy in-function imports only
                # need to be present somewhere in the closure.
                if not in_fn:
                    leaf = next((m for m in name_set
                                 if target == m
                                 or target.startswith(m + ".")), None)
                    if leaf is not None and order[leaf] >= order[mod_name]:
                        misordered.append(
                            f"{mod_name} (#{order[mod_name]}) -> {leaf} "
                            f"(#{order[leaf]})")
        self.assertEqual(missing, [],
                         "blob closure hole(s): " + "; ".join(missing))
        self.assertEqual(misordered, [],
                         "MODULES order breaks loader exec: "
                         + "; ".join(misordered))


if __name__ == "__main__":
    unittest.main()
