"""Ladder-budget v2 (DESIGN.md §4-§9): quota-baked attempt cap, promote /
plateau exits, tier-best-copy retries, boss gate on any exit, per-mob
oversampling weights in train.py, and per-attempt unbeaten-id logging.

Pins, one per behaviour:
  cap       _ladder_attempt_cap 30h/2->14, 20h->9, 12h->8, 30h/1->16 (§9.1)
  render    LADDER_ATTEMPTS_CAP baked per render arg; v1 render keeps 30
  decision  rendered _ladder_exit: BEATEN/PROMOTE/PLATEAU/STUCK + g1 guard
  replay    entry main() over a stub train_main: exits at the DESIGN §3
            replay attempts, tier-best copy retention, boss entered on
            every exit kind, oversample argv from attempt 2 only
  taper     _attempt_iters (w49-opttaper): plateaued attempts >=3 run 32
            iters, improving attempts keep 48, DOFUS_ATTEMPT_ITERS forces
            a constant, v1 renders keep fixed 48; replayed through the
            stub harness (boss site is attempt 1, so base/forced there)
  stop      STOP_AFTER_FIRST_CLASS (w49-stopafter1) baked const: pair
            replay trains class #1 through boss only when on (default
            off trains both), single-class is a no-op, v1+stop still
            stops, boss-off never fires the stop
  weights   _board_weights default 12/2/1 (BoardWeightsTest pins the
            explicit max_w=5 pass) + board=max + 30% mass cap; resample
            deterministic per seed, full coverage
  train     real tiny train() run: oversample stats line + report key,
            eval per_mob board counts stay full-corpus, corrupt weights
            file -> uniform fallback, [eval] unbeaten-ids line emitted

Runs under the heavy pytest wrapper (it names test_train_warmstart in the
same invocation); the pure-helper tests need no jax.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from combat.encounter import backend as enc_backend
from combat.encounter import train


def _builder():
    import importlib.util
    path = (Path(__file__).resolve().parent.parent
            / "tools" / "build_encounter_training.py")
    spec = importlib.util.spec_from_file_location(
        "build_encounter_training_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _entry_ns(entry_dir, **render_kw):
    """Exec the rendered entry top level (like the warmstart tests);
    main() does not run unless the test calls it."""
    builder = _builder()
    text = builder._render_entry({}, **render_kw)
    entry_path = Path(entry_dir) / "kaggle_entry.py"
    ns = {"__file__": str(entry_path), "__name__": "ladderbudget_entry"}
    exec(compile(text, str(entry_path), "exec"), ns)
    return text, ns


class LadderAttemptCapTest(unittest.TestCase):
    def test_quota_formula_pins(self):
        b = _builder()
        self.assertEqual(b._ladder_attempt_cap(30, 2), 14)
        self.assertEqual(b._ladder_attempt_cap(28, 2), 13)
        self.assertEqual(b._ladder_attempt_cap(26, 2), 12)
        self.assertEqual(b._ladder_attempt_cap(20, 2), 9)
        self.assertEqual(b._ladder_attempt_cap(12, 2), 8)   # clamp floor
        self.assertEqual(b._ladder_attempt_cap(30, 1), 16)  # clamp ceiling

    def test_render_bakes_cap_per_arg(self):
        b = _builder()
        cases = [
            ({}, "LADDER_ATTEMPTS_CAP = 14"),
            ({"quota_hours": 20}, "LADDER_ATTEMPTS_CAP = 9"),
            ({"only_classes": ("bellaphone",)}, "LADDER_ATTEMPTS_CAP = 16"),
            ({"ladder_budget": False}, "LADDER_ATTEMPTS_CAP = 30"),
            ({"ladder_budget": {"attempts": 11}}, "LADDER_ATTEMPTS_CAP = 11"),
        ]
        for kw, want in cases:
            with self.subTest(kw=kw):
                text = b._render_entry({"x": "e30="}, **kw)
                self.assertIn(want, text)
                for ph in ("__TIER_ATTEMPTS_DEFAULT__", "__PROMOTE_DEFICIT__",
                           "__PLATEAU_PATIENCE__", "__PLATEAU_MIN_ATTEMPTS__",
                           "__OVERSAMPLE_MAX_W__", "__STOP_AFTER_FIRST_CLASS__"):
                    self.assertNotIn(ph, text)

    def test_render_v2_constants_and_v1_optout(self):
        b = _builder()
        text = b._render_entry({"x": "e30="})
        self.assertIn("LADDER_PROMOTE_DEFICIT = 5", text)
        self.assertIn("LADDER_PLATEAU_PATIENCE = 5", text)
        self.assertIn("LADDER_PLATEAU_MIN_ATTEMPTS = 8", text)
        self.assertIn("LADDER_OVERSAMPLE_MAX_W = 12.0", text)
        v1 = b._render_entry({"x": "e30="}, ladder_budget=False)
        self.assertIn("LADDER_PROMOTE_DEFICIT = -1", v1)
        self.assertIn("LADDER_PLATEAU_MIN_ATTEMPTS = 31", v1)
        # v1 opt-out keeps the legacy (unused) oversample bake at 5.0.
        self.assertIn("LADDER_OVERSAMPLE_MAX_W = 5.0", v1)

    def test_render_bakes_stop_after_first_class(self):
        b = _builder()
        # Default off (legacy pair behaviour), on only when requested;
        # independent of ladder_budget (v1 opt-out keeps stop=True).
        self.assertIn("STOP_AFTER_FIRST_CLASS = False",
                      b._render_entry({"x": "e30="}))
        self.assertIn("STOP_AFTER_FIRST_CLASS = True",
                      b._render_entry({"x": "e30="},
                                      stop_after_first_class=True))
        v1_stop = b._render_entry({"x": "e30="}, ladder_budget=False,
                                  stop_after_first_class=True)
        self.assertIn("STOP_AFTER_FIRST_CLASS = True", v1_stop)
        self.assertIn("LADDER_ATTEMPT_TAPER = False", v1_stop)
        self.assertIn("LADDER_ATTEMPTS_CAP = 30", v1_stop)
        for text in (v1_stop, b._render_entry({"x": "e30="})):
            self.assertNotIn("__STOP_AFTER_FIRST_CLASS__", text)
            # Baked-only knob: no env lookup flips it (taper precedent:
            # env may force iters inside a v2 render, never the baked
            # on/off consts themselves).
            self.assertNotIn('DOFUS_STOP_AFTER_FIRST_CLASS', text)
        self.assertIn("STOP_AFTER_FIRST_CLASS", b.ENTRY_TEMPLATE)
        # Builder CLI flag parses default-off / explicit-on.
        self.assertFalse(b.build_parser().parse_args([]).stop_after_first_class)
        self.assertTrue(b.build_parser().parse_args(
            ["--stop-after-first-class"]).stop_after_first_class)

    def test_exit_labels_in_template_source(self):
        b = _builder()
        for label in ("BEATEN", "PROMOTE-THRESHOLD", "PLATEAU-ADVANCE",
                      "STUCK-CAP"):
            self.assertIn(label, b.ENTRY_TEMPLATE)
        self.assertIn("def _ladder_exit(", b.ENTRY_TEMPLATE)
        self.assertIn("summary.setdefault(\"ladder_exits\", {})",
                      b.ENTRY_TEMPLATE)


class LadderExitDecisionTest(unittest.TestCase):
    """Rendered _ladder_exit over the DESIGN §3 replay sequences."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        _text, ns = _entry_ns(cls._td.name)
        cls.exit = staticmethod(ns["_ladder_exit"])

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    KW = dict(mobs_total=235, all_beaten=False, tier_best_g1=0.97,
              attempts_max=14, promote_deficit=5, plateau_patience=5,
              plateau_min_attempts=8)

    def _call(self, history, **over):
        kw = {**self.KW, **over}
        return self.exit(history, tier_best_mobs=max(history), **kw)

    def test_beaten_only_on_all_beaten(self):
        self.assertEqual(
            self._call([235], all_beaten=True), "BEATEN")
        # 235 recorded without the report flag is not BEATEN semantics.
        self.assertNotEqual(self._call([235], all_beaten=False), "BEATEN")

    def test_promote_threshold_at_deficit_5_with_g1_guard(self):
        # ecaflip replay: 230 at att4 exits immediately.
        self.assertEqual(self._call([220, 225, 228, 230]), "PROMOTE-THRESHOLD")
        # g1 guardrail: same deficit with collapsed group-1 does not promote.
        self.assertIsNone(self._call([220, 225, 228, 230], tier_best_g1=0.85))
        # Deficit generalizes off the 235 total.
        self.assertEqual(
            self._call([90, 96], mobs_total=100), "PROMOTE-THRESHOLD")

    def test_plateau_masqueraider_replay_att10(self):
        seq = [225, 226, 227, 228, 229, 229, 229, 229, 229]
        self.assertIsNone(self._call(seq))  # att9: since-best = 4 < 5
        self.assertEqual(self._call(seq + [229]), "PLATEAU-ADVANCE")

    def test_plateau_bellaphone_creep_not_premature(self):
        # +2 at att9 (225->227) blocks att13 (since=4); att14 fires.
        seq = [200, 210, 215, 220, 222, 223, 224, 225, 227, 227, 227, 227, 227]
        self.assertIsNone(self._call(seq))
        self.assertEqual(self._call(seq + [227]), "PLATEAU-ADVANCE")

    def test_stuck_cap_ever_improving_below_threshold(self):
        seq = list(range(216, 230))  # 14 attempts, still improving, <230
        self.assertEqual(self._call(seq), "STUCK-CAP")

    def test_v1_constants_never_promote_or_plateau(self):
        kw = dict(promote_deficit=-1, plateau_min_attempts=31, attempts_max=30)
        self.assertIsNone(self._call([230], **kw))
        self.assertIsNone(self._call([229] * 14, **kw))


class AttemptItersDecisionTest(unittest.TestCase):
    """Rendered _attempt_iters (w49-opttaper) over scripted tier_history.

    tier_history is the RAW per-attempt mobs_beaten list main() appends
    after each attempt (regressed attempts included), so at attempt N the
    decider sees completed attempts 1..N-1. Attempts 1-2 have no gain
    delta yet and always run the base iters.
    """

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        _text, cls.ns_v2 = _entry_ns(cls._td.name)
        _text, cls.ns_v1 = _entry_ns(cls._td.name, ladder_budget=False)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    _UNSET = object()

    def _call(self, ns, attempt, history, base=48, env=_UNSET, smoke=False):
        missing = object()
        prev = os.environ.get("DOFUS_ATTEMPT_ITERS", missing)
        try:
            if env is self._UNSET:
                os.environ.pop("DOFUS_ATTEMPT_ITERS", None)
            else:
                os.environ["DOFUS_ATTEMPT_ITERS"] = str(env)
            return ns["_attempt_iters"](attempt, list(history), base,
                                         smoke=smoke)
        finally:
            if prev is missing:
                os.environ.pop("DOFUS_ATTEMPT_ITERS", None)
            else:
                os.environ["DOFUS_ATTEMPT_ITERS"] = prev

    def _seq(self, ns, completed, base=48):
        # Iters each attempt would run given the completed-attempt scores.
        return [self._call(ns, n, completed[:n - 1], base=base)
                for n in range(1, len(completed) + 1)]

    def test_plateau_sequence_full_then_tapered(self):
        self.assertEqual(self._seq(self.ns_v2, [229] * 5),
                         [48, 48, 32, 32, 32])

    def test_improving_gains_above_two_keep_full_iters(self):
        self.assertEqual(self._seq(self.ns_v2, [200, 210, 220, 230, 235]),
                         [48, 48, 48, 48, 48])
        # Boundary: a gain of exactly 3 keeps base, exactly 2 tapers.
        self.assertEqual(self._call(self.ns_v2, 3, [200, 203]), 48)
        self.assertEqual(self._call(self.ns_v2, 3, [200, 202]), 32)

    def test_raw_delta_semantics_not_tier_best(self):
        # att2 regressed to 200 off a 220 best; att3 recovered +5 raw to
        # 205: the raw delta (>2) keeps full iters even though the score
        # is still below the tier best (a best-so-far delta would taper).
        self.assertEqual(self._call(self.ns_v2, 4, [220, 200, 205]), 48)
        # A negative raw delta tapers; att2 has no delta at all yet.
        self.assertEqual(self._call(self.ns_v2, 3, [205, 200]), 32)
        self.assertEqual(self._call(self.ns_v2, 2, [200]), 48)
        self.assertEqual(self._call(self.ns_v2, 1, []), 48)

    def test_env_override_forces_constant_invalid_ignored(self):
        for attempt, hist in ((1, []), (2, [200]), (3, [229, 229]),
                              (3, [200, 210])):
            self.assertEqual(
                self._call(self.ns_v2, attempt, hist, env=16), 16)
        for bad in ("abc", "0", "-5"):
            self.assertEqual(self._call(self.ns_v2, 1, [], env=bad), 48)
            self.assertEqual(self._call(self.ns_v2, 3, [229, 229], env=bad), 32)
        # Smoke beats the iters envs, mirroring DOFUS_TIER_ITERS today.
        self.assertEqual(
            self._call(self.ns_v2, 3, [229, 229], env=16, smoke=True), 2)

    def test_v1_render_never_tapers_and_ignores_forced_env(self):
        self.assertEqual(self._seq(self.ns_v1, [229] * 5),
                         [48, 48, 48, 48, 48])
        # v1 ignores DOFUS_ATTEMPT_ITERS entirely (valid or invalid):
        # fixed/base iters, no taper and no env force.
        self.assertEqual(self._call(self.ns_v1, 3, [229, 229], env=16), 48)
        for bad in ("abc", "0", "-5"):
            self.assertEqual(self._call(self.ns_v1, 3, [229, 229], env=bad), 48)

    def test_boss_site_attempt1_yields_base_same_rule(self):
        # The boss site calls the helper as (1, [], boss_base): the base
        # passes through untouched (string base from DOFUS_BOSS_ITERS
        # included); the very same rule tapers a hypothetical att>=3.
        self.assertEqual(self._call(self.ns_v2, 1, [], base="48"), 48)
        self.assertEqual(self._call(self.ns_v2, 1, [], base=60), 60)
        self.assertEqual(self._call(self.ns_v2, 3, [229, 229]), 32)
        # Taper is a cap, never a raise above a smaller custom base.
        self.assertEqual(self._call(self.ns_v2, 3, [229, 229], base=20), 20)
        self.assertEqual(self._call(self.ns_v2, 3, [229, 229], base=60), 32)

    def test_render_bakes_taper_flag(self):
        b = _builder()
        v2 = b._render_entry({"x": "e30="})
        v1 = b._render_entry({"x": "e30="}, ladder_budget=False)
        self.assertIn("LADDER_ATTEMPT_TAPER = True", v2)
        self.assertIn("LADDER_ATTEMPT_TAPER = False", v1)
        for text in (v2, v1):
            self.assertNotIn("__ATTEMPT_TAPER__", text)
            self.assertIn("def _attempt_iters(", text)


class BoardWeightsTest(unittest.TestCase):
    PM = {"101": {"beaten": False, "win_rate": 0.0},
          "102": {"beaten": True, "win_rate": 0.3},
          "103": {"beaten": True, "win_rate": 0.9},
          "104": {"beaten": True, "win_rate": 0.5},
          "105": {"beaten": True, "win_rate": 0.49}}

    def test_unbeaten_fragile_floor_and_stats(self):
        mon = np.array([[0, 101], [0, 102], [0, 103]]
                       + [[0, 103]] * 40
                       + [[0, 104], [0, 105], [0, 0]], dtype=np.int32)
        w, stats = train._board_weights(mon, allies=1, per_mob=self.PM, max_w=5.0)
        self.assertEqual(w[0], 5.0)    # unbeaten
        self.assertEqual(w[1], 2.0)    # beaten, win_rate < 0.5 (fragile)
        self.assertEqual(w[2], 1.0)    # solid beaten floor
        self.assertEqual(w[-3], 1.0)   # win_rate == 0.5 is not fragile
        self.assertEqual(w[-2], 2.0)   # win_rate 0.49 is fragile
        self.assertEqual(w[-1], 1.0)   # no enemy mob -> floor
        self.assertGreater(w[0], w[1])
        self.assertGreater(w[1], w[2])
        self.assertEqual(stats["n_boards"], 46)
        self.assertEqual(stats["n_boosted_boards"], 3)
        self.assertEqual(stats["weight_max"], 5.0)
        self.assertEqual(stats["unbeaten_mobs"], 1)
        self.assertAlmostEqual(stats["boosted_mass_share"], 9 / 52)

    def test_board_weight_is_max_over_enemies(self):
        mon = np.array([[0, 101, 102]] + [[0, 103, 103]] * 20, dtype=np.int32)
        w, _stats = train._board_weights(mon, allies=1, per_mob=self.PM, max_w=5.0)
        self.assertEqual(w[0], 5.0)
        self.assertTrue(np.all(w[1:] == 1.0))

    def test_boosted_mass_capped_at_30_percent(self):
        mon = np.array([[0, 101]] * 4 + [[0, 103]] * 16, dtype=np.int32)
        w, stats = train._board_weights(mon, allies=1, per_mob=self.PM, max_w=5.0)
        self.assertAlmostEqual(stats["boosted_mass_share"], 0.30, places=9)
        self.assertTrue(np.all(w[:4] > 1.0))
        self.assertTrue(np.all(w[:4] < 5.0))
        self.assertTrue(np.all(w[4:] == 1.0))

    def test_max_w_caps_unbeaten_weight(self):
        mon = np.array([[0, 101]] + [[0, 103]] * 40, dtype=np.int32)
        w, _ = train._board_weights(mon, allies=1, per_mob=self.PM, max_w=3.0)
        self.assertEqual(w[0], 3.0)

    def test_empty_per_mob_is_uniform(self):
        mon = np.array([[0, 101], [0, 102]], dtype=np.int32)
        for pm in ({}, None):
            w, stats = train._board_weights(mon, allies=1, per_mob=pm, max_w=5.0)
            np.testing.assert_array_equal(w, [1.0, 1.0])
            self.assertEqual(stats["n_boosted_boards"], 0)
            self.assertEqual(stats["boosted_mass_share"], 0.0)

    def test_resample_deterministic_and_covering(self):
        w = np.array([5.0] * 4 + [1.0] * 16)
        a = train._resample_indices(w, 20000, seed=42)
        b = train._resample_indices(w, 20000, seed=42)
        np.testing.assert_array_equal(a, b)
        c = train._resample_indices(w, 20000, seed=43)
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(a.shape, (20000,))
        self.assertEqual(set(a.tolist()), set(range(20)))

    def test_unbeaten_ids_sorted(self):
        pm = {"105": {"beaten": False}, "101": {"beaten": False},
              "102": {"beaten": True}}
        self.assertEqual(train._unbeaten_ids(pm), [101, 105])
        self.assertEqual(train._unbeaten_ids({}), [])


class LadderEntryReplayTest(unittest.TestCase):
    """Entry main() over a stub train_main (rendered entry exec'd like the
    warmstart tests; sys.modules stub for combat.encounter.train.main).

    Stub reports are scripted per tier: (mobs_beaten, eval_pw, g1) rows.
    The stub raises if the ladder asks for an attempt past the script,
    so an exit that fires late fails loudly instead of silently looping.
    """

    CLS = "w49lbcls"
    ENV_KEYS = ("DOFUS_SMOKE", "DOFUS_TIER_ATTEMPTS", "DOFUS_TIER_ITERS",
                "DOFUS_ONLY_CLASSES", "DOFUS_CLASS", "DOFUS_PROMOTE_DEFICIT",
                "DOFUS_PLATEAU_PATIENCE", "DOFUS_PLATEAU_MIN_ATTEMPTS",
                "DOFUS_OVERSAMPLE", "DOFUS_OVERSAMPLE_MAX_W", "DOFUS_BOSS",
                "DOFUS_ATTEMPT_ITERS", "DOFUS_BOSS_ITERS")

    def _run(self, seqs, tiers=("default", "real"), env=None, render_kw=None,
             classes=None):
        # classes=None keeps the legacy single-CLS harness; a tuple adds
        # per-class stub packs (seqs may key by tier alone -- shared script,
        # per-(class,tier) attempt counters -- or by (class, tier)).
        classes = tuple(classes) if classes else (self.CLS,)
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        dataset = root / "dataset"
        dataset.mkdir()
        paths = {}
        for cls_name in classes:
            for tier in list(tiers) + ["boss"]:
                p = dataset / f"enc_{cls_name}_{tier}.npz"
                p.write_bytes(b"stub")
                paths[(cls_name, tier)] = p
        _text, ns = _entry_ns(root, **(render_kw or {}))
        state = {"calls": [], "boss_calls": [], "counters": {}}
        tier_by_data = {str(paths[(c, t)]): (c, t)
                        for c in classes for t in tiers}
        boss_by_data = {str(paths[(c, "boss")]): c for c in classes}

        def fake_train_main(argv):
            argv = list(argv)
            def opt(flag):
                return argv[argv.index(flag) + 1] if flag in argv else None
            init = opt("--init")
            init_bytes = Path(init).read_bytes() if init and Path(init).is_file() else None
            rec = {"argv": argv, "init": init, "init_bytes": init_bytes,
                   "data": opt("--data"), "out": opt("--out")}
            out_p, rep_p = Path(rec["out"]), Path(opt("--report-json"))
            if opt("--opponent") == "empirical":
                rec.update(cls=boss_by_data[rec["data"]], tier="boss",
                           attempt=1, mobs=0)
                state["boss_calls"].append(rec)
                out_p.write_bytes(b"boss-bytes")
                rep_p.write_text(json.dumps(
                    {"mobs_beaten": 0, "mobs_total": 1, "all_mobs_beaten": False,
                     "per_mob": {}, "rows": [], "best_iter": 0, "rules": {}}), encoding="utf-8")
                return 0
            cls_name, tier = tier_by_data[rec["data"]]
            ckey = (cls_name, tier)
            n = state["counters"].get(ckey, 0)
            state["counters"][ckey] = n + 1
            seq = seqs.get(ckey, seqs[tier]) if (ckey in seqs or tier in seqs) \
                else seqs[ckey]
            if n >= len(seq):
                raise AssertionError(f"ladder overran scripted {tier} attempts")
            mobs, eval_pw, g1 = seq[n]
            rec.update(cls=cls_name, tier=tier, attempt=n + 1, mobs=mobs)
            state["calls"].append(rec)
            out_p.write_bytes(f"{tier}-att{n + 1}-mobs{mobs}".encode())
            per_mob = {str(i): {"boards": 1, "wins": 1 if i <= mobs else 0,
                                "beaten": i <= mobs,
                                "win_rate": 1.0 if i <= mobs else 0.0}
                       for i in range(1, 236)}
            rep_p.write_text(json.dumps({
                "mobs_beaten": mobs, "mobs_total": 235,
                "all_mobs_beaten": mobs >= 235, "per_mob": per_mob,
                "rows": [{"iter": 20, "eval_heuristic_player_win": eval_pw,
                          "eval_heuristic_player_win_group1": g1}],
                "best_iter": 20}), encoding="utf-8")
            return 0

        fake_mod = types.ModuleType("combat.encounter.train")
        fake_mod.main = fake_train_main
        ns["_find_ladder_npzs"] = lambda: {
            (c, t): paths[(c, t)] for c in classes for t in tiers}
        ns["_find_class_npzs"] = lambda: (
            [(f"{c}_{t}", paths[(c, t)]) for c in classes for t in tiers]
            + [(f"{c}_boss", paths[(c, "boss")]) for c in classes])
        ns["_find_warmstarts"] = lambda: {}
        ns["_find_init"] = lambda: None
        ns["_find_kits"] = lambda: None
        ns["_require_gpu_devices"] = lambda devices=None: []
        ns["_env_report"] = lambda: None
        ns["_res"] = lambda tag: None
        ns["_io_counters"] = lambda: (0, 0)
        ns["_meminfo"] = lambda: (1000.0, 500.0)
        ns["_gpu_stats"] = lambda: None
        ns["_peak_rss_mib"] = lambda: 1.0
        ns["_train_devices"] = lambda: "1"
        prev = {k: os.environ.pop(k, None) for k in self.ENV_KEYS}
        for k, v in (env or {}).items():
            os.environ[k] = str(v)
        prev_mod = None
        import sys
        if "combat.encounter.train" in sys.modules:
            prev_mod = sys.modules["combat.encounter.train"]
        sys.modules["combat.encounter.train"] = fake_mod
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = ns["main"]()
        finally:
            if prev_mod is not None:
                sys.modules["combat.encounter.train"] = prev_mod
            else:
                sys.modules.pop("combat.encounter.train", None)
            for k, v in prev.items():
                if v is not None:
                    os.environ[k] = v
        summary = json.loads(
            (root / "out" / "encounter_training_summary.json").read_text(encoding="utf-8"))
        return {"rc": rc, "state": state, "summary": summary,
                "stdout": buf.getvalue(), "root": root}

    PROMOTE_DEF = [(220, 0.5, 0.97), (225, 0.5, 0.97),
                   (228, 0.5, 0.97), (230, 0.5, 0.97)]
    BEATEN = [(235, 0.5, 0.97)]

    def test_promote_gate_admits_boss_and_oversample_argv(self):
        r = self._run({"default": self.PROMOTE_DEF,
                       "real": [(228, 0.5, 0.97), (231, 0.5, 0.97)]})
        exits = r["summary"]["ladder_exits"][self.CLS]
        self.assertEqual(exits, {"default": "PROMOTE-THRESHOLD",
                                 "real": "PROMOTE-THRESHOLD"})
        self.assertEqual(len(r["state"]["boss_calls"]), 1)
        boss_argv = r["state"]["boss_calls"][0]["argv"]
        self.assertNotIn("--mob-weights-json", boss_argv)
        calls = r["state"]["calls"]
        self.assertEqual(len([c for c in calls if c["tier"] == "default"]), 4)
        att1 = calls[0]["argv"]
        self.assertNotIn("--mob-weights-json", att1)
        att2 = calls[1]["argv"]
        self.assertIn("--mob-weights-json", att2)
        seed_i = att2.index("--oversample-seed") + 1
        self.assertEqual(att2[seed_i], str(1000003 + 2 * 7919 + 0))
        real_att2 = [c for c in calls if c["tier"] == "real"][1]["argv"]
        rseed_i = real_att2.index("--oversample-seed") + 1
        self.assertEqual(real_att2[rseed_i], str(1000003 + 2 * 7919 + 1))
        # Honest rows: promote attempts keep all_mobs_beaten=False.
        jobs = [j for j in r["summary"]["jobs"] if j["tier"] == "default"]
        self.assertEqual(jobs[-1]["outcome"], "PROMOTE-THRESHOLD")
        self.assertFalse(jobs[-1]["all_mobs_beaten"])
        self.assertEqual(jobs[-1]["tier_best_mobs"], 230)
        self.assertIn("[ladder] unbeaten mobs att1 tier=default:",
                      r["stdout"])
        best = r["root"] / "out" / f"encounter_policy_{self.CLS}_default_best.pkl"
        self.assertEqual(best.read_bytes(), b"default-att4-mobs230")

    def test_plateau_gate_admits_boss(self):
        real = [(m, 0.5, 0.97) for m in
                [225, 226, 227, 228, 229, 229, 229, 229, 229, 229]]
        r = self._run({"default": self.BEATEN, "real": real})
        self.assertEqual(r["summary"]["ladder_exits"][self.CLS]["real"],
                         "PLATEAU-ADVANCE")
        self.assertEqual(len([c for c in r["state"]["calls"]
                              if c["tier"] == "real"]), 10)
        self.assertEqual(len(r["state"]["boss_calls"]), 1)

    def test_stuck_cap_gate_admits_boss(self):
        real = [(m, 0.5, 0.97) for m in range(216, 230)]
        r = self._run({"default": self.BEATEN, "real": real})
        self.assertEqual(r["summary"]["ladder_exits"][self.CLS]["real"],
                         "STUCK-CAP")
        self.assertIn("real", r["summary"]["tier_caps"][self.CLS])
        self.assertEqual(len([c for c in r["state"]["calls"]
                              if c["tier"] == "real"]), 14)
        self.assertEqual(len(r["state"]["boss_calls"]), 1)

    def test_beaten_gate_admits_boss(self):
        r = self._run({"default": self.BEATEN, "real": self.BEATEN})
        self.assertEqual(r["summary"]["ladder_exits"][self.CLS],
                         {"default": "BEATEN", "real": "BEATEN"})
        self.assertEqual(len(r["state"]["boss_calls"]), 1)

    def test_tier_best_copy_retention(self):
        seq = [(200, 0.50, 0.97), (190, 0.90, 0.97), (200, 0.60, 0.97),
               (201, 0.50, 0.97), (230, 0.50, 0.97)]
        r = self._run({"default": seq, "real": self.BEATEN})
        calls = [c for c in r["state"]["calls"] if c["tier"] == "default"]
        self.assertEqual(len(calls), 5)
        # att2 retries from att1's tier-best copy.
        self.assertEqual(calls[1]["init_bytes"], b"default-att1-mobs200")
        self.assertTrue(calls[1]["init"].endswith("_best.pkl"))
        # att2 regressed (190, higher eval): att3 still seeds from att1 copy.
        self.assertEqual(calls[2]["init_bytes"], b"default-att1-mobs200")
        # att3 ties mobs 200 with higher eval -> becomes tier-best copy.
        self.assertEqual(calls[3]["init_bytes"], b"default-att3-mobs200")
        # att4 improves to 201 -> att5 seeds from att4's copy.
        self.assertEqual(calls[4]["init_bytes"], b"default-att4-mobs201")
        best = r["root"] / "out" / f"encounter_policy_{self.CLS}_default_best.pkl"
        self.assertEqual(best.read_bytes(), b"default-att5-mobs230")

    @staticmethod
    def _iters_of(call):
        argv = call["argv"]
        return argv[argv.index("--iters") + 1]

    def _tier_iters(self, r, tier):
        return [self._iters_of(c) for c in r["state"]["calls"]
                if c["tier"] == tier]

    # Plateaued tier: raw gains 0,0,0 -> att1/att2 full (no delta yet),
    # att>=3 tapered to 32. Ends BEATEN at att5 (exits unchanged).
    PLATEAU5 = [(225, 0.5, 0.97)] * 4 + [(235, 0.5, 0.97)]

    def test_attempt_taper_plateau_replay_iters_sequence(self):
        r = self._run({"default": self.PLATEAU5, "real": self.BEATEN})
        self.assertEqual(self._tier_iters(r, "default"),
                         ["48", "48", "32", "32", "32"])
        self.assertEqual(self._tier_iters(r, "real"), ["48"])
        self.assertEqual(
            r["summary"]["ladder_exits"][self.CLS]["default"], "BEATEN")
        # Boss site: a single attempt-1 call, so the same rule yields
        # the base 48 -- no boss attempt >=2 exists to taper.
        self.assertEqual([self._iters_of(c)
                          for c in r["state"]["boss_calls"]], ["48"])

    def test_attempt_taper_improving_replay_keeps_full_iters(self):
        seq = [(m, 0.5, 0.97) for m in (200, 203, 206, 209, 235)]
        r = self._run({"default": seq, "real": self.BEATEN})
        self.assertEqual(self._tier_iters(r, "default"), ["48"] * 5)
        self.assertEqual([self._iters_of(c)
                          for c in r["state"]["boss_calls"]], ["48"])

    def test_attempt_iters_env_forces_constant_replay(self):
        r = self._run({"default": self.PLATEAU5, "real": self.BEATEN},
                      env={"DOFUS_ATTEMPT_ITERS": "16"})
        self.assertEqual(self._tier_iters(r, "default"), ["16"] * 5)
        self.assertEqual(self._tier_iters(r, "real"), ["16"])
        self.assertEqual([self._iters_of(c)
                          for c in r["state"]["boss_calls"]], ["16"])

    def test_attempt_taper_v1_render_replay_fixed_48(self):
        r = self._run({"default": self.PLATEAU5, "real": self.BEATEN},
                      render_kw={"ladder_budget": False})
        self.assertEqual(self._tier_iters(r, "default"), ["48"] * 5)
        self.assertEqual(self._tier_iters(r, "real"), ["48"])
        self.assertEqual([self._iters_of(c)
                          for c in r["state"]["boss_calls"]], ["48"])

    # --- stop-after-first-class (w49-stopafter1) ---------------------
    STOP_CLS1, STOP_CLS2 = "w49stopa", "w49stopb"
    STOP_LINE1 = ("[entry] STOP_AFTER_FIRST_CLASS: class w49stopa boss "
                  "stage finished; exiting cleanly for harvest/relaunch")

    def _run_pair(self, render_kw, env=None):
        return self._run(
            {"default": self.BEATEN, "real": self.BEATEN},
            classes=(self.STOP_CLS1, self.STOP_CLS2),
            render_kw=render_kw, env=env)

    def test_stop_after_first_class_pair_only_first_trained(self):
        r = self._run_pair({"only_classes": (self.STOP_CLS1, self.STOP_CLS2),
                            "stop_after_first_class": True})
        self.assertEqual(r["rc"], 0)
        calls, boss = r["state"]["calls"], r["state"]["boss_calls"]
        # Class #1 full ladder (default+real BEATEN) + boss, class #2 zero.
        self.assertEqual([c["cls"] for c in calls],
                         [self.STOP_CLS1, self.STOP_CLS1])
        self.assertEqual([c["tier"] for c in calls], ["default", "real"])
        self.assertEqual(len(boss), 1)
        self.assertEqual(boss[0]["cls"], self.STOP_CLS1)
        self.assertEqual(boss[0]["tier"], "boss")
        all_calls = calls + boss
        self.assertEqual([c for c in all_calls
                          if c["cls"] == self.STOP_CLS2], [])
        self.assertIn(self.STOP_LINE1, r["stdout"])
        self.assertEqual(set(r["summary"]["ladder_exits"]), {self.STOP_CLS1})
        self.assertTrue(r["summary"]["stop_after_first_class"])
        self.assertEqual({j["class"] for j in r["summary"]["jobs"]},
                         {self.STOP_CLS1})

    def test_stop_off_default_both_classes_trained(self):
        r = self._run_pair({"only_classes": (self.STOP_CLS1, self.STOP_CLS2)})
        self.assertEqual(r["rc"], 0)
        calls, boss = r["state"]["calls"], r["state"]["boss_calls"]
        self.assertEqual([c["cls"] for c in calls],
                         [self.STOP_CLS1, self.STOP_CLS1,
                          self.STOP_CLS2, self.STOP_CLS2])
        self.assertEqual([c["cls"] for c in boss],
                         [self.STOP_CLS1, self.STOP_CLS2])
        self.assertNotIn("STOP_AFTER_FIRST_CLASS:", r["stdout"])
        self.assertFalse(r["summary"]["stop_after_first_class"])
        self.assertEqual(set(r["summary"]["ladder_exits"]),
                         {self.STOP_CLS1, self.STOP_CLS2})

    def test_stop_after_first_class_single_class_completes(self):
        # Harmless no-op: the sole class is also the last; run finishes
        # normally (rc 0, boss trained, summary + final alias written).
        r = self._run({"default": self.BEATEN, "real": self.BEATEN},
                      render_kw={"stop_after_first_class": True})
        self.assertEqual(r["rc"], 0)
        self.assertEqual(len(r["state"]["calls"]), 2)
        self.assertEqual(len(r["state"]["boss_calls"]), 1)
        self.assertEqual(r["summary"]["ladder_exits"][self.CLS],
                         {"default": "BEATEN", "real": "BEATEN"})
        self.assertTrue((r["root"] / "out"
                         / f"encounter_policy_{self.CLS}.pkl").is_file())

    def test_stop_after_first_class_v1_optout_still_stops(self):
        # v1 ladder: BEATEN is its own gate exit (promote/plateau baked
        # off), boss admitted on it; baked stop is independent of
        # ladder_budget, so it still exits after class #1's boss.
        r = self._run_pair({"only_classes": (self.STOP_CLS1, self.STOP_CLS2),
                            "ladder_budget": False,
                            "stop_after_first_class": True})
        self.assertEqual(r["rc"], 0)
        self.assertEqual([c["cls"] for c in r["state"]["calls"]],
                         [self.STOP_CLS1, self.STOP_CLS1])
        self.assertEqual([c["cls"] for c in r["state"]["boss_calls"]],
                         [self.STOP_CLS1])
        self.assertIn(self.STOP_LINE1, r["stdout"])
        self.assertEqual(r["summary"]["ladder_exits"][self.STOP_CLS1],
                         {"default": "BEATEN", "real": "BEATEN"})

    def test_stop_skipped_when_boss_stage_did_not_run(self):
        # Clean-boss-completion gate: DOFUS_BOSS=off means no boss ran
        # for class #1, so stop must not fire -- class #2 trains too.
        r = self._run_pair({"only_classes": (self.STOP_CLS1, self.STOP_CLS2),
                            "stop_after_first_class": True},
                           env={"DOFUS_BOSS": "off"})
        self.assertEqual(r["rc"], 0)
        self.assertEqual(r["state"]["boss_calls"], [])
        self.assertEqual({c["cls"] for c in r["state"]["calls"]},
                         {self.STOP_CLS1, self.STOP_CLS2})
        self.assertNotIn("STOP_AFTER_FIRST_CLASS:", r["stdout"])


@unittest.skipUnless(enc_backend.HAS_JAX and not enc_backend.FORCE_NUMPY,
                     "needs the jax backend (CPU jax is enough)")
class TrainOversampleIntegrationTest(unittest.TestCase):
    """Real train() on a 256-board corpus (lightest route that passes the
    --samples<256 oversample gate): eval stays full-corpus, so per_mob
    board counts are the corpus composition regardless of resampling."""

    B = 256

    def _corpus(self, tmp):
        B, N, S = self.B, 2, 2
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
            "monster_id": np.array(
                [[0, 777]] * 8 + [[0, 888]] * (B - 8), dtype=np.int32),
        })
        corpus = Path(tmp) / "enc.npz"
        np.savez(corpus, **data)
        return corpus

    def _args(self, tmp, corpus, weights, iters):
        return train.build_parser().parse_args([
            "--data", str(corpus), "--out", str(Path(tmp) / "out.pkl"),
            "--samples", str(self.B), "--iters", str(iters),
            "--eval-every", "1", "--allies", "1", "--enemies", "1",
            "--spells", "2", "--max-rounds", "2", "--hidden", "8",
            "--layers", "1", "--seed", "3",
            "--report-json", str(Path(tmp) / "report.json"),
            "--mob-weights-json", str(weights),
            "--oversample-seed", "7"])

    def test_oversample_stats_report_and_eval_unbeaten_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._corpus(tmp)
            weights = Path(tmp) / "weights.json"
            weights.write_text(json.dumps({
                "777": {"beaten": False, "win_rate": 0.0, "boards": 8},
                "888": {"beaten": True, "win_rate": 0.9, "boards": 248}}), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                train.train(self._args(tmp, corpus, weights, iters=1))
            out = buf.getvalue()
            stats_lines = []
            for line in out.splitlines():
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and "oversample" in obj:
                    stats_lines.append(obj["oversample"])
            self.assertEqual(len(stats_lines), 1)
            st = stats_lines[0]
            self.assertEqual(st["n_boosted_boards"], 8)
            self.assertEqual(st["weight_max"], 12.0)  # default unbeaten wt
            self.assertEqual(st["unbeaten_mobs"], 1)
            self.assertEqual(st["seed"], 7)
            # 8 boards x 12 / (8x12 + 248x1) = 96/344 (< 30%: no scaling).
            self.assertAlmostEqual(st["boosted_mass_share"], 96 / 344)
            report = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["oversample"]["n_boosted_boards"], 8)
            # Eval untouched: denominators are the full corpus boards.
            self.assertEqual(report["per_mob"]["777"]["boards"], 8)
            self.assertEqual(report["per_mob"]["888"]["boards"], 248)
            m = re.search(r"\[eval\] unbeaten mobs iter 1: \[(.*?)\] \(n=(\d+)\)",
                          out)
            self.assertIsNotNone(m, "eval unbeaten-ids line missing")
            logged = [int(x) for x in m.group(1).split(",") if x.strip()]
            want = train._unbeaten_ids(report["per_mob"])
            self.assertEqual(logged, want)
            self.assertEqual(int(m.group(2)), len(want))

    def test_corrupt_weights_fall_back_to_uniform(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = self._corpus(tmp)
            weights = Path(tmp) / "weights.json"
            weights.write_text("{not json", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                train.train(self._args(tmp, corpus, weights, iters=0))
            self.assertIn("uniform training corpus", buf.getvalue())
            report = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            self.assertNotIn("oversample", report)


class LaunchQuotaTest(unittest.TestCase):
    """launch_pairs threaded quota: slot renders bake the quota cap and
    the dry-run line prints it. Stub builder (no Kaggle): its render
    derives the cap via the real builder formula from the quota_hours
    launch_pairs passes, and verify_entry must pass on the stub entry."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        path = (Path(__file__).resolve().parent.parent
                / "tools" / "launch_pairs.py")
        spec = importlib.util.spec_from_file_location(
            "launch_pairs_under_test", path)
        cls.lp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.lp)
        cls.real = _builder()

    def _stub_builder(self):
        lp, real = self.lp, self.real

        def render_entry_to_dir(target_dir, only_classes=None,
                                quota_hours=30.0, **_kw):
            normalized = real._normalize_only_classes(only_classes)
            cap = real._ladder_attempt_cap(quota_hours, len(normalized))
            stop = bool(_kw.get("stop_after_first_class", False))
            target = Path(target_dir)
            target.mkdir(parents=True, exist_ok=True)
            out = target / "kaggle_entry.py"
            out.write_text(
                f"ONLY_CLASSES = {normalized!r}\n"
                f"LADDER_ATTEMPTS_CAP = {cap}\n"
                f"STOP_AFTER_FIRST_CLASS = {stop!r}\n"
                "_train_devices()\n_train_devices()\n", encoding="utf-8")
            return out

        return types.SimpleNamespace(
            render_entry_to_dir=render_entry_to_dir,
            kernel_metadata=lambda tpu=False: dict(lp.EXPECTED_METADATA),
            _normalize_only_classes=real._normalize_only_classes)

    def _run_main(self, slots_arg, extra_argv):
        lp = self.lp
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            out_root = root / "bundles"
            argv = ["--slots", slots_arg, "--no-discover",
                    "--out-root", str(out_root), *extra_argv]
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with mock.patch.object(lp, "ALLOWED_OUT_BASE", root), \
                    mock.patch.object(lp, "load_builder",
                                      return_value=self._stub_builder()), \
                    contextlib.redirect_stdout(out_buf), \
                    contextlib.redirect_stderr(err_buf):
                rc = lp.main(argv)
            entry_path = out_root / f"slot{slots_arg}" / "kaggle_entry.py"
            entry_text = (entry_path.read_text(encoding="utf-8")
                          if entry_path.is_file() else "")
            return rc, out_buf.getvalue() + err_buf.getvalue(), entry_text

    def test_quota_for_slot_override_and_cap_parse(self):
        lp = self.lp
        self.assertEqual(lp.quota_for_slot(0, 30.0, {0: 10.67}), 10.67)
        self.assertEqual(lp.quota_for_slot(1, 30.0, {0: 10.67}), 30.0)
        self.assertEqual(lp.quota_for_slot(0, 30.0), 30.0)
        self.assertEqual(lp.quota_for_slot(0, 30.0, {}), 30.0)
        self.assertEqual(lp.parse_ladder_attempts_cap(
            "LADDER_ATTEMPTS_CAP = 8\n"), 8)
        self.assertIsNone(lp.parse_ladder_attempts_cap("x = 1\n"))
        # Direct clamp pins at the launch quotas (2-class pair).
        self.assertEqual(self.real._ladder_attempt_cap(10.67, 2), 8)
        self.assertEqual(self.real._ladder_attempt_cap(100, 2), 16)

    def test_slot_quota_bakes_cap_and_dry_run_prints_it(self):
        cases = [
            # (slots, extra argv, want cap) -- slot0 renders
            ("0", ["--quota-hours", "10.67"], 8),    # clamp floor
            ("0", ["--quota-hours", "30"], 14),
            ("0", ["--quota-hours", "100"], 16),     # clamp ceiling
            ("0", [], 14),                           # omitted: unchanged
            ("0", ["--quota-hours", "30",
                   "--quota-hours-slot0", "10.67"], 8),  # slot0 override
            ("1", ["--quota-hours", "30",
                   "--quota-hours-slot0", "10.67"], 14),  # override != slot1
        ]
        for slots_arg, extra, want in cases:
            with self.subTest(slots=slots_arg, extra=extra):
                rc, out, entry_text = self._run_main(slots_arg, extra)
                self.assertEqual(rc, 0, out)
                self.assertIn(f"LADDER_ATTEMPTS_CAP = {want}", entry_text)
                self.assertIn(f"slot{slots_arg}", out)
                self.assertIn(f"ladder_attempts_cap={want}", out)

    def test_stop_after_first_class_flag_threads_to_render(self):
        # Stub builder bakes whatever stop_after_first_class launch_pairs
        # passes it (real baking pinned in LadderAttemptCapTest); the
        # flag must reach every slot render and print in dry-run.
        self.assertTrue(self.lp.parse_stop_after_first_class(
            "STOP_AFTER_FIRST_CLASS = True\n"))
        self.assertFalse(self.lp.parse_stop_after_first_class(
            "STOP_AFTER_FIRST_CLASS = False\n"))
        self.assertIsNone(self.lp.parse_stop_after_first_class("x = 1\n"))
        for extra, want in ((["--stop-after-first-class"], True),
                            ([], False)):
            with self.subTest(extra=extra):
                rc, out, entry_text = self._run_main("0", extra)
                self.assertEqual(rc, 0, out)
                self.assertIn(f"STOP_AFTER_FIRST_CLASS = {want}", entry_text)
                self.assertIn(f"stop_after_first_class={want}", out)
                self.assertEqual(
                    self.lp.parse_stop_after_first_class(entry_text), want)


if __name__ == "__main__":
    unittest.main()
