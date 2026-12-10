"""Capture-validator checks for tools/validate_capture.py.

Synthetic good/bad/warn captures pin the PASS/WARN/FAIL severities
documented in the validator; the real ``live_fights2/fight_3737.json``
sample must PASS and the old-format ``live_fights/fight_3173.json``
must WARN (spawn fields/spellbooks absent, first-hp spawn fallback).
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.validate_capture import (  # noqa: E402
    main,
    validate_capture_dict,
    validate_capture_file,
)

CAST = "GameActionFightSpellCastMessage"
LOSS = "GameActionFightLifePointsLostMessage"


def _cast(source, target, spell, cell=370):
    return {
        "type": CAST, "at_action": 300, "source": source,
        "target": target, "spell": spell, "spell_level": 4,
        "cell": None, "destination_cell": cell, "effect": -1,
        "critical": 1, "delta": None, "value": None, "loss": None,
        "permanent_damages": None, "shield_loss": None,
        "fight_id": None, "_first_poll": 0,
    }


def _loss(source, target, loss=40):
    return {
        "type": LOSS, "at_action": 300, "source": source,
        "target": target, "spell": None, "spell_level": None,
        "cell": None, "destination_cell": None, "effect": 3715,
        "critical": None, "delta": None, "value": None, "loss": loss,
        "permanent_damages": None, "shield_loss": None,
        "fight_id": None, "_first_poll": 0,
    }


def _enemy(**overrides):
    fighter = {
        "id": -1, "name": "Boss Piwi", "cell": 100, "hp": 500,
        "max_hp": 500, "level": 50, "team": "enemy", "team_id": 1,
        "is_me": False, "is_monster": True, "alive": True,
        "ap": 6, "max_ap": 6, "mp": 3, "max_mp": 3,
        "resist_percent": {"neutral": 0, "earth": 10, "fire": 10,
                           "water": 10, "air": 10},
        "resist_fixed": {"neutral": 0, "earth": 0, "fire": 0,
                         "water": 0, "air": 0},
        "spells": [{"id": 123, "name": "Chomp"}],
        "spell_ids": [123],
    }
    fighter.update(overrides)
    return fighter


def _player(**overrides):
    fighter = {
        "id": 99, "name": "Hero", "cell": 230, "hp": 210,
        "max_hp": 210, "level": 26, "team": "player", "team_id": 0,
        "is_me": True, "is_monster": False, "alive": True,
        "ap": 6, "max_ap": 6, "mp": 3, "max_mp": 3,
        "resist_percent": {"neutral": 0, "earth": 0, "fire": 0,
                           "water": 0, "air": 0},
        "spells": [{"id": 61, "name": "Deviousness"}],
        "spell_ids": [61],
    }
    fighter.update(overrides)
    return fighter


def _good_capture():
    enemy_later = _enemy(hp=460)
    return {
        "fight_id": 999, "map_id": 150735873, "won": None,
        "spells": [{"id": 61, "name": "Deviousness"},
                   {"id": 62, "name": "Conspiracy"}],
        "polls": [
            {"round": 0, "my_cell": 230, "fighters": []},
            {"round": 0, "my_cell": 230,
             "fighters": [_enemy(), _player()]},
            {"round": 1, "my_cell": 230,
             "fighters": [enemy_later, _player(hp=170)]},
        ],
        "battle_log": [
            _cast(99, -1, 61),
            _cast(-1, 99, 123, cell=230),
            _loss(-1, 99, 40),
        ],
    }


def _run_main(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class GoodCaptureTests(unittest.TestCase):
    def test_good_capture_passes_with_zero_missing_counts(self):
        result = validate_capture_dict(_good_capture(), "good.json")
        self.assertEqual(result["status"], "PASS", result)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["warnings"], [])
        counts = result["counts"]
        self.assertEqual(counts["polls"], 3)
        self.assertEqual(counts["polls_with_fighters"], 2)
        self.assertEqual(counts["fighter_rows"], 4)
        self.assertEqual(counts["unique_fighters"], 2)
        self.assertEqual(counts["unique_enemies"], 1)
        self.assertEqual(counts["fighter_missing"],
                         {"name": 0, "id": 0, "cell": 0, "hp": 0})
        self.assertEqual(counts["spawn_missing"],
                         {"max_hp": 0, "level": 0, "res": 0,
                          "ap": 0, "mp": 0})
        self.assertEqual(counts["cast_events"], 2)
        self.assertEqual(counts["casts_parsed"], 2)
        self.assertEqual(counts["casts_unparseable"], 0)
        self.assertEqual(counts["casts_by_actor"], {"99": 1, "-1": 1})
        self.assertEqual(result["enemy_spells_presence_rate"], 1.0)
        self.assertEqual(result["spells_presence_rate"], 1.0)
        self.assertEqual(result["top_spells_rate"], 1.0)

    def test_casts_go_through_live_data_parser(self):
        result = validate_capture_dict(_good_capture())
        self.assertIn("live_data", result["cast_parser"])


class BadCaptureTests(unittest.TestCase):
    def test_missing_top_level_keys_fail(self):
        data = _good_capture()
        for key in ("polls", "battle_log", "spells"):
            del data[key]
        result = validate_capture_dict(data)
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(any("missing top-level keys" in e
                            for e in result["errors"]), result)

    def test_no_poll_with_fighters_fails(self):
        data = _good_capture()
        for poll in data["polls"]:
            poll["fighters"] = []
        result = validate_capture_dict(data)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["counts"]["polls_with_fighters"], 0)

    def test_no_enemy_fails(self):
        data = _good_capture()
        data["polls"][1]["fighters"] = [_player()]
        data["polls"][2]["fighters"] = [_player()]
        self.assertEqual(validate_capture_dict(data)["status"], "FAIL")

    def test_missing_hp_on_every_row_fails(self):
        data = _good_capture()
        for poll in data["polls"]:
            for fighter in poll.get("fighters") or []:
                fighter.pop("hp", None)
        result = validate_capture_dict(data)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["counts"]["fighter_missing"]["hp"], 4)

    def test_missing_name_somewhere_warns_with_counts(self):
        data = _good_capture()
        data["polls"][2]["fighters"][0].pop("name", None)
        result = validate_capture_dict(data)
        self.assertEqual(result["status"], "WARN")
        self.assertEqual(result["counts"]["fighter_missing"]["name"], 1)

    def test_only_unparseable_cast_fails(self):
        data = _good_capture()
        bad = _cast(99, -1, None)
        data["battle_log"] = [bad]
        result = validate_capture_dict(data)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["counts"]["casts_parsed"], 0)
        self.assertEqual(result["counts"]["casts_unparseable"], 1)

    def test_top_level_not_object_and_bad_json_fail(self):
        self.assertEqual(validate_capture_dict([1, 2])["status"], "FAIL")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text("{nope", encoding="utf-8")
            result = validate_capture_file(path)
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("invalid JSON", result["errors"][0])


class WarnCaptureTests(unittest.TestCase):
    def test_old_format_enemy_warns_with_spawn_missing_counts(self):
        # live_fights/ shape: id/name/cell/hp/ap/mp/is_me only -- the
        # matcher falls back to spawn_hp (first hp) and grade fields.
        enemy = {"id": -1, "name": "Purple Piwi", "cell": 426,
                 "hp": 200, "ap": 6, "mp": 3, "is_me": False}
        player = {"id": 99, "name": "Hero", "cell": 444,
                  "hp": 205, "ap": 6, "mp": 3, "is_me": True}
        data = _good_capture()
        data["polls"] = [
            {"round": 0, "fighters": [dict(enemy), dict(player)]},
            {"round": 1, "fighters": [dict(enemy, hp=150),
                                      dict(player)]},
        ]
        result = validate_capture_dict(data)
        self.assertEqual(result["status"], "WARN", result)
        self.assertEqual(result["counts"]["spawn_missing"],
                         {"max_hp": 1, "level": 1, "res": 1,
                          "ap": 0, "mp": 0})
        self.assertEqual(result["enemy_spells_presence_rate"], 0.0)

    def test_some_unparseable_casts_warn(self):
        data = _good_capture()
        data["battle_log"].append(_cast(-1, 99, None))
        result = validate_capture_dict(data)
        self.assertEqual(result["status"], "WARN")
        self.assertEqual(result["counts"]["casts_parsed"], 2)
        self.assertEqual(result["counts"]["casts_unparseable"], 1)

    def test_enemy_without_spellbook_warns(self):
        data = _good_capture()
        for poll in data["polls"]:
            for fighter in poll.get("fighters") or []:
                if fighter.get("team") == "enemy":
                    fighter["spells"] = []
                    fighter["spell_ids"] = []
        result = validate_capture_dict(data)
        self.assertEqual(result["status"], "WARN")
        self.assertEqual(result["enemy_spells_presence_rate"], 0.0)
        self.assertEqual(result["spells_presence_rate"], 0.5)
        self.assertEqual(result["counts"]["fighters_with_spells"], 1)

    def test_malformed_top_spell_entry_and_no_casts_warn(self):
        data = _good_capture()
        data["spells"] = [{"id": 61}, {"name": "no id"}]
        data["battle_log"] = [_loss(-1, 99)]
        result = validate_capture_dict(data)
        self.assertEqual(result["status"], "WARN")
        self.assertEqual(result["counts"]["spells_top_level"], 2)
        self.assertEqual(result["counts"]["spells_ok"], 1)
        self.assertEqual(result["top_spells_rate"], 0.5)


class CliTests(unittest.TestCase):
    def _write(self, directory, name, data):
        path = Path(directory) / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_cli_exit_codes_pass_warn_ok_fail_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = self._write(tmp, "good.json", _good_capture())
            warn_data = _good_capture()
            del warn_data["won"]
            warn = self._write(tmp, "warn.json", warn_data)
            bad = self._write(tmp, "bad.json", {"fight_id": 1})

            code, out = _run_main([str(good)])
            self.assertEqual(code, 0)
            self.assertIn("good.json: PASS", out)

            code, out = _run_main([str(warn)])
            self.assertEqual(code, 0)  # WARN ok
            self.assertIn("warn.json: WARN", out)

            code, out = _run_main([str(good), str(bad)])
            self.assertEqual(code, 1)
            self.assertIn("bad.json: FAIL", out)
            self.assertIn("summary:", out)

            code, _out = _run_main([str(Path(tmp) / "absent.json")])
            self.assertEqual(code, 1)

            code, _out = _run_main([])
            self.assertEqual(code, 2)

    def test_validate_dir_summary_and_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, "fight_1.json", _good_capture())
            warn_data = _good_capture()
            del warn_data["won"]
            self._write(tmp, "fight_2.json", warn_data)
            (Path(tmp) / "notes.txt").write_text("ignored",
                                                  encoding="utf-8")
            code, out = _run_main(["--validate-dir", tmp])
            self.assertEqual(code, 0, out)
            self.assertIn("summary: files=2 PASS=1 WARN=1 FAIL=0", out)

            empty = Path(tmp) / "empty"
            empty.mkdir()
            code, out = _run_main(["--validate-dir", str(empty)])
            self.assertEqual(code, 1)
            self.assertIn("FAIL=1", out)

            code, _out = _run_main(["--validate-dir",
                                    str(Path(tmp) / "gone")])
            self.assertEqual(code, 1)


class RealCaptureTests(unittest.TestCase):
    def test_live_fights2_sample_passes(self):
        path = (REPO_ROOT / "data/game_graph/live_fights2"
                / "fight_3737.json")
        if not path.exists():
            self.skipTest("real capture not in this checkout")
        result = validate_capture_file(path)
        self.assertEqual(result["status"], "PASS", result)
        self.assertGreater(result["counts"]["polls_with_fighters"], 0)
        self.assertEqual(result["counts"]["casts_parsed"],
                         result["counts"]["cast_events"])
        self.assertGreater(result["counts"]["casts_parsed"], 0)
        self.assertEqual(result["counts"]["spawn_missing"],
                         {"max_hp": 0, "level": 0, "res": 0,
                          "ap": 0, "mp": 0})
        self.assertEqual(result["enemy_spells_presence_rate"], 1.0)
        code, out = _run_main([str(path)])
        self.assertEqual(code, 0, out)
        self.assertIn("fight_3737.json: PASS", out)

    def test_old_live_fights_sample_warns_but_exits_zero(self):
        path = (REPO_ROOT / "data/game_graph/live_fights"
                / "fight_3173.json")
        if not path.exists():
            self.skipTest("old-format capture not in this checkout")
        result = validate_capture_file(path)
        self.assertEqual(result["status"], "WARN", result)
        self.assertEqual(result["counts"]["unique_enemies"], 1)
        self.assertEqual(result["counts"]["spawn_missing"]["max_hp"], 1)
        self.assertEqual(result["counts"]["spawn_missing"]["level"], 1)
        self.assertEqual(result["counts"]["spawn_missing"]["res"], 1)
        code, _out = _run_main([str(path)])
        self.assertEqual(code, 0)


class HermeticTests(unittest.TestCase):
    def test_import_and_cli_pull_no_jax(self):
        probe = (
            "import sys; sys.path.insert(0, '.');"
            "import tools.validate_capture as v;"
            "print('jax_loaded', 'jax' in sys.modules);"
            "from tools.validate_capture import _load_live_data;"
            "_load_live_data();"
            "print('jax_after_live_data', 'jax' in sys.modules)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe], cwd=str(REPO_ROOT),
            capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("jax_loaded False", proc.stdout)
        self.assertIn("jax_after_live_data False", proc.stdout)

    def test_cli_subprocess_from_dofus_network(self):
        path = (REPO_ROOT / "data/game_graph/live_fights2"
                / "fight_3737.json")
        if not path.exists():
            self.skipTest("real capture not in this checkout")
        proc = subprocess.run(
            [sys.executable, "tools/validate_capture.py", str(path)],
            cwd=str(REPO_ROOT), capture_output=True, text=True,
            timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("fight_3737.json: PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
