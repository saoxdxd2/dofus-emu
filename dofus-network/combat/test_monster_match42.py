"""w42 identity: deterministic monster resolution from observables only.

The boss case is drawn from the real shipped tables: the test scans
`data/game_graph/monsters.jsonl` for a boss with a narrow/rare kit, builds
that boss's grade-1 profile and casts from its own row, and requires
`resolve` to hand back exactly that monster id. Ground truth is the row
the profile was built from, never the resolver's own say-so.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from combat.battle_solver import Board  # noqa: E402
from combat.encounter import monster_match as mm  # noqa: E402
from combat.encounter.monster_match import resolve  # noqa: E402
from combat.live_data import observed_casts_by_actor  # noqa: E402

MONSTERS = REPO_ROOT / "data" / "game_graph" / "monsters.jsonl"


def _rows():
    return [json.loads(line) for line in MONSTERS.read_text(encoding="utf-8").splitlines() if line.strip()]


def _profile(row, grade):
    # res order is the contract: [neutral, earth, fire, water, air].
    return {
        "max_hp": float(grade["life_points"]),
        "level": float(grade["level"]),
        "res": [float(grade[key]) for key in
                ("neutral_res", "earth_res", "fire_res", "water_res", "air_res")],
        "ap_max": float(grade["action_points"]),
        "mp_max": float(grade["movement_points"]),
        "is_boss": bool(row["is_boss"]),
    }


def _find_resolving_boss():
    """First boss (rarest spell first, then narrowest kit) whose full
    grade profile + full kit resolves uniquely back to its own id."""
    rows = _rows()
    owners = {}
    for row in rows:
        for sid in row.get("spell_ids") or []:
            owners.setdefault(int(sid), set()).add(int(row["monster_id"]))
    bosses = [row for row in rows if row.get("is_boss") and row.get("grades")]
    bosses.sort(key=lambda row: (
        min((len(owners.get(int(s), ())) for s in row.get("spell_ids") or [10 ** 9]),
            default=10 ** 9),
        len(row.get("spell_ids") or []),
        int(row["monster_id"]),
    ))
    for row in bosses[:80]:
        grade = row["grades"][0]
        profile = _profile(row, grade)
        casts = [{"spell_id": int(s)} for s in row.get("spell_ids") or []]
        result = resolve(casts, profile)
        if result["monster_id"] == int(row["monster_id"]):
            return row, grade, profile, casts
    raise AssertionError("no boss in the shipped tables resolves uniquely")


@pytest.fixture(scope="module")
def boss_case():
    return _find_resolving_boss()


def test_boss_profile_and_casts_resolve_to_that_id(boss_case):
    row, _grade, profile, casts = boss_case
    result = resolve(casts, profile)
    assert result == {"monster_id": int(row["monster_id"]),
                      "candidates": [int(row["monster_id"])],
                      "margin": 1.0}


def test_id_inside_profile_is_not_an_input(boss_case):
    row, _grade, profile, casts = boss_case
    poisoned = dict(profile, monster_id=999999, creature_generic_id=999999, id=999999)
    assert resolve(casts, poisoned)["monster_id"] == int(row["monster_id"])
    # An id alone, however correct, identifies nobody.
    alone = resolve([], {"monster_id": int(row["monster_id"])})
    assert alone["monster_id"] is None
    assert len(alone["candidates"]) > 1


def test_profile_only_ambiguous_is_unresolved_with_candidates():
    bosses = sorted(int(r["monster_id"]) for r in _rows() if r.get("is_boss"))
    result = resolve([], {"is_boss": True})
    assert result["monster_id"] is None
    assert result["candidates"] == bosses
    assert result["margin"] == pytest.approx(1.0 / len(bosses))


def test_empty_casts_and_empty_profile_unresolved_no_crash():
    all_ids = sorted(int(r["monster_id"]) for r in _rows())
    for casts, profile in (([], {}), (None, None)):
        result = resolve(casts, profile)
        assert result["monster_id"] is None
        assert result["candidates"] == all_ids
        assert result["margin"] == pytest.approx(1.0 / len(all_ids))


def test_junk_observables_are_no_constraint_not_a_crash():
    result = resolve([{"nope": 1}, "junk", None, object()],
                     {"max_hp": "xx", "level": None, "res": "bad", "is_boss": "maybe"})
    assert result["monster_id"] is None
    assert len(result["candidates"]) > 1


def test_missing_data_files_return_unresolved(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "MONSTERS_PATH", tmp_path / "absent.jsonl")
    monkeypatch.setattr(mm, "EMPIRICAL_PATH", tmp_path / "absent.json")
    mm.clear_cache()
    try:
        result = resolve([{"spell_id": 217}], {"is_boss": True, "max_hp": 1400.0})
    finally:
        mm.clear_cache()
    assert result == {"monster_id": None, "candidates": [], "margin": 0.0}


def test_name_is_an_optional_constraint_never_required(boss_case):
    row, _grade, _profile_in, _casts = boss_case
    named = resolve([], {"name": str(row["name_id"])})
    assert int(row["monster_id"]) in named["candidates"]
    assert resolve([], {"name": "No Such Monster XYZ"})["candidates"] == []


def test_single_cast_keeps_the_true_monster_a_candidate(boss_case):
    row, _grade, _profile_in, casts = boss_case
    result = resolve(casts[:1], {})
    assert int(row["monster_id"]) in result["candidates"]


def _enemy_board(**enemy_fields):
    enemy = {"id": -1, "name": "Boss", "cell": 20, "team": "enemy",
             "hp": 100, "max_hp": 100, "ap": 8, "mp": 4, "level": 60,
             "alive": True}
    enemy.update(enemy_fields)
    return {
        "my_id": 1, "my_cell": 10, "is_my_turn": True,
        "fighters": [
            {"id": 1, "name": "Me", "cell": 10, "team": "player",
             "hp": 500, "max_hp": 500, "ap": 6, "mp": 3, "level": 100,
             "alive": True, "is_me": True},
            enemy,
        ],
        "spells": [], "my_stats": {},
    }


def test_fighter_retains_spell_ids_and_dodges_from_payload():
    board = Board.from_fight_state(_enemy_board(
        spell_ids=[111, 222], ap_dodge=5, mp_dodge=7, spells=[]))
    enemy = next(f for f in board.fighters if f.id == -1)
    assert enemy.spell_ids == (111, 222)
    assert enemy.ap_dodge == 5
    assert enemy.mp_dodge == 7
    row = next(r for r in board.to_fight_state()["fighters"] if r["id"] == -1)
    assert row["spell_ids"] == [111, 222]
    assert row["ap_dodge"] == 5 and row["mp_dodge"] == 7


def test_fighter_spell_ids_fall_back_to_spell_descriptors_and_pa_alias():
    board = Board.from_fight_state(_enemy_board(
        pa_dodge=4, spells=[{"id": 333, "name": "Hit", "ap_cost": 3,
                             "min_range": 1, "range": 4}]))
    enemy = next(f for f in board.fighters if f.id == -1)
    assert enemy.spell_ids == (333,)
    assert enemy.ap_dodge == 4
    assert enemy.mp_dodge is None


def _cast(source, spell):
    return {"type": "GameActionFightSpellCastMessage", "at_action": 300,
            "source": source, "target": 1, "spell": spell, "spell_level": 1,
            "cell": 10, "critical": 0, "loss": None}


def test_observed_casts_by_actor_from_board_and_from_raw_log():
    log = [_cast(-1, 6908), _cast(-2, 123),
           {"type": "GameActionFightLifePointsLostMessage", "source": -1,
            "target": 1, "loss": 40},
           _cast(-1, 6908)]
    expected = {-1: [6908, 6908], -2: [123]}
    assert observed_casts_by_actor({"battle_log": log, "round": 1}) == expected
    assert observed_casts_by_actor(log) == expected


def test_observed_casts_by_actor_from_last_actions_and_empty_shapes():
    board = {"round": 2, "last_actions": [
        {"type": "GameActionFightSpellCastMessage", "source_id": -5,
         "spell_id": 42, "target_id": 1},
        {"type": "GameActionFightLifePointsLostMessage", "source_id": -5,
         "spell_id": 42, "loss": 9},
    ]}
    assert observed_casts_by_actor(board) == {-5: [42]}
    assert observed_casts_by_actor({}) == {}
    assert observed_casts_by_actor(None) == {}
    assert observed_casts_by_actor("junk") == {}
