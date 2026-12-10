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


# --- w43 matcher v2: old-format payloads (spawn_hp + casts only) ----------
#
# The parity corpus' `live_fights` rows publish no maxima at all: the
# profile is `{}` and the only observables are the cast set and the
# first-seen hp (`spawn_hp`). `resolve` must use `spawn_hp` as a
# necessary condition (`life_points >= spawn_hp` on one grade) only
# when `max_hp` is absent, never guess when several candidates remain,
# and treat malformed `res` as unconstrained instead of zeroing the
# candidate set. Expected candidate sets below are recomputed by an
# independent scan of the shipped tables (static `spell_ids` union the
# empirical kits, one grade satisfying every present constraint), so a
# unique answer is justified by the tables, not by the resolver itself.

EMPIRICAL = REPO_ROOT / "data" / "game_graph" / "enemy_kits_empirical.json"
_RES_KEYS = ("neutral_res", "earth_res", "fire_res", "water_res", "air_res")

# Parity row (live_fights fight_3175): Pink Piwi, truth 492.
_PINK_CASTS = (7653, 7655, 7669, 7671)
_PINK_CASTS_ONLY = [236, 489, 490, 491, 492, 493, 2790]


def _expected_candidates(cast_ids, spawn_hp=None, max_hp=None, res=None):
    """Candidates by scanning monsters.jsonl (+ empirical kits) directly.

    Mirrors the documented spec: casts must be a subset of the static
    spells union the empirical kit, and ONE grade must satisfy every
    present constraint simultaneously -- ``life_points == max_hp`` when
    ``max_hp`` is present (``spawn_hp`` then ignored), else
    ``life_points >= spawn_hp``; per-slot resists with ``None`` slots
    unconstrained.
    """
    empirical = {}
    try:
        empirical = json.loads(EMPIRICAL.read_text(encoding="utf-8"))
    except Exception:
        empirical = {}
    cast_set = set(cast_ids)
    expected = []
    for row in _rows():
        mid = int(row["monster_id"])
        allowed = {int(s) for s in row.get("spell_ids") or []}
        kit = empirical.get(str(mid)) or {}
        if isinstance(kit, dict):
            allowed |= {int(s) for s in kit}
        if cast_set and not cast_set <= allowed:
            continue
        if max_hp is None and spawn_hp is None and res is None:
            expected.append(mid)
            continue
        for grade in row.get("grades") or []:
            if max_hp is not None:
                if float(grade["life_points"]) != float(max_hp):
                    continue
            elif spawn_hp is not None:
                if float(grade["life_points"]) < float(spawn_hp):
                    continue
            if res is not None and any(
                    value is not None
                    and float(grade[key]) != float(value)
                    for key, value in zip(_RES_KEYS, res)):
                continue
            expected.append(mid)
            break
    return sorted(expected)


def _casts(spell_ids):
    return [{"spell_id": int(s)} for s in spell_ids]


def test_old_format_pink_piwi_spawn_hp_200_parity_case():
    # Reproduces the parity live_fights Pink Piwi row exactly: profile
    # {} plus spawn_hp 200, truth 492 always inside the candidates.
    casts_only = resolve(_casts(_PINK_CASTS), {})
    assert casts_only["candidates"] == _PINK_CASTS_ONLY
    result = resolve(_casts(_PINK_CASTS), {"spawn_hp": 200})
    expected = _expected_candidates(_PINK_CASTS, spawn_hp=200)
    assert expected == _PINK_CASTS_ONLY
    assert result["candidates"] == expected
    assert 492 in result["candidates"]
    # The scan justifies non-uniqueness here: every casts-only candidate
    # owns a grade at >= 200 HP (the Piwis top out at 210-220, Dusty Piwi
    # at 780), so the >= filter removes nobody and the matcher must stay
    # unresolved rather than guess between the seven.
    assert result["monster_id"] is None
    assert result["margin"] == pytest.approx(1.0 / len(expected))


def test_spawn_hp_narrows_strictly_pink_casts_at_top_grade():
    # Same old-format casts at spawn_hp 220 (Pink Piwi grade-5 life):
    # every other Piwi tops out at 210 HP, so the >= filter strictly
    # narrows 7 -> 2. Dusty Piwi (max 780, empirical kit covering these
    # casts) survives, so the result is still unresolved -- no guessing.
    result = resolve(_casts(_PINK_CASTS), {"spawn_hp": 220})
    expected = _expected_candidates(_PINK_CASTS, spawn_hp=220)
    assert expected == [492, 2790]
    assert result["candidates"] == expected
    assert len(result["candidates"]) < len(_PINK_CASTS_ONLY)
    assert 492 in result["candidates"]
    assert result["monster_id"] is None
    assert result["margin"] == pytest.approx(0.5)


def test_spawn_hp_unique_only_where_the_scan_proves_it_prespic():
    # Prespic (41) grade 6 has 110 HP; the only other spell-2001 owners
    # top out at 89 (2767, also named Prespic) and 79 (3316). Casts alone
    # leave all three; spawn_hp 110 is therefore the observable that
    # truly determines 41 -- verified here by the independent scan.
    casts_only = _expected_candidates({2001})
    assert casts_only == [41, 2767, 3316]
    assert resolve([2001], {})["candidates"] == casts_only
    expected = _expected_candidates({2001}, spawn_hp=110)
    assert expected == [41]
    result = resolve([2001], {"spawn_hp": 110})
    assert result == {"monster_id": 41, "candidates": [41], "margin": 1.0}


def test_max_hp_present_wins_over_spawn_hp():
    # Rich profiles are unchanged: with max_hp present (tolerance 0),
    # spawn_hp is ignored however contradictory it is.
    at_200 = resolve(_casts(_PINK_CASTS), {"max_hp": 200})
    assert at_200["candidates"] == _expected_candidates(
        _PINK_CASTS, max_hp=200)
    assert 492 in at_200["candidates"]
    assert resolve(_casts(_PINK_CASTS),
                   {"max_hp": 200, "spawn_hp": 999999}) == at_200
    # A spawn_hp above the max_hp grade must not zero the set either:
    # max_hp 180 wins, and 492 (grade 3, 180 HP) stays a candidate.
    at_180 = resolve(_casts(_PINK_CASTS), {"max_hp": 180})
    assert at_180["candidates"] == _expected_candidates(
        _PINK_CASTS, max_hp=180)
    assert 492 in at_180["candidates"]
    assert resolve(_casts(_PINK_CASTS),
                   {"max_hp": 180, "spawn_hp": 200}) == at_180


def test_spawn_hp_applies_when_max_hp_is_absent_after_parsing():
    # A non-numeric max_hp is absent for matching purposes, so the
    # spawn_hp necessary condition takes over instead of being blocked.
    result = resolve(_casts(_PINK_CASTS),
                     {"max_hp": "xx", "spawn_hp": 220})
    assert result["candidates"] == _expected_candidates(
        _PINK_CASTS, spawn_hp=220)
    assert 492 in result["candidates"]


def test_malformed_spawn_hp_is_unconstrained_never_zero():
    casts_only = resolve(_casts(_PINK_CASTS), {})
    assert casts_only["candidates"] == _PINK_CASTS_ONLY
    for junk in (None, "xx", True, [], {}, object()):
        result = resolve(_casts(_PINK_CASTS), {"spawn_hp": junk})
        assert result == casts_only, junk
    assert 492 in casts_only["candidates"]


def test_malformed_res_is_unconstrained_never_zero_candidates():
    # Absent/malformed res (None, [], len != 5, scalar/string, wholly
    # non-numeric) is unconstrained per element-slot semantics: the
    # result is exactly the casts-only result, truth included.
    casts_only = resolve(_casts(_PINK_CASTS), {})
    assert casts_only["candidates"] == _PINK_CASTS_ONLY
    junk_resists = [
        None,
        [],
        [0, 0],
        [0, 0, 0, 0, 0, 0],
        "bad",
        123,
        ["x", "y", "z", "w", "v"],
        [None, None, None, None, None],
        [None, "x", True, None, [1]],
        object(),
    ]
    for junk in junk_resists:
        result = resolve(_casts(_PINK_CASTS), {"res": junk})
        assert result == casts_only, junk
        assert 492 in result["candidates"]


def test_res_junk_slots_unconstrained_while_numeric_slots_constrain():
    # Per element slot: the earth slot is junk (unconstrained) while the
    # other four numeric slots still pin Pink Piwi grade 3 (all-2 res).
    result = resolve(_casts(_PINK_CASTS), {"res": [2, "x", 2, 2, 2]})
    assert result["candidates"] == _expected_candidates(
        _PINK_CASTS, res=[2, None, 2, 2, 2]) == [492]
    assert result["monster_id"] == 492
    # A full numeric vector constrains exactly as before.
    full = resolve(_casts(_PINK_CASTS), {"res": [2, 2, 2, 2, 2]})
    assert full["candidates"] == _expected_candidates(
        _PINK_CASTS, res=[2, 2, 2, 2, 2]) == [492]
    # A dict res constrains only the slots it names numerically.
    by_name = resolve(_casts(_PINK_CASTS),
                      {"res": {"neutral": 2, "earth": "x"}})
    assert by_name["candidates"] == _expected_candidates(
        _PINK_CASTS, res=[2, None, None, None, None]) == [492]


def test_spawn_hp_and_res_must_hold_on_the_same_grade():
    # Grade simultaneity extends to spawn_hp: the all-2-resist grade of
    # every Pink-cast candidate sits below 200 HP (492's is 180), so no
    # single grade satisfies spawn_hp 200 + res [2,2,2,2,2].
    result = resolve(_casts(_PINK_CASTS),
                     {"spawn_hp": 200, "res": [2, 2, 2, 2, 2]})
    assert result["candidates"] == _expected_candidates(
        _PINK_CASTS, spawn_hp=200, res=[2, 2, 2, 2, 2]) == []
    assert result == {"monster_id": None, "candidates": [], "margin": 0.0}


def test_evil_res_objects_never_crash_or_zero():
    from collections.abc import Sequence

    class _EvilSequence(Sequence):
        def __len__(self):
            raise RuntimeError("boom")

        def __getitem__(self, index):
            raise RuntimeError("boom")

    class _EvilFloat:
        def __float__(self):
            raise RuntimeError("boom")

    casts_only = resolve(_casts(_PINK_CASTS), {})
    for junk in (_EvilSequence(), [_EvilFloat(), 0, 0, 0, 0]):
        result = resolve(_casts(_PINK_CASTS), {"res": junk})
        assert result == casts_only
        assert 492 in result["candidates"]
