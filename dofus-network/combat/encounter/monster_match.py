"""Deterministic live monster identification from observables only.

The policy never sees a monster id: the live board publishes none for
enemies (the client's ``creature_generic_id`` is null on the recorded
corpus). This module resolves the id-like identity afterwards, by pure
set containment against the shipped static tables, so a caller can attach
static mechanics to an actor it already observed fighting.

Contract (fixed, imported by the serving worker)::

    resolve(casts, profile) -> {"monster_id": int | None,
                                "candidates": [int, ...],
                                "margin": float}

* ``casts`` is an iterable of observed casts attributed to ONE enemy
  actor: dicts carrying ``spell_id`` (``spellId``/``spell``/``id`` are
  also read, as are bare int spell ids). Anything unparseable is skipped.
  A one-shot iterator/generator is materialized to a list once at
  ``resolve`` entry, so the spell-id and damage passes both see it.
* ``profile`` is the observable stat block of that actor::

      {"max_hp": float, "level": float, "res": [5], "ap_max": float,
       "mp_max": float, "is_boss": bool, "spawn_hp": float}

  Every field is optional. ``res`` is a 5-vector in the codebase-canonical
  order ``[neutral, earth, fire, water, air]`` (the order used by
  ``touch_source.spec`` and ``TargetStats``). A dict ``res`` keyed by
  element name, and the aliases ``max_ap``/``max_mp``/``action_points``/
  ``movement_points``/``life_points``, are also accepted. Optional extras
  that constrain only when present: ``ap_dodge``/``mp_dodge`` (also
  ``pa_dodge``/``pm_dodge``), ``wisdom``, ``spawn_hp`` (see below),
  ``is_mini_boss``, ``name`` (matched case-insensitively against
  ``name_id``; never required), and ``expected_damage`` (see the damage
  profile rule below; never required).

Filtering rules
---------------
* Grade match: a monster is a candidate iff ONE of its grades satisfies
  every present profile field simultaneously -- ``life_points ==
  max_hp``, ``level``, the res vector, ``action_points == ap_max``,
  ``movement_points == mp_max`` -- with tolerance 0 (exact equality after
  float conversion). Satisfying different fields from different grades
  does not count.
* ``spawn_hp`` (old-format payloads, whose profile publishes no maxima):
  the first-seen hp of the actor. It is only a necessary condition --
  the matching grade must satisfy ``life_points >= spawn_hp`` (a
  monster's max hp is at least the hp it was first seen at) -- and it
  applies only when ``max_hp`` is absent (absent after parsing, so a
  non-numeric ``max_hp`` value does not block it). When ``max_hp`` is
  present it wins as before (exact equality, tolerance 0) and
  ``spawn_hp`` is ignored entirely, however contradictory. A malformed
  ``spawn_hp`` (absent, ``None``, boolean, or non-numeric) constrains
  nothing. ``spawn_hp`` is a grade field like any other: it must hold
  on the same grade as every other present field.
* Malformed ``res`` constrains nothing, per element slot: a ``None``
  element, a non-numeric element, or a boolean element is an
  unconstrained slot while the remaining numeric slots of a length-5
  vector still constrain; a sequence ``res`` whose length is not 5
  (including ``[]``), a string/bytes/scalar ``res``, and an absent
  ``res`` are wholly unconstrained. A dict ``res`` constrains only the
  element slots it names with numeric values. Junk resists therefore
  never crash ``resolve`` and never empty the candidate set by
  themselves.
* Spell subset: the observed cast spell ids must be a subset of the
  monster's allowed kit, the union of its ``monsters.jsonl`` ``spell_ids``
  and its ``enemy_kits_empirical.json`` keys. An empty cast set constrains
  nothing (subset of everything).
* Damage profile (optional, caller-priced): a cast dict may also carry
  the life-points that cast actually took off its target -- ``damage``
  (aliases ``dealt``/``observed_damage``/``loss``/``mean``, the shapes
  ``live_data`` publishes per cast and in its aggregated
  ``observed_damage`` slots). Observed damages are grouped by spell id
  and reduced to their median. The profile may carry
  ``expected_damage`` pricing, precomputed by the caller (this module
  stays pure and never prices damage itself) in either shape:
  per candidate, ``{monster_id: {spell_id: expected_post_resist_damage}}``
  (int or string keys), or flat ``{spell_id: expected_post_resist_damage}``
  applying to every candidate equally. A candidate survives only if,
  for every observed spell that has both a damage median and an entry
  in that candidate's expected map, the expected value lies within
  +/-40% of the observed median (``0.6 * median <= expected <= 1.4 *
  median``). The band absorbs dice-roll spread around an expectation,
  critical hits (a crit line runs well above the normal expectation),
  and resist/power pricing slack; the median stops a single crit cast
  from excluding the true monster. Spells missing from a candidate's
  expected map, candidates missing from a per-candidate map,
  non-positive observed/expected values, and malformed values are all
  unconstrained. Non-finite values (``nan``/``inf``/``-inf``, numeric or
  the string forms ``float`` parses) are malformed: an observed damage
  of that shape is skipped like a missing one (falling through to the
  next damage alias) and such an expected entry is dropped, leaving
  that spell unconstrained for that candidate. ``_num`` is the single
  parse point, so the same absent-treatment applies to every numeric
  profile field; legit shipped grade/profile values are all finite, so
  exact grade matching on them is unchanged. If the damage filter
  would remove every candidate, the pre-damage candidate set is
  retained instead (an expected value is a pricing estimate, so a
  systematic pricing error must not erase identity the exact
  observables already established). With no usable
  damage on any cast, or no usable ``expected_damage``, the result is
  byte-identical to the casts+profile result.
* Unknown/missing fields = no constraint. ``resolve`` never raises:
  malformed casts/profile values are skipped or treated as absent, and
  missing/corrupt data files yield the unresolved result
  ``{"monster_id": None, "candidates": [], "margin": 0.0}``.
* No id input: ``monster_id``/``creature_generic_id``/``id`` keys in the
  profile are ignored entirely; identity comes from the observables
  above (plus the optional ``name`` constraint when a caller supplies it).

Result semantics
----------------
* Exactly one candidate -> ``monster_id`` is that id, ``margin == 1.0``.
* Several candidates -> ``monster_id is None``, ``candidates`` is the
  sorted id list, ``margin == 1.0 / len(candidates)``.
* No candidates (contradictory observables, or data files missing) ->
  ``monster_id is None``, ``candidates == []``, ``margin == 0.0``.
* No observables at all (empty casts, empty profile) -> every monster in
  the table is a candidate: unresolved, ``margin == 1/len(table)``.

``margin`` is exactly that inverse candidate count, nothing probabilistic:
it says how many ids remain indistinguishable, not a confidence.

Accuracy limits: monsters sharing a grade tuple and a kit (collision
groups -- same level/HP/AP/MP/resists, overlapping spells) can never be
separated by these observables, however long the fight runs; a single
early cast likewise excludes only monsters whose kit lacks that spell.
The empirical kit covers 2414 of the 2592 monsters, so the remainder rely
on the static ``spell_ids`` alone and exclude less. The one lever left
for equal-HP collision groups (e.g. the Piwi group, where ``spawn_hp``
cannot narrow) is the caller-priced damage profile above: it separates
candidates only when their priced damage for the same observed spell
actually diverges by more than the +/-40% band.

Data is loaded lazily on first use and cached at module level. Paths are
resolved relative to this file (``dofus-network/data/game_graph/``), so
the working directory does not matter. Pure stdlib.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["resolve", "clear_cache", "RES_ORDER", "MONSTERS_PATH", "EMPIRICAL_PATH"]

#: Element order of the profile ``res`` vector: [neutral, earth, fire, water, air].
RES_ORDER: Tuple[str, ...] = ("neutral", "earth", "fire", "water", "air")
_RES_INDEX = {name: idx for idx, name in enumerate(RES_ORDER)}
_GRADE_RES_KEYS = ("neutral_res", "earth_res", "fire_res", "water_res", "air_res")

_BASE = Path(__file__).resolve().parents[2] / "data" / "game_graph"
MONSTERS_PATH = _BASE / "monsters.jsonl"
EMPIRICAL_PATH = _BASE / "enemy_kits_empirical.json"

# Prepared index rows: (monster_id, name_lower, is_boss, is_mini_boss,
# allowed_spells, grades) where each grade is
# (level, life_points, ap, mp, res_tuple, pa_dodge, pm_dodge, wisdom).
_IndexRow = Tuple[int, str, bool, bool, frozenset, Tuple[tuple, ...]]
_INDEX: Optional[List[_IndexRow]] = None


def clear_cache() -> None:
    """Drop the lazily loaded index; the next ``resolve`` reloads the tables."""
    global _INDEX
    _INDEX = None


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    # Non-finite parses (nan/inf/-inf, including the string forms) are
    # malformed, i.e. absent -- never a constraining value. Every _num
    # caller gets this: damage entries vanish (unconstrained) instead of
    # failing the band, _int stops raising on nan/inf ids, and a
    # non-finite profile field imposes no grade constraint. Legit
    # shipped grade/profile values are finite, so exact grade matching
    # on them is unchanged.
    if not math.isfinite(number):
        return None
    return number


def _int(value: Any) -> Optional[int]:
    num = _num(value)
    return None if num is None else int(num)


def _bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    return None


def _load_empirical() -> Dict[int, frozenset]:
    try:
        raw = json.loads(Path(EMPIRICAL_PATH).read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[int, set] = {}
    if not isinstance(raw, dict):
        return {}
    for key, kit in raw.items():
        mid = _int(key)
        if mid is None or not isinstance(kit, dict):
            continue
        spells = {sid for sid in (_int(k) for k in kit) if sid is not None}
        if spells:
            out[mid] = spells
    return {mid: frozenset(spells) for mid, spells in out.items()}


def _load_index() -> List[_IndexRow]:
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    _INDEX = []
    try:
        text = Path(MONSTERS_PATH).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return _INDEX
    empirical = _load_empirical()
    rows: List[_IndexRow] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except ValueError:
            continue
        if not isinstance(raw, dict):
            continue
        mid = _int(raw.get("monster_id"))
        if mid is None:
            continue
        allowed = {sid for sid in (_int(s) for s in raw.get("spell_ids") or [])
                   if sid is not None}
        allowed |= set(empirical.get(mid, ()))
        grades: List[tuple] = []
        for grade in raw.get("grades") or []:
            if not isinstance(grade, dict):
                continue
            res = tuple(_num(grade.get(key)) for key in _GRADE_RES_KEYS)
            grades.append((
                _num(grade.get("level")),
                _num(grade.get("life_points")),
                _num(grade.get("action_points")),
                _num(grade.get("movement_points")),
                res,
                _int(grade.get("pa_dodge")),
                _int(grade.get("pm_dodge")),
                _num(grade.get("wisdom")),
            ))
        rows.append((
            mid,
            str(raw.get("name_id") or "").strip().lower(),
            bool(raw.get("is_boss")),
            bool(raw.get("is_mini_boss")),
            frozenset(allowed),
            tuple(grades),
        ))
    rows.sort(key=lambda row: row[0])
    _INDEX = rows
    return _INDEX


def _item_spell_id(item: Any) -> Optional[int]:
    if isinstance(item, dict):
        for key in ("spell_id", "spellId", "spell", "id"):
            if key in item:
                return _int(item.get(key))
    elif isinstance(item, bool):
        return None
    elif isinstance(item, (int, float)):
        return _int(item)
    else:
        for attr in ("spell_id", "spellId", "spell", "id"):
            if hasattr(item, attr):
                return _int(getattr(item, attr))
    return None


def _cast_items(casts: Any) -> List[Any]:
    if casts is None:
        return []
    if isinstance(casts, (dict, int, float)) and not isinstance(casts, bool):
        return [casts]
    if isinstance(casts, (str, bytes)):
        return []
    try:
        return list(casts)
    except TypeError:
        return []


def _cast_spell_ids(casts: Any) -> frozenset:
    out = set()
    try:
        for item in _cast_items(casts):
            sid = _item_spell_id(item)
            if sid is not None:
                out.add(sid)
    except TypeError:
        return frozenset(out)
    return frozenset(out)


#: Cast keys carrying observed damage, in precedence order: the contract
#: key ``damage``, then the shapes ``live_data`` actually publishes --
#: per-cast ``dealt`` (``_fight_actions`` rows), a numeric
#: ``observed_damage`` on a cast, a raw ``loss``, and the per-hit
#: ``mean`` of an aggregated ``observed_damage`` slot passed through as
#: a cast. Non-numeric/None values fall through to the next alias.
_DAMAGE_KEYS = ("damage", "dealt", "observed_damage", "loss", "mean")

#: Relative half-band around the observed damage median for the
#: caller-priced ``expected_damage`` comparison: expected must lie in
#: ``[median * (1 - band), median * (1 + band)]``. +/-40% absorbs dice
#: spread and a critical line running above the normal expectation,
#: while still separating candidates priced more than ~2.3x apart.
_DAMAGE_BAND_REL = 0.40


def _item_damage(item: Any) -> Optional[float]:
    try:
        if isinstance(item, dict):
            for key in _DAMAGE_KEYS:
                if key in item:
                    value = _num(item.get(key))
                    if value is not None:
                        return value
        elif isinstance(item, bool) or isinstance(item, (int, float)):
            return None
        else:
            for attr in _DAMAGE_KEYS:
                if hasattr(item, attr):
                    value = _num(getattr(item, attr))
                    if value is not None:
                        return value
    except Exception:  # noqa: BLE001 - junk damage constrains nothing
        return None
    return None


def _observed_damage_medians(casts: Any) -> Dict[int, float]:
    """Per-spell median of positive observed cast damages.

    Non-positive damages carry no constraint: ``live_data`` only
    attributes positive ``dealt`` values (a shielded/zero hit publishes
    no attribution), so a 0 here is absence of evidence, not a roll.
    """
    grouped: Dict[int, List[float]] = {}
    try:
        for item in _cast_items(casts):
            sid = _item_spell_id(item)
            damage = _item_damage(item)
            if sid is not None and damage is not None and damage > 0:
                grouped.setdefault(sid, []).append(damage)
    except TypeError:
        pass
    return {sid: float(median(values))
            for sid, values in grouped.items() if values}


def _expected_maps(profile: Any) -> Tuple[Optional[Dict[int, float]],
                                          Dict[int, Dict[int, float]]]:
    """Split ``profile["expected_damage"]`` into (flat, per-candidate).

    Per-candidate shape ``{monster_id: {spell_id: damage}}`` (any dict
    value selects it; non-dict entries are skipped). Otherwise a flat
    ``{spell_id: damage}`` map applying to every candidate. Anything
    else -- absent, non-dict, all-junk -- is no constraint.
    """
    raw = _field(profile, "expected_damage")
    if not isinstance(raw, dict) or not raw:
        return None, {}
    if any(isinstance(value, dict) for value in raw.values()):
        per: Dict[int, Dict[int, float]] = {}
        for monster_key, inner in raw.items():
            mid = _int(monster_key)
            if mid is None or not isinstance(inner, dict):
                continue
            spells: Dict[int, float] = {}
            for spell_key, value in inner.items():
                sid = _int(spell_key)
                number = _num(value)
                if sid is not None and number is not None:
                    spells[sid] = number
            per[mid] = spells
        return None, per
    flat: Dict[int, float] = {}
    for spell_key, value in raw.items():
        sid = _int(spell_key)
        number = _num(value)
        if sid is not None and number is not None:
            flat[sid] = number
    return (flat or None), {}


def _damage_filter(candidates: List[int], medians: Dict[int, float],
                   flat: Optional[Dict[int, float]],
                   per_candidate: Dict[int, Dict[int, float]]) -> List[int]:
    """Keep candidates whose expected damage fits every observed median.

    Fail-open on an empty result: if no candidate is within the band,
    return the pre-damage set unchanged (see module docstring).
    """
    if not medians or (flat is None and not per_candidate):
        return candidates
    kept: List[int] = []
    for mid in candidates:
        expected = per_candidate.get(mid) if per_candidate else flat
        if not expected:
            kept.append(mid)
            continue
        for sid, observed_median in medians.items():
            if sid not in expected:
                continue
            value = expected[sid]
            if value is None or value <= 0:
                continue
            if not (observed_median * (1.0 - _DAMAGE_BAND_REL)
                    <= value
                    <= observed_median * (1.0 + _DAMAGE_BAND_REL)):
                break
        else:
            kept.append(mid)
    return kept or candidates


def _field(profile: Any, *names: str) -> Any:
    for name in names:
        if isinstance(profile, dict):
            if name in profile and profile.get(name) is not None:
                return profile.get(name)
        elif profile is not None and hasattr(profile, name):
            value = getattr(profile, name)
            if value is not None:
                return value
    return None


def _res_vector(profile: Any) -> Tuple[Optional[float], ...]:
    """Profile resists as a [neutral, earth, fire, water, air] tuple of
    Optional[float]; a ``None`` element imposes no constraint.

    Per element slot: a ``None``/boolean/non-numeric element of a
    length-5 sequence (or of a dict ``res``) leaves only that slot
    unconstrained. A sequence whose length is not 5, a string/bytes/
    scalar, and any object that raises while being read are wholly
    unconstrained -- junk resists must never crash the resolver or
    empty the candidate set on their own.
    """
    vec: List[Optional[float]] = [None] * 5
    try:
        raw = _field(profile, "res", "resist_percent", "resists", "resist")
        if isinstance(raw, dict):
            for key, value in raw.items():
                name = str(key).strip().lower()
                for suffix in ("_percent", "_res", "_resistance"):
                    if name.endswith(suffix):
                        name = name[: -len(suffix)]
                        break
                idx = _RES_INDEX.get(name)
                if idx is not None:
                    vec[idx] = _num(value)
        elif isinstance(raw, Sequence) and not isinstance(
                raw, (str, bytes, bytearray)):
            if len(raw) != 5:
                return tuple(vec)
            for idx, value in enumerate(raw):
                vec[idx] = _num(value)
    except Exception:  # noqa: BLE001 - junk resists constrain nothing
        return (None,) * 5
    return tuple(vec)


def _grade_matches(grade: tuple, want: Dict[str, Any]) -> bool:
    level, life, ap, mp, res, pa_dodge, pm_dodge, wisdom = grade
    if want["max_hp"] is not None:
        if life != want["max_hp"]:
            return False
    elif want["spawn_hp"] is not None:
        # Old-format payloads publish no max_hp: first-seen hp is only a
        # necessary condition on the grade (max_hp >= first-seen hp).
        if life is None or life < want["spawn_hp"]:
            return False
    if want["level"] is not None and level != want["level"]:
        return False
    if want["ap_max"] is not None and ap != want["ap_max"]:
        return False
    if want["mp_max"] is not None and mp != want["mp_max"]:
        return False
    if want["ap_dodge"] is not None and pa_dodge != want["ap_dodge"]:
        return False
    if want["mp_dodge"] is not None and pm_dodge != want["mp_dodge"]:
        return False
    if want["wisdom"] is not None and wisdom != want["wisdom"]:
        return False
    for idx, value in enumerate(want["res"]):
        if value is not None and res[idx] != value:
            return False
    return True


def resolve(casts: Any, profile: Any) -> Dict[str, Any]:
    """Resolve one enemy actor's monster id from its casts + profile.

    See the module docstring for the fixed contract, the ``res`` order,
    the ``margin`` definition, and the filtering rules. Never raises.
    """
    try:
        return _resolve(casts, profile)
    except Exception:
        return {"monster_id": None, "candidates": [], "margin": 0.0}


def _resolve(casts: Any, profile: Any) -> Dict[str, Any]:
    # Materialize once at entry: _cast_spell_ids below and the damage
    # grouping later both consume casts, and a one-shot iterator would
    # be exhausted by the first pass. _cast_items also normalizes the
    # single-cast dict/int and junk shapes to a plain list.
    casts = _cast_items(casts)
    index = _load_index()
    if not index:
        return {"monster_id": None, "candidates": [], "margin": 0.0}

    observed = _cast_spell_ids(casts)
    want: Dict[str, Any] = {
        "max_hp": _num(_field(profile, "max_hp", "life_points")),
        "spawn_hp": _num(_field(profile, "spawn_hp")),
        "level": _num(_field(profile, "level")),
        "ap_max": _num(_field(profile, "ap_max", "max_ap", "action_points")),
        "mp_max": _num(_field(profile, "mp_max", "max_mp", "movement_points")),
        "ap_dodge": _int(_field(profile, "ap_dodge", "pa_dodge")),
        "mp_dodge": _int(_field(profile, "mp_dodge", "pm_dodge")),
        "wisdom": _num(_field(profile, "wisdom")),
        "res": _res_vector(profile),
    }
    has_grade_constraint = any(
        want[key] is not None
        for key in ("max_hp", "spawn_hp", "level", "ap_max", "mp_max",
                    "ap_dodge", "mp_dodge", "wisdom")
    ) or any(value is not None for value in want["res"])
    is_boss = _bool(_field(profile, "is_boss", "boss"))
    is_mini_boss = _bool(_field(profile, "is_mini_boss", "mini_boss"))
    name_raw = _field(profile, "name", "name_id", "monster_name")
    want_name = str(name_raw).strip().lower() if name_raw else ""

    candidates: List[int] = []
    for mid, name, boss, mini_boss, allowed, grades in index:
        if is_boss is not None and boss != is_boss:
            continue
        if is_mini_boss is not None and mini_boss != is_mini_boss:
            continue
        if want_name and name != want_name:
            continue
        if observed and not observed <= allowed:
            continue
        if has_grade_constraint and not any(
                _grade_matches(grade, want) for grade in grades):
            continue
        candidates.append(mid)

    candidates.sort()
    # Damage-profile disambiguation (optional): narrows the survivors
    # of the exact filters above when both observed cast damage and
    # caller-priced expected damage are present; a no-op otherwise.
    flat_expected, per_candidate_expected = _expected_maps(profile)
    candidates = _damage_filter(
        candidates, _observed_damage_medians(casts),
        flat_expected, per_candidate_expected)
    candidates.sort()
    margin = (1.0 / len(candidates)) if candidates else 0.0
    return {
        "monster_id": candidates[0] if len(candidates) == 1 else None,
        "candidates": candidates,
        "margin": margin,
    }
