"""Which trained checkpoint this character should fight with.

The ladder trains one specialist per breed, but the live policy loaded a single
generalist for every account. Routing is per *instance*: two characters on the
same brain can be different classes, and one character can change class between
fights, so the class is resolved from the live payload on every request rather
than once at startup.

Identity is inferred from the spell kit, not from a new client field. A fight
poll carries `spells` (id, name, ...) and no breed id, while
`data/game_graph/breeds.jsonl` lists the 22 class spells of each of the 16
breeds. Intersecting the two identifies the class without touching the client;
an explicit `breed`/`breed_id`/`class` key still wins when a future payload
carries one, because a declared identity beats an inferred one.

Geometry is a hard gate, not a warning: a checkpoint whose observation width
differs from the table set the live binding emits would score a *different*
observation, so it is refused and the generalist keeps the turn. The gate is
conditioned on the checkpoint's declared width (`observation_width`): a
49-wide checkpoint serves over the legacy 7 tables, and a widened checkpoint
(69 mech, 67 boss, 61 summon, 87 boss+mech, ...) serves over exactly the
table/spec set its layout names (`admit_checkpoint` below; `plan_value`
allocates that set). A checkpoint whose declared width matches no layout, or
whose emitted set disagrees with it, is still refused and logged.

Admission also carries an action-layout check, orthogonal to observation
width: a checkpoint whose params carry the dest-cell head (`dest` entry,
`model.DEST_CELLS` logits) is admitted only when the serving side declares
dest capacity (`action_layout="dest_cell"`, default `"legacy"`). Serving a
dest head over a legacy binding would silently drop its dest choice, so it
is refused with an `action_layout_mismatch` detail instead. A legacy
checkpoint under a dest-capable serving layout is admitted -- capacity is a
superset, and `forward` only emits dest logits for heads that exist.
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = REPO_ROOT / "models"
BREEDS_PATH = REPO_ROOT / "data" / "game_graph" / "breeds.jsonl"

# breed id -> the slug the ladder used for the corpus, the report and the checkpoint.
BREED_SLUGS: Dict[int, str] = {
    1: "feca", 2: "osamodas", 3: "enutrof", 4: "sram", 5: "xelor", 6: "ecaflip",
    7: "eniripsa", 8: "iop", 9: "cra", 10: "sadida", 11: "sacrier", 12: "pandawa",
    13: "rogue", 14: "masqueraider", 15: "foggernaut", 21: "bellaphone",
}
SLUG_BREEDS: Dict[str, int] = {slug: breed for breed, slug in BREED_SLUGS.items()}

_EXPLICIT_KEYS = ("breed_id", "breed", "class_id", "class_name", "class")
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def breed_kits() -> Dict[str, frozenset]:
    """class slug -> the class's own spell ids, from the game's breed table."""
    kits: Dict[str, frozenset] = {}
    if not BREEDS_PATH.exists():
        return kits
    for line in BREEDS_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        slug = BREED_SLUGS.get(int(row.get("id") or 0))
        if slug:
            kits[slug] = frozenset(int(s) for s in (row.get("spells") or []))
    return kits


def explicit_breed(payload: Dict[str, Any]) -> Optional[int]:
    for key in _EXPLICIT_KEYS:
        value = payload.get(key)
        if isinstance(value, dict):
            value = value.get("id") or value.get("breed_id")
        if value in (None, ""):
            continue
        if isinstance(value, str) and not value.isdigit():
            slug = value.strip().lower()
            if slug in SLUG_BREEDS:
                return SLUG_BREEDS[slug]
            continue
        try:
            breed = int(value)
        except (TypeError, ValueError):
            continue
        if breed in BREED_SLUGS:
            return breed
    return None


def spell_ids_of(payload: Dict[str, Any]) -> Tuple[int, ...]:
    ids = []
    for spell in payload.get("spells") or []:
        if isinstance(spell, dict) and spell.get("id") is not None:
            try:
                ids.append(int(spell["id"]))
            except (TypeError, ValueError):
                continue
    return tuple(ids)


def detect_class(payload: Dict[str, Any], min_overlap: int = 2
                 ) -> Tuple[Optional[str], Dict[str, Any]]:
    """Best class for this payload, plus the evidence behind the choice.

    Returns `(None, detail)` when the kit does not identify a class; the caller
    then keeps whatever model it already had rather than guessing.
    """
    breed = explicit_breed(payload)
    if breed is not None:
        return BREED_SLUGS[breed], {"source": "explicit", "breed_id": breed}
    ids = set(spell_ids_of(payload))
    if not ids:
        return None, {"source": "none", "reason": "no_spell_ids"}
    scores = sorted(((len(ids & kit), slug) for slug, kit in breed_kits().items()),
                    reverse=True)
    if not scores:
        return None, {"source": "none", "reason": "no_breed_table"}
    best, slug = scores[0]
    runner_up = scores[1][0] if len(scores) > 1 else 0
    detail = {"source": "kit", "overlap": best, "runner_up": runner_up,
              "kit_size": len(ids), "breed_id": SLUG_BREEDS.get(slug)}
    if best < min_overlap:
        detail["reason"] = "weak_overlap"
        return None, detail
    if best == runner_up:
        detail["reason"] = "ambiguous"
        return None, detail
    return slug, detail


def enabled() -> bool:
    return os.environ.get("DOFUS_CLASS_MODELS", "on").strip().lower() not in (
        "0", "off", "false", "no")


POLICY_PATH = MODELS_DIR / "class_model_policy.json"


@lru_cache(maxsize=1)
def serving_policy() -> Dict[str, Any]:
    """The measured per-class serve/veto table, written by `tools/build_class_model_policy.py`."""
    if not POLICY_PATH.exists():
        return {}
    try:
        return json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def serving_decision(slug: str) -> Tuple[str, Dict[str, Any]]:
    """`specialist` or `generalist` for a class, with the evidence behind it.

    A class with no measurement is served by its specialist when the file exists:
    routing is the requested behaviour, and the veto exists for *measured*
    regressions, not for suspicion. The veto is what stops a cra or enutrof turn
    from being played by a checkpoint that loses 15-21 points of win rate.
    """
    row = (serving_policy().get("classes") or {}).get(slug) or {}
    serve = row.get("serve") or "specialist"
    return serve, row


def checkpoint_for(slug: Optional[str], models_dir: Path = MODELS_DIR) -> Optional[Path]:
    """The specialist file for a class, or None when it is not on disk."""
    if not slug:
        return None
    path = Path(models_dir) / f"encounter_policy_{slug}.pkl"
    return path if path.exists() else None


def observation_width(params: Dict[str, Any]) -> Tuple[int, int]:
    """(per-actor features, globals) the checkpoint was trained against."""
    enc1 = params["enc1"][0]
    glob = params["glob"][0]
    return int(enc1.shape[0]), int(glob.shape[0])


# -- action-layout gate ------------------------------------------------------
# The serving side declares what action heads it can consume; the checkpoint
# side declares what it trained. Param-tree presence is the checkpoint's
# declaration (`dest`/`dest_cell` entry, as in `model.dest_head` / the
# checkpoint loader), kept as a bare key test here so this module stays
# importable without the model stack. `"legacy"` is the default everywhere:
# no declaration, no dest head, no behaviour change.

ACTION_LAYOUT_LEGACY = "legacy"
ACTION_LAYOUT_DEST = "dest_cell"
_DEST_ACTION_ALIASES = frozenset(
    ("dest", "dest_cell", "destcell", "dest-cell", "dest_head", "dest-head"))


def _normalize_action_layout(value: Any) -> Optional[str]:
    """Canonical serving action layout for a declaration, else None (unknown).

    Accepts the canonical strings, dest aliases, bools (`True` = dest
    capacity), and layout dicts (`{"dest_cell": True}`); None/False/legacy
    spellings all read as the legacy default.
    """
    if value is None or value is False:
        return ACTION_LAYOUT_LEGACY
    if value is True:
        return ACTION_LAYOUT_DEST
    if isinstance(value, dict):
        for key in ("dest_cell", "dest", "dest_capacity", "has_dest"):
            if key in value:
                return ACTION_LAYOUT_DEST if value[key] else ACTION_LAYOUT_LEGACY
        return ACTION_LAYOUT_LEGACY
    text = str(value).strip().lower()
    if text in _DEST_ACTION_ALIASES:
        return ACTION_LAYOUT_DEST
    if text in ("legacy", "none", "off", ""):
        return ACTION_LAYOUT_LEGACY
    return None


def checkpoint_action_layout(params: Any) -> str:
    """The action layout a checkpoint's params declare (presence = flag)."""
    if isinstance(params, dict) and ("dest" in params or "dest_cell" in params):
        return ACTION_LAYOUT_DEST
    return ACTION_LAYOUT_LEGACY


# Discoverable alias: the layout *of* these params, read the other way round.
action_layout_for_params = checkpoint_action_layout


# -- width gate -------------------------------------------------------------
# Layout arithmetic mirrors `train._layout_dims` / `env.observe`'s presence
# gates (kept local so this module stays importable without the training
# stack; `plan_value` mirrors the same formulas for allocation). A layout is
# `(has_rules, has_mech, has_summons, has_powervec[, has_cell_obs])`; at 4
# spells: legacy 49/9, mech 69/9, boss 67/13, summon 61/13, boss+mech 87/13,
# and every cell_obs variant +5 feat (54/9, 74/9, 72/13, ...; globals
# unchanged). Canonical form: a layout without the cell flag stays the
# legacy 4-tuple, so every pre-S6 layout tuple compares equal unchanged;
# only cell layouts carry the fifth flag.

def _canon_layout(flags) -> Tuple[bool, ...]:
    """Canonical layout tuple for 3-5 flags (trailing cell=False drops)."""
    five = (tuple(bool(v) for v in flags) + (False,) * 5)[:5]
    return five if five[4] else five[:4]


def _all_layouts() -> Tuple[Tuple[bool, ...], ...]:
    return tuple(
        _canon_layout((rules, mech, summons, powervec, cell))
        for cell in (False, True)
        for rules in (False, True) for mech in (False, True)
        for summons in (False, True) for powervec in (False, True))


def layout_dims(layout: Sequence[bool], spells: int = 4) -> Tuple[int, int]:
    """(per-actor features, globals) a layout emits at `spells` spell slots."""
    flags = tuple(bool(v) for v in layout)
    if len(flags) < 3 or len(flags) > 5:
        raise ValueError(f"layout needs 3-5 flags, got {layout!r}")
    rules, mech, summons, powervec, cell = \
        flags + (False,) * (5 - len(flags))
    feat = 13 + (4 if powervec else 0) + (18 if rules else 0) \
        + (5 if cell else 0) \
        + int(spells) * (9 + (5 if mech else 0) + (3 if summons else 0))
    glob = 9 + (4 if summons else 0) + (4 if rules else 0)
    return feat, glob


def layout_for_width(width, spells: int = 4):
    """The unique layout emitting `width`, else None (unknown or ambiguous).

    `width` is a feat count (`69`), a `(feat, glob)` pair (`(69, 9)`), or a
    params dict (its `observation_width` is taken).
    """
    if isinstance(width, dict) and "enc1" in width:
        width = observation_width(width)
    if isinstance(width, (list, tuple)):
        if len(width) != 2:
            return None
        want = (int(width[0]), int(width[1]))
        matches = [lay for lay in _all_layouts()
                   if layout_dims(lay, spells) == want]
    else:
        try:
            feat = int(width)
        except (TypeError, ValueError):
            return None
        matches = [lay for lay in _all_layouts()
                   if layout_dims(lay, spells)[0] == feat]
    return matches[0] if len(matches) == 1 else None


def _key_set(keys) -> frozenset:
    if keys is None:
        return frozenset()
    if isinstance(keys, dict):
        return frozenset(keys.keys())
    return frozenset(keys)


def emitted_layout(table_keys, spec_keys=(), power_ndim: int = 2
                   ) -> Tuple[bool, ...]:
    """Layout implied by an emitted table/spec set, `env.observe`-style.

    Presence gates exactly as the environment applies them: rules iff
    `rule_kind` is in the spec, mech iff every `MECH_TABLES` column is
    emitted, summons iff every `SUMMON_TABLES` column is, powervec iff the
    spec `power` array is 3-D, cell_obs iff the `cell_obs` marker is in
    the spec (never on `cell` alone: grid physics stamps cells without
    widening). Physics-only tables (triggered/state/limit/buff/...) never
    widen the observation, so they do not enter the layout.
    """
    from combat.encounter.env import MECH_TABLES, SUMMON_TABLES
    tables = _key_set(table_keys)
    spec = _key_set(spec_keys)
    return _canon_layout(("rule_kind" in spec,
                          all(key in tables for key in MECH_TABLES),
                          all(key in tables for key in SUMMON_TABLES),
                          int(power_ndim) == 3,
                          "cell_obs" in spec))


def admit_for_width(width, table_keys, spec_keys=(), spells: int = 4,
                    power_ndim: int = 2,
                    action_layout: Any = ACTION_LAYOUT_LEGACY
                    ) -> Tuple[bool, Dict[str, Any]]:
    """`(admitted, detail)` for a declared checkpoint width vs an emitted set.

    Admitted iff the layout implied by the emitted tables/spec emits
    exactly the declared width at `spells` slots. Anything else -- a
    declared width no layout emits, or an emitted set for a different
    layout -- is refused with a `width_mismatch` detail and a log line:
    scoring a different observation than the trained one is the failure
    this gate exists to prevent, widened checkpoints included.

    `action_layout` is the *serving* side's declared action layout
    (default legacy). When `width` is a params dict the checkpoint's own
    layout is read off its param tree; a dest-head checkpoint under a
    serving layout without dest capacity is refused with an
    `action_layout_mismatch` detail (after the width checks, so a width
    refusal keeps its existing reason).
    """
    declared = observation_width(width) if isinstance(width, dict) \
        and "enc1" in width else width
    if isinstance(declared, (list, tuple)):
        declared_dims = (int(declared[0]), int(declared[1]))
    else:
        try:
            declared_dims = layout_dims(layout_for_width(int(declared), spells),
                                        spells)
        except (TypeError, ValueError):
            declared_dims = None
    emitted = emitted_layout(table_keys, spec_keys, power_ndim)
    emitted_dims = layout_dims(emitted, spells)
    serving_layout = _normalize_action_layout(action_layout)
    ckpt_layout = checkpoint_action_layout(width) \
        if isinstance(width, dict) else ACTION_LAYOUT_LEGACY
    detail: Dict[str, Any] = {
        "width": declared_dims, "emitted_width": emitted_dims,
        "emitted_layout": emitted,
        "layout": layout_for_width(declared_dims, spells)
        if declared_dims is not None else None,
        "action_layout": serving_layout
        if serving_layout is not None else str(action_layout),
        "serving_action_layout": serving_layout,
        "checkpoint_action_layout": ckpt_layout,
    }
    if declared_dims is None:
        detail["reason"] = "unknown_width"
    elif declared_dims != emitted_dims:
        detail["reason"] = "width_mismatch"
    elif serving_layout is None:
        detail["reason"] = "unknown_action_layout"
    elif ckpt_layout == ACTION_LAYOUT_DEST \
            and serving_layout != ACTION_LAYOUT_DEST:
        detail["reason"] = "action_layout_mismatch"
    else:
        detail["reason"] = "ok"
        return True, detail
    logger.warning(
        "refusing checkpoint width %s: live binding emits %s (%s), "
        "action layout checkpoint=%s serving=%s -- %s",
        declared_dims, emitted_dims, emitted, ckpt_layout,
        detail["action_layout"], detail["reason"])
    return False, detail


def admit_checkpoint(params: Dict[str, Any], tables, spec=None,
                     spells: int = 4,
                     action_layout: Any = ACTION_LAYOUT_LEGACY
                     ) -> Tuple[bool, Dict[str, Any]]:
    """`(admitted, detail)` for checkpoint `params` over emitted `tables`.

    `tables`/`spec` are the live binding's dicts (or bare key collections).
    This is the registry-side gate `live_policy` consults per specialist:
    the generalist's own width is no longer the only admissible one -- a
    69/87-wide specialist is admitted exactly when the binding emits the
    69/87 table set, and refused (with a log) otherwise.

    `action_layout` declares the serving side's action capacity (default
    legacy): a dest-head checkpoint is admitted only under
    `action_layout="dest_cell"`; see `admit_for_width`.
    """
    spec_keys = _key_set(spec)
    power_ndim = 2
    if isinstance(spec, dict) and "power" in spec:
        power_ndim = int(getattr(spec["power"], "ndim", 2))
    # Pass params, not just their width: the action-layout check reads the
    # checkpoint's declared layout off its param tree.
    return admit_for_width(params, tables, spec_keys,
                           spells=spells, power_ndim=power_ndim,
                           action_layout=action_layout)
