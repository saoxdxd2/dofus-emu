"""Quest knowledge from the client's own static tables, without the 44 MB store.

`knowledge.store.CanonicalStore` is the preferred source: it is built from a
downloaded catalogue and carries entities, achievements and names in five
languages. It is also a build artifact that a live install may not have. When it
was missing, `agent.knowledge_context.enrich_observation` returned early and the
planner saw no `knowledge` block at all -- not a miss, an absence.

This module reads `data/knowledge/static_alias_index.json`, a compact index built
by `tools/build_static_alias_index.py` from the tables the client itself ships
(`recon/static/quest.db`) plus the DofusDB cache (`data/cache/quests_full.json`,
`items_full.json`, `npcs_full.json`, `monsters_full.json`). It deliberately exposes
the same four methods `knowledge_context` calls on the store, so the caller does
not branch:

    resolve_objective(objective_id, lang) -> dict | None
    quest(quest_id)                       -> dict | None
    name(kind, entity_id, lang)           -> str | None
    resolve_text(text, lang)              -> {"text", "entities", "unresolved"}

The index is static: it never learns from a run and never overrides an observed
row. `client_index.json` stays the highest-trust source in `knowledge_context`,
because it is what the running client actually displayed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

# The placeholder contract is shared with the store on purpose: a caller that
# handles `{monster,182}` from one source must handle it identically from the
# other. Importing the two constants is cheaper than keeping a second copy in
# sync, and a divergence here would be a silent behaviour change.
from knowledge.store import _KIND_ALIASES, _PLACEHOLDER

SCHEMA = 1
OBJECTIVE_COLUMNS = (
    "quest_id", "step_index", "objective_index", "type_id", "map_id",
    "coords", "params", "text_fr", "text_en",
)


class StaticAliasIndex:
    """Read-only view of `static_alias_index.json` in the store's shapes."""

    def __init__(self, path: Path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("static alias index is not an object")
        schema = payload.get("schema")
        if schema != SCHEMA:
            raise ValueError(
                "static alias index schema %r is not %d; rebuild it with "
                "tools/build_static_alias_index.py" % (schema, SCHEMA)
            )
        self.path = Path(path)
        for key in ("quests", "objectives", "entities"):
            if not isinstance(payload.get(key), dict):
                raise ValueError("static alias index %s must be an object" % key)
        manifest = payload.get("manifest")
        if manifest is None:
            manifest = {}
        if not isinstance(manifest, dict):
            raise ValueError("static alias index manifest must be an object")
        self._quests: Dict[str, Dict[str, Any]] = payload["quests"]
        columns = payload.get("objective_columns")
        if columns != list(OBJECTIVE_COLUMNS):
            raise ValueError("static alias index objective_columns do not match schema 1")
        self._columns = list(OBJECTIVE_COLUMNS)
        self._objectives: Dict[str, Dict[str, Any]] = {}
        for key, row in payload["objectives"].items():
            if isinstance(row, list):
                if len(row) != len(self._columns):
                    continue
                # Packed by the builder: eight fixed columns, `text_fr`/`text_en`
                # as bare strings. Decoded here so every caller keeps seeing the
                # store's dict shape.
                decoded = dict(zip(self._columns, row))
                texts = {}
                for lang in ("fr", "en"):
                    value = decoded.pop("text_" + lang, None)
                    if isinstance(value, str) and value:
                        texts[lang] = value
                decoded["text"] = texts
                self._objectives[key] = decoded
            elif isinstance(row, dict):
                clean = dict(row)
                texts = row.get("text")
                clean["text"] = ({lang: value for lang, value in texts.items()
                                   if lang in ("fr", "en") and isinstance(value, str)}
                                  if isinstance(texts, dict) else {})
                self._objectives[key] = clean
        self._entities: Dict[str, Dict[str, str]] = {
            key: {lang: value for lang, value in row.items()
                  if lang in ("fr", "en") and isinstance(value, str)}
            for key, row in payload["entities"].items() if isinstance(row, dict)
        }
        self.manifest: Dict[str, Any] = manifest

    # -- names ---------------------------------------------------------------

    def name(self, kind: str, entity_id: int, lang: str = "fr") -> Optional[str]:
        kind = _KIND_ALIASES.get(kind.lower(), kind.lower())
        if not isinstance(self._entities, dict):
            return None
        row = self._entities.get("%s:%d" % (kind, int(entity_id)))
        if not isinstance(row, dict):
            return None
        for candidate in (lang, "fr", "en"):
            value = row.get(candidate)
            if value:
                return str(value)
        return None

    def resolve_text(self, text: Optional[str], lang: str = "fr") -> Dict[str, Any]:
        """Replace `{kind,id}` with the indexed name, leaving unknowns in place.

        Same contract as `CanonicalStore.resolve_text`: an unresolved placeholder
        is never deleted, because an empty string would hide that the knowledge is
        missing.
        """
        if not text:
            return {"text": text, "entities": [], "unresolved": []}

        entities: list[Dict[str, Any]] = []
        unresolved: list[Dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()

        def replace(match: "re.Match[str]") -> str:
            raw_kind = match.group(1).lower()
            kind = _KIND_ALIASES.get(raw_kind, raw_kind)
            entity_id = int(match.group(2))
            found = self.name(kind, entity_id, lang)
            if not found:
                unresolved.append(
                    {"kind": raw_kind, "id": entity_id, "placeholder": match.group(0)}
                )
                return match.group(0)
            if (kind, entity_id) not in seen:
                seen.add((kind, entity_id))
                entities.append({"kind": kind, "id": entity_id, "name": found})
            return found

        return {
            "text": _PLACEHOLDER.sub(replace, text),
            "entities": entities,
            "unresolved": unresolved,
        }

    # -- rows ----------------------------------------------------------------

    def objective(self, objective_id: int) -> Optional[Dict[str, Any]]:
        row = self._objectives.get(str(int(objective_id)))
        if not isinstance(row, dict):
            return None
        return {
            "objective_id": int(objective_id),
            "quest_id": row.get("quest_id"),
            "step_index": row.get("step_index"),
            "objective_index": row.get("objective_index"),
            "type_id": row.get("type_id"),
            "texts": row.get("text") if isinstance(row.get("text"), dict) else {},
            "map_id": row.get("map_id"),
            "coords": row.get("coords"),
            "params": row.get("params"),
            "source": "static",
        }

    def resolve_objective(self, objective_id: int, lang: str = "fr"
                          ) -> Optional[Dict[str, Any]]:
        obj = self.objective(objective_id)
        if obj is None:
            return None
        raw = obj["texts"].get(lang) or obj["texts"].get("fr")
        resolved = self.resolve_text(raw, lang)
        return {
            **obj,
            "text": resolved["text"],
            "raw_text": raw,
            "entities": resolved["entities"],
            "unresolved": resolved["unresolved"],
            "language": lang,
        }

    def quest(self, quest_id: int) -> Optional[Dict[str, Any]]:
        row = self._quests.get(str(int(quest_id)))
        if not isinstance(row, dict):
            return None
        # The file stores a step's `name`/`description`; `CanonicalStore.quest`
        # publishes `names`/`descriptions`. Mapping here keeps the on-disk shape
        # small without making the caller know which source it is reading.
        steps = []
        raw_steps = row.get("steps")
        for step in raw_steps if isinstance(raw_steps, list) else []:
            if not isinstance(step, dict):
                continue
            names = step.get("name")
            descriptions = step.get("description")
            steps.append({
                "step_index": step.get("step_index"),
                "step_id": step.get("step_id"),
                "names": names if isinstance(names, dict) else {},
                "descriptions": descriptions if isinstance(descriptions, dict) else {},
                "optimal_level": step.get("optimal_level"),
                "objective_ids": (step.get("objective_ids")
                                  if isinstance(step.get("objective_ids"), list) else []),
            })
        names = row.get("name")
        return {
            "quest_id": int(quest_id),
            "names": names if isinstance(names, dict) else {},
            "level_min": row.get("level_min"),
            "level_max": row.get("level_max"),
            "category_id": row.get("category_id"),
            "is_dungeon": bool(row.get("is_dungeon")),
            "is_event": bool(row.get("is_event")),
            "is_party": bool(row.get("is_party")),
            "start": row.get("start"),
            "source": "static",
            "steps": steps,
        }

    # -- diagnostics ---------------------------------------------------------

    def counts(self) -> Dict[str, int]:
        return {
            "quests": len(self._quests),
            "objectives": len(self._objectives),
            "entities": len(self._entities),
        }
