"""Bridge from the mutable KnowledgeStore into the planner's read-only KnowledgeBase.

``agent.knowledge_store.KnowledgeStore`` is the append-only fact log the agent
loop writes to (``knowledge.remember`` in ``agent/executor.py``). The planner
only sees ``planning.kb.KnowledgeBase``, a read-only typed array, so everything
the agent learns at runtime is invisible to planning.

This module layers store facts on top of KB answers as *overlays*: the KB is
never modified, and any overlay wins over the baseline when both exist.

Kinds treated as planner overlays:

    npc_map      key "npc:<id>"   -> learned NPC position / map
    monster_drop key "item:<id>"  -> monster ids observed dropping the item
    item_source  key "item:<id>"  -> where the agent learned the item comes from
    price        key "item:<id>"  -> observed price overriding the KB NPC price
    quest_prereq key "quest:<id>" -> learned quest prerequisites
    route        key "<route>"    -> learned waypoint sequence

Copy-pasteable import:

    from planning.knowledge_bridge import KnowledgeStoreBridge

Example::

    from planning.kb import KnowledgeBase
    from planning.knowledge_bridge import KnowledgeStoreBridge

    kb = KnowledgeBase()
    bridge = KnowledgeStoreBridge(kb, "/path/to/knowledge.jsonl")
    bridge.refresh()
    price = bridge.item_price(44)            # store price overrides KB price
    npc = bridge.npc_position(447)           # npc_map overlay (KB has no NPCs)
    assert bridge.get_fact_overlay("price", "item:44") == price
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Allow `from planning.knowledge_bridge import KnowledgeStoreBridge` whether the
# repo root is already on sys.path or the file is executed directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.knowledge_store import KnowledgeStore  # noqa: E402
from planning.kb import KnowledgeBase  # noqa: E402

logger = logging.getLogger(__name__)

# Store kinds the bridge promotes to planner overlays. Every other kind in the
# store is still kept in memory but never mutates a KB answer.
OVERLAY_KINDS = frozenset(
    {"npc_map", "monster_drop", "item_source", "price", "quest_prereq", "route"}
)

# Tombstones written by KnowledgeStore.forget carry value None; they mean "this
# fact was removed" and must not be applied as an overlay.
_TOMBSTONE_VALUE = None


def _store_key(kind: str, key: str) -> str:
    """The native ``(kind, key)`` lookup key, store-native format."""
    return f"{kind}:{key}"


class KnowledgeStoreBridge:
    """Layers KnowledgeStore facts on top of a read-only KnowledgeBase.

    Parameters
    ----------
    kb:
        The read-only KnowledgeBase to overlay. It is never modified.
    store_path:
        Path to the KnowledgeStore JSONL. Defaults to the store's own default
        (``knowledge.jsonl`` under the shared app-data root).
    """

    def __init__(
        self, kb: KnowledgeBase, store_path: Optional[str | Path] = None
    ) -> None:
        self.kb = kb
        self.store_path = Path(store_path) if store_path is not None else None
        self.store: Optional[KnowledgeStore] = None
        # (kind, key) -> value, for overlay kinds only.
        self.overlays: Dict[Tuple[str, str], Any] = {}
        # kind -> {key -> value}, for prefix scans.
        self._by_kind: Dict[str, Dict[str, Any]] = {}
        self.refresh()

    # -- lifecycle ---------------------------------------------------------

    def refresh(self) -> None:
        """Reload all overlay facts from the KnowledgeStore JSONL.

        Reads every fact of an overlay kind from the store and replaces the
        current overlay map. Safe to call after the agent loop writes new
        facts, so learned corrections reach the planner without a restart.
        """
        self.store = KnowledgeStore(path=self.store_path)
        overlays: Dict[Tuple[str, str], Any] = {}
        by_kind: Dict[str, Dict[str, Any]] = {}
        for kind in OVERLAY_KINDS:
            for fact in self.store.find(kind):
                if fact.value is _TOMBSTONE_VALUE:
                    continue  # forgotten fact: do not resurrect as an overlay
                overlays[(kind, fact.key)] = fact.value
                by_kind.setdefault(kind, {})[fact.key] = fact.value
        self.overlays = overlays
        self._by_kind = by_kind
        logger.info(
            "[knowledge_bridge] loaded %d overlay facts (%d kinds) from %s",
            len(overlays),
            len(by_kind),
            self.store_path or "<default>",
        )

    # -- public query API --------------------------------------------------

    def get_fact_overlay(self, kind: str, key: str) -> Optional[Any]:
        """Return the learned value for ``(kind, key)``, or ``None``.

        Only overlay kinds are held; anything else in the store (or a missing
        key) yields ``None``.
        """
        return self.overlays.get((kind, key))

    def find_overlays(self, kind: str, prefix: str = "") -> Dict[str, Any]:
        """All overlay values for a kind, optionally filtered by key prefix."""
        if kind not in OVERLAY_KINDS:
            return {}
        table = self._by_kind.get(kind, {})
        if not prefix:
            return dict(table)
        return {k: v for k, v in table.items() if k.startswith(prefix)}

    # -- blended KB accessors (overlay wins over baseline) -----------------

    def item_price(self, item_id: int) -> Optional[int]:
        """NPC price for an item; a ``price`` overlay overrides the KB price."""
        overlay = self.get_fact_overlay("price", f"item:{item_id}")
        if overlay is not None:
            try:
                return int(overlay)
            except (TypeError, ValueError):
                return None
        baseline = self.kb.item_level_price(int(item_id))
        return None if baseline is None else int(baseline[1])

    def item_source(self, item_id: int) -> Optional[str]:
        """Learned source of an item (e.g. ``"farm:Bouftou"``), or None."""
        value = self.get_fact_overlay("item_source", f"item:{item_id}")
        return None if value is None else str(value)

    def monster_drops(self, item_id: int) -> List[int]:
        """Monsters observed dropping ``item_id``: KB drops plus overlay adds."""
        item = self.kb.item(int(item_id))
        seen: List[int] = []
        if item is not None:
            seen = [int(m) for m in item.drops]
        overlay = self.get_fact_overlay("monster_drop", f"item:{item_id}")
        if overlay:
            try:
                monsters = [int(m) for m in overlay]
            except (TypeError, ValueError):
                monsters = []
            for monster_id in monsters:
                if monster_id not in seen:
                    seen.append(monster_id)
        return seen

    def npc_position(self, npc_id: int) -> Optional[Any]:
        """Learned NPC position/map; the KB has no NPC table, so this is the
        sole source of npc_map facts."""
        return self.get_fact_overlay("npc_map", f"npc:{int(npc_id)}")

    def quest_prerequisites(self, quest_id: int) -> Optional[Any]:
        """Learned quest prerequisites, or None."""
        return self.get_fact_overlay("quest_prereq", f"quest:{int(quest_id)}")

    def route(self, key: str) -> Optional[Any]:
        """Learned route (waypoint sequence) for ``key``, or None."""
        return self.get_fact_overlay("route", key)

    # -- introspection -----------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        return {
            "overlay_facts": len(self.overlays),
            "kinds": {kind: len(table) for kind, table in self._by_kind.items()},
            "store_path": str(self.store_path),
        }
