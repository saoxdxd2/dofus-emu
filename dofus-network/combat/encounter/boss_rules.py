"""The papycha boss table as env rule columns. Generation side only.

`env.py` owns the vocabulary (`RULE_KINDS`, `TRIGGERS`) and the physics; this
module only translates `data/game_graph/boss_env_rules.json` into the four
per-actor columns a corpus carries. The Kaggle bundle never imports it, so the
training kernel has no data-file dependency beyond the npz itself.

A row marked `supported: false` still yields a board -- the boss's stats and kit
are real and worth training on -- but its rule columns are all zero, which is
exactly the old fight. The `note` says which condition is not simulated, so the
win rate on that boss is never read as "the policy learned the condition".

Two translation decisions live here because the shipped table cannot express
them without renumbering a code other bosses use:

* Kimbo (1045) ships with trigger code 8 (`multi_element`, ">= 2 distinct
  elements"), but its mechanics row (`boss_mechanics_150_160.json`) requires
  the complementary pair -- earth/water or fire/air -- in one opposing turn.
  `columns_for` re-encodes that one row to `element_pair` (11); Hanshi (3924)
  and Kralamoure Géant (423), whose shipped notes really do say ">= 2 distinct
  elements", keep code 8. The glyph/checkerboard half of Kimbo's rule stays
  deferred: per-cell glyphs are a contract non-goal for the distance model.
* The three `supported: false` bosses are zeroed on evidence, not oversight.
  Katamashii (4411) needs a per-monster Résonance/Dissonance gauge driven by
  line/diagonal landing cells (`boss_mechanics_200.json`); Ul'Khan (3647)
  needs Shushboul cells pulled toward him and a Shushboul starting in melee to
  explode; Skeunk (780) is a three-room dungeon progression, not a single-fight
  condition (`boss_mechanics_100_140.json`: "No invulnerability; room mechanics
  gate progress"). No shipped row gives a window/trigger param for any of
  them, and the distance env has no cells or gauges to hang one on, so they
  keep `primitive: none` with the blocker in their `note` until a grid wave.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from combat.encounter.env import RULE_INDEX, TRIGGER_INDEX

# Kimbo: shipped table row carries the legacy `multi_element` code, but the
# mechanics require the complementary earth/water or fire/air pair. See the
# module docstring; the env owns the `element_pair` physics.
_KIMBO_MONSTER_ID = 1045

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RULES_PATH = REPO_ROOT / "data" / "game_graph" / "boss_env_rules.json"

RULE_COLUMNS = ("rule_kind", "rule_p1", "rule_p2", "rule_p3")


@lru_cache(maxsize=1)
def load_rules(path: str = str(RULES_PATH)) -> Tuple[Dict[str, Any], ...]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    for row in rows:
        primitive = row.get("primitive") or "none"
        if primitive not in RULE_INDEX:
            raise ValueError(f"monster {row.get('monster_id')}: primitive {primitive!r} "
                             f"is not in env.RULE_KINDS")
        if not row.get("supported", True) and primitive != "none":
            raise ValueError(f"monster {row.get('monster_id')}: unsupported rows must use "
                             f"primitive 'none' so the fight stays the old fight")
    return tuple(rows)


@lru_cache(maxsize=1)
def by_monster(path: str = str(RULES_PATH)) -> Dict[int, Dict[str, Any]]:
    return {int(row["monster_id"]): row for row in load_rules(path)}


def supported_ids(path: str = str(RULES_PATH)) -> List[int]:
    return [int(r["monster_id"]) for r in load_rules(path)
            if r.get("supported", True) and (r.get("primitive") or "none") != "none"]


def columns_for(monster_ids: Sequence[int], n_actors: int, pad: int = 0,
                path: str = str(RULES_PATH)) -> Dict[str, np.ndarray]:
    """Rule columns for one board's actor slots, padded to `n_actors`.

    `monster_ids` is the board's own id row (0 = player, 0 padding = empty slot);
    anything not in the table gets kind 0, i.e. no rule, bit-identical to before.
    """
    table = by_monster(path)
    kind = np.zeros(n_actors, dtype=np.int32)
    params = {name: np.zeros(n_actors, dtype=np.float32) for name in ("p1", "p2", "p3")}
    for slot, mid in enumerate(monster_ids[:n_actors]):
        row = table.get(int(mid))
        if row is None or not row.get("supported", True):
            continue
        kind[slot] = RULE_INDEX[row.get("primitive") or "none"]
        for name in ("p1", "p2", "p3"):
            params[name][slot] = float(row.get(name) or 0.0)
        if (int(mid) == _KIMBO_MONSTER_ID
                and kind[slot] == RULE_INDEX["invuln_trigger"]
                and params["p1"][slot] == float(TRIGGER_INDEX["multi_element"])):
            params["p1"][slot] = float(TRIGGER_INDEX["element_pair"])
    return {"rule_kind": kind, "rule_p1": params["p1"],
            "rule_p2": params["p2"], "rule_p3": params["p3"]}
