"""Autonomous loop: the agent drives the client instead of answering one order.

Why this module exists
----------------------
Every step until now was request/response. A human said "sell the bread", the
agent answered once, and the recorder wrote one row. That is why the encoder
plateaued: it has seen 2,273 hand-written rows and **zero of its own**. A model
cannot learn a policy from labels a human wrote about a game it never played.

This loop closes that: it observes, chooses, acts, labels the outcome, and
decides whether to continue -- on its own, for minutes or hours.

Market and listing boundaries
-----------------------------
* `hdv.buy` can spend kamas. The rule planner proposes it for a missing delivery
  item when it has a cached listing, and sends that listing's uid, unit price,
  and matching `max_price`. The client page requires a positive price and
  refuses a price above the supplied maximum.
* A sale listing needs an explicit integer price or a client-resolved market
  price rule.
* A successful `hdv.list` is recorded as `listing_open`, never as kamas earned;
  the buyer controls whether and when the listing fills.

The four labels it emits (and why they matter)
----------------------------------------------
Each step gets a verdict, a residual and a drift flag. Those are exactly the
heads the second agent needs, so this loop is also its training-data generator:

    verdict  advanced | noop | failed | blocked   (did the world change?)
    residual  seconds late vs the tool's own estimate, when it has one
    drift     the observation contradicts what the previous step assumed

Usage
-----
    python -m agent.autopilot --goal "list the bread at market price" --steps 12
    python -m agent.autopilot --goals-file goals.txt --minutes 30 --interval 2
    python -m agent.autopilot --goal "..." --dry-run      # choose, never send

Stop it with Ctrl-C, the `--stop-file`, or by touching `AUTOPILOT_STOP` in the
repo root. It calls `safe.stop` on the way out so the client is not left mid-loop.
"""

from __future__ import annotations
import logging
logger = logging.getLogger(__name__)

import argparse

import inspect

import hashlib
import json

import os

import time

import uuid

from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from agent.runtime import AgentRuntime, RulePolicy, ToolCall
from agent.executor import payload_of
from agent.observe import flatten, map_id_of
from agent.awareness import character_key, quest_key, scene_key
from agent.compute_tree import ComputeTree
from agent.scheduler import DeadlineScheduler, TimeManager
from agent.planner_utils import client_quest_ids
from agent.planner import _goal_mode
from agent.thinking import ThinkingLayer
from agent.knowledge_context import enrich_observation, load_default_store
from agent.controller import Controller, Decision
from agent.paths import app_data_root
from agent.verifier import (LISTING_TOOLS, READ_ONLY_TOOLS, Verdict, Verifier, changed_keys,
                            promise_state, split_attribution)
from agent.gate import RuleGate
from agent.file_lock import file_lock
from agent.paths import safe_instance_key
from agent.action_memory import (ActionMemory, context_signature, label_call,
                                call_signature as _mem_sig)
try:  # durable memory is an upgrade, not a dependency: the loop must start without it
    from agent.persistent_memory import DEFAULT_PATH as MEMORY_PATH, PersistentMemory
except Exception:  # noqa: BLE001
    MEMORY_PATH = app_data_root() / "learned_memory.json"
    PersistentMemory = None  # type: ignore[assignment]
from agent.schema import TOOL_SCHEMA, validate_call
from agent.recorder import DEFAULT_ROOT as RECORDER_ROOT, _redact
from agent.features import DELIVER_TYPES
from agent.command_shadow import (DEFAULT_MODEL as COMMAND_SHADOW_MODEL,
                                  load_command_model, shadow_row)
from agent.jsonio import dumps_bytes as _fast_dumps
from planning.machine import CycleDetector
from combat.fight_estimate import FightAdvisor, FightOutcomeLog
from combat.brain_service import ensure_brain

try:
    from storage.append_store import AppendStore
except Exception:  # noqa: BLE001
    AppendStore = None

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG = RECORDER_ROOT / "autopilot.jsonl"
DEFAULT_STOP = REPO_ROOT / "AUTOPILOT_STOP"
SESSION_CLOSE_OFF = ("0", "off", "false", "no")
SESSION_CLOSE_TIMEOUT_S = int(os.environ.get("AUTOPILOT_SESSION_CLOSE_TIMEOUT_S", "300"))


# -- helpers (merged from autopilot_utils) ---------------------------------

def session_close_enabled(environ: Optional[Dict[str, str]] = None,
                          dry_run: bool = False) -> bool:
    """Whether a finished run may hand itself to the close pipeline.

    A dry run never closes a session: it wrote no new rows, and the pipeline
    would rescan the log for nothing. The switch is the same `AUTOPILOT_*`
    family the rest of the loop uses.
    """
    if dry_run:
        return False
    env = environ if environ is not None else os.environ
    return str(env.get("AUTOPILOT_SESSION_CLOSE", "1")).lower() not in (
        "0", "off", "false", "no")


def client_absent(error: Any) -> bool:
    """Whether the host's error says no client window exists at all.

    The words are the host's own (desktop/agentbridge.cs), not a generic
    "absent": an in-game refusal can contain that word while a client is very
    much open, and ending the wait on it would abandon a healthy session.
    """
    text = str(error or "").lower()
    return any(marker in text for marker in ABSENT_CLIENT_MARKERS)


def _work_remains(obs: Any) -> bool:
    """Whether there is still work remaining in the observation."""
    if not isinstance(obs, dict):
        return False
    return bool(obs.get("in_fight") or obs.get("in_dialog") or obs.get("ready_objectives"))


def _obs_map(obs: Any) -> Optional[int]:
    """Extract the map id from an observation."""
    if not isinstance(obs, dict):
        return None
    for value in (
        obs.get("map_id"),
        (obs.get("position") or {}).get("map_id"),
        (obs.get("map") or {}).get("map_id"),
    ):
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _obs_cell(obs: Any) -> Optional[int]:
    """Extract the cell number from an observation."""
    if not isinstance(obs, dict):
        return None
    for value in (
        obs.get("cell"),
        (obs.get("position") or {}).get("cell"),
        (obs.get("map") or {}).get("cell"),
    ):
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _dialog_signature(dialog: Dict[str, Any]) -> Tuple[Any, ...]:
    """The parts of a dialog block that only change when the page does."""
    replies = dialog.get("replies")
    if isinstance(replies, list):
        replies = tuple(
            str(r) if not isinstance(r, dict) else str(r.get("text"))
            for r in replies
        )
    else:
        replies = None
    return (
        bool(dialog.get("open")),
        dialog.get("npc_id"),
        dialog.get("message"),
        dialog.get("reply_text"),
        replies,
    )


def _changed_keys(before: Any, after: Any) -> bool:
    """Check if any keys changed between before and after dicts."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return before != after
    before_keys = set(before.keys())
    after_keys = set(after.keys())
    if before_keys != after_keys:
        return True
    for key in before_keys & after_keys:
        if before[key] != after[key]:
            return True
    return False


def _action_complete(call: Any, before: Any, after: Any) -> bool:
    """Has the action reached the state it promised, not just started?"""
    if not isinstance(after, dict) or not after:
        return False
    before = before if isinstance(before, dict) else {}
    tool = str(getattr(call, "tool", "") or "")
    args = getattr(call, "args", {}) or {}
    if tool == "nav.goto":
        before_map, after_map = _obs_map(before), _obs_map(after)
        if before_map is not None and after_map is not None and after_map != before_map:
            return True
        target = args.get("map_id")
        if target is not None:
            try:
                if after_map != int(target):
                    return False
            except (TypeError, ValueError):
                return False
        target_cell = args.get("cell")
        if target_cell is not None:
            try:
                return _obs_cell(after) == int(target_cell)
            except (TypeError, ValueError):
                return False
        return target is not None
    if tool == "quest.advance":
        a_dlg = after.get("dialog")
        b_dlg = before.get("dialog")
        starting = args.get("accept") or (
            args.get("quest_id") is not None and not any(
                args.get(key) is not None for key in
                ("objective_id", "npc_id", "reply", "reply_text", "close")))
        if starting:
            qid = str(args.get("quest_id"))
            return any(qid == str(value) for key in ("quests_active", "quests_done")
                       for value in (after.get(key) or []))
        if args.get("close"):
            return after.get("in_dialog") is False or (
                isinstance(a_dlg, dict) and a_dlg.get("open") is False)
        elif args.get("reply") is not None or args.get("reply_text") is not None:
            if isinstance(a_dlg, dict) and _dialog_signature(a_dlg) != _dialog_signature(
                b_dlg if isinstance(b_dlg, dict) else {}
            ):
                return True
        if after.get("in_dialog") and not before.get("in_dialog"):
            return True
        for key in ("objectives_completed", "ready_objectives", "quest_steps"):
            if (key in before and key in after and after[key] is not None
                    and before[key] is not None and before[key] != after[key]):
                return True
        b_obj = before.get("current_objective") or {}
        a_obj = after.get("current_objective") or {}
        b_id = b_obj.get("objective_id", b_obj.get("id"))
        a_id = a_obj.get("objective_id", a_obj.get("id"))
        if b_id is not None and a_id is not None and b_id != a_id:
            return True
        before_map, after_map = _obs_map(before), _obs_map(after)
        return before_map is not None and after_map is not None and after_map != before_map
    if tool == "fight.join":
        return bool(after.get("in_fight"))
    if tool == "farm.start":
        return bool(after.get("in_fight") or after.get("auto_fight"))
    if tool == "tap.interactive":
        from agent.verifier import _get, changed_keys
        effects = {"map_id", "mapId", "in_dialog", "in_fight", "inventory_size", "xp",
                   "ready_objectives", "objectives_completed", "quest_steps"}
        observed = (key for key in changed_keys(before, after)
                    if _get(before, key) is not None and _get(after, key) is not None)
        return bool(effects.intersection(observed)) or (
            before.get("open_windows") is not None and after.get("open_windows") is not None
            and before["open_windows"] != after["open_windows"])
    return _changed_keys(before, after)


def _farm_counters(observation: Dict[str, Any]) -> Optional[tuple]:
    """(fights, kills, xp, kamas, drops) from the page session, if present."""
    session = observation.get("farm_session") if isinstance(observation, dict) else None
    if not isinstance(session, dict):
        return None
    return (
        session.get("fights"),
        session.get("kills"),
        session.get("xp"),
        session.get("kamas"),
        session.get("drop_count"),
    )


def _farm_allowed(goal: str, obs: Optional[Dict[str, Any]]) -> bool:
    """A quests prompt may farm only to gather a delivery item."""
    if _goal_mode(goal) != "quest":
        return True
    obj = (obs or {}).get("current_objective") or {}
    try:
        return int(obj.get("type_id")) in DELIVER_TYPES
    except (TypeError, ValueError):
        return False


def _bridge_alive() -> bool:
    """Whether the bridge is currently alive."""
    return True


def _world_screen(obs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Name the screen the world wait is looking at.

    A wait that only persisted an elapsed time could not say which screen had
    held it, so the recovery row could not be triaged. The states are the ones
    the wait can actually be stuck on, read from the snapshot the loop already
    carries: no page, login, character selection, or in world.
    """
    if not isinstance(obs, dict):
        return {"state": "no_snapshot"}
    if obs.get("in_world") is True:
        return {"state": "in_world"}
    if obs.get("in_world") is False:
        character = obs.get("character")
        name = character.get("name") if isinstance(character, dict) else None
        if name:
            return {"state": "character_selection", "character": name}
        return {"state": "login"}
    return {"state": "unknown"}


def _screen_text(screen: Optional[Dict[str, Any]]) -> str:
    """Format the screen name for the wait's log line."""
    if not isinstance(screen, dict):
        return ""
    state = str(screen.get("state") or "")
    character = screen.get("character")
    if state and character:
        return "%s (%s)" % (state, character)
    return state


def _login_banned(obs: Optional[Dict[str, Any]]) -> bool:
    """Whether the page's login screen is refusing this account for good.

    The page publishes `login` from the client's own popup text ("Your account
    has been permanently banned"); an absent or malformed block is "not
    banned", because guessing a ban would end a healthy session.
    """
    if not isinstance(obs, dict):
        return False
    block = obs.get("login")
    return bool(isinstance(block, dict) and block.get("banned"))


def _login_lockout(obs: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The page's login cooldown once it has escalated past a slow server.

    The page's backoff is 10 min after the first refused guest press, then
    60 min, then 3 h. One refusal is worth waiting out inside the run; from
    the second on the slot stays shut for an hour and only a per-slot reset
    (a fresh guest) or waiting changes the answer, so the wait ends with the
    reason instead of parking silently.
    """
    if not isinstance(obs, dict):
        return None
    cool = obs.get("login_cooldown")
    if not isinstance(cool, dict):
        return None
    try:
        remaining = float(cool.get("remaining_s") or 0)
        fails = int(cool.get("fails") or 0)
    except (TypeError, ValueError):
        return None
    if remaining < 1800 and fails < 2:
        return None
    return {"reason": cool.get("reason"),
            "remaining_s": remaining,
            "fails": fails}


def _quest_data_pending(obs: Any) -> bool:
    """In the world with no quest block at all -- a snapshot taken too early.

    The tell is the bag: a character that has been in the world long enough to hold items
    has quests too, so an empty `quests_active` next to a non-empty bag means the client
    has not published them yet. A genuinely questless character with an empty bag falls
    through to the old verdict, and the caller bounds the wait anyway.

    Measured 2026-11-07: right after a guest login the observation carried `in_world: true`,
    four bag items and `quests_active: {}` / `ready_objectives: []` / `tutorial.active: false`,
    while quests 3841 and 4260 were active minutes earlier. The policy returned no call, the
    controller called the goal unmappable, and a 14-step run ended after one step. Waiting is
    the right answer, and it must be bounded so a genuinely questless character still ends.
    """
    if not isinstance(obs, dict):
        return False
    if obs.get("quest_data_pending"):
        # A publisher may say it outright; that is a wait, never a reason not to.
        return True
    if not obs.get("in_world"):
        return False
    if obs.get("quests_active") or obs.get("ready_objectives"):
        return False
    if obs.get("current_objective"):
        return False
    tutorial = obs.get("tutorial")
    if isinstance(tutorial, dict) and tutorial.get("active"):
        return False
    inventory = obs.get("inventory")
    items = inventory.get("items") if isinstance(inventory, dict) else None
    return bool(items)

LOG_MAX_BYTES = int(os.environ.get("AUTOPILOT_LOG_MAX_BYTES", str(64 * 1024 * 1024)))

# Tools disabled by policy. Empty on purpose: the 28-tool research vocabulary
# includes hdv.buy, inv.equip, hdv.prices and tap.interactive.
FORBIDDEN_TOOLS: set[str] = set()

# Tools whose effect lands after the call returns.
#
# `quest.advance` walks to the NPC and talks in the walk callback; `nav.goto` asks the
# client's pathfinder and the map changes on the next server round trip; `fight.join`
# walks then attacks; `tap.interactive` walks to the element and only then sends the
# use. All of them answer ok immediately, so observing in the same instant scores them
# `noop` — the cell has not moved yet because the walk just started. That is what a
# live session showed: 30 steps of `quest.advance ok / noop`, the loop cycling retry ->
# recover forever while the character was actually walking.
SETTLE_TOOLS = {"quest.advance", "nav.goto", "fight.join", "farm.start",
                "tap.interactive"}

# Tools that can start a fight. Both go through the estimator before the client
# sees them, so an unattended fight only begins with a passing estimate.
FIGHT_TOOLS = {"fight.join", "farm.start"}

# How old a snapshot may be before the loop refuses to decide on it.
#
# The bridge returns the post-action state with every directive, so the usual
# decision input is well under this; only a long pause (`--interval`) or a
# bridge that stopped answering makes the cache stale. An unknown age is not
# fresh: it means nobody recorded when the snapshot was taken.
OBS_FRESH_MS = float(os.environ.get("AUTOPILOT_OBS_FRESH_MS", "1200.0"))

# While a farm order is running, no fight/kill/kamas movement for this long
# means the bot is idle (no group on this map, or waiting for a respawn). Resume
# planning so the targeted farm can join the next matching group or explore;
# the farm.start no-op guard caps a truly dead loop at three attempts.
FARM_IDLE_S = float(os.environ.get("AUTOPILOT_FARM_IDLE_S", "20.0"))

# A crossing is a journey the client performs, not a command it answers. Measured on
# the run of 2026-11-04/05: one border asked five times at 6.5 s spacing, and the
# crossing landed 30 s after the first ask -- the fifth ask, not the first. Another
# asked ten times in 54 s while the character walked from cell 299 to the exit at 537
# and back to 299, never crossing: each fresh ask re-pathed the walk from where the
# character stood, so the loop interrupted its own journey. While the cell (or the
# map, or the objective) is still moving the promise is not broken, it is in flight,
# so the settle extends to this instead of handing the decision loop a reason to ask
# again. A border that really refuses costs two waits of this length and then the
# crossing bound retires it.
CROSSING_IN_FLIGHT_S = float(os.environ.get("AUTOPILOT_CROSSING_IN_FLIGHT_S", "30.0"))

# How long the settle waits, per poll, for a predicate tool's own promise: measured
# live as a 6.07 s median gap after `nav.goto`, and a dialog page does not arrive in
# less than the round trip that opened it.
PROMISED_SETTLE_WINDOW_S = float(os.environ.get("AUTOPILOT_PROMISED_SETTLE_WINDOW_S", "6.0"))


def settle_deadline(tool: str, started: float, last_change: float,
                    window: float, cap_s: Optional[float] = None) -> float:
    """When a settle must stop waiting, given that the world was still moving.

    Pure arithmetic on monotonic numbers so the bound is checkable without spending
    wall clock: for a tool with no in-flight phase the answer is the plain window,
    and for a crossing the deadline slides with each observed movement until the cap.
    The cap is read at call time, not frozen into a default -- a default would keep
    the old value when the constant is re-assigned.
    """
    if tool != "nav.goto":
        return started + window
    cap = CROSSING_IN_FLIGHT_S if cap_s is None else cap_s
    return min(started + cap, last_change + window)


def _pause_owner(owner: Any, seconds: float) -> bool:
    """Wait through the owner's scheduler when it has one, else plain sleep.

    Module-level so the regression doubles that copy a single wait method keep
    working: they have no scheduler, and the fake clock they install still
    advances exactly as it did before.
    """
    pause = getattr(owner, "_pause", None)
    if callable(pause):
        return bool(pause(seconds))
    time.sleep(seconds)
    return True


def _activate_observation(owner: Any, observation: Any) -> None:
    """Ask the owner to activate this observation's compute branches, if any."""
    activate = getattr(owner, "_schedule_observation_compute", None)
    if callable(activate):
        activate(observation)


def _rest_owner(owner: Any, name: str, minimum: float,
                maximum: Optional[float] = None, growth: float = 1.6,
                changed: bool = False, spent: float = 0.0) -> None:
    """Wait on the owner's named cadence, falling back to a plain pause.

    The regression doubles copy one wait method and no constructor state; they
    must keep the exact sleep their test asserts, so the fallback is the same
    single pause the site used before the manager existed.
    """
    rest = getattr(owner, "_rest", None)
    if callable(rest):
        rest(name, minimum, maximum, growth, changed, spent)
        return
    delay = max(0.0, float(minimum) - max(0.0, float(spent)))
    _pause_owner(owner, delay)

# How many read-only steps a repair decision may wait for before its outcome is
# considered unknowable. A recovery's own snapshot is one of them; twelve is roughly
# one farm-poll generation, after which crediting the decision would be guessing.
PENDING_CREDIT_STEPS = int(os.environ.get("AUTOPILOT_PENDING_CREDIT_STEPS", "12"))

# There is no client *window* at all — the host has none open, so the bridge
# answers without ever reaching a page. The words are the host's own
# (desktop/agentbridge.cs).
#
# This is not a failed step and not the same as `fell_out`: with no page there is
# no new snapshot, so the in_world transition that detects a kick never appears.
# A live run put 27 consecutive `state.snapshot` failures into exactly this state,
# each one answered with a replan that could only produce another doomed call.
ABSENT_CLIENT_MARKERS = (
    "no client instance", "not an active client", "no client window is open",
)


# A wait's own clock. The live log paces the loop at a 0.374 s median gap between
# consecutive steps, of which the round trip is only 18.2 ms -- so the gap is the
# loop's pacing, and 0.35 s reproduces it. Keeping the cadence matters more than the
# exact number: the planner's wait gates count *passes*, so a different cadence
# silently changes how long a scripted tutorial pause lasts.
WAIT_POLL_S = float(os.environ.get("AUTOPILOT_WAIT_POLL_S", "0.35"))

# How many wait passes in a row are still a wait rather than a stall.
#
# Measured on the baseline's 3,010 read-steps: they come in 671 runs with a median
# length of 1 and a p99 of 6 -- a legitimate wait is short, because it is standing
# between an action and the state the action promised. Two runs broke the shape: one
# of 149 passes (56 s) and one of 1,581 (586 s), which together are 57% of all the
# wait traffic. The long one is the case this bound exists for: 1,576 of its 1,581
# reads *succeeded*, so nothing in the loop could call it a failure -- the planner
# simply had no action for the goal and the run spent ten minutes looking, five reads
# per second, while reporting `advanced` every time.
#
# Past the bound a read is dispatched as one real step per 40 passes, which hands the
# spin back to the streak, refusal and stall machinery that already knows how to
# retire a goal. Same wall-clock cost, one step row per ~15 s instead of per 0.374 s.
MAX_CONSECUTIVE_WAITS = int(os.environ.get("AUTOPILOT_MAX_CONSECUTIVE_WAITS", "40"))

# Whole wait windows that may end with no actionable candidate before the run ends.
# Live 2026-10-29: a 467-pass wait (172 s, ~11 windows) where every escalation was
# gate-refused, so the loop could neither act nor stop. Four windows is ~56 s of
# nothing -- long enough for a respawn, short enough that the session is not spent
# staring at it. A real step resets the count.
DEAD_WINDOW_LIMIT = int(os.environ.get("AUTOPILOT_DEAD_WINDOW_LIMIT", "4"))
# How many extra idle windows the run may stay alive, with objectives still
# pending, before it finally gives up. Each window is MAX_CONSECUTIVE_WAITS
# passes, so this is minutes, not a spin.
IDLE_WINDOW_LIMIT = int(os.environ.get("AUTOPILOT_IDLE_WINDOW_LIMIT", "30"))

# Passes one run may spend waiting for the client to publish its quest data before the
# "no action for this goal" verdict is allowed to stand. Three is ~5 s: the quest block
# arrives with the world, so a fourth empty reading is not a slow load, it is the truth.
QUEST_DATA_WAIT_LIMIT = int(os.environ.get("AUTOPILOT_QUEST_DATA_WAIT_LIMIT", "3"))

# Quests one run may retire because whole windows of waiting found no action
# for them. Bounded so a broken plan cannot empty the log in one session.
RETIRE_LIMIT = int(os.environ.get("AUTOPILOT_RETIRE_LIMIT", "3"))
# Times the same quest may be retired before the loop concludes the policy will keep
# choosing it anyway. Past this the retirement is not patience, it is a cycle.
RETIRE_REPEAT_LIMIT = int(os.environ.get("AUTOPILOT_RETIRE_REPEAT_LIMIT", "3"))


# Steps between durable-memory writes. A run is normally killed rather than ended, so
# waiting for the exit path would lose everything a session learned. Forty steps is
# short enough that a kill costs little and long enough that the write never shows up
# in the step timing; the file is small (one row per solved context).
MEMORY_SAVE_EVERY = int(os.environ.get("AUTOPILOT_MEMORY_SAVE_EVERY", "40"))

# Tool families a remembered call is never replayed for.
#
# Measured on a holdout session (seed from six logs, score the seventh): 76.8% of decided
# steps land in a context the memory already knows, but the memory's top call matches what
# the agent actually did on only 1.2% of them -- and the split explains it. Navigation is
# 0.5% (4/785): walking left and walking right are both "the same situation" and the right
# answer alternates, so one remembered move is a control input replayed out of phase.
# Quests are 5.0%, and the agreements there are exact keys (`quest.advance` with the same
# npc, a dialog reply with the same text) -- a discrete answer that works again.
#
# So the memory is allowed to answer a puzzle and not allowed to steer. A replay that
# fights the policy's own movement is worse than the silence it replaced.
MEMORY_REPLAY_EXCLUDE = frozenset({"nav", "ui"})

# How many failures in one context make a call a wall rather than bad luck, and how
# many times one run may refuse it before the world gets the last word.
#
# The store was written on every step and read in exactly one place -- the replay
# filter in `_remembered_call` -- so a call the *policy* chose was dispatched even
# when the store held ten failures of it in this exact context. The memory could
# stop a replay and nothing else, and `self._mem_veto` was declared, cleared once
# per goal, and never read. Measured live 2026-11-11 (dofus-01): 280 consecutive
# `nav.goto {"direction": "left"}` on one map, every one a noop, while
# `describe_failures` printed that same edge to the policy on every single pass.
#
# Two is the floor because one failure can be a race -- a snapshot taken
# mid-transition, an NPC still animating -- and the store cannot tell those apart.
# The refusal count is what keeps a *stale* row from blinding the agent: KNOWN_GAPS
# G99.3 was a persisted uid that no longer existed, and a veto that cannot be spent
# would have turned that into a permanent dead end instead of two wasted passes.
MEM_VETO_MIN_FAILURES = int(os.environ.get("AUTOPILOT_MEM_VETO_MIN_FAILURES", "2"))
MEM_VETO_TRIES = int(os.environ.get("AUTOPILOT_MEM_VETO_TRIES", "2"))

# How many calls one situation may lose to the veto before it stands down.
#
# The per-call bound above is not a bound on the *run*, and the first live session
# with this veto showed the difference (dofus-01, 30d77686, 2026-11-12 01:18): the
# store held five dead edges for one objective, the planner walked the list, each call
# spent its own two refusals, and 6 of the 8 steps the goal was allowed were refusals
# -- so the run ended "goals exhausted" in five seconds with three objectives ready.
# Four is what keeps the veto a hint instead of a gate: after it, the next call goes
# out, the world answers, and the no-op machinery owns what happens next.
MEM_VETO_CONTEXT_TRIES = int(os.environ.get("AUTOPILOT_MEM_VETO_CONTEXT_TRIES", "4"))


# How many candidates the wait escalation is allowed to skip while looking for one
# that is an action. Measured, not guessed: the thinking layer's fallback candidate is
# `state.snapshot` ("refresh the observation"), which is the very thing the wait exists
# to stop dispatching -- taking it would reset the streak and double the spin instead of
# breaking it. Three tries finds any real alternative and then gives up.
ESCALATE_TRIES = int(os.environ.get("AUTOPILOT_ESCALATE_TRIES", "3"))

# How long one scripted step is allowed to hold the loop. A tutorial step completes
# when the game's own script says so, so waiting on it is correct -- what was wrong is
# that the wait re-dispatched the identical directive: measured live 2026-10-27, 119
# `quest.advance {npc_id:3888,quest_id:3841}` and 120 `nav.goto {direction:left}`
# no-ops in single sessions, roughly half of every step the farm took, and the client's
# world never moved. Three minutes of real patience, then the run says so and stops.
TUTORIAL_HOLD_S = int(os.environ.get("AUTOPILOT_TUTORIAL_HOLD_S", "180"))

# How long the tutorial may keep the stall guard switched off. The hold above bounds one
# scripted step; this bounds the *exemption*. Measured live: one session talked to the
# same NPC 426 times across 50 hours of wall clock, and every one of those steps carried
# `tutorial.active: true` -- so the exemption meant to protect the tutorial disabled the
# only guard watching for a quest that never moves.
TUTORIAL_PATIENCE_S = 3 * TUTORIAL_HOLD_S

# How many consecutive reads the loop may spend before it asks for something else.
# A planner-chosen read is normally turned into a wait, but only while the wait
# counter is under MAX_CONSECUTIVE_WAITS; past that the loop dispatches the read as a
# real step, and nothing bounds those. Live 2026-10-29, four runs of 8, 9, 11 and 12
# identical `state.snapshot` steps under an active tutorial -- 40 of a 239-step
# session, two of which ended in `safe.stop`. Six is well past the one or two a
# legitimate plan needs (arrive, look, act).
READ_STREAK_LIMIT = int(os.environ.get("AUTOPILOT_READ_STREAK_LIMIT", "6"))

# How many times that escalation may come back empty before the goal ends. The
# streak alone did not bound anything: `_note_read_streak` zeroed its own counter
# and returned "keep" when `_next_real_action` had nothing, so the same read was
# dispatched again six steps later, for ever. Measured on the current build
# (LOCALAPPDATA/DofusFarm/autopilot.dofus-01.jsonl, session e84012a0): 139
# consecutive `quest.list` steps, all ok/advanced, with exactly 23 wait rows
# between them -- one per escalation -- and `consecutive` never above 1, because
# `_emit` zeroes the wait counter on every dispatched step, so the dead-window
# ladder that does end goals never saw it. The run ended on the operator's stop
# file. Only `state.snapshot` is held as a wait, so every other read tool took
# this path. Three empty escalations is 18 reads with the board searched three
# times and nothing to show for it; it ends the goal, not the run.
READ_ESCALATION_LIMIT = int(os.environ.get("AUTOPILOT_READ_ESCALATION_LIMIT", "3"))

# How many times a talk may open no dialog before the loop stops treating it as a
# try-again. One is noise (the client can be mid-animation); two identical sends with
# no answer is a server that is not responding to this NPC action.
DEAD_TALK_TRIES = int(os.environ.get("AUTOPILOT_DEAD_TALK_TRIES", "2"))

# Crossings the page sent and the server ignored before the run gives up on the map.
# A ChangeMapMessage the server refuses is silent, so the only witness is "the map
# did not change". Twelve rotations cover every edge a map reports (four, tried
# three times); past that the exit is scripted and currently unavailable, and each
# repeated request is anti-bot signal with no upside (live 2026-10-29: the Albuera
# solo area took ~100 refused crossings in two minutes before this bound existed).
NAV_DECLINE_LIMIT = int(os.environ.get("AUTOPILOT_NAV_DECLINE_LIMIT", "12"))


def fell_out_of_world(before: Any, after: Any) -> Optional[str]:
    """The reason the client left the world between two states, or None.

    Returns the client's own reason string, or `""` when the world simply vanished,
    or None when it is still there. Two ways to know the session is gone: we watched
    the world disappear, or the client told us why it left. Either alone is enough; a
    bare `in_world: false` in a state that was already out of the world is not,
    because a map transition can briefly report no map and that must not end the run.
    Both the post-step check and the wait check need this decision, and a second copy
    drifting away from the first is how a kick stops being detected.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    if after.get("in_world") is not False:
        return None
    why = after.get("last_disconnect") or {}
    reason = why.get("reason") if isinstance(why, dict) else None
    if before.get("in_world") is not False or reason:
        return str(reason or "")
    return None


def _game_error(result: Any) -> Optional[str]:
    """The game's own rejection, inside a transport-successful response.

    A directive answers ``ok`` when the bridge executed it. Whether the *game*
    accepted it is ``response.result.ok``, and 70 of 264 live calls were game
    failures wearing a success flag ("no NPC on this map"). The loop has to see
    that, or it retries a call the server already refused.
    """
    data = getattr(result, "data", None)
    if not isinstance(data, dict):
        return None
    response = data.get("response")
    if not isinstance(response, dict):
        return None
    inner = response.get("result")
    if not isinstance(inner, dict) or inner.get("ok") is not False:
        return None
    return str(inner.get("error") or "the client rejected the call")

# Minimum price we will ever list at. One kama is the floor the game itself
# enforces; anything below it is a typo, not a strategy.
PRICE_FLOOR = 1

# Price rules the client can resolve from a price the server actually sent
# (ObjectAveragePricesMessage / ExchangeBidHouseInListAddedMessage, cached in the
# page). The names must stay in sync with the schema's `hdv.list.price_rule`
# enum -- `fixed` is deliberately absent: it means "the caller knows the number".
MEASURED_PRICE_RULES = {"median_minus_1", "undercut"}


@dataclass
class Step:
    index: int
    goal: str
    tool: str
    args: Dict[str, Any]
    ok: bool
    error: Optional[str] = None
    latency_ms: float = 0.0
    verdict: str = ""
    # Did the crossing this call promised actually happen? Shadow only: it rides the
    # row so a `advanced` that is really a bounced border can be counted, and changes
    # no verdict and no training label. See `verifier.promise_state`.
    promise: Optional[str] = None
    residual_s: Optional[float] = None
    drift: bool = False
    observation_cell: Optional[int] = None
    observation_map: Optional[int] = None
    # Compact before/after state (the keys the verifier actually reads). Without
    # these, a logged step cannot be turned into a training example later: the
    # label would be there but not the input that produced it.
    obs_before: Dict[str, Any] = field(default_factory=dict)
    obs_after: Dict[str, Any] = field(default_factory=dict)
    note: str = ""
    # The planner's own sentence for this call (`ToolCall.why`). It reached the
    # trajectory corpus through `record_meta()` but never the run record, so the
    # "0 of 1,044 step rows carry a reason" measurement had no answer readable
    # from the log (#99). It rides the record, never the directive.
    why: str = ""
    session: str = ""
    source: str = "rule"          # rule | model | human | guard | memory (who refused or chose it)
    at: float = field(default_factory=time.time)
    # The claim and its settlement. A fight step without these cannot be used
    # for calibration: the estimate that authorised it would be lost.
    fight_estimate: Optional[Dict[str, Any]] = None
    fight_outcome: Optional[Dict[str, Any]] = None
    # The stacked planner's proposal and policy baseline for this call, when one
    # ran. Without it a live row cannot tell a model decision from an if-chain.
    ensemble: Optional[Dict[str, Any]] = None
    # What a refused call's own answer said. The refusal sentence names the
    # symptom; these fields name the cause, and they only exist in the response.
    evidence: Optional[Dict[str, Any]] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


BRAIN_MODULES = ("agent.planner", "agent.plan_stack", "agent.autopilot", "agent.thinking",
                 "agent.controller", "agent.runtime", "agent.verifier", "agent.executor",
                 "agent.evidence", "agent.persistent_memory", "planning.experience",
                 "combat.live_policy", "ai.lexical_policy")
_BRAIN_BUILD: Optional[str] = None


def brain_inputs() -> Dict[str, str]:
    """The source this process actually holds, per deciding module.

    `inspect.getsource` rather than a file read: the digest is a statement about what was
    *running*, and the two differ the moment a process holds code the disk no longer has --
    which is the exact situation the live rows were read in. A module that cannot be read
    is named in the digest instead of dropped: a stamp that quietly loses a module would
    look like a code change, and the difference matters.
    """
    import importlib.util

    import sys as _sys


    out: Dict[str, str] = {}
    for name in BRAIN_MODULES:
        try:
            loaded = _sys.modules.get(name)
            if loaded is not None:
                out[name] = inspect.getsource(loaded)
                continue
            # Not imported yet -- read the file the import would have used, rather than
            # importing it to ask. Importing dragged jax in through `combat.live_policy`
            # and cost 3 s on the first row of every run (measured 2026-11-05, when it
            # broke a 3 s budget on `test_gate_shadow_reaches_the_trajectory`).
            spec = importlib.util.find_spec(name)
            source = None
            path = getattr(spec, "origin", None)
            if path and path != "unknown":
                source = Path(path).read_text(encoding="utf-8", errors="replace")
            out[name] = source if source is not None else "<unloaded:no-source>"
        except Exception as exc:  # noqa: BLE001 - the stamp must still be computable
            out[name] = "<unloaded:%s>" % type(exc).__name__
    return out


def brain_build() -> str:
    """`brain-<12 hex>` over the loaded decision code, stable for the process."""
    import hashlib


    global _BRAIN_BUILD
    if _BRAIN_BUILD is None:
        inputs = brain_inputs()
        h = hashlib.sha256()
        for name in sorted(inputs):
            h.update(name.encode("utf-8"))
            h.update(b"\0")
            h.update(inputs[name].encode("utf-8", "replace"))
        _BRAIN_BUILD = "brain-" + h.hexdigest()[:12]
    return _BRAIN_BUILD


def _stamp_brain_build(blob: bytes) -> bytes:
    """Put the code identity of this process on the row, whatever row kind it is.

    The `agent_build` a reader sees is the *page's* stamp, hand-written in
    scripts/mobile-disguise.js and pinned by its own gate check. Measured 2026-11-04: all
    51 nav rows of the day still read `2026-10-31a` while the brain had been rewritten
    twice, so no live row could say whether a fix was loaded -- and a bound that works in
    the tree cannot be credited from the log (#101, and the precondition for #97 and #99).
    Every row the autopilot writes passes through `_append_log_line`, so this is one seam
    rather than thirteen call sites.
    """
    if not blob.startswith(b"{") or blob.startswith(b"{}"):
        return blob
    return (b'{"brain_build":"' + brain_build().encode("ascii") + b'",' + blob[1:])


@dataclass
class PendingAction:
    tool: str
    args: Dict[str, Any]
    action_id: Optional[str]
    started: float
    observation: Any
    status: str = "pending"
    error: Optional[str] = None


class Autopilot:
    """Observe -> choose -> execute -> label, until a stop condition fires."""

    def __init__(
        self,
        runtime: AgentRuntime,
        goals: Sequence[str],
        log_path: Path = DEFAULT_LOG,
        stop_file: Path = DEFAULT_STOP,
        max_steps: int = 0,          # 0 = unlimited
        minutes: float = 0.0,        # 0 = unlimited
        interval: float = 0.0,
        steps_per_goal: int = 8,
        consecutive_failure_limit: int = 3,
        dry_run: bool = False,
        on_step=None,
        verifier_model: Optional[Path] = None,
        veto_threshold: float = 0.0,
        explore: float = 0.0,
        explore_seed: int = 0,
        preflight: bool = True,
        # Seconds to keep re-observing after an asynchronous tool before judging
        # it. 0 disables the wait (tests, dry runs).
        settle_s: float = 3.0,
        # Deliberate dwell after a world-changing action. The completion gate
        # already waits for movement/dialogs; this is the short "thinking token"
        # that lets animations and the next observation settle before deciding.
        think_s: float = 0.25,
        # Optional training data. Off leaves the solver unaffected; it only
        # stops writing the board snapshot rows used by a learned ranker.
        fight_boards: bool = True,
        # "auto" makes the loop start the combat brain if nothing is serving it;
        # "off" leaves fights to the page's own heuristic fallback.
        brain: str = "auto",
        # Read-only command-parser shadow. "auto" logs the learned proposal next to
        # the rule for each goal; the rule still chooses. "off" removes the probe.
        command_shadow: str = "off",
        command_shadow_model: Path = COMMAND_SHADOW_MODEL,
        # Where the durable memory lives. None means "the default file"; an empty
        # string disables it, which is what a clean-room evaluation needs: a memory
        # that carries solutions between runs changes what is being measured.
        memory_path: Optional[Path] = None,
        # Whether a remembered call may be dispatched when the policy is silent. The
        # store keeps recording either way, so the two arms differ in exactly one
        # behaviour and a session can be run under either without losing data.
        memory_replay: bool = True,
        # Gate 3 measured capture: log executed+masked decisions through
        # MeasuredTrajectoryLogger and drive via state_seeker+predicates when enabled.
        measured_out: Optional[Path] = None,
        ranker_disabled: bool = False,
        gate3_measured: bool = False,
        quest_db: Optional[Path] = None,
        world_db: Optional[Path] = None,
        text_db: Optional[Path] = None,
        measured_build_hash: Optional[str] = None,
    ) -> None:
        self.runtime = runtime
        self.fight_boards = fight_boards
        self.brain_mode = brain if brain in ("auto", "off") else "auto"
        # What the combat brain probe last said, so the summary can answer "was the
        # learned policy available for this run?" instead of implying it was.
        self._brain: Dict[str, Any] = {}
        self._brain_attempts = 0
        self._brain_try_at = 0.0
        # Floor between probes. A brain that cannot start for a structural reason
        # (no interpreter imports its dependencies) will not be fixed by asking
        # again in five seconds, and the probe itself costs subprocess spawns.
        self.brain_retry_s = 300.0
        self.goals = list(goals)
        self.command_shadow = command_shadow if command_shadow in ("auto", "off") else "off"
        self.command_shadow_model = Path(command_shadow_model)
        self._command_model: Any = None
        self._command_shadow_loaded = False
        self._command_shadow_status: Dict[str, Any] = {}
        self._command_shadow_rows = 0
        self.log_path = Path(log_path)
        # The driver lock must be shared across launches even when they choose
        # different log files. Keep this file in the canonical app-data root.
        self._instance_lock_path = app_data_root() / (
            "autopilot.%s.lock" % safe_instance_key(
                str(getattr(runtime, "instance", None) or "default")))
        self.wired_to_storage: bool = True
        self.store: Optional[Any] = None
        if AppendStore is not None and self.log_path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            try:
                self.store = AppendStore(self.log_path, payload_format="msgpack")
            except Exception:
                self.store = None
        # Rolling (map, cell, action) window. The counters below bound how long the
        # loop waits; this names what it keeps doing, which is the question a log of
        # 1,200 `noop` rows could not answer.
        self._cycle = CycleDetector(window=12, repeat_limit=3)
        self._cycle_signature = ""
        self.stop_file = Path(stop_file)
        self.max_steps = max_steps
        self.session = uuid.uuid4().hex[:8]
        self.verifier = Verifier(model_path=verifier_model, veto_threshold=veto_threshold)
        # Agent 2: owns the objective, the strategy table and the failure memory.
        # The verifier answers "did that work"; the controller decides what the
        # actor does next, which is the part that used to be missing.
        self.preflight = preflight
        self.world_poll_s = 3.0
        self.world_report_s = 30.0
        # A session that ends back at the login screen is a state the loop can
        # leave by itself (live 2026-10-29: it waited 90+ minutes instead). The
        # press is bounded and spaced; the page's own guard refuses it inside a
        # "Server busy" cooldown, so this can never become a login stampede.
        self._world_login = {"tries": 0, "next_at": 0.0, "max": 3, "spacing": 20.0}
        self.settle_s = settle_s
        self.think_s = max(0.0, float(think_s))
        self._think_until = 0.0
        # Steps allowed without `objectives_completed` rising before the current quest
        # is considered stuck. Only applies to unlimited runs.
        self.stall_limit = 8
        self._best_progress = -1
        self._stall_since = 0
        # A quest that is retired and then chosen again is the policy ignoring its own
        # skip. Retiring it on every stall window is a loop with a print: one offline
        # replay of the live shape (same talk, a cell drift every 15th call) spent 340
        # steps and 29 retirements on one quest and never escaped.
        self._retired_qids: set = set()
        # The objective ledger: what has been tried *for this objective* and what that proved.
        # Attached by LearningServices in both production entrypoints.
        self.ledger = None
        self._ledger_pending = None
        # The conjugate posterior store (`planning/experience.py`). Until now it was reachable
        # only through `serve.py --schedule`, which nothing launches, so the loop that actually
        # ran kept its outcomes in the controller's in-memory table and the JSONL and never in a
        # posterior. Attached by LearningServices; None keeps learning optional.
        self.experience = None
        # G126: the `planning/` stack had no production caller at all. This tap feeds
        # each executed step into `ScheduleManager.record_action` using the *same*
        # store above, so a second posterior state is never forked. It records only;
        # it does not choose tools. Set by `main`; None leaves the loop as it was.
        self.schedule_tap = None
        # Online prompt learning (agent/self_improve.py): which phrasings led to
        # which outcomes in this session. Flushed at close; None keeps it optional.
        self._improve = None
        self._retire_repeats = 0
        self._stall_unretired = 0
        self._tutorial_since = 0.0
        self._tutorial_expired = False
        self._read_streak = 0
        self._read_escalations = 0
        self._read_stop_reason = ""
        # Luminance stall guard: armed only by this loop's own stall signals, so a
        # normal frame costs nothing. `_settle_timed_out` is set by `_settle` when
        # its deadline expires without the promise arriving.
        self._settle_timed_out = False
        self._frame_guard_at = 0.0
        # Whether the policy's choose() accepts the §C objective keyword. A
        # hand-built test shim may not; the decision must keep working for it.
        self._policy_takes_objective: Optional[bool] = None
        # A talk whose packet left and whose dialog never arrived, counted. Measured
        # live 2026-10-27: NpcGenericActionRequestMessage{npcId:-1,npcActionId:3}
        # matches the client's own menu handler field for field, and the server never
        # answers it -- so the loop reported `ok`, the verdict said `noop`, and it
        # re-sent the same doomed talk 108 times in one session.
        self._dead_talks: Dict[str, int] = {}
        # Map crossings the server declined while the character stood on the portal.
        self._dead_navs: Dict[str, int] = {}
        # The last refusal text the page captured from the client's own error
        # channel, so a repeated message is printed once instead of every turn.
        self._last_client_error: Optional[str] = None
        # The state file is keyed by the *instance*, not the session: a session id is a fresh uuid
        # per run, so keying on it meant every run started from nothing and wrote a new file (803
        # of them, 378 holding a single step). One instance is one character, which is the thing
        # that should accumulate.
        self.controller = Controller(session=self.session, explore=explore,
                                     seed=explore_seed,
                                     state_key=(getattr(runtime, "instance", None) or "default"))
        self.controller.set_objective("; ".join(goals))
        self.controller.load()
        # After the fast policy repeats the same failure, this layer searches the
        # untried interactions the current board supports. It never replays a
        # recent call, and it yields back to the controller when exhausted.
        self.thinking = ThinkingLayer()
        self.on_replan = None            # set by the host: (reason, decision) -> None
        # -- Gate 3 measured capture -----------------------------------------
        self._gate3_measured = bool(gate3_measured or measured_out or ranker_disabled
                                     or os.environ.get("GATE3_MEASURED", "").lower() in ("1", "true", "yes", "on")
                                     or os.environ.get("RANKER_DISABLED", "").lower() in ("1", "true", "yes", "on"))
        self._ranker_disabled = bool(ranker_disabled
                                      or os.environ.get("RANKER_DISABLED", "").lower() in ("1", "true", "yes", "on"))
        self._measured_out = Path(measured_out) if measured_out else None
        self._measured_logger = None
        self._target_enricher = None
        self._measured_probes: Dict[str, Any] = {}
        self._measured_pending: Dict[str, Dict[str, Any]] = {}
        # t-1 state for the measured lane. `last_failure_class` is only a real
        # feature when the *previous* decision produced it; the generated corpus
        # has it constant ("none"), which is exactly why measured conclusions
        # about it stay unvalidated until a capture populates it. Indexed, so a
        # late flush of an older decision cannot overwrite a newer one.
        self._measured_last_failure_class = "none"
        self._measured_steps_since_world_change = 0
        self._measured_decision_index = 0
        self._measured_last_failure_index = -1
        self._measured_build_hash = measured_build_hash
        if self._gate3_measured and self._measured_out is not None:
            try:
                from agent.measured_logger import MeasuredTrajectoryLogger

                build_hash = self._measured_build_hash or _resolve_build_hash()
                self._measured_build_hash = build_hash
                self._measured_logger = MeasuredTrajectoryLogger(self._measured_out, build_hash=build_hash)
            except Exception as exc:  # noqa: BLE001 - measured capture must not break default run
                logger.debug("[autopilot] measured logger unavailable: %s: %s", type(exc).__name__, exc)
        if self._gate3_measured:
            try:
                from agent.target_enricher import TargetEnricher

                qdb = quest_db or _default_measured_db("quest.db")
                wdb = world_db or _default_measured_db("world.db")
                tdb = text_db or _default_measured_db("text.db")
                self._target_enricher = TargetEnricher(qdb, wdb, tdb)
            except Exception as exc:  # noqa: BLE001
                logger.debug("[autopilot] target enricher unavailable: %s: %s", type(exc).__name__, exc)
            # Inbound Primus hook: wrap observation ingestion so open probes see messages before routing.
            try:
                _orig_note = self.runtime.note_observation

                def _note_obs_with_measured(observation: Dict[str, Any]) -> bool:
                    try:
                        self._measured_scan_inbound(observation)
                    except Exception:
                        pass
                    return _orig_note(observation)

                self.runtime.note_observation = _note_obs_with_measured  # type: ignore[assignment]
            except Exception as exc:  # noqa: BLE001
                logger.debug("[autopilot] measured note_observation wrap skipped: %s", exc)
        self._forced_call: Optional[ToolCall] = None
        self._hinted = False
        self._pending: Optional[Decision] = None
        self._pending_age = 0
        self._inflight: Optional[PendingAction] = None
        self._outcome_action_id: Optional[str] = None
        self.replan_requested = 0
        self.deadline = time.time() + minutes * 60.0 if minutes > 0 else 0.0
        self._budget_minutes = float(minutes or 0.0)
        self.interval = interval
        # Waiting is where the loop spends the time the next decision needs.
        # The scheduler runs due compute branches first, then sleeps exactly the
        # remainder, so the measured pacing is unchanged. The sleeper closure
        # resolves `time.sleep` on every call, which keeps the regression
        # harness's stubbed sleeps effective.
        self._scheduler = DeadlineScheduler(
            clock=time.monotonic, sleeper=lambda seconds: time.sleep(seconds))
        # One object owns every cadence: the step floor, the fight/farm polls,
        # the hold window and the recovery polls. Call sites name what they are
        # waiting for; this decides how long, credits time already spent, and
        # runs due compute in the window before the sleeper.
        self._time = TimeManager(self._scheduler, clock=time.monotonic)
        self._step_mono = 0.0
        self._compute = ComputeTree(clock=time.monotonic)
        self._compute_obs: Optional[Dict[str, Any]] = None
        # The observation-scoped branches. `obs.ready` is the root the waits
        # activate; its dependencies are the derivations the planner and the
        # thinking layer ask for on the next step. The awareness memos make a
        # repeated read of the same carried snapshot a dictionary lookup.
        self._compute.define("obs.map", lambda tree, ctx: map_id_of(ctx.get("obs")))
        self._compute.define("obs.scene", lambda tree, ctx: scene_key(ctx.get("obs")))
        self._compute.define("obs.quest", lambda tree, ctx: quest_key(ctx.get("obs")))
        self._compute.define(
            "obs.character", lambda tree, ctx: character_key(ctx.get("obs")))
        self._compute.define(
            "obs.quest_ids",
            lambda tree, ctx: client_quest_ids(ctx.get("obs") or {}))
        self._compute.define(
            "obs.ready",
            lambda tree, ctx: {
                "map": tree.get("obs.map"),
                "scene": tree.get("obs.scene"),
                "quest": tree.get("obs.quest"),
                "character": tree.get("obs.character"),
                "quest_ids": tree.get("obs.quest_ids"),
            },
            deps=("obs.map", "obs.scene", "obs.quest", "obs.character",
                  "obs.quest_ids"))
        self.steps_per_goal = steps_per_goal
        self.consecutive_failure_limit = consecutive_failure_limit
        self.dry_run = dry_run
        self.on_step = on_step

        # Recent steps for the thinking layer and the UI. The run itself is
        # unlimited, so this list must not be: the counters below keep the full
        # history's information without holding every observation it carried.
        self.steps: List[Step] = []
        self.step_history = 256
        self._step_total = 0
        self._verdict_counts: Dict[str, int] = {}
        # `advanced` covers two different events: a query answered, and a call the
        # verifier saw change the observation. Only the second is progress toward a
        # goal, so they are counted apart. advanced == world_changes + read_answers
        # is the cross-check. This is the verifier's label, not an independent delta
        # measurement -- the corpus-wide `actions_moved` in data_janitor is that.
        self._world_changes = 0
        self._read_answers = 0
        # Shadow accounting of `Step.promise` -- see `verifier.promise_state`.
        self._promise_counts: Dict[str, int] = {}
        self._source_counts: Dict[str, int] = {}
        # Manual interventions, as counted by the client's trusted-input instrument.
        self._intervention_seen = 0
        self._intervention_total = 0
        # Recovery accounting: criterion 5 asks whether the run gets itself back,
        # so a rescue is a measured event, not a print line.
        self._recoveries = 0
        self._recoveries_ok = 0
        self._recovery_wait_s = 0.0
        # Waits that were never dispatched as steps: see WAIT_POLL_S.
        self._waits = 0
        self._consecutive_waits = 0
        # Whole wait windows that ended with nothing actionable at all. Live
        # 2026-10-29: 467 passes (172 s) of "the policy had no action to take",
        # because every 40-pass window ended in a farm.start the quest gate
        # refuses. A run that survives that is a run that never ends; the count
        # turns it into a bounded, visible stop.
        self._dead_windows = 0
        # Quests retired by the dead-window path this run; bounded per run.
        self._retired = 0
        # How many passes have been spent waiting for the client to publish its quest data.
        # Right after a login the snapshot can be in world with an empty quest block, and one
        # such reading used to end the run (see `_quest_data_pending`).
        self._quest_data_waits = 0
        # One `session_end` row per pilot, whichever exit path fires -- see summary().
        self._end_row_written = False
        self._forced_reason = ""
        # Dialog attempts and whether the conversation moved: see _record_dialog.
        self._dialogs = 0
        self._dialog_stalls = 0
        # The page's AFK witness, folded in from each step's post-action snapshot.
        # "This run was never kicked" is not evidence of liveness: the client's own
        # timer warns at 5 min idle and calls disconnect("INACTIVITY") at 10, and a
        # keep-alive that silently did nothing (no recordActivity to call, or a page
        # that reloaded and lost the flag) looks identical from the outside.
        self._keep_alive = {"steps": 0, "present_steps": 0, "marks": 0,
                            "failed": 0, "idle_max_ms": 0, "last_source": None,
                            "age_max_ms": 0, "inactive_steps": 0}
        # The viewport the client was laid out for versus the one it has now. A
        # pre-world client keeps the geometry it booted with, so a drifted pair is
        # the machine-readable form of "this instance looks broken": a squashed
        # login screen whose buttons are not where the page thinks they are. The
        # page reloads itself out of that; the counters say how often it had to.
        self._geometry = {"steps": 0, "drift_steps": 0, "in_world_steps": 0,
                          "reloads": 0, "boot": None, "now": None}
        self._first_step_at = 0.0
        self._last_step_at = 0.0
        # A long run can list hundreds of items; keep the recent ledger for
        # inspection and the total for the summary.
        self.open_listings: Deque[Dict[str, Any]] = deque(maxlen=512)
        self._listing_total = 0
        self.knowledge = load_default_store()
        # Agent 3's read-only answers: one shared estimator behind both the guard
        # and the `fight.estimate` tool, so a step and its refusal cannot disagree.
        # Reuse the canonical connection (and its bounded name cache) instead of
        # opening a second handle to the same 42 MiB read-only database.
        try:
            from combat.live_learn import enemy_turn_price as _enemy_turn_price
        except Exception:  # noqa: BLE001 - no learner means the level/AP prior
            _enemy_turn_price = None
        self.fights = FightAdvisor(store=self.knowledge,
                                   enemy_turn_price=_enemy_turn_price)
        self.fight_log = FightOutcomeLog()
        # Per-target combat record (combat/mastery.py): which mobs and bosses
        # this agent has actually beaten. Created on the first resolved fight;
        # None keeps it optional for runs that never fight.
        self._mastery = None
        self._character_at = 0.0     # last accepted sheet
        self._character_try = 0.0    # last attempt, successful or not
        self._character_key: Optional[str] = None
        self.character_ttl_s = 60.0
        self.character_retry_s = 30.0
        # The page owns a fight once it starts. These track the wait so the loop
        # can arm the in-page bot periodically and say how long the wait has been.
        self._fight_arm_at = 0.0
        self._fight_wait_since: Optional[float] = None
        self._fight_wait_report = 0.0
        # The tutorial's challenge step waits for a real touchend on the
        # challenge slot; the page's combat casts never produce one. One press
        # per fight, bounded, only while the scenario's hint points there.
        self._hint_taps = 0
        self._hint_tap_at = 0.0
        # A farm order is a standing state, not a per-step action. Re-issuing
        # farm.start reset the page's session (kills/kamas back to zero) and the
        # controller's snapshot recovery in between kept the loop busy without
        # progress. While the FarmBot is enabled the loop holds and watches.
        self._farm_wait = False
        self._farm_wait_since: Optional[float] = None
        self._farm_wait_report = 0.0
        self._farm_progress = None
        self._farm_progress_at = 0.0
        self._farm_objective = None
        # Board snapshots are the raw material for cell-level combat training:
        # the in-page bot plays, but the board and the eventual outcome are
        # still a labelled example for a plan ranker.
        self.fight_board_path = self.log_path.with_name("fight_boards.jsonl")
        self._fight_board_at = 0.0
        self._fight_board_key: Optional[bytes] = None
        try:
            self._log_size = self.log_path.stat().st_size
        except OSError:
            self._log_size = 0
        executor = getattr(runtime, "executor", None)
        if executor is not None and getattr(executor, "fights", None) is None:
            executor.fights = self.fights
        if executor is not None and self.knowledge is not None:
            executor.canonical_store = self.knowledge
        self._last_obs: Optional[Dict[str, Any]] = None
        # The last object that already carries both knowledge and fight
        # annotations. The carried post-action snapshot was enriched again at
        # the top of the next step; returning the prepared object avoids that
        # duplicate pass while preserving the same observation contract.
        self._prepared_obs: Optional[Dict[str, Any]] = None
        # Provenance of `_last_obs`, recorded with the step it justified. A
        # snapshot the loop reused must not be written down as if it arrived
        # with the call: that is the difference between a training pair and a
        # snapshot paired with an action taken much later.
        self._obs_age_ms: Optional[float] = None
        self._obs_source: str = "call"
        # G9: one run, one character. The bridge addresses an instance by slot, not by
        # account, so a slot that reloaded into a different login looks exactly like a
        # kick unless the character itself is compared.
        self._identity: Optional[Dict[str, Any]] = None
        self._identity_drift: Optional[Dict[str, Any]] = None
        self._recent: List[str] = []
        # Crossings sent that the map never answered, since the last real map
        # change. See NAV_DECLINE_LIMIT.
        self._crossing_declines: int = 0
        # How many times the loop chose to wait out a crossing already in flight
        # instead of re-asking it (#106). Without this the rule is invisible in the
        # log: a waited-out walk and a walk that was re-asked five times both look
        # like "fewer rows", and the next reader cannot say which happened.
        self._crossings_waited_out: int = 0
        # Consecutive no-op outcomes per action tool. Read-only recoveries do
        # not reset it: farm.start -> state.snapshot -> farm.start used to run
        # forever because every snapshot cleared the exact-repeat streak.
        self._action_noops: Dict[str, int] = {}
        # Shadow only: what the repeat-streak gate would veto on this decision.
        # The counter is recorded with each call's meta and never blocks a call;
        # the corpus says an identical retry after two misses meets ~2% (G48-G54).
        self._gate = RuleGate()
        # Episode-scoped memory of dead ends: never repeat an action that
        # already failed for this objective on this map (learned, not a rule).
        #
        # Durable memory is the same store, kept on disk: a wall does not stop being
        # a wall between runs, and a solution that took a whole session to find should
        # not have to be found again. It is opt-in by path -- a caller that passes
        # nothing gets the episodic store, so a test or an evaluation run cannot
        # inherit what a previous run learned.
        self.memory_path: Optional[Path] = (
            Path(memory_path) if memory_path else None)
        if PersistentMemory is not None and self.memory_path is not None:
            self._memory = PersistentMemory(self.memory_path)
        else:
            self._memory = ActionMemory()
        # Solutions already replayed this run, so a memory that is wrong cannot loop:
        # each context gets one replay, then the loop's own repair takes over.
        self._memory_replays: Dict[str, int] = {}
        # Which arm this run belongs to. Recorded in the session row, because two runs
        # that differ in one behaviour must be distinguishable from their logs alone --
        # otherwise the comparison is between two files nobody can label.
        self.memory_replay = bool(memory_replay)
        self.memory_arm = ("record+replay" if self.memory_replay else "record-only") \
            if self.memory_path is not None else "off"
        self._mem_veto: Dict[str, int] = {}
        # The per-situation budget: which context the refusals below belong to, how
        # many it has spent, and whether the stand-down has already been said. See
        # MEM_VETO_CONTEXT_TRIES -- without this the veto is a gate, not a hint.
        self._mem_veto_ctx: Optional[Tuple] = None
        self._mem_veto_context_spent = 0
        self._mem_veto_stood_down = False
        # The context the current step is being judged in, so the no-call branch can
        # ask the same store the perception line came from.
        self._mem_ctx: Optional[Tuple] = None
        # Patience with a scripted step, timed once per action signature. See
        # _tutorial_hold: a wait must be spent as a wait, and it must end.
        self._hold_key: Optional[str] = None
        self._hold_world: Optional[str] = None
        self._hold_started_at = 0.0
        # How many full patience windows one stuck step has cost. Reported in the
        # summary: a session that waited an hour is a different fact from one that
        # acted an hour, and only this number can tell them apart afterwards.
        self._hold_cycles = 0
        # Guard refusals are decisions, not crashes. A refused call is reported to
        # the policy and the controller, and the loop takes another step; only the
        # same refusal three times in a row is a dead end for the goal.
        self._refusals: List[str] = []
        self._index = 0
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    # -- plumbing ------------------------------------------------------------

    def _rotate_log(self) -> None:
        """Keep an unlimited run from producing one unbounded step log."""
        try:
            if self._log_size >= LOG_MAX_BYTES:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                rotated = self.log_path.with_name(
                    f"{self.log_path.stem}.{stamp}{self.log_path.suffix}")
                suffix = 0
                while rotated.exists():
                    suffix += 1
                    rotated = self.log_path.with_name(
                        f"{self.log_path.stem}.{stamp}-{suffix}{self.log_path.suffix}")
                self.log_path.rename(rotated)
                self._log_size = 0
        except OSError as exc:
            logger.debug("[autopilot] log rotation failed: %s", exc)

    def _append_log_line(self, blob: bytes) -> None:
        self._rotate_log()
        if not blob.endswith(b"\n"):
            # One call site forgot the newline and it cost 101 rows: every
            # `{"kind": "brain"}` row in the four live logs was glued onto the record
            # after it, so neither parsed -- 68 step rows and 27 intervention rows among
            # them (measured 2026-10-31). The helper guarantees the line ending now, so
            # a caller cannot repeat it.
            blob = blob + b"\n"
        blob = _stamp_brain_build(blob)
        if self.store is not None:
            try:
                rec = json.loads(blob.decode("utf-8", "replace"))
                kind = str(rec.get("kind") or "step")
                self.store.append(rec, kind=kind)
            except Exception as exc:
                logger.debug("ignored %s", exc, exc_info=True)
        elif AppendStore is not None and self.log_path.with_suffix(".db").is_file():
            try:
                with AppendStore(self.log_path.with_suffix(".db"), payload_format="msgpack") as s:
                    rec = json.loads(blob.decode("utf-8", "replace"))
                    kind = str(rec.get("kind") or "step")
                    s.append(rec, kind=kind)
            except Exception as exc:
                logger.debug("ignored %s", exc, exc_info=True)
        try:
            with self.log_path.open("ab") as handle:
                handle.write(blob)
            self._log_size += len(blob)
        except OSError:
            pass  # a full disk must not stop the bot from stopping cleanly

    def _ensure_command_shadow(self) -> Any:
        """Load the command model once, fail-open. Logs one status row per session."""
        if self.command_shadow == "off" or self._command_shadow_loaded:
            return self._command_model
        self._command_shadow_loaded = True
        model, error = load_command_model(self.command_shadow_model)
        self._command_model = model
        self._command_shadow_status = {"available": model is not None,
                                       "error": error,
                                       "model": str(self.command_shadow_model)}
        self._append_log_line(_fast_dumps({
            "kind": "command_shadow_status",
            "session": self.session,
            "mode": self.command_shadow,
            "model": str(self.command_shadow_model),
            "available": model is not None,
            "error": error,
            "at": time.time(),
        }) + b"\n")
        if model is None:
            logger.debug(f"[autopilot] command shadow unavailable: {error}")
        return model

    def _log_command_shadow(self, goal: str) -> None:
        """Record the model's proposal next to the rule. Never changes the goal path."""
        if self.command_shadow == "off":
            return
        model = self._ensure_command_shadow()
        if model is None:
            return
        try:
            row = shadow_row(goal, model)
        except Exception as exc:      # noqa: BLE001 - the shadow must fail open
            row = {"kind": "command_shadow", "text": goal, "model": None,
                   "available": False, "would_override": False,
                   "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        row.update({"session": self.session, "at": time.time()})
        self._append_log_line(_fast_dumps(row) + b"\n")
        self._command_shadow_rows += 1

    def _emit(self, step: Step) -> None:
        if not self._first_step_at:
            self._first_step_at = step.at
        self._last_step_at = step.at
        # A step is the end of a wait: the streak that bounds the idle passes restarts,
        # and a reason written for a directive no longer labels anything.
        self._consecutive_waits = 0
        self._forced_reason = ""
        if step.tool not in READ_ONLY_TOOLS and step.tool not in LISTING_TOOLS:
            # A real action is progress the dead-window count was asking for; the
            # overflow read dispatched at the bound is not, or the cycle it exists
            # to surface would reset its own counter.
            self._dead_windows = 0
        self._step_total += 1
        self._verdict_counts[step.verdict] = (
            self._verdict_counts.get(step.verdict, 0) + 1)
        if step.verdict == "advanced":
            if step.tool in READ_ONLY_TOOLS:
                self._read_answers += 1
            else:
                self._world_changes += 1
        if step.promise:
            self._promise_counts[step.promise] = (
                self._promise_counts.get(step.promise, 0) + 1)
        self._source_counts[step.source] = (
            self._source_counts.get(step.source, 0) + 1)
        if getattr(self, "_cycle", None) is not None:
            cycle = self._cycle.observe(step.observation_map, step.observation_cell,
                                        {"tool": step.tool, "args": step.args})
            if cycle.stuck and cycle.signature != self._cycle_signature:
                # One row per distinct cycle: a forty-minute loop is one line, not 1,200.
                self._cycle_signature = cycle.signature
                self._append_log_line(_fast_dumps({
                    "kind": "cycle",
                    "session": self.session,
                    "signature": cycle.signature,
                    "repeats": cycle.repeats,
                    "window": cycle.window,
                    "map_id": cycle.map_id,
                    "cell_id": cycle.cell_id,
                    "tool": step.tool,
                    "at": time.time(),
                }) + b"\n")
        self.steps.append(step)
        if len(self.steps) > self.step_history:
            del self.steps[:len(self.steps) - self.step_history]
        self._append_log_line(_fast_dumps(step.as_dict()) + b"\n")

    def _emit_decision(self, decision: Decision, call: ToolCall, result: Any,
                       obs: Optional[Dict[str, Any]], ok: Optional[bool] = None,
                       error: Any = None) -> None:
        """Log the repair decision next to the step that provoked it.

        A decision is not recoverable from the steps: a retry and a continue both end
        in a tool call, so the old log could only guess the action from the tool name.
        Guessing is how the first reality check ended up ranking strategies it had
        inferred rather than observed. One extra line per decision removes the guess
        and makes the log a bandit dataset (state, action, reward) instead of a
        transcript.

        `ok`/`error` must be the values the controller was given, not the transport
        result: the bridge reports success for a call the game refused, so recording
        `result.ok` made 455 rule refusals read as successful steps with no error text
        -- and every offline analysis of "why did that repair fail" was then looking at
        a field that was always null.
        """
        if ok is None:
            ok = bool(getattr(result, "ok", False))
        if error is None:
            error = getattr(result, "error", None)
        self._append_log_line(_fast_dumps({
                    "kind": "decision",
                    "session": self.session,
                    "goal": None,
                    "action": decision.action,
                    "cause": decision.cause,
                    "explored": bool(decision.explored),
                    "confidence": decision.confidence,
                    "tool": call.tool,
                    "ok": bool(ok),
                    "error": error,
                    "obs": obs if isinstance(obs, dict) else {},
                    "at": time.time(),
                }) + b"\n")

    def _should_stop(self) -> Optional[str]:
        """A pre-existing stop file is reported explicitly.

        Otherwise the loop exits with "done: stop file" on its first check and the
        run looks like it did nothing -- which is exactly what a leftover file from
        the previous session produces.
        """
        drift = getattr(self, "_identity_drift", None)
        if drift is not None:
            bound = drift.get("bound") or {}
            seen = drift.get("seen") or {}
            return ("the slot logged into a different character (%s -> %s)"
                    % (bound.get("name") or bound.get("id"),
                       seen.get("name") or seen.get("id")))
        # Only three things end a run: the goals are done, the user stops it, or
        # an explicit budget was set. There is deliberately no default timeout --
        # a session that quits on a clock leaves the character mid-task.
        if self.max_steps > 0 and self._index >= self.max_steps:
            return f"step budget reached ({self.max_steps})"
        if self.deadline and time.time() >= self.deadline:
            return "time budget reached"
        if self.stop_file.exists():
            return f"stop file present ({self.stop_file.name})"
        return None

    def _check_identity(self, obs: Any) -> bool:
        """Bind the run to one character and fail closed when the slot changes.

        `snap.character` carries the client's own `{id, name}`. Unknown (character
        select, an older page, a null field) is not a change; only two comparable
        identities that disagree are. The id is authoritative when both sides have
        one -- a rename is the same account -- and the name is the fallback for a
        build that does not expose the id.
        """
        char = obs.get("character") if isinstance(obs, dict) else None
        if not isinstance(char, dict):
            return getattr(self, "_identity_drift", None) is None
        # At character selection the client can still hold the last character's base
        # informations; binding to that would turn a legitimate login into a drift on
        # the first real snapshot. Identity is only known in the world.
        in_world = obs.get("in_world")
        if in_world is not True:
            position = obs.get("position") if isinstance(obs.get("position"), dict) else {}
            if in_world is False or position.get("map_id") in (None, 0):
                return getattr(self, "_identity_drift", None) is None
        cid = char.get("id")
        name = char.get("name")
        if cid is None and not name:
            return getattr(self, "_identity_drift", None) is None
        seen = {"id": str(cid) if cid is not None else None,
                "name": str(name) if name not in (None, "") else None}
        if self._identity is None:
            self._identity = seen
            self._append_log_line(_fast_dumps({
                "kind": "identity", "session": self.session, "event": "bound",
                "character_id": seen["id"], "name": seen["name"],
                "at": time.time(),
            }) + b"\n")
            return True
        bound = self._identity
        if bound.get("id") is not None and seen.get("id") is not None:
            same = bound["id"] == seen["id"]
        elif bound.get("name") and seen.get("name"):
            same = bound["name"] == seen["name"]
        else:
            same = True          # nothing comparable on both sides
        if same:
            # Fill in a field the first snapshot lacked; never rewrite one.
            if seen.get("id") is not None and bound.get("id") is None:
                bound["id"] = seen["id"]
            if seen.get("name") and not bound.get("name"):
                bound["name"] = seen["name"]
            return True
        self._identity_drift = {"bound": dict(bound), "seen": dict(seen)}
        self._append_log_line(_fast_dumps({
            "kind": "identity", "session": self.session, "event": "drift",
            "bound": dict(bound), "seen": dict(seen), "at": time.time(),
        }) + b"\n")
        return False

    # -- observation ---------------------------------------------------------

    # These helpers live at module scope so the loop can call them without an
    # Autopilot instance. Keep the class-level names too: the regression suites
    # drive them on stand-in loops (and tests the call sites through `self`),
    # so removing them makes those checks fail while the game keeps running.
    @staticmethod
    def _obs_map(obs: Any) -> Optional[int]:
        """Map id from observation, flat or nested."""
        return _obs_map(obs)

    @staticmethod
    def _obs_cell(obs: Any) -> Optional[int]:
        """Cell from observation, flat or nested."""
        return _obs_cell(obs)

    @staticmethod
    def _dialog_signature(dialog: Dict[str, Any]) -> Tuple[Any, ...]:
        """The parts of a dialog block that only change when the page does."""
        return _dialog_signature(dialog)

    @classmethod
    def _action_complete(cls, call: Any, before: Any, after: Any) -> bool:
        """Has the action reached the state it promised, not just started?"""
        return _action_complete(call, before, after)

    @classmethod
    def _world_key(cls, obs: Any) -> Tuple[Any, ...]:
        """World key from observation."""
        if not isinstance(obs, dict):
            return ()
        objective = obs.get("current_objective")
        objective_id = objective.get("objective_id") if isinstance(objective, dict) else None
        return (_obs_map(obs), _obs_cell(obs), bool(obs.get("in_dialog")),
                bool(obs.get("in_fight")), objective_id,
                obs.get("objectives_completed"), bool(obs.get("auto_fight")))

    def _settle(self, before: Any, after: Any, call: Any = None,
                step_s: float = 0.4) -> Any:
        """Wait until the action completes, then until the world is quiet.

        Returning on the first cell change let the next directive interrupt a
        walk or a dialog that was still running. The loop issues one action at a
        time: wait for the tool's own completion predicate (map change, target
        cell, dialog/objective, fight), or, for actions without one, until the
        world has been stable for a short quiet window. Only then is the next
        decision allowed, with the caller's think pause on top.
        """
        if self.settle_s <= 0:
            return after
        if not isinstance(before, dict):
            before = after if isinstance(after, dict) else None
            if before is None:
                return after
        tool = str(getattr(call, "tool", "") or "")
        # `_action_complete` knows what these four tools promised; for every other
        # tool "some key changed" is the best available definition of done.
        promised = tool in SETTLE_TOOLS
        window = self.settle_s
        if tool in ("nav.goto", "quest.advance"):
            window = max(window, PROMISED_SETTLE_WINDOW_S)
        elif tool in ("fight.join", "farm.start"):
            window = max(window, 4.0)
        started = time.monotonic()
        deadline = settle_deadline(tool, started, started, window)
        quiet_s = min(0.8, max(0.4, self.think_s + 0.3))
        best = after
        last_key = self._world_key(best)
        last_change = started
        delay = step_s
        # A poll at the deadline may reveal movement that extends it.
        while True:
            if self._should_stop():
                break
            if (isinstance(best, dict) and best
                    and getattr(self, "_obs_source", None) != "stale"):
                pending = getattr(self, "_inflight", None)
                if pending is not None and self._action_signal(pending, best)[0] is not None:
                    self._record_settled(best, after)
                    return best
                if _action_complete(call, before, best):
                    self._record_settled(best, after)
                    return best
                key = self._world_key(best)
                if key != last_key:
                    last_key = key
                    last_change = time.monotonic()
                    # The world moved, so the action is still being performed: for a
                    # crossing, that means the character is walking to the border and
                    # the loop must not hand itself a reason to re-ask and re-path it.
                    extended = settle_deadline(tool, started, last_change, window)
                    if extended > deadline:
                        self._crossings_waited_out += 1
                    deadline = extended
                elif (not promised
                      and changed_keys(before, best)
                      and time.monotonic() - last_change >= quiet_s):
                    # A quiet world is not a finished action. `changed_keys(before,
                    # best)` compares against the *start*, so any unrelated tick --
                    # AP, HP, a cell drift -- keeps this branch eligible, and a
                    # predicate tool used to exit here after ~0.8 s. Measured on the
                    # live log: `quest.advance` rows judged noop returned in 0.80 s
                    # (median) while the dialog they queued opened 1.2 s later, so
                    # 480 accepted claims were scored as doing nothing and the loop
                    # moved on -- and then interrupted its own walk. For a tool whose
                    # promise we can check, only the promise ends the wait.
                    self._record_settled(best, after)
                    return best
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # The promise never arrived. This is one of the two arming
                # signals for the luminance guard; the read streak is the other.
                self._settle_timed_out = True
                break
            _activate_observation(self, best)
            _pause_owner(self, min(delay, remaining))
            if self._should_stop():
                break
            delay = min(delay * 1.6, max(step_s, 0.8))
            nxt = self.observe(max_age_ms=-1.0, record=False)
            if nxt and getattr(self, "_obs_source", None) != "stale":
                best = nxt
        self._record_settled(best, after)
        return best

    def _sync_evidence_credit(self) -> None:
        drain = getattr(self.runtime, "drain_evidence_revisions", None)
        if callable(drain):
            revisions = drain()
            for revision in revisions:
                credit = revision["verdict"] if revision["status"] == "confirmed" else None
                self.controller.revise_outcome(revision["action_id"], credit)
                replace = getattr(self._memory, "replace_outcome", None)
                if callable(replace):
                    replace(revision)
                self._revise_experience(revision)
            if revisions:
                self.controller.save()
                self._save_memory()

    def _action_signal(self, pending: PendingAction, observation: Any) -> Tuple[Optional[str], Optional[str]]:
        self._sync_evidence_credit()
        memory = getattr(self.runtime, "evidence", None)
        belief = memory.belief(pending.action_id) if memory is not None else None
        if belief is not None:
            if belief["epoch"] != memory.epoch:
                return None, None
            if belief["status"] == "confirmed":
                return ("observed", None) if belief["verdict"] == "advanced" else (
                    "failed", belief.get("error") or "the client reported an action failure")
            return None, None
        if not pending.action_id or not isinstance(observation, dict):
            return None, None
        key = {"nav.goto": "last_nav", "quest.advance": "last_talk",
               "fight.join": "last_fight_action", "farm.start": "last_fight_action"}.get(pending.tool)
        evidence = observation.get(key) if key else None
        if not isinstance(evidence, dict) or evidence.get("action_id") != pending.action_id:
            return None, None
        if evidence.get("error") or evidence.get("stage") == "walk_stopped_short":
            return "failed", str(evidence.get("error") or "the client stopped short of the requested cell")
        if pending.tool == "nav.goto" and evidence.get("stage") == "walk_confirmed":
            return "observed", None
        return None, None

    def _record_action_state(self, pending: PendingAction, goal: str) -> None:
        self._append_log_line(_fast_dumps({
            "kind": "action_lifecycle", "session": self.session, "index": self._index,
            "action_id": pending.action_id, "tool": pending.tool, "args": pending.args,
            "goal": goal, "status": pending.status, "error": pending.error,
            "waited_s": round(time.monotonic() - pending.started, 3), "at": time.time(),
        }) + b"\n")

    def _await_completion(self, call: ToolCall, result: Any, before: Any,
                          after: Any) -> PendingAction:
        data = getattr(result, "data", None)
        payload = data.get("directive_payload") if isinstance(data, dict) else None
        action_id = payload.get("id") if isinstance(payload, dict) else None
        pending = PendingAction(call.tool, dict(call.args), action_id,
                                time.monotonic(), after)
        self._inflight = pending
        memory = getattr(self.runtime, "evidence", None)
        if memory is not None and memory.epoch is not None and action_id:
            context = context_signature((before or {}).get("current_objective"), before)
            self.runtime.register_action(action_id, call.tool, call.args, context)
            self._outcome_action_id = action_id
        self._record_action_state(pending, call.goal)
        # Evidence sequence at dispatch: a later poll whose sequence advanced
        # past this is fresh enough to judge the promise by, even when the
        # poll is labelled stale (during fights the bridge snapshot is
        # marked stale between turns, which used to burn the whole budget
        # unconfirmed -- live farm runs, 2026-12-07).
        _seq0 = ((after or {}).get("source_snapshot") or {}).get("sequence") \
            if isinstance(after, dict) else None
        polled = False
        polls = 0
        try:
            after = self._settle(before, after, call=call)
            while True:
                pending.observation = after
                reason = self._should_stop()
                if reason:
                    pending.status, pending.error = "interrupted", reason
                    break
                if self._obs_source != "stale":
                    if not self._check_identity(after):
                        pending.status, pending.error = "interrupted", self._should_stop()
                        break
                    if fell_out_of_world(before, after) is not None:
                        pending.status = "disconnected"
                        break
                    status, error = self._action_signal(pending, after)
                    if status is not None:
                        pending.status, pending.error = status, error
                        break
                    belief = memory.belief(action_id) if memory is not None else None
                    if (not belief or belief["status"] != "conflicted") and _action_complete(call, before, after):
                        pending.status = "observed"
                        break
                if self._obs_source == "stale":
                    _seq_now = ((after or {}).get("source_snapshot") or {}).get("sequence") \
                        if isinstance(after, dict) else None
                    if (isinstance(_seq_now, (int, float))
                            and isinstance(_seq0, (int, float))
                            and _seq_now > _seq0
                            and _action_complete(call, before, after)):
                        pending.status = "observed"
                        break
                if self._obs_source == "stale" and memory is not None and memory.belief(action_id) is not None:
                    status, error = self._action_signal(pending, after)
                    if status is not None:
                        pending.status, pending.error = status, error
                        break
                if self.settle_s <= 0:
                    pending.status = "unchecked"
                    break
                # `_settle` gives up on a quiet world after its own window; that is
                # not evidence the dispatched action will never complete. The loop
                # must keep polling until fresh evidence or the run-wide bound.
                # Measured live: a delayed nav refusal arrived 20 s after dispatch,
                # so a 12 s ceiling here labelled a still-pending action as
                # unconfirmed and dropped its verdict. Keep a ceiling, but one past
                # the evidence window the regression suite pins.
                _ceiling = max(self.settle_s, PROMISED_SETTLE_WINDOW_S, 30.0)
                if call.tool in ("farm.start", "fight.join"):
                    # Fight placement (walk + ready) measured slower than the
                    # generic ceiling live; declaring unconfirmed at 30 s made
                    # the step read incomplete while the fight was starting.
                    _ceiling = max(_ceiling, 90.0)
                if (time.monotonic() - pending.started) >= _ceiling:
                    pending.status = "unconfirmed"
                    break
                if pending.status != "unconfirmed" or polls % 30 == 0:
                    pending.status = "unconfirmed"
                    self._record_action_state(pending, call.goal)
                self._waits += 1
                _activate_observation(self, after)
                until = time.monotonic() + 1.0
                while not self._should_stop():
                    remaining = until - time.monotonic()
                    if remaining <= 0:
                        break
                    _pause_owner(self, min(0.25, remaining))
                if self._should_stop():
                    continue
                after = self.observe(max_age_ms=-1.0, record=False)
                polled = True
                polls += 1
            if polled:
                self._record_settled(after, None)
            self._record_action_state(pending, call.goal)
            return pending
        finally:
            self._inflight = None

    def _record_settled(self, best: Any, after: Any) -> None:
        # Record only a state produced by a poll. If no poll happened, `after`
        # came either from observe() (already recorded) or from the directive's
        # piggybacked snapshot (adopted without a row, as before).
        if (best is after or not isinstance(best, dict)
                or getattr(self, "_obs_source", None) == "stale"):
            return
        writer = getattr(self.runtime, "observe", None)
        if callable(writer):
            try:
                writer(best, source="live")
            except Exception as exc:
                # a log failure must not fail a step
                logger.debug("[autopilot] settled writer failed: %s", exc)

    def observe(self, max_age_ms: float = OBS_FRESH_MS,
                record: bool = True) -> Optional[Dict[str, Any]]:
        """Return the freshest state we can get, and remember how fresh it is.

        The runtime holds the snapshot the bridge returned with the previous
        directive. That snapshot is the state *after* that action, so it is a
        legitimate decision input for the next one — but only while it is
        recent. Anything older, or of unknown age, is fetched again: deciding
        on an old snapshot is how the loop replays a plan against a world that
        has already moved on.
        """
        current, age_ms, source = self.runtime.current_observation()
        if (isinstance(current, dict) and current and age_ms is not None
                and age_ms <= max_age_ms):
            if current is self._prepared_obs:
                self._measured_scan_inbound(current)
                self._last_obs = current
                self._obs_age_ms, self._obs_source = age_ms, source
                return current
            current = self._prepare_obs(current)
            self._measured_scan_inbound(current)
            self._last_obs = current
            self._obs_age_ms, self._obs_source = age_ms, source
            return current

        if self.dry_run:
            return self._last_obs

        executor = getattr(self.runtime, "executor", None)
        instance = getattr(self.runtime, "instance", None)
        snap = None
        # A polling read is not a step. `snapshot()` exists so the settle loop
        # can re-read the state without writing a state.snapshot row for every
        # poll; test doubles that only implement `execute` still work.
        reader = getattr(executor, "snapshot", None)
        if callable(reader):
            snap = reader(instance=instance)
        elif executor is not None:
            result = executor.execute(
                "state.snapshot", {}, instance=instance, source="live")
            if result.ok and isinstance(getattr(result, "data", None), dict):
                snap = result.data.get("snapshot") or result.data
        if isinstance(snap, dict) and snap:
            snap = self._prepare_obs(snap)
            self._measured_scan_inbound(snap)
            note = getattr(self.runtime, "note_observation", None)
            if callable(note) and note(snap) is False:
                self._sync_evidence_credit()
                current, age_ms, source = self.runtime.current_observation()
                self._last_obs = current
                self._obs_age_ms, self._obs_source = age_ms, "stale"
                return current
            self._sync_evidence_credit()
            self._last_obs = snap
            self._obs_age_ms, self._obs_source = 0.0, "call"
            if record:
                self.runtime.observe(snap, source="live")
            return snap
        if isinstance(current, dict) and current:
            # No independent read path (a test double, or a bridge that just
            # failed): use the runtime's copy, but say it is stale so the
            # recorder never presents it as a fresh pairing.
            current = self._prepare_obs(current)
            self._last_obs = current
            self._obs_age_ms, self._obs_source = age_ms, "stale"
            return current
        self._obs_source = "stale"
        return self._last_obs

    def _prepare_obs(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        prepared = self._annotate_fights(
            enrich_observation(observation, self.knowledge))
        # Keep the quest stack plannable at scale: trim to the prioritised
        # working set so the per-step cost does not grow with the number of
        # stacked quests (agent.quest_manager). No-op on a small stack.
        try:
            from agent.quest_manager import apply as _apply_qws
            prepared = _apply_qws(prepared)
        except Exception as exc:
            # the working set must never break a step
            logger.debug("[autopilot] quest_workspace apply failed: %s", exc)
        self._prepared_obs = prepared
        return prepared

    # -- the fight advisor ---------------------------------------------------

    def _refresh_character(self, force: bool = False) -> None:
        """Keep the advisor's character sheet current, and cheap to keep.

        The estimator needs stats, spells and HP, which only `debug.character`
        provides. Polling it every step would be a second round trip per action;
        the sheet only changes on a level-up or an equipment change. A 60-second
        TTL is the fallback, and a character signature (level, max HP, breed,
        spells, equipment) forces an immediate refresh when the player changes
        something mid-run.
        """
        if self.dry_run:
            return
        sheet = self.fights.character
        now = time.time()
        signature = character_key(self._last_obs)
        changed = (sheet is not None and self._character_key is not None
                   and signature != self._character_key)
        if not force and not changed and sheet is not None \
                and (now - self._character_at) < self.character_ttl_s:
            return
        # A failed fetch must not count as a fresh sheet: without this gate the
        # first attempt before login would lock fights out for the whole TTL.
        if not force and not changed \
                and (now - self._character_try) < self.character_retry_s:
            return
        if changed:
            logger.debug("[autopilot] character sheet changed; refreshing")
        executor = getattr(self.runtime, "executor", None)
        reader = getattr(executor, "character_report", None)
        if not callable(reader):
            return
        self._character_try = now
        report = reader(instance=getattr(self.runtime, "instance", None))
        if report is not None and self.fights.use_character_report(report):
            self._character_at = now
            self._character_key = signature

    def _annotate_fights(self, obs: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Attach the per-group estimate the planner reads on this map.

        The actor never sees this; it is the controller's view of "can I take
        that group". Maps without monsters cost nothing, and the estimate is
        cached by group composition, not recomputed per snapshot.
        """
        if not isinstance(obs, dict) or not obs or obs.get("in_fight"):
            return obs
        groups = self.fights.groups(obs)
        if not groups:
            return obs
        self._refresh_character()
        return self.fights.annotate(obs, groups=groups)

    # -- guards --------------------------------------------------------------

    def guard(self, call: ToolCall) -> Optional[str]:
        """Return a refusal reason, or None when the call is safe to send."""
        if call.tool in FORBIDDEN_TOOLS:
            return "refused: tool is disabled by policy"
        if call.tool in LISTING_TOOLS:
            price = call.args.get("price")
            rule = call.args.get("price_rule")
            if isinstance(price, int) and not isinstance(price, bool):
                if price < PRICE_FLOOR:
                    return f"refused: price {price} is below the {PRICE_FLOOR} kama floor"
            elif rule in MEASURED_PRICE_RULES:
                # The page resolves the rule from a price the SERVER sent and must
                # report `price_source`; if it does not, the listing is recorded as
                # unverified rather than as a listing (see run()).
                pass
            else:
                return ("refused: a listing needs an explicit integer price, or a rule "
                        f"({', '.join(MEASURED_PRICE_RULES)}) the client can resolve from a "
                        "measured market price")
        ok, err = validate_call(call.tool, call.args)
        if not ok:
            return f"refused: schema rejected the call ({err})"
        if call.tool in FIGHT_TOOLS:
            return self._fight_guard(call)
        return None

    def _fight_guard(self, call: ToolCall) -> Optional[str]:
        """Refuse a fight the estimator cannot say yes to.

        The plan's rule is explicit: no unattended fight without a calibrated
        estimate that clears the threshold, the HP-loss limit, and the boss
        opt-in. A failed estimate is not permission to try.
        """
        observation = self._last_obs
        if not isinstance(observation, dict) or not observation:
            return "refused: no observation, so this fight cannot be estimated"
        if observation.get("in_fight"):
            return None  # already committed; the fight loop owns it now
        self._refresh_character()
        return self.fights.assess_call(call.tool, dict(call.args or {}), observation)

    def _track_fight(self, before: Optional[Dict[str, Any]],
                     after: Optional[Dict[str, Any]],
                     tool: Optional[str] = None):
        """Write the estimate when a fight starts, and the outcome when it ends.

        These two rows are the calibration set: the estimate is a falsifiable
        claim, and the HP before/after is the evidence. A fight that starts
        without an estimate (the session began mid-fight) writes nothing.

        `tool` is the call that produced the snapshot in which the fight became
        visible. It is what lets the outcome row name the join that started it.
        """
        if not isinstance(after, dict):
            return None, None
        was = bool(isinstance(before, dict) and before.get("in_fight"))
        now = bool(after.get("in_fight"))
        if now and not was and self.fight_log.pending is None:
            estimate = self.fights.last_estimate
            if isinstance(estimate, dict) and estimate.get("features"):
                self.fight_log.start(estimate, before, session=self.session,
                                     started_by=tool)
                return estimate, None
            return None, None
        # A fight can also end between two steps, so the resolution is driven
        # by the pending claim, not by watching `in_fight` go false.
        if self.fight_log.pending is not None and not now:
            pending = self.fight_log.pending
            outcome = self.fight_log.resolve(after, session=self.session)
            self._record_fight_outcome(outcome, after)
            self._note_mastery(pending, outcome)
            return None, outcome
        return None, None

    def _note_mastery(self, pending: Optional[Dict[str, Any]],
                      outcome: Optional[Dict[str, Any]]) -> None:
        """Fold one resolved fight into the per-target mastery record.

        The enemy members only exist on the pending estimate -- the outcome row
        carries the verdict, not the group -- so the claim is read before
        `resolve` clears it. An unresolved fight is recorded as unresolved, never
        as a win or a loss. Never raises: a bookkeeping failure must not end a
        run.
        """
        if not isinstance(pending, dict) or not isinstance(outcome, dict):
            return
        try:
            mastery = getattr(self, "_mastery", None)
            if mastery is None:
                from combat.mastery import Mastery
                mastery = Mastery()
                self._mastery = mastery
            estimate = pending.get("estimate") if isinstance(pending.get("estimate"), dict) else {}
            enemies = estimate.get("enemies") if isinstance(estimate.get("enemies"), dict) else {}
            members = enemies.get("members") if isinstance(enemies.get("members"), list) else []
            player = estimate.get("player") if isinstance(estimate.get("player"), dict) else {}
            won = outcome.get("won")
            updated = mastery.record(
                members,
                won if isinstance(won, bool) else None,
                session=str(outcome.get("session") or self.session or ""),
                fight_id=outcome.get("fight_id"),
                started_at=outcome.get("started_at") if outcome.get("started_at") is not None
                else pending.get("at"),
                hp_loss=outcome.get("hp_loss"),
                player_level=player.get("level"),
                source="live",
            )
            if updated:
                logger.debug("[autopilot] mastery recorded fight %s for targets %s (won=%s)",
                             outcome.get("fight_id"), updated, won)
        except Exception as exc:  # noqa: BLE001 - bookkeeping must not end a run
            logger.debug("[autopilot] mastery record skipped: %s", exc)

    # -- combat board capture ------------------------------------------------

    def _append_fight_log(self, record: Dict[str, Any]) -> None:
        try:
            self.fight_board_path.parent.mkdir(parents=True, exist_ok=True)
            blob = _fast_dumps(_redact(record)) + b"\n"
            with file_lock(self.fight_board_path):
                try:
                    current_size = self.fight_board_path.stat().st_size
                except FileNotFoundError:
                    current_size = 0
                if current_size >= LOG_MAX_BYTES:
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    rotated = self.fight_board_path.with_name(
                        f"{self.fight_board_path.stem}.{stamp}"
                        f"{self.fight_board_path.suffix}")
                    suffix = 0
                    while rotated.exists():
                        suffix += 1
                        rotated = self.fight_board_path.with_name(
                            f"{self.fight_board_path.stem}.{stamp}-{suffix}"
                            f"{self.fight_board_path.suffix}")
                    self.fight_board_path.rename(rotated)
                with self.fight_board_path.open("ab") as handle:
                    handle.write(blob)
        except OSError as exc:
            logger.debug(f"[autopilot] could not write fight board log: {exc}")

    def _record_fight_board(self, goal: Optional[str]) -> None:
        """Snapshot the live board once per distinct turn/HP/cell state.

        This is read-only and deliberately separate from the action trajectory:
        the in-page bot is playing, so the board is observation data for a
        learned plan ranker, not a record of an action this agent chose.
        """
        if not self.fight_boards:
            return
        executor = getattr(self.runtime, "executor", None)
        reader = getattr(executor, "fight_state", None)
        if not callable(reader):
            return
        try:
            board = reader()
        except Exception:  # noqa: BLE001 - a diagnostic read must not break the loop
            return
        if not isinstance(board, dict) or not board.get("in_fight"):
            return
        key = _fast_dumps({
            "fight_id": board.get("fight_id"),
            "round": board.get("round"),
            "turn": board.get("current_fighter_id"),
            "my_cell": board.get("my_cell"),
            "my_turn": board.get("is_my_turn"),
            "fighters": [
                [f.get("id"), f.get("hp"), f.get("cell"), f.get("alive")]
                for f in (board.get("fighters") or [])
                if isinstance(f, dict)
            ],
        })
        if key == self._fight_board_key:
            return
        self._fight_board_key = key
        self._append_fight_log({
            "kind": "fight_board",
            "run": self.session,
            "goal": goal,
            "board": board,
        })

    def _record_interventions(self, observation: Optional[Dict[str, Any]]) -> int:
        """Log trusted human input that arrived while the loop was running.

        The goal counts "zero manual interventions", and until the client could
        tell a real input event from the agent's own, nothing on disk could answer
        it: a steered run and an unattended run wrote identical rows. The page
        distinguishes them because everything the agent clicks is synthesised with
        `dispatchEvent` (`isTrusted: false`), so only genuine human input is
        counted in `user_input.during_run`.

        Counters are monotonic per client session, so the delta against the last
        value seen is the number of new interventions since this step. A page
        reload resets them, which is why the seen-watermark is taken downwards too
        instead of only ever rising: without that, one reload would re-report the
        same clicks as new interventions and inflate the number the goal is
        measured by.
        """
        if not isinstance(observation, dict):
            return 0
        ui = observation.get("user_input")
        if not isinstance(ui, dict):
            return 0
        try:
            seen = int(ui.get("during_run") or 0)
        except (TypeError, ValueError):
            return 0
        if seen < self._intervention_seen:
            self._intervention_seen = seen          # the page reloaded; re-baseline
            return 0
        delta = seen - self._intervention_seen
        if delta <= 0:
            return 0
        self._intervention_seen = seen
        self._intervention_total += delta
        self._append_log_line(_fast_dumps({
            "kind": "intervention",
            "session": self.session,
            "events": delta,
            # The page now counts a takeover as a pointer landing on the client, not as
            # any trusted event: `wheel` and `keydown` used to be included, which made a
            # scroll wheel an "intervention" and left the "zero manual interventions"
            # goal unmeasurable on any instance somebody had touched. `events_all` keeps
            # the old wider count in the row so the two can be compared rather than the
            # change being invisible.
            "events_all": ui.get("during_run_all"),
            "by_type": ui.get("by_type") or {},
            "client_last_ts": ui.get("last_ts"),
            "at": time.time(),
        }) + b"\n")
        return delta

    def _record_fight_outcome(self, outcome: Optional[Dict[str, Any]],
                              observation: Optional[Dict[str, Any]]) -> None:
        if not isinstance(outcome, dict):
            return
        self._append_fight_log({
            "kind": "fight_outcome",
            "run": self.session,
            "outcome": outcome,
            "observation": observation,
        })

    def _wait_out_fight(self, observation: Dict[str, Any],
                        goal: Optional[str] = None) -> None:
        """Hold the goal while the page plays the fight.

        A fight is turn-based: most of its wall-clock time belongs to the
        server and the animations, not to the policy. Issuing quest or travel
        directives during that time cannot work, and a recovery order formed
        before the fight (`safe.stop` in particular) disables the in-page bot
        that clicks ready. So the loop stays here and re-observes; the fight
        end is the signal to resume the goal on fresh state.

        Fights also start without `fight.join` -- a dialog reply or a quest can
        open one -- so auto-fight can be off when the first in-fight snapshot
        arrives. `fight.join` with no target only arms the bot when a fight is
        already open; it never attacks a second group.
        """
        if self._forced_call is not None:
            self._forced_call = None
            logger.debug("[autopilot] dropping a pre-fight recovery order; the fight "
                  "owns the next action")
        now = time.time()
        if self._fight_wait_since is None:
            self._fight_wait_since = now
            self._fight_wait_report = now
            self._hint_taps = 0
            self._hint_tap_at = 0.0
            logger.debug("[autopilot] in a fight; waiting out the turns instead of "
                  "sending world actions")
            # One more chance for a brain that was not up at startup (crashed, or was
            # never started because nothing asked). Bounded by brain_retry_s and by the
            # final-state rule, so a brain that cannot exist costs one probe.
            self._ensure_brain("fight_start")
        if (not self.dry_run and not observation.get("auto_fight")
                and now - self._fight_arm_at >= 5.0):
            self._fight_arm_at = now
            executor = getattr(self.runtime, "executor", None)
            if executor is not None:
                result = executor.execute(
                    "fight.join", {}, instance=getattr(self.runtime, "instance", None),
                    goal=goal, source="live", observation=observation,
                    observation_age_ms=self._obs_age_ms,
                    observation_source=self._obs_source)
                data = getattr(result, "data", None)
                armed = bool(isinstance(data, dict) and data.get("auto_fight"))
                logger.debug("[autopilot] auto-fight was off; arm -> "
                      + ("on" if armed else "not yet")
                      + ("" if getattr(result, "ok", False)
                         else " (" + str(getattr(result, "error", ""))[:80] + ")"))
        # The tutorial's challenge step ends on TAP_ANYWHERE, a touchend the page's
        # combat casts never produce (they call fightManager.castSpell). Only the
        # scenario's own hint says which fight this is; the press is bounded and
        # retried a few times in case the slot is not on screen yet.
        tutorial = observation.get("tutorial") if isinstance(observation, dict) else None
        hint = tutorial.get("hint_target") if isinstance(tutorial, dict) else None
        if (hint == "challenge" and not self.dry_run
                and self._hint_taps < 5 and now - self._hint_tap_at >= 3.0):
            executor = getattr(self.runtime, "executor", None)
            if executor is not None:
                self._hint_taps += 1
                self._hint_tap_at = now
                result = executor.execute(
                    "ui.tap", {"client_target": "challenge"},
                    instance=getattr(self.runtime, "instance", None),
                    goal=goal, source="live", observation=observation,
                    observation_age_ms=self._obs_age_ms,
                    observation_source=self._obs_source)
                logger.debug("[autopilot] tutorial hint points at the challenge slot; press -> "
                      + ("ok" if getattr(result, "ok", False)
                         else "failed (" + str(getattr(result, "error", ""))[:80] + ")"))
        if now - self._fight_wait_report >= 30.0:
            self._fight_wait_report = now
            logger.debug(f"[autopilot] fight wait {now - self._fight_wait_since:.0f}s; "
                  f"auto_fight={bool(observation.get('auto_fight'))}")
        # A fight board only changes on a turn/action, and those states last
        # seconds. Sampling every second meant a second `fight_state` round
        # trip per second on top of the loop's world snapshot for no new
        # training row (the key dedupe ran only after the fetch).
        if now - self._fight_board_at >= 2.0:
            self._fight_board_at = now
            self._record_fight_board(goal)
        _activate_observation(self, observation)
        _pause_owner(self, 1.0)

    def _wait_out_farm(self, observation: Dict[str, Any],
                       goal: Optional[str] = None) -> None:
        """Hold the goal while the page's FarmBot is playing.

        The bot is a standing order: re-issuing farm.start is unnecessary and
        (before the page-side guard) reset its counters every cycle. Stay here
        while auto_fight is on, report progress, and resume planning when the
        farm stops, advances a quest objective, or stops producing for two
        minutes so the scheduler can try another route.
        """
        if self._forced_call is not None:
            self._forced_call = None
        # The farm order is a standing state, not a repair; do not credit the
        # controller's strategy with an unrelated step after the wait.
        self._pending = None
        self._pending_age = 0
        now = time.time()
        if not observation.get("auto_fight"):
            if self._farm_wait:
                logger.debug("[autopilot] the farm stopped; resuming planning")
            self._farm_wait = False
            self._farm_wait_since = None
            return
        if self._farm_wait_since is None:
            self._farm_wait_since = now
            self._farm_wait_report = now
            self._farm_progress = _farm_counters(observation)
            self._farm_progress_at = now
            self._farm_objective = observation.get("objectives_completed")
            logger.debug("[autopilot] farm is running; holding the goal and watching progress")
        counters = _farm_counters(observation)
        moved = counters is not None and counters != self._farm_progress
        if moved:
            self._farm_progress = counters
            self._farm_progress_at = now
        progress = observation.get("objectives_completed")
        if (isinstance(progress, (int, float))
                and isinstance(self._farm_objective, (int, float))
                and progress > self._farm_objective):
            logger.debug("[autopilot] farm advanced the objective; resuming planning")
            self._farm_wait = False
            self._farm_wait_since = None
            return
        if now - self._farm_progress_at >= FARM_IDLE_S:
            logger.debug(f"[autopilot] the farm produced no kills/xp/kamas for "
                  f"{FARM_IDLE_S:.0f}s; resuming planning")
            self._farm_wait = False
            self._farm_wait_since = None
            return
        if now - self._farm_wait_report >= 30.0:
            self._farm_wait_report = now
            session = observation.get("farm_session") or {}
            logger.debug(f"[autopilot] farm wait {now - self._farm_wait_since:.0f}s; "
                  f"kills={session.get('kills')} kamas={session.get('kamas')} "
                  f"xp={session.get('xp')}")
        # The in-page bot plays the fights; the agent only watches for a stop,
        # an objective change or a stalled session. A producing farm is polled
        # at the short end of the channel so a stop is seen within a couple of
        # seconds; a quiet one backs off to the same 5 s the fixed poll cost.
        # The wait runs the observation's compute branches first, so the next
        # plan starts from work already done.
        _activate_observation(self, observation)
        _rest_owner(self, "farm", 2.5, 5.0, growth=1.4, changed=moved)

    # -- labelling -----------------------------------------------------------

    def _verdict(self, result, before: Optional[Dict[str, Any]],
                 after: Optional[Dict[str, Any]], call: Optional[ToolCall] = None,
                 latency_ms: float = 0.0,
                 completion_error: Optional[str] = None) -> Verdict:
        """Ask the second agent. It returns verdict + residual + drift together,
        so the loop stops re-deriving them from different key lists."""
        game_error = completion_error if completion_error is not None else _game_error(result)
        return self.verifier.label(
            tool=(call.tool if call is not None else "-"),
            args=(dict(call.args) if call is not None else {}),
            ok=bool(result.ok) and game_error is None,
            error=(game_error if game_error is not None
                   else (None if result.ok else str(result.error))),
            before=before,
            after=after,
            latency_ms=latency_ms,
            session=self.session,
            index=self._index,
        )

    # -- the loop ------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        """Own the lock for the whole run, however it ends.

        A loop that dies without clearing its lock would block the idle trainer
        forever, so the release is in a `finally`, not on the happy path.
        """
        # The budget starts when the run starts, not when the constructor
        # began: model/store/brain startup measured minutes live, which used
        # to burn the whole wall-clock budget before the first step.
        if getattr(self, "_budget_minutes", 0.0) > 0:
            self.deadline = time.time() + self._budget_minutes * 60.0
        self._session_started_at = time.monotonic()
        if not self._acquire_run_lock():
            # Fail closed and loud: two loops on one client double every directive
            # and every recorded row (measured 2026-10-28).
            logger.debug("[autopilot] another loop already drives this instance; standing down")
            return self._finish("another driver holds the instance lock")
        self._write_lock()
        # Adopt what earlier sessions learned about this client's menu bar, so the first
        # press of a run is already informed instead of rediscovering the pair.
        self._seed_menu_windows()
        self._seed_surface_labels()
        try:
            return self._run()
        finally:
            # A fight still open when the session ends is not a win or a loss;
            # recording it as unresolved keeps it out of the calibration set
            # without losing the fact that it happened.
            self.fight_log.flush("session_end")
            self._close_session()
            self._clear_lock()

    def _close_session(self) -> None:
        """Hand the finished run to the close pipeline; never fail the run for it.

        A separate process on purpose: it imports the transition builder, the
        janitor and the trainers, and none of that should grow the loop thread's
        memory when the run has already ended. Measured 2026-10-31: one close over
        237k log lines took 33.5 s, 19 s of it the corpus rebuild.
        """
        # In-process learning is cheap, so it is flushed *before* anything can
        # return early: a run whose close pipeline is switched off (or a dry
        # run) used to lose everything it had learned about the user's
        # phrasings, because the flush sat below the guard.
        self._flush_self_improve()
        self._log_mastery_summary()
        if not session_close_enabled(dry_run=self.dry_run):
            return
        import subprocess

        import sys

        try:
            process = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "session_close.py"), "--quiet"],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
                timeout=SESSION_CLOSE_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - bookkeeping must not end a run
            logger.debug("[autopilot] session close skipped: %s: %s"
                  % (type(exc).__name__, exc))
            return
        if process.returncode != 0:
            logger.debug("[autopilot] session close exited %d: %s"
                  % (process.returncode,
                     (process.stderr or process.stdout).strip()[-200:]))

    def _run(self) -> Dict[str, Any]:
        tools = [t["name"] for t in TOOL_SCHEMA["tools"]]
        budget = "unlimited" if self.max_steps <= 0 else (str(self.max_steps) + " steps")
        logger.debug(f"[autopilot] {len(self.goals)} goal(s), {budget}"
              f"{' (dry run)' if self.dry_run else ''}")
        if self.preflight:
            self._warn_if_no_bridge()
            if not self._require_world():
                return self._finish(self._should_stop()
                                    or "stopped while waiting for the world")
            # Before the first fight, not during it: the page's fallback plays the
            # turns while the brain warms up, so starting it up front is what makes
            # "the learned policy decided this" true for the whole session.
            self._ensure_brain()

        for goal in self.goals:
            failures = 0
            # A directive the previous goal's repair queued must not be executed under
            # this goal's label. Observed live-shaped: a `noop` on one goal made the
            # controller force the same call again, the goal ended on its one directive,
            # and the next goal began by dispatching the previous goal's action.
            self._forced_call = None
            self._forced_reason = ""
            self._consecutive_waits = 0
            # The read bound is a per-goal budget for the same reason the wait bound
            # is: these counters used to survive into the next goal, so a goal that
            # inherited a streak could be ended for reads it never issued.
            self._read_streak = 0
            self._read_escalations = 0
            self._read_stop_reason = ""
            self._farm_wait = False
            self._farm_wait_since = None
            self._action_noops.clear()
            self._gate.clear()
            self._memory.reset()
            self._mem_veto.clear()
            self._mem_veto_ctx = None
            self._mem_veto_context_spent = 0
            self._mem_veto_stood_down = False
            self._idle_windows = 0
            # Shadow only: the model's parse is written beside the rule, and the
            # rule below still owns every decision.
            self._log_command_shadow(goal)
            # Why this run ended. "goals exhausted" used to be reported even when the
            # session had died, which reads as success and hides the one thing worth
            # knowing.
            ended_because = "goals exhausted"
            # An unlimited step budget has to mean unlimited.
            #
            # `steps_per_goal` is a per-goal slice: Order mode means "do this one
            # thing, a few steps, done". Auto mode means "keep working until I stop
            # you". The two were conflated, so with --steps 0 the loop still ran
            # exactly eight directives per goal and then exited 0 — which from
            # outside is indistinguishable from "the AI does nothing". It was doing
            # eight steps and quitting, by design, every single time.
            budget = self.steps_per_goal if self.max_steps > 0 else None
            taken = 0
            while budget is None or taken < budget:
                taken += 1
                measured_decision_id = None
                measured_decision_result = None
                reason = self._should_stop()
                if reason:
                    logger.debug(f"[autopilot] stopping: {reason}")
                    return self._finish(reason)

                # The thinking token: a short deliberate dwell after a
                # world-changing action, on top of the completion gate. It is
                # skipped for reads, which do not need animation time.
                think = self._think_until - time.monotonic()
                if think > 0:
                    _pause_owner(self, min(think, 1.0))

                # Idle farm polls are adopted, not recorded: an hours-long farm
                # would otherwise write a trajectory row every few seconds.
                before = self.observe(record=not self._farm_wait)
                self._learn_surface_labels(before)
                if self._obs_age_ms is not None and self._obs_age_ms > OBS_FRESH_MS / 2.0:
                    snap = self.observe(max_age_ms=-1.0, record=False)
                    if isinstance(snap, dict) and snap:
                        before = snap
                # Perception: tell the policy which calls already failed here so it
                # can choose a different one. The encoder reads this text; a rule
                # planner ignores it and the bounded veto below still applies.
                if isinstance(before, dict):
                    _mem_ctx = context_signature(before.get("current_objective"), before)
                    self._mem_ctx = _mem_ctx
                    # Two lines, two lifetimes: the failures are the episode's and the
                    # solution is every session's. Keeping them apart matters because
                    # they call for opposite behaviour -- avoid one, replay the other.
                    _fail = getattr(self._memory, "describe_failures", None)
                    _dead = _fail(_mem_ctx) if _fail else self._memory.describe(_mem_ctx)
                    _worked = getattr(self._memory, "describe_solution", None)
                    _solution = _worked(_mem_ctx) if _worked else None
                    if _dead or _solution:
                        before = dict(before)
                    if _dead:
                        before["already_failed"] = _dead
                    if _solution:
                        before["known_solution"] = _solution
                    evidence = getattr(self.runtime, "evidence", None)
                    evidence_text = evidence.describe(_mem_ctx) if evidence is not None else None
                    if evidence_text:
                        before = dict(before)
                        before["evidence_memory"] = evidence_text
                if isinstance(before, dict) and (before.get("quests_active")
                                                 or before.get("ready_objectives")):
                    self._quest_data_waits = 0
                if not self._check_identity(before):
                    logger.debug("[autopilot] stopping: " + str(self._should_stop()))
                    return self._finish(self._should_stop() or "identity drift")
                if isinstance(before, dict) and before.get("in_fight"):
                    # The page is playing a turn-based fight. Planning a quest
                    # step here was the live failure: `quest.advance` ran for
                    # minutes against a board, and the ready click never came
                    # because auto-fight had never been armed.
                    # Track BEFORE waiting: a fight that started after the
                    # dispatch step's settle window (farm.start placement
                    # latency exceeds it) is first visible here, and without
                    # this call its start row -- hence its outcome row -- is
                    # never written (measured live: fight started, zero rows).
                    self._track_fight(None, before)
                    self._wait_out_fight(before, goal)
                    taken -= 1  # waiting is not one of the goal's directives
                    continue
                self._fight_wait_since = None
                self._fight_wait_report = 0.0
                self._fight_arm_at = 0.0
                if self.fight_log.pending is not None:
                    # The fight can end between two steps. Record its outcome
                    # with this fresh observation instead of waiting for the
                    # next action, which may never come if the run stops here.
                    self._track_fight(None, before)
                if self._farm_wait:
                    self._wait_out_farm(before, goal)
                    taken -= 1
                    continue
                if self._forced_call is not None:
                    call = self._forced_call
                    self._forced_call = None
                    logger.debug(f"[autopilot] agent2 directs: {call.tool} {call.args}")
                else:
                    try:
                        self.runtime.policy.last_stack = None
                    except Exception as exc:
                        # only the learned planner has one
                        logger.debug("[autopilot] last_stack clear failed: %s", exc)
                    # A stall already in progress is the only time the luminance
                    # guard is allowed to look at pixels; the guard itself decides
                    # whether the frame is a fault.
                    self._check_frame_stall(before)
                    # Delayed outcomes expire on the loop's own clock, not only
                    # when a server event happens to arrive.
                    self._commit_advance()
                    # G126 decision half: compile this goal once (verified goals
                    # only), then hand the schedule's macro blueprint to the
                    # policy as context. The policy still chooses and the guards
                    # still run.
                    tap = getattr(self, "schedule_tap", None)
                    objective = None
                    if tap is not None:
                        try:
                            tap.arm_goal(goal, before)
                            objective = tap.blueprint()
                        except Exception as exc:  # noqa: BLE001 - context must not stop a run
                            logger.debug("[autopilot] schedule context skipped: %s: %s",
                                         type(exc).__name__, exc)
                    call = self._policy_choose(goal, before or {}, tools, objective)
                    if getattr(self, "_gate3_measured", False):
                        call, measured_decision_result, measured_decision_id = self._measured_decision(before or {}, goal, call)
                    # The reason a no-call carries goes on the blocked row below, read
                    # from `last_no_call` at the one place that writes it. It used to be
                    # copied into `_forced_reason` here as well, which could never reach
                    # a record: this branch emits a step (and `_emit` clears the reason
                    # in the same pass) instead of falling through to a wait.
                if call is not None and call.tool == "farm.start" \
                        and not _farm_allowed(goal, before):
                    # The learned planner has this gate too, but the ThinkingLayer
                    # and controller can force a call around it. This is the one
                    # invariant every source must respect: a quests prompt never
                    # starts a farm session for a non-delivery objective.
                    logger.debug("[autopilot] refusing farm.start under a quest goal")
                    self._forced_reason = ("a farm.start was refused because this "
                                           "prompt is a quest goal")
                    call = ToolCall("state.snapshot", {}, goal)
                if call is not None and self._holding(call, before):
                    # Nothing the step depends on has moved since this exact call
                    # failed to move it three times, and the step is one the game's
                    # own script completes. Asking again is the stampede the hold
                    # exists to stop -- 119 identical no-ops in one live session.
                    self._hold_wait(goal, before)
                    taken -= 1
                    continue
                if call is None:
                    # Before this is called a dead end, ask the durable store. The
                    # situation may be one the agent already solved -- in this run or
                    # in a previous one -- and re-deriving it is exactly the cost this
                    # memory exists to remove.
                    call = self._remembered_call(before, goal)
                if call is None:
                    # A character standing in the world with a bag and no quest block at all is
                    # not a character with nothing to do -- it is a snapshot taken before the
                    # client finished loading the quests. Measured 2026-11-07: right after a
                    # guest login the observation carried `in_world: true`, four bag items and
                    # `quests_active: {}`, `ready_objectives: []`, `tutorial.active: false`,
                    # while quests 3841 and 4260 were active minutes earlier. The policy returned
                    # no call, the controller called the goal unmappable, and a 14-step run ended
                    # after one step. Waiting is the correct answer; retiring the goal is not.
                    if (_quest_data_pending(before)
                            and self._quest_data_waits < QUEST_DATA_WAIT_LIMIT):
                        self._quest_data_waits += 1
                        logger.debug("[autopilot] no quest data in the observation yet "
                              "(in world, %d bag item(s), 0 active, 0 ready); waiting %d/%d "
                              "instead of retiring the goal"
                              % (len(((before or {}).get("inventory") or {}).get("items") or []),
                                 self._quest_data_waits, QUEST_DATA_WAIT_LIMIT))
                        self._append_log_line(_fast_dumps({
                            "kind": "wait", "session": self.session, "goal": goal,
                            "reason": "quest data not loaded yet",
                            "consecutive": self._quest_data_waits,
                            "at": time.time()}))
                        _pause_owner(self, 1.5)
                        continue
                    # Say what was in hand when the policy gave up. "nothing in the
                    # policy matched this goal" is a verdict about the policy, and the
                    # two causes that produce it -- no observation at all, or an
                    # observation the policy cannot use -- need opposite fixes. Live
                    # 2026-11-04: the row carried `obs_before: {}` and
                    # `observation_map: None` for a character standing in a rendered
                    # world, and nothing in the record said whether the snapshot ever
                    # arrived.
                    had = "obs_keys=%d map=%s cell=%s in_world=%s src=%s age=%s" % (
                        len(before or {}),
                        (before or {}).get("map_id"),
                        (before or {}).get("cell"),
                        (before or {}).get("in_world"),
                        getattr(self, "_obs_source", None),
                        round(getattr(self, "_obs_age_ms", -1) or -1))
                    why = str(getattr(self.runtime.policy, "last_no_call", "")
                              or "<policy gave no reason>")[:220]
                    self._emit(Step(index=self._index, goal=goal, tool="-", args={},
                                    ok=False, error="policy returned no call",
                                    latency_ms=0.0, verdict="blocked", session=self.session,
                                    source="rule",
                                    note="nothing in the policy matched this goal; had %s | %s"
                                         % (had, why)))
                    # A row that was written takes its own index. Measured live
                    # 2026-11-12 (session a0d4c924): four unplannable passes each
                    # retired one objective and every one of the four rows carried
                    # index 17, so the log read as a single step recorded four times
                    # and the index no longer matched the row count.
                    self._index += 1
                    # Agent 2 must see this too. A goal the policy cannot express is
                    # an invalid assumption, and skipping the controller here meant
                    # the most common failure of all was invisible to it.
                    decision = self.controller.on_step(
                        Verdict("blocked", 0.9, None, False, "rule"),
                        "-", False, "policy returned no call", before, None)
                    self.controller.save()
                    # And on the record: this branch used to return a decision the
                    # log never saw, so the one failure class the whole run turns on
                    # was invisible to any offline read of the repair data.
                    self._emit_decision(decision, ToolCall("-", {}, goal), None,
                                        before or {}, ok=False,
                                        error="policy returned no call")
                    if decision.action in ("replan", "abort"):
                        self._apply_decision(decision, goal, None)
                    # Nothing plannable is a normal day for a run that is
                    # supposed to play the game: flip to the standing play
                    # order and keep going, so the character keeps moving
                    # instead of the run ending with the player idle. The
                    # user's quest stays on hold until the planner can express
                    # it again; the operator's Stop is the exit.
                    if self._play_fallback(before, goal):
                        continue
                    # An objective the policy cannot express is the same dead end as
                    # one it can only wait on: the operator retires it and takes the
                    # next. Ending here threw away a live session whose map had no
                    # exits and two other objectives ready (live 2026-10-29,
                    # dofus-05: "no action for goal ... moving on"). Bounded by
                    # RETIRE_LIMIT so a broken log cannot empty itself.
                    if self._retired < RETIRE_LIMIT:
                        qid = self._retire_stuck_objective(before)
                        if qid is not None:
                            self._retired += 1
                            logger.debug("[autopilot] the policy cannot express quest %s; "
                                  "retiring it for this run and taking the next "
                                  "objective" % qid)
                            continue
                    # Say why the run is ending. Left unset, the caller's default
                    # reports "goals exhausted" for a goal the policy could not
                    # express at all -- the opposite claim, since nothing was
                    # exhausted and objectives are still ready. Measured live
                    # 2026-11-12 (session a0d4c924): that run ended "goals
                    # exhausted" with three ready objectives and sixteen retired.
                    ended_because = ("the policy could not express %r: %s"
                                     % (goal, why))[:300]
                    logger.debug(f"[autopilot] no action for goal {goal!r}; moving on")
                    if not self._hinted:
                        self._hinted = True
                        logger.debug("[autopilot] the rule policy understands, for example: "
                              "'open inventory', 'list quests', 'farm', 'go to [4,-19]', "
                              "'sell all', 'scan hdv for <item>', 'join fight', 'stop'. "
                              "Anything else needs the encoder policy (--policy encoder).")
                    break

                # A read is not an action. `state.snapshot` is what the planner and
                # the thinking layer return when the thing they want has not happened
                # yet ("wait for the NPC", "wait for a map change", "wait for the
                # target to spawn", the scripted tutorial gate) and what every
                # controller recovery hint points at. Dispatching it as a step made
                # the wait look like work in three places at once: 3,010 of the
                # baseline's 4,287 steps were these reads, 3,005 of them scored
                # `advanced`, so the run's own success rate was mostly counting
                # looking -- and a policy trained on that corpus learns that looking
                # is the most reliable thing it can do. The loop already takes a
                # snapshot at the top of every iteration, so the directive carried no
                # information the next pass would not have anyway.
                #
                # Past MAX_CONSECUTIVE_WAITS the read is dispatched again, so a goal
                # with no action left in it stays a failure the loop can see rather
                # than turning into an unfalsifiable wait.
                if (call is not None and call.tool == "state.snapshot"
                        and self._consecutive_waits < MAX_CONSECUTIVE_WAITS):
                    if not self._hold_wait(goal, before):
                        ended_because = "stopped while waiting"
                        break
                    taken -= 1  # waiting is not one of the goal's directives
                    continue

                # The memory is asked before the world is: a call this context has
                # already refuted twice does not get a third round trip. This is the
                # one reader the store never had -- `_remembered_call` could veto a
                # *replay*, so a policy that chose the dead call itself was never
                # stopped by the record of its own failures.
                #
                # The refusal is not reported through `note_result`. That path is the
                # planner's account of what the *server* said, and it owns the
                # start-failure counting that retires a quest (see `_start_refused`);
                # a harness refusal filed there would retire a healthy quest because
                # our own memory said no. The planner still learns -- the line is on
                # every observation as `already_failed` -- and the controller gets the
                # row, which is the layer that changes the plan.
                veto = self._memory_veto(call, before)
                if veto:
                    self._emit(Step(index=self._index, goal=goal, tool=call.tool,
                                    args=dict(call.args), ok=False, error=veto,
                                    latency_ms=0.0, verdict="blocked", note=veto,
                                    session=self.session, source="memory"))
                    self._index += 1
                    logger.debug("[autopilot] %s" % veto)
                    decision = self.controller.on_step(
                        Verdict("blocked", 0.9, None, False, "memory"),
                        call.tool, False, veto, before, None)
                    self.controller.save()
                    self._emit_decision(decision, call, None, before, ok=False,
                                        error=veto)
                    if decision.action == "replan":
                        self._apply_decision(decision, goal, call)
                    # A veto is a hint the goal never asked for, so it does not spend
                    # one of the goal's directives -- the same rule the wait above
                    # follows, and the reason it matters is measured: on the first
                    # live run of this veto the refusals ate 6 of an 8-directive
                    # budget and the goal ended with three objectives still ready
                    # (dofus-01, 30d77686). The guard refusal below deliberately does
                    # not give the budget back, because that one means the plan is
                    # wrong; this one means only that the memory has an opinion.
                    taken -= 1
                    if self.interval:
                        _activate_observation(self, before)
                        _rest_owner(self, "step", self.interval, changed=False)
                    continue

                refusal = self.guard(call)
                if refusal:
                    self._emit(Step(index=self._index, goal=goal, tool=call.tool,
                                    args=dict(call.args), ok=False, error=refusal,
                                    latency_ms=0.0, verdict="blocked", note=refusal,
                                    session=self.session, source="guard"))
                    self._index += 1
                    logger.debug(f"[autopilot] {refusal}")
                    # A refusal is an outcome the policy must see. The planner only
                    # learns a claim was server-counted or a target unreachable if
                    # the refusal is reported back; before, it was dropped and the
                    # same call was chosen again on the next step.
                    reporter = getattr(self.runtime.policy, "note_result", None)
                    if reporter is not None:
                        try:
                            reporter(call.tool, False, refusal, before or {})
                        except Exception as exc:
                            # history must not kill a run
                            logger.debug("[autopilot] reporter failed: %s", exc)
                    decision = self.controller.on_step(
                        Verdict("blocked", 0.9, None, False, "guard"),
                        call.tool, False, refusal, before, None)
                    self.controller.save()
                    self._emit_decision(decision, call, None, before,
                                        ok=False, error=refusal)
                    if decision.action == "replan":
                        self._apply_decision(decision, goal, call)
                    # A guard refusal is deterministic: no recovery call can turn
                    # it into a yes, and the controller's recovery hint (a plain
                    # snapshot) would reset the refusal streak below. Let the
                    # planner choose again instead.
                    key = (f"{call.tool}|"
                           f"{json.dumps(call.args, sort_keys=True, ensure_ascii=False)}|"
                           f"{refusal}")
                    if self._refusals and self._refusals[-1] == key:
                        self._refusals.append(key)
                    else:
                        self._refusals = [key]
                    if len(self._refusals) < 3:
                        if self.interval:
                            _activate_observation(self, before)
                            _rest_owner(self, "step", self.interval, changed=False)
                        continue
                    # The same refused call three times in a row is a dead end:
                    # the report above did not change the plan. Retire the quest
                    # it belongs to and let the next plan pass choose another,
                    # instead of ending the whole run as a silent success.
                    self._refusals.clear()
                    if _tutorial_active(before):
                        logger.debug("[autopilot] the tutorial is holding this step open; "
                              "waiting instead of abandoning the goal")
                        self._tutorial_hold(_call_key(call), before)
                        self._report_hold(call)
                        self._hold_wait(goal, before)
                        continue
                    qid = self._retire_named_quest(call, before)
                    if qid is not None:
                        logger.debug(f"[autopilot] retiring quest {qid}; taking another")
                        continue
                    logger.debug(f"[autopilot] the guard refuses every route to {goal!r}; "
                          "moving on")
                    break

                # A call that made it past the guard ends any refusal streak.
                self._refusals.clear()
                if self.dry_run:
                    self._emit(Step(index=self._index, goal=goal, tool=call.tool,
                                    args=dict(call.args), ok=True, error=None,
                                    latency_ms=0.0, verdict="noop", note="dry run"))
                    logger.debug(f"[autopilot] would call {call.tool} {call.args}")
                    self._index += 1
                    key = _call_key(call)
                    self._recent.append(key)
                    del self._recent[:-32]
                    if len(self._recent) >= 3 and len(set(self._recent[-3:])) == 1:
                        logger.debug(f"[autopilot] dry run: {call.tool} repeats with nothing to change; "
                              f"moving on from {goal!r}")
                        break
                    if self.interval:
                        _activate_observation(self, before)
                        _rest_owner(self, "step", self.interval, changed=False)
                    continue

                started = time.perf_counter()
                self._step_mono = time.monotonic()
                _meta = (call.record_meta() if hasattr(call, "record_meta")
                         else getattr(call, "meta", None))
                _meta = dict(_meta) if isinstance(_meta, dict) else {}
                _meta["gate"] = self._gate.shadow(call.tool, call.args)
                result = self.runtime.executor.execute(
                    call.tool, call.args, instance=self.runtime.instance,
                    goal=goal, source="live", observation=before,
                    observation_age_ms=self._obs_age_ms,
                    observation_source=self._obs_source,
                    meta=_meta or None)
                self._measured_scan_inbound(getattr(result, "data", None))
                # Stop the clock before observing. `observe()` can cost seconds when
                # it has to ask a dead bridge, and counting that as the action's
                # latency made every step look slow for the wrong reason.
                latency_ms = (time.perf_counter() - started) * 1000.0
                # G126: the one production caller the planning stack was missing.
                # Observation only -- the tool call above is already fixed, and no
                # objective is injected into it.
                self._note_schedule(call, result, latency_ms, before)
                # CACA: every world-changing dispatch is a promise with its own
                # deadline, registered before the answer can arrive.
                self._commit_dispatch(call, before, goal)
                # The bridge returns the state immediately after the directive ran.
                # Adopt it: it is the one after-state available without a second
                # round trip. Calling observe() here handed back the pre-action
                # snapshot instead, so settle compared `before` with `before` and
                # every action looked inert.
                data = getattr(result, "data", None)
                snap = data.get("snapshot") if isinstance(data, dict) else None
                if isinstance(snap, dict) and snap:
                    snap = self._prepare_obs(snap)
                    adopt = getattr(self.runtime, "note_observation", None)
                    accepted = adopt(snap) if callable(adopt) else None
                    if accepted is False:
                        snap, age, _source = self.runtime.current_observation()
                        self._obs_age_ms, self._obs_source = age, "stale"
                    else:
                        self._obs_age_ms, self._obs_source = 0.0, "carried"
                    self._last_obs = snap
                    after = snap
                    self._sync_evidence_credit()
                else:
                    after = self.observe()
                # One successful press is enough to know which window an icon opens, so learn
                # it here rather than in a table somebody has to maintain.
                self._learn_menu_window(before, after, call)

                # Transport success is not game success. Keep the two apart: the
                # first says the bridge reached the page, the second says the game
                # accepted the action. The loop acts on the second.
                game_error = _game_error(result)
                step_ok = bool(result.ok) and game_error is None
                step_error = (game_error if game_error is not None
                              else (None if result.ok else str(result.error)))

                # No client window is not a failed step: it is the absence of an
                # environment. Wait for one to exist (the host opens a client, the
                # operator relaunches) rather than replanning into another doomed
                # directive — the settle poll and the retry ladder below would each
                # spend a round trip on a page that is not there. Checked before the
                # settle so a dead client cannot trigger a poll storm.
                if not step_ok and client_absent(step_error):
                    if not self._recover_world(str(step_error)[:80],
                                               trigger="client_absent"):
                        ended_because = (self._should_stop()
                                         or ("the client window is gone and did not come "
                                             "back (open an instance in DofusFarm)"))
                        break
                    continue

                # A walk is not finished when the call returns. Give the tools that move
                # the character, open a dialog or start a fight a moment to land before
                # judging them — otherwise every one of them scores `noop` and the loop
                # retries an action that is already in flight.
                completion_error = None
                self._outcome_action_id = None
                if step_ok and call.tool in SETTLE_TOOLS:
                    completion = self._await_completion(call, result, before, after)
                    after = completion.observation
                    if completion.status == "failed":
                        step_ok = False
                        step_error = completion_error = completion.error
                    reason = self._should_stop()
                    if reason:
                        self._append_log_line(_fast_dumps({
                            "kind": "action_interrupted", "session": self.session,
                            "index": self._index, "goal": goal, "tool": call.tool,
                            "args": dict(call.args), "ok": step_ok,
                            "completion": "unconfirmed", "reason": reason,
                            "latency_ms": latency_ms,
                            "obs_before": _compact(before), "obs_after": _compact(after),
                            "at": time.time(),
                        }) + b"\n")
                        return self._finish(reason)
                if call.tool not in READ_ONLY_TOOLS and call.tool not in LISTING_TOOLS:
                    self._think_until = time.monotonic() + self.think_s

                # A successful farm order is a standing state. In Auto mode hold
                # the goal instead of asking the scheduler again; an Order-mode
                # farm keeps its bounded step budget so it still finishes.
                if step_ok and call.tool == "farm.start" and self.max_steps <= 0:
                    self._farm_wait = True
                    self._farm_wait_since = time.time()
                    self._farm_wait_report = self._farm_wait_since
                    self._farm_progress = _farm_counters(
                        after if isinstance(after, dict) else {})
                    self._farm_progress_at = self._farm_wait_since
                    self._farm_objective = ((after or {}).get("objectives_completed")
                                            if isinstance(after, dict) else None)

                # A closed connection is not a failed step.
                #
                # When the game ends the session — a kick, a timeout, a login from
                # somewhere else — the page reloads and every directive after that answers
                # into a socket that no longer exists. Retrying looks identical to a
                # stubborn agent, and it keeps knocking on a server that just closed the
                # door.
                #
                # `connected` is not the signal: it stays true as long as the client's
                # connectionManager object exists, which it does at the login screen too.
                # Falling out of the world mid-run is: we were on a map, and now we are not.
                if isinstance(after, dict) and isinstance(before, dict):
                    reason = fell_out_of_world(before, after)
                    if reason is not None:
                        if not self._recover_world(reason or None):
                            ended_because = (self._should_stop()
                                             or ("the client left the world"
                                                 + (f" ({reason})" if reason else "")))
                            return self._finish(ended_because)
                        continue

                fight_estimate, fight_outcome = self._track_fight(before, after, tool=call.tool)
                self._record_interventions(after)
                self._record_dialog(call, before, after, result)

                v = self._verdict(result, before, after, call=call, latency_ms=latency_ms,
                                  completion_error=completion_error)
                verdict = v.verdict
                if getattr(self, "_gate3_measured", False):
                    try:
                        moved = changed_keys(before, after)
                        attributed, ambient = split_attribution(call.tool, moved)
                        delta = {"changed_keys": moved, "attributed_keys": attributed,
                                 "ambient_keys": ambient}
                        self._measured_flush(measured_decision_id, verdict, delta, activity=str(goal)[:80] if goal else "default")
                        # Flush any other probes that completed due to inbound messages.
                        for did in list(getattr(self, "_measured_pending", {}).keys()):
                            probe = getattr(self, "_measured_probes", {}).get(did)
                            if probe is not None and probe.is_complete():
                                self._measured_flush(did, verdict, delta, activity=str(goal)[:80] if goal else "default")
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("[autopilot] measured flush skipped: %s", exc)
                self._gate.observe(call.tool, call.args, verdict)
                self._note_self_improve(goal, call, bool(step_ok), verdict)
                # One settled transition -> at most one credited commitment.
                self._commit_resolve(before, after, verdict, result)
                if self._outcome_action_id is not None:
                    self.runtime.record_action_outcome(self._outcome_action_id, verdict, after)
                    self._sync_evidence_credit()
                else:
                    self._memory.observe(
                        context_signature(
                            before.get('current_objective') if isinstance(before, dict) else None,
                            before if isinstance(before, dict) else None),
                        call.tool, call.args, verdict)
                # Persist what was just learned before the next decision, not only at
                # exit: this loop is usually stopped by a kill or a stop file, and a
                # solution that only exists in a dead process is not a memory.
                if (self._index % MEMORY_SAVE_EVERY == 0
                        and getattr(self._memory, "_dirty", False)):
                    self._save_memory()

                # Report the outcome back to the policy. `note_result` existed and was
                # never called, so the planner's attempt history was always empty — it
                # could not tell a tool that had just failed from one it had never
                # tried, and any history feature trained on that would be a fiction.
                reporter = getattr(self.runtime.policy, "note_result", None)
                if reporter is not None:
                    # The refusal's own payload travels with the report. "no group here" and
                    # "groups here, no member readable" share one sentence and need opposite
                    # repairs (KNOWN_GAPS G7).
                    reported: Sequence[Any] = (call.tool, step_ok,
                                               str(step_error or verdict), after or {})
                    try:
                        if _accepts_detail(reporter):
                            reporter(*reported, getattr(result, "data", None))
                        else:
                            reporter(*reported)
                    except Exception as exc:
                        # policy history must not kill a run
                        logger.debug("[autopilot] reporter failed: %s", exc)

                note = ""
                dialog_decision = getattr(self.runtime.policy, "last_dialog_decision", None)
                if isinstance(dialog_decision, dict) and (before or {}).get("in_dialog"):
                    note = ("dialog_%s: %s" % (dialog_decision.get("status"),
                                               dialog_decision.get("reason")))
                if result.ok and call.tool in LISTING_TOOLS:
                    data = result.data if isinstance(result.data, dict) else {}
                    source = str(data.get("price_source") or "")
                    explicit = isinstance(call.args.get("price"), int)
                    if explicit or source:
                        # A listing is an intent, not income: record it as open and
                        # never as kamas earned. The price and where it came from
                        # travel with it, so a bad listing can be traced later.
                        self.open_listings.append({
                            "tool": call.tool,
                            "args": dict(call.args),
                            "price": data.get("price", call.args.get("price")),
                            "price_source": source or "explicit",
                            "at": time.time(),
                            "state": "open",
                        })
                        self._listing_total += 1
                        note = "listing_open: fill depends on a buyer, not on us"
                    else:
                        note = ("listing_unverified: the client did not report where the price "
                                "came from, so this is not counted as a listing")

                ensemble = None
                stack_record = getattr(self.runtime.policy, "last_stack", None)
                if isinstance(stack_record, dict) and stack_record:
                    ensemble = {
                        "mode": stack_record.get("mode"),
                        "active": bool(stack_record.get("active")),
                        "policy": stack_record.get("policy"),
                        "stack": stack_record.get("stack"),
                        "chosen": stack_record.get("chosen"),
                        "preempted": bool(stack_record.get("preempted")),
                        "all_inert": bool(stack_record.get("all_inert")),
                        "scores": [
                            {"tool": row.get("tool"),
                             "score": round(float(row.get("score") or 0.0), 6)}
                            for row in (stack_record.get("scores") or [])[:5]
                        ],
                    }

                step = Step(
                    index=self._index,
                    goal=goal,
                    tool=call.tool,
                    args=dict(call.args),
                    ok=step_ok,
                    error=step_error,
                    # The action's own latency, not the action plus the observation
                    # that followed it. Recomputed here it silently included the
                    # post-step snapshot, so a 200 ms query printed as 6 s.
                    latency_ms=latency_ms,
                    verdict=verdict,
                    promise=promise_state(call.tool, call.args, before, after),
                    residual_s=v.residual_s,
                    drift=v.drift,
                    session=self.session,
                    source=v.source,
                    observation_cell=_cell_of(after),
                    observation_map=_map_of(after),
                    obs_before=_compact(before),
                    obs_after=_compact(after),
                    fight_estimate=fight_estimate,
                    fight_outcome=fight_outcome,
                    ensemble=ensemble,
                    evidence=(None if step_ok else _failure_evidence(result)),
                    note=note,
                    why=str(_meta.get("why") or "")[:240],
                )
                self._emit(step)
                self._note_keep_alive(after)
                self._note_geometry(after)
                self._index += 1

                mark = "ok" if step_ok else "FAIL"
                # Say what came back, not just that it came back. Without this the
                # panel shows "inv.list ok advanced 165ms" forever and the user has
                # no way to tell a working query from a silent no-op.
                detail = _summarise(result)
                logger.debug(f"[autopilot] {self._index:3d} {call.tool:14s} {mark:4s} "
                      f"{verdict:8s} {step.latency_ms:6.0f}ms{detail}"
                      f"{'' if step_ok else '  ' + str(step_error)[:80]}")

                if self.on_step:
                    try:
                        self.on_step(step)
                    except Exception as exc:
                        # a UI callback must not kill the run
                        logger.debug("[autopilot] on_step callback failed: %s", exc)

                # ---- agent 2 decides what happens next ----------------------
                # First credit the previous decision with this outcome, then ask
                # for a new one. Without the credit step the strategy table never
                # learns which recovery works, and the controller degrades into a
                # counter that happens to have opinions.
                self._credit_pending(call, v)

                decision = self.controller.on_step(v, call.tool, step_ok, step_error,
                                                   before, after,
                                                   detail=getattr(result, "data", None),
                                                   args=dict(call.args))
                self._pending = decision
                self.controller.save()
                self._emit_decision(decision, call, result, after,
                                    ok=step_ok, error=step_error)

                outcome = self._apply_decision(decision, goal, call)
                if outcome == "abort":
                    break

                if not result.ok:
                    # A missing client is not a failed step. Retrying it three times and
                    # then retiring a quest is what the log showed: the window had closed,
                    # and the loop went on filing failures against a quest that had done
                    # nothing wrong, then abandoned the goal with "goals exhausted".
                    reason = str(result.error or "")
                    if "no client instance" in reason or "not reachable" in reason:
                        logger.debug("[autopilot] the client is gone: " + reason
                              + "; waiting for it to return instead of ending the session")
                        if not self._recover_world("client window closed"):
                            ended_because = "the client window closed"
                            break
                        logger.debug("[autopilot] the client is back; resuming")
                        continue

                    failures += 1
                    if failures >= self.consecutive_failure_limit:
                        logger.debug(f"[autopilot] {failures} failures in a row on {goal!r}; "
                              f"abandoning this goal")
                        break
                else:
                    failures = 0

                if (after or {}).get("in_fight"):
                    self._recent.clear()
                    self._action_noops.clear()
                    self._stall_since = self._index
                    _activate_observation(self, after)
                    _pause_owner(self, 1.0)
                    continue

                # Stall detection on world progress. Repeating the same call is only
                # one shape of a livelock; the commoner one here is the controller
                # cycling retry -> recover -> continue forever, where no call repeats
                # three times yet nothing is ever completed. `objectives_completed` is
                # the honest measure of whether the session is getting anywhere.
                #
                # While a tutorial step runs, "no progress" is the script's state,
                # not the quest's: the scenario holds the world still until its own
                # target is tapped. Retiring the quest then blamed the only live
                # quest for the tutorial's gate.
                tutorial_active = _tutorial_active(after)
                if tutorial_active and not self._tutorial_expired:
                    now = time.monotonic()
                    if not self._tutorial_since:
                        self._tutorial_since = now
                    elif now - self._tutorial_since > TUTORIAL_PATIENCE_S:
                        logger.debug("[autopilot] the tutorial step has not advanced in %.0fs; "
                              "it no longer counts as scripted patience"
                              % (now - self._tutorial_since))
                        self._tutorial_expired = True
                elif not tutorial_active:
                    self._tutorial_since = 0.0
                    self._tutorial_expired = False
                tutorial_active = tutorial_active and not self._tutorial_expired
                if (after or {}).get("in_dialog") or (before or {}).get("in_dialog"):
                    # Active dialog conversation is not a quest stall
                    self._stall_since = self._index
                    self._retire_repeats = 0
                    self._stall_unretired = 0
                prog = (after or {}).get("objectives_completed")
                if isinstance(prog, (int, float)):
                    if prog > self._best_progress:
                        self._best_progress = prog
                        self._stall_since = self._index
                        self._retire_repeats = 0
                        self._stall_unretired = 0
                    elif (not tutorial_active and self.max_steps <= 0
                          and self._index - self._stall_since >= self.stall_limit):
                        qid, reason = self._retire_with_budget(call, before)
                        if reason:
                            logger.debug("[autopilot] %s; ending the goal instead of looping" % reason)
                            ended_because = reason
                            break
                        self._stall_since = self._index
                        self._recent.clear()
                        self._action_noops.clear()

                # No-progress detection. A rule policy will happily pick the same
                # tool for the same goal forever; without this the loop burns the
                # whole budget repeating one scan. Three identical calls with no
                # world change means the goal is not reachable this way.
                key = _call_key(call)
                # A standing farm order is the one action whose no-op is hidden
                # by its own recovery snapshot. Count every settle tool by call
                # signature across interleaved reads; a snapshot that changes
                # nothing must not reset a navigation/quest no-op streak.
                track_action = call.tool in SETTLE_TOOLS
                if verdict == "advanced":
                    # A query that answered is a successful call, not a changed
                    # world, so it must not clear the no-progress streak. The read
                    # is not appended to `_recent` either -- it is not one of the
                    # calls the repeat bound is about.
                    #
                    # This binds only on non-settle actions: a settle tool's streak
                    # lives in `_action_noops`, which a read never touches because
                    # `track_action` is False for it. Over 5,849 recorded steps and
                    # 3,146 ok reads, 0 reads split a repeating non-settle pair --
                    # every repeat seen in practice was a settle tool. So this is a
                    # correctness guard, not a measured throughput fix.
                    if call.tool not in READ_ONLY_TOOLS:
                        self._recent.clear()
                        self._hold_key = None
                        self._hold_world = None
                        self._last_client_error = None
                        if track_action:
                            self._action_noops.pop(key, None)
                        # A real crossing (by any tool: a walk, a dialog teleport, a
                        # scripted step) restarts the decline count: the next dead map
                        # deserves its own budget.
                        _prev_map = flatten(before or {}).get("map_id")
                        _new_map = flatten(after or {}).get("map_id")
                        if (_prev_map is not None and _new_map is not None
                                and _prev_map != _new_map):
                            self._crossing_declines = 0
                else:
                    self._note_client_error(after)
                    if track_action:
                        self._action_noops[key] = self._action_noops.get(key, 0) + 1
                    self._recent.append(key)
                    del self._recent[:-32]
                    if call.tool == "nav.goto" and verdict == "noop":
                        self._crossing_declines += 1
                    if self._crossing_declines >= NAV_DECLINE_LIMIT:
                        here = flatten(after or {}) \
                            if after is not None else flatten(before or {})
                        logger.debug("[autopilot] %d crossings were sent and the map never "
                              "changed (map %s); this exit is scripted and not "
                              "available -- ending the run instead of re-asking"
                              % (self._crossing_declines, here.get("map_id")))
                        break
                    if (call.tool == "nav.goto" and verdict == "noop"
                            and _standing_on_exit(call.args, after)):
                        # The client is on the portal cell and the map did not change:
                        # the server declined the crossing, and re-asking from the same
                        # cell cannot produce a different answer.
                        self._dead_navs[key] = self._dead_navs.get(key, 0) + 1
                        if self._dead_navs[key] >= DEAD_TALK_TRIES:
                            logger.debug("[autopilot] nav.goto %s declined from cell %s %dx; "
                                  "holding the step"
                                  % ((call.args or {}).get("direction"),
                                     flatten(after or {}).get("cell"),
                                     self._dead_navs[key]))
                            self._tutorial_hold(key, before)
                            self._report_hold(call)
                            self._hold_wait(goal, before)
                            continue
                    if (call.tool == "quest.advance" and verdict == "noop"
                            and (call.args or {}).get("npc_id") is not None
                            and (call.args or {}).get("reply") is None
                            and not (after or {}).get("in_dialog")
                            and (payload_of(result).get("via")
                                 in ("talked", "walk_then_talk"))):
                        # The packet went out and no dialog followed it. Three tries
                        # is the general no-op allowance; a talk has a stronger
                        # witness, so it gets one, then the step is held like any
                        # other scripted wait.
                        self._dead_talks[key] = self._dead_talks.get(key, 0) + 1
                        if self._dead_talks[key] >= DEAD_TALK_TRIES:
                            logger.debug("[autopilot] %s opened no dialog %dx; the server is "
                                  "not answering this talk, holding the step"
                                  % (call.tool, self._dead_talks[key]))
                            self._tutorial_hold(key, before)
                            self._report_hold(call)
                            self._hold_wait(goal, before)
                            continue
                    repeated = (len(self._recent) >= 3
                                and len(set(self._recent[-3:])) == 1)
                    streak = self._action_noops.get(key, 0) if track_action else 0
                    if repeated or streak >= 3:
                        if streak >= 3 and not repeated:
                            logger.debug(f"[autopilot] no progress: {call.tool} no-op 3x "
                                  "(read-only recoveries ignored)")
                        else:
                            logger.debug(f"[autopilot] no progress: {call.tool} repeated 3x "
                                  "with no change")
                        if tutorial_active:
                            # The plan is waiting on the scripted step (a dialog
                            # reply list that has not arrived, an NPC animation).
                            # Retiring the quest or abandoning the goal here turns
                            # the tutorial's timing into a lost session -- but this
                            # used to clear its own counters and re-dispatch the same
                            # call forever, which is how one session spent half its
                            # steps on 119 identical no-ops. Wait as a wait, on a
                            # clock, and stop when the clock says enough.
                            logger.debug("[autopilot] the tutorial is holding this step open;"
                                  " waiting instead of retiring the quest")
                            self._recent.clear()
                            self._action_noops.clear()
                            self._stall_since = self._index
                            self._tutorial_hold(key, before)
                            self._report_hold(call)
                            self._hold_wait(goal, before)
                            continue
                        # Retire the quest and take another, instead of ending the
                        # session. An objective that never moves is usually one this
                        # build cannot do at all (an area, a craft, an NPC that is
                        # elsewhere); the next quest may be fine. `_retire_with_budget`
                        # bounds itself (RETIRE_REPEAT_LIMIT, `_stall_unretired`), so
                        # this is safe on a bounded run too -- and a bounded run is the
                        # only kind the host starts. Gating it on `max_steps <= 0` meant
                        # every run with a step budget abandoned the goal on the third
                        # identical no-op and reported "goals exhausted" (measured live
                        # 2026-11-12, session 9e886397: 12 steps, three objectives still
                        # ready, four of those steps memory refusals).
                        qid, reason = self._retire_with_budget(call, before)
                        if reason:
                            logger.debug("[autopilot] %s; ending the goal instead of looping"
                                  % reason)
                            ended_because = reason
                            break
                        if qid is not None:
                            self._recent.clear()
                            self._action_noops.clear()
                            continue
                        logger.debug(f"[autopilot] abandoning {goal!r}")
                        ended_because = ("no progress: %s repeated 3x and no quest "
                                         "could be retired for it" % call.tool)
                        break

                if self._note_read_streak(call, goal, after) == "break":
                    ended_because = self._read_stop_reason or "stopped while waiting"
                    break

                # A goal that produced a real world change is done; repeating it
                # would just re-list the same item.
                #
                # A query counts as done after one successful call too: "open
                # inventory" asked to *see* the inventory, and it was seen. Without
                # this the loop re-read the same list for the whole step budget,
                # which is what "the AI does nothing" looked like from outside.
                # In Order mode ("open the inventory") a successful read IS the
                # goal, so it ends the run. In Auto mode the goal is a standing
                # instruction and a read is a recovery — breaking here meant one
                # `state.snapshot` after one noop ended the whole session, which is
                # exactly what "the AI does nothing" looked like.
                if verdict == "advanced" and (call.tool in LISTING_TOOLS
                                              or call.tool in READ_ONLY_TOOLS):
                    if self.max_steps > 0:
                        break

                # A floor on the step rate, because this loop can run unattended for
                # hours. With interval 0 (the panel's default) it would issue
                # directives as fast as the client answers, which is not how a person
                # plays and is a good way to get an account flagged. 0.35 s is still
                # far faster than a human and invisible to the game.
                #
                # The floor is a period, not a sleep: the time the directive and its
                # settle already took counts against it, so a slow action adds no
                # idle wait on top. A step that changed the world stays at the floor;
                # a run of no-ops backs off toward 1.5 s instead of hammering the
                # same dead end. Either way the request rate never rises.
                _activate_observation(self, after)
                floor = self.interval if self.interval > 0 else 0.35
                spent = max(0.0, time.monotonic() - getattr(self, "_step_mono", 0.0))
                _rest_owner(self, "step", floor, max(floor, min(1.5, floor * 3.0)),
                            changed=(verdict == "advanced"), spent=spent)

            # end per-goal loop (bounded in Order mode, unbounded in Auto mode)
        return self._finish(ended_because)

    # -- teardown ------------------------------------------------------------

    def stop_client(self) -> None:
        """Leave the client in a safe state. Best effort, never raises."""
        if self.dry_run:
            return
        try:
            self.runtime.executor.execute("safe.stop", {}, instance=self.runtime.instance,
                                          source="live")
        except Exception as exc:
            # never raises
            logger.debug("[autopilot] stop_client failed: %s", exc)

    def _acquire_run_lock(self) -> bool:
        """Become the only loop driving this instance, or stand down.

        The old lock was a plain file write: two loops (the host's own
        `run_autopilot` and the brain daemon's per-instance thread) each wrote it,
        each considered itself the owner, and both drove the same client. The live
        evidence is fight 900 on 2026-10-28: two `fight_outcome` rows for one fight,
        127 ms apart, one per writer. An OS advisory lock is what makes "one
        instance, one driver" true across processes, and a lock left by a dead
        process is not held, so a crashed loop does not wedge the slot.
        """
        name = str(getattr(self.runtime, "instance", None) or "default")
        safe = safe_instance_key(name)
        # `object.__new__` offline shims predate the constructor field; retain
        # their local lock path while production pilots use shared app data.
        path = getattr(self, "_instance_lock_path", None)
        if path is None:
            path = self.log_path.parent / ("autopilot.%s.lock" % safe)
        path = Path(path)
        handle = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(path, "a+")
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps({"session": self.session, "pid": os.getpid(),
                                     "instance": name, "started": time.time()}))
            handle.flush()
        except OSError:
            if handle is not None:
                try:
                    handle.close()
                except OSError as exc:
                    logger.debug("[autopilot] Handle close failed, continuing: %s", exc)
            return False
        self._lock_handle = handle
        self._lock_path = path
        return True

    def _write_lock(self) -> None:
        """Mark that a loop owns the account.

        The idle trainer refuses to touch the CPU or the artifacts while this
        exists: training during a live run is how you get a half-updated model and
        a ban in the same afternoon.
        """
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            lock = self.log_path.parent / "autopilot.lock"
            lock.write_text(json.dumps({"session": self.session,
                                        "pid": os.getpid(),
                                        "started": time.time()}), encoding="utf-8")
            self._lock_path_global = lock
        except OSError:
            self._lock_path_global = None

    def _clear_lock(self) -> None:
        handle = getattr(self, "_lock_handle", None)
        if handle is not None:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError as exc:
                logger.debug("[autopilot] lock unlock failed: %s", exc)
            try:
                handle.close()
            except OSError as exc:
                logger.debug("[autopilot] handle close failed: %s", exc)
            self._lock_handle = None
        # Production lock files must keep a stable inode: another process may
        # already have opened it while waiting, and unlinking would let a third
        # process create and lock a different inode under the same path. Tiny
        # offline shims made with `object.__new__` use private temp directories;
        # preserve their historical cleanup contract.
        if getattr(self, "_instance_lock_path", None) is None:
            try:
                if getattr(self, "_lock_path", None) is not None:
                    self._lock_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("[autopilot] lock path unlink failed: %s", exc)
        try:
            if getattr(self, "_lock_path_global", None) is not None:
                self._lock_path_global.unlink(missing_ok=True)
        except OSError as exc:
            logger.debug("[autopilot] global lock path unlink failed: %s", exc)

    def _warn_if_no_bridge(self) -> None:
        """Wait for the capture browser when requested, then fail closed."""
        from agent.bridge import bridge_port, reachable, state_dir

        wait_s = max(0.0, float(os.environ.get("AUTOPILOT_BRIDGE_WAIT_S", "0") or 0))
        deadline = time.monotonic() + wait_s
        while not reachable():
            if time.monotonic() >= deadline:
                break
            time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
        if reachable():
            return
        port = bridge_port()
        msg = (
            "[autopilot] FATAL: no client bridge answering on 127.0.0.1:%d.\n"
            "[autopilot]   The app publishes its port to %s;\n"
            "[autopilot]   a stale file means the app is not running, or its bridge never bound.\n"
            "[autopilot]   A port held by another process is the usual cause: the bridge logs\n"
            "[autopilot]   '[AGENT] directive bridge listening on ...' when it binds.\n"
            "[autopilot]   Refusing to run: every directive would fail and the run would look like it finished."
            % (port, state_dir() / "bridge_port.txt")
        )
        print(msg)
        logger.debug(msg)
        raise SystemExit(3)
    BRAIN_FINAL_STATES = ("reused", "started", "no_interpreter")

    def _ensure_brain(self, reason: str = "startup") -> None:
        """Make the trained combat brain reachable, and record whether it was.

        The page asks ``127.0.0.1:8891/v1/combat/decide`` for every fight turn and, when
        nothing answers, marks the brain down and plays the turn with a hardcoded
        heuristic. Measured over the recorded corpus: 388 in-fight observations, every
        one of them heuristic, and one warm-up row for the learned policy. So a run
        cannot say "the learned policy fought for me" unless something started the
        server -- and cannot say it afterwards either, which is what this row is for.

        A brain that dies mid-run is a component failure like any other: the page keeps
        playing with its fallback, and this gets one bounded retry per fight start
        rather than none or infinitely many.

        ``preflight`` is the real-session switch: a run constructed without it is the
        regression gate's synthetic loop, which must not leave a detached server process
        behind on the developer's machine.
        """
        if self.brain_mode == "off" or not self.preflight:
            return
        if self._brain.get("state") in self.BRAIN_FINAL_STATES:
            return
        now = time.time()
        if now - self._brain_try_at < self.brain_retry_s:
            return
        self._brain_try_at = now
        self._brain_attempts += 1
        state, detail = ensure_brain(dry_run=self.dry_run)
        row: Dict[str, Any] = {"kind": "brain", "session": self.session,
                               "when": reason, "mode": self.brain_mode,
                               "state": state, "attempt": self._brain_attempts}
        for key in ("model", "pid", "cmd", "reason", "waited_s"):
            if detail.get(key) is not None:
                row[key] = detail[key]
        self._brain = row
        self._append_log_line(_fast_dumps(row))
        if state == "started":
            logger.debug(f"[autopilot] combat brain started (pid {row.get('pid')}): "
                  f"{row.get('model')}")
        elif state == "reused":
            logger.debug(f"[autopilot] combat brain already answering: {row.get('model')}")
        elif state == "dry_run":
            logger.debug("[autopilot] dry run: the combat brain was left untouched")
        else:
            logger.debug(f"[autopilot] no combat brain ({state}: {str(row.get('reason'))[:90]})"
                  " -- fights are played by the page's hardcoded fallback")

    @staticmethod
    def _bridge_alive() -> bool:
        """Whether the bridge is currently alive."""
        return _bridge_alive()

    @staticmethod
    def _world_screen(obs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Name the screen the world wait is looking at."""
        return _world_screen(obs)

    @staticmethod
    def _screen_text(screen: Optional[Dict[str, Any]]) -> str:
        """Format screen info as text."""
        return _screen_text(screen)

    @staticmethod
    def _login_banned(obs: Optional[Dict[str, Any]]) -> bool:
        """Whether the page's login screen is refusing this account for good."""
        return _login_banned(obs)

    @staticmethod
    def _login_lockout(obs: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """The page's login cooldown once it has escalated past a slow server."""
        return _login_lockout(obs)

    @staticmethod
    def _farm_allowed(goal: str, obs: Optional[Dict[str, Any]]) -> bool:
        """A quests prompt may farm only to gather a delivery item."""
        return _farm_allowed(goal, obs)

    def _require_world(self, fresh: bool = False) -> bool:
        """Wait until the character is in the game world, then start.

        The client stays *connected* at character selection. There is no map, no
        cell and no NPC, so every directive answers ok and changes nothing — the
        loop then burns its budget, decides the plan is stuck, and exits 0. That
        is indistinguishable from a broken agent, and it is the state this
        project spent a night debugging.

        Being at the login screen when the AI is switched on is a wait, not an
        end, and the wait presses the guest login itself a bounded number of times
        (live 2026-10-29: a session that ended back at the guest screen parked the
        loop for 90+ minutes because `session.login` is not a policy tool). The
        page's own guard is still the authority: inside a "Server busy" cooldown it
        refuses the press, so this cannot become a login stampede. There is no
        deadline here; the wait ends when a map appears, when the operator stops
        the run, or when the client stops answering.
        """
        if self.dry_run:
            return True
        waiting_since = time.time()
        last_report = waiting_since
        announced = False
        self._last_world_screen = None
        self._last_login_cooldown = None
        login = getattr(self, "_world_login", None)
        if not isinstance(login, dict):
            login = {"tries": 0, "next_at": 0.0, "max": 3, "spacing": 20.0}
        # Character selection is a separate screen with a separate action: the
        # client holds the last character but no map, and entering the world is a
        # CharacterSelectionMessage, not the guest form. A fall-out that lands
        # there used to wait out the whole budget (live 2026-10-29: 751.8 s,
        # recovered: false) because only the guest form was ever pressed.
        enter = getattr(self, "_world_enter", None)
        if not isinstance(enter, dict):
            enter = {"tries": 0, "next_at": 0.0, "max": 3, "spacing": 20.0}
        # The budgets belong to one wait: a session that falls out twice gets a
        # fresh (still bounded) pair, otherwise the second dropout could never be
        # answered. `_recover_world` calls this once per fall-out, so resetting on
        # a returned world is per-fall-out, not per-loop-iteration.
        login["tries"] = 0
        login["next_at"] = 0.0
        enter["tries"] = 0
        enter["next_at"] = 0.0
        self._world_login = login
        self._world_enter = enter
        while True:
            pressed = False
            reason = self._should_stop()
            if reason:
                logger.debug("[autopilot] stopping while waiting for the world: %s (last screen: %s)"
                      % (reason, _screen_text(getattr(self, "_last_world_screen", None))))
                return False
            # A recovery wait must not trust the snapshot from before the kick:
            # it can still say in_world=true for a session that is already gone.
            obs = self.observe(max_age_ms=-1.0 if fresh else OBS_FRESH_MS)
            screen = _world_screen(obs)
            self._last_world_screen = screen
            if not self._check_identity(obs):
                logger.debug("[autopilot] stopping: " + str(self._should_stop()))
                return False
            # A permanent ban is not a wait and not a retry: the page refuses every
            # pressed login for good, and each press is another auth attempt. Only a
            # per-slot reset (a fresh guest) changes the answer, so say that and end
            # instead of parking the loop in front of a popup that cannot change.
            if self._login_banned(obs):
                block = obs.get("login") if isinstance(obs, dict) else None
                text = block.get("text") if isinstance(block, dict) else None
                logger.debug("[autopilot] the login screen reports a permanent ban (%s); "
                      "ending the run -- reset this slot for a fresh guest"
                      % str(text or "no text")[:160])
                return False
            cooldown = obs.get("login_cooldown") if isinstance(obs, dict) else None
            if isinstance(cooldown, dict):
                self._last_login_cooldown = cooldown
            # An escalated cooldown is a slot lockout, not a slow login. The page
            # backs off 10 min at the first refused guest press and an hour from
            # the second on (live 2026-10-29: "Server busy", 3527 s left), and a
            # silent "still waiting for the world" line for that hour is the
            # "server busy keeps coming back" report. Name it and end; the daemon
            # status and the recovery row carry the reason.
            lockout = _login_lockout(obs)
            if lockout:
                logger.debug("[autopilot] the guest login is locked out (%s; %.0f min left "
                      "after %s refused attempts); ending the run -- wait out the "
                      "cooldown or reset this slot for a fresh guest"
                      % (str(lockout.get("reason") or "no reason")[:120],
                         float(lockout.get("remaining_s") or 0) / 60.0,
                         lockout.get("fails")))
                return False
            pos = obs.get("position") if isinstance(obs, dict) else None
            map_id = pos.get("map_id") if isinstance(pos, dict) else None
            if isinstance(obs, dict) and obs and obs.get("in_world") is not False \
                    and map_id not in (None, 0):
                if announced:
                    logger.debug("[autopilot] the character is in the world; starting")
                return True
            # A stale snapshot with no bridge behind it is a closed client, not a
            # slow login; waiting there would park the run forever.
            if self._obs_source != "call" and not self._bridge_alive():
                logger.debug("[autopilot] the client stopped answering while waiting for "
                      "the world; stopping")
                return False
            now = time.time()
            character = obs.get("character") if isinstance(obs, dict) else None
            at_login = (isinstance(obs, dict) and obs.get("in_world") is False
                        and not (isinstance(character, dict) and character.get("name")))
            # The same halt on the character-selection screen: `in_world` is false
            # but the client still holds the last character, so `at_login` is false
            # and no press happens. The client's own play action there is
            # `selectCharacter(id)`, which sends exactly this message.
            at_selection = (isinstance(obs, dict) and obs.get("in_world") is False
                            and isinstance(character, dict)
                            and bool(character.get("name")))
            if at_selection and enter["tries"] < enter["max"] and now >= enter["next_at"]:
                enter["tries"] += 1
                enter["next_at"] = now + enter["spacing"]
                pressed = True
                selected = character.get("id")
                bound = getattr(self, "_identity", None)
                if isinstance(bound, dict) and bound.get("id"):
                    selected = bound.get("id")
                args = {"target": "character"}
                try:
                    if selected is not None and int(selected) > 0:
                        args["character_id"] = int(selected)
                except (TypeError, ValueError) as exc:
                    logger.debug("[autopilot] character_id parse failed: %s", exc)
                logger.debug("[autopilot] at character selection; entering the world as %s "
                      "(%d/%d)" % (selected, enter["tries"], enter["max"]))
                try:
                    press = self.runtime.executor.recovery_call(
                        "session.login", args,
                        instance=getattr(self.runtime, "instance", None))
                    logger.debug("[autopilot] enter-world press -> ok=%s %s"
                          % (press.ok, str(press.error or "")[:160]))
                except Exception as exc:  # noqa: BLE001 - a press must not end the wait
                    logger.debug("[autopilot] enter-world press failed: %s" % exc)
            if login["tries"] < login["max"] and now >= login["next_at"] and at_login:
                login["tries"] += 1
                login["next_at"] = now + login["spacing"]
                pressed = True
                logger.debug("[autopilot] at the login screen; pressing a guarded guest "
                      "login (%d/%d)" % (login["tries"], login["max"]))
                try:
                    press = self.runtime.executor.recovery_call(
                        "session.login", {"target": "guest"},
                        instance=getattr(self.runtime, "instance", None))
                    logger.debug("[autopilot] login press -> ok=%s %s"
                          % (press.ok, str(press.error or "")[:160]))
                except Exception as exc:  # noqa: BLE001 - a press must not end the wait
                    logger.debug("[autopilot] login press failed: %s" % exc)
            if not announced:
                logger.debug("[autopilot] the character is not in the world yet (login "
                      "screen or loading); waiting until a map appears [%s]"
                      % _screen_text(screen))
                announced = True
                last_report = now
            elif now - last_report >= self.world_report_s:
                logger.debug("[autopilot] still waiting for the world (%ds, %s; login %d/%d, "
                      "enter %d/%d); log in and stand on a map"
                      % (int(now - waiting_since), _screen_text(screen),
                         login["tries"], login["max"], enter["tries"], enter["max"]))
                last_report = now
            # A press is the one moment the screen is expected to change, so poll
            # at the short end of the channel right after it; a quiet wait backs
            # off to `world_poll_s`, which is the cadence this loop had.
            floor = min(1.0, self.world_poll_s)
            _rest_owner(self, "world", floor, self.world_poll_s, changed=pressed)

    def _play_fallback(self, before: Optional[Dict[str, Any]], goal: str) -> bool:
        """Let the AI make the goal when quest mode is unplannable.

        The user asked for the AI to play: the character runs through the map,
        discovers and moves, and quests become the priority only when the user
        puts one in the prompt. Instead of replaying a fixed standing order,
        the AI derives its own goal from the world it is given -- it picks a
        transition target, an NPC or an interactive element to approach; when
        nothing is offered, it moves to its own goal (a cell on the current
        map). Nothing is emitted when the world is not available yet.
        """
        obs = before or {}
        if _goal_mode(goal) not in ("quest", "auto") or not obs.get("in_world"):
            return False
        call = self._ai_quest_advance(obs) or self._ai_makes_goal(obs, goal)
        # A proposal is not a completed action. The next loop pass applies the
        # same guards, executor, completion wait and verifier as every other call.
        # Recording success here used to consume the budget without dispatching
        # anything, and replaced an unrelated order's failure with a fake step.
        self._forced_call = call
        self._forced_reason = "the AI proposed an action while the policy had no call"
        return True

    @staticmethod
    def _ai_quest_advance(obs: Dict[str, Any]) -> Optional[ToolCall]:
        """Try the quest the user's prompt holds, when the policy is silent.

        The prompt has priority but is on hold until something can act: the
        observation carries the active quest and the catalog, so when the
        policy has nothing to say, advance the active quest on the NPC the
        next step of the catalog names. The vendor's `quest.advance` is the
        only door, and it is how the plan was expressed before.
        """
        cur = obs.get("current_objective") or {}
        quest_id = cur.get("quest_id")
        if not isinstance(quest_id, int):
            return None
        step_id = cur.get("step_id")
        for row in (obs.get("quests_catalog") or []):
            if row.get("id") != quest_id:
                continue
            for step in (row.get("steps") or []):
                if step.get("id") != step_id:
                    continue
                for obj in (step.get("objectives") or []):
                    if obj.get("type_id") != 1:  # QuestObjectiveGoToNpc
                        continue
                    npc = (obj.get("params") or {}).get("parameter0")
                    if isinstance(npc, int):
                        return ToolCall("quest.advance", {"quest_id": quest_id, "npc_id": npc})
        return None

    @staticmethod
    def _ai_makes_goal(obs: Dict[str, Any], goal: str) -> ToolCall:
        """Pick a movement target the AI makes from what the world offers.

        Order of preference: a map transition/exit the character can reach,
        then an NPC or interactive element to approach, then the player's
        current cell -- the AI's own goal, not a canned standing order.
        """
        mi = obs.get("map_info") or {}
        for row in ((mi.get("transition") or {}).get("outgoing") or [])[:8]:
            if not isinstance(row, dict):
                continue
            for key in ("cell", "target_cell", "to_cell"):
                cell = row.get(key)
                if isinstance(cell, int):
                    return ToolCall("nav.goto", {"cell": cell}, goal)
            for key in ("map_id", "mapId"):
                if isinstance(row.get(key), int):
                    return ToolCall("nav.goto", {"cell": row.get(key)}, goal)
        for key in ("npcs", "interactives", "mounts"):
            for obj in (mi.get(key) or [])[:8]:
                if not isinstance(obj, dict):
                    continue
                cell = obj.get("cell")
                if isinstance(cell, int):
                    return ToolCall("nav.goto", {"cell": cell}, goal)
        pos = obs.get("position") or {}
        cell = pos.get("cell")
        if isinstance(cell, int):
            return ToolCall("nav.goto", {"cell": cell}, goal)
        return ToolCall("farm.start", {}, goal)

    def _wait_for_window(self) -> bool:
        """Wait until the host has a client window again.

        `_require_world` decides from a snapshot, and with no page there is no new
        snapshot — the runtime's carried one still says the character is standing on a
        map, so asking it "are we in the world?" answers yes and the wait would exit
        instantly, straight back into the same doomed directive. That is a hot loop, not
        a recovery. The host's own count is the only honest signal here, and it costs no
        game packet.

        Like the login wait there is no deadline: the operator opens a window when they
        can. It ends on a window, on the stop file, or on a host that stopped answering.
        """
        if self.dry_run:
            return True
        from agent.bridge import client_count

        started = time.time()
        last_report = started
        announced = False
        while True:
            if self._should_stop():
                return False
            count = client_count()
            if count is None and not self._bridge_alive():
                logger.debug("[autopilot] the host stopped answering; ending the run")
                return False
            if count:
                if announced:
                    logger.debug("[autopilot] %d client window(s) open again after %.1f s"
                          % (count, time.time() - started))
                return True
            now = time.time()
            if not announced:
                logger.debug("[autopilot] no client window is open; waiting for one "
                      "(open an instance in DofusFarm)")
                announced = True
            elif now - last_report >= 30.0:
                logger.debug("[autopilot] still waiting for a client window (%.0f s)"
                      % (now - started))
                last_report = now
            _rest_owner(self, "window", 1.0, 1.0)

    def _recover_world(self, reason: Optional[str] = None,
                       trigger: str = "fell_out") -> bool:
        """Wait for a kicked/reloaded client instead of ending the run.

        A kick, relogin or connection reset returns the page to the login screen;
        sending more directives into it only repeats the failure. The same wait
        used before the first step is correct here too, and after the world
        returns the queue of no-ops and a stale farm/fight wait must be cleared
        so the next decision starts from the new session.

        The wait is measured and logged, because "recovery success" is a baseline
        number rather than an assumption: how many times the session had to be
        rescued, how long each rescue took, and whether it came back at all.
        """
        lead = ("the client window is gone" if trigger == "client_absent"
                else "the client left the world mid-run")
        logger.debug("[autopilot] %s%s; waiting for it to come back"
              % (lead, f" (reason: {reason})" if reason else ""))
        started = time.time()
        self._prepared_obs = None
        self._last_world_screen = None
        # With no window the snapshot cannot answer anything, so the presence check
        # comes first; for a kick or a reload the page exists and answers, and only
        # the world is missing.
        present = self._wait_for_window() if trigger == "client_absent" else True
        recovered = present and self._require_world(fresh=True)
        waited = round(time.time() - started, 1)
        self._recoveries += 1
        if recovered:
            self._recoveries_ok += 1
            self._recovery_wait_s += waited
        self._append_log_line(_fast_dumps({
            "kind": "recovery",
            "session": self.session,
            "trigger": trigger,
            "reason": (str(reason or "")[:120] or None),
            "recovered": bool(recovered),
            "waited_s": waited,
            "screen": getattr(self, "_last_world_screen", None),
            "login_cooldown": getattr(self, "_last_login_cooldown", None),
            "at": time.time(),
        }) + b"\n")
        if not recovered:
            logger.debug("[autopilot] the world did not come back after %.1f s (last screen: %s)"
                  % (waited, _screen_text(getattr(self, "_last_world_screen", None))))
            return False
        logger.debug("[autopilot] the world is back after %.1f s; resuming" % waited)
        self._recent.clear()
        self._action_noops.clear()
        self._gate.clear()
        self._stall_since = self._index
        self._farm_wait = False
        self._farm_wait_since = None
        self._farm_wait_report = 0.0
        self._fight_wait_since = None
        self._fight_wait_report = 0.0
        self._fight_arm_at = 0.0
        self._forced_call = None
        self._prepared_obs = None
        return True

    def _retire_with_budget(self, call: Any,
                            before: Optional[Dict[str, Any]]) -> Tuple[Optional[int], Optional[str]]:
        """Retire the quest a stuck step was about, or say why the goal must end.

        Both stall paths need the same arithmetic: a quest retired once and chosen again
        is the policy ignoring its skip, and retiring it again on the next window is a
        cycle. The reason is returned rather than raised so the caller can end the goal
        with a sentence a log reader can act on.
        """
        qid = self._retire_named_quest(call, before)
        if qid is None:
            self._stall_unretired += 1
            if self._stall_unretired >= RETIRE_REPEAT_LIMIT:
                return None, ("%d stall windows without progress and no quest to "
                              "retire" % self._stall_unretired)
            return None, None
        if qid in self._retired_qids:
            self._retire_repeats += 1
        else:
            self._retired_qids.add(qid)
            self._retire_repeats = 1
        if self._retire_repeats >= RETIRE_REPEAT_LIMIT:
            return qid, ("quest %s stayed chosen after %d retirements"
                         % (qid, self._retire_repeats))
        logger.debug(f"[autopilot] {self.stall_limit} steps without progress; "
              f"retiring quest {qid} and taking another")
        return qid, None

    def _retire_named_quest(self, call: Any, before: Optional[Dict[str, Any]]) -> Optional[int]:
        """Retire the quest a stuck call was about, not just the first active one.

        A start loop on a quest that never becomes active (584) used to retire the
        only quest that *was* active (3841): the dead start stayed in the curriculum
        and was chosen again on the next plan pass, so the loop outlived the quest it
        had wrongly blamed.
        """
        qid = None
        try:
            raw = (getattr(call, "args", None) or {}).get("quest_id")
            if raw is not None:
                qid = int(raw)
        except (TypeError, ValueError):
            qid = None
        if qid is None:
            # The policy knows which quest its last plan was for. The active list
            # does not: it is ordered by the game, and taking its first entry
            # retired the tutorial quest (3841) because a start loop for a
            # different quest had stalled. Never guess from that list.
            try:
                raw = getattr(self.runtime.policy, "current_quest", None)
                if raw is not None:
                    qid = int(raw)
            except (TypeError, ValueError):
                qid = None
        skipper = getattr(self.runtime.policy, "skip", None)
        if skipper is None or qid is None:
            return None
        skipper(qid)
        return qid

    def _note_client_error(self, after: Any) -> None:
        """Print a refusal the client itself reported, once per new message.

        The page captures what the client writes to its error channel. Until it
        did, a talk the server refused and a talk that simply changed nothing
        looked identical: the loop retried both. This only speaks; the decision
        stays with the planner until the texts have been read live.
        """
        rows = (after or {}).get("client_errors") if isinstance(after, dict) else None
        if not isinstance(rows, list) or not rows:
            return
        newest = rows[-1] if isinstance(rows[-1], dict) else None
        text = str((newest or {}).get("text") or "")
        if not text or text == self._last_client_error:
            return
        self._last_client_error = text
        # The loop's own log is the desktop host's stdout; `logger.debug` was invisible
        # to the run's log reader, which is the whole point of reporting the refusal.
        print("[autopilot] the client reported: %s" % text, flush=True)

    def _tutorial_hold(self, key: str, obs: Any) -> bool:
        """True while patience with one scripted step still has time left.

        The clock is per action signature, not per loop: a new call is a new question
        to the world and gets its own window, and a step that moves resets it. The
        bound exists because the alternative was a wait that never ended -- the same
        directive every 0.35 s until the step budget or a human did.
        """
        now = time.time()
        if key != self._hold_key:
            self._hold_key = key
            self._hold_world = _world_sig(obs)
            self._hold_started_at = now
            return True
        if (now - self._hold_started_at) < TUTORIAL_HOLD_S:
            return True
        # Patience expires into a longer patience, not into an exit. A loop that ends
        # stops sending directives, the page's keep-alive gate closes with it, and the
        # same client timer that started this logs the character out ten minutes
        # later -- so quitting on a stuck step trades a stalled session for a dead
        # one. Retrying the step once per window keeps the session in world and the
        # retry rate bounded (was 119 identical directives in one session).
        self._hold_started_at = now
        self._hold_world = _world_sig(obs)
        self._hold_cycles += 1
        return True

    def _report_hold(self, call: Any) -> None:
        """Say it once per window, not once per pass.

        The count is the point: `hold_cycles` turns "the run was 40 minutes long" into
        "the run spent 13 windows waiting on one scripted step", which is the
        difference between a slow character and a stuck one.
        """
        if self._hold_cycles and self._hold_cycles != getattr(self, "_hold_reported", -1):
            self._hold_reported = self._hold_cycles
            logger.debug("[autopilot] step %s has not moved for %ds; staying in world and "
                  "retrying once per window (cycle %d)"
                  % (call.tool, TUTORIAL_HOLD_S, self._hold_cycles))

    def _holding(self, call: Any, obs: Any) -> bool:
        """True while this exact call is on a patient timeout.

        The hold is per call signature AND per world state: as soon as anything the
        step depends on moves -- map, cell, the active objective, an open dialog --
        the same call is a different question and may be asked again at once. Without
        the world half, a hold would keep waiting through progress it should act on.
        """
        if self._hold_key is None or self._hold_key != _call_key(call):
            return False
        if self._hold_world != _world_sig(obs):
            self._hold_key = None
            self._hold_world = None
            return False
        return (time.time() - self._hold_started_at) < TUTORIAL_HOLD_S

    def _note_read_streak(self, call: Any, goal: str, obs: Any) -> str:
        """Count consecutive reads; answer "keep", "act" or "break".

        A planner read is turned into a wait while the wait counter is under its
        bound, so a dispatched read means either the plan asked for one on a healthy
        loop or the counter overflowed. Either way a run of them is the loop looking
        without acting: live 2026-10-29, four runs of 8, 9, 11 and 12 identical
        `state.snapshot` steps in one 239-step session. Action resets the count.

        The escalation is bounded separately, because an escalation that finds
        nothing used to restart the streak and answer "keep" -- a metronome, not a
        bound. See READ_ESCALATION_LIMIT for the run that measured it.
        """
        if str(getattr(call, "tool", "") or "") not in READ_ONLY_TOOLS:
            self._read_streak = 0
            self._read_escalations = 0
            return "keep"
        self._read_streak += 1
        if self._read_streak < READ_STREAK_LIMIT:
            return "keep"
        self._read_streak = 0
        logger.debug("[autopilot] %d reads in a row with no action between them;"
              " looking for something to do" % READ_STREAK_LIMIT)
        forced = self._next_real_action(goal, obs)
        if forced is None:
            self._read_escalations += 1
            if self._read_escalations >= READ_ESCALATION_LIMIT:
                self._read_stop_reason = (
                    "no progress: %d reads in a row and %d searches of the board "
                    "found no action for %r" % (READ_STREAK_LIMIT,
                                                self._read_escalations, goal))[:300]
                logger.debug("[autopilot] %s; ending the goal instead of reading again"
                      % self._read_stop_reason)
                return "break"
            if not self._hold_wait(goal, obs):
                self._read_stop_reason = "stopped while waiting"
                return "break"
            return "keep"
        self._read_escalations = 0
        self._consecutive_waits = 0
        self._forced_call = ToolCall(tool=forced.tool, args=dict(forced.args),
                                     goal=goal)
        self._forced_reason = forced.why
        logger.debug("[autopilot] the reads had nothing new; trying %s %s (%s)"
              % (forced.tool, forced.args, forced.why))
        return "act"

    def _next_real_action(self, goal: str, obs: Any) -> Any:
        """The first proposed call that is not a read and passes the goal gate.

        Shared by the wait escalation and the read streak: both reach the same
        conclusion ("this plan has nothing new to say") and must not answer it with
        another read. Live 2026-10-29: every escalation inside a 467-pass wait
        proposed farm.start, the quest gate refused it, and the cycle repeated ~11
        times because the refusal only reset the wait counter.
        """
        idle = READ_ONLY_TOOLS | LISTING_TOOLS
        for _ in range(ESCALATE_TRIES):
            candidate = self.thinking.propose(goal, obs, self.steps[-8:], None)
            if candidate is None:
                break
            if candidate.tool in idle or candidate.tool == "-":
                continue
            if candidate.tool == "farm.start" and not self._farm_allowed(goal, obs):
                continue
            return candidate
        # The board search came back empty. Settle whatever the ledger proposed last time against
        # the observation we now hold -- `record` compares the objective before and after, so an
        # action that changed the world without moving this objective refutes the belief -- then
        # ask for the next untried one. This is the layer the wait loop never had: G98 spent 306
        # passes on a bag objective with two items unequipped, because nothing remembered that the
        # menu press had already been tried and had proved nothing.
        return self._ledger_call(goal, obs)

    def _ledger_call(self, goal: str, obs: Any) -> Any:
        """Settle the last hypothesis and offer the next untried one, or None.

        Called from two places: the wait escalation (as a last resort) and the *first* wait, so a
        "no action" state asks the ledger before spending 40 passes on it. The second caller is the
        point: measured 2026-11-06, the ledger was wired but never consulted, because the only path
        to it ran at the 40-wait bound -- which is exactly the sitting-still behaviour it exists to
        remove.
        """
        if self.ledger is None or not isinstance(obs, dict):
            return None
        try:
            if self._ledger_pending is not None:
                rec, hyp, before = self._ledger_pending
                self._ledger_pending = None
                # The step's own verdict, so a refusal ("the server completes this objective")
                # refutes at once instead of costing three noop attempts -- but only when that
                # step actually ran *this* hypothesis. Measured 2026-11-06: the claim was credited
                # with `advanced` because a different action advanced an objective between the
                # proposal and the next consultation, which teaches the ledger a false success.
                last = self.steps[-1] if self.steps else None
                # Tool *and* args: a planner claim and the ledger's claim are both
                # `quest.advance`, so the name alone still let the planner's success be credited
                # to the ledger's hypothesis (measured 2026-11-06: the claim scored `advanced`
                # from a step that asked a different NPC).
                ran_args = dict(getattr(last, "args", {}) or {})
                ran_it = (str(getattr(last, "tool", "") or "") == hyp.tool
                          and all(ran_args.get(k) == v for k, v in dict(hyp.args).items()))
                # `reason` carries the refusal's own sentence when there is one, which is what
                # lets the ledger learn a fact ("this objective type is completed by the server")
                # instead of Python holding a rule about objective types.
                self.ledger.record(rec, hyp, before, obs,
                                   verdict=str(getattr(last, "verdict", "") or "")
                                   if ran_it else "noop",
                                   reason=str(getattr(last, "error", "") or "") if ran_it else "")
            rec = self.ledger.sync(obs)
            hyp = self.ledger.next_hypothesis(rec, obs) if rec is not None else None
            if hyp is not None:
                self._ledger_pending = (rec, hyp, obs)
                return ToolCall(tool=hyp.tool, args=dict(hyp.args), goal=goal)
        except Exception as exc:  # noqa: BLE001 - a ledger fault must not stop the loop
            logger.debug("[autopilot] objective ledger skipped: %s: %s" % (type(exc).__name__, exc))
        return None

    @staticmethod
    def _quest_data_pending(obs: Any) -> bool:
        """In the world with no quest block at all -- a snapshot taken too early."""
        return _quest_data_pending(obs)

    def _hold_wait(self, goal: str, before: Any) -> bool:
        """Spend time, not a step, on a wait the policy asked for.

        Returns True to keep the run going. The wait is still visible -- a `kind:
        "wait"` row with the reason and how many passes it has taken -- and it keeps
        the two things a dispatched wait had: the same cadence (so the planner's own
        wait counters, which are calibrated in passes, still mean the same wall-clock
        amount) and the same kick detection (a wait at the login screen is a recovery,
        not a spin).

        What it no longer does is produce a step row, a verdict, or a reward: those
        were what turned 3,010 lookups into apparent success.
        """
        self._waits += 1
        self._consecutive_waits += 1
        reason = self._forced_reason or "the policy had no action to take"
        self._forced_reason = ""
        thought = None
        if self._consecutive_waits == 1 and self._forced_call is None:
            # Nothing to do is not the same as nothing to try. Ask the objective ledger first:
            # it remembers what has already been tried for this objective and refutes what failed,
            # so the answer here is the next untried thing rather than the 40-pass wait.
            ledger_thought = self._ledger_call(goal, before)
            if ledger_thought is not None:
                self._forced_call = ledger_thought
                self._consecutive_waits = 0
                logger.debug("[autopilot] ledger: %s %s instead of waiting"
                      % (ledger_thought.tool, ledger_thought.args))
        if self._consecutive_waits == MAX_CONSECUTIVE_WAITS:
            # Reaching the bound is the strongest signal the loop has that this goal has
            # no action left in it -- the shape of the baseline's 1,581-pass run. Before
            # spending a doomed round trip on that, ask the layer that searches the
            # current board for an interaction nobody has tried in this scene. Only a
            # real action counts as an answer: a read back would reset the streak and
            # double the spin. When it has nothing left this falls through to the plain
            # overflow read, so the escalation cannot become its own loop.
            thought = self._next_real_action(goal, before)
            if thought is None:
                self._dead_windows += 1
                if self._dead_windows >= DEAD_WINDOW_LIMIT:
                    # Ending the run throws away a session that is still alive: the
                    # character stood on a map with no exits, its NPCs already asked
                    # and two other objectives waiting (live 2026-10-29, dofus-05).
                    # Retiring the objective the run cannot move is what the operator
                    # does next, and the planner has `skip` for it. Bounded, so a
                    # broken plan cannot retire the whole log in one run.
                    if self._retired < RETIRE_LIMIT:
                        qid = self._retire_stuck_objective(before)
                        if qid is not None:
                            self._retired += 1
                            self._dead_windows = 0
                            self._consecutive_waits = 0
                            logger.debug("[autopilot] %d full wait windows had no action for "
                                  "quest %s; retiring it for this run and taking the "
                                  "next objective" % (DEAD_WINDOW_LIMIT, qid))
                            return True
                    # The grace this file declared and never spent: `IDLE_WINDOW_LIMIT`
                    # and `self._idle_windows` existed, were reset in two places, and
                    # were read in none -- so a run with objectives still pending ended
                    # on the fourth dead window exactly like one with nothing left. The
                    # standing rule is that a failure is not the end of a run; this is
                    # where that rule is bounded. Each window is MAX_CONSECUTIVE_WAITS
                    # passes, so the extra life is minutes, it is logged, and it is
                    # spent only while there is a quest the run could still move.
                    if self._idle_windows < IDLE_WINDOW_LIMIT and _work_remains(before):
                        self._idle_windows += 1
                        self._dead_windows = 0
                        self._consecutive_waits = 0
                        logger.debug("[autopilot] %d dead windows with objectives still "
                              "pending; idle window %d/%d before the run gives up"
                              % (DEAD_WINDOW_LIMIT, self._idle_windows,
                                 IDLE_WINDOW_LIMIT))
                        return True
                    logger.debug("[autopilot] %d full wait windows ended with nothing to do "
                          "(%d passes, %s); ending the run -- the step needs a human "
                          "or a new plan" % (self._dead_windows, self._consecutive_waits,
                                             reason))
                    return False
            else:
                self._dead_windows = 0
                self._idle_windows = 0
        self._append_log_line(_fast_dumps({
            "kind": "wait",
            "session": self.session,
            "goal": goal,
            "reason": reason,
            "consecutive": self._consecutive_waits,
            "escalated": thought.tool if thought is not None else None,
            "in_dialog": bool((before or {}).get("in_dialog"))
            if isinstance(before, dict) else None,
            "at": time.time(),
        }) + b"\n")
        if self._consecutive_waits == 1 or self._consecutive_waits % 30 == 0:
            logger.debug("[autopilot] wait x%d: %s" % (self._consecutive_waits, reason))
        if thought is not None:
            self._consecutive_waits = 0
            self._forced_call = ToolCall(tool=thought.tool, args=dict(thought.args),
                                         goal=goal)
            self._forced_reason = thought.why
            logger.debug("[autopilot] the wait had no action left; trying %s %s (%s)"
                  % (thought.tool, thought.args, thought.why))
        if not self.dry_run:
            # A dry run has no world to wait for, and ten fast passes must not turn
            # into seconds of sleeping on the way to a `--steps 8` smoke test.
            _activate_observation(self, before)
            _pause_owner(self, max(WAIT_POLL_S, self.interval))
            self._last_step_at = time.time()
        # A wait can outlive the session it was waiting inside. Without this the loop
        # would keep asking the policy for an action on a page that is back at the
        # login screen, and the scheduler would never see the kick it is supposed to
        # recover from: no step is dispatched here, so the post-step check never runs.
        # A wait that keeps reading a dead bridge is covered by the bound instead --
        # the next dispatched step takes the transport path and its own recovery.
        fresh = self.observe(record=False)
        left = fell_out_of_world(before, fresh)
        if left is not None:
            recovered = self._recover_world(left or None, trigger="wait_fell_out")
            if recovered:
                # The count measured a wait inside a session that has ended; the new
                # world gets its own budget.
                self._consecutive_waits = 0
            return recovered
        return True

    def _retire_stuck_objective(self, obs: Any) -> Optional[int]:
        """Retire the quest whose objective this run cannot move.

        The planner's `skip` is the same primitive the operator's "retire" path
        uses; the autopilot only calls it after whole windows of no action, so a
        slow step cannot retire a healthy quest. None when there is nothing to
        name or no policy that can skip.
        """
        policy = getattr(self.runtime, "policy", None)
        skip = getattr(policy, "skip", None)
        if skip is None or not isinstance(obs, dict):
            return None
        obj = obs.get("current_objective")
        if not isinstance(obj, dict):
            return None
        try:
            qid = int(obj.get("quest_id"))
        except (TypeError, ValueError):
            return None
        try:
            skip(qid)
        except Exception:  # noqa: BLE001 - a policy that cannot skip is not a crash
            return None
        return qid

    def _record_dialog(self, call: Any, before: Any, after: Any,
                       result: Any = None) -> None:
        """Pair a dialog reply with the page it produced.

        The ranker's *primary* signal is quest-objective token overlap, and on the 1,547
        open dialogs in the recorded corpus it scored 0.0 on every single one: all 1,524
        choices came from the question tie-break or from a page with one reply. Nothing in
        any log says whether the reply it picked moved the conversation, so criterion (4)
        -- replace the heuristic where data supports it -- has no data to support it. The
        pairing exists for one step and then is thrown away; this writes it down.

        Only dialog actions produce a row (a reply index, an explicit close, or an
        accepted offer), so the cost is one row per talk attempt -- 110 in an entire
        baseline session-set.

        The dispatch fields matter more than they look. The recorded corpus replays one
        page 87 times against a single reply whose server id is 41457, and the wire log
        shows the *server* answering that id with `LeaveDialogMessage`: the conversation
        ends, the loop re-opens it, and `outcome` alone reads as "the ranker picked badly".
        `reply_id` (which id went on the wire), `via` (which object answered), `dispatch_ok`
        and `ended_by` are what separate "we ended it", "the server ended it" and "nothing
        was sent" -- and `objective_type` is the feature that says whether any reply could
        have validated the objective in the first place.
        """
        args = getattr(call, "args", None)
        if not isinstance(args, dict):
            return
        chose = args.get("reply")
        accepted = args.get("accept") is True
        if chose is None and not args.get("close") and not accepted:
            return
        if not isinstance(before, dict) or not isinstance(after, dict):
            return
        db = before.get("dialog")
        if not isinstance(db, dict) or not db.get("open"):
            return
        da = after.get("dialog")
        da = da if isinstance(da, dict) else {}
        if not da:
            outcome = "unknown"        # no dialog block came back: it says nothing
        elif not da.get("open"):
            outcome = "closed"
        elif da.get("message") == db.get("message"):
            outcome = "same page"
        else:
            outcome = "advanced"
        asked = "accept" if accepted else ("close" if chose is None else int(chose))
        # A dialog that is gone after a reply we did not ask to close was ended by the
        # game, not by us. Without this split, `closed` flatters the agent: it looks like
        # a completed exchange, and the loop re-opens the same page believing it moved.
        ended_by = None
        if outcome == "closed":
            ended_by = ("accept" if accepted
                        else ("asked" if asked == "close" else "after_reply"))
        data = getattr(result, "data", None)
        data = data if isinstance(data, dict) else {}
        self._dialogs += 1
        if outcome == "same page":
            self._dialog_stalls += 1
        kn = before.get("knowledge")
        kn = kn if isinstance(kn, dict) else {}
        tracker = before.get("current_objective")
        tracker = tracker if isinstance(tracker, dict) else {}
        # The ranker's own features, kept with the outcome: a row without the scores that
        # produced the choice is a log line, not a training pair.
        decision = getattr(getattr(self.runtime, "policy", None),
                           "last_dialog_decision", None)
        decision = decision if isinstance(decision, dict) else {}
        replies = db.get("replies")
        replies = replies if isinstance(replies, list) else []
        self._append_log_line(_fast_dumps({
            "kind": "dialog",
            "session": self.session,
            "index": self._index,
            "quest_id": args.get("quest_id"),
            "objective_id": kn.get("objective_id") or tracker.get("objective_id"),
            "objective_type": kn.get("type_id", tracker.get("type_id")),
            "npc_id": db.get("npc_id"),
            "name_id": db.get("name_id"),
            "page": str(db.get("message") or "")[:120],
            "replies": [str(r.get("text") or "")[:80]
                        for r in replies[:8] if isinstance(r, dict)],
            "asked": asked,
            "reply_text": str(args.get("reply_text") or "")[:80],
            "reply_id": data.get("reply_id"),
            "via": data.get("via"),
            "accepted_offer": bool(data.get("accepted_offer")),
            "dispatch_ok": bool(getattr(result, "ok", True)),
            "error": None if getattr(result, "error", None) is None
                     else str(result.error)[:120],
            "reason": decision.get("reason"),
            "scores": decision.get("scores")[:8] if isinstance(
                decision.get("scores"), list) else [],
            "outcome": outcome,
            "ended_by": ended_by,
            "page_after": str(da.get("message") or "")[:120] if da.get("open") else None,
            # Which read the outcome was measured against. The corpus reconstruction
            # (G23) found every multi-reply pair in the old logs labelled from an
            # observation read *before* the answer, which makes `same page` mean
            # nothing; a label is only as good as the state it was compared against.
            "after_source": getattr(self, "_obs_source", "unknown"),
            "at": time.time(),
        }) + b"\n")

    def _credit_pending(self, call: Any, verdict: Any) -> None:
        """Score the held repair decision -- but only against a step that could
        have moved the world.

        Every recovery hint this project issues is `state.snapshot`, and the verifier
        rightly scores a successful read as `advanced`: a lookup that returns data did
        what was asked. Feeding *that* back as the reward for the repair measures the
        probe instead of the repair. On the live baseline it produced 348 successes in
        348 attempts for `incomplete:recover` and 145 of 145 for `stale_state:recover`,
        while the same decisions credited against the next real action scored 28 of 348
        and 0 of 145. A table trained on the first number learns "always recover", which
        is not a recovery policy, it is a tautology.

        So a read leaves the decision pending; the credit lands on the first step that
        could have changed something, and a decision nothing answers within
        `PENDING_CREDIT_STEPS` reads is dropped rather than guessed at.
        """
        if self._pending is None:
            return
        if str(getattr(call, "tool", "") or "") in READ_ONLY_TOOLS:
            self._pending_age += 1
            if self._pending_age > PENDING_CREDIT_STEPS:
                self._pending = None
                self._pending_age = 0
            return
        outcome_id = getattr(self, "_outcome_action_id", None)
        credit_options, experience_options = {}, {}
        if outcome_id is not None:
            belief = self.runtime.evidence.belief(outcome_id)
            verdict = belief["verdict"] if belief and belief["status"] == "confirmed" else None
            credit_options = {"outcome_id": outcome_id}
            experience_options = {"outcome_id": outcome_id,
                                  "revision": belief["revision"] if belief else 0}
        self.controller.observe_outcome(self._pending, verdict, **credit_options)
        self._note_experience(self._pending, verdict, **experience_options)
        self._pending = None
        self._pending_age = 0

    def _learn_menu_window(self, before: Any, after: Any, call: Any) -> None:
        """Which window did that press open? Record it, so the planner stops guessing.

        `ui.tap` reports `open_before` and `open_windows`, so the pair a menu key opens is
        observable in one step. The planner keeps the table; this only notices and persists.
        Two conditions keep it honest: the press must have *changed* something (a disabled
        icon returns `changed: false` and opens nothing), and exactly one window may have
        appeared -- if two did, this press did not name the pair and nothing is learned.
        """
        if str(getattr(call, "tool", "") or "") != "ui.tap":
            return
        args = dict(getattr(call, "args", {}) or {})
        menu = args.get("menu")
        if not menu or not isinstance(after, dict) or not isinstance(before, dict):
            return
        before_windows = {str(w) for w in (before.get("open_windows") or [])}
        after_windows = {str(w) for w in (after.get("open_windows") or [])}
        opened = [w for w in (after_windows - before_windows) if w]
        if len(opened) != 1:
            return
        policy = getattr(self.runtime, "policy", None)
        learn = getattr(policy, "learn_menu_window", None)
        if not callable(learn):
            return
        try:
            if not learn(str(menu), opened[0]):
                return
        except Exception as exc:  # noqa: BLE001 - learning must never stop the loop
            logger.debug("[autopilot] menu-window learning skipped: %s: %s"
                  % (type(exc).__name__, exc))
            return
        logger.debug("[autopilot] learned: menu %r opens window %r" % (menu, opened[0]))
        self._remember_menu_window(str(menu), opened[0])

    def _remember_menu_window(self, menu: str, window: str) -> None:
        """Persist the pair, so the next start does not have to rediscover it."""
        store = getattr(getattr(self.runtime, "executor", None), "store", None)
        if store is None:
            return
        try:
            store.remember("menu_window", menu, window, source="observed")
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] menu-window fact not stored: %s: %s"
                  % (type(exc).__name__, exc))

    def _seed_menu_windows(self) -> int:
        """Adopt the pairs earlier sessions learned, before the first press."""
        store = getattr(getattr(self.runtime, "executor", None), "store", None)
        policy = getattr(self.runtime, "policy", None)
        load = getattr(policy, "load_menu_windows", None)
        if store is None or not callable(load):
            return 0
        try:
            facts = {str(f.key): f.value for f in store.find("menu_window")}
            adopted = int(load(facts) or 0)
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] menu-window seed skipped: %s: %s"
                  % (type(exc).__name__, exc))
            return 0
        if adopted:
            logger.debug("[autopilot] adopted %d menu-window fact(s) from the knowledge base"
                  % adopted)
        return adopted

    def _learn_surface_labels(self, observation: Any) -> int:
        """Learn the client's own names for its menu icons.

        `state.snapshot.menu_icons` is `[{key, label}]` read from the page's own
        menu bar, so the label is published data, not an assertion. The planner
        matches objective text against these labels before its English seed; that
        is what makes a French objective work without a French table in Python.
        """
        if not isinstance(observation, dict):
            return 0
        icons = observation.get("menu_icons")
        if not isinstance(icons, list):
            return 0
        policy = getattr(self.runtime, "policy", None)
        learn = getattr(policy, "learn_surface_label", None)
        if not callable(learn):
            return 0
        learned = 0
        for icon in icons:
            if not isinstance(icon, dict):
                continue
            key, label = icon.get("key"), icon.get("label")
            if not key or not label:
                continue
            try:
                if not learn(label, key):
                    continue
            except Exception as exc:  # noqa: BLE001 - learning must never stop the loop
                logger.debug("[autopilot] menu-label learning skipped: %s: %s"
                      % (type(exc).__name__, exc))
                continue
            self._remember_surface_label(str(label), str(key))
            learned += 1
        if learned:
            logger.debug("[autopilot] learned %d menu label(s) from the client" % learned)
        return learned

    def _remember_surface_label(self, label: str, menu: str) -> None:
        store = getattr(getattr(self.runtime, "executor", None), "store", None)
        if store is None:
            return
        try:
            store.remember("surface_label", label, menu, source="observed")
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] menu-label fact not stored: %s: %s"
                  % (type(exc).__name__, exc))

    def _seed_surface_labels(self) -> int:
        """Adopt the labels earlier sessions learned, before the first plan."""
        store = getattr(getattr(self.runtime, "executor", None), "store", None)
        policy = getattr(self.runtime, "policy", None)
        load = getattr(policy, "load_surface_labels", None)
        if store is None or not callable(load):
            return 0
        try:
            facts = {str(f.key): f.value for f in store.find("surface_label")}
            adopted = int(load(facts) or 0)
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] menu-label seed skipped: %s: %s"
                  % (type(exc).__name__, exc))
            return 0
        if adopted:
            logger.debug("[autopilot] adopted %d menu label(s) from the knowledge base"
                  % adopted)
        return adopted

    def _policy_choose(self, goal: Any, observation: Any, tools: Any,
                       objective: Optional[Dict[str, Any]] = None) -> Any:
        """Call the policy with §C context when it accepts it.

        The planner's own ``choose`` takes ``objective``; a hand-built test shim
        may not. A shim is a shape, not a behaviour, so falling back to the
        three-argument call is exact, while swallowing any other TypeError would
        hide a real defect inside the policy.
        """
        choose = self.runtime.policy.choose
        takes = getattr(self, "_policy_takes_objective", None)
        if objective is None or takes is False:
            return choose(goal, observation, tools)
        try:
            call = choose(goal, observation, tools, objective=objective)
            self._policy_takes_objective = True
            return call
        except TypeError as exc:
            if "objective" not in str(exc):
                raise
            self._policy_takes_objective = False
            return choose(goal, observation, tools)

    def _commit_ledger(self) -> Any:
        """The commitment ledger, built on first use.

        Lazy so a hand-built `Autopilot.__new__` shim (several tests use one)
        and an import fault can never stop a run.
        """
        ledger = getattr(self, "commitments", None)
        if ledger is not None:
            return ledger
        try:
            from agent.commitment_ledger import CommitmentLedger

            ledger = CommitmentLedger(max_items=8)
        except Exception as exc:  # noqa: BLE001 - credit is never worth a crash
            logger.debug("[autopilot] commitment ledger unavailable: %s", exc)
            return None
        self.commitments = ledger
        return ledger

    # -- Gate 3 measured capture --------------------------------------------

    def _measured_enabled(self) -> bool:
        return bool(getattr(self, "_gate3_measured", False) and getattr(self, "_measured_logger", None) is not None)

    def _measured_ingest_inbound(self, msg: Any, t_recv: Optional[float] = None) -> None:
        """Inbound Primus/message hook: feed all open QuestAdvanceProbes."""
        if not getattr(self, "_gate3_measured", False):
            return
        probes = getattr(self, "_measured_probes", None)
        if not probes or not isinstance(msg, dict):
            return
        now = t_recv if t_recv is not None else time.monotonic()
        for probe in list(probes.values()):
            try:
                if probe.is_complete(now):
                    continue
                probe.on_message(msg, t_recv=now)
            except Exception as exc:  # noqa: BLE001 - probe hook must not break routing
                logger.debug("[autopilot] measured probe ingest skipped: %s", exc)

    def _measured_scan_inbound(self, obj: Any, t_recv: Optional[float] = None, _depth: int = 0) -> None:
        """Defensively scan observation/result payloads for inbound game messages."""
        if not getattr(self, "_gate3_measured", False) or obj is None or _depth > 6:
            return
        if isinstance(obj, dict):
            if "_messageType" in obj:
                self._measured_ingest_inbound(obj, t_recv=t_recv)
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    self._measured_scan_inbound(v, t_recv=t_recv, _depth=_depth + 1)
        elif isinstance(obj, list):
            for v in obj:
                if isinstance(v, (dict, list)):
                    self._measured_scan_inbound(v, t_recv=t_recv, _depth=_depth + 1)
        if _depth == 0:
            self._measured_flush_completed()

    def _measured_build_target(self, obs: Dict[str, Any], goal: Any, call: Any) -> Dict[str, Any]:
        target: Dict[str, Any] = {}
        if isinstance(goal, dict):
            target.update(goal)
        elif isinstance(goal, str) and goal:
            target["goal"] = goal
        if isinstance(call, ToolCall):
            target.setdefault("action", call.tool)
            target.setdefault("tool", call.tool)
            args = dict(call.args or {})
            target.setdefault("args", args)
            target.setdefault("kind", {
                "quest.advance": "quest",
                "farm.start": "farm",
                "fight.join": "fight",
                "nav.goto": "nav",
            }.get(call.tool, "action"))
            for k in ("quest_id", "questId", "step_id", "stepId", "objective_id", "objectiveId",
                      "npc_id", "npcId", "map_id", "mapId", "cell_id", "cellId", "expected_reply_ids"):
                if k in args and args[k] is not None:
                    target.setdefault(k, args[k])
        if isinstance(obs, dict):
            for k in ("quest_id", "questId", "step_id", "stepId", "objective_id", "objectiveId",
                      "map_id", "mapId"):
                if target.get(k) is None and obs.get(k) is not None:
                    target[k] = obs.get(k)
            cur = obs.get("current_objective")
            if isinstance(cur, dict):
                for k in ("quest_id", "questId", "step_id", "stepId", "objective_id", "objectiveId",
                          "npc_id", "npcId", "map_id", "mapId"):
                    if target.get(k) is None and cur.get(k) is not None:
                        target[k] = cur.get(k)
        return target

    def _measured_open_probe(self, decision_id: str, obs: Dict[str, Any], target: Dict[str, Any]) -> None:
        if not getattr(self, "_gate3_measured", False):
            return
        try:
            from agent.quest_probe import QuestAdvanceProbe

            pre = target if isinstance(target, dict) else {}
            dialog_open = None
            if isinstance(obs, dict):
                d = obs.get("dialog")
                if isinstance(d, dict):
                    dialog_open = bool(d.get("open"))
                elif "in_dialog" in obs:
                    dialog_open = bool(obs.get("in_dialog"))
            probe = QuestAdvanceProbe(
                decision_id=decision_id,
                t_dispatch=time.monotonic(),
                expected_quest_id=self._coerce_int(pre.get("quest_id") or pre.get("questId")),
                expected_objective_id=self._coerce_int(pre.get("objective_id") or pre.get("objectiveId")),
                pre_dialog_open=dialog_open,
                pre_npc_in_area=pre.get("npc_in_area") if isinstance(pre.get("npc_in_area"), bool) else None,
                pre_objective_done=pre.get("objective_done") if isinstance(pre.get("objective_done"), bool) else None,
            )
            self._measured_probes[decision_id] = probe
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] measured probe open skipped: %s", exc)

    @staticmethod
    def _coerce_int(value: Any) -> Optional[int]:
        try:
            if value is None or value == "":
                return None
            return int(value)
        except (TypeError, ValueError):
            return None

    def _measured_decision(self, obs: Dict[str, Any], goal: Any, call: Optional[ToolCall]) -> tuple[Optional[ToolCall], Optional[Any], str]:
        """Gate 3 measured decision: enrich target, select_action(ranker_disabled=True), open probe."""
        decision_id = uuid.uuid4().hex[:16]
        base_call = call if isinstance(call, ToolCall) else ToolCall("state.snapshot", {}, goal=str(goal) if goal is not None else None)
        target = self._measured_build_target(obs, goal, base_call)
        enricher = getattr(self, "_target_enricher", None)
        if enricher is not None:
            try:
                enricher.enrich(target)
            except Exception as exc:  # noqa: BLE001
                logger.debug("[autopilot] target enrich skipped: %s", exc)

        try:
            from agent.policy_loop import select_action
            from agent.state_seeker import state_seeking_fallback
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] measured policy modules unavailable: %s", exc)
            return call, None, decision_id

        candidates: List[Dict[str, Any]] = []
        if isinstance(call, ToolCall):
            candidates.append({"tool": call.tool, "args": dict(call.args or {})})
        for alt in ({"tool": "state.snapshot", "args": {}},
                    {"tool": "ui.close_window", "args": {}},
                    {"tool": "quest.advance", "args": dict(base_call.args or {}) if base_call.tool == "quest.advance" else {}}):
            if not any(a.get("tool") == alt.get("tool") and a.get("args") == alt.get("args") for a in candidates):
                candidates.append(alt)

        def _ranker_fn(_rel_feats: Dict[str, Any], legal: List[Dict[str, Any]]) -> List[tuple[Dict[str, Any], float]]:
            return [(c, 0.0) for c in legal]

        try:
            decision_result = select_action(
                obs=obs or {},
                target=target,
                candidates=candidates,
                ranker_fn=_ranker_fn,
                fallback_fn=state_seeking_fallback,
                last_failure_class=self._measured_last_failure_class,
                steps_since_world_change=self._measured_steps_since_world_change,
                ranker_disabled=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] measured select_action failed: %s", exc)
            return call, None, decision_id

        chosen = decision_result.chosen if isinstance(getattr(decision_result, "chosen", None), dict) else {}
        tool = str(chosen.get("tool") or base_call.tool)
        args = dict(chosen.get("args") or {}) if isinstance(chosen.get("args"), dict) else dict(base_call.args or {})
        measured_call = ToolCall(tool=tool, args=args, goal=getattr(base_call, "goal", goal), meta=getattr(base_call, "meta", None), why=getattr(base_call, "why", None))

        if tool == "quest.advance":
            self._measured_open_probe(decision_id, obs or {}, target)

        self._measured_decision_index += 1
        self._measured_pending[decision_id] = {
            "decision_id": decision_id,
            "seq": self._measured_decision_index,
            "state": obs or {},
            "target": target,
            "decision_result": decision_result,
            "call": measured_call,
            "goal": goal,
            "opened_at": time.time(),
        }
        return measured_call, decision_result, decision_id

    def _measured_flush(self, decision_id: Optional[str], verdict: str, delta: Dict[str, Any], activity: str = "default") -> None:
        if not self._measured_enabled() or not decision_id:
            return
        pending = getattr(self, "_measured_pending", {}).pop(decision_id, None)
        probe = getattr(self, "_measured_probes", {}).get(decision_id)
        if pending is None:
            return
        if probe is not None and not probe.is_complete():
            # Keep pending until probe completes; requeue.
            self._measured_pending[decision_id] = pending
            return
        probe = getattr(self, "_measured_probes", {}).pop(decision_id, None)
        inbound_replies = []
        failure_class = "none"
        verifier_verdict = verdict
        if probe is not None:
            try:
                failure_class = probe.classify()
                inbound_replies = [
                    {"dt": f.t_recv - probe.t_dispatch, "type": f.message_type, "summary": f.summary}
                    for f in probe.frames
                ]
                if failure_class in ("objective_validated", "objective_already_done"):
                    verifier_verdict = "world_changed" if failure_class == "objective_validated" else verifier_verdict
            except Exception as exc:  # noqa: BLE001
                logger.debug("[autopilot] measured probe classify skipped: %s", exc)
        # Hand this decision's outcome to the next one as its t-1 state.
        seq = pending.get("seq", self._measured_decision_index)
        if seq > self._measured_last_failure_index:
            self._measured_last_failure_index = seq
            self._measured_last_failure_class = failure_class
            if verifier_verdict in ("world_changed", "moved", "advanced"):
                self._measured_steps_since_world_change = 0
            else:
                self._measured_steps_since_world_change += 1
        try:
            self._measured_logger.log_step(
                decision_id=decision_id,
                state=pending.get("state", {}),
                decision_result=pending["decision_result"],
                verifier_verdict=verifier_verdict,
                delta=delta or {},
                failure_class=failure_class,
                inbound_replies=inbound_replies,
                activity=activity,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] measured log_step failed: %s", exc)

    def _measured_flush_completed(self, fallback_verdict: str = "noop", fallback_delta: Optional[Dict[str, Any]] = None) -> None:
        if not self._measured_enabled():
            return
        delta = fallback_delta or {}
        for did in list(getattr(self, "_measured_pending", {}).keys()):
            probe = getattr(self, "_measured_probes", {}).get(did)
            if probe is None or probe.is_complete():
                self._measured_flush(did, fallback_verdict, delta, activity="default")

    def _commit_dispatch(self, call: Any, before: Any, goal: Any) -> None:
        """Record what this action promises, before the world answers."""
        tool = str(getattr(call, "tool", "") or "")
        if not tool or tool in READ_ONLY_TOOLS or tool in LISTING_TOOLS:
            # A read promises an answer, not progress. Keeping it out of the
            # bounded ledger is what leaves room for the actions that can move.
            return
        ledger = self._commit_ledger()
        if ledger is None:
            return
        try:
            ledger.register(tool, dict(getattr(call, "args", None) or {}),
                            goal=goal, state=before if isinstance(before, dict) else None)
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] commitment registration skipped: %s", exc)

    def _commit_advance(self) -> None:
        ledger = getattr(self, "commitments", None)
        if ledger is not None:
            try:
                ledger.advance(time.time())
            except Exception as exc:  # noqa: BLE001
                logger.debug("[autopilot] commitment advance skipped: %s", exc)

    def _commit_resolve(self, before: Any, after: Any, verdict: Any,
                        result: Any) -> None:
        """Attribute one settled transition to at most one commitment."""
        ledger = getattr(self, "commitments", None)
        if ledger is None:
            return
        data = getattr(result, "data", None)
        payload = data if isinstance(data, dict) else {}
        try:
            attribution = ledger.ingest(before, after, verdict=verdict,
                                        payload=payload, ts=time.time())
        except Exception as exc:  # noqa: BLE001
            logger.debug("[autopilot] commitment attribution skipped: %s", exc)
            return
        if attribution.status != "unclaimed":
            self._append_log_line(_fast_dumps(dict(
                attribution.as_dict(), kind="commitment", session=self.session,
                index=self._index, at=time.time())) + b"\n")

    def _check_frame_stall(self, observation: Any) -> Optional[str]:
        """Arm the pixel guard on a stalled loop and route what it finds.

        This is the visual half of the stall detector, not a second planner: it
        runs only when a read streak has repeated or ``_settle`` timed out, and
        it takes at most one frame every 30 s. A black canvas goes to the
        existing world recovery; a uniform white frame is the WAF challenge the
        desktop host owns, so it is counted and the same recovery is asked to
        reload the page.
        """
        now = time.monotonic()
        if now - getattr(self, "_frame_guard_at", 0.0) < 30.0:
            return None
        try:
            from agent.awareness import stall_frame_route

            route = stall_frame_route(
                observation, streak=getattr(self, "_read_streak", 0),
                settle_timed_out=getattr(self, "_settle_timed_out", False))
        except Exception as exc:  # noqa: BLE001 - a failed guard is not a stall
            logger.debug("[autopilot] frame guard skipped: %s", exc)
            return None
        if route is None:
            return None
        self._frame_guard_at = now
        self._settle_timed_out = False
        self._append_log_line(_fast_dumps({
            "kind": "frame_stall", "session": self.session, "route": route,
            "read_streak": getattr(self, "_read_streak", 0),
            "at": time.time(),
        }) + b"\n")
        reason = ("black screen during stall" if route == "black_screen"
                  else "waf challenge page during stall")
        try:
            self._recover_world(reason, trigger="frame_stall")
        except TypeError:
            # Older recovery shims take only the reason.
            self._recover_world(reason)
        return route

    def _note_self_improve(self, goal: Any, call: Any, ok: bool,
                           verdict: Any) -> None:
        """Feed one settled prompt step to the online learner; never raises.

        Only a step whose executed tool matches what the rule parse predicted
        is attributed to the phrase (the filter lives in `SelfImprove.observe`),
        so a planner detour is not mistaken for a misunderstood prompt.
        """
        if not goal or call is None:
            return
        try:
            improve = getattr(self, "_improve", None)
            if improve is None:
                from agent.self_improve import SelfImprove
                improve = SelfImprove()
                self._improve = improve
            improve.observe(goal, getattr(call, "tool", None), ok=ok, verdict=verdict)
        except Exception as exc:  # noqa: BLE001 - learning must not end a run
            logger.debug("[autopilot] self-improve observe skipped: %s", exc)

    def _flush_self_improve(self) -> None:
        """Persist the session's prompt learning; never raises."""
        improve = getattr(self, "_improve", None)
        if improve is None:
            return
        try:
            improve.flush()
        except Exception as exc:  # noqa: BLE001 - bookkeeping must not end a run
            logger.debug("[autopilot] self-improve flush skipped: %s", exc)

    def _log_mastery_summary(self) -> None:
        """One line of per-target progress at session end; never raises.

        This is where a run reports what it actually proved against the
        catalogue denominator -- how many targets it has tracked, how many are
        beaten or mastered, and how many of the game's bosses have fallen. It
        is a report, not a gate: a session that ended with no new win still ran.
        """
        mastery = getattr(self, "_mastery", None)
        if mastery is None:
            return
        try:
            coverage = mastery.coverage()
            tiers = coverage.get("tiers") or {}
            logger.info(
                "[autopilot] mastery: %d/%d targets tracked, %d beaten, %d mastered, "
                "%d/%d bosses beaten",
                int(coverage.get("tracked") or 0),
                int(coverage.get("catalogue") or 0),
                int(tiers.get("beaten") or 0) + int(tiers.get("mastered") or 0),
                int(tiers.get("mastered") or 0),
                int(coverage.get("bosses_beaten") or 0),
                int(coverage.get("bosses") or 0))
        except Exception as exc:  # noqa: BLE001 - bookkeeping must not end a run
            logger.debug("[autopilot] mastery summary skipped: %s", exc)

    def _note_schedule(self, call: Any, result: Any, latency_ms: float,
                       observation: Any) -> None:
        """G126: one executed step -> one `ScheduleManager.record_action`/`report`.

        `ScheduleTap.observe` is total (it swallows its own errors), so this cannot
        stop a run. `getattr` keeps hand-built test shims of `Autopilot` working:
        several of them never went through `__init__`.
        """
        tap = getattr(self, "schedule_tap", None)
        if tap is None:
            return
        # A carried stale snapshot is a sensing fault: the graph must not learn
        # from it even when the tool's own result text looks like a failure.
        layer = "sensing:stale" if getattr(self, "_obs_source", None) == "stale" else ""
        tap.observe(call, result, elapsed_ms=latency_ms, layer=layer,
                    observation=observation if isinstance(observation, dict) else {})

    def _note_experience(self, decision: Any, verdict: Any,
                         outcome_id: Optional[str] = None, revision: int = 0) -> None:
        """Record the repair outcome in the conjugate store -- the first caller it has had.

        One Beta per (cause, strategy): the label is already computed here, the update is a few
        float adds, and the store persists it. This is what makes the posterior table auditable
        across runs instead of dying with the process, and it is the same label the controller
        scores in memory, so the two cannot disagree about what happened.
        """
        if self.experience is None:
            return
        try:
            from planning.experience import Event

            cause = str(getattr(decision, "cause", "") or "unknown")
            strategy = str(getattr(decision, "strategy", "") or getattr(decision, "action", "")
                           or "none")
            label = getattr(verdict, "verdict", verdict)
            moved = label == "advanced"
            if outcome_id is not None:
                self.experience.record_outcome(
                    "repair:%s:%s" % (cause, strategy), outcome_id,
                    float(moved) if label in ("advanced", "failed") else None, revision)
                return
            self.experience.record(Event(
                kind="beta", key="repair:%s:%s" % (cause, strategy),
                value=1.0 if moved else 0.0, source="live",
                context={"action": str(getattr(decision, "action", "") or "")}))
        except Exception as exc:  # noqa: BLE001 - a store fault must not stop the loop
            logger.debug("[autopilot] experience store skipped: %s: %s" % (type(exc).__name__, exc))

    def _revise_experience(self, revision: Dict[str, Any]) -> None:
        store = getattr(self, "experience", None)
        credit = self.controller._outcome_credit.get(revision["action_id"])
        if store is None or credit is None:
            return
        label = revision["verdict"] if revision["status"] == "confirmed" else None
        try:
            store.record_outcome("repair:" + credit["strategy"], revision["action_id"],
                                 float(label == "advanced") if label is not None else None,
                                 revision["revision"])
        except (OSError, ValueError) as exc:
            logger.debug("repair evidence revision was not saved: %s", exc)

    def _apply_decision(self, decision: Decision, goal: str, call: ToolCall) -> str:
        """Turn agent 2's decision into what the actor does on the next step.

        Separate from the loop so it can be tested without a client: this is the
        join between "we noticed something" and "we changed what happens", and it
        is the thing that used to be missing entirely.
        """
        if decision.action == "retry":
            if call is not None and call.tool != "nav.goto":
                self._forced_call = call
                self._forced_reason = decision.reason
            return "retry"
        if decision.action == "recover" and decision.next_call:
            self._forced_call = ToolCall(tool=decision.next_call["tool"],
                                         args=dict(decision.next_call.get("args") or {}),
                                         goal=goal)
            self._forced_reason = decision.reason
            return "recover"
        if decision.action == "replan":
            self.replan_requested += 1
            logger.debug(f"[autopilot] REPLAN ({decision.cause}): {decision.reason}")
            thought = self.thinking.propose(
                goal, self._last_obs, self.steps[-8:], decision)
            if thought is not None:
                self._forced_call = ToolCall(
                    tool=thought.tool, args=dict(thought.args), goal=goal)
                # A thought that says "wait for the NPC" and a read that says nothing
                # are the same step to the loop but different waits to a reader. The
                # reason is the thought's own words, kept for the wait row.
                self._forced_reason = thought.why or decision.reason
                logger.debug(f"[autopilot] THINK ({decision.cause}): {thought.why} "
                      f"-> {thought.tool} {thought.args}")
                return "think"
            logger.debug("[autopilot] THINK: no untried alternative; falling back to the scheduler")
            if self.on_replan is not None:
                try:
                    self.on_replan(decision.reason, decision)
                except Exception as exc:
                    # a host callback must not kill the run
                    logger.debug("[autopilot] on_replan callback failed: %s", exc)
            return "replan"
        if decision.action == "abort":
            logger.debug(f"[autopilot] agent2 aborts {goal!r}: {decision.reason}")
            return "abort"
        return "continue"

    def _note_keep_alive(self, obs: Optional[Dict[str, Any]]) -> None:
        """Fold the page's AFK witness into the run's counters."""
        if not isinstance(obs, dict):
            return
        record = _compact(obs).get("keep_alive")
        if not isinstance(record, dict):
            return
        counters = self._keep_alive
        counters["steps"] += 1
        if record.get("present"):
            counters["present_steps"] += 1
        counters["marks"] = max(counters["marks"], int(record.get("marks") or 0))
        counters["failed"] = max(counters["failed"], int(record.get("failed") or 0))
        counters["idle_max_ms"] = max(counters["idle_max_ms"],
                                      int(record.get("idle_ms") or 0))
        # The client's own countdown, not ours: how far it had actually run at the
        # worst moment of the run, and whether it ever reached the warning state.
        counters["age_max_ms"] = max(counters["age_max_ms"], int(record.get("age_ms") or 0))
        if record.get("inactive"):
            counters["inactive_steps"] += 1
        if record.get("last_source"):
            counters["last_source"] = record["last_source"]

    def _note_geometry(self, obs: Optional[Dict[str, Any]]) -> None:
        """Fold the page's viewport witness into the run's counters."""
        if not isinstance(obs, dict):
            return
        record = _compact(obs).get("geometry")
        if not isinstance(record, dict):
            return
        counters = self._geometry
        counters["steps"] += 1
        if record.get("in_world"):
            counters["in_world_steps"] += 1
        if record.get("drifted"):
            counters["drift_steps"] += 1
        counters["reloads"] = max(counters["reloads"],
                                  int(record.get("reloads_last_2min") or 0))
        counters["boot"] = record.get("boot")
        counters["now"] = record.get("now")

    def summary(self, reason: str) -> Dict[str, Any]:
        self.controller.save(force=True)
        # The refusal buckets live on the policy. Reached through `getattr` all the way, because
        # this call is what ends a run: a missing attribute here would lose the whole summary,
        # and criterion 5 is measured from nothing else.
        policy = getattr(getattr(self, "runtime", None), "policy", None)
        data = {
            "reason": reason,
            "session": self.session,
            "steps": self._step_total,
            "verdicts": dict(self._verdict_counts),
            # The split of `advanced`. A run whose progress is mostly answered
            # queries has not moved, and the verdict tally alone cannot say so.
            "world_changes": self._world_changes,
            "read_answers": self._read_answers,
            "promises": dict(self._promise_counts),
            "label_sources": dict(self._source_counts),
            "replan_requested": self.replan_requested,
            "manual_interventions": self._intervention_total,
            "recoveries": self._recoveries,
            "recoveries_ok": self._recoveries_ok,
            "recovery_wait_s": round(self._recovery_wait_s, 1),
            # Whether this run was actually alive on the wire. `present_steps` short
            # of `steps` means the client had no activity flag for us to flip; a big
            # `idle_max_ms` means the loop let the countdown run between marks.
            "keep_alive": dict(getattr(self, "_keep_alive", {})),
            # Whether this client was laid out for the window it actually has.
            "geometry": dict(getattr(self, "_geometry", {})),
            # Time spent patient on a scripted step, in windows of TUTORIAL_HOLD_S.
            "hold_cycles": int(getattr(self, "_hold_cycles", 0)),
            # Talks whose packet left and whose dialog never arrived, by call. This is
            # the difference between "the AI is slow" and "the server will not answer
            # this NPC", and nothing else in the log can say it.
            "dead_talks": dict(getattr(self, "_dead_talks", {})),
            "declined_crossings": dict(getattr(self, "_dead_navs", {})),
            # The two hand-written crossing rules, as counts. A run that waited out six
            # walks and granted two returns is a different run from one that re-asked
            # the same border ten times, and only these numbers say so afterwards.
            "crossings_waited_out": int(getattr(self, "_crossings_waited_out", 0)),
            "returns_granted": len(getattr(policy, "_return_granted", ()) or ()),
            # Waits are reported, not counted as work. Before this, 3,010 of them were
            # the majority of "steps" and nearly all of the run's apparent success.
            "waits": self._waits,
            # The wait path's own accounting: how much of the time spent waiting
            # was handed to a dirty compute branch instead of to the sleeper.
            "compute": (getattr(self, "_compute", None).stats()
                        if getattr(self, "_compute", None) is not None else {}),
            "wait_scheduler": (getattr(self, "_scheduler", None).stats()
                               if getattr(self, "_scheduler", None) is not None else {}),
            # Per-channel cadence: waits, wall time, the interval the manager
            # settled on, and whether it was reacting to a change or idling.
            "cadence": (getattr(self, "_time", None).stats()
                        if getattr(self, "_time", None) is not None else {}),
            "dialogs": self._dialogs,
            "dialog_stalls": self._dialog_stalls,
            # Which combat policy was reachable for this run. A fight count without
            # this cannot say whether the learned policy or the page's fallback
            # decided the turns -- which is the difference the whole combat goal rests on.
            "brain": {key: self._brain.get(key)
                      for key in ("state", "model", "mode", "reason", "when")},
            "command_shadow": {
                "mode": getattr(self, "command_shadow", "off"),
                "available": bool(getattr(self, "_command_model", None)),
                "rows": int(getattr(self, "_command_shadow_rows", 0)),
                "error": (getattr(self, "_command_shadow_status", {}) or {}).get("error"),
            },
            # G7: which kind of group refusal the page gave, counted. A run that travelled
            # because the named mob is on another map and a run whose client could not read the
            # members of the groups under its nose are different failures with different fixes,
            # and only these counts tell them apart afterwards.
            "group_refusals": dict(getattr(policy, "_group_refusals", {}) or {}),
            "group_read_broken": bool(getattr(policy, "_group_read_broken", False)),
            "controller": self.controller.stats(),
            # What the fights actually did. Reported as wins/losses/draws/open with
            # a Wilson interval, because the session used to have no fight verdict
            # at all: `wins / fights` is unreadable at 13 of 13, and a fight the
            # session abandoned is neither a win nor a draw.
            "fights": self._fight_summary(),
            # CACA: what the bounded commitment ledger credited, abstained on,
            # expired and saw duplicated. A session whose events are all
            # `unclaimed` is a wiring finding, not a learning one.
            "commitments": (self._commit_ledger().stats()
                            if getattr(self, "_commit_ledger", None) is not None
                            and self._commit_ledger() is not None else {}),
            "open_listings": self._listing_total,
            "log": str(self.log_path),
            "elapsed_s": (round(time.monotonic()
                                - getattr(self, "_session_started_at", time.monotonic()), 1)
                          if getattr(self, "_session_started_at", None) is not None
                          else (round(self._last_step_at - self._first_step_at, 1)
                                if self._step_total > 1 else 0.0)),
        }
        logger.debug(f"[autopilot] done: {reason} | {self._verdict_counts} | "
              f"{self._world_changes} world change(s), {self._read_answers} read answer(s) | "
              f"{self._listing_total} open listing(s)")
        fights = data.get("fights") or {}
        if fights.get("games") or fights.get("unresolved"):
            logger.debug(f"[autopilot] fights: {self._fight_line()}")
        return data

    def _fight_summary(self) -> Dict[str, Any]:
        """This session's fights, from the outcome log. Never raises.

        `summary()` is what ends a run, and a missing or half-written log must not
        turn the end of a session into a traceback. An empty dict is the honest
        answer when there is nothing to report.
        """
        log = getattr(self, "fight_log", None)
        if log is None or not hasattr(log, "summary"):
            return {}
        try:
            session_summary = getattr(log, "summary_for_session", None)
            report = (session_summary(self.session) if callable(session_summary)
                      else log.summary())
            return dict(report)
        except Exception:  # noqa: BLE001 - a report must not fail a shutdown
            return {}

    def _fight_line(self) -> str:
        log = getattr(self, "fight_log", None)
        try:
            if log is None:
                return "no fight log"
            session_line = getattr(log, "line_for_session", None)
            return session_line(self.session) if callable(session_line) else log.line()
        except Exception:  # noqa: BLE001
            return "unreadable"

    def _memory_veto(self, call: Optional["ToolCall"], before: Any) -> Optional[str]:
        """The sentence that stops a call this context already refuted, or None.

        The question is not "has this ever failed" but "has it failed *here* twice".
        The store is keyed by (objective, type, step, map), so a dead end on one map
        says nothing about the next one, and a call that worked clears its own row --
        a solution is never vetoed, because `observe` deletes the dead entry.

        Three things are deliberately not vetoed:

        * `state.snapshot` -- a read is not an action, and the wait machinery owns it.
          Vetoing one would turn "look again" into "do nothing", which is the spin
          this loop spent two hundred lines learning to avoid.
        * a call the schema rejects -- that refusal already exists, and its sentence
          names the argument, which is more useful than "the memory says no".
        * the same call past `MEM_VETO_TRIES` -- the live world always gets the last
          word, so a stale row costs two passes instead of a session.

        The per-call bound is not enough on its own, and the first live run of this
        veto proved it (dofus-01, session 30d77686, 2026-11-12 01:18): the store held
        five dead edges for one situation, so the planner walked the list and each
        call spent its own two refusals -- **6 of 8 steps were refusals**, and the
        goal's directive budget ran out on them. A run that only refuses is a run that
        ends. `MEM_VETO_CONTEXT_TRIES` is therefore the real bound: one situation may
        spend that many refusals in total, then the veto stands down for that context
        and the loop starts acting again (the world's answer is then recorded and the
        no-op machinery owns it).
        """
        if call is None or not isinstance(before, dict):
            return None
        if call.tool == "state.snapshot":
            return None
        context = getattr(self, "_mem_ctx", None)
        count = getattr(self._memory, "failure_count", None)
        if context is None or count is None:
            return None
        if context != getattr(self, "_mem_veto_ctx", None):
            # A new situation gets its own budget: "here" is the store's own key, and
            # refusals spent on the last objective cannot say anything about this one.
            self._mem_veto_ctx = context
            self._mem_veto_context_spent = 0
        spent_here = int(getattr(self, "_mem_veto_context_spent", 0) or 0)
        if spent_here >= MEM_VETO_CONTEXT_TRIES:
            if not getattr(self, "_mem_veto_stood_down", False):
                self._mem_veto_stood_down = True
                logger.debug("[autopilot] %d calls were refused in this situation; the memory "
                      "has said all it can here, so the next call goes out and the "
                      "world answers it" % spent_here)
            return None
        ok, checked = validate_call(call.tool, dict(call.args or {}))
        if not ok:
            return None
        failures = int(count(context, call.tool, checked) or 0)
        evidence = getattr(self.runtime, "evidence", None)
        if evidence is not None and not hasattr(self._memory, "replace_outcome"):
            failures = evidence.failure_count(context, call.tool, checked, failures)
        if failures < MEM_VETO_MIN_FAILURES:
            return None
        # Self-learning wins over the veto: the memory itself recorded this call
        # as the winning solution in this context ("worked here before, 41
        # times"). Vetoing a solution because it repeats turns the memory against
        # itself and leaves the AI idle on a quest it can do -- the veto exists to
        # stop calls that never worked, and this one did.
        if self._memory_has_winning_solution(context, call.tool, checked):
            return None
        key = "%s|%s" % (call.tool, _mem_sig(call.tool, checked))
        spent = int(self._mem_veto.get(key, 0))
        if spent >= MEM_VETO_TRIES:
            logger.debug("[autopilot] the memory refuted %s %s, but it has been refused "
                  "%d time(s); letting it through" % (call.tool, checked, spent))
            return None
        self._mem_veto[key] = spent + 1
        self._mem_veto_context_spent = spent_here + 1
        return ("the memory refuted this call here: %s in this context; not sending "
                "it again (%d/%d refusals spent, %d/%d in this situation)"
                % (label_call(call.tool, checked, failures), spent + 1, MEM_VETO_TRIES,
                   self._mem_veto_context_spent, MEM_VETO_CONTEXT_TRIES))

    def _memory_has_winning_solution(self, context, tool: str, checked: Dict[str, Any]) -> bool:
        """True when the durable store itself says this call worked here.

        `solutions(context)` is the store's winning-row list -- the same rows
        `_remembered_call` replays. When a row exists for the exact
        (tool, signature) this veto is about and its recorded `wins` is at
        least `MEM_VETO_MIN_FAILURES`, the veto's premise ("this call failed
        here twice") is false and the call must go out.
        """
        solutions = getattr(self._memory, "solutions", None)
        if not callable(solutions):
            return False
        sig = _mem_sig(tool, checked)
        for solution in solutions(context) or []:
            if not isinstance(solution, dict) or solution.get("tool") != tool:
                continue
            if (solution.get("signature") or "") != sig:
                continue
            try:
                if int(solution.get("wins", 0) or 0) >= MEM_VETO_MIN_FAILURES:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    def _remembered_call(self, before: Any, goal: str) -> Optional["ToolCall"]:
        """The call that advanced this exact situation before, if replaying it is safe.

        This is the difference between an agent that learns and one that keeps
        re-deriving the same answer: a situation it already got past is answered from
        the durable store instead of being handed back to the policy, which is where
        the previous session burned its steps.

        Bounded on purpose. One replay per context per run, because a memory that can
        fire repeatedly is a loop with extra steps. The tool must still exist in the
        registry and the arguments must still validate, because a row written by an
        older build is not a solution to today's problem -- it is a stale claim, and
        dispatching it would be worse than doing nothing.
        """
        lookup = getattr(self._memory, "solutions", None)
        context = getattr(self, "_mem_ctx", None)
        if not self.memory_replay or lookup is None or context is None \
                or not isinstance(before, dict):
            return None
        # A half-loaded observation has no objective in it, so its context key is the
        # empty one -- replaying there would be answering a question nobody asked.
        if _quest_data_pending(before):
            return None
        vetoed = getattr(self._memory, "known_failure", None)
        for solution in lookup(context) or []:
            if not isinstance(solution, dict) or not solution.get("tool"):
                continue
            tool = str(solution["tool"])
            args = dict(solution.get("args") or {})
            if tool.split(".")[0] in MEMORY_REPLAY_EXCLUDE:
                # See MEMORY_REPLAY_EXCLUDE: a remembered move is not a remembered answer.
                continue
            key = "%s|%s" % (tool, solution.get("signature") or "")
            if self._memory_replays.get(key, 0) >= 1:
                continue
            # The row may have been written by an older build: a tool that no longer
            # exists, or arguments that no longer validate, is a stale claim and not a
            # solution. Dispatching it would be worse than doing nothing.
            ok, checked = validate_call(tool, args)
            if not ok:
                continue
            if vetoed is not None and vetoed(context, tool, checked):
                continue
            self._memory_replays[key] = self._memory_replays.get(key, 0) + 1
            wins = int(solution.get("wins", 0) or 0)
            logger.debug("[autopilot] memory: %s worked here %d time(s) before; replaying it "
                  "instead of asking the policy again" % (tool, wins))
            self._append_log_line(_fast_dumps({
                "kind": "memory_replay", "session": self.session, "goal": goal,
                "tool": tool, "args": checked, "wins": wins,
                # The step this becomes. Joining on it is how the report says whether a
                # replay worked without guessing from timestamps.
                "index": self._index,
                "context": [None if part is None else str(part) for part in context],
                "at": round(time.time(), 3)}) + b"\n")
            return ToolCall(tool, checked, goal)
        return None

    def _save_memory(self) -> Optional[Path]:
        """Write the durable store. Called on every exit path, not only on success."""
        evidence_save = getattr(self.runtime, "save_evidence", None)
        if callable(evidence_save):
            evidence_save()
        if self.experience is not None:
            try:
                self.experience.save()
            except OSError as exc:
                logger.debug("experience checkpoint save failed: %s", exc)
        save = getattr(self._memory, "save", None)
        if save is None:
            return None
        try:
            return save()
        except Exception as exc:  # noqa: BLE001 - losing a save must not fail a run
            logger.debug("[autopilot] could not save learned memory: %s" % exc)
            return None

    def _finish(self, reason: str) -> Dict[str, Any]:
        """End the run: report it, then put the reason on the log.

        The run of 2026-11-04/05 left 27 `safe.stop` rows across two days -- ten of
        them taken while the character was not even in the world (`in_world` false,
        `hp 0/0`, no position at all) -- and not one says which condition ended the
        loop. The reason went to stdout, which is gone by the time anyone opens the
        file, so "it turned off by itself" was unanswerable from the record.

        Every exit path of `_run` returns through here. `summary()` stays free of side
        effects on purpose: two suites call it as a pure report on a partial object,
        and a row written from there would fail them for a reason that has nothing to
        do with what they test.
        """
        # A recovery queued after the last step belongs to the finished run.
        # Retaining it leaves a stale reason and a directive that was never sent.
        self._forced_call = None
        self._forced_reason = ""
        data = self.summary(reason)
        # The run's experience is written down before the end row, so the row can
        # report what was actually persisted. A memory that silently failed to save
        # looks exactly like a memory that learned nothing, and the next run pays for
        # the difference.
        saved = self._save_memory()
        memory_stats = {}
        stats = getattr(self._memory, "stats", None)
        if stats is not None:
            try:
                memory_stats = dict(stats())
            except Exception:  # noqa: BLE001 - a report must not fail a shutdown
                memory_stats = {}
        if not getattr(self, "_end_row_written", False):
            self._end_row_written = True
            self._append_log_line(_fast_dumps({
                "kind": "session_end",
                "session": self.session,
                "instance": str(getattr(self.runtime, "instance", "") or ""),
                "at": round(time.time(), 3),
                "reason": data["reason"],
                "steps": data["steps"],
                "waits": data["waits"],
                "verdicts": data["verdicts"],
                "promises": data["promises"],
                "retired": int(getattr(self, "_retired", 0)),
                "recoveries": data["recoveries"],
                "dead_talks": len(data["dead_talks"]),
                "declined_crossings": sum(data["declined_crossings"].values()),
                "crossings_waited_out": data["crossings_waited_out"],
                "returns_granted": data["returns_granted"],
                "elapsed_s": data["elapsed_s"],
                "memory_saved": str(saved) if saved is not None else None,
                "memory_arm": self.memory_arm,
                "memory_replays": sum(getattr(self, "_memory_replays", {}).values()),
                "memory": memory_stats,
            }) + b"\n")
        return data


def _accepts_detail(fn: Any) -> bool:
    """Does this policy's outcome report take the refusal payload?

    The call sits inside a `except Exception: pass`, because policy history must never kill a
    run -- which is exactly why a wrong arity has to be checked rather than discovered: it would
    be swallowed, and the planner would stop learning from failures with nothing printed.
    """
    try:
        return "detail" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


_EVIDENCE_KEYS = (
    "reason", "via", "slot", "possible_positions", "type_id", "type_category",
    "has_template", "instance_position", "bag_has_instance", "usable",
    "messages", "equipped_before", "equipped_after", "presets", "remove",
    "object_uid", "gid", "item", "target", "monster", "quantity",
)


def _failure_evidence(result: Any) -> Optional[Dict[str, Any]]:
    """The refused call's own answer, kept on the step row.

    Live 2026-10-29: 76 refused `inv.equip` rows carried the same sentence
    ("equipItem sent nothing ... pass slot") and none of the fields that say why
    -- which positions the item type allows, whether its template loaded, whether
    the bag held the instance. Those fields exist only in that response, so a
    refusal without them costs another live session to diagnose.
    """
    data = getattr(result, "data", None)
    for _ in range(3):
        if not isinstance(data, dict):
            return None
        inner = None
        for key in ("response", "result", "data", "value"):
            if key in data and isinstance(data[key], dict):
                inner = data[key]
                break
        if inner is None:
            break
        data = inner
    if not isinstance(data, dict):
        return None
    out = {key: data[key] for key in _EVIDENCE_KEYS if key in data}
    return out or None


def _summarise(result: Any) -> str:
    """A short, human-readable trace of what a tool returned.

    Best effort on purpose: a result shape we do not recognise must not break the
    print, because this line is the only window the user has into the loop.
    """
    try:
        data = getattr(result, "data", None)
        if data is None:
            return ""
        # A directive result is an envelope: {directive_payload, response, snapshot}.
        # Unwrap it, or the summary shows request bookkeeping instead of the answer.
        for _ in range(3):
            if not isinstance(data, dict):
                break
            inner = None
            for key in ("response", "result", "data", "value"):
                if key in data and data[key] is not None:
                    inner = data[key]
                    break
            if inner is None or inner is data:
                break
            data = inner
        if isinstance(data, dict):
            for key in ("items", "inventory", "quests", "listings", "results"):
                value = data.get(key)
                if isinstance(value, list):
                    return "  -> %d %s" % (len(value), key)
            bits = []
            for key in ("kamas", "cell", "map_id", "inventory_size", "count", "name"):
                if key in data and data[key] is not None:
                    bits.append("%s=%s" % (key, data[key]))
                if len(bits) >= 3:
                    break
            if bits:
                return "  -> " + ", ".join(bits)
            # Never stringify a whole bridge snapshot just to print 60 chars;
            # some of them are hundreds of KB.
            keys = [str(key) for key in list(data)[:6]]
            more = "" if len(data) <= 6 else ", +%d" % (len(data) - 6)
            return "  -> {%s%s}" % (", ".join(keys), more)
        if isinstance(data, list):
            return "  -> %d row(s)" % len(data)
        text = str(data)
        return "  -> " + (text[:60] + ("..." if len(text) > 60 else ""))
    except Exception:  # noqa: BLE001
        return ""


def _tutorial_active(obs: Optional[Dict[str, Any]]) -> bool:
    """Whether a scripted tutorial step is running on this observation."""
    if not isinstance(obs, dict):
        return False
    block = obs.get("tutorial")
    return isinstance(block, dict) and bool(block.get("active"))


def _compact(obs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Only the keys the verifier reads, so a step row stays small but trainable.

    The snapshot nests position under `position.map_id`; reading only the top
    level made every logged step say `observation_map: null` while the planner
    (which flattens) knew exactly where the character stood.
    """
    if not isinstance(obs, dict):
        return {}
    flat = flatten(obs)
    keys = ("cell", "map_id", "mapId", "kamas", "xp", "hp", "inventory_size",
            "in_dialog", "in_fight", "objectives_completed")
    out = {k: flat[k] for k in keys if k in flat}
    for key in ("current_objective", "ready_objectives", "dialog", "knowledge",
                # The page's AFK witness. A prevented inactivity drop is silent, so a
                # run that was never kicked is not evidence that it stayed alive.
                "keep_alive", "geometry"):
        if flat.get(key) is not None:
            out[key] = flat[key]
    # The planner's view of the map's groups. Bounded: a full map can list
    # dozens, and a step row is not a snapshot.
    estimates = flat.get("fight_estimates")
    if isinstance(estimates, list) and estimates:
        out["fight_estimates"] = estimates[:8]
    tutorial = flat.get("tutorial")
    if isinstance(tutorial, dict) and tutorial.get("active"):
        out["tutorial"] = {"active": True, "quest_id": tutorial.get("quest_id"),
                           "step_id": tutorial.get("step_id")}
    return out


def _world_sig(obs: Optional[Dict[str, Any]]) -> str:
    """What a held step is actually waiting on: where we stand and what is asked.

    Deliberately narrow. HP, kamas and XP move on their own and would release the hold
    every second, which is the stampede again under another name.
    """
    flat = flatten(obs or {})
    objective = flat.get("current_objective") or {}
    return "%s|%s|%s|%s" % (flat.get("map_id"), flat.get("cell"),
                            objective.get("objective_id"), bool(flat.get("in_dialog")))


def _standing_on_exit(args: Optional[Dict[str, Any]],
                      obs: Optional[Dict[str, Any]]) -> bool:
    """True when the character already stands on a cell that leads where it asked.

    Standing on the portal and asking again is not patience -- it is the same request
    the server already ignored, sent again. The exit list is the client's own, so this
    needs no map database and no guessed coordinates.
    """
    direction = (args or {}).get("direction")
    if not direction:
        return False
    flat = flatten(obs or {})
    cell = flat.get("cell")
    if cell is None:
        return False
    for exit_to in ((flat.get("map") or {}).get("exits") or []):
        if not isinstance(exit_to, dict):
            continue
        if exit_to.get("direction") == direction and cell in (
                exit_to.get("cells") or []):
            return True
    return False


def _call_key(call: Any) -> str:
    """One identity for "the same call again": the tool plus every argument.

    The repeat, refusal and tutorial-hold guards all need this, and the no-op streak
    that hid 119 identical directives was only ever compared against a second,
    separately written spelling of the same idea.
    """
    return "%s|%s" % (getattr(call, "tool", "?"),
                      json.dumps(getattr(call, "args", {}) or {},
                                 sort_keys=True, ensure_ascii=False))


def _cell_of(obs: Optional[Dict[str, Any]]) -> Optional[int]:
    if not isinstance(obs, dict):
        return None
    for key in ("cell", "cellId", "cell_id"):
        value = obs.get(key)
        if isinstance(value, int):
            return value
    pos = obs.get("position")
    if isinstance(pos, dict):
        cell = pos.get("cell")
        if isinstance(cell, int):
            return cell
    return None


def _map_of(obs: Optional[Dict[str, Any]]) -> Optional[int]:
    if not isinstance(obs, dict):
        return None
    for key in ("map_id", "mapId"):
        value = obs.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    for block in (obs.get("position"), obs.get("map")):
        if isinstance(block, dict):
            value = block.get("map_id", block.get("mapId"))
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    value = obs.get("map")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


# -- CLI ---------------------------------------------------------------------


def _resolve_build_hash() -> str:
    """Resolve build hash for Gate 3 measured capture."""
    root = REPO_ROOT
    candidates = [
        root / "capture" / "version.json",
        root / "client" / "www" / "build_stamp.json",
        root / "dofus-network" / "capture" / "version.json",
    ]
    for path in candidates:
        try:
            if not path.exists():
                continue
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                for key in ("buildVersion", "build_version", "build_hash", "version_id", "bundle_sha256"):
                    val = obj.get(key)
                    if val:
                        return str(val)
        except Exception:
            continue
    try:
        stamp = root / "client" / "www" / "build_stamp.json"
        if stamp.exists():
            return hashlib.sha256(stamp.read_bytes()).hexdigest()[:16]
    except Exception:
        pass
    return "unknown"


def _default_measured_db(name: str) -> Optional[Path]:
    """Best-effort default DB path for TargetEnricher."""
    root = REPO_ROOT
    candidates = [
        root / "data" / name,
        root / "dofus-network" / "data" / name,
        root / "capture" / name,
        root / name,
    ]
    for path in candidates:
        try:
            if path.exists():
                return path
        except Exception:
            continue
    return None


def _load_goals(args: argparse.Namespace) -> List[str]:
    raw: List[str] = list(args.goal or [])
    if args.goals_file:
        path = Path(args.goals_file)
        if not path.exists():
            raise SystemExit(f"goals file not found: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                raw.append(line)
    # Natural-language prompts may carry compound orders ("kill 20 tofu then
    # sell the loot") or negated clauses ("then don't sell anything"). Split
    # them into ordered goals and drop forbidden clauses.
    try:
        from agent.prompt_engine import parse_goals
    except Exception:  # noqa: BLE001 - the parser is an enhancement, never a gate
        return raw
    goals: List[str] = []
    for item in raw:
        try:
            parsed = parse_goals(item)
        except Exception:  # noqa: BLE001
            goals.append(item)
            continue
        clauses = [u.text for u in parsed if u.text and not u.negated]
        goals.extend(clauses or [item])
    return goals


def _build_policy(args: argparse.Namespace) -> Any:
    policy = _base_policy(args)
    epsilon = float(getattr(args, "explore_objectives", 0.0) or 0.0)
    if epsilon > 0.0:
        # Off by default. A run has to ask for it, because every explored step is a
        # step the teacher would have spent elsewhere.
        from agent.explore import ExplorationPolicy

        policy = ExplorationPolicy(policy, epsilon=epsilon,
                                   seed=getattr(args, "explore_seed", None))
        logger.debug(f"[autopilot] policy: exploration epsilon {epsilon}")
    return policy


def _base_policy(args: argparse.Namespace) -> Any:
    if args.policy == "rule":
        return RulePolicy()
    # "auto" is what /brain/start and the panel send when nobody chose a policy.
    # It now tries the trained encoder first (the NPL prompt->embedding model at
    # models/encoder30_v15/), falling back to the learned planner, then the
    # deterministic rule policy. Every failure is logged so the operator can see
    # which branch fired.
    if args.policy in ("auto", "encoder", "planner"):
        # 1. Try the encoder: INT8 ONNX first (deployment path, loads on the
        #    embedded runtime without torch/jax), then the torch checkpoint
        #    (full precision, what was trained).
        if args.policy == "encoder":
            try:
                from ai.encoder_serve import EncoderToolPolicy
                encoder_dir = REPO_ROOT / "models" / "encoder30_v15"
                onnx = encoder_dir / "encoder_int8.onnx"
                checkpoint = encoder_dir / "model.pt"
                tokenizer = encoder_dir / "tokenizer.json"
                policy_json = encoder_dir / "policy.json"
                if onnx.is_file() and tokenizer.is_file() and policy_json.is_file():
                    logger.debug(f"[autopilot] policy: encoder (ONNX INT8, {encoder_dir.name})")
                    return EncoderToolPolicy(
                        onnx=onnx,
                        tokenizer=tokenizer,
                        policy_json=policy_json,
                    )
                if checkpoint.is_file() and tokenizer.is_file() and policy_json.is_file():
                    logger.debug(f"[autopilot] policy: encoder (torch checkpoint, {encoder_dir.name})")
                    return EncoderToolPolicy(
                        checkpoint=checkpoint,
                        tokenizer=tokenizer,
                        policy_json=policy_json,
                    )
                logger.debug(f"[autopilot] policy: encoder artifacts incomplete in {encoder_dir}, skipping")
            except Exception as exc:  # noqa: BLE001 - encoder must not crash the loop
                logger.debug(f"[autopilot] policy: encoder unavailable ({type(exc).__name__}: {exc}), falling through")
        # 2. Try the learned planner (falls back to deterministic without a model).
        if args.policy in ("auto", "planner"):
            from agent.planner_nn import NNPlanner
            planner = NNPlanner(level_hint=int(args.level_hint), store=None,
                                stack_mode=args.ensemble)
            # Load before reporting. The lazy note reads "tool policy not loaded",
            # which is true of the constructor and false of the run -- an operator
            # reading the startup line concluded the model was missing and that the
            # agent was running on rules. It is a 194 KB ONNX; say what it is.
            planner._ensure_model()
            logger.debug(f"[autopilot] policy: {planner.note}; {planner.stack_note}")
            return planner
    return RulePolicy()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent.autopilot",
        description="Run the agent loop on its own against a live instance.")
    parser.add_argument("--goal", action="append", help="goal text (repeatable)")
    parser.add_argument("--goals-file", help="one goal per line, # for comments")
    parser.add_argument("--steps", type=int, default=0, help="step budget (0 = run until the goals are done)")
    parser.add_argument("--minutes", type=float, default=0.0, help="wall-clock budget (0 = none)")
    parser.add_argument("--verifier-model", type=Path, default=None,
                        help="ONNX verifier head (optional; rules are used without it)")
    parser.add_argument("--veto-threshold", type=float, default=0.0,
                        help="pre-flight veto confidence (0 = never veto; needs a model)")
    parser.add_argument("--interval", type=float, default=0.0, help="seconds between steps (0 = as fast as the client answers)")
    parser.add_argument("--think", type=float, default=0.25,
                        help="dwell after a world-changing action before the next decision")
    parser.add_argument("--steps-per-goal", type=int, default=8)
    parser.add_argument("--policy", choices=("rule", "encoder", "planner", "auto"),
                        default="planner",
                        help="rule = hand-written planner only, no model loaded. "
                             "planner = learned tool-policy head, deferring to the rules "
                             "where its top-2 margin is under the fitted gate (default; "
                             "the daemon has always used this). "
                             "encoder = command encoder. auto = best available.")

    parser.add_argument("--ensemble", choices=("off", "shadow", "act"), default="act",
                        help="planner only: stack the tool policy with foresight; "
                             "act requires the artifact's held-out gate")
    parser.add_argument("--explore-objectives", type=float, default=0.0,
                        help="epsilon for bounded objective-order exploration; 0 = off "
                             "(every step follows the teacher). Distinct from "
                             "--explore, which randomizes repair decisions.")
    parser.add_argument("--explore-seed", type=int, default=None,
                        help="seed for the objective-exploration coin")
    parser.add_argument("--level-hint", type=int, default=60,
                        help="character level, for the planner's curriculum")
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models" / "encoder30_v15"))
    parser.add_argument("--instance", default="default")
    parser.add_argument("--directive-url", default=None,
                        help="default: the port the app published to bridge_port.txt")
    parser.add_argument("--log", default=str(DEFAULT_LOG))
    parser.add_argument("--stop-file", default=str(DEFAULT_STOP))
    parser.add_argument("--explore", type=float, default=0.0,
                        help="fraction of repair decisions to take at random, so a "
                             "session produces data that can rank the alternatives. "
                             "Costs real steps; 0 by default")
    parser.add_argument("--dry-run", action="store_true",
                        help="choose and guard, but never send a directive")
    parser.add_argument("--no-fight-boards", dest="fight_boards",
                        action="store_false", default=True,
                        help="do not record fight board snapshots for training")
    parser.add_argument("--brain", choices=("auto", "off"), default="auto",
                        help="auto: start the combat brain (port 8891 by default; "
                             "DOFUS_BRAIN_PORT overrides) if nothing "
                             "serves it, so fights use the learned policy; "
                             "off: leave the page's heuristic fallback in charge")
    parser.add_argument("--command-shadow", choices=("auto", "off"), default="off",
                        help="auto: log the learned parser's proposal next to the rule "
                             "for each goal (read-only; the rule still acts); off: none")
    parser.add_argument("--command-shadow-model", type=Path,
                        default=COMMAND_SHADOW_MODEL,
                        help="command encoder heads for the shadow")
    parser.add_argument("--memory", type=Path, default=MEMORY_PATH,
                        help="durable memory file: dead ends and solutions carried "
                             "between runs (default: the user's DofusFarm data folder)")
    parser.add_argument("--no-memory", action="store_true",
                        help="start with an empty memory and persist nothing, so a run "
                             "can be measured without a previous run's experience in it")
    parser.add_argument("--no-memory-replay", action="store_true",
                        default=os.environ.get("AUTOPILOT_MEMORY_REPLAY", "").lower() == "off",
                        help="keep recording dead ends and solutions but never dispatch a "
                             "remembered call: the control arm of the replay A/B "
                             "(also settable as AUTOPILOT_MEMORY_REPLAY=off for the app)")
    parser.add_argument("--measured-out", default=os.environ.get("MEASURED_OUT"),
                        help="Gate 3 measured corpus JSONL path; enables measured capture when set "
                             "(also settable as MEASURED_OUT)")
    parser.add_argument("--ranker-disabled", action="store_true",
                        default=os.environ.get("RANKER_DISABLED", "").lower() in ("1", "true", "yes", "on"),
                        help="Gate 3 measured mode: disable ranker/model selection and drive via "
                             "state_seeker+predicates while logging masked candidates "
                             "(also settable as RANKER_DISABLED=1)")
    parser.add_argument("--gate3-measured", action="store_true",
                        default=os.environ.get("GATE3_MEASURED", "").lower() in ("1", "true", "yes", "on"),
                        help="Enable Gate 3 measured capture hooks "
                             "(also settable as GATE3_MEASURED=1)")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    from agent import jsonio
    from agent.learning_services import LearningServices, save_learning
    jsonio.utf8_console()  # captured text must not meet a cp1252 console
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    goals = _load_goals(args)
    if not goals:
        raise SystemExit("nothing to do: pass --goal or --goals-file")

    runtime = AgentRuntime(
        policy=_build_policy(args),
        directive_url=args.directive_url,
        instance=args.instance,
    )
    # One store for facts learned by playing and facts the knowledge tools read:
    # a planner that discovers "npc 1280 is on map X" must write the same place
    # `knowledge.remember`/`knowledge.search` use, or the fact is invisible to
    # the next session.
    if hasattr(runtime.policy, "store") and runtime.policy.store is None:
        runtime.policy.store = runtime.executor.store
    measured_out = Path(args.measured_out) if getattr(args, "measured_out", None) else None
    ranker_disabled = bool(getattr(args, "ranker_disabled", False)
                           or os.environ.get("RANKER_DISABLED", "").lower() in ("1", "true", "yes", "on"))
    gate3_measured = bool(getattr(args, "gate3_measured", False)
                          or measured_out is not None
                          or os.environ.get("GATE3_MEASURED", "").lower() in ("1", "true", "yes", "on"))
    pilot = Autopilot(
        runtime=runtime,
        goals=goals,
        log_path=Path(args.log),
        stop_file=Path(args.stop_file),
        max_steps=args.steps,
        verifier_model=args.verifier_model,
        veto_threshold=args.veto_threshold,
        minutes=args.minutes,
        interval=args.interval,
        think_s=args.think,
        steps_per_goal=args.steps_per_goal,
        dry_run=args.dry_run,
        explore=args.explore,
        fight_boards=args.fight_boards,
        brain=args.brain,
        command_shadow=args.command_shadow,
        command_shadow_model=args.command_shadow_model,
        memory_path="" if args.no_memory else args.memory,
        memory_replay=not args.no_memory_replay,
        measured_out=measured_out,
        ranker_disabled=ranker_disabled,
        gate3_measured=gate3_measured,
        measured_build_hash=_resolve_build_hash() if gate3_measured else None,
    )
    # Desktop launches one child process per client. Keep its mutable learning
    # files per instance because these store locks are process-local; the daemon
    # instead shares one store among its in-process pilot threads.
    learning = LearningServices(isolate_schedule=True, isolate_experience=True)
    learning.attach(pilot)
    try:
        summary = pilot.run()
    except KeyboardInterrupt:
        summary = pilot._finish("interrupted")
    finally:
        try:
            pilot.stop_client()
        finally:
            save_learning(pilot)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


