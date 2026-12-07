"""Central Singleton Sentinel Service for Dofus Farm.

Hosts the shared per-machine services:
1. Network telemetry forecaster (when ``networkhealth_artifacts/model.pt`` exists)
2. Heuristic message classifier (moderator tags and bot-check phrases)
3. Vision & modal captcha inspector (regex over text)

Exposes a fast local HTTP server on http://127.0.0.1:8890 by default for WebView2 client
instances; ``DOFUS_SENTINEL_PORT`` configures another local port.
The service imports without torch: the retired THX-01 ModernBERT classifier was
removed 2026-11-07, and the forecaster loads its checkpoint lazily.
"""

from __future__ import annotations

import hmac
import json
import logging
import math
import os
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, List, Optional


# Ensure networkhealth is in path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_DOFUS_NETWORK = Path(__file__).resolve().parent.parent
if str(_DOFUS_NETWORK) not in sys.path:
    sys.path.insert(0, str(_DOFUS_NETWORK))

from agent.bridge import local_secret
from agent.config import sentinel_port
from agent.http_safety import (BoundedThreadingMixIn, bodyless_request, content_length,
                               host_allowed, origin_allowed,
                               security_headers_unambiguous)
from networkhealth.inference import MultiInstanceNetworkHealth, NetworkForecaster
from data.game_data_extractor import GameDataRepository, SpellInfo
from combat.damage_calculator import (
    CharacterStats,
    DofusDamageCalculator,
    SpellRotationOptimizer,
    TargetStats,
)
from combat.tactical_engine import TacticalCombatEngine
from combat.episodic_memory import EpisodicSkillMemory
from navigation.world_graph import DofusWorldGraph
from navigation.resource_graph import ResourceKnowledgeGraph
from navigation.quest_graph import QuestKnowledgeGraph
from navigation.nlp_intent_engine import DofusNLPEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("sentinel.daemon")

CHECKPOINT_PATH = REPO_ROOT / "dofus-network" / "networkhealth_artifacts" / "model.pt"

# Common natural human quick replies for Dofus Touch
SUGGESTED_REPLIES = [
    "oui salut 2sec j'farm",
    "oui ?",
    "dsl groupe plein",
    "non dsl je déco bientôt",
    "je craft 2sec j'arrive",
    "ouais dis moi ?",
]



class MessageClassifier:
    """Heuristic bot-check / moderator-tag classifier.

    This replaces the retired THX-01 ModernBERT singleton. That model's directory
    (``models/dofus-thx01``) never existed, so every call already fell through to
    these heuristics; the class around it was torch-only weight with no consumer.
    """

    model_name = "heuristic"

    def evaluate_message(self, sender: str, text: str, is_mod_tag: bool = False) -> dict[str, Any]:
        """Classify incoming message for bot-check / moderator threats."""
        clean_text = text.strip()
        sender_clean = sender.strip()

        # 1. Hard moderator tags
        if is_mod_tag or re.search(r"\[(?:Mod|Admin|GM|Ankama)\]", sender_clean, re.I):
            return {
                "is_threat": True,
                "threat_level": "CRITICAL_MODERATOR",
                "confidence": 0.99,
                "urgency": "CRITICAL",
                "reason": "Official Ankama staff tag in sender name",
                "suggested_replies": ["Bonjour, oui je suis là !", "Bonjour ?", "Oui bonsoir"],
            }

        # 2. Heuristic check for common bot-check queries
        is_bot_check_keyword = bool(
            re.search(
                r"(?:bot|es[- ]tu l[àa]|t[' ]es l[àa]|r[ée]ponds|r[ée]pondez|ban|signal[ée]|v[ée]rif|afk|macro)",
                clean_text,
                re.I,
            )
        )

        if is_bot_check_keyword:
            return {
                "is_threat": True,
                "threat_level": "SUSPECTED_BOT_CHECK",
                "confidence": 0.88,
                "urgency": "HIGH",
                "reason": "Message contains direct responsiveness inquiry",
                "suggested_replies": SUGGESTED_REPLIES[:3],
            }

        return {
            "is_threat": False,
            "threat_level": "NORMAL_CHAT",
            "confidence": 0.80,
            "urgency": "LOW",
            "reason": "Standard player interaction or whisper",
            "suggested_replies": [],
        }


class SingletonVisionInspector:
    """Singleton inspector for screen dialogs and captcha challenges."""

    _instance: SingletonVisionInspector | None = None
    _lock = threading.Lock()

    CAPTCHA_KEYWORDS = re.compile(
        r"(?:v[ée]rification|anti[- ]bot|recopiez|code|captcha|question de s[ée]curit[ée]|attention)",
        re.I,
    )

    @classmethod
    def get_instance(cls) -> SingletonVisionInspector:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def evaluate_modal_text(self, text: str) -> dict[str, Any]:
        match = self.CAPTCHA_KEYWORDS.search(text)
        if match:
            return {
                "has_captcha": True,
                "matched_keyword": match.group(0),
                "urgency": "CRITICAL",
                "action_required": "Human captcha input on game screen",
            }
        return {
            "has_captcha": False,
            "matched_keyword": None,
            "urgency": "NORMAL",
            "action_required": None,
        }


class ThreadedHTTPServer(BoundedThreadingMixIn, HTTPServer):
    request_queue_size = 128
    # The desktop starts this singleton on every launch and reuses the listener
    # when a second process cannot bind. Reuse-address would permit duplicate
    # listeners on Windows and split state between independent sentinels.
    allow_reuse_address = False

    def server_bind(self) -> None:
        if sys.platform.startswith("win"):
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if exclusive is not None:
                self.socket.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        super().server_bind()


def _safe_char_stats(d: dict[str, Any] | None) -> CharacterStats:
    if not d:
        return CharacterStats()
    valid = {f.name for f in CharacterStats.__dataclass_fields__.values()}
    return CharacterStats(**{k: v for k, v in d.items() if k in valid})


def _safe_target_stats(d: dict[str, Any] | None) -> TargetStats:
    if not d:
        return TargetStats()
    valid = {f.name for f in TargetStats.__dataclass_fields__.values()}
    return TargetStats(**{k: v for k, v in d.items() if k in valid})


# -- loopback control-plane guard -------------------------------------------
# The sentinel runs models on request, so an unauthenticated caller is both a
# data-exposure and a CPU-exhaustion problem. Same bearer/Origin/Host contract
# as the agent; liveness routes stay readable so a supervisor can probe them.

_MAX_BODY = 1 << 20


def _origin_allowed(origin: str) -> bool:
    return origin_allowed(origin)


def _host_allowed(host: str, port: int) -> bool:
    return host_allowed(host, port)


def _bearer_matches(supplied: str, secret: str) -> bool:
    if not secret:
        return False
    return hmac.compare_digest(supplied or "", "Bearer " + secret)


def _query_int(qs: dict[str, list[str]], key: str, default: int) -> int:
    try:
        return int(qs.get(key, [str(default)])[0])
    except (TypeError, ValueError):
        raise ValueError("invalid_%s" % key)


def _payload_int(req: dict[str, Any], key: str, default: int) -> int:
    try:
        return int(req.get(key, default))
    except (TypeError, ValueError):
        raise ValueError("invalid_%s" % key)


class SentinelHTTPHandler(BaseHTTPRequestHandler):
    classifier = MessageClassifier()
    vision = SingletonVisionInspector.get_instance()
    network_engine = MultiInstanceNetworkHealth(CHECKPOINT_PATH) if CHECKPOINT_PATH.exists() else None
    # One mutable forecast history per recent client instance. The lock protects
    # both LRU membership and each forecaster's Kalman/EWMA updates.
    _forecasters: OrderedDict[str, NetworkForecaster] = OrderedDict()
    _forecasters_lock = threading.Lock()
    _max_forecasters = 64
    timeout = 15
    repo = GameDataRepository.get_instance()
    memory = EpisodicSkillMemory.get_instance()
    world_graph = DofusWorldGraph()
    resource_graph = ResourceKnowledgeGraph()
    quest_graph = QuestKnowledgeGraph()
    nlp_engine = DofusNLPEngine()

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy standard HTTP access logs
        pass

    def _cors_origin(self) -> str:
        origin = (self.headers.get("Origin") or "").strip()
        return origin if origin and _origin_allowed(origin) else ""

    def _authorized(self, require_token: bool = True) -> bool:
        if not security_headers_unambiguous(self.headers):
            return False
        if not _host_allowed(self.headers.get("Host", ""), self.server.server_port):
            return False
        origin = (self.headers.get("Origin") or "").strip()
        if origin and not _origin_allowed(origin):
            return False
        if require_token:
            return _bearer_matches(self.headers.get("Authorization", ""), local_secret())
        return True

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        payload = json.dumps(data).encode("utf-8")
        if status >= 400:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        origin = self._cors_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
        if status >= 400:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self) -> None:
        if not bodyless_request(self.headers):
            self._send_json(400, {"error": "OPTIONS requests cannot carry a body"})
            return
        if not self._authorized(require_token=False):
            self._send_json(403, {"error": "forbidden"})
            return
        self.send_response(204)
        origin = self._cors_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _status_payload(self) -> Dict[str, Any]:
        ui_telemetry = {"dropped": 0, "pending": 0, "status": "healthy"}
        status_file = REPO_ROOT / "data" / "ui_dispatcher_status.json"
        if status_file.is_file():
            try:
                ui_telemetry = json.loads(status_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.debug("ignored %s", exc, exc_info=True)
        return {
            "status": "online",
            "service": "dofus-sentinel-ai",
            "singleton_models": {
                "trm_moe": self.network_engine is not None,
                "classifier": self.classifier.model_name,
                "vision": True,
                "combat_calculator": True,
                "total_spells": len(self.repo.spells_by_id),
                "total_monsters": len(self.repo.monsters_by_id),
            },
            "ui_dispatcher": ui_telemetry,
            "port": self.server.server_port,
            "time": time.time(),
        }

    def _stream_status(self) -> None:
        """SSE status feed, mirroring `/sentinel/status` once a second.

        The panel's latency and error state for this service are only as good as
        the read that produced them; a stream carries `server_ms` with each
        snapshot so the reader can measure the transport instead of inferring it.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(b": stream\n\n")
            self.wfile.flush()
        except OSError:
            return
        while True:
            payload = self._status_payload()
            payload["server_ms"] = int(time.time() * 1000)
            try:
                self.wfile.write(b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            time.sleep(1.0)

    def do_GET(self) -> None:
        if not security_headers_unambiguous(self.headers):
            self._send_json(400, {"error": "ambiguous security headers"})
            return
        if not bodyless_request(self.headers):
            self._send_json(400, {"error": "GET requests cannot carry a body"})
            return
        if not self._authorized(require_token=False):
            self._send_json(403, {"error": "forbidden"})
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        # The status stream carries exactly what `/status` carries, so it takes the
        # same authorisation: adding it to the protected side would mean a caller
        # that may read the snapshot may not follow it.
        if path not in ("/sentinel/status", "/status", "/health",
                        "/sentinel/status/stream", "/status/stream") and not self._authorized():
            self._send_json(401, {"error": "unauthorized"})
            return

        if path in ("/sentinel/status", "/status", "/health"):
            self._send_json(200, self._status_payload())

        elif path in ("/sentinel/status/stream", "/status/stream"):
            self._stream_status()


        elif path == "/sentinel/network/forecast":
            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            instance_id = (qs.get("instance_id", ["slot-0"])[0] or "slot-0").strip()
            if (not instance_id or len(instance_id) > 128
                    or any(ord(char) < 32 for char in instance_id)):
                self._send_json(400, {"error": "invalid_instance_id"})
                return
            rtt_ms = None
            if "rtt_ms" in qs:
                try:
                    rtt_ms = float(qs["rtt_ms"][0])
                except ValueError:
                    self._send_json(400, {"error": "invalid_rtt_ms"})
                    return
                if not math.isfinite(rtt_ms) or not 0 <= rtt_ms <= 1_000_000:
                    self._send_json(400, {"error": "invalid_rtt_ms"})
                    return
            try:
                received = _query_int(qs, "received", 0)
                sent = _query_int(qs, "sent", 1)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if received < 0 or sent < 0:
                self._send_json(400, {"error": "invalid_packet_counts"})
                return
            sent = max(sent, 1)
            with self._forecasters_lock:
                fc = self._forecasters.get(instance_id)
                if fc is None:
                    if len(self._forecasters) >= self._max_forecasters:
                        self._forecasters.popitem(last=False)
                    fc = NetworkForecaster()
                    self._forecasters[instance_id] = fc
                else:
                    self._forecasters.move_to_end(instance_id)
                snap = fc.observe(rtt_ms, received=received, sent=sent)
            self._send_json(200, {
                "status": "ok",
                "instance_id": instance_id,
                **snap.as_dict(),
            })

        elif path == "/sentinel/combat/mob":
            query = qs.get("name", [""])[0] or qs.get("id", [""])[0]
            try:
                grade_num = _query_int(qs, "grade", 1)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            lang = qs.get("lang", ["fr"])[0]

            mob = self.repo.find_monster(query)
            if not mob:
                self._send_json(404, {"error": "monster_not_found", "query": query})
                return

            gr = mob.get_grade(grade_num)
            self._send_json(200, {
                "status": "ok",
                "id": mob.id,
                "name": mob.get_name(lang),
                "is_boss": mob.is_boss,
                "grade": {
                    "grade": gr.grade,
                    "level": gr.level,
                    "hp": gr.life_points,
                    "ap": gr.action_points,
                    "mp": gr.movement_points,
                    "neutral_res": gr.neutral_res,
                    "earth_res": gr.earth_res,
                    "fire_res": gr.fire_res,
                    "water_res": gr.water_res,
                    "air_res": gr.air_res,
                    "fixed_res": gr.fixed_res,
                }
            })

        elif path == "/sentinel/combat/all_mobs":
            lang = qs.get("lang", ["fr"])[0]
            mobs_list = []
            for m in self.repo.monsters_by_id.values():
                mobs_list.append({
                    "id": m.id,
                    "name": m.get_name(lang),
                    "name_fr": m.name_fr,
                    "name_en": m.name_en,
                    "name_es": m.name_es,
                    "grades_count": len(m.grades),
                })
            self._send_json(200, {"status": "ok", "monsters": mobs_list})

        elif path == "/sentinel/combat/spells":
            try:
                breed_id = _query_int(qs, "breed", 8)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            lang = qs.get("lang", ["fr"])[0]
            spells = self.repo.get_breed_spells(breed_id)
            res_spells = []
            for s in spells:
                res_spells.append({
                    "id": s.id,
                    "name": s.get_name(lang),
                    "ap_cost": s.ap_cost,
                    "min_range": s.min_range,
                    "max_range": s.max_range,
                    "cast_in_line": s.cast_in_line,
                    "max_cast_per_turn": s.max_cast_per_turn,
                    "effects": [
                        {
                            "element": e.element,
                            "min": e.min_roll,
                            "max": e.max_roll,
                            "crit_min": e.crit_min_roll,
                            "crit_max": e.crit_max_roll,
                        }
                        for e in s.effects
                    ]
                })
            self._send_json(200, {"status": "ok", "breed_id": breed_id, "spells": res_spells})

        elif path == "/sentinel/navigation/zaaps":
            self._send_json(200, {"status": "ok", "zaaps": self.world_graph.get_all_zaaps()})

        elif path == "/sentinel/resources/all":
            self._send_json(200, {
                "status": "ok",
                "total_resources": len(self.resource_graph.resources),
                "resources": [
                    {
                        "id": r.id,
                        "name_fr": r.name_fr,
                        "name_en": r.name_en,
                        "name_es": r.name_es,
                        "profession": r.profession,
                        "level_req": r.level_req,
                    }
                    for r in self.resource_graph.resources
                ],
            })

        elif path == "/sentinel/quests/all":
            self._send_json(200, {
                "status": "ok",
                "total_quests": len(self.quest_graph.guides),
                "quests": [g.to_dict() for g in self.quest_graph.guides],
            })

        elif path == "/sentinel/quests/guide":
            q_id = qs.get("id", [""])[0] or qs.get("q", [""])[0]
            guides = self.quest_graph.search_guides(q_id)
            if guides:
                self._send_json(200, {"status": "ok", "guide": guides[0].to_dict()})
            else:
                self._send_json(404, {"error": "guide_not_found", "query": q_id})

        else:
            self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"})
            return
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send_json(415, {"error": "unsupported_media_type"})
            return
        try:
            content_len = content_length(self.headers, _MAX_BODY)
        except OverflowError:
            self._send_json(413, {"error": "body_too_large"})
            return
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        try:
            body = self.rfile.read(content_len) if content_len > 0 else b"{}"
        except TimeoutError:
            self._send_json(400, {"error": "incomplete_request_body"})
            return
        if len(body) != content_len:
            self._send_json(400, {"error": "incomplete_request_body"})
            return

        try:
            req = json.loads(body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "invalid_json"})
            return
        if not isinstance(req, dict):
            self._send_json(400, {"error": "invalid_json"})
            return

        if self.path in ("/sentinel/telemetry/ui", "/telemetry/ui"):
            status_file = REPO_ROOT / "data" / "ui_dispatcher_status.json"
            temporary = None
            try:
                status_file.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                        "w", encoding="utf-8", delete=False,
                        dir=str(status_file.parent), prefix=status_file.name + ".") as handle:
                    temporary = handle.name
                    json.dump(req, handle)
                os.replace(temporary, status_file)
                temporary = None
                self._send_json(200, {"status": "ok", "ui_dispatcher": req})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            finally:
                if temporary is not None:
                    try:
                        os.unlink(temporary)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        logger.debug("could not remove telemetry temp file: %s", exc)
            return

        elif self.path == "/sentinel/eval_chat":
            sender = req.get("sender", "Unknown")
            text = req.get("text", "")
            is_mod = bool(req.get("is_mod", False))
            instance_id = req.get("instance_id", "slot-0")

            res = self.classifier.evaluate_message(sender, text, is_mod)
            res["instance_id"] = instance_id
            res["timestamp"] = time.time()
            self._send_json(200, res)

        elif self.path == "/sentinel/eval_modal":
            text = req.get("text", "")
            instance_id = req.get("instance_id", "slot-0")

            res = self.vision.evaluate_modal_text(text)
            res["instance_id"] = instance_id
            res["timestamp"] = time.time()
            self._send_json(200, res)

        elif self.path == "/sentinel/combat/calculate_damage":
            spell_id_or_name = req.get("spell")
            char_dict = req.get("character", {})
            target_dict = req.get("target", {})
            monster_query = req.get("monster")
            try:
                grade_num = _payload_int(req, "monster_grade", 1)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            spell = self.repo.find_spell(spell_id_or_name)
            if not spell:
                self._send_json(404, {"error": "spell_not_found", "spell": spell_id_or_name})
                return

            char = _safe_char_stats(char_dict)

            if monster_query:
                mob = self.repo.find_monster(monster_query)
                if not mob:
                    self._send_json(404, {"error": "monster_not_found", "monster": monster_query})
                    return
                target = TargetStats.from_monster_grade(mob, grade_num)
            elif target_dict:
                target = _safe_target_stats(target_dict)
            else:
                target = TargetStats()

            res = DofusDamageCalculator.calculate_spell_damage(spell, char, target)
            self._send_json(200, {
                "status": "ok",
                "spell_id": res.spell_id,
                "spell_name": res.spell_name,
                "ap_cost": res.ap_cost,
                "damage_min": res.total_min,
                "damage_max": res.total_max,
                "damage_avg": res.total_avg,
                "crit_min": res.crit_total_min,
                "crit_max": res.crit_total_max,
                "crit_avg": res.crit_total_avg,
                "crit_rate": res.crit_rate,
                "expected_damage": res.expected_value,
                "ap_efficiency": res.ap_efficiency,
            })

        elif self.path == "/sentinel/combat/best_combo":
            char_dict = req.get("character", {})
            spells_list = req.get("spells")
            monster_query = req.get("monster", "Bouftou")
            try:
                grade_num = _payload_int(req, "monster_grade", 1)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            char = _safe_char_stats(char_dict)

            mob = self.repo.find_monster(monster_query)
            if not mob:
                self._send_json(404, {"error": "monster_not_found", "monster": monster_query})
                return
            target = TargetStats.from_monster_grade(mob, grade_num)

            available: List[SpellInfo] = []
            if spells_list:
                for sp_id in spells_list:
                    sp = self.repo.find_spell(sp_id)
                    if sp:
                        available.append(sp)
            else:
                breed_id = char_dict.get("breed_id", 8)  # default Iop
                available = self.repo.get_breed_spells(breed_id)

            opt = SpellRotationOptimizer.optimize_turn(char, available, target)
            self._send_json(200, {"status": "ok", **opt.to_dict()})

        elif self.path == "/sentinel/combat/tactical_plan":
            char_dict = req.get("character", {})
            monster_query = req.get("monster", "Bouftou")
            try:
                grade_num = _payload_int(req, "monster_grade", 1)
                dist = _payload_int(req, "distance_cells", 3)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            try:
                hp_pct = float(req.get("hp_percent", 1.0))
            except (TypeError, ValueError):
                self._send_json(400, {"error": "invalid_hp_percent"})
                return

            char = _safe_char_stats(char_dict)
            mob = self.repo.find_monster(monster_query)
            if not mob:
                self._send_json(404, {"error": "monster_not_found", "monster": monster_query})
                return
            target = TargetStats.from_monster_grade(mob, grade_num)

            breed_id = char_dict.get("breed_id", 8) if char_dict else 8
            available = self.repo.get_breed_spells(breed_id)

            # 1. Fast episodic skill memory recall (<0.05ms)
            cached_skill = self.memory.query_skill(breed_id, mob.name_fr, dist, hp_pct)
            if cached_skill and cached_skill.reward_achieved >= 10.0:
                self._send_json(200, {
                    "status": "ok",
                    "source": "EPISODIC_MEMORY",
                    "stance": cached_skill.stance,
                    "target_name": mob.name_fr,
                    "target_hp": target.current_hp,
                    "estimated_damage": 0.0,
                    "multi_turn_projected_damage": 0.0,
                    "action_sequence": [{"spell_name": s, "type": "EPISODIC_SKILL"} for s in cached_skill.proven_sequence],
                    "explanation": f"Retrieved proven tactical skill from Episodic Memory (reward: {cached_skill.reward_achieved}).",
                    "value_score": 0.99,
                })
                return

            # 2. Otherwise run multi-turn tactical engine and record outcome
            plan = TacticalCombatEngine.plan_tactical_turn(char, target, available, distance_cells=dist, char_hp_percent=hp_pct)
            if plan.value_score >= 0.85:
                spell_names = [a.get("spell_name", "") for a in plan.action_sequence if a.get("spell_name")]
                self.memory.record_outcome(
                    breed_id=breed_id,
                    target_name=mob.name_fr,
                    distance_cells=dist,
                    char_hp_percent=hp_pct,
                    stance=plan.stance.value,
                    action_sequence=spell_names,
                    reward=plan.value_score * 15.0,
                )

            self._send_json(200, {
                "status": "ok",
                "source": "TACTICAL_WORLD_MODEL",
                "stance": plan.stance.value,
                "target_name": plan.target_name,
                "target_hp": plan.target_hp,
                "estimated_damage": plan.estimated_damage,
                "multi_turn_projected_damage": plan.multi_turn_projected_damage,
                "action_sequence": plan.action_sequence,
                "explanation": plan.explanation,
                "value_score": plan.value_score,
            })

        elif self.path == "/sentinel/navigation/path":
            c_from = req.get("from", [4, -19])
            c_to = req.get("to", [4, -18])
            allow_zaap = bool(req.get("allow_zaap", True))
            lang = req.get("lang", "fr")
            path = self.world_graph.find_path(tuple(c_from), tuple(c_to), allow_zaap=allow_zaap, lang=lang)
            self._send_json(200, {"status": "ok", "path": path.to_dict()})

        elif self.path == "/sentinel/resources/search":
            query = req.get("query", "fer")
            near = req.get("near")
            near_tuple = tuple(near) if near else None
            try:
                max_r = _payload_int(req, "max_results", 8)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            spots = self.resource_graph.search_spots(query, near_pos=near_tuple, max_results=max_r)
            self._send_json(200, {
                "status": "ok",
                "query": query,
                "total_spots": len(spots),
                "spots": [s.to_dict() for s in spots],
            })

        elif self.path == "/sentinel/resources/farm_loop":
            res_q = req.get("resource", "blé")
            start = tuple(req.get("start", [4, -19]))
            try:
                max_maps = _payload_int(req, "max_maps", 6)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            loop = self.resource_graph.generate_farm_loop(res_q, start_coord=start, max_maps=max_maps)
            if loop:
                self._send_json(200, {"status": "ok", "farm_loop": loop.to_dict()})
            else:
                self._send_json(404, {"error": "no_spots_found_for_resource", "resource": res_q})

        elif self.path == "/sentinel/nlp/query":
            text = req.get("text", "")
            curr_pos = tuple(req.get("current_pos", [4, -19]))
            result = self.nlp_engine.process_query(text, current_pos=curr_pos)
            self._send_json(200, {"status": "ok", "result": result.to_dict()})

        elif self.path == "/sentinel/parse_command":
            cmd_text = req.get("command", "").strip()
            target_slot = req.get("target_slot", "all")
            char_dict = req.get("character")
            curr_pos = tuple(req.get("current_pos", [4, -19]))

            directive = None
            confidence = 0.85
            explanation = "Intent parsing"
            metadata: dict[str, Any] = {}

            cmd_lower = cmd_text.lower()

            # Check if this is a combat inquiry or attack command
            if any(w in cmd_lower for w in ["combo", "attack", "attaque", "ataca", "kill", "tuer", "matar", "rotation", "degats", "damage"]):
                # Extract monster if mentioned
                target_mob = None
                for m in self.repo.monsters_by_id.values():
                    for n in (m.name_fr, m.name_en, m.name_es):
                        if n.lower() in cmd_lower:
                            target_mob = m
                            break
                    if target_mob:
                        break

                if target_mob:
                    char = _safe_char_stats(char_dict) if char_dict else CharacterStats(action_points=10, strength=300, power=40)
                    available = self.repo.get_breed_spells(char_dict.get("breed_id", 8) if char_dict else 8)
                    target = TargetStats.from_monster_grade(target_mob, 1)
                    plan = TacticalCombatEngine.plan_tactical_turn(char, target, available)

                    directive = "EXECUTE_TACTICAL_PLAN"
                    confidence = 0.98
                    explanation = f"Tactical Stance: {plan.stance.value} against {target_mob.name_fr} - {plan.explanation}"
                    metadata = {
                        "stance": plan.stance.value,
                        "target_name": plan.target_name,
                        "target_hp": plan.target_hp,
                        "rotation": plan.action_sequence,
                        "multi_turn_projected_damage": plan.multi_turn_projected_damage,
                        "value_score": plan.value_score,
                    }

            if not directive:
                # 1. Semantic NLP Analysis for Navigation, Resources, Quests & Bot Orders
                nlp_res = self.nlp_engine.process_query(cmd_text, current_pos=curr_pos)
                if nlp_res.intent.value != "UNKNOWN":
                    directive = nlp_res.execution_payload.get("action") or nlp_res.intent.value
                    confidence = nlp_res.confidence
                    explanation = nlp_res.message_reply
                    metadata = {
                        "nlp_reply": nlp_res.message_reply,
                        "detected_lang": nlp_res.detected_lang,
                        **nlp_res.execution_payload,
                    }

            if not directive:
                if any(w in cmd_lower for w in ["follow", "suis", "suivre", "lead"]):
                    directive = "FOLLOW"
                    confidence = 0.95
                    explanation = "Set instance to follow leader"
                elif any(w in cmd_lower for w in ["join", "combat", "fight", "rejoins", "epee"]):
                    directive = "AUTO_JOIN_COMBAT"
                    confidence = 0.96
                    explanation = "Auto-join team fights on map"
                elif any(w in cmd_lower for w in ["pass", "passe", "tour", "skip"]):
                    directive = "PASS_TURN"
                    confidence = 0.98
                    explanation = "Auto pass turn in combat after natural human delay"
                elif any(w in cmd_lower for w in ["stop", "pause", "arret", "arrete"]):
                    directive = "STOP"
                    confidence = 0.99
                    explanation = "Stop all active automated co-op directives"
                elif any(w in cmd_lower for w in ["farm", "mob", "recolte", "harvest", "craft"]):
                    directive = "AUTO_FARM"
                    confidence = 0.90
                    explanation = "Highlight and engage target farm resources"
                else:
                    directive = "CUSTOM_ACTION"
                    confidence = 0.70
                    explanation = f"Custom action: {cmd_text}"

            resp_data = {
                "status": "ok",
                "directive": directive,
                "confidence": confidence,
                "explanation": explanation,
                "target_slot": target_slot,
                "timestamp": time.time(),
            }
            if metadata:
                resp_data["metadata"] = metadata

            # Record the sentence itself. This endpoint currently answers, and nothing anywhere keeps the
            # player's wording, which is why every model in this repo is scored on generated frames: the
            # live trajectories contain 7 distinct goals, all machine-written. CUSTOM_ACTION is the case
            # worth harvesting -- the cascade gave up and labelled it a custom action.
            try:
                from agent.commands import learned_model as _learned_model
                from ai.utterance_capture import record as _record_utterance

                _mp = _learned_model()
                _mv = None
                if _mp is not None:
                    _p = _mp.predict(cmd_text)
                    _mv = {"intent": _p.get("intent"), "confidence": _p.get("confidence"),
                           "source": "shadow"}
                _lang = (metadata or {}).get("detected_lang")
                if not _lang:
                    # the engine only reports a language when it matched something, so most real sentences
                    # would arrive unlabeled -- and an unlabelled set cannot show whether de/es are broken
                    from ai.lang_detect import detect

                    _d = detect(cmd_text)
                    _lang = _d.lang if _d.decided else None
                _record_utterance(
                    cmd_text, instance=target_slot or "",
                    lang=_lang,
                    engine={"intent": directive, "confidence": confidence},
                    model=_mv,
                    resolved_tool=None if directive == "CUSTOM_ACTION" else directive,
                    channel="parse_command")
            except Exception as exc:
                # capture is append-only and must never break a command
                logger.warning("[sentinel] command capture failed: %s", exc)

            self._send_json(200, resp_data)

        else:
            self._send_json(404, {"error": "not_found"})


def run_sentinel_service(host: str = "127.0.0.1", port: Optional[int] = None) -> None:
    port = sentinel_port() if port is None else int(port)
    logger.info(f"Starting Singleton AI Sentinel Daemon on http://{host}:{port}...")
    server = ThreadedHTTPServer((host, port), SentinelHTTPHandler)
    logger.info("Serving Singleton AI Sentinel for all 4 instances with ZERO RAM DUPLICATION.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down Sentinel Daemon...")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_sentinel_service()


