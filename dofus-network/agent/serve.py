"""HTTP service for the agent layer (stdlib only, default 127.0.0.1:8895).

Endpoints:

    GET  /agent/health          service + recorder stats
    GET  /agent/tools           full tool schema (the text-to-action contract)
    GET  /agent/prompt          full and compact system prompts (SFT/serving)
    GET  /agent/stats           recorder counters
    GET  /agent/trajectory      last N records (?limit=50)
    POST /agent/preview         rank tools for a local snapshot without taking an action
    POST /agent/execute         {"tool": ..., "args": {...}, "instance", "goal",
                                 "source", "observation"?}
    POST /agent/goal            {"text"|"goal": ..., "instance", "observation"?}
    POST /agent/observe         {"observation": {...}, "instance", "goal"}

Observations are a stream, not a per-request field. ``/agent/observe`` pushes a
game-state snapshot and makes it current; every later ``/agent/execute`` and
``/agent/goal`` records that snapshot alongside the action, tagged with its age
and with ``observation_source`` = ``"carried"``. Passing ``observation`` in the
request body instead stamps it as ``"call"`` and age 0. Either way the step
record carries the state the decision was made against, which is what the
observation-conditioned SFT pairs need -- before this, all 2,759 recorded steps
had ``observation: null``.

The C# bridge (added next) will long-poll a directive queue here; until then
the service is useful on its own: it executes knowledge and navigation calls,
records goals, and exposes the schema for tooling.

Usage::

    python -m agent.serve --port 8895
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import logging
import os
import socket
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.bridge import local_secret
from agent.http_safety import (BoundedThreadingMixIn, bodyless_request,
                               content_length,
                               host_allowed, origin_allowed)
from agent.config import (net_daemon_port, normalize_sentinel_url,
                          sentinel_url as default_sentinel_url)
from agent.console_guard import install as install_console_guard
from agent.executor import ToolExecutor
from agent.jsonio import dumps_bytes, loads
from agent.local_policy import LocalPolicy, PolicyUnavailable
from agent.recorder import DEFAULT_ROOT as RECORDER_ROOT, TrajectoryRecorder
from agent.runtime import AgentRuntime
from agent.schema import TOOL_SCHEMA
from agent.tool_dataset import SYSTEM_PROMPT, SYSTEM_PROMPT_COMPACT

logger = logging.getLogger("dofus.agent.serve")

# Distinct from a crash: the host reads it and attaches to the running daemon.
EXIT_PORT_TAKEN = 3

# -- loopback control-plane guard -------------------------------------------
#
# A web page can POST to 127.0.0.1 without a CORS preflight by sending
# `Content-Type: text/plain`; the browser delivers the request and only hides
# the response. The page cannot read the per-user secret file, so a bearer
# token plus an exact Origin/Host check removes that whole class of drive-by
# requests. There is no login: every legitimate caller runs as this user and
# reads the same file (agent/bridge.py:local_headers()).

def _origin_allowed(origin: str) -> bool:
    return origin_allowed(origin)


def _host_allowed(host: str, port: int) -> bool:
    """Reject DNS rebinding: a browser resolving evil.example to 127.0.0.1
    still sends `Host: evil.example`, which is not one of these."""
    return host_allowed(host, port)


def _bearer_matches(supplied: str, secret: str) -> bool:
    """Match the Bearer form or legacy raw form accepted by the host and relay."""
    if not secret:
        return False
    value = (supplied or "").strip()
    return (hmac.compare_digest(value, "Bearer " + secret)
            or hmac.compare_digest(value, secret))


def service_present(host: str, port: int) -> bool:
    """Whether something already answers on this address.

    This is a fast preflight. `AgentHTTPServer.server_bind()` also requests an
    exclusive Windows bind, which closes the race where two launchers pass this
    probe before either one owns the port. The original duplicate-listener
    incident was measured 2026-10-29: pids 17476 and 9996 both held :8895,
    each with its own instance table.
    """
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    try:
        with socket.create_connection((probe_host, port), timeout=0.6):
            return True
    except OSError:
        return False


class AgentHTTPServer(BoundedThreadingMixIn, HTTPServer):

    def server_bind(self) -> None:
        # HTTPServer enables SO_REUSEADDR by default. On Windows that can let a
        # second process bind the same address and split requests between two
        # independent instance tables. Request exclusive ownership before bind.
        if os.name == "nt":
            self.allow_reuse_address = False
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if exclusive is not None:
                self.socket.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        super().server_bind()

    # TCPServer defaults the accept backlog to 5. 128 is the common Linux
    # default and costs nothing idle; a stdlib-depth queue is simply too short
    # for a burst of short connections. Note this did *not* change the ~4.8% of
    # requests that fail under the stress harness's sustained mixed load (the
    # ratio was the same before and after), so that failure is elsewhere --
    # recorded in the 2026-11-07 stress report as unconfirmed.
    request_queue_size = 128

    # Same bounded handler pool as Sentinel and combat; preserving 512 keeps
    # health responsive under the 160-connection half-open stress case.
    max_concurrent_requests = 512

    def __init__(
        self,
        address: tuple[str, int],
        runtime: AgentRuntime,
        recorder: TrajectoryRecorder,
        brain=None,
        *, observation_only: bool = False,
    ) -> None:
        super().__init__(address, AgentRequestHandler)
        self.runtime = runtime
        self.recorder = recorder
        self.executor: ToolExecutor = runtime.executor
        self.brain = brain
        self.observation_only = observation_only
        self.local_policy = LocalPolicy()

    def handle_error(self, request, client_address) -> None:
        """A client that hangs up is not a server error.

        ``socketserver`` prints a full traceback for every exception raised
        while serving, including ``ConnectionResetError`` /
        ``ConnectionAbortedError`` when the peer simply went away. The 2026-11-07
        stress run logged 159 of them for force-closed test sockets, which buries
        the tracebacks that do matter. Those are demoted to debug; anything else
        still goes through the default handler.
        """
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            logger.debug("client %s disconnected: %s: %s",
                         client_address, type(exc).__name__, exc)
            return
        super().handle_error(request, client_address)


class AgentRequestHandler(BaseHTTPRequestHandler):
    server: AgentHTTPServer
    protocol_version = "HTTP/1.1"

    # Without a per-connection timeout a client that sends a Content-Length
    # header and then stalls pins its handler thread forever: measured 2026-11-07,
    # 160 half-open bodies grew the process from 6 to 166 threads and the test
    # had to force-close every socket. StreamRequestHandler applies this to the
    # accepted socket, and BaseHTTPRequestHandler catches TimeoutError and
    # closes the connection, so a stalled body costs one thread for 15 s.
    timeout = 15

    # -- plumbing ------------------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - base signature
        logger.debug("%s - %s", self.address_string(), format % args)

    def _cors_origin(self) -> Optional[str]:
        origin = (self.headers.get("Origin") or "").strip()
        return origin if origin and _origin_allowed(origin) else None

    def _authorized(self, require_token: bool = True) -> bool:
        # Match the desktop parser: ambiguous security headers must not be
        # interpreted differently by different HTTP stacks.
        for name in ("Host", "Origin", "Authorization", "Content-Type"):
            if len(self.headers.get_all(name, []) or []) > 1:
                return False
        if not _host_allowed(self.headers.get("Host", ""), self.server.server_port):
            return False
        origin = (self.headers.get("Origin") or "").strip()
        if origin and not _origin_allowed(origin):
            return False
        if require_token:
            return _bearer_matches(self.headers.get("Authorization", ""), local_secret())
        return True

    def _send_json(self, status: int, payload: Any) -> None:
        body = dumps_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        origin = self._cors_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _send_fail(self, status: int, payload: Any) -> None:
        """Send an error and close the connection.

        HTTP/1.1 keeps the connection alive, so when a body was rejected
        *before it was fully read* the unread bytes stay in the socket buffer
        and the next ``handle_one_request`` parses them as a fresh request.
        Measured 2026-11-07: an oversized POST followed by ``GET /agent/health``
        produced a second, attacker-influenced ``501`` on the same connection.
        Closing after an error removes the desync.
        """
        self.close_connection = True
        self._send_json(status, payload)

    def _read_json(self) -> Optional[Dict[str, Any]]:
        # This service supports one bounded Content-Length body only. Reject
        # chunked or ambiguous framing so unread bytes cannot become a second
        # request on the persistent HTTP/1.1 connection.
        try:
            length = content_length(self.headers, 8 * 1024 * 1024)
        except (ValueError, OverflowError):
            return None
        if length <= 0:
            return None
        try:
            raw = self.rfile.read(length)
        except TimeoutError:
            # A body that stops arriving must not become a traceback: the
            # handler timeout (15 s) fires here and the caller gets a 400.
            return None
        if len(raw) != length:
            return None
        try:
            payload = loads(raw)
        except (ValueError, UnicodeDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def _bodyless_request(self) -> bool:
        """Reject framed bodies on methods whose handlers do not consume a body."""
        return bodyless_request(self.headers)

    def _query(self) -> Dict[str, str]:
        parsed = urlparse(self.path)
        return {key: values[0] for key, values in parse_qs(parsed.query).items()}

    # -- routes --------------------------------------------------------------

    def do_OPTIONS(self) -> None:  # noqa: N802 - base signature
        # A preflight never carries the Authorization header, so it is answered
        # without one -- but only for an allowed Origin/Host pair.
        if not self._bodyless_request():
            self._send_fail(400, {"error": "OPTIONS requests cannot carry a body"})
            return
        if not self._authorized(require_token=False):
            self._send_fail(403, {"error": "forbidden"})
            return
        origin = self._cors_origin()
        self.send_response(204)
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802 - base signature
        if not self._bodyless_request():
            self._send_fail(400, {"error": "GET requests cannot carry a body"})
            return
        if not self._authorized():
            self._send_fail(401, {"error": "unauthorized"})
            return
        path = urlparse(self.path).path
        if path == "/agent/health":
            self._send_json(200, {
                "status": "ok",
                "service": "dofus-agent",
                "tools": len(TOOL_SCHEMA["tools"]),
                "languages": TOOL_SCHEMA["languages"],
                "policy": type(self.server.runtime.policy).__name__,
                # Observations pushed since start, and how stale the current one
                # is. Zero observations with non-zero steps means the bridge is
                # not streaming state and every recorded pair is
                # observation-blind.
                "observations_seen": self.server.runtime.observations_seen,
                "observation_age_ms": self.server.runtime.current_observation()[1],
                "recorder": self.server.recorder.stats(),
                "observation_only": self.server.observation_only,
                "local_preview": "/agent/preview",
            })
        elif path == "/agent/tools":
            self._send_json(200, TOOL_SCHEMA)
        elif path == "/agent/prompt":
            self._send_json(200, {
                "system_prompt": SYSTEM_PROMPT,
                "chars": len(SYSTEM_PROMPT),
                "student_system_prompt": SYSTEM_PROMPT_COMPACT,
                "student_chars": len(SYSTEM_PROMPT_COMPACT),
                "completion_format": '{"tool": "<name>", "args": {...}}',
            })
        elif path == "/agent/stats":
            self._send_json(200, self.server.recorder.stats())
        elif path == "/agent/trajectory":
            try:
                limit = int(self._query().get("limit", "50"))
            except ValueError:
                limit = 50
            self._send_json(200, {"records": self.server.recorder.tail(limit)})
        elif self.server.observation_only and path in ("/brain/health", "/brain/status"):
            from agent.brain_daemon import process_diagnostics
            self._send_json(200, {**process_diagnostics(), "status": "ok", "mode": "observation", "live_control": False,
                                  "local_preview": "/agent/preview",
                                  "observations_seen": self.server.runtime.observations_seen,
                                  "recorder": self.server.recorder.stats()})
        elif path == "/brain/health":
            if self.server.brain is None:
                self._send_json(503, {"status": "error", "error": "brain mode is off"})
            else:
                self._send_json(200, self.server.brain.health())
        elif path == "/net/status":
            if self.server.observation_only:
                self._send_json(503, {"error": "Network probes are unavailable in observation mode."})
                return
            # The network pipeline's own table: who owns each port, whether it is this run's, and
            # whether the relay can still serve a credentialed browser request. Read lazily and
            # import-guarded: the agent service must still answer if the network module is broken.
            try:
                from net.orchestrator import report_now
                self._send_json(200, report_now(refresh=bool(self._query().get("refresh"))))
            except Exception:  # noqa: BLE001 - a missing probe is reported, never hidden
                logger.exception("network status probe failed")
                self._send_json(200, {"error": "probe unavailable",
                                      "components": [], "problems": ["probe-unavailable"]})
        elif path == "/brain/status":
            if self.server.brain is None:
                self._send_json(503, {"status": "error", "error": "brain mode is off"})
            else:
                self._send_json(200, self.server.brain.status())
        else:
            self._send_json(404, {"error": f"unknown GET path {path}"})

    def do_POST(self) -> None:  # noqa: N802 - base signature
        if not self._authorized():
            self._send_fail(401, {"error": "unauthorized"})
            return
        # A JSON content type forces a CORS preflight in every browser. The
        # token is the primary control; this is the second lock, so a page
        # cannot reach the handler even if it somehow learns the token.
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send_fail(415, {"error": "Content-Type must be application/json"})
            return
        path = urlparse(self.path).path
        payload = self._read_json()
        if payload is None:
            # The body was never fully consumed, so the connection cannot be
            # reused: the unread bytes would be parsed as the next request.
            self._send_fail(400, {"error": "request body must be a JSON object"})
            return

        try:
            self._dispatch_post(path, payload)
        except Exception:  # noqa: BLE001 - a handler bug is a 500, not a dropped socket
            logger.exception("unhandled error serving POST %s", path)
            self._send_fail(500, {"error": "internal error"})

    def _dispatch_post(self, path: str, payload: Dict[str, Any]) -> None:
        if self.server.observation_only and path in (
                "/agent/execute", "/agent/goal", "/brain/start", "/brain/stop"):
            self._send_json(503, {"ok": False, "error": "This build records local observations. "
                                  "Live controls are unavailable."})
            return
        if path == "/agent/preview":
            try:
                self._send_json(200, self.server.local_policy.preview(payload))
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except PolicyUnavailable as exc:
                self._send_json(503, {"ok": False, "error": str(exc)})
        elif path == "/agent/execute":
            tool = str(payload.get("tool", ""))
            args = payload.get("args") or {}
            if not tool:
                self._send_fail(400, {"error": "missing 'tool'"})
                return
            # ``observation`` is optional on purpose: the runtime keeps the
            # freshest snapshot pushed to /agent/observe and stamps it (with its
            # age and provenance) onto the step record, so a bridge that streams
            # state does not have to repeat it in every action body.
            result = self.server.runtime.execute_tool(
                tool,
                args,
                instance=payload.get("instance"),
                goal=payload.get("goal"),
                source=str(payload.get("source", "live")),
                observation=payload.get("observation"),
            )
            self._send_json(200, result.as_dict())
        elif path == "/agent/goal":
            text = str(payload.get("text") or payload.get("goal") or "").strip()
            if not text:
                self._send_json(400, {"error": "missing 'text' or 'goal'"})
                return
            result = self.server.runtime.handle_goal(
                text,
                instance=payload.get("instance"),
                observation=payload.get("observation"),
            )
            self._send_json(200, result.as_dict())
        elif path == "/agent/observe":
            observation = payload.get("observation")
            if not isinstance(observation, dict):
                self._send_json(400, {"error": "missing 'observation' object"})
                return
            # Routed through the runtime, not the recorder: the snapshot has to
            # become the runtime's *current* observation so later /agent/execute
            # and /agent/goal calls can be stamped with it.
            record = self.server.runtime.observe(
                observation,
                goal=payload.get("goal"),
                source=str(payload.get("source", "live")),
            )
            self._send_json(200, {"ok": True, "record": record})
        elif path == "/brain/start":
            if self.server.brain is None:
                self._send_json(503, {"ok": False, "error": "brain mode is off"})
                return
            self._send_json(200, self.server.brain.start(payload))
        elif path == "/brain/stop":
            if self.server.brain is None:
                self._send_json(503, {"ok": False, "error": "brain mode is off"})
                return
            instance = payload.get("instance")
            self._send_json(200, self.server.brain.stop(
                instance=str(instance) if instance else None,
                stop_all=bool(payload.get("all")),
                why=str(payload.get("why") or "stopped by the host"),
            ))
        else:
            self._send_json(404, {"error": f"unknown POST path {path}"})


def _port_number(value: str) -> int:
    """A TCP port, where 0 means "let the OS pick a free one".

    Port 0 is the convention every suite in this tree binds with, so a service
    started from a test can never collide with a concurrent job; rejecting it
    made `run_brain.py --port 0` exit before it bound, which is exactly the
    shape of a service that silently never starts. 0 is a legal *request*; the
    kernel replaces it with a real port, and the caller reads the bound port
    back from the "listening on" line.
    """
    try:
        port = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("port must be an integer from 0 to 65535") from exc
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be an integer from 0 to 65535")
    return port


def _default_port() -> int:
    return net_daemon_port()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent.serve", description="Dofus agent HTTP service.",
        epilog="Run run_brain.py --preview FILE for one CPU prediction, "
               "--preview-example for a sample, or --replay FILE for saved snapshot evaluation.")
    parser.add_argument("--host", default=os.environ.get("DOFUS_AGENT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=_port_number, default=_default_port())
    parser.add_argument("--instance", default="default")
    parser.add_argument("--recorder-dir", type=Path,
                        default=RECORDER_ROOT)
    parser.add_argument("--sentinel-url", type=normalize_sentinel_url,
                        default=default_sentinel_url())
    parser.add_argument("--directive-url", default=None,
                        help="default: the port the app published to bridge_port.txt")
    parser.add_argument("--schedule", action="store_true",
                        help="wire ScheduleManager.active_objective as policy context (§C)")
    parser.add_argument("--brain", action="store_true",
                        help="serve the desktop's loopback observation and CPU preview endpoints")
    parser.add_argument("--observations-only", action="store_true",
                        help="record observations locally with live controls and network probes disabled")
    # Older desktop launchers still pass these switches when opening the service.
    parser.add_argument("--brain-policy", choices=["auto", "rule", "planner", "encoder"],
                        default="auto", help=argparse.SUPPRESS)
    parser.add_argument("--brain-log-dir", type=Path, default=None,
                        help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    # First statement on purpose: `logging.basicConfig` below adopts sys.stderr,
    # and every service this host launches is started with a redirected stdout
    # that outlives the host that opened it. See agent/console_guard.py.
    install_console_guard()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        args = build_parser().parse_args(argv)
    except ValueError as exc:
        logger.error("Invalid service configuration: %s", exc)
        return 2

    # The saved-snapshot replay worker is an offline library. Its installation
    # must never turn the desktop service into a live control plane.
    observation_only = args.observations_only or args.brain
    if observation_only:
        try:
            loopback = args.host.lower() == "localhost" or ipaddress.ip_address(args.host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            logger.error("Observation mode requires a loopback host.")
            return 2
        logger.info("Live controls are unavailable in this build. Recording local observations.")

    if service_present(args.host, args.port):
        logger.error(
            "another dofus agent service already answers on %s:%s; "
            "refusing to start a second control plane on the same port",
            args.host, args.port)
        return EXIT_PORT_TAKEN

    recorder = TrajectoryRecorder(root=args.recorder_dir, instance=args.instance)
    executor = ToolExecutor(
        sentinel_url=args.sentinel_url,
        directive_url=args.directive_url,
        recorder=recorder,
    )
    runtime = AgentRuntime(
        executor=executor, recorder=recorder, instance=args.instance)
    if args.schedule:
        try:
            from planning.schedule import build_schedule_stack

            # One constructor order, in `planning.schedule`, because this block had it wrong twice
            # over (Economy() without a cost model, Planner() without kb/cost/economy) and the
            # broad except below turned both TypeErrors into "running without objective context".
            sm = build_schedule_stack()
            sm.restore()
            runtime.objective_provider = sm.active_objective
            store = sm.economy.experience
            logger.info("§C objective context wired from ScheduleManager "
                        "(experience store: %d params, %d events seen)",
                        len(store), store.events_seen)
        except Exception as exc:  # noqa: BLE001
            logger.debug("schedule wiring failed: %s; running without objective context", exc)

    try:
        server = AgentHTTPServer((args.host, args.port), runtime, recorder,
                                 observation_only=observation_only)
    except OSError as exc:
        if service_present(args.host, args.port):
            logger.error("another dofus agent service won the bind race on %s:%s",
                         args.host, args.port)
            return EXIT_PORT_TAKEN
        logger.error("could not bind dofus agent service on %s:%s: %s",
                     args.host, args.port, exc)
        return 2
    logger.info(f"Dofus agent service listening on http://{args.host}:{server.server_port} "
                f"({len(TOOL_SCHEMA['tools'])} tools, policy {type(runtime.policy).__name__}, "
                f"trajectory {recorder.path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopping agent service.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
