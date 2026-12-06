"""Where the client bridge actually is.

The bridge binds a port at startup and publishes it to `bridge_port.txt`. Hardcoding
8893 on this side was a real outage: something on the machine held 8893, the bridge
fell back (or failed), and every directive went to a port nobody was serving. The
symptom was "the app is running but the AI does nothing" — the loop took one step,
every call failed, and it exited looking like it had finished.

So: ask the bridge where it is, fall back to the documented default only when there is
no answer. One resolver, used by every caller, because three copies of a default port
is three chances to disagree.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from generated.contracts import validate_bridge_health
from agent.paths import app_data_root

logger = logging.getLogger(__name__)


def _default_port() -> int:
    ports = os.environ.get("DOFUS_BRIDGE_PORTS", "")
    for candidate in ports.split(","):
        try:
            port = int(candidate.strip())
        except (TypeError, ValueError):
            continue
        if 0 < port < 65536:
            return port

    try:
        port = int(os.environ.get("DOFUS_BRIDGE_BASE_PORT", "8893"))
    except (TypeError, ValueError):
        return 8893
    return port if 0 < port < 65536 else 8893


DEFAULT_PORT = _default_port()

# Direct opener for loopback calls. urllib.request.urlopen honours HTTP_PROXY from
# the environment; a globally-set proxy (e.g. VPN client) would route 127.0.0.1
# through it, adding a hop and a failure point. Loopback must never be proxied.
_NO_PROXY = urllib.request.ProxyHandler({})
_LOCAL_OPENER = urllib.request.build_opener(_NO_PROXY)
_ENV_OPENER = urllib.request.build_opener()

_secret_filename = os.environ.get("DOFUS_LOCAL_SECRET_FILENAME", "").strip()
SECRET_FILENAME = (
    _secret_filename
    if _secret_filename not in ("", ".", "..")
    and "/" not in _secret_filename and "\\" not in _secret_filename
    else "local_secret"
)


def local_opener() -> urllib.request.OpenerDirector:
    """An opener that ignores HTTP_PROXY/HTTPS_PROXY. Use it for 127.0.0.1."""
    return _LOCAL_OPENER


def opener_for(url: str) -> urllib.request.OpenerDirector:
    """Direct opener for a loopback URL, the environment's opener otherwise."""
    try:
        host = urllib.parse.urlsplit(url).hostname or ""
    except ValueError:
        host = ""
    return _LOCAL_OPENER if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0") else _ENV_OPENER


def state_dir() -> Path:
    return app_data_root()


def _secret_path() -> Path:
    return state_dir() / SECRET_FILENAME


def ensure_local_secret() -> str:
    """Return the shared authorization secret, creating the file if absent.

    An explicit `DOFUS_RUN_TOKEN` wins; otherwise the per-user file is
    authoritative and the first process creates it atomically. This is separate
    from `DOFUS_SESSION_TOKEN`, which proves process provenance.
    """
    env = os.environ.get("DOFUS_RUN_TOKEN", "").strip()
    if env:
        return env
    path = _secret_path()
    try:
        if os.name != "nt":
            if path.stat().st_mode & 0o077:
                path.chmod(0o600)
        existing = path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.debug("[bridge] secret read failed: %s", exc)
        return ""
    candidate = secrets.token_hex(32)
    temporary = path.with_name(path.name + "." + secrets.token_hex(8) + ".tmp")
    temp_created = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(temporary), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        temp_created = True
        try:
            payload = memoryview(candidate.encode("ascii"))
            while payload:
                written = os.write(fd, payload)
                if written <= 0:
                    raise OSError("short write while creating local secret")
                payload = payload[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        # Publish a fully written same-directory temp file atomically. Windows
        # rename refuses an existing destination; Unix hard-link creation does
        # the same without replacing the winner.
        try:
            if os.name == "nt":
                os.rename(str(temporary), str(path))
            else:
                os.link(str(temporary), str(path))
            return candidate
        except FileExistsError:
            try:
                if os.name != "nt" and path.stat().st_mode & 0o077:
                    path.chmod(0o600)
                return path.read_text(encoding="utf-8").strip()
            except OSError:
                return ""
    except OSError:
        return ""
    finally:
        if temp_created:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.debug("[bridge] temp secret cleanup failed: %s", exc)


def local_secret() -> str:
    """Secret every loopback caller must present, or "" when unavailable.

    Read on every call (no cache): the host may create the file after a service
    has started.
    """
    return ensure_local_secret()


def local_headers() -> dict:
    """Authorization header for a loopback call, or {} when no secret exists."""
    secret = local_secret()
    return {"Authorization": "Bearer " + secret} if secret else {}


def bridge_port() -> int:
    """Port the bridge published, or the default if unknown."""
    try:
        port = int((state_dir() / "bridge_port.txt").read_text(encoding="utf-8").strip())
        return port if 0 < port < 65536 else DEFAULT_PORT
    except (OSError, ValueError):
        return DEFAULT_PORT


def directive_url(host: str = "127.0.0.1") -> str:
    return "http://%s:%d/directive" % (host, bridge_port())


def base_url(host: str = "127.0.0.1") -> str:
    return "http://%s:%d/" % (host, bridge_port())


def reachable(host: str = "127.0.0.1", timeout: float = 1.5) -> bool:
    """Is the authenticated Dofus bridge answering at its advertised port?

    A generic HTTP response is not enough: after a forced exit, another local
    service may own the stale advertised port and return a 404. Require the
    bridge's health schema so startup fails closed when the owner is wrong.
    """
    return client_count(host, timeout) is not None


def client_count(host: str = "127.0.0.1", timeout: float = 2.0) -> Optional[int]:
    """Number of client windows the host has open, or None if unknown.

    `GET /agent/health` costs no game packet. A directive is not an alternative:
    with no window the bridge answers "no client instance is running" without
    reaching a page.
    """
    url = "http://%s:%d/agent/health" % (host, bridge_port())
    request = urllib.request.Request(url, headers=local_headers())
    try:
        with local_opener().open(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001 - any failure means "unknown", never "zero"
        return None
    if not isinstance(payload, dict) or validate_bridge_health(payload) or payload.get("status") != "ok":
        return None
    count = payload.get("instances")
    return count if isinstance(count, int) and count >= 0 else None
