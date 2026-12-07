"""Shared configuration for the desktop's Python services."""

from __future__ import annotations

import os
import urllib.parse
from typing import Mapping, Optional


def net_daemon_port(environ: Optional[Mapping[str, str]] = None) -> int:
    """Resolve the agent/brain HTTP port, including its legacy env fallback."""
    env = os.environ if environ is None else environ
    return _configured_port(env, ("DOFUS_NET_DAEMON_PORT", "DOFUS_AGENT_PORT"), 8895)


def sentinel_port(environ: Optional[Mapping[str, str]] = None) -> int:
    """Resolve the singleton sentinel port, separate from the combat brain."""
    env = os.environ if environ is None else environ
    return _configured_port(env, ("DOFUS_SENTINEL_PORT",), 8890)


def combat_brain_port(environ: Optional[Mapping[str, str]] = None) -> int:
    """Resolve the fight decision server port from its existing env setting."""
    env = os.environ if environ is None else environ
    return _configured_port(env, ("DOFUS_BRAIN_PORT",), 8891)


def sentinel_url(environ: Optional[Mapping[str, str]] = None) -> str:
    """Resolve and validate the Sentinel base URL."""
    env = os.environ if environ is None else environ
    explicit = str(env.get("DOFUS_SENTINEL_URL") or "").strip()
    return normalize_sentinel_url(explicit or "http://127.0.0.1:%d" % sentinel_port(env))


def normalize_sentinel_url(value: str) -> str:
    """Validate a Sentinel HTTP(S) base URL and remove trailing path slashes."""
    raw = str(value or "").strip()
    try:
        parsed = urllib.parse.urlsplit(raw)
        # Accessing .port validates malformed and out-of-range values; zero is
        # syntactically accepted by urllib but cannot address a listening service.
        parsed_port = parsed.port
        if parsed_port == 0:
            raise ValueError("port zero is not a usable Sentinel endpoint")
    except ValueError as exc:
        raise ValueError("DOFUS_SENTINEL_URL has an invalid URL or port") from exc
    if (parsed.scheme.lower() not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment
            or any(ch.isspace() or ord(ch) < 32 for ch in raw)):
        raise ValueError(
            "DOFUS_SENTINEL_URL must be an HTTP(S) base URL without credentials, "
            "query, or fragment")
    # Rebuild the authority from the validated input without changing host casing
    # or IPv6 brackets. urlunsplit keeps an optional path prefix intact.
    normalized = urllib.parse.urlunsplit(parsed)
    return normalized.rstrip("/")


def _configured_port(env: Mapping[str, str], names: tuple[str, ...], default: int) -> int:
    for name in names:
        value = env.get(name)
        if value is None:
            continue
        try:
            port = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= port <= 65535:
            return port
    return default
