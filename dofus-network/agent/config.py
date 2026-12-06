"""Shared configuration for the desktop's Python services."""

from __future__ import annotations

import os
from typing import Mapping, Optional


def net_daemon_port(environ: Optional[Mapping[str, str]] = None) -> int:
    """Resolve the agent/brain HTTP port, including its legacy env fallback."""
    env = os.environ if environ is None else environ
    for name in ("DOFUS_NET_DAEMON_PORT", "DOFUS_AGENT_PORT"):
        value = env.get(name)
        if value is None:
            continue
        try:
            port = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= port <= 65535:
            return port
    return 8895
