"""Canonical per-user paths shared by the host and Python processes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Optional


def app_data_root(environ: Optional[Mapping[str, str]] = None) -> Path:
    """Resolve DofusFarm's shared app-data directory on every platform.

    ``DOFUS_APP_DATA_ROOT`` wins and is normalized to an absolute path. Otherwise
    use Windows ``LOCALAPPDATA`` or the XDG data directory (falling back to
    ``~/.local/share``) on Linux.
    """
    env = os.environ if environ is None else environ
    explicit = env.get("DOFUS_APP_DATA_ROOT", "").strip()
    if explicit:
        root = Path(os.path.abspath(explicit))
    elif os.name == "nt":
        local = env.get("LOCALAPPDATA", "").strip()
        if local:
            root = Path(os.path.abspath(Path(local) / "DofusFarm"))
        else:
            root = Path(os.path.abspath(Path.home() / "AppData" / "Local" / "DofusFarm"))
    else:
        xdg = env.get("XDG_DATA_HOME", "").strip()
        base = Path(xdg) if xdg else Path.home() / ".local" / "share"
        root = Path(os.path.abspath(base / "DofusFarm"))

    # Like the desktop host, export the canonical absolute value so descendants
    # continue using this directory even when they start with another cwd.
    if environ is None or environ is os.environ:
        os.environ["DOFUS_APP_DATA_ROOT"] = str(root)
    return root
