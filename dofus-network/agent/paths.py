"""Canonical per-user paths shared by the host and Python processes."""

from __future__ import annotations

import hashlib
import os
import re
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


def safe_instance_key(instance: str) -> str:
    """Map an instance name to a portable, contained state-file key.

    Keep ordinary lowercase desktop slot names unchanged for backwards
    compatibility. Hash names that could escape the state directory, collide
    on case-insensitive filesystems, or name a reserved Windows device.
    """
    instance = str(instance)
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update("%s%d" % (prefix, number)
                    for prefix in ("COM", "LPT") for number in range(1, 10))
    if (re.fullmatch(r"[a-z0-9_-]{1,80}", instance)
            and instance.upper() not in reserved):
        return instance
    digest = hashlib.sha256(instance.encode("utf-8", errors="surrogatepass")).hexdigest()
    return "instance-" + digest
