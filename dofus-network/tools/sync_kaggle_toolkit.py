"""Regenerate the Kaggle toolkit from the harness, with an explicit copy/pin matrix (G10).

`kaggle/toolkit/` is a hand-assembled copy that backs a published Kaggle dataset. It has
drifted, and the rule for "which file is a copy and which is dataset-specific" was never
written down. This tool writes it down:

- Python modules in the runtime/training packages are mirrored, including new modules;
- a toolkit-only module (removed from the harness) is **pinned**, not deleted;
- `data/capabilities.json` is copied; downloaded quest/subarea caches are not refreshed;
- `data/maps/_index.json` is **pinned** because the toolkit ships a trimmed map index;
- `dataset-metadata.json` is pinned (Kaggle metadata).

`--check` reports drift without writing (exit 1 on drift); `--write` copies and records
`kaggle/toolkit/TOOLKIT_MANIFEST.json` (path, source, sha256, status, generated_at). It
never deletes a file. Re-upload the dataset after a write if a kernel should consume it.

The mirror itself has been absent from the tree since be6d7ad deleted
`kaggle/toolkit/` (330 files, pinned ones included) and, in the same commit,
taught `tools/gate.py` suite zero and `.github/workflows/gate.yml` to skip the
drift check while the directory is absent (`agent/regression.py`'s live-tree
check does the same). Absent is therefore the checked-in state, not drift:
`--check` reports it as skipped and exits 0, and only a mirror that is present
must match exactly. `--write` still recreates sync files on purpose, but it
cannot recreate the pinned dataset files deleted with the mirror
(`dataset-metadata.json`, the trimmed `data/maps/_index.json`, the caches) --
pinned entries are only ever preserved, never generated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
TOOLKIT = ROOT / "kaggle" / "toolkit"
MANIFEST = TOOLKIT / "TOOLKIT_MANIFEST.json"

# `generated/` joined the tree on 2026-11-13 (desktop/generated/contracts.cs and its
# Python twin). Both the source and the mirrored agent/bridge.py now do
# `from generated.contracts import validate_bridge_health`, but this list was not
# extended, so the toolkit mirror had no `generated` package and the gate's
# "toolkit imports independently of the source tree" probe raised
# ModuleNotFoundError: No module named 'generated'. The mirror must carry every
# package its shipped modules import, not just the ones that existed when the
# matrix was written.
# `planning/` is imported by agent/autopilot.py (`from planning.machine import
# CycleDetector`), so the mirror needs it too. Measured 2026-11-13: with `generated`
# present but `planning` absent, the independent-import probe still failed on
# `ModuleNotFoundError: No module named 'planning'` for autopilot, brain_daemon,
# run_brain and run_autopilot. `net.orchestrator` is optional there -- run_brain logs
# "running without a session token" and continues -- so `net/` stays out.
SYNC_DIRS = ("agent", "sim", "ai", "knowledge", "combat", "advisor", "tools",
             "generated", "planning")
SYNC_FILES = (
    "_lazy_exports.py",
    "run_autopilot.py",
    "run_brain.py",
    "data/capabilities.json",
    "data/session_closes.jsonl",
    "data/evidence/live_sessions.jsonl",
)
PINNED = (
    "dataset-metadata.json",
    "data/maps/_index.json",
    "data/cache/quests_full.json",
    "data/cache/subareas_full.json",
)
SKIP_SUFFIXES = (".pyc",)
SKIP_PARTS = ("__pycache__",)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_dir(toolkit: Path, name: str) -> List[Path]:
    base = toolkit / name
    if not base.is_dir():
        return []
    out = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(toolkit).as_posix()
        if any(part in SKIP_PARTS for part in path.parts) or path.name.endswith(SKIP_SUFFIXES):
            continue
        out.append(Path(rel))
    return out


def plan(root: Path = ROOT, toolkit: Path = TOOLKIT) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    seen = set()
    for name in SYNC_DIRS:
        paths = set(_iter_dir(toolkit, name))
        paths.update(rel for rel in _iter_dir(root, name) if rel.suffix == ".py")
        for rel in sorted(paths):
            source = root / rel
            status = "sync" if source.is_file() and rel.suffix == ".py" else "pinned"
            entries.append(_entry(rel, source if status == "sync" else None,
                                  toolkit / rel, status))
            seen.add(rel.as_posix())
    for rel in SYNC_FILES:
        path = Path(rel)
        source = root / path
        if source.is_file() or (toolkit / path).is_file():
            entries.append(_entry(path, source, toolkit / path, "sync"))
            seen.add(rel)
    for rel in PINNED:
        path = Path(rel)
        if (toolkit / path).is_file():
            entries.append(_entry(path, None, toolkit / path, "pinned"))
            seen.add(rel)
    return sorted(entries, key=lambda item: item["path"])


def _entry(rel: Path, source: Path | None, target: Path, status: str) -> Dict[str, Any]:
    source_sha = sha256(source) if source is not None and source.is_file() else None
    target_sha = sha256(target) if target.is_file() else None
    return {
        "path": rel.as_posix(),
        # The toolkit-relative path is the harness-relative path for a sync entry;
        # a pinned entry has no source by definition.
        "source": rel.as_posix() if status == "sync" else None,
        "status": status,
        "source_sha256": source_sha,
        "toolkit_sha256": target_sha,
        "drift": bool(status == "sync" and source_sha and target_sha
                      and source_sha != target_sha),
        "missing": bool(status == "sync" and (source_sha is None or target_sha is None)),
    }


def drift(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [item for item in entries if item["drift"] or item["missing"]]


def write(entries: List[Dict[str, Any]], root: Path = ROOT,
          toolkit: Path = TOOLKIT, manifest: Optional[Path] = None) -> int:
    # Resolved at call time, not as a default: the gate's real-tree test redirects
    # `sync.MANIFEST` to a temporary file before it calls this.
    manifest = Path(manifest) if manifest is not None else MANIFEST
    copied = 0
    for item in entries:
        if item["status"] != "sync" or not (item["drift"] or item["missing"]):
            continue
        source = root / item["source"]
        target = toolkit / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".syncing")
        shutil.copyfile(source, tmp)
        os.replace(tmp, target)
        copied += 1
    # The manifest describes the tree *after* the copy: recording the pre-copy
    # entries would ship a manifest that still says the files drift.
    fresh = plan(root, toolkit)
    payload = {
        "generator": "tools/sync_kaggle_toolkit.py",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": ("pinned files are dataset-specific or legacy; a write never deletes "
                 "or overwrites them"),
        "files": fresh,
    }
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return copied


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report drift, write nothing")
    mode.add_argument("--write", action="store_true", help="sync copies and write the manifest")
    args = parser.parse_args(argv)
    if not args.write and not TOOLKIT.is_dir():
        # Absent mirror = the checked-in state (see the module docstring):
        # gate.py, gate.yml and regression.py all skip suite zero then, so a
        # direct --check must not count every source file as missing drift.
        print("toolkit: mirror absent (%s), skipped -- 0 drift/missing" % TOOLKIT)
        return 0
    entries = plan()
    synced = sum(1 for item in entries if item["status"] == "sync")
    pinned = sum(1 for item in entries if item["status"] == "pinned")
    bad = drift(entries)
    print("toolkit: %d sync, %d pinned, %d drift/missing" % (synced, pinned, len(bad)))
    for item in bad[:20]:
        print("  drift: %s" % item["path"])
    if args.write:
        copied = write(entries)
        print("copied %d file(s); manifest %s" % (copied, MANIFEST))
        return 0
    if not MANIFEST.is_file():
        print("manifest missing; run --write once")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
