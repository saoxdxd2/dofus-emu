#!/usr/bin/env python3
"""Archive-first Dofus Touch client build updater.

Fetches manifest/assetsVersions from the Ankama login host, detects build drift,
archives builds immutably, atomically swaps client/www/build, syncs metadata,
and runs cell-flag drift detection when the build script changes.

Single patch owner: the C# patcher (desktop/clientbundle.cs). This script is
fetch + archive + RAW install only. It never writes client_version.json (the
receipt): the receipt is written by the patcher in the same commit as the
patched bytes it describes. The pre-fix split wrote receipt=manifest tokens
here right after installing raw Ankama bytes, so the patcher then saw
receipt==manifest and skipped patching entirely. This script may READ the
receipt as a provenance hint (see release_plan) but never writes it.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LOGIN_HOST = "https://dt-proxy-production-login.ankama-games.com"
ROOT = Path(__file__).resolve().parent.parent
CLIENT_WWW = ROOT / "client" / "www"
BUILD_DIR = CLIENT_WWW / "build"
ARCHIVES_DIR = ROOT / "client" / "archives"
BEAUTIFIED = ROOT / "client" / "beautified" / "script.js"
RECON_CELL_BITS = ROOT / "recon" / "cell_bits.json"
STAMP_PATH = CLIENT_WWW / "build_stamp.json"
GITIGNORE = ROOT / ".gitignore"
UA = "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36"
BUILD_FILES = ("script.js", "styles-native.css")
RECEIPT = "client_version.json"  # owned by desktop/clientbundle.cs (the C# patcher); read-only here, never written
SCRIPT_BACKUP = "build/script.js.bak"
# RECEIPT is deliberately absent: python installs raw bytes and must not claim
# patched state in the receipt. build_stamp.json (raw script_sha256/manifest
# hashes) is python's own stamp and stays managed here.
MANAGED = tuple("build/" + name for name in BUILD_FILES) + ("manifest.json", "assetsVersions.json", "build_stamp.json")
WORK = ".client-update-python"
WORK_OWNER = "Python build updater v1"
LOCK = ".client-update-lock"
TIMEOUT = 30


class SyncError(RuntimeError):
    pass


def log(msg: str) -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def fetch_bytes(url: str, timeout: int = TIMEOUT) -> bytes:
    req = Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except HTTPError as e:
        body = ""
        try:
            body = e.read(200).decode("utf-8", "replace")
        except Exception:
            pass
        raise SyncError(f"HTTP {e.code} fetching {url}{': ' + body if body else ''}") from e
    except URLError as e:
        raise SyncError(f"Network error fetching {url}: {e.reason}") from e
    except Exception as e:
        raise SyncError(f"Error fetching {url}: {e}") from e


def fetch_json(url: str, timeout: int = TIMEOUT) -> Any:
    raw = fetch_bytes(url, timeout=timeout)
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception as e:
        raise SyncError(f"Invalid JSON from {url}: {e}") from e


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json_file(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        warn(f"WARNING: failed to read {path}: {e}")
        return None


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def parse_manifest_files(manifest: Any) -> dict[str, dict[str, Any]]:
    """Return mapping of logical filename -> entry with at least filename/version."""
    if not isinstance(manifest, dict):
        raise SyncError("manifest.json is not an object")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise SyncError("manifest.json missing 'files' object")
    out: dict[str, dict[str, Any]] = {}
    for key, entry in files.items():
        if isinstance(entry, dict):
            fname = entry.get("filename") or key
            out[str(fname)] = {"key": key, **entry}
            # also index by key if different
            if str(key) != str(fname):
                out.setdefault(str(key), {"key": key, **entry})
        elif isinstance(entry, str):
            # sometimes files map to version/hash string
            out[str(key)] = {"key": key, "filename": str(key), "version": entry}
    return out


def find_manifest_entry(files: dict[str, dict[str, Any]], name: str) -> dict[str, Any] | None:
    # direct
    if name in files:
        return files[name]
    # build/name
    for candidate in (f"build/{name}", f"./build/{name}"):
        if candidate in files:
            return files[candidate]
    # suffix match
    for k, v in files.items():
        if k.endswith("/" + name) or k == name:
            return v
        fn = v.get("filename")
        if isinstance(fn, str) and (fn.endswith("/" + name) or fn == name):
            return v
    return None


def detect_build_version(script_text: str) -> str | None:
    m = re.search(r'window\.buildVersion\s*=\s*"([^"]+)"', script_text)
    if m:
        return m.group(1)
    m = re.search(r'buildVersion\s*=\s*"([^"]+)"', script_text)
    if m:
        return m.group(1)
    return None


def build_remote_stamp(manifest: Any, assets_versions: Any, script_bytes: bytes) -> dict[str, Any]:
    if not isinstance(assets_versions, dict):
        raise SyncError("assetsVersions.json is not an object")
    script_text = script_bytes.decode("utf-8", "replace")
    build_version = detect_build_version(script_text)
    if not build_version:
        raise SyncError("Could not detect buildVersion from remote script.js")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", build_version):
        raise SyncError("Invalid build version for an archive name")
    assets_version = assets_versions.get("assetsVersion")
    static_data_version = assets_versions.get("staticDataVersion")
    if assets_version is None or static_data_version is None:
        raise SyncError("assetsVersions.json missing assetsVersion/staticDataVersion")
    return {
        "buildVersion": str(build_version),
        "assetsVersion": str(assets_version),
        "staticDataVersion": str(static_data_version),
        "manifest_sha256": sha256_bytes(canonical_json_bytes(manifest)),
        "script_sha256": sha256_bytes(script_bytes),
    }


def stamp_drift(local: Any | None, remote: dict[str, Any]) -> tuple[bool, list[str]]:
    if not isinstance(local, dict):
        return True, ["missing build_stamp.json"]
    reasons = []
    for k in ["buildVersion", "assetsVersion", "staticDataVersion", "manifest_sha256", "script_sha256"]:
        lv = local.get(k)
        rv = remote.get(k)
        if str(lv) != str(rv):
            reasons.append(f"{k}: local={lv!r} remote={rv!r}")
    return (len(reasons) > 0), reasons


def ensure_gitignore_has_archives() -> bool:
    entry = "client/archives/"
    if GITIGNORE.exists():
        text = GITIGNORE.read_text(encoding="utf-8")
        lines = [ln.strip() for ln in text.splitlines()]
        if entry in lines or "client/archives" in lines:
            return False
        new_text = text if text.endswith("\n") or text == "" else text + "\n"
        new_text += entry + "\n"
        GITIGNORE.write_text(new_text, encoding="utf-8")
        return True
    GITIGNORE.write_text(entry + "\n", encoding="utf-8")
    return True


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass
        raise


def archive_build(build_version: str, script_sha256: str, manifest: Any, assets_versions: Any, build_files: dict[str, bytes]) -> Path:
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", build_version)
            or set(build_files) != set(BUILD_FILES) or script_sha256 != sha256_bytes(build_files["script.js"])):
        raise SyncError("Invalid release archive identity")
    hashes = {name: sha256_bytes(build_files[name]) for name in BUILD_FILES}
    fingerprint = sha256_bytes(canonical_json_bytes([manifest, assets_versions, hashes]))
    legacy = ARCHIVES_DIR / f"{build_version}_{script_sha256[:8]}"
    dest = ARCHIVES_DIR / f"{build_version}_{fingerprint}"
    safe_path(ARCHIVES_DIR)
    for candidate in (dest, legacy):
        safe_path(candidate)
        if not candidate.exists():
            continue
        matches = (candidate.is_dir()
                   and load_json_file(safe_path(candidate / "manifest.json")) == manifest
                   and load_json_file(safe_path(candidate / "assetsVersions.json")) == assets_versions
                   and all(safe_path(candidate / name).is_file() and sha256_file(candidate / name) == digest
                           for name, digest in hashes.items()))
        if matches:
            log(f"Archive already exists and matches: {candidate}")
            return candidate
        if candidate == dest:
            raise SyncError(f"Archive path exists with different content: {dest}")
    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dest = Path(tempfile.mkdtemp(prefix=".archive-", dir=ARCHIVES_DIR))
    try:
        atomic_write_json(tmp_dest / "manifest.json", manifest)
        atomic_write_json(tmp_dest / "assetsVersions.json", assets_versions)
        for name, data in build_files.items():
            atomic_write_bytes(tmp_dest / name, data)
        os.replace(tmp_dest, dest)
    except Exception:
        shutil.rmtree(tmp_dest, ignore_errors=True)
        raise
    log(f"Archived build: {dest}")
    return dest


def beautify_script(script_bytes: bytes) -> str:
    BEAUTIFIED.parent.mkdir(parents=True, exist_ok=True)
    script_text = script_bytes.decode("utf-8", "replace")
    js_beautify = shutil.which("js-beautify")
    if js_beautify:
        try:
            subprocess.run(
                [js_beautify, "-o", str(BEAUTIFIED), "-"],
                input=script_text,
                text=True,
                check=True,
                capture_output=True,
            )
            log(f"Beautified script via js-beautify: {BEAUTIFIED}")
            return "js-beautify"
        except Exception as e:
            warn(f"WARNING: js-beautify failed ({e}); falling back to copy")
    # fallback: try npx? no, spec says "try js-beautify..." keep simple
    BEAUTIFIED.write_text(script_text, encoding="utf-8")
    log(f"Copied script (no js-beautify): {BEAUTIFIED}")
    return "copy"


def snapshot_cell_bits() -> Any | None:
    return load_json_file(RECON_CELL_BITS)


def cell_bits_compare_fields(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {"__missing__": True}
    # compare bit_map/constants/c_field.bit_mapping as requested
    c_field = obj.get("c_field")
    c_bit_mapping = c_field.get("bit_mapping") if isinstance(c_field, dict) else None
    return {
        "bit_map": obj.get("bit_map") if "bit_map" in obj else obj.get("bit_map_inferred"),
        "constants": obj.get("constants"),
        "c_field.bit_mapping": c_bit_mapping,
    }


def run_extract_cell_flags() -> None:
    cmd = [sys.executable, str(ROOT / "tools" / "extract_cell_flags.py")]
    log(f"Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="" if proc.stderr.endswith("\n") else "\n")
    if proc.returncode != 0:
        raise SyncError(f"extract_cell_flags.py failed with exit code {proc.returncode}")


def check_cell_bits_drift(old: Any | None, new: Any | None) -> bool:
    old_f = cell_bits_compare_fields(old)
    new_f = cell_bits_compare_fields(new)
    # Normalize via JSON for stable comparison
    old_n = json.loads(json.dumps(old_f, sort_keys=True))
    new_n = json.loads(json.dumps(new_f, sort_keys=True))
    if old_n != new_n:
        warn("ALERT: cell_bits changed")
        warn("Old: " + json.dumps(old_f, sort_keys=True, ensure_ascii=False))
        warn("New: " + json.dumps(new_f, sort_keys=True, ensure_ascii=False))
        return True
    log("cell_bits_changed false")
    return False


def fetch_remote() -> tuple[Any, Any, dict[str, bytes], bytes]:
    manifest_url = f"{LOGIN_HOST}/manifest.json"
    assets_url = f"{LOGIN_HOST}/assetsVersions.json"
    log(f"Fetching {manifest_url}")
    manifest = fetch_json(manifest_url)
    log(f"Fetching {assets_url}")
    assets_versions = fetch_json(assets_url)

    files = parse_manifest_files(manifest)
    build_files: dict[str, bytes] = {}
    for name in BUILD_FILES:
        entry = find_manifest_entry(files, name)
        if entry is None:
            raise SyncError(f"Manifest missing required build file: {name}")
        # Determine download URL. Prefer explicit url; else filename/key relative to host.
        rel = entry.get("filename") or entry.get("key") or name
        if isinstance(rel, str) and rel.startswith("http://"):
            rel = "https://" + rel[len("http://"):]
        if isinstance(rel, str) and rel.startswith("https://"):
            url = rel
        else:
            rel = str(rel).lstrip("/")
            url = f"{LOGIN_HOST}/{rel}"
        log(f"Fetching {url}")
        build_files[name] = fetch_bytes(url)

    script_bytes = build_files.get("script.js")
    if not script_bytes:
        raise SyncError("script.js not fetched")
    return manifest, assets_versions, build_files, script_bytes


def safe_path(path: Path) -> Path:
    """All destinations are fixed bundle files or children of the archive/work directories."""
    if not path.is_relative_to(ROOT) or ".." in path.relative_to(ROOT).parts:
        raise SyncError(f"Path outside the release workspace: {path}")
    current = ROOT
    for part in path.relative_to(ROOT).parts:
        current = current / part
        if current.is_symlink():
            raise SyncError(f"Refusing a symbolic link in a release path: {current}")
    return path


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER for an absent PID
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


@contextmanager
def writer_lease(root: Path):
    safe_path(root).mkdir(parents=True, exist_ok=True)
    lock = safe_path(root / LOCK)
    candidate = Path(tempfile.mkdtemp(prefix=".client-update-owner-", dir=root))
    owner = f"{os.getpid()}-{uuid.uuid4()}"
    try:
        (candidate / owner).touch()
        for _ in range(8):
            try:
                candidate.rename(lock)
                break
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY, errno.EACCES, errno.EPERM) or not lock.is_dir():
                    raise
            try:
                entries = list(lock.iterdir())
                if entries:
                    marker = entries[0]
                    match = re.fullmatch(r"([1-9][0-9]{0,9})-([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})", marker.name)
                    if (len(entries) != 1 or not match or not safe_path(marker).is_file()
                            or marker.stat().st_size or int(match[1]) > 2**31 - 1):
                        raise SyncError(f"Unrecognized release lock at {lock}")
                    if pid_alive(int(match[1])):
                        raise SyncError(f"Another updater owns {lock}")
                    marker.unlink()
                lock.rmdir()
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
        else:
            raise SyncError(f"Release lock is busy: {lock}")
        try:
            yield
        finally:
            (lock / owner).unlink(missing_ok=True)
            try:
                lock.rmdir()
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                    raise
    finally:
        if candidate.exists():
            (candidate / owner).unlink(missing_ok=True)
            candidate.rmdir()


def release_plan(roots, manifest, assets, binaries, stamp):
    files = parse_manifest_files(manifest)
    versions = {}
    for name in BUILD_FILES:
        entry = find_manifest_entry(files, name) or {}
        version = entry.get("version")
        if type(version) not in (str, int) or not str(version).strip() or not binaries.get(name):
            raise SyncError(f"Missing contents or version for {name}")
        versions["build/" + name] = str(version)
    changes = {}
    scripts = []
    known_script = False
    for root in roots:
        for name in MANAGED:
            target = safe_path(root / name)
            if target.exists() and not target.is_file():
                raise SyncError(f"Expected a regular release file at {target}")
        # Read-only provenance hint (the patcher owns this file; see header).
        # Never planned as a change here: writing manifest tokens after a raw
        # install is exactly what made the patcher skip patching.
        receipt = load_json_file(root / RECEIPT)
        receipt = receipt if isinstance(receipt, dict) else {}
        local = load_json_file(root / "build_stamp.json")
        same_hash = isinstance(local, dict) and local.get("script_sha256") == stamp["script_sha256"]
        known_script |= same_hash
        changed, _ = stamp_drift(local, stamp)
        if changed:
            changes[root / "build_stamp.json"] = json_document(stamp)
        for name, expected in (("manifest.json", manifest), ("assetsVersions.json", assets)):
            if load_json_file(root / name) != expected:
                changes[root / name] = json_document(expected)
        css = root / "build/styles-native.css"
        if not css.is_file() or css.read_bytes() != binaries["styles-native.css"]:
            changes[css] = binaries["styles-native.css"]
        js = root / "build/script.js"
        installed = js.read_bytes() if js.is_file() else b""
        # The receipt identifies the upstream JS on prepared installations.
        # An old Python install can prove its upstream source via its build stamp.
        current_source = same_hash or receipt.get("build/script.js") == versions["build/script.js"]
        current = (installed == binaries["script.js"] or
                   (current_source and detect_build_version(installed.decode("utf-8", "replace")) == stamp["buildVersion"]))
        if not current or (installed == binaries["script.js"] and not current_source):
            backup = safe_path(root / SCRIPT_BACKUP)
            if backup.exists():
                if not backup.is_file():
                    raise SyncError(f"Expected a regular script recovery file at {backup}")
                if backup.read_bytes() != binaries["script.js"]:
                    changes[backup] = binaries["script.js"]
        scripts.append(installed if current else None)
    source = next((script for script in scripts if script is not None), binaries["script.js"])
    for root, script in zip(roots, scripts):
        if script is None:
            changes[root / "build/script.js"] = source
    return changes, not known_script


def json_document(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


class ReleaseTransaction:
    """Keep backups in each mirror until the primary's commit journal is removed."""

    def __init__(self, roots):
        self.roots = roots
        self.areas = [root / WORK for root in roots]
        self.targets = [(root / name, root / WORK) for root in roots for name in MANAGED]
        self.targets += [(BEAUTIFIED, self.areas[0]), (RECON_CELL_BITS, self.areas[0])]
        self.targets += [(root / SCRIPT_BACKUP, root / WORK) for root in roots]
        self.journal = self.areas[0] / "pending.json"

    def check_other_writers(self):
        for root in self.roots:
            for name in (".client-update-work", ".client-bundle-update/pending.json"):
                if safe_path(root / name).exists():
                    raise SyncError(f"Another updater has an unfinished transaction at {root / name}")

    def check_area(self, area):
        if not safe_path(area).is_dir():
            raise SyncError(f"Unexpected release work path {area}")
        entries = list(area.iterdir())
        if not entries:
            return
        owner = safe_path(area / "owner")
        if not owner.is_file() or owner.read_text(encoding="utf-8") != WORK_OWNER:
            raise SyncError(f"Unrecognized release work directory: {area}")
        for path in entries:
            if (not safe_path(path).is_file()
                    or not re.fullmatch(r"owner|pending\.json(?:\.[A-Za-z0-9_-]+\.tmp)?|(?:old|new|restore)-[0-9]+", path.name)):
                raise SyncError(f"Unexpected file in release work directory: {path}")
            if path.name.startswith("pending.") and area != self.areas[0]:
                raise SyncError(f"Unexpected recovery journal at {path}")
            if "-" in path.name and not path.name.startswith("pending."):
                index = int(path.name.rsplit("-", 1)[1])
                if index >= len(self.targets) or self.targets[index][1] != area:
                    raise SyncError(f"Unrecognized release work file at {path}")

    def clean(self):
        for area in reversed(self.areas):
            if area.exists():
                self.check_area(area)
                for path in area.iterdir():
                    if path.name != "owner":
                        path.unlink()
                (area / "owner").unlink(missing_ok=True)
                area.rmdir()

    def recover(self):
        for area in self.areas:
            if safe_path(area).exists():
                self.check_area(area)
        if self.journal.exists():
            journal = load_json_file(self.journal)
            if (not isinstance(journal, dict) or journal.get("version") != 1
                    or journal.get("copies") != len(self.roots)):
                raise SyncError("Python recovery journal does not match this installation layout")
            records = journal.get("records")
            if (not isinstance(records, list) or not records or any(not isinstance(row, list) or len(row) != 2
                    or type(row[0]) is not int or not 0 <= row[0] < len(self.targets)
                    or type(row[1]) is not bool for row in records)
                    or len({row[0] for row in records}) != len(records)):
                raise SyncError("Invalid Python release recovery journal")
            for index, existed in records:
                target, area = self.targets[index]
                safe_path(target)
                if existed and not (area / f"old-{index}").is_file():
                    raise SyncError(f"Missing release recovery backup for {target}")
            for index, existed in reversed(records):
                target, area = self.targets[index]
                if existed:
                    restore = area / f"restore-{index}"
                    shutil.copy2(area / f"old-{index}", restore)
                    os.replace(restore, target)
                else:
                    target.unlink(missing_ok=True)
            self.journal.unlink()
        self.clean()

    def install(self, changes, script, diagnose, archive_release):
        records = []
        try:
            for area in self.areas:
                with tempfile.TemporaryDirectory(prefix=".python-release-owner-", dir=area.parent) as staging:
                    # Rename a pre-labelled directory to make ownership visible atomically.
                    marked = Path(staging) / "marked"
                    marked.mkdir()
                    (marked / "owner").write_text(WORK_OWNER, encoding="utf-8")
                    marked.rename(area)
            for index, (path, area) in enumerate(self.targets):
                if path not in changes and not (diagnose and path in (BEAUTIFIED, RECON_CELL_BITS)):
                    continue
                safe_path(path)
                existed = path.exists()
                if existed:
                    if not path.is_file():
                        raise SyncError(f"Expected a regular file at {path}")
                    shutil.copy2(path, area / f"old-{index}")
                if path in changes:
                    staged = area / f"new-{index}"
                    staged.write_bytes(changes[path])
                    if existed:
                        shutil.copymode(path, staged)
                records.append([index, existed])
            archive_release()
            atomic_write_json(self.journal, {"version": 1, "copies": len(self.roots), "records": records})
            alert = False
            if diagnose:
                log("Build changed; running beautify + cell flags extraction")
                old = snapshot_cell_bits()
                beautify_script(script)
                run_extract_cell_flags()
                alert = check_cell_bits_drift(old, snapshot_cell_bits())
            else:
                log("Build script unchanged; skipping beautify/cell-flag check")
            # build_stamp.json lands last among the raw files; the receipt is not
            # a target at all (patcher-owned, see header).
            for index, _ in sorted(records, key=lambda row: self.targets[row[0]][0].name in ("build_stamp.json",)):
                path, area = self.targets[index]
                if path in changes:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(area / f"new-{index}", path)
            self.journal.unlink()
        except BaseException:
            self.recover()
            raise
        self.clean()
        return alert


def main() -> int:
    global LOGIN_HOST
    ap = argparse.ArgumentParser(description="Archive-first Dofus Touch client build updater")
    ap.add_argument("--check-only", action="store_true", help="Only check for drift; exit 2 if drift detected")
    ap.add_argument("--login-host", default=LOGIN_HOST, help="Login host base URL")
    args = ap.parse_args()

    LOGIN_HOST = args.login_host.rstrip("/")

    try:
        mirror = safe_path(ROOT / "desktop" / "client" / "www")
        if mirror.exists() and not mirror.is_dir():
            raise SyncError(f"Expected a bundle directory at {mirror}")
        roots = (CLIENT_WWW, mirror) if mirror.is_dir() else (CLIENT_WWW,)
        transaction = ReleaseTransaction(roots)
        with ExitStack() as leases:
            if not args.check_only:
                for root in sorted(roots):
                    leases.enter_context(writer_lease(root))
                transaction.check_other_writers()
                transaction.recover()
            manifest, assets_versions, build_files, script_bytes = fetch_remote()
            stamp = build_remote_stamp(manifest, assets_versions, script_bytes)
            stamp["synced_at"] = datetime.now(timezone.utc).isoformat()
            local = load_json_file(safe_path(STAMP_PATH))
            log(f"Remote build: {stamp['buildVersion']} (assets={stamp['assetsVersion']}, staticData={stamp['staticDataVersion']})")
            log(f"Local build:  {local.get('buildVersion') if isinstance(local, dict) else None}")
            log(f"script_sha256: {stamp['script_sha256']}")
            log(f"manifest_sha256: {stamp['manifest_sha256']}")
            changes, build_changed = release_plan(roots, manifest, assets_versions, build_files, stamp)
            if args.check_only:
                transaction.check_other_writers()
            pending = any(safe_path(area).exists() for area in transaction.areas)
            if not changes and not pending:
                log("No drift detected.")
                return 0
            log("Drift detected:")
            for path in changes:
                log(f"  - {path.relative_to(ROOT)}")
            if pending:
                log("  - unfinished Python release transaction")
            if args.check_only:
                return 2
            def archive_release():
                # The download URLs can serve a different revision during a rollout.
                latest_manifest = fetch_json(f"{LOGIN_HOST}/manifest.json")
                latest_assets = fetch_json(f"{LOGIN_HOST}/assetsVersions.json")
                if latest_manifest != manifest or latest_assets != assets_versions:
                    raise SyncError("Release metadata changed during download. Retry with the current release.")
                if ensure_gitignore_has_archives():
                    log("Updated .gitignore with client/archives/")
                archive_build(stamp["buildVersion"], stamp["script_sha256"], manifest, assets_versions, build_files)

            alert = transaction.install(changes, script_bytes, build_changed, archive_release)
            log("Sync complete.")
            return 3 if alert else 0

    except (SyncError, OSError) as e:
        warn(f"ERROR: {e}")
        return 1
    except KeyboardInterrupt:
        warn("Interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
