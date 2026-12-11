"""Harvest -> relaunch cycle: inventory, stage warmstarts, print relaunch plan.

Second half of the cycle ``tools/harvest_kernels.py`` starts: once a slot's
kernels finish and their outputs are pulled to
``/home/sao/kaggle-out/slot<N>/``, this tool

- ``inventory <slot_outdir>``: list per-class checkpoints (size + md5) and
  report fields (``mobs_beaten`` / ``best_iter`` / eval win when present),
  parsing the pull's ``inventory.json`` when present and scanning
  ``*.pkl`` / ``*.json`` otherwise. The bare alias
  ``encounter_policy_<cls>.pkl`` (byte-alias of the ``_default``
  checkpoint, no tier suffix) is flagged and excluded from selection.
- ``stage <slot_outdir> <staging_dir> [--force]``: copy the selected
  checkpoints into a warmstart staging dir as
  ``warmstart_<cls>_default.pkl`` / ``warmstart_<cls>_boss.pkl`` and write
  ``manifest.json`` there. A class with no boss checkpoint (sram-like) is
  skipped and listed, never fabricated. A non-empty staging dir is refused
  without ``--force``; with ``--force`` same-named files are overwritten
  (each overwrite warns on stderr naming the dest and its prior manifest
  provenance when available), unrelated files are left alone, and manifest
  entries merge by dest name, so slots accumulate into one warmstart dir
  across calls. The manifest keeps ``source_dir`` (latest call) plus a
  ``sources`` list accumulating every staged slot dir (deduped). The source
  dir is never modified (overlap with the staging dir is refused outright).
- ``plan <slot> [--quota-hours-slot0 H]``: print the exact relaunch
  commands for one slot -- the ``publish_final.py`` invocation that uploads
  the staged warmstarts as a new dataset version, the ``launch_pairs.py``
  render into the v9 bundle root (``/tmp/opencode/pairbundles-v9``, under
  launch_pairs' ``ALLOWED_OUT_BASE``; the only place the slot-0 quota
  override applies), and the ``kaggle kernels push`` for the rendered
  ``<bundle_root>/slot<N>`` dir the render just wrote.

This tool never publishes or pushes by design: it has no execution mode
and no ``--dry-run`` flag, because ``plan`` only prints and
``inventory`` / ``stage`` only touch local files. Running the printed
commands is a separate, deliberate step by the operator.

Run (from anywhere; paths below resolve from this file):
  python3 dofus-network/tools/harvest_relaunch.py inventory /home/sao/kaggle-out/slot0
  python3 dofus-network/tools/harvest_relaunch.py stage /home/sao/kaggle-out/slot0 /home/sao/kaggle-out/harvest-warmstarts
  python3 dofus-network/tools/harvest_relaunch.py plan 0 --quota-hours-slot0 10.67
  python3 dofus-network/tools/harvest_relaunch.py plan 3

Selection rules (per class discovered in the slot dir):
  staged   encounter_policy_<cls>_default.pkl -> warmstart_<cls>_default.pkl
  staged   encounter_policy_<cls>_boss.pkl    -> warmstart_<cls>_boss.pkl (when present)
  excluded encounter_policy_<cls>.pkl          (bare alias of _default)
  excluded any other tier suffix (only default/boss feed a relaunch)

Auth shapes in the printed push command mirror ``tools/launch_pairs.py``
and ``tools/harvest_kernels.py``: slot 0 runs plain ``kaggle`` with
``KAGGLE_API_TOKEN`` unset (``env -u``) so a leaked fallback token in the
operator shell cannot hijack the primary account; slots 1-7 source
``tools/kaggle_fallback.sh`` and run ``kaggle_as <slot>``. Printed
commands assume cwd = repo root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import sys
from pathlib import Path

THIS = Path(__file__).resolve()
TOOLS = THIS.parent
NETWORK = TOOLS.parent

PUBLISH_FINAL = Path("/home/sao/kaggle-out/final-publish/publish_final.py")
DEFAULT_SOURCE_DATASET = NETWORK / "kaggle" / "encounter_training" / "dataset"
DEFAULT_WARMSTART_STAGING = Path("/home/sao/kaggle-out/harvest-warmstarts")
DEFAULT_BUNDLE_ROOT = Path("/tmp/opencode/pairbundles-v9")
SELECTED_TIERS = ("default", "boss")
CKPT_PREFIX = "encounter_policy_"
REPORT_PREFIX = "report_"

# Slot validation / pair map owned by harvest_kernels; reuse it so the
# cycle tools cannot drift. Fallback constants keep this tool runnable if
# that import breaks (same pattern as harvest_kernels itself).
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
try:
    import harvest_kernels as _hk

    parse_slot = _hk.parse_slot
    PAIRS = _hk.PAIRS
except Exception:  # pragma: no cover - harvest_kernels is a stdlib sibling
    PAIRS = [
        ("bellaphone", "cra"), ("ecaflip", "eniripsa"),
        ("enutrof", "feca"), ("foggernaut", "iop"),
        ("masqueraider", "osamodas"), ("pandawa", "rogue"),
        ("sacrier", "sadida"), ("sram", "xelor"),
    ]

    def parse_slot(value) -> int:
        s = str(value).strip()
        if s.lower().startswith("slot"):
            s = s[4:]
        try:
            slot = int(s)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"slot must be an int 0..{len(PAIRS) - 1} (or slot<N>): {value!r}")
        if not 0 <= slot < len(PAIRS):
            raise argparse.ArgumentTypeError(
                f"slot out of range 0..{len(PAIRS) - 1}: {value!r}")
        return slot


# --------------------------------------------------------------------------
# Hashing / name parsing / report fields
# --------------------------------------------------------------------------

def md5_of(path) -> str:
    """Streamed md5 hex digest of one file."""
    h = hashlib.md5()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_checkpoint_name(name: str) -> dict | None:
    """``encounter_policy_<cls>[_<tier>].pkl`` -> {class, tier, alias}.

    No tier suffix means the bare alias of the ``_default`` checkpoint:
    ``tier`` is None and ``alias`` is True. Class is everything before
    the last underscore (class names carry no underscore; ``_default`` /
    ``_boss`` ride as the final segment).
    """
    base = Path(name).name
    if not (base.startswith(CKPT_PREFIX) and base.endswith(".pkl")):
        return None
    rest = base[len(CKPT_PREFIX):-len(".pkl")]
    if not rest:
        return None
    if "_" not in rest:
        return {"class": rest, "tier": None, "alias": True}
    cls, tier = rest.rsplit("_", 1)
    if not cls or not tier:
        return {"class": rest, "tier": None, "alias": True}
    return {"class": cls, "tier": tier, "alias": False}


def parse_report_name(name: str) -> dict | None:
    """``report_<cls>_<tier>.json`` -> {class, tier}, else None."""
    base = Path(name).name
    if not (base.startswith(REPORT_PREFIX) and base.endswith(".json")):
        return None
    rest = base[len(REPORT_PREFIX):-len(".json")]
    if "_" not in rest:
        return None
    cls, tier = rest.rsplit("_", 1)
    if not cls or not tier:
        return None
    return {"class": cls, "tier": tier}


def extract_report_fields(data) -> dict:
    """Lean report fields: mobs_beaten / best_iter / eval win (or None)."""
    fields = {"mobs_beaten": None, "best_iter": None, "eval_win": None}
    if not isinstance(data, dict):
        return fields
    fields["mobs_beaten"] = data.get("mobs_beaten")
    fields["best_iter"] = data.get("best_iter")
    eval_win = None
    for key in ("eval_win_rate", "eval_win", "eval_winrate", "win_rate"):
        val = data.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            eval_win = val
            break
    if eval_win is None and isinstance(data.get("eval"), dict):
        for key in ("win_rate", "win", "eval_win_rate", "eval_win"):
            val = data["eval"].get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                eval_win = val
                break
    fields["eval_win"] = eval_win
    return fields


def _load_report_fields(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        fields = extract_report_fields(None)
        fields["parse_error"] = f"{type(exc).__name__}: {exc}"
        return fields
    return extract_report_fields(data)


# --------------------------------------------------------------------------
# Inventory
# --------------------------------------------------------------------------

def _inventory_entries(slot_dir: Path):
    """(relative_path, listed_size_or_None, source) for ckpt/report files.

    ``inventory.json`` (the harvest pull snapshot) wins when present and
    parseable; else scan ``*.pkl`` / ``*.json`` under the slot dir.
    """
    inv_path = slot_dir / "inventory.json"
    if inv_path.is_file():
        try:
            raw = json.loads(inv_path.read_text(encoding="utf-8"))
            files = raw.get("files") if isinstance(raw, dict) else None
            if isinstance(files, list):
                entries = []
                for f in files:
                    if not isinstance(f, dict):
                        continue
                    rel = str(f.get("path", ""))
                    if not rel or Path(rel).name == "inventory.json":
                        continue
                    if rel.endswith((".pkl", ".json")):
                        size = f.get("size_bytes")
                        entries.append((rel, int(size) if size is not None else None))
                return entries, "inventory.json"
        except (OSError, ValueError, TypeError):
            pass  # fall through to the scan
    entries = []
    for pattern in ("*.pkl", "*.json"):
        for p in sorted(slot_dir.rglob(pattern)):
            if p.is_file() and p.name != "inventory.json":
                entries.append((p.relative_to(slot_dir).as_posix(), p.stat().st_size))
    entries.sort(key=lambda e: e[0])
    return entries, "scan"


def build_inventory(slot_dir) -> dict:
    """Per-class inventory of one pulled slot output dir.

    Checkpoint entries carry name/path/class/tier/alias/size/md5/present;
    report entries additionally carry mobs_beaten/best_iter/eval_win.
    Files listed in ``inventory.json`` but missing on disk keep their
    listed size with ``present`` False and no md5.
    """
    slot_dir = Path(slot_dir)
    classes: dict[str, dict] = {}
    unclassified = []

    def class_slot(cls: str) -> dict:
        return classes.setdefault(cls, {"checkpoints": [], "reports": {}})

    if slot_dir.is_dir():
        entries, source = _inventory_entries(slot_dir)
    else:
        entries, source = [], "scan"
    for rel, listed_size in entries:
        disk = slot_dir / rel
        present = disk.is_file()
        size = disk.stat().st_size if present else listed_size
        digest = md5_of(disk) if present else None
        name = Path(rel).name
        ckpt = parse_checkpoint_name(name) if name.endswith(".pkl") else None
        if ckpt is not None:
            class_slot(ckpt["class"])["checkpoints"].append({
                "name": name, "path": rel, "class": ckpt["class"],
                "tier": ckpt["tier"], "alias": ckpt["alias"],
                "size": size, "md5": digest, "present": present,
            })
            continue
        rep = parse_report_name(name) if name.endswith(".json") else None
        if rep is not None:
            entry = {
                "name": name, "path": rel, "class": rep["class"],
                "tier": rep["tier"], "size": size, "md5": digest,
                "present": present,
            }
            entry.update(_load_report_fields(disk) if present
                         else extract_report_fields(None))
            class_slot(rep["class"])["reports"][rep["tier"]] = entry
            continue
        unclassified.append({"name": name, "path": rel, "size": size,
                             "md5": digest, "present": present})
    for slot in classes.values():
        slot["checkpoints"].sort(key=lambda c: c["path"])
    return {
        "slot_dir": str(slot_dir),
        "source": source,
        "classes": {cls: classes[cls] for cls in sorted(classes)},
        "unclassified": unclassified,
    }


def format_inventory(inv: dict) -> str:
    lines = [f"slot_dir: {inv['slot_dir']} (source: {inv['source']})"]
    for cls, slot in inv["classes"].items():
        lines.append(f"class {cls}:")
        for ck in slot["checkpoints"]:
            tier = ck["tier"] if ck["tier"] is not None else "(alias)"
            flag = " alias-excluded" if ck["alias"] else ""
            lines.append(
                f"  ckpt {tier:<8} {ck['name']} size={ck['size']} "
                f"md5={ck['md5']}{flag}")
        for tier in sorted(slot["reports"]):
            rep = slot["reports"][tier]
            lines.append(
                f"  report {tier:<8} mobs_beaten={rep['mobs_beaten']} "
                f"best_iter={rep['best_iter']} eval_win={rep['eval_win']}")
    for other in inv["unclassified"]:
        lines.append(f"  unclassified {other['name']} size={other['size']} "
                     f"md5={other['md5']}")
    if not inv["classes"] and not inv["unclassified"]:
        lines.append("  (no .pkl/.json files found)")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Selection + staging
# --------------------------------------------------------------------------

def select_checkpoints(inv: dict):
    """(selected, skipped) per the selection rules in the module docstring.

    Selected entries are inventory checkpoint dicts ready to stage;
    skipped entries are {class, tier, name, reason} dicts covering the
    bare alias, unselected tiers, listed-but-missing files, and tiers a
    class is missing entirely (e.g. sram-like classes with no boss).
    """
    selected, skipped = [], []
    for cls in sorted(inv["classes"]):
        slot = inv["classes"][cls]
        by_tier = {}
        for ck in slot["checkpoints"]:
            if ck["alias"]:
                skipped.append({
                    "class": cls, "tier": None, "name": ck["name"],
                    "reason": "alias-excluded: bare encounter_policy_<cls>.pkl "
                              "is a byte-alias of the _default checkpoint"})
            elif ck["tier"] not in SELECTED_TIERS:
                skipped.append({
                    "class": cls, "tier": ck["tier"], "name": ck["name"],
                    "reason": f"tier not selected (only {','.join(SELECTED_TIERS)} "
                              f"feed a relaunch)"})
            elif not ck["present"]:
                skipped.append({
                    "class": cls, "tier": ck["tier"], "name": ck["name"],
                    "reason": "listed in inventory.json but missing on disk"})
            else:
                by_tier[ck["tier"]] = ck
        for tier in SELECTED_TIERS:
            if tier in by_tier:
                selected.append(by_tier[tier])
            else:
                skipped.append({
                    "class": cls, "tier": tier, "name": None,
                    "reason": f"missing {tier} checkpoint (no "
                              f"encounter_policy_{cls}_{tier}.pkl)"})
    return selected, skipped


def _check_staging_free(source_dir: Path, staging_dir: Path, force: bool) -> None:
    source = source_dir.resolve()
    staging = staging_dir.resolve()
    if staging == source or source in staging.parents or staging in source.parents:
        raise ValueError(
            f"staging dir overlaps source dir (source is never modified): "
            f"source={source} staging={staging}")
    if staging_dir.is_file():
        raise ValueError(f"staging path is a file, not a dir: {staging_dir}")
    if staging.is_dir() and any(staging.iterdir()) and not force:
        raise FileExistsError(
            f"staging dir is non-empty (refusing without --force): {staging}")


def _load_prior_manifest(staging_dir: Path):
    """Parsed prior manifest dict, or None (absent/unreadable/non-dict)."""
    prior_path = staging_dir / "manifest.json"
    if not prior_path.is_file():
        return None
    try:
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # unreadable prior manifest: this call's entries win
    return prior if isinstance(prior, dict) else None


def stage(slot_dir, staging_dir, force: bool = False) -> dict:
    """Copy selected checkpoints to ``staging_dir`` as warmstart files.

    Writes / merges ``manifest.json`` in the staging dir (one entry per
    dest file: class/tier/source/dest/md5/size/report mobs_beaten) plus
    this call's skipped list. ``source_dir`` is this call's slot dir;
    ``sources`` accumulates every slot dir merged into the manifest so
    a later ``--force`` restage never clobbers earlier provenance.
    Refuses a non-empty staging dir without ``force`` and any staging
    dir overlapping the source. With ``force``, overwriting an existing
    dest warmstart warns on stderr (dest + prior provenance). Never
    writes into the source dir.
    """
    source_dir = Path(slot_dir)
    staging_dir = Path(staging_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"slot out dir not found: {source_dir}")
    _check_staging_free(source_dir, staging_dir, force)
    inv = build_inventory(source_dir)
    selected, skipped = select_checkpoints(inv)
    if not selected:
        raise ValueError(f"no selectable checkpoints in {source_dir} "
                         f"(nothing staged; see skipped: {skipped})")
    staging_dir.mkdir(parents=True, exist_ok=True)
    prior = _load_prior_manifest(staging_dir) if force else None
    prior_by_dest: dict[str, dict] = {}
    if prior is not None and isinstance(prior.get("files"), list):
        for f in prior["files"]:
            if isinstance(f, dict) and f.get("dest"):
                prior_by_dest[f["dest"]] = f
    files = []
    for ck in selected:
        dest_name = f"warmstart_{ck['class']}_{ck['tier']}.pkl"
        src = source_dir / ck["path"]
        dst = staging_dir / dest_name
        if force and dst.is_file():
            prev = prior_by_dest.get(dest_name)
            if prev is not None:
                provenance = (
                    f"prior source={prev.get('source')} "
                    f"prior md5={prev.get('md5')} "
                    f"prior source_dir={prior.get('source_dir') if prior else None}")
            else:
                provenance = "no prior manifest provenance"
            print(f"warning: --force overwriting existing {dst} "
                  f"({provenance})", file=sys.stderr)
        shutil.copyfile(src, dst)
        report = inv["classes"][ck["class"]]["reports"].get(ck["tier"], {})
        files.append({
            "class": ck["class"], "tier": ck["tier"],
            "source": ck["name"], "dest": dest_name,
            "md5": md5_of(dst), "size": dst.stat().st_size,
            "mobs_beaten": report.get("mobs_beaten"),
            "best_iter": report.get("best_iter"),
        })
    by_dest = {f["dest"]: f for f in files}
    if force and prior is not None:
        for dest, f in prior_by_dest.items():
            if dest not in by_dest:
                by_dest[dest] = f
    merged = [by_dest[k] for k in sorted(by_dest)]
    sources: list[str] = []

    def _add_source(value) -> None:
        if value and str(value) not in sources:
            sources.append(str(value))

    if force and prior is not None:
        if isinstance(prior.get("sources"), list):
            for s in prior["sources"]:
                _add_source(s)
        _add_source(prior.get("source_dir"))
    _add_source(source_dir)
    manifest = {
        "source_dir": str(source_dir),
        "sources": sources,
        "inventory_source": inv["source"],
        "files": merged,
        "skipped": skipped,
    }
    (staging_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------
# Relaunch plan (print only)
# --------------------------------------------------------------------------

def _fmt_hours(hours: float) -> str:
    return "%g" % float(hours)


def publish_command(staging_dir, source_dataset,
                    publish_final=PUBLISH_FINAL) -> list[str]:
    return ["python3", str(publish_final), "--execute",
            "--warmstart-dir", str(staging_dir),
            "--source-dataset", str(source_dataset)]


def render_command(slot: int, bundle_root=DEFAULT_BUNDLE_ROOT,
                   quota_hours_slot0: float | None = None) -> list[str]:
    argv = ["python3", "dofus-network/tools/launch_pairs.py",
            "--slots", str(slot), "--out-root", str(bundle_root)]
    if quota_hours_slot0 is not None and slot == 0:
        argv += ["--quota-hours-slot0", _fmt_hours(quota_hours_slot0)]
    return argv


def push_command(slot: int, bundle_root=DEFAULT_BUNDLE_ROOT):
    """Exact push argv: env-unset plain kaggle (slot 0) / kaggle_as N."""
    slot = parse_slot(slot)
    bundle = Path(bundle_root) / f"slot{slot}"
    if slot == 0:
        return ["env", "-u", "KAGGLE_API_TOKEN",
                "kaggle", "kernels", "push", "-p", str(bundle)]
    inner = (f"source dofus-network/tools/kaggle_fallback.sh; "
             f"kaggle_as {slot} kernels push -p {bundle}")
    return ["bash", "-c", inner]


def plan_lines(slot: int, staging_dir=DEFAULT_WARMSTART_STAGING,
               source_dataset=DEFAULT_SOURCE_DATASET,
               bundle_root=DEFAULT_BUNDLE_ROOT,
               quota_hours_slot0: float | None = None,
               publish_final=PUBLISH_FINAL) -> list[str]:
    """Exact relaunch commands for one slot (publish once per cycle)."""
    slot = parse_slot(slot)
    classes = ",".join(PAIRS[slot]) if slot < len(PAIRS) else "?"
    return [
        "# publish step (once per cycle, all slots): upload staged warmstarts",
        shlex.join(publish_command(staging_dir, source_dataset, publish_final)),
        f"# render step: slot{slot} bundle (classes={classes}) into {bundle_root}",
        shlex.join(render_command(slot, bundle_root, quota_hours_slot0)),
        f"# push step: slot{slot} bundle",
        shlex.join(push_command(slot, bundle_root)),
    ]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _positive_float(value: str) -> float:
    try:
        hours = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"quota hours must be a number: {value!r}")
    if hours <= 0:
        raise argparse.ArgumentTypeError(f"quota hours must be > 0: {value!r}")
    return hours


def cmd_inventory(slot_outdir) -> int:
    slot_dir = Path(slot_outdir)
    if not slot_dir.is_dir():
        print(f"slot out dir not found: {slot_dir}", file=sys.stderr)
        return 2
    print(format_inventory(build_inventory(slot_dir)))
    return 0


def cmd_stage(slot_outdir, staging_dir, force: bool) -> int:
    try:
        manifest = stage(slot_outdir, staging_dir, force=force)
    except FileExistsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2 if isinstance(exc, (FileNotFoundError,)) or "overlaps" in str(exc) \
            or "non-empty" in str(exc) else 1
    for f in manifest["files"]:
        print(f"staged {f['dest']} (class={f['class']} tier={f['tier']} "
              f"size={f['size']} md5={f['md5']} mobs_beaten={f['mobs_beaten']})")
    for s in manifest["skipped"]:
        print(f"skipped class={s['class']} tier={s['tier']} "
              f"name={s['name']}: {s['reason']}")
    print(f"manifest: {Path(staging_dir) / 'manifest.json'} "
          f"({len(manifest['files'])} files, {len(manifest['skipped'])} skipped)")
    return 0


def cmd_plan(slot: int, staging_dir, source_dataset, bundle_root,
             quota_hours_slot0, publish_final) -> int:
    for line in plan_lines(slot, staging_dir, source_dataset, bundle_root,
                           quota_hours_slot0, publish_final):
        print(line)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="harvest_relaunch.py",
        description="Inventory a pulled slot dir, stage its best "
                    "checkpoints as warmstart files, and print the exact "
                    "relaunch commands (publish + render + push). "
                    "Never publishes or pushes itself.")
    sub = p.add_subparsers(dest="cmd", required=True)

    inv = sub.add_parser("inventory", help="per-class ckpt/report listing of a slot out dir")
    inv.add_argument("slot_outdir", help="pulled slot output dir (e.g. /home/sao/kaggle-out/slot0)")

    st = sub.add_parser("stage", help="stage selected checkpoints as warmstart_*.pkl + manifest.json")
    st.add_argument("slot_outdir", help="pulled slot output dir")
    st.add_argument("staging_dir", help="warmstart staging dir (accumulates across slots)")
    st.add_argument("--force", action="store_true",
                    help="allow a non-empty staging dir: overwrite same-named "
                         "warmstarts, keep other files, merge manifest")

    pl = sub.add_parser("plan", help="print exact relaunch commands for one slot (print only)")
    pl.add_argument("slot", type=parse_slot, help="slot 0-7 (or slot<N>)")
    pl.add_argument("--quota-hours-slot0", type=_positive_float, default=None,
                    metavar="HOURS",
                    help="slot-0 quota override threaded into the printed "
                         "launch_pairs.py render (slot 0 only; default: "
                         "launch_pairs --quota-hours applies)")
    pl.add_argument("--staging-dir", default=str(DEFAULT_WARMSTART_STAGING),
                    help=f"warmstart staging dir for --warmstart-dir "
                         f"(default: {DEFAULT_WARMSTART_STAGING})")
    pl.add_argument("--source-dataset", default=str(DEFAULT_SOURCE_DATASET),
                    help=f"regen dataset dir for --source-dataset "
                         f"(default: {DEFAULT_SOURCE_DATASET})")
    pl.add_argument("--bundle-root", default=str(DEFAULT_BUNDLE_ROOT),
                    help=f"pairbundle root for render/push "
                         f"(default: {DEFAULT_BUNDLE_ROOT})")
    pl.add_argument("--publish-final", default=str(PUBLISH_FINAL),
                    help=f"publish_final.py path (default: {PUBLISH_FINAL})")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "inventory":
        return cmd_inventory(args.slot_outdir)
    if args.cmd == "stage":
        return cmd_stage(args.slot_outdir, args.staging_dir, args.force)
    if args.cmd == "plan":
        return cmd_plan(args.slot, args.staging_dir, args.source_dataset,
                        args.bundle_root, args.quota_hours_slot0,
                        args.publish_final)
    return 2  # pragma: no cover - argparse required=True


if __name__ == "__main__":
    sys.exit(main())
