"""Unit tests for tools/harvest_relaunch.py (pure fs, no network/Kaggle).

Fixture slot dir: cra has default + boss + the bare alias file (byte-copy
of default), sram has default only (boss missing, sram-like). Covers:
inventory parsing via scan and via a harvest-style inventory.json, alias
flagging/exclusion, md5/size in the stage manifest, boss-missing skip,
non-empty staging refusal + --force accumulation, source untouched, and
plan printing (publish/render/push shapes, quota-slot0 override).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import harvest_relaunch as hr  # noqa: E402

CRA_DEFAULT = b"cra-default-bytes"
CRA_BOSS = b"cra-boss-bytes!!"
SRAM_DEFAULT = b"sram-default-bytes"


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def make_slot(tmp_path: Path) -> Path:
    slot = tmp_path / "slot0"
    slot.mkdir(parents=True)
    (slot / "encounter_policy_cra_default.pkl").write_bytes(CRA_DEFAULT)
    (slot / "encounter_policy_cra_boss.pkl").write_bytes(CRA_BOSS)
    (slot / "encounter_policy_cra.pkl").write_bytes(CRA_DEFAULT)  # bare alias
    (slot / "encounter_policy_sram_default.pkl").write_bytes(SRAM_DEFAULT)
    (slot / "report_cra_default.json").write_text(json.dumps({
        "mobs_beaten": 12, "best_iter": 7, "eval_win_rate": 0.625,
        "selection": "best_eval"}), encoding="utf-8")
    (slot / "report_cra_boss.json").write_text(json.dumps({
        "mobs_beaten": 3, "best_iter": 9}), encoding="utf-8")
    (slot / "report_sram_default.json").write_text(json.dumps({
        "mobs_beaten": 0, "best_iter": 2}), encoding="utf-8")
    return slot


def _snapshot(d: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.is_file()}


# -- inventory: scan ---------------------------------------------------------

def test_inventory_scan_parses_classes_alias_and_reports(tmp_path):
    slot = make_slot(tmp_path)
    inv = hr.build_inventory(slot)
    assert inv["source"] == "scan"
    assert sorted(inv["classes"]) == ["cra", "sram"]

    cra_ckpts = {c["tier"]: c for c in inv["classes"]["cra"]["checkpoints"]
                 if not c["alias"]}
    assert sorted(cra_ckpts) == ["boss", "default"]
    assert cra_ckpts["default"]["md5"] == _md5(CRA_DEFAULT)
    assert cra_ckpts["default"]["size"] == len(CRA_DEFAULT)
    assert cra_ckpts["boss"]["md5"] == _md5(CRA_BOSS)

    aliases = [c for c in inv["classes"]["cra"]["checkpoints"] if c["alias"]]
    assert len(aliases) == 1
    assert aliases[0]["name"] == "encounter_policy_cra.pkl"
    assert aliases[0]["tier"] is None
    assert aliases[0]["md5"] == _md5(CRA_DEFAULT)  # byte-alias of _default

    cra_default_report = inv["classes"]["cra"]["reports"]["default"]
    assert cra_default_report["mobs_beaten"] == 12
    assert cra_default_report["best_iter"] == 7
    assert cra_default_report["eval_win"] == 0.625
    cra_boss_report = inv["classes"]["cra"]["reports"]["boss"]
    assert cra_boss_report["mobs_beaten"] == 3
    assert cra_boss_report["best_iter"] == 9
    assert cra_boss_report["eval_win"] is None  # absent in the report

    sram = inv["classes"]["sram"]
    assert [c["name"] for c in sram["checkpoints"]] == [
        "encounter_policy_sram_default.pkl"]
    assert sram["reports"]["default"]["mobs_beaten"] == 0


def test_inventory_cli_flags_alias(tmp_path, capsys):
    slot = make_slot(tmp_path)
    assert hr.main(["inventory", str(slot)]) == 0
    out = capsys.readouterr().out
    assert "encounter_policy_cra.pkl" in out
    assert "alias-excluded" in out
    assert "mobs_beaten=12" in out
    assert hr.main(["inventory", str(tmp_path / "missing")]) == 2


# -- inventory: inventory.json ------------------------------------------------

def test_inventory_prefers_inventory_json_when_present(tmp_path):
    slot = make_slot(tmp_path)
    files = [{"path": p.name, "size_bytes": p.stat().st_size,
              "kind": "checkpoint" if p.suffix == ".pkl" else "report"}
             for p in sorted(slot.iterdir())]
    (slot / "inventory.json").write_text(json.dumps({
        "slot": 0, "kernel": "tajdinenizar/dofusfarm-encounter-training",
        "classes": ["cra", "sram"], "files": files}), encoding="utf-8")
    inv = hr.build_inventory(slot)
    assert inv["source"] == "inventory.json"
    assert inv["classes"]["cra"]["reports"]["default"]["mobs_beaten"] == 12
    assert inv["classes"]["cra"]["checkpoints"][0]["md5"]  # disk re-hash


# -- stage --------------------------------------------------------------------

def test_stage_selects_correct_files_alias_excluded_manifest_md5(tmp_path):
    slot = make_slot(tmp_path)
    before = _snapshot(slot)
    staging = tmp_path / "warmstarts"
    manifest = hr.stage(slot, staging)

    staged = sorted(p.name for p in staging.iterdir() if p.name != "manifest.json")
    assert staged == ["warmstart_cra_boss.pkl", "warmstart_cra_default.pkl",
                      "warmstart_sram_default.pkl"]
    assert "warmstart_cra.pkl" not in staged  # alias never staged
    assert (staging / "warmstart_cra_default.pkl").read_bytes() == CRA_DEFAULT
    assert (staging / "warmstart_cra_boss.pkl").read_bytes() == CRA_BOSS
    assert (staging / "warmstart_sram_default.pkl").read_bytes() == SRAM_DEFAULT

    on_disk = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    by_dest = {f["dest"]: f for f in manifest["files"]}
    assert by_dest["warmstart_cra_default.pkl"] == {
        "class": "cra", "tier": "default",
        "source": "encounter_policy_cra_default.pkl",
        "dest": "warmstart_cra_default.pkl",
        "md5": _md5(CRA_DEFAULT), "size": len(CRA_DEFAULT),
        "mobs_beaten": 12, "best_iter": 7}
    assert by_dest["warmstart_cra_boss.pkl"]["md5"] == _md5(CRA_BOSS)
    assert by_dest["warmstart_cra_boss.pkl"]["mobs_beaten"] == 3
    assert by_dest["warmstart_sram_default.pkl"]["class"] == "sram"
    assert by_dest["warmstart_sram_default.pkl"]["mobs_beaten"] == 0

    assert _snapshot(slot) == before  # source never modified


def test_stage_missing_boss_and_alias_listed_in_skipped(tmp_path):
    slot = make_slot(tmp_path)
    manifest = hr.stage(slot, tmp_path / "warmstarts")
    skipped = {(s["class"], s["tier"]): s for s in manifest["skipped"]}
    assert skipped[("sram", "boss")]["name"] is None
    assert "missing boss" in skipped[("sram", "boss")]["reason"]
    assert skipped[("cra", None)]["name"] == "encounter_policy_cra.pkl"
    assert "alias-excluded" in skipped[("cra", None)]["reason"]
    # cra itself misses nothing selected
    assert ("cra", "default") not in skipped and ("cra", "boss") not in skipped


def test_stage_refuses_nonempty_without_force_and_force_accumulates(tmp_path, capsys):
    slot = make_slot(tmp_path)
    staging = tmp_path / "warmstarts"
    staging.mkdir()
    (staging / "junk.txt").write_text("keep me", encoding="utf-8")
    import pytest
    with pytest.raises(FileExistsError):
        hr.stage(slot, staging)
    assert hr.main(["stage", str(slot), str(staging)]) == 2
    assert not (staging / "warmstart_cra_default.pkl").exists()

    assert hr.main(["stage", str(slot), str(staging)]) == 2  # still refused
    assert hr.main(["stage", str(slot), str(staging), "--force"]) == 0
    capsys.readouterr()
    assert (staging / "junk.txt").read_text(encoding="utf-8") == "keep me"  # preserved
    assert (staging / "warmstart_cra_default.pkl").exists()

    # Re-staging with --force merges by dest: no duplicate manifest rows.
    assert hr.main(["stage", str(slot), str(staging), "--force"]) == 0
    capsys.readouterr()
    manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 3


def test_stage_refuses_staging_overlapping_source(tmp_path):
    slot = make_slot(tmp_path)
    import pytest
    with pytest.raises(ValueError, match="overlaps"):
        hr.stage(slot, slot)
    with pytest.raises(ValueError, match="overlaps"):
        hr.stage(slot, slot / "warmstarts")


def test_stage_force_second_slot_overwrite_warns_and_accumulates_sources(
        tmp_path, capsys):
    # Cross-slot collision (the same-slot restage alone missed this):
    # a SECOND slot dir restaged with --force overwrites the first
    # slot's same-class warmstarts, warns on stderr naming each dest
    # + prior provenance, and the manifest keeps both slot dirs.
    slot_a = make_slot(tmp_path)  # cra default+boss, sram default
    staging = tmp_path / "warmstarts"
    first = hr.stage(slot_a, staging)
    assert first["sources"] == [str(slot_a)]
    assert first["source_dir"] == str(slot_a)
    capsys.readouterr()

    slot_b = tmp_path / "slot1"
    slot_b.mkdir()
    cra_default_v2 = b"cra-default-v2-bytes"
    cra_boss_v2 = b"cra-boss-v2-bytes!!"
    (slot_b / "encounter_policy_cra_default.pkl").write_bytes(cra_default_v2)
    (slot_b / "encounter_policy_cra_boss.pkl").write_bytes(cra_boss_v2)
    (slot_b / "report_cra_default.json").write_text(json.dumps({
        "mobs_beaten": 99, "best_iter": 1}), encoding="utf-8")

    second = hr.stage(slot_b, staging, force=True)
    err = capsys.readouterr().err
    assert "warning" in err
    assert "overwriting" in err
    assert "warmstart_cra_default.pkl" in err
    assert "warmstart_cra_boss.pkl" in err
    # Prior manifest provenance named for the overwritten dests.
    assert "encounter_policy_cra_default.pkl" in err  # prior entry source
    assert str(slot_a) in err  # prior source_dir
    assert _md5(CRA_DEFAULT) in err  # prior entry md5

    # Content is the second slot's; the sram row from slot A survives.
    assert (staging / "warmstart_cra_default.pkl").read_bytes() == cra_default_v2
    assert (staging / "warmstart_cra_boss.pkl").read_bytes() == cra_boss_v2
    assert (staging / "warmstart_sram_default.pkl").read_bytes() == SRAM_DEFAULT

    # sources accumulates (append on merge, dedupe); source_dir retained
    # as the latest call for schema compatibility.
    assert second["sources"] == [str(slot_a), str(slot_b)]
    assert second["source_dir"] == str(slot_b)
    on_disk = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["sources"] == [str(slot_a), str(slot_b)]
    by_dest = {f["dest"]: f for f in second["files"]}
    assert sorted(by_dest) == ["warmstart_cra_boss.pkl",
                                "warmstart_cra_default.pkl",
                                "warmstart_sram_default.pkl"]
    assert by_dest["warmstart_cra_default.pkl"]["md5"] == _md5(cra_default_v2)
    assert by_dest["warmstart_cra_default.pkl"]["mobs_beaten"] == 99
    assert by_dest["warmstart_sram_default.pkl"]["md5"] == _md5(SRAM_DEFAULT)

    # Restaging slot B again dedupes sources (no repeats).
    third = hr.stage(slot_b, staging, force=True)
    capsys.readouterr()
    assert third["sources"] == [str(slot_a), str(slot_b)]


# -- plan ---------------------------------------------------------------------

def test_plan_slot0_quota_override_and_publish_push_shapes(tmp_path, capsys):
    staging = tmp_path / "warmstarts"
    source = tmp_path / "regen-dataset"
    rc = hr.main(["plan", "0", "--quota-hours-slot0", "8.5",
                  "--staging-dir", str(staging),
                  "--source-dataset", str(source)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "publish_final.py --execute" in out
    assert f"--warmstart-dir {staging}" in out
    assert f"--source-dataset {source}" in out
    assert "--quota-hours-slot0 8.5" in out
    assert "launch_pairs.py --slots 0" in out
    assert ("kaggle kernels push -p "
            "/tmp/opencode/pairbundles-v9/slot0") in out
    assert "env -u KAGGLE_API_TOKEN kaggle" in out  # slot0 env-unset pattern


def test_plan_slot0_default_has_no_quota_override(tmp_path, capsys):
    assert hr.main(["plan", "0"]) == 0
    out = capsys.readouterr().out
    assert "--quota-hours-slot0" not in out
    assert "--quota-hours " not in out  # launch_pairs default applies


def test_plan_fallback_slot_uses_kaggle_as_and_ignores_slot0_quota(capsys):
    assert hr.main(["plan", "3", "--quota-hours-slot0", "5"]) == 0
    out = capsys.readouterr().out
    assert "--quota-hours-slot0" not in out  # override is slot-0 only
    assert "kaggle_as 3 kernels push -p" in out
    assert "/tmp/opencode/pairbundles-v9/slot3" in out


def test_plan_default_staging_and_source_dataset(tmp_path, capsys):
    assert hr.main(["plan", "1"]) == 0
    out = capsys.readouterr().out
    assert f"--warmstart-dir {hr.DEFAULT_WARMSTART_STAGING}" in out
    assert f"--source-dataset {hr.DEFAULT_SOURCE_DATASET}" in out
    assert "kaggle_as 1" in out


def test_default_bundle_root_under_launch_pairs_allowed_out_base():
    # Pin: the default bundle root must be one launch_pairs.py accepts
    # (it rejects any --out-root outside ALLOWED_OUT_BASE), so the
    # printed render command is actually runnable. tools/ is on
    # sys.path (top of file), same import pattern as harvest_relaunch.
    import launch_pairs

    assert hr.DEFAULT_BUNDLE_ROOT == Path("/tmp/opencode/pairbundles-v9")
    assert hr.DEFAULT_BUNDLE_ROOT.is_relative_to(
        launch_pairs.ALLOWED_OUT_BASE)
    # Render writes --out-root = bundle root; push points at the
    # rendered slot<N> dir under it.
    render = hr.render_command(0)
    assert render[render.index("--out-root") + 1] == str(
        hr.DEFAULT_BUNDLE_ROOT)
    assert str(hr.DEFAULT_BUNDLE_ROOT / "slot0") in " ".join(
        hr.push_command(0))
    assert str(hr.DEFAULT_BUNDLE_ROOT / "slot3") in " ".join(
        hr.push_command(3))
