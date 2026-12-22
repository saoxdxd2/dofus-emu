"""Unit tests for tools/harvest_kernels.py (no network, no Kaggle calls).

Covers: per-slot auth command shapes (slot 0 = primary plain `kaggle`,
slots 1-7 = kaggle_fallback.sh `kaggle_as <slot>`), dry-run printing
without executing, status-output parsing + failure classification with
subprocess mocked, logs tail trimming + snapshot kill path with a fake
Popen plus a real bash-wrapped sleeper process tree, inventory
parsing/building on fixture listings, boards-pack mapping
for checkpoints, the /tmp out-root refusal, and eval-row appending.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import harvest_kernels as hk  # noqa: E402


# -- slots / refs / auth shapes -------------------------------------------

def test_parse_slot_forms():
    assert hk.parse_slot(0) == 0
    assert hk.parse_slot("3") == 3
    assert hk.parse_slot("slot3") == 3
    assert hk.parse_slot("Slot7") == 7
    with pytest.raises(argparse.ArgumentTypeError):
        hk.parse_slot("8")
    with pytest.raises(argparse.ArgumentTypeError):
        hk.parse_slot("bogus")


def test_kernel_refs_match_launch_pairs_map():
    assert hk.kernel_ref(0) == "tajdinenizar/dofusfarm-encounter-training"
    assert hk.kernel_ref(7) == "ghjkfh/dofusfarm-encounter-training"
    assert hk.PAIRS[0] == ("bellaphone", "cra")
    assert len(hk.PAIRS) == 8


def test_slot0_primary_invocation_shape():
    argv = hk.kaggle_argv(0, ["kernels", "status", hk.kernel_ref(0)])
    assert argv == ["kaggle", "kernels", "status", hk.kernel_ref(0)]
    assert "kaggle_as" not in hk.format_command(argv)
    assert hk.auth_mode(0) == "primary"
    assert "access_token_fallback" not in hk.auth_description(0)


@pytest.mark.parametrize("slot", [1, 2, 3, 7])
def test_fallback_slots_use_kaggle_as(slot):
    argv = hk.kaggle_argv(slot, ["kernels", "status", hk.kernel_ref(slot)])
    assert argv[0] == "bash" and argv[1] == "-c"
    inner = argv[2]
    assert "kaggle_fallback.sh" in inner
    assert f"kaggle_as {slot} " in inner
    assert f"kernels status {hk.kernel_ref(slot)}" in inner
    assert hk.auth_mode(slot) == "fallback"
    assert "fallback" in hk.auth_description(slot)


def test_command_shapes():
    assert hk.status_command(0)[:2] == ["kaggle", "kernels"]
    logs = hk.format_command(hk.logs_command(3))
    assert "kernels logs -f" in logs and "kaggle_as 3" in logs
    out = Path("/home/sao/kaggle-out/slot2")
    pull = hk.pull_command(2, out, force=True)
    joined = hk.format_command(pull)
    assert "kernels output" in joined and "-o" in joined
    assert str(out) in joined


# -- status parsing / classification ---------------------------------------

def test_parse_kernel_status_live_shape():
    text = 'tajdinenizar/dofusfarm-encounter-training has status "KernelWorkerStatus.ERROR"'
    assert hk.parse_kernel_status(text) == "ERROR"
    assert hk.parse_kernel_status('x has status "KernelWorkerStatus.COMPLETE"') == "COMPLETE"
    assert hk.parse_kernel_status("Kernel status: RUNNING") == "RUNNING"
    assert hk.parse_kernel_status("  \nweird first line\n") == "weird first line"
    assert hk.parse_kernel_status("") == "UNKNOWN"


def test_classify_failure():
    assert hk.classify_failure(0, "has status COMPLETE", "") == "OK"
    assert hk.classify_failure(1, "", "401 Unauthorized") == "AUTH-FAIL"
    assert hk.classify_failure(1, "", "Permission 'kernels.get' was denied") == "AUTH-FAIL"
    deleted = ("Cannot access kernel 'uzumakihh/x' (Permission 'kernels.get' "
               "was denied). wrong kernel slug.")
    assert hk.classify_failure(1, "", deleted) == "NOT-FOUND"
    assert hk.classify_failure(1, "", "boom") == "ERROR"


# -- dry-run (no execution) -------------------------------------------------

def test_dry_run_status_both_flag_positions(capsys):
    with mock.patch.object(hk.subprocess, "run",
                           side_effect=AssertionError("must not execute")):
        assert hk.main(["--dry-run", "status", "0", "3"]) == 0
        out = capsys.readouterr().out
        assert "kaggle kernels status tajdinenizar/dofusfarm-encounter-training" in out
        assert "kaggle_as 3" in out and "saofrvpn/dofusfarm-encounter-training" in out
        assert hk.main(["status", "0", "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "kaggle kernels status" in out


def test_dry_run_logs_and_pull(capsys):
    with mock.patch.object(hk.subprocess, "run",
                           side_effect=AssertionError("must not execute")):
        assert hk.main(["--dry-run", "logs", "1", "--seconds", "5"]) == 0
        out = capsys.readouterr().out
        assert "kernels logs -f" in out and "kaggle_as 1" in out
        assert "uzumakihh/dofusfarm-encounter-training" in out
        assert hk.main(["pull", "2", "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "kernels output" in out
        assert "/home/sao/kaggle-out/slot2" in out
        assert "inventory.json" in out


def test_dry_run_eval_lists_checkpoints(tmp_path, capsys):
    slot_dir = tmp_path / "out" / "slot0"
    slot_dir.mkdir(parents=True)
    (slot_dir / "encounter_policy_bellaphone_default.pkl").write_bytes(b"x")
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "enc_bellaphone_default.npz").write_bytes(b"")
    with mock.patch.object(hk.subprocess, "run",
                           side_effect=AssertionError("must not execute")):
        rc = hk.main(["--dry-run", "--allow-tmp", "--out-root", str(tmp_path / "out"),
                      "eval", "0", "--boards", "16", "--dataset-dir", str(ds)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "encounter_policy_bellaphone_default.pkl" in out
    assert "enc_bellaphone_default.npz" in out
    assert "boards=16" in out


# -- status with subprocess mocked ------------------------------------------

def test_status_continues_past_per_slot_failure(capsys):
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        joined = " ".join(argv)
        if "kaggle_as 3" in joined:
            return subprocess.CompletedProcess(argv, 1, "", "401 Unauthorized")
        return subprocess.CompletedProcess(
            argv, 0,
            'tajdinenizar/dofusfarm-encounter-training has status '
            '"KernelWorkerStatus.ERROR"', "")

    with mock.patch.object(hk.subprocess, "run", side_effect=fake_run):
        rc = hk.main(["status", "0", "3"])
    out = capsys.readouterr().out
    assert rc == 0  # table produced; slot0 answered
    assert len(calls) == 2  # slot3 failure did not abort the run
    assert "ERROR" in out and "AUTH-FAIL" in out
    assert "tajdinenizar" in out and "saofrvpn" in out


def test_status_all_slots_failed_exits_1(capsys):
    fake = subprocess.CompletedProcess([], 1, "", "401 Unauthorized")
    with mock.patch.object(hk.subprocess, "run", return_value=fake):
        assert hk.main(["status", "0", "1"]) == 1
    assert "AUTH-FAIL" in capsys.readouterr().out


# -- logs tail trimming + snapshot ------------------------------------------

def test_trim_tail_lines():
    text = "a\nb\nc\nd\n"
    assert hk.trim_tail_lines(text, 2) == "c\nd\n"
    assert hk.trim_tail_lines(text, 10) == text
    assert hk.trim_tail_lines(text, 0) == text
    assert hk.trim_tail_lines(text, None) == text
    assert hk.trim_tail_lines("", 5) == ""
    assert hk.trim_tail_lines("no-newline", 1) == "no-newline"


class _FakeProc:
    """communicate() times out once (live tail), then returns after kill()."""

    def __init__(self, *a, **kw):
        self.returncode = None
        self.killed = False
        self.calls = 0

    def kill(self):
        self.killed = True
        self.returncode = -9

    def communicate(self, timeout=None):
        self.calls += 1
        if timeout is not None:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
        return ("line1\nline2\nline3\nline4\n", None)


def test_snapshot_logs_kills_and_trims():
    made = {}

    def factory(argv, **kw):
        proc = _FakeProc(argv, **kw)
        made["proc"] = proc
        made["argv"] = argv
        made["kw"] = kw
        return proc

    rc, text = hk.snapshot_logs(
        hk.logs_command(0), seconds=1, tail_lines=2, popen_factory=factory)
    assert made["argv"] == hk.logs_command(0)
    # Own-session launch is what makes the group kill on timeout possible.
    assert made["kw"].get("start_new_session") is True
    assert made["proc"].killed
    assert rc == -9
    assert text == "line3\nline4\n"


def test_snapshot_logs_kills_bash_wrapped_sleeper_real_tree(tmp_path):
    """Real process tree: bash wrapper + background sleeper grandchild.

    Regression for the slots 1-7 argv shape (``bash -c '...; kaggle_as N
    kernels logs -f ...'``): killing only the wrapper orphans the child,
    which keeps stdout open and blocks the reap ``communicate()`` until
    the sleeper exits on its own. The group kill must return in ~timeout
    seconds and leave no sleeper behind. The sleeper records its own pid
    so the orphan check is by pid, not a pgrep pattern other tests could
    match.
    """
    pidfile = tmp_path / "sleeper.pid"
    argv = ["bash", "-c",
            f"sleep 30 & echo $! > {shlex.quote(str(pidfile))}; wait"]
    child_pid = None
    try:
        t0 = time.monotonic()
        rc, _text = hk.snapshot_logs(argv, seconds=1, tail_lines=10)
        elapsed = time.monotonic() - t0
        assert elapsed < 5, f"snapshot took {elapsed:.1f}s (orphan held pipe?)"
        assert rc == -9
        child_pid = int(pidfile.read_text(encoding="utf-8").strip())
        # The orphan is reparented to init, which reaps it; poll briefly
        # instead of demanding ProcessLookupError the instant we return.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"orphaned sleeper pid={child_pid} still alive")
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


# -- inventory ----------------------------------------------------------------

def test_inventory_from_entries_fixture():
    entries = [
        ("sub/encounter_policy_iop_max.pkl", 999),
        ("encounter_policy_cra_boss.pkl", 123),
        ("report_cra_boss.json", 45),
        ("report_bellaphone_max.json", 50),
        ("logs.txt", 9),
        ("notes.md", 7),
        ("inventory.json", 1111),        # tool artifact: excluded
        ("paired_eval.jsonl", 2222),     # tool artifact: excluded
    ]
    inv = hk.inventory_from_entries(0, entries, pulled_at="2026-12-10T00:00:00+00:00")
    assert inv["slot"] == 0
    assert inv["kernel"] == "tajdinenizar/dofusfarm-encounter-training"
    assert inv["classes"] == ["bellaphone", "cra"]
    assert inv["pulled_at"] == "2026-12-10T00:00:00+00:00"
    assert inv["total_bytes"] == 999 + 123 + 45 + 50 + 9 + 7
    assert inv["counts"] == {"checkpoint": 2, "report": 2, "log": 1, "other": 1}
    paths = [f["path"] for f in inv["files"]]
    assert paths == sorted(paths)
    by_path = {f["path"]: f for f in inv["files"]}
    assert by_path["encounter_policy_cra_boss.pkl"] == {
        "path": "encounter_policy_cra_boss.pkl", "size_bytes": 123,
        "kind": "checkpoint"}
    assert by_path["report_cra_boss.json"]["kind"] == "report"


def test_build_inventory_from_disk(tmp_path):
    (tmp_path / "encounter_policy_cra_boss.pkl").write_bytes(b"\x00" * 10)
    (tmp_path / "report_cra_boss.json").write_bytes(b"{}")
    (tmp_path / "inventory.json").write_bytes(b"stale")
    inv = hk.build_inventory(3, tmp_path, pulled_at="t")
    assert inv["kernel"].startswith("saofrvpn/")
    assert inv["total_bytes"] == 12
    assert inv["counts"] == {"checkpoint": 1, "report": 1}
    assert hk.build_inventory(3, tmp_path / "missing")["files"] == []


def test_find_checkpoints_sorted_recursive(tmp_path):
    (tmp_path / "b.pkl").write_bytes(b"1")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.pkl").write_bytes(b"1")
    (tmp_path / "report_x.json").write_bytes(b"{}")
    found = [p.name for p in hk.find_checkpoints(tmp_path)]
    assert found == ["b.pkl", "a.pkl"] or found == ["a.pkl", "b.pkl"]
    assert hk.find_checkpoints(tmp_path / "missing") == []


# -- pull with subprocess mocked ----------------------------------------------

def test_pull_writes_inventory(tmp_path, capsys):
    out_root = tmp_path / "kaggle-out"
    slot_dir = out_root / "slot0"
    slot_dir.mkdir(parents=True)
    ckpt = slot_dir / "encounter_policy_cra_boss.pkl"
    ckpt.write_bytes(b"\x00" * 42)
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = argv
        return subprocess.CompletedProcess(argv, 0, "downloaded", "")

    with mock.patch.object(hk.subprocess, "run", side_effect=fake_run):
        rc = hk.main(["--allow-tmp", "--out-root", str(out_root), "pull", "0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert seen["argv"][0] == "kaggle"  # slot0 primary shape
    inv = json.loads((slot_dir / "inventory.json").read_text(encoding="utf-8"))
    assert inv["counts"] == {"checkpoint": 1}
    assert inv["files"][0]["size_bytes"] == 42
    assert "inventory.json" in out


def test_pull_auth_failure_reported_not_fatal_shape(tmp_path, capsys):
    fake = subprocess.CompletedProcess([], 1, "", "401 Unauthorized")
    with mock.patch.object(hk.subprocess, "run", return_value=fake):
        rc = hk.main(["--allow-tmp", "--out-root", str(tmp_path), "pull", "4"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "AUTH-FAIL" in err
    assert not (tmp_path / "slot4" / "inventory.json").exists()


# -- out-root guard -------------------------------------------------------------

def test_out_root_refuses_tmp_by_default():
    with pytest.raises(ValueError, match="refusing out dir under"):
        hk.resolve_out_root("/tmp/harvest-out")
    assert hk.main(["pull", "0", "--out-root", "/tmp/harvest-out"]) == 2
    assert hk.resolve_out_root("/tmp/harvest-out", allow_tmp=True) == Path(
        "/tmp/harvest-out").resolve()
    ok = hk.resolve_out_root("/home/sao/kaggle-out")
    assert ok == Path("/home/sao/kaggle-out").resolve()


# -- eval helpers -----------------------------------------------------------------

def test_boards_pack_for_checkpoint(tmp_path):
    ds = tmp_path / "dataset"
    ds.mkdir()
    (ds / "enc_bellaphone_default.npz").write_bytes(b"")
    (ds / "enc_cra_boss.npz").write_bytes(b"")
    (ds / "enc_cra_default.npz").write_bytes(b"")
    assert hk.boards_pack_for_checkpoint(
        "encounter_policy_bellaphone_default.pkl", ds) == ds / "enc_bellaphone_default.npz"
    assert hk.boards_pack_for_checkpoint(
        "encounter_policy_cra_boss.pkl", ds) == ds / "enc_cra_boss.npz"
    # unknown tier falls back to the class default pack
    assert hk.boards_pack_for_checkpoint(
        "encounter_policy_cra_max.pkl", ds) == ds / "enc_cra_default.npz"
    # unmappable names refuse instead of guessing a class
    assert hk.boards_pack_for_checkpoint("mystery.pkl", ds) is None
    assert hk.boards_pack_for_checkpoint(
        "encounter_policy_unknownclass_default.pkl", ds) is None


def test_lean_summary_and_append_eval_row(tmp_path):
    full = {"win": 0.5, "loss": 0.25, "undecided": 0.25, "boards": 32,
            "mean_rounds": 3.0, "mean_hp_differential": 0.1,
            "obs_width": [87, 13], "per_monster": {"1": {}}, "extra": 1}
    lean = hk.lean_summary(full)
    assert lean == {"boards": 32, "win": 0.5, "loss": 0.25, "undecided": 0.25,
                    "mean_rounds": 3.0, "mean_hp_differential": 0.1,
                    "obs_width": [87, 13]}
    rows = tmp_path / "slot0" / "paired_eval.jsonl"
    hk.append_eval_row(rows, {"checkpoint": "a.pkl", "policy": lean})
    hk.append_eval_row(rows, {"checkpoint": "b.pkl", "error": "boom"})
    lines = rows.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["checkpoint"] == "a.pkl"
    assert json.loads(lines[1])["error"] == "boom"


def test_eval_no_checkpoints_is_clean_error(tmp_path, capsys):
    rc = hk.main(["--allow-tmp", "--out-root", str(tmp_path), "eval", "5"])
    assert rc == 1
    assert "no .pkl checkpoints" in capsys.readouterr().err
