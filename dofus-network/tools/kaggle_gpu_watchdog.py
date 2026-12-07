#!/usr/bin/env python3
"""Push a Kaggle GPU kernel with a fresh slug and a queue watchdog.

Kaggle versions that get stuck in QUEUED frequently do not recover when new
versions are pushed to the same slug.  This helper stages a clean copy of the
kernel, rotates the slug for every attempt, and treats a run that stays in
QUEUED for longer than --queue-timeout as hung.

Usage:
  python3 tools/kaggle_gpu_watchdog.py \
      --kernel-dir kaggle/map_attention \
      --base-slug dofus-map-attention-run \
      --queue-timeout 5 --attempts 3 \
      --output-dir /tmp/map-attention-output
"""

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
QUEUED = {"QUEUED", "PENDING"}


def run(cmd, *, capture=True):
    proc = subprocess.run(cmd, text=True, capture_output=capture)
    if proc.returncode and capture:
        raise RuntimeError(f"{' '.join(cmd)} failed ({proc.returncode}): "
                           f"{(proc.stderr or proc.stdout or '').strip()[:500]}")
    return proc


def status(slug):
    ref = slug if "/" in slug else f"tajdinenizar/{slug}"
    proc = subprocess.run(["kaggle", "kernels", "status", ref],
                          text=True, capture_output=True)
    text = ((proc.stdout or "") + (proc.stderr or "")).strip()
    if proc.returncode:
        return "STATUS_ERROR", text
    marker = 'status "'
    if marker not in text:
        return "UNKNOWN", text
    state = text.split(marker, 1)[1].rstrip('"')
    return state.rsplit(".", 1)[-1], text


def pushed_slug(push_output, requested):
    """Kaggle derives the slug from the title when it does not match the id."""
    import re
    m = re.search(r"/code/[^/]+/([A-Za-z0-9._-]+)", push_output or "")
    if m:
        return m.group(1)
    return requested


def stage(kernel_dir, workdir, slug, title, enable_gpu, machine_shape):
    dest = Path(workdir) / "kernel"
    shutil.copytree(kernel_dir, dest, dirs_exist_ok=True)
    meta_path = dest / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["id"] = f"tajdinenizar/{slug}"
    meta["title"] = title
    meta["enable_gpu"] = bool(enable_gpu)
    meta["enable_tpu"] = False
    if enable_gpu:
        meta["machine_shape"] = machine_shape
    else:
        meta.pop("machine_shape", None)
    # The CLI does not understand "accelerator" in kernel-metadata.json; the
    # supported field is machine_shape.  Leave the server-side default image.
    meta.pop("accelerator", None)
    # Leave docker_image_pinning_type unset: the CLI rejects unknown metadata
    # fields with a 400 on SaveKernel, and the default pin already resolves.
    meta.pop("docker_image_pinning_type", None)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return dest, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kernel-dir", required=True)
    p.add_argument("--base-slug", default="dofus-map-attention-run")
    p.add_argument("--queue-timeout", type=float, default=5.0,
                   help="seconds a version may stay QUEUED before it is called hung")
    p.add_argument("--poll-interval", type=float, default=1.0)
    p.add_argument("--attempts", type=int, default=3)
    p.add_argument("--run-timeout", type=float, default=6 * 3600)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--machine-shape", default="NvidiaTeslaT4")
    args = p.parse_args()
    if args.poll_interval > args.queue_timeout:
        p.error("--poll-interval must not exceed --queue-timeout, or the first "
                "poll already past the hang threshold")

    # Kaggle rejects slugs longer than ~32 characters with a 400 on SaveKernel.
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%H%M%S")
    ledger = []

    for attempt in range(1, args.attempts + 1):
        slug = f"{getattr(args, 'base_slug')}-{stamp}{attempt}"
        with tempfile.TemporaryDirectory(prefix="kaggle-watchdog-") as td:
            # The title must slugify to the requested id, otherwise Kaggle
            # silently creates a different slug derived from the title.
            title = slug.split("/", 1)[-1].replace("-", " ")
            dest, meta = stage(Path(args.kernel_dir), td, slug, title,
                               not args.no_gpu, args.machine_shape)
            print(f"[watchdog] attempt {attempt}: pushing {slug}", flush=True)
            push = run(["kaggle", "kernels", "push", "-p", str(dest)])
            push_text = (push.stdout or "") + (push.stderr or "")
            print(push_text.strip(), flush=True)
            if "Maximum batch GPU session count" in push_text:
                ledger.append({"slug": slug, "state": "GPU_SESSION_LIMIT",
                               "detail": push_text.strip()[-500:]})
                print("[watchdog] no GPU slot available; cancel a queued GPU "
                      "session before retrying", flush=True)
                write_ledger(ledger)
                return 3
            slug = pushed_slug(push_text, slug.split("/", 1)[-1])
            print(f"[watchdog] tracking actual slug {slug}", flush=True)

            queued_since = None
            run_started = None
            last_state = None
            while True:
                state, raw = status(slug)
                if state != last_state:
                    print(f"[watchdog] {slug}: {state}", flush=True)
                    last_state = state
                now = time.monotonic()

                if state in QUEUED:
                    if queued_since is None:
                        queued_since = now
                    if now - queued_since >= args.queue_timeout:
                        ledger.append({"slug": slug, "state": "HUNG_QUEUED",
                                       "seconds": round(now - queued_since, 2)})
                        print(f"[watchdog] {slug} hung in queue; rotating slug", flush=True)
                        break
                elif state.startswith("RUNNING"):
                    queued_since = None
                    if run_started is None:
                        run_started = now
                    if now - run_started > args.run_timeout:
                        ledger.append({"slug": slug, "state": "RUN_TIMEOUT"})
                        break
                elif "COMPLETE" in state:
                    ledger.append({"slug": slug, "state": "COMPLETE"})
                    out = args.output_dir or str(Path(td) / "output")
                    Path(out).mkdir(parents=True, exist_ok=True)
                    got = run(["kaggle", "kernels", "output",
                               f"tajdinenizar/{slug}", "-p", out])
                    print((got.stdout or "").strip(), flush=True)
                    print(f"[watchdog] outputs in {out}", flush=True)
                    write_ledger(ledger)
                    return 0
                else:
                    ledger.append({"slug": slug, "state": state, "detail": raw})
                    write_ledger(ledger)
                    logs = run(["kaggle", "kernels", "logs", f"tajdinenizar/{slug}"])
                    print((logs.stdout or "")[-4000:], flush=True)
                    print(f"[watchdog] terminal state {state}; stopping", flush=True)
                    return 2

                time.sleep(args.poll_interval)
    else:
        print("[watchdog] all attempts hung in queue", flush=True)

    write_ledger(ledger)
    return 1


def meta_title(kernel_dir):
    meta = json.loads((Path(kernel_dir) / "kernel-metadata.json").read_text(encoding="utf-8"))
    return meta.get("title", "Kaggle run")


def write_ledger(ledger):
    path = Path("data/kaggle_watchdog_ledger.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
