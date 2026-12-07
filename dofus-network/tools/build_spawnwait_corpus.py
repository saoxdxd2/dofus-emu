"""Build data/tool_sft_spawnwait_v2 in the dedicated trainer's native format.

ai/dedicated_policy.py reads 42-wide base rows grouped by integer episode
and rebuilds the 266-wide history itself, so this corpus is:

* train/val: tool_sft_v3 rows copied verbatim (42-wide, gains intact);
* plus executed-action rows captured from spawn-delay sim runs (teacher
  = QuestPlanner, tracker history real): one row per executed step with
  the 42-wide base vector, the executed tool as label, its true ok/note,
  and `advanced` derived from the objectives_completed delta. Gains are
  empty (the trainer's soft targets fall back to the one-hot label for
  gainless rows). Held-out spawn seeds go to heldout.jsonl, never trained
  on, and carry `wait`/`teacher_tools` fields for coverage evaluation.

Supersedes the pre-expanded v1 corpus (266-wide rows), which the dedicated
trainer rejects on width. Rebuild: python tools/build_spawnwait_corpus.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.features import LEARNED_TOOLS, objective_features  # noqa: E402
from agent.observe import flatten, map_id_of  # noqa: E402
from agent.planner import QuestPlanner  # noqa: E402
from sim import run as sim_run  # noqa: E402

OUT = ROOT / "data" / "tool_sft_spawnwait_v2"
EP_BASE = 900000


class CapturingPolicy(QuestPlanner):
    """Teacher policy that records one training row per executed step."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = []
        self._pending = []
        self._awaiting = None
        self._prev_completed = 0

    def plan_objective(self, quest, step_idx, obj, obs):
        obj2 = obj
        if isinstance(obj, dict) and not obj.get("map_id"):
            obj2 = dict(obj, map_id=map_id_of(obs))
        calls = QuestPlanner.plan_objective(self, quest, step_idx, obj2, obs)
        if calls and calls[0].get("tool") in LEARNED_TOOLS:
            state = flatten(obs if isinstance(obs, dict) else {})
            try:
                level = int(state.get("level") or self.level_hint or 60)
            except (TypeError, ValueError):
                level = 60
            vec = objective_features(obj2 or {}, level, step_idx, state, {})
            self._pending.append({
                "x": [float(v) for v in vec],
                "first_tool": calls[0].get("tool", ""),
                "teacher_tools": [c.get("tool", "") for c in calls],
                "wait": any("waiting for a group" in str(c.get("why", ""))
                            for c in calls),
            })
        return calls

    def choose(self, *args, **kwargs):
        self._pending = []
        call = super().choose(*args, **kwargs)
        self._awaiting = None
        if call is not None and self._pending:
            tool = getattr(call, "tool", "") or ""
            self._awaiting = next(
                (r for r in self._pending if r["first_tool"] == tool),
                self._pending[0])
        return call

    def note_result(self, tool, ok, note, obs, detail=None):
        super().note_result(tool, ok, note, obs, detail)
        if self._awaiting is not None:
            row = self._awaiting
            completed = 0
            try:
                completed = int((obs or {}).get("objectives_completed") or 0)
            except (TypeError, ValueError):
                pass
            row.update({
                "tool": tool,
                "teacher": tool,
                "y": LEARNED_TOOLS.index(tool) if tool in LEARNED_TOOLS else 0,
                "ok": bool(ok),
                "note": note or "",
                "advanced": completed > self._prev_completed,
                "margin": 1.0,
                "trivial": False,
                "gains": {},
            })
            self._prev_completed = completed
            self.rows.append(row)
            self._awaiting = None


def spawn_rows(seed, steps, delay, ep):
    policy = CapturingPolicy(level_hint=60, ordering="step")
    policy._client_quests |= set(policy._curriculum(60))
    sim_run.run(policy, 60, steps, seed, spawn_delay=delay)
    out = []
    for i, r in enumerate(policy.rows):
        r = dict(r)
        r.pop("first_tool", None)
        r["ep"] = ep
        r["t"] = i
        out.append(r)
    return out


def copy_verbatim(src: Path, dst: Path) -> int:
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return len(rows)


def main():
    n_tr = copy_verbatim(ROOT / "data" / "tool_sft_v3" / "train.jsonl", OUT / "train.jsonl")
    n_va = copy_verbatim(ROOT / "data" / "tool_sft_v3" / "val.jsonl", OUT / "val.jsonl")
    print("copied train/val:", n_tr, n_va)
    train_spawn = []
    for seed, delay in ((7, 5), (8, 5), (9, 3), (10, 0)):
        rows = spawn_rows(seed, 800, delay, EP_BASE + seed)
        print(f"spawn train seed={seed} delay={delay}: {len(rows)} rows, "
              f"waits={sum(r['wait'] for r in rows)}")
        train_spawn += rows
    held = []
    for seed in (11, 12):
        rows = spawn_rows(seed, 800, 5, EP_BASE + seed)
        print(f"spawn heldout seed={seed}: {len(rows)} rows, waits={sum(r['wait'] for r in rows)}")
        held += rows
    with (OUT / "train.jsonl").open("a", encoding="utf-8") as fh:
        for r in train_spawn:
            fh.write(json.dumps(r) + "\n")
    with (OUT / "heldout.jsonl").open("w", encoding="utf-8") as fh:
        for r in held:
            fh.write(json.dumps(r) + "\n")
    # v3: v2 train plus the traj corpus (learned-tools rows only, episodes
    # remapped to fresh ints) -- the production head's likely extra data.
    out3 = ROOT / "data" / "tool_sft_spawnwait_v3"
    out3.mkdir(parents=True, exist_ok=True)
    (out3 / "val.jsonl").write_bytes((OUT / "val.jsonl").read_bytes())
    (out3 / "heldout.jsonl").write_bytes((OUT / "heldout.jsonl").read_bytes())
    traj = [json.loads(l) for l in
            (ROOT / "data" / "tool_sft_v3" / "traj_train.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    epmap = {}
    kept = 0
    with (OUT / "train.jsonl").open(encoding="utf-8") as fin, \
            (out3 / "train.jsonl").open("w", encoding="utf-8") as fout:
        for line in fin:
            fout.write(line)
        for r in traj:
            if r.get("tool") not in LEARNED_TOOLS:
                continue
            if r.get("ep") not in epmap:
                epmap[r.get("ep")] = 500000 + len(epmap)
            nr = dict(r)
            nr["ep"] = epmap[r.get("ep")]
            nr["ok"] = True
            nr["gains"] = {}
            nr["margin"] = 1.0
            nr["trivial"] = False
            nr["teacher"] = r.get("tool")
            nr["y"] = LEARNED_TOOLS.index(r["tool"])
            fout.write(json.dumps(nr) + "\n")
            kept += 1
    print(f"v3 train: v2 + traj kept {kept} of {len(traj)}")
    # v4: v3 train plus traj_mapped (label-mapped twin of traj; learned
    # tools only, episodes remapped above the traj offset).
    out4 = ROOT / "data" / "tool_sft_spawnwait_v4"
    out4.mkdir(parents=True, exist_ok=True)
    (out4 / "val.jsonl").write_bytes((OUT / "val.jsonl").read_bytes())
    (out4 / "heldout.jsonl").write_bytes((OUT / "heldout.jsonl").read_bytes())
    mapped = [json.loads(l) for l in
              (ROOT / "data" / "tool_sft_v3" / "traj_mapped_train.jsonl")
              .read_text(encoding="utf-8").splitlines() if l.strip()]
    epmap4 = {}
    kept4 = 0
    with (out3 / "train.jsonl").open(encoding="utf-8") as fin, \
            (out4 / "train.jsonl").open("w", encoding="utf-8") as fout:
        for line in fin:
            fout.write(line)
        for r in mapped:
            if r.get("tool") not in LEARNED_TOOLS:
                continue
            if r.get("ep") not in epmap4:
                epmap4[r.get("ep")] = 600000 + len(epmap4)
            nr = dict(r)
            nr["ep"] = epmap4[r.get("ep")]
            nr["ok"] = True
            nr["gains"] = {}
            nr["margin"] = 1.0
            nr["trivial"] = False
            nr["teacher"] = r.get("tool")
            nr["y"] = LEARNED_TOOLS.index(r["tool"])
            fout.write(json.dumps(nr) + "\n")
            kept4 += 1
    print(f"v4 train: v3 + traj_mapped kept {kept4} of {len(mapped)}")
    # v6: v4 train plus the traj val folds (learned-tools rows only; the
    # tool_sft val file stays held out for the agreement bar).
    out6 = ROOT / "data" / "tool_sft_spawnwait_v6"
    out6.mkdir(parents=True, exist_ok=True)
    (out6 / "val.jsonl").write_bytes((OUT / "val.jsonl").read_bytes())
    (out6 / "heldout.jsonl").write_bytes((OUT / "heldout.jsonl").read_bytes())

    def _append_traj(src_name, offset, fout):
        rows = [json.loads(l) for l in
                (ROOT / "data" / "tool_sft_v3" / src_name)
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        epmap_local = {}
        kept_local = 0
        for r in rows:
            if r.get("tool") not in LEARNED_TOOLS:
                continue
            if r.get("ep") not in epmap_local:
                epmap_local[r.get("ep")] = offset + len(epmap_local)
            nr = dict(r)
            nr["ep"] = epmap_local[r.get("ep")]
            nr["ok"] = True
            nr["gains"] = {}
            nr["margin"] = 1.0
            nr["trivial"] = False
            nr["teacher"] = r.get("tool")
            nr["y"] = LEARNED_TOOLS.index(r["tool"])
            fout.write(json.dumps(nr) + "\n")
            kept_local += 1
        return kept_local

    with (out4 / "train.jsonl").open(encoding="utf-8") as fin, \
            (out6 / "train.jsonl").open("w", encoding="utf-8") as fout:
        for line in fin:
            fout.write(line)
        k1 = _append_traj("traj_val.jsonl", 700000, fout)
        k2 = _append_traj("traj_mapped_val.jsonl", 800000, fout)
    print(f"v6 train: v4 + traj_val kept {k1}, traj_mapped_val kept {k2}")
    # v5: final-fit variant -- v4 train plus the val rows (tests whether the
    # shipped artifact's val agreement comes from training on the folds it
    # is measured on; heldout spawn seeds stay out either way).
    out5 = ROOT / "data" / "tool_sft_spawnwait_v5"
    out5.mkdir(parents=True, exist_ok=True)
    (out5 / "val.jsonl").write_bytes((OUT / "val.jsonl").read_bytes())
    (out5 / "heldout.jsonl").write_bytes((OUT / "heldout.jsonl").read_bytes())
    with (out4 / "train.jsonl").open(encoding="utf-8") as fin, \
            (out5 / "train.jsonl").open("w", encoding="utf-8") as fout:
        for line in fin:
            fout.write(line)
        fout.write((OUT / "val.jsonl").read_text(encoding="utf-8"))
    print("v5 train: v4 + val rows appended")
    snap = sum(1 for r in train_spawn if r["tool"] == "state.snapshot")
    print(f"train total {n_tr + len(train_spawn)} (spawn {len(train_spawn)}, "
          f"snapshot-labelled {snap})")


if __name__ == "__main__":
    main()
