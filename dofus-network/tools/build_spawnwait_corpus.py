"""Build data/tool_sft_spawnwait_v1: existing tool_sft_v3 rows expanded to
266-wide with episode history reconstructed, plus spawn-delay sim rows
(teacher labels, real tracker history). Held-out spawn seeds go to
heldout.jsonl (never trained on)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.features import LEARNED_TOOLS, _err_slot, history_tokens
from agent.observe import flatten, map_id_of
from agent.planner import QuestPlanner
from agent.features import objective_features_history
from sim import run as sim_run

ROOT = Path("/home/sao/Documents/dofus-emu/dofus-network")
OUT = ROOT / "data" / "tool_sft_spawnwait_v1"


def reconstruct(src: Path, dst: Path) -> int:
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_ep = defaultdict(list)
    for i, r in enumerate(rows):
        by_ep[r.get("ep")].append(i)
    out = [None] * len(rows)
    for ep, idxs in by_ep.items():
        idxs.sort(key=lambda i: rows[i].get("t") or 0)
        hist = []
        for i in idxs:
            r = rows[i]
            x = list(r["x"]) + history_tokens(hist[-8:])
            assert len(x) == 266, len(x)
            nr = dict(r)
            nr["x"] = x
            out[i] = nr
            hist.append({"tool": r.get("tool", ""), "ok": bool(r.get("ok")),
                         "err": _err_slot(r.get("note"))})
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    return len(out)


class CapturingPolicy(QuestPlanner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rows = []

    def plan_objective(self, quest, step_idx, obj, obs):
        obj2 = obj
        if isinstance(obj, dict) and not obj.get("map_id"):
            obj2 = dict(obj, map_id=map_id_of(obs))
        calls = QuestPlanner.plan_objective(self, quest, step_idx, obj2, obs)
        if calls:
            label = calls[0].get("tool", "")
            if label in LEARNED_TOOLS:
                state = flatten(obs if isinstance(obs, dict) else {})
                try:
                    level = int(state.get("level") or self.level_hint or 60)
                except (TypeError, ValueError):
                    level = 60
                vec = objective_features_history(
                    obj2 or {}, level, step_idx, state, {}, self.tracker.records())
                is_wait = label == "state.snapshot" and any(
                    "waiting for a group" in str(c.get("why", "")) for c in calls)
                self.rows.append({
                    "x": [float(v) for v in vec],
                    "y": LEARNED_TOOLS.index(label),
                    "teacher": label,
                    "tool": label,
                    "margin": 1.0,
                    "trivial": False,
                    "gains": {},
                    "ok": True,
                    "note": "",
                    "wait": bool(is_wait),
                    "teacher_tools": [c.get("tool", "") for c in calls],
                    "t": len(self.rows),
                })
        return calls


def spawn_rows(seed, steps, delay, ep):
    policy = CapturingPolicy(level_hint=60, ordering="step")
    policy._client_quests |= set(policy._curriculum(60))
    sim_run.run(policy, 60, steps, seed, spawn_delay=delay)
    for r in policy.rows:
        r["ep"] = ep
    return policy.rows


def main():
    n_tr = reconstruct(ROOT / "data" / "tool_sft_v3" / "train.jsonl", OUT / "train.jsonl")
    n_va = reconstruct(ROOT / "data" / "tool_sft_v3" / "val.jsonl", OUT / "val.jsonl")
    print("reconstructed train/val:", n_tr, n_va)
    train_spawn = []
    for seed, delay in ((7, 5), (8, 5), (9, 3), (10, 0)):
        rows = spawn_rows(seed, 800, delay, f"spawn{seed}")
        print(f"spawn train seed={seed} delay={delay}: {len(rows)} rows, "
              f"waits={sum(r['wait'] for r in rows)}")
        train_spawn += rows
    held = []
    for seed in (11, 12):
        rows = spawn_rows(seed, 800, 5, f"spawn{seed}")
        print(f"spawn heldout seed={seed}: {len(rows)} rows, waits={sum(r['wait'] for r in rows)}")
        held += rows
    with (OUT / "train.jsonl").open("a", encoding="utf-8") as fh:
        for r in train_spawn:
            fh.write(json.dumps(r) + "\n")
    with (OUT / "heldout.jsonl").open("w", encoding="utf-8") as fh:
        for r in held:
            fh.write(json.dumps(r) + "\n")
    waits = sum(r["wait"] for r in train_spawn)
    print(f"train total {n_tr + len(train_spawn)} (spawn {len(train_spawn)}, waits {waits}); "
          f"snapshot share train={(sum(1 for r in train_spawn if r['tool']=='state.snapshot') + 0) / max(1,len(train_spawn)):.3f} of spawn rows")


if __name__ == "__main__":
    main()
