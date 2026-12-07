"""DofusFarm dataset fixer: LFM3-1.7B (GGUF Q4) grounded row generation.

The training kernel proved the bottleneck is data, not capacity: every
tool-policy capacity lands at the same gain capture (~0.982) while rare
classes sit at recall 0.000. This kernel fixes the corpus an LLM *can*
fix -- core_sft_v4 (natural-language goals) -- under strict grounding:

  * Args are sampled by CODE from values actually observed in train rows.
    The model never invents ids, names or numbers; it only phrases goals.
  * Every emitted row passes programmatic validation (tool known, arg keys
    a subset of the tool's observed schema, *_id values inside the observed
    vocabulary, goal not a normalized duplicate of any train/val goal).
  * Val goals are loaded only as a blocklist (leakage guard); generation
    targets the train split exclusively.

Jobs:
  J1a paraphrase -- rewrite existing train goals (same tool/args/lang),
                    for phrasing diversity (frames_seen_once problem).
  J1b synthesis  -- new goals for rare tools, args sampled/mutated from
                    real rows of that tool.

Explicit non-goals: tool_sft_v3 feature rows (need fork simulation),
fight turns (need sim/live play), quest-gating truth (server-side).

Runtime: pip-installs llama-cpp-python (attempts a CUDA build for T4
offload, falls back to the CPU wheel), downloads
LiquidAI/LFM3-1.7B-GGUF Q4_K_M from Hugging Face, generates with the
model card's recommended sampling (temp 0.1, top_k 50, repeat 1.1).
Outputs are appended and flushed row-by-row under /kaggle/working, so a
time budget cut loses nothing already accepted.

Env knobs: FIXER_TIME_BUDGET_MIN (default 100), FIXER_SEED (default 7),
DOFUS_DATA_DIR (local override for the input dataset root).
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HF_REPO = "LiquidAI/LFM3-1.7B-GGUF"
HF_FILE_GLOB = "*Q4_K_M*.gguf"
LANGS = ["en", "fr", "de", "es"]
RARE_TOOLS = ["quest.list", "inv.list", "state.snapshot", "knowledge.search",
              "fight.pass", "safe.stop", "hdv.scan", "hdv.list", "chat.say",
              "farm.stop", "knowledge.remember", "knowledge.forget",
              "fight.state", "fight.plan", "fight.estimate", "nav.follow"]
OUT_NAME = "fixed_core_sft_v4_train.jsonl"


def find_data() -> Path:
    env = os.environ.get("DOFUS_DATA_DIR")
    if env:
        return Path(env)
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        for root, dirs, _f in os.walk(kaggle_in, followlinks=True):
            if "core_sft_v4" in dirs:
                return Path(root)
    here = Path(__file__).resolve().parent
    for cand in (here / "dataset", here.parent.parent / "data"):
        if (cand / "core_sft_v4").is_dir():
            return cand
    raise SystemExit(f"core_sft_v4 not found (searched {kaggle_in}, {here})")


def read_rows(path: Path):
    rows = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def norm_goal(goal: str) -> str:
    return re.sub(r"\s+", " ", goal.strip().lower())


class Corpus:
    def __init__(self, sft_dir: Path):
        self.train = read_rows(sft_dir / "train.jsonl")
        self.val_goals = {norm_goal(r.get("goal", "")) for r in read_rows(sft_dir / "val.jsonl")}
        self.train_goals = {norm_goal(r.get("goal", "")) for r in self.train}
        self.by_tool = defaultdict(list)
        for r in self.train:
            self.by_tool[r.get("tool", "")].append(r)
        # Observed arg schema per tool: keys, frequent keys, value vocabularies.
        self.schema = {}
        for tool, rows in self.by_tool.items():
            key_counts = Counter()
            vocab = defaultdict(set)
            types = defaultdict(set)
            for r in rows:
                for k, v in (r.get("args") or {}).items():
                    key_counts[k] += 1
                    types[k].add(type(v).__name__)
                    if isinstance(v, (str, int)) and len(str(v)) <= 40:
                        vocab[k].add(v)
            self.schema[tool] = {
                "keys": set(key_counts),
                "required": {k for k, c in key_counts.items() if c >= 0.8 * len(rows)},
                "vocab": {k: sorted(v, key=lambda x: str(x)) for k, v in vocab.items() if len(v) <= 4000},
                "types": {k: sorted(v) for k, v in types.items()},
                "examples": rows[:3],
            }


def validate(corpus: Corpus, tool, args, goal, lang, seen_goals):
    """(ok, reason). Code-side grounding: nothing the model invented passes."""
    if tool not in corpus.schema:
        return False, "unknown_tool"
    if not isinstance(args, dict) or not isinstance(goal, str):
        return False, "bad_types"
    goal = goal.strip()
    if not (4 <= len(goal) <= 240):
        return False, "goal_length"
    if lang not in LANGS + ["auto"]:
        return False, "bad_lang"
    sch = corpus.schema[tool]
    if not sch["required"] <= set(args):
        return False, "missing_required_args"
    if not set(args) <= sch["keys"]:
        return False, "unknown_arg_keys"
    for k, v in args.items():
        if type(v).__name__ not in sch["types"].get(k, []):
            return False, f"arg_type:{k}"
        allowed = sch["vocab"].get(k)
        if allowed is not None and isinstance(v, (str, int)) and v not in allowed:
            return False, f"invented_value:{k}"
    ng = norm_goal(goal)
    if ng in seen_goals:
        return False, "duplicate_goal"
    if ng in corpus.val_goals:
        return False, "val_leakage"
    return True, "ok"


def extract_json(text: str):
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def signature(corpus: Corpus, tool: str) -> str:
    sch = corpus.schema[tool]
    parts = []
    for k in sorted(sch["keys"]):
        parts.append(f"{k}*" if k in sch["required"] else k)
    return f"{tool}({', '.join(parts)})"


class Fixer:
    def __init__(self, corpus: Corpus, out_path: Path, deadline: float, rng: random.Random):
        self.corpus = corpus
        self.out = out_path.open("a", encoding="utf-8")
        self.deadline = deadline
        self.rng = rng
        self.seen = set(corpus.train_goals)
        self.stats = Counter()
        self.llm = None

    def time_left(self) -> bool:
        return time.time() < self.deadline

    def emit(self, tool, args, goal, lang, job):
        ok, reason = validate(self.corpus, tool, args, goal, lang, self.seen)
        self.stats[f"{job}:{'accepted' if ok else 'rejected:' + reason}"] += 1
        if not ok:
            return False
        self.seen.add(norm_goal(goal))
        row = {"goal": goal.strip(), "tool": tool, "args": args, "lang": lang,
               "id": f"fixer-{job}-{self.stats[f'{job}:accepted']}"}
        self.out.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.out.flush()
        return True

    def paraphrase_job(self, frac=0.25, max_rows=2500):
        rows = [r for r in self.corpus.train if r.get("goal") and r.get("tool") in self.corpus.schema]
        self.rng.shuffle(rows)
        target = min(max_rows, int(len(rows) * frac))
        done = 0
        for r in rows:
            if done >= target or not self.time_left():
                break
            lang = r.get("lang") if r.get("lang") in LANGS else self.rng.choice(LANGS)
            prompt = (
                f"Rewrite this game command in language '{lang}', keeping the same intent. "
                f"Reply with JSON only: {{\"goal\": \"<rewritten command>\"}}\n"
                f"Original: {r['goal']}"
            )
            got = self._chat(prompt)
            data = extract_json(got or "")
            if not data or not isinstance(data.get("goal"), str):
                self.stats["paraphrase:rejected:unparseable"] += 1
                continue
            new_goal = data["goal"].strip()
            if not (0.35 <= len(new_goal) / max(1, len(r["goal"])) <= 2.5):
                self.stats["paraphrase:rejected:length_ratio"] += 1
                continue
            if self.emit(r["tool"], dict(r.get("args") or {}), new_goal, lang, "paraphrase"):
                done += 1
        return done

    def synthesis_job(self, per_tool=250):
        done_total = 0
        for tool in RARE_TOOLS:
            sch = self.corpus.schema.get(tool)
            if not sch or not sch["examples"]:
                continue
            examples = sch["examples"]
            ex_text = "\n".join(
                f"- goal: {e.get('goal')} | args: {json.dumps(e.get('args') or {}, ensure_ascii=False)}"
                for e in examples)
            done = 0
            tries = 0
            while done < per_tool and tries < per_tool * 3 and self.time_left():
                tries += 1
                base = dict(self.rng.choice(self.corpus.by_tool[tool]).get("args") or {})
                # Mutate scalar vocab args with other observed values (code-side).
                for k, v in list(base.items()):
                    allowed = sch["vocab"].get(k)
                    if allowed and isinstance(v, (str, int)) and self.rng.random() < 0.35:
                        base[k] = self.rng.choice(allowed)
                lang = self.rng.choice(LANGS)
                prompt = (
                    f"You write training examples for a game agent tool.\n"
                    f"Tool signature: {signature(self.corpus, tool)}\n"
                    f"Existing examples:\n{ex_text}\n"
                    f"Write ONE new player command in language '{lang}' that calls this tool "
                    f"with exactly these arguments: {json.dumps(base, ensure_ascii=False)}\n"
                    f"Reply with JSON only: {{\"goal\": \"<the command>\"}}"
                )
                got = self._chat(prompt)
                data = extract_json(got or "")
                if not data or not isinstance(data.get("goal"), str):
                    self.stats["synthesis:rejected:unparseable"] += 1
                    continue
                if self.emit(tool, base, data["goal"], lang, "synthesis"):
                    done += 1
                    done_total += 1
            print(f"synthesis {tool}: {done} rows ({tries} tries)", flush=True)
        return done_total

    def _chat(self, prompt: str):
        if self.llm is None:
            return None
        try:
            out = self.llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=160, temperature=0.1, top_k=50, repeat_penalty=1.1)
            return out["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            print(f"llm error: {exc}", flush=True)
            return None


def _find_vendored():
    """Model + wheel vendored as a Kaggle dataset (offline-first)."""
    gguf = None
    wheels = []
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        for root, _dirs, files in os.walk(kaggle_in, followlinks=True):
            for name in files:
                if name.endswith(".gguf") and "Q4_K_M" in name:
                    gguf = Path(root) / name
                elif name.endswith(".whl"):
                    wheels.append(Path(root) / name)
    return gguf, sorted(wheels)


def load_llm():
    """Load LFM3 Q4_K_M with llama.cpp. Vendored GGUF + wheel from the
    attached dataset first (offline, internet=false kernel); HF download
    and pip-from-index remain as fallbacks when a network is available."""
    gguf_path, wheels = _find_vendored()
    gpu_layers = 0
    mode = "cpu"
    try:
        import llama_cpp  # noqa: F401
        mode = "preinstalled"
        gpu_layers = 99
    except ImportError:
        installed = False
        for wheel in wheels:
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "--quiet",
                     "--no-deps", str(wheel)], timeout=900)
                import llama_cpp  # noqa: F401
                gpu_layers = 99
                mode = f"vendored-wheel:{wheel.name}"
                installed = True
                break
            except Exception as exc:  # noqa: BLE001
                print(f"vendored wheel {wheel.name} failed: {exc}", flush=True)
        if not installed:
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "--quiet",
                     "--extra-index-url",
                     "https://abetlen.github.io/llama-cpp-python/whl/cu121",
                     "llama-cpp-python"], timeout=900)
                import llama_cpp  # noqa: F401
                gpu_layers = 99
                mode = "cuda-wheel-index"
            except Exception as exc:  # noqa: BLE001
                print(f"index install failed ({exc}); default pip", flush=True)
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "--quiet",
                     "llama-cpp-python"], timeout=900)
                gpu_layers = 0
                mode = "cpu-wheel"
    from llama_cpp import Llama
    if gguf_path is None:
        from huggingface_hub import snapshot_download
        local = snapshot_download(HF_REPO, allow_patterns=[HF_FILE_GLOB])
        ggufs = sorted(Path(local).glob("*.gguf"))
        if not ggufs:
            raise SystemExit(f"no GGUF found (vendored none, HF dir {local} empty)")
        gguf_path = ggufs[0]
    threads = max(1, (os.cpu_count() or 4) - 1)
    try:
        llm = Llama(model_path=str(gguf_path), n_ctx=2048, n_threads=threads,
                    n_gpu_layers=gpu_layers, verbose=False)
    except Exception as exc:  # noqa: BLE001
        print(f"load with gpu_layers={gpu_layers} failed ({exc}); retrying CPU", flush=True)
        gpu_layers = 0
        mode += "+cpu-load-fallback"
        llm = Llama(model_path=str(gguf_path), n_ctx=2048, n_threads=threads,
                    n_gpu_layers=0, verbose=False)
    print(f"llm loaded: {gguf_path.name} mode={mode} gpu_layers={gpu_layers}", flush=True)
    return llm, mode


def main() -> int:
    budget_min = float(os.environ.get("FIXER_TIME_BUDGET_MIN", "100"))
    seed = int(os.environ.get("FIXER_SEED", "7"))
    rng = random.Random(seed)
    data = find_data()
    sft_dir = data / "core_sft_v4"
    corpus = Corpus(sft_dir)
    print(f"corpus: train={len(corpus.train)} val_goals={len(corpus.val_goals)} "
          f"tools={len(corpus.schema)}", flush=True)
    out_dir = Path(os.environ.get("DOFUS_OUT_DIR", "/kaggle/working" if Path("/kaggle/working").is_dir() else Path(__file__).resolve().parent / "out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUT_NAME
    llm, mode = load_llm()
    fixer = Fixer(corpus, out_path, time.time() + budget_min * 60, rng)
    fixer.llm = llm
    t0 = time.time()
    try:
        n_para = fixer.paraphrase_job()
    except Exception as exc:  # noqa: BLE001
        print(f"paraphrase job crashed: {exc}", flush=True)
        n_para = 0
    try:
        n_syn = fixer.synthesis_job()
    except Exception as exc:  # noqa: BLE001
        print(f"synthesis job crashed: {exc}", flush=True)
        n_syn = 0
    report = {"data": str(data), "out": str(out_path), "llm_mode": mode,
              "elapsed_seconds": round(time.time() - t0, 1),
              "paraphrase_accepted": n_para, "synthesis_accepted": n_syn,
              "stats": dict(sorted(fixer.stats.items()))}
    (out_dir / "fixer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
