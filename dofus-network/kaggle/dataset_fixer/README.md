# DofusFarm dataset fixer — LFM3-1.7B GGUF Q4 inside Kaggle

Purpose: fix the **data** gaps the training kernel exposed, without training
any head. The tool-policy sweep showed every capacity plateauing at the same
gain capture (~0.982) with rare classes at recall 0.000 — the corpus, not the
model size, is the ceiling. This kernel uses a small local LLM
(`LiquidAI/LFM3-1.7B-GGUF`, Q4_K_M ≈ 1.05 GB, llama.cpp ≥ b11960) as a
*grounded row writer* for the one corpus that is natural language:
`core_sft_v4` (goal + tool + args). Account `tajdinenizar` (private).

## Why an LLM fits here — and where it doesn't

| Gap | Fixable by LFM3? |
|---|---|
| Rare tools in `core_sft_v4` (inv.list 201 rows, farm.stop 135, fight.pass 132, state.snapshot 158…) | **Yes** — synthesis job: code samples real args, LLM phrases the goal, validator gates |
| Phrasing diversity (`frames_seen_once` 4415/4835 in v4 stats) | **Yes** — paraphrase job rewrites goals only; args copied by code |
| `tool_sft_v3` feature rows (42 floats + fork gains) | **No** — those need fork simulation, not text generation |
| Fight turns (31 fights, 1 class, no weapons) | **No** — numeric labels must come from sim/live play |
| Quest gating / counterfactual dialogs as *truth* | **No** — server-side; static graph rows only as drafts |

Grounding rules (enforced in code, not by prompt trust): args are sampled by
the kernel from per-tool observed vocabularies; any `_id`/scalar value outside
the observed set is rejected (`invented_value`); goals duplicate of train or
**val** are rejected (`duplicate_goal` / `val_leakage`); arg keys must stay
within the tool's observed schema. Expect a meaningful reject rate from a
1.7B Q4 model — that's the validator doing its job; `fixer_report.json`
records yield per reason.

## Kaggle installation (what the kernel does at runtime)

1. `machine_shape: NvidiaTeslaT4`, `enable_internet: false`, model+wheel
   vendored as the `dofusfarm-lfm3-q4` dataset — the exact profile of the
   known-good kernels on this account (internet-on kernels sit in QUEUED;
   see failures Addenda 78-79).
2. Installs `llama-cpp-python` from the vendored wheel in the attached
   dataset (CUDA-bundled build); GPU load falls back to CPU on any failure.
   (Source builds fail on Kaggle — no local nvcc — hence the vendored wheel.)
3. Loads the vendored `LFM3-1.7B-Q4_K_M.gguf`; sampling per model card:
   temp 0.1, top_k 50, repeat penalty 1.1.
4. Loads `core_sft_v4` from the attached training dataset
   (`tajdinenizar/dofusfarm-full-training-data`), runs paraphrase + synthesis
   jobs under a wall-clock budget (`FIXER_TIME_BUDGET_MIN`, default 100),
   appending every accepted row immediately to
   `/kaggle/working/fixed_core_sft_v4_train.jsonl`.
5. Writes `fixer_report.json` (mode, elapsed, per-job accepted/rejected stats).

## Run / pull

```bash
kaggle kernels push -p kaggle/dataset_fixer
kaggle kernels status tajdinenizar/dofusfarm-dataset-fixer-lfm3-gguf
kaggle kernels output tajdinenizar/dofusfarm-dataset-fixer-lfm3-gguf -p out/
# out/fixed_core_sft_v4_train.jsonl  -> append to core_sft_v4 TRAIN split only
# out/fixer_report.json              -> yield + reject reasons
```

Merge rule: generated rows only ever join the **train** split, after a local
re-validation pass (`tools/build_core_sft.py` decontamination rules: no
val-frame leakage, no identical goals). Val/gold stay untouched.

## Local smoke (no model download)

```bash
python3 -c "import ast; ast.parse(open('kaggle/dataset_fixer/kernel_entry.py').read())"
DOFUS_DATA_DIR=../data python3 - <<'PY'   # validator/resolver via stub LLM
...
PY
```
