# DofusFarm full training session (Kaggle)

One GPU kernel, three tracks, trained from the shipped corpora plus
the live-verified dataset_v2 fight turns. Rules in code are only
retired after a track clears its gate (see manifest.json).

## Tracks

| Track | Trainer | Data | Output | Gate |
|---|---|---|---|---|
| A tool policy | `ai.train_tool_policy --sweep` | `tool_sft_v3/` | `tool_policy.onnx/.json`, `tool_policy_report.json` | val agreement >= 0.9140 + sim parity |
| B encoder | `ai.encoder_policy train` | `core_sft_v4/` (+tokenizer) | `encoder_policy/` | val metrics + live spot-check |
| C fight value | `tools.train_fight_value` | `dataset_v2/fight_turns.jsonl` | `fight_value.onnx/.json`, `fight_value_scores.jsonl` | OOF fight_acc in sidecar |

Dataset rows (jsonl): 47323. Full hashes in `dataset/manifest.json`.

## Run

```bash
python3 tools/build_full_training.py            # refresh dataset + entry
DOFUS_SMOKE=1 python3 kaggle/full_training/kaggle_entry.py   # local CPU smoke
kaggle datasets create -p kaggle/full_training/dataset       # once
kaggle kernels push -p kaggle/full_training
kaggle kernels status tajdinenizar/dofusfarm-full-training
kaggle kernels output tajdinenizar/dofusfarm-full-training -p out/
```

## Install (only after gates pass)

Copy `out/tool_policy.{onnx,json}` -> `models/`, `out/fight_value.{onnx,json}`
-> `models/`, encoder dir -> `models/encoder_policy/`, then run the repo
regression gate (`cd dofus-network && python3 agent/regression.py`) and a
live spot-check before deleting the rule each model replaces.
