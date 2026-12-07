#!/usr/bin/env python3
"""Build the single-file Kaggle entry point.

Kaggle script kernels upload only `code_file`, so sibling ttt_head.py and
ttt_variants.py files are never available at /kaggle/src. This bundles the
byte-identical mirrors and the trainer into one file and registers each module
under the name train.py imports. Re-run whenever a source changes; the
regression gate verifies that the generated file is current.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KDIR = ROOT / "kaggle" / "map_attention"
FUTURE = "from __future__ import annotations\n"
MARKER = '\nif __name__ == "__main__":\n    raise SystemExit(main())\n'

SHIM = '''

# --- injected by tools/build_kaggle_entry.py -------------------------------
import sys as _sys, types as _types
_ttt_module = _types.ModuleType("ttt_head")
_ttt_module.TTTHead = TTTHead
_ttt_module.from_artifact = from_artifact
_ttt_module.sigmoid = sigmoid
_ttt_module.DEFAULT_LR = DEFAULT_LR
_ttt_module.DEFAULT_STEP_CAP = DEFAULT_STEP_CAP
_ttt_module.DEFAULT_DRIFT_CAP = DEFAULT_DRIFT_CAP
_ttt_module.DEFAULT_WINDOW = DEFAULT_WINDOW
_ttt_module.DEFAULT_PATIENCE = DEFAULT_PATIENCE
_sys.modules["ttt_head"] = _ttt_module
# ---------------------------------------------------------------------------

'''


def build() -> str:
    head = (KDIR / "ttt_head.py").read_text(encoding="utf-8").replace(FUTURE, "")
    variants = (KDIR / "ttt_variants.py").read_text(encoding="utf-8").replace(FUTURE, "")
    variants = variants.replace("from agent.ttt_head import",
                                "from ttt_head import")
    train = (KDIR / "train.py").read_text(encoding="utf-8").replace(FUTURE, "")
    if not train.endswith(MARKER):
        raise SystemExit("train.py main block no longer matches the generator")
    train = train[: -len(MARKER)]
    variant_shim = '''

# --- injected: ttt_variants -------------------------------------------------
_var_module = _types.ModuleType("ttt_variants")
_var_module.SurpriseHead = SurpriseHead
_var_module.MesaHead = MesaHead
_sys.modules["ttt_variants"] = _var_module
# ---------------------------------------------------------------------------

'''
    return (FUTURE + head + "\n\n" + SHIM + variants + variant_shim
            + train + MARKER)


if __name__ == "__main__":
    out = build()
    (KDIR / "kaggle_entry.py").write_text(out, encoding="utf-8")
    print(f"wrote {KDIR / 'kaggle_entry.py'} ({len(out)} bytes)")
