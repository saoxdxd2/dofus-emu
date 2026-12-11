"""Load encounter actor params and their saved config with one default contract.

Save side, too: `save_params_config` is the one place that stamps the
contract keys (`moves` in the config dict, `dest_cell` top-level and in the
config dict) onto a payload. `train` still owns its own checkpoint dict
today; the dest wiring there is the deferred follow-up, and this helper is
the shape it converges on.

Dest-cell contract: the flag is param-tree presence. A params dict carrying
a `dest` head (alias `dest_cell`) *is* a dest checkpoint; `dest_cell` in the
payload is the declared copy of that fact, checked against it on load. A
declared-but-absent head is a broken contract and refused; an undeclared
head still counts (old writers never declared anything).
`config_from_payload` folds the same fact into `Config.dest_cell`, so a
loaded dest checkpoint serves with the dest mask/logits live instead of
silently reverting to the legacy (flag-off) decode.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from combat.encounter.backend import XP, tree_map

from combat.encounter.env import Config

# Mirrors `model.DEST_CELLS` / `grid_arenas.NB_CELLS`, kept local the way
# `class_registry` mirrors the layout arithmetic: this module stays
# importable without the model stack.
DEST_CELLS = 560
DEST_PARAM_KEYS = ("dest", "dest_cell")


def dest_param_key(params: Dict[str, Any]) -> Optional[str]:
    """The params key carrying the dest head, or None when the flag is off."""
    if not isinstance(params, dict):
        return None
    for key in DEST_PARAM_KEYS:
        if key in params:
            return key
    return None


def has_dest_head(params: Dict[str, Any]) -> bool:
    return dest_param_key(params) is not None


def validate_dest_params(params: Dict[str, Any]) -> bool:
    """True iff `params` carries a well-shaped dest head; raise otherwise.

    Shape mirrors the head check `train._check_init_geometry` applies to the
    spell head: a `(W, b)` pair, `W` `[hidden, 560]` (hidden read off `enc1`
    when present), `b` `[560]`. No dest entry is a valid legacy checkpoint.
    """
    key = dest_param_key(params)
    if key is None:
        return False
    head = params[key]
    try:
        w, b = head
        w_shape = tuple(np.asarray(w).shape)
        b_shape = tuple(np.asarray(b).shape)
    except Exception as exc:  # noqa: BLE001 - malformed head, say so plainly
        raise ValueError(
            f"dest-cell head {key!r} is not a (W, b) pair: {head!r}") from exc
    hidden = None
    enc1 = params.get("enc1") if isinstance(params, dict) else None
    if enc1 is not None:
        try:
            hidden = int(np.asarray(enc1[0]).shape[1])
        except Exception:  # noqa: BLE001 - width read is best-effort here
            hidden = None
    want_w = (hidden, DEST_CELLS) if hidden is not None else None
    if len(w_shape) != 2 or w_shape[1] != DEST_CELLS \
            or (want_w is not None and w_shape != want_w) \
            or b_shape != (DEST_CELLS,):
        raise ValueError(
            f"dest-cell head shape {(w_shape, b_shape)} does not match "
            f"({want_w if want_w is not None else '(hidden, %d)' % DEST_CELLS}, "
            f"{(DEST_CELLS,)}) (hidden, cells)")
    return True


def dest_cell_from_payload(payload: Dict[str, Any]) -> bool:
    """Whether a checkpoint payload is a dest-cell checkpoint.

    Param-tree presence wins (the flag *is* the params); the declared
    top-level / config copies count when the params are unavailable.
    """
    if has_dest_head(payload.get("params") or {}):
        return True
    saved = payload.get("config") or {}
    return bool(payload.get("dest_cell", False)) \
        or bool(saved.get("dest_cell", False))


def config_from_payload(payload: Dict[str, Any]) -> Config:
    saved = payload.get("config") or {}
    return Config(
        allies=int(saved.get("allies", 1)),
        enemies=int(saved.get("enemies", 4)),
        spells=int(saved.get("spells", 4)),
        max_rounds=int(saved.get("max_rounds", 24)),
        max_dist=int(saved.get("max_dist", 12)),
        casts_per_turn=int(saved.get("casts_per_turn", 4)),
        # `moves` was saved in every cfg.__dict__ and dropped here until now,
        # so a 5-move checkpoint silently served as the legacy 3-move fight.
        # `n_moves` is accepted as the same key's other spelling.
        moves=int(saved.get("moves", saved.get("n_moves", 3))),
        # Dice mode is part of the trained fight's contract: shipped
        # sequential+stochastic checkpoints save both keys (cfg.__dict__ in
        # train.checkpoint), and dropping them here silently reverted
        # eval/live play to legacy EV team-steps. Old checkpoints without
        # the keys keep the pre-flag behaviour (False).
        sequential_casts=bool(saved.get("sequential_casts", False)),
        stochastic_damage=bool(saved.get("stochastic_damage", False)),
        # Param-tree presence is the flag (see module docstring): a dest
        # checkpoint reconstructed without this served every consumer
        # (live_policy/es/preflight/labels/plan_benchmark) with dest off.
        # Legacy payloads have no head and no declaration -> False.
        dest_cell=dest_cell_from_payload(payload),
    )


def _declared_dest(payload: Dict[str, Any]) -> bool:
    saved = payload.get("config") or {}
    return bool(payload.get("dest_cell", False)) \
        or bool(saved.get("dest_cell", False))


def params_payload(params: Dict[str, Any], cfg: Config,
                   dest_cell: Optional[bool] = None,
                   **extra: Any) -> Dict[str, Any]:
    """A checkpoint payload stamping the config contract onto `params`.

    `dest_cell` defaults to param-tree presence; an explicit value that
    disagrees with the params is refused rather than written down wrong.
    `moves` rides the config dict (from `cfg`); extra top-level geometry
    keys (`hidden=`, `layers=`, ...) pass through untouched.
    """
    present = validate_dest_params(params)
    resolved = present if dest_cell is None else bool(dest_cell)
    if present and not resolved:
        raise ValueError(
            "params carry a dest head but dest_cell=False was requested; "
            "param-tree presence is the flag, so save with dest_cell=True")
    if resolved and not present:
        raise ValueError(
            "dest_cell=True requested but params carry no 'dest' head")
    saved = dict(cfg.__dict__)
    saved["moves"] = int(getattr(cfg, "moves", saved.get("moves", 3)))
    saved["dest_cell"] = resolved
    payload: Dict[str, Any] = {
        "params": tree_map(lambda v: np.asarray(v), params),
        "config": saved,
        "dest_cell": resolved,
    }
    payload.update(extra)
    return payload


def save_params_config(path: Path, params: Dict[str, Any], cfg: Config,
                       dest_cell: Optional[bool] = None,
                       **extra: Any) -> Path:
    """Write `params_payload(...)` to `path` (pickle, as train writes).

    The payload is built (and its contract validated) before the filesystem
    is touched, so a refused save creates nothing.
    """
    payload = params_payload(params, cfg, dest_cell=dest_cell, **extra)
    out = Path(path)
    if str(out.parent):
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(payload))
    return out


def load_params_config(path: Path) -> Tuple[Dict[str, Any], Config]:
    payload = pickle.loads(Path(path).read_bytes())
    params = payload["params"]
    # Validate before the backend cast: a dest head of the wrong geometry
    # must be refused here, not silently scored by a matmul downstream.
    present = validate_dest_params(params)
    if _declared_dest(payload) and not present:
        raise ValueError(
            "checkpoint declares dest_cell=True but its params carry no "
            "'dest' head; the payload and the param tree disagree")
    return (tree_map(XP.asarray, params),
            config_from_payload(payload))


def load_params(path: Path) -> Dict[str, Any]:
    return load_params_config(path)[0]
