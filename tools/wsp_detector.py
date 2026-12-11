"""Detector-direction scan on trunk activations: does one direction separate a marked board class?

Diagnostic only. This tool fits no implant and edits no weight. It measures whether the
mean-difference direction between a marked solver-gap class and all other boards separates
those classes in trunk activation space, and reports how cleanly, next to a shuffled-label
control. Use the verdict to isolate a condition (for example a spell/target engagement
class) before designing a targeted edit elsewhere.

Concept ported from jpacifico's wsp `detector` (direction + threshold + AUC over marked
rows). The gated-unit implant does not map onto this network -- the block MLP is
`relu(mlp1) -> mlp2` (dofus-network/combat/encounter/model.py trunk) with no gate/up/down
projections -- so the implant half is deliberately absent here.

Board labels are the solver-gap taxonomy of `wsp_program.cache_boards` (its `outcome_rules`):
`agree` (ok), `teacher_spell_not_bound`, `teacher_target_not_bound`,
`head_pass_teacher_cast_masked` / `head_pass_teacher_cast_legal`,
`wrong_spell_teacher_masked` / `wrong_spell_teacher_legal`,
`teacher_no_cast_head_cast`, and `wrong_target` (fallthrough). No summon/drain gap class
exists in that taxonomy; `--mark` therefore defaults to a summon-named class if one ever
appears, else the first non-`agree` class present in taxonomy order. Mask-forced boards
(the `*_masked` classes, wsp_program's `mask_forced` sum) are excluded from the unmarked
pool: a mask verdict is not a weight verdict, so it cannot sit in the "rest" class.
Marked `*_masked` boards stay marked when explicitly requested.

Activations default to the final trunk representation before the heads -- actor token 0 of
`model.trunk`, the same vector `wsp_program.trunk_actors` caches as `hidden`. Board
construction mirrors `cache_boards` (same solver, binding, encounter spec, masks and
`observe` call) because `cache_boards` persists neither the gap kind nor intermediate
activations; the trunk call itself is the production one. `--layer` also accepts `enc2`,
`ln_in`, `block{i}`, `block{i}_mlp1_in` and `block{i}_mlp1` (actor token 0), walked with
model.trunk's own helpers.

Board source follows the checkpoint (`wsp_read.board_source_info`): feat 49 keeps the
cache_boards selfplay pipeline above bit-identical. A wider checkpoint (feat 81/99)
cannot consume a selfplay board (legacy `board_encounter` emits feat-49 obs; the wide
`enc1` matmul dies), so boards are encounter-pack rows (`train.load_encounters` on the
pack the checkpoint's ``data`` names, `--pack-dir` override, seed-7 sample): per row
`initial_state` + `observe` at acting team 0 with actor 0's pack AP/MP, the same masks
and trunk call. A pack row has no solver teacher, so no gap taxonomy applies -- every
collected board is labelled `encounter_no_teacher`, no class is invented to stand in
for beam-vs-head, and a default run exits 2 with class counts (+source/dims,
binding_errors) instead of an AUROC table or a binding traceback. That exit-2-with-
counts is the defined encounter behaviour.

Run:  python tools/wsp_detector.py --checkpoint P.pkl [--mark CLASS] [--boards N]
          [--layer NAME] [--seed S] [--control-seed S] [--json OUT.json]
Exit 0 with a report table, or 2 with a JSON error on stderr listing class counts when the
marked (or unmarked) pool is below 8 boards.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import random
import re
import sys
from collections import Counter

REPO = pathlib.Path(__file__).resolve().parent.parent
BRAIN = REPO / "dofus-network"
if str(BRAIN) not in sys.path:
    sys.path.insert(0, str(BRAIN))
_TOOLS = str(pathlib.Path(__file__).resolve().parent)
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
os.environ.setdefault("DOFUS_FIGHT_BACKEND", "numpy")

import numpy as np  # noqa: E402

CHECKPOINT = BRAIN / "models" / "encounter_selfplay.pkl"
MIN_BOARDS = 8
DEFAULT_CONTROL_SEED = 0
OK_CLASS = "agree"
GAP_TAXONOMY = (
    "teacher_spell_not_bound",
    "teacher_target_not_bound",
    "head_pass_teacher_cast_masked",
    "head_pass_teacher_cast_legal",
    "wrong_spell_teacher_masked",
    "wrong_spell_teacher_legal",
    "teacher_no_cast_head_cast",
    "wrong_target",
)
ALL_CLASSES = (OK_CLASS,) + GAP_TAXONOMY
# Wide (encounter-pack) checkpoints: boards are collected and forwarded, but
# there is no solver teacher, so this is the only honest label. It is
# deliberately outside ALL_CLASSES/GAP_TAXONOMY: default_mark never picks it.
ENCOUNTER_KIND = "encounter_no_teacher"
LAYER_ALIASES = {"trunk": "trunk", "final": "trunk", "actors": "trunk"}
_BLOCK_LAYER = re.compile(r"^block(\d+)(?:_(mlp1_in|mlp1))?$")


def is_mask_forced(kind: str) -> bool:
    return kind.endswith("_masked")


def classify_gap(teacher_spell, teacher_target, head_spell, head_target,
                 has_cast, teacher_spell_in_mask, n_spells) -> str:
    """One board's solver-gap class. Mirrors the `outcome_rules` order in wsp_program.cache_boards."""
    if teacher_spell < 0:
        return "teacher_spell_not_bound"
    if teacher_target < 0:
        return "teacher_target_not_bound"
    if head_spell == teacher_spell and (not has_cast or head_target == teacher_target):
        return OK_CLASS
    if head_spell == n_spells and has_cast:
        return "head_pass_teacher_cast_legal" if teacher_spell_in_mask \
            else "head_pass_teacher_cast_masked"
    if head_spell != teacher_spell and has_cast:
        return "wrong_spell_teacher_legal" if teacher_spell_in_mask \
            else "wrong_spell_teacher_masked"
    if not has_cast:
        return "teacher_no_cast_head_cast"
    return "wrong_target"


def default_mark(counts) -> str | None:
    """Summon-named class if present, else first non-ok class present in taxonomy order."""
    present = [k for k in counts if counts[k] > 0]
    summon = [k for k in present if "summon" in k.lower()]
    if summon:
        return sorted(summon)[0]
    for kind in GAP_TAXONOMY:
        if counts.get(kind, 0) > 0:
            return kind
    return None


def valid_layers(n_blocks: int) -> list[str]:
    out = ["trunk", "enc2", "ln_in"]
    for i in range(n_blocks):
        out += [f"block{i}", f"block{i}_mlp1_in", f"block{i}_mlp1"]
    return out


def canonical_layer(name: str, n_blocks: int) -> str | None:
    """Normalise a --layer value, or None when it names no activation this checkpoint has."""
    if name in LAYER_ALIASES:
        return "trunk"
    if name in ("enc2", "ln_in"):
        return name
    match = _BLOCK_LAYER.match(name or "")
    if match and int(match.group(1)) < n_blocks:
        return name
    return None


def auroc(scores, labels) -> float:
    """Exact Mann-Whitney AUROC with tie-averaged ranks. Labels: True = marked (positive)."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both marked and unmarked boards")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0  # 1-based average rank over the tie block
        i = j + 1
    rank_pos = float(ranks[labels].sum())
    return float((rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def detector_direction(activations, marked):
    """(unit direction, raw mean-difference norm): mean(marked) - mean(unmarked), normalised."""
    x = np.asarray(activations, dtype=np.float64)
    marked = np.asarray(marked, dtype=bool).reshape(-1)
    if not marked.any() or marked.all():
        raise ValueError("detector direction needs both marked and unmarked boards")
    diff = x[marked].mean(axis=0) - x[~marked].mean(axis=0)
    norm = float(np.linalg.norm(diff))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("marked and unmarked activation means coincide; no direction")
    return diff / norm, norm


def evaluate_labels(activations, labels) -> dict:
    """Direction, midpoint threshold, AUROC and fire rates for one labelling of the boards."""
    x = np.asarray(activations, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    direction, mean_diff_norm = detector_direction(x, labels)
    projections = x @ direction
    proj_marked = float(projections[labels].mean())
    proj_unmarked = float(projections[~labels].mean())
    threshold = 0.5 * (proj_marked + proj_unmarked)
    fired = projections > threshold
    fire_marked = float(fired[labels].mean())
    fire_unmarked = float(fired[~labels].mean())
    return {
        "auroc": auroc(projections, labels),
        "threshold": float(threshold),
        "threshold_rule": "midpoint_of_class_mean_projections",
        "proj_mean_marked": proj_marked,
        "proj_mean_unmarked": proj_unmarked,
        "fire_rate_marked": fire_marked,
        "fire_rate_unmarked": fire_unmarked,
        "balanced_accuracy_at_threshold": 0.5 * (fire_marked + (1.0 - fire_unmarked)),
        "mean_diff_norm": mean_diff_norm,
        "direction": direction,
        "projections": projections,
    }


def summarize_detector(activations, marked, control_seed=DEFAULT_CONTROL_SEED) -> dict:
    """Real labelling plus the shuffled-label control, same computation both times."""
    x = np.asarray(activations, dtype=np.float64)
    marked = np.asarray(marked, dtype=bool).reshape(-1)
    control_labels = np.random.default_rng(control_seed).permutation(marked)
    return {
        "real": evaluate_labels(x, marked),
        "control": evaluate_labels(x, control_labels),
        "control_seed": int(control_seed),
        "control_labels": control_labels,
    }


def activations_at_layer(params, obs, glob, attention, layer, heads=4) -> np.ndarray:
    """Actor token 0 at `layer`. `trunk` delegates to model.trunk via wsp_program.trunk_actors."""
    from combat.encounter import model as m
    from combat.encounter.backend import XP, relu

    if layer == "trunk":
        from wsp_program import trunk_actors
        return np.asarray(trunk_actors(params, obs, glob, attention, heads))[0, 0]
    # Intermediate layers: walk model.trunk's steps with its own helpers, stop at the layer.
    x = relu(m._dense_apply(obs, params["enc1"]))
    x = relu(m._dense_apply(x, params["enc2"]))
    if layer == "enc2":
        return np.asarray(x)[0, 0]
    g = relu(m._dense_apply(glob, params["glob"]))[:, None, :]
    tokens = XP.concatenate([g, x], axis=1)
    mask = XP.concatenate(
        [XP.ones((obs.shape[0], 1), dtype=bool), attention], axis=1)
    tokens = m._ln(tokens, params["ln_in"])
    if layer == "ln_in":
        return np.asarray(tokens)[0, 1]
    match = _BLOCK_LAYER.match(layer)
    if match is None:
        raise ValueError(f"unknown layer {layer!r}; valid: {valid_layers(len(params['blocks']))}")
    want_index = int(match.group(1))
    suffix = match.group(2) or ""
    for index, block in enumerate(params["blocks"]):
        h = m._ln(tokens, block["ln1"])
        tokens = tokens + m._attention(block, h, mask, heads)
        h = m._ln(tokens, block["ln2"])
        if index == want_index and suffix == "mlp1_in":
            return np.asarray(h)[0, 1]
        h = relu(m._dense_apply(h, block["mlp1"]))
        if index == want_index and suffix == "mlp1":
            return np.asarray(h)[0, 1]
        tokens = tokens + m._dense_apply(h, block["mlp2"])
        if index == want_index and suffix == "":
            return np.asarray(tokens)[0, 1]
    raise ValueError(f"layer {layer!r} names block {want_index} but params carry "
                   f"{len(params['blocks'])} blocks")


def collect_boards(boards_count, seed, checkpoint, layer, data_path=None,
                   pack_dir=None):
    """Boards, gap kinds and layer activations, built the way wsp_program.cache_boards builds them.

    Returns (activations [n, dim] float64, kinds list[str], rows list[int], binding_errors int).
    Boards whose live-policy binding fails are skipped and counted in binding_errors.
    For a wide checkpoint (feat != 49) boards are encounter-pack rows instead
    (see module docstring): activations are collected the same way, kinds are
    all ENCOUNTER_KIND, and a pack whose observed dims disagree with the
    checkpoint raises ValueError before the loop (a wrong pack is not 96
    identical binding errors).
    """
    from combat import plan_benchmark as pb
    from combat.battle_solver import BattleSolver
    from combat.encounter.checkpoint import config_from_payload
    from combat.encounter.env import action_masks, initial_state, observe
    from combat.live_policy import LivePolicy
    from combat.plan_value import board_encounter
    import wsp_read as wr

    checkpoint = pathlib.Path(checkpoint).resolve()
    payload = pickle.loads(checkpoint.read_bytes())
    cfg = config_from_payload(payload)
    heads = int(payload.get("heads", 4))
    policy = LivePolicy(checkpoint=checkpoint, beam_width=8, max_actions=2)
    source = wr.board_source_info(payload, params=policy.params,
                                  pack_dir=pack_dir, checkpoint=checkpoint)
    encounter = source["source"] == "encounter_pack"
    pack_tables = pack_spec = data = cells = solver = None
    if encounter:
        if not source["pack"]:
            raise FileNotFoundError(
                "encounter pack not found for checkpoint data %r "
                "(feat_dim=%r); pass --pack-dir or set "
                "$WSP_ENCOUNTER_PACK_DIR" % (source["data"], source["feat_dim"]))
        pack_tables, pack_spec = wr.load_encounter_pack(source["pack"])
        total = int(np.asarray(pack_spec["hp"]).shape[0])
    else:
        solver = BattleSolver(beam_width=8, max_actions=2)
        data = np.load(str(pathlib.Path(data_path or pb.DEFAULT_DATA).resolve()))
        cells = pb.load_map(pathlib.Path(pb.DEFAULT_MAP))
        total = int(data["hp"].shape[0])
    rng = random.Random(seed)
    sample = rng.sample(range(total), min(boards_count, total))

    if encounter and sample:
        from combat.encounter.backend import XP
        probe_tables, probe_spec = wr.encounter_row(pack_tables, pack_spec,
                                                    sample[0])
        _obs, _glob, _att = observe(initial_state(probe_spec, probe_tables, cfg),
                                    probe_tables, cfg,
                                    acting_team=XP.zeros((1,), dtype=XP.int32))
        if (int(_obs.shape[-1]) != source["feat_dim"]
                or int(_glob.shape[-1]) != source["global_dim"]):
            raise ValueError(
                "encounter pack %s observes feat/global %s/%s but checkpoint "
                "expects %s/%s; refusing to report %d identical binding errors"
                % (source["pack"], int(_obs.shape[-1]), int(_glob.shape[-1]),
                   source["feat_dim"], source["global_dim"], len(sample)))

    activations, kinds, rows = [], [], []
    binding_errors = 0
    for row in sample:
        board = cast = None
        slots = targets = []
        if encounter:
            tables, spec = wr.encounter_row(pack_tables, pack_spec, row)
            ap0, mp0 = wr.encounter_actor_resources(spec)
            rnd0 = 0
        else:
            board = pb.make_board(data, row, cells, rng)
            if board is None or board.me is None or not board.enemies:
                continue
            candidates = solver.plan_candidates(board, 8)
            if not candidates:
                continue
            best = max(candidates, key=lambda plan: plan.score)
            cast = next((a for a in best.actions if getattr(a, "kind", "") == "cast"), None)
        try:
            if encounter:
                state = initial_state(spec, tables, cfg)
                from combat.encounter.backend import XP, at
                state["ap"] = at(state["ap"])[:, 0].set(ap0)
                state["mp"] = at(state["mp"])[:, 0].set(mp0)
                state["round"] = XP.asarray([rnd0], dtype=XP.int32)
            else:
                slots, player_rows = policy._bind_slots(board)
                targets = policy._bind_targets(board)
                tables, spec = board_encounter(board, policy._current_plan(board), cfg,
                                               first_team=0, player_rows=player_rows, as_jax=False)
                state = initial_state(spec, tables, cfg)
                from combat.encounter.backend import XP, at
                state["ap"] = at(state["ap"])[:, 0].set(float(max(0, board.my_ap)))
                state["mp"] = at(state["mp"])[:, 0].set(float(max(0, board.my_mp)))
                state["round"] = XP.asarray([int(board.round or 0)], dtype=XP.int32)
            masks = action_masks(state, tables, cfg)
            obs, glob, attention = observe(state, tables, cfg,
                                           acting_team=XP.zeros((1,), dtype=XP.int32))
            activation = activations_at_layer(policy.params, obs, glob, attention,
                                              layer, heads=heads)
            if encounter:
                logits, _ = policy._bundle(policy.params, spec, tables, ap0, mp0, rnd0)
            else:
                logits, _ = policy._bundle(policy.params, spec, tables,
                                           float(max(0, board.my_ap)), float(max(0, board.my_mp)),
                                           int(board.round or 0))
            _move, spell_slot, target_slot, _p, _v = policy._choose(logits, masks)
        except Exception:  # noqa: BLE001 - a binding failure skips one board, counted below
            binding_errors += 1
            continue
        if encounter:
            kinds.append(ENCOUNTER_KIND)
            activations.append(np.asarray(activation, dtype=np.float64).reshape(-1))
            rows.append(int(row))
            continue
        spell_mask = np.asarray(masks["spell"])[0, 0].astype(bool)
        teacher_spell = cfg.spells
        if cast is not None:
            teacher_spell = next((i for i, s in enumerate(slots)
                                  if s.get("spell_id") == cast.spell_id), -1)
        teacher_target = 0
        if cast is not None and getattr(cast, "target_id", None) is not None:
            teacher_target = next((i for i, t in enumerate(targets)
                                   if t.get("fighter_id") == cast.target_id), -1)
        teacher_in_mask = bool(0 <= teacher_spell < len(spell_mask)
                               and spell_mask[teacher_spell])
        kinds.append(classify_gap(int(teacher_spell), int(teacher_target),
                                  int(spell_slot), int(target_slot),
                                  cast is not None, teacher_in_mask, int(cfg.spells)))
        activations.append(np.asarray(activation, dtype=np.float64).reshape(-1))
        rows.append(int(row))
    x = (np.vstack(activations) if activations
         else np.zeros((0, 0), dtype=np.float64))
    return x, kinds, rows, binding_errors


def _error(document) -> int:
    print(json.dumps(document, indent=1), file=sys.stderr)
    return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(CHECKPOINT))
    ap.add_argument("--mark", default=None,
                    help="gap class to separate; default: summon-named if present, else first "
                         "non-agree class present in taxonomy order")
    ap.add_argument("--boards", type=int, default=192)
    ap.add_argument("--layer", default="trunk",
                    help="trunk (default) | enc2 | ln_in | block{i} | block{i}_mlp1_in | block{i}_mlp1")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--control-seed", type=int, default=DEFAULT_CONTROL_SEED)
    ap.add_argument("--data", default=None, help="encounter table (default: plan_benchmark corpus)")
    ap.add_argument("--pack-dir", default=None,
                    help="encounter pack dir/file for a wide (feat != 49) checkpoint; "
                         "default: dataset dir named by the checkpoint's data basename")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    checkpoint = pathlib.Path(args.checkpoint)
    if not checkpoint.is_file():
        return _error({"error": f"checkpoint not found: {checkpoint}",
                       "expected": "a local encounter checkpoint .pkl"})
    payload = pickle.loads(checkpoint.read_bytes())
    n_blocks = len(payload.get("params", {}).get("blocks", []))
    layer = canonical_layer(args.layer, n_blocks)
    if layer is None:
        return _error({"error": f"unknown layer {args.layer!r} for this checkpoint",
                       "valid_layers": valid_layers(n_blocks)})

    import wsp_read as wr
    source = wr.board_source_info(payload, pack_dir=args.pack_dir,
                                  checkpoint=checkpoint)
    source_fields = {"board_source": source, "feat_dim": source["feat_dim"],
                     "global_dim": source["global_dim"]}
    if source["source"] == "encounter_pack" and not source["pack"]:
        return _error({"error": "encounter pack not found for checkpoint "
                                f"data {source['data']!r}",
                       "checkpoint": str(checkpoint),
                       "hint": "pass --pack-dir <dataset dir> or set "
                               "$WSP_ENCOUNTER_PACK_DIR", **source_fields})
    try:
        activations, kinds, rows, binding_errors = collect_boards(
            args.boards, args.seed, checkpoint, layer, data_path=args.data,
            pack_dir=args.pack_dir)
    except Exception as exc:  # noqa: BLE001 - board-collection boundary only: the
        # encounter probe `observe` (outside the per-board binding try) and any
        # other collection failure must exit 2 with JSON, never a traceback.
        return _error({"error": f"{type(exc).__name__}: {exc}",
                       "checkpoint": str(checkpoint), "binding_errors": 0,
                       **source_fields})
    counts = Counter(kinds)
    class_counts = {k: int(counts.get(k, 0)) for k in ALL_CLASSES}
    class_counts.update({k: int(v) for k, v in counts.items() if k not in class_counts})

    mark = args.mark
    if mark is None:
        mark = default_mark(counts)
        if mark is None:
            return _error({"error": "no non-agree gap class present on these boards",
                           "class_counts": class_counts, "taxonomy": list(ALL_CLASSES),
                           "checkpoint": str(checkpoint), "boards_collected": len(kinds),
                           "binding_errors": int(binding_errors), **source_fields})
    if counts.get(mark, 0) == 0:
        return _error({"error": f"mark class {mark!r} has no boards",
                       "mark": mark, "class_counts": class_counts,
                       "taxonomy": list(ALL_CLASSES),
                       "checkpoint": str(checkpoint), "boards_collected": len(kinds),
                       "binding_errors": int(binding_errors), **source_fields})

    kinds_arr = np.array(kinds, dtype=object)
    marked = kinds_arr == mark
    mask_forced = np.array([is_mask_forced(k) for k in kinds], dtype=bool)
    included = marked | ~mask_forced
    unmarked = included & ~marked
    if int(marked.sum()) < MIN_BOARDS or int(unmarked.sum()) < MIN_BOARDS:
        return _error({
            "error": (f"marked class {mark!r} has {int(marked.sum())} boards and the unmarked "
                      f"pool (mask-forced excluded) has {int(unmarked.sum())}; "
                      f"both need >= {MIN_BOARDS}"),
            "mark": mark, "marked_boards": int(marked.sum()),
            "unmarked_boards": int(unmarked.sum()),
            "mask_forced_excluded": int((mask_forced & ~marked).sum()),
            "class_counts": class_counts, "taxonomy": list(ALL_CLASSES),
            "checkpoint": str(checkpoint), "boards_collected": len(kinds),
            "binding_errors": int(binding_errors), **source_fields,
            "hint": "raise --boards or pick a --mark class with enough boards"})

    summary = summarize_detector(activations[included], marked[included],
                                 control_seed=args.control_seed)
    real, control = summary["real"], summary["control"]
    direction = real["direction"]
    projections_all = activations @ direction
    top_dims = np.argsort(-np.abs(direction))[:10]
    report = {
        "mode": "diagnostic_only", "weight_edits": False, "implant": False,
        "checkpoint": str(checkpoint.resolve()), "layer": layer,
        "activation_dim": int(activations.shape[1]),
        "seed": int(args.seed), "control_seed": int(args.control_seed),
        "boards_collected": len(kinds), "binding_errors": int(binding_errors),
        "board_source": source, "feat_dim": source["feat_dim"],
        "global_dim": source["global_dim"],
        "rows": rows, "kinds": kinds,
        "mark": mark, "taxonomy": list(ALL_CLASSES), "class_counts": class_counts,
        "n_marked": int(marked.sum()), "n_unmarked": int(unmarked.sum()),
        "n_mask_forced_excluded_from_unmarked": int((mask_forced & ~marked).sum()),
        "included_in_detector": included.astype(bool).tolist(),
        "threshold_rule": real["threshold_rule"],
        "threshold": real["threshold"],
        "proj_mean_marked": real["proj_mean_marked"],
        "proj_mean_unmarked": real["proj_mean_unmarked"],
        "mean_diff_norm": real["mean_diff_norm"],
        "direction_norm": float(np.linalg.norm(direction)),
        "direction": [float(v) for v in direction],
        "top_dims": [[int(i), float(direction[i])] for i in top_dims],
        "projections": [float(v) for v in projections_all],
        "real": {k: real[k] for k in ("auroc", "fire_rate_marked", "fire_rate_unmarked",
                                      "balanced_accuracy_at_threshold", "mean_diff_norm")},
        "control": {k: control[k] for k in ("auroc", "fire_rate_marked", "fire_rate_unmarked",
                                            "balanced_accuracy_at_threshold", "mean_diff_norm",
                                            "threshold")},
        "control_labels_are_shuffled_marks": True,
    }
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")

    print("wsp_detector (diagnostic only -- no weight edits, no implant)")
    print(f"checkpoint: {report['checkpoint']}")
    print(f"layer: {layer} (dim={report['activation_dim']})  boards: {len(kinds)} "
          f"(binding_errors={binding_errors})  board_source={source['source']} "
          f"feat_dim={source['feat_dim']} global_dim={source['global_dim']}")
    print(f"mark: {mark}  marked={report['n_marked']}  unmarked={report['n_unmarked']}  "
          f"mask_forced_excluded={report['n_mask_forced_excluded_from_unmarked']}")
    print("class_counts: " + " ".join(f"{k}={v}" for k, v in class_counts.items() if v))
    print(f"direction: mean_diff_norm={real['mean_diff_norm']:.4f} "
          f"unit_norm={report['direction_norm']:.4f} "
          f"top_dims={[(int(i), round(float(direction[i]), 4)) for i in top_dims]}")
    print(f"threshold: {real['threshold']:.4f} ({real['threshold_rule']}; "
          f"proj_mean marked={real['proj_mean_marked']:.4f} unmarked={real['proj_mean_unmarked']:.4f})")
    print(f"AUROC real={real['auroc']:.4f}  control_shuffled(seed={args.control_seed})={control['auroc']:.4f}")
    print(f"fire>threshold marked={real['fire_rate_marked']:.4f} unmarked={real['fire_rate_unmarked']:.4f} "
          f"(balanced_acc={real['balanced_accuracy_at_threshold']:.4f})")
    print(f"control fire>threshold marked={control['fire_rate_marked']:.4f} "
          f"unmarked={control['fire_rate_unmarked']:.4f} "
          f"(balanced_acc={control['balanced_accuracy_at_threshold']:.4f}, "
          f"mean_diff_norm={control['mean_diff_norm']:.4f})")
    if args.json:
        print(f"json: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
