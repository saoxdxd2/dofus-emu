"""Encounter-native WSP localisation: policy pick vs the heuristic teacher.

`tools/wsp_program.py` cannot localise an encounter checkpoint: its
`cache_boards` builds selfplay boards (`plan_benchmark.make_board` + the beam
`BattleSolver`) and labels them by the beam's cast, and
`tools/wsp_detector.py` deliberately refuses a wider checkpoint any other
label than `encounter_no_teacher` (exit 2 with counts). An encounter-pack row
has no beam teacher, so the teacher here is the production scripted heuristic
the encounter trainer itself evaluates against:

* entrypoint: `combat.encounter.train._heuristic_actions` ->
  `combat.encounter.heuristic.heuristic_actions`, called with the already
  computed `action_masks` and a `train._heuristic_precompute(tables)` bundle,
  exactly as `train._make_eval_body_fn` calls it for the heuristic opponent;
* eval config traced in `train.train`: the greedy gate runs
  `make_eval_chunked_rollout(opponent="heuristic", player="greedy")` (subset
  mid-evals sample the learned player instead). This tool therefore reads the
  policy greedily -- `LivePolicy._choose` masked argmax via the production
  `LivePolicy._bundle` forward -- and the heuristic teacher is its own
  deterministic argmax over priced legal casts.

Per pack board (the pack/`feat_dim` come from the checkpoint itself via
`wsp_read.board_source_info`; sampling mirrors `wsp_read.encounter_behaviour`:
`random.Random(seed).sample`, seed 7 default) this records the policy pick,
the heuristic pick on the *same* state, whether the teacher's spell (and its
spell+target pair) was legal under the policy mask, and logit margins. No
weights are edited; this is the localisation step only.

State conditioning, stated plainly: `LivePolicy._bundle` forces actor 0's
AP/MP and observe acting-team 0, i.e. it asks "actor 0 to act", but its
internal `initial_state` keeps the pack's `first_team` for the masks, so on
an enemy-first pack row actor 0's mask is all-false and `_choose` degenerates
to a tie-break spell 0 / target -1. To put policy, masks and heuristic on one
state, the spec handed to *both* `_bundle` and `initial_state` here has
`first_team` forced to 0 (actor 0 alive first on team 0 gets turn_pos 0 under
sequential casts). The pack's original `first_team` is recorded per episode
and counted in the summary, and `original_actor0_spell_mask_any` records
whether the unconditioned pack state masked actor 0 out entirely -- the
mask-forced artefact a literal wsp_read reading would have classified.

Pooled counts are a forced-actor0 counterfactual mixture: enemy-first pack
rows (`pack_first_team=1`) are forced to `first_team=0` above and pooled with
production-real player-first rows (`pack_first_team=0`), even though
production would not query the policy on enemy-first pack-initial boards
(the enemy acts first; actor 0 is not to act). The player-first subset
(`pack_first_team=0`) is the production-real rate; read the pooled total only
as the counterfactual mixture over both strata.
`class_counts_by_pack_first_team` in the summary gives the per-class split
by stratum so the two rates are never conflated.

Classes are the `wsp_program.cache_boards` `outcome_rules` taxonomy, via
`wsp_detector.classify_gap` (which mirrors it), mapped onto the heuristic
teacher (`teacher_has_cast` = teacher spell is a real slot, not pass):

    agree                            same spell, and same target if casting
    head_pass_teacher_cast_legal     policy passes, heuristic casts, in mask
    head_pass_teacher_cast_masked    policy passes, heuristic casts, masked out
    wrong_spell_teacher_legal        spells differ, teacher spell in mask
    wrong_spell_teacher_masked       spells differ, teacher spell masked out
    teacher_no_cast_head_cast        heuristic passes, policy casts
    wrong_target                     same cast spell, different target
    teacher_spell_not_bound / teacher_target_not_bound
                                     unreachable for the heuristic teacher
                                     (it always binds a slot/target); kept so
                                     the taxonomy is complete and comparable.

`mask_forced` sums the `*_masked` classes and `fixable_in_weight_space` sums
`*_legal` plus `wrong_target`, as in `wsp_program`. The heuristic teacher and
the policy share masks here (the teacher is handed the same env masks
the policy was queried under), so the `*_masked` classes and `mask_forced`
are near-empty by construction and the legal/masked split audits only
heuristic-vs-env mask consistency -- not independent beam-style mask forcing
as in `wsp_program`, whose beam teacher is not handed the policy masks.
Read `fixable_in_weight_space` likewise: it is the legal-teacher classes
under shared masks, not beam-style independence, and must not be read as an
independent-teacher fixable rate. Move is a separate axis,
as there: `move_disagreements_teacher_legal/_masked` are counted alongside,
never merged into the primary class. Pair legality (spell *and* target under
the policy masks) is recorded per episode because the heuristic's buff
rebuild can admit a cast the env spell mask forbids.

Margins: `spell_margin_legal_top1_top2` is wsp_program's legal-only top-1
minus top-2 spell-logit margin; `spell_logit_gap_policy_minus_teacher` is the
raw logit of the policy's spell minus the teacher's (the price a spell-head
edit must overcome on that board). Move margins mirror the spell ones.

Run:  python tools/wsp_encounter.py [--checkpoint P.pkl] [--rows 96]
                                     [--seed 7] [--pack-dir DIR] [--json OUT]
Exit 0 with a JSON summary (class counts + margin stats + top margin
examples) and episodes in `--json`; exit 2 with a clean JSON error when the
checkpoint is a feat-49 selfplay model (that routes to `wsp_program.py`,
untouched) or its pack cannot be resolved.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import random
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
BRAIN = REPO / "dofus-network"
TOOLS = pathlib.Path(__file__).resolve().parent
for _p in (str(BRAIN), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("DOFUS_FIGHT_BACKEND", "numpy")

import numpy as np  # noqa: E402
import wsp_read as wr  # noqa: E402
from wsp_detector import ALL_CLASSES, classify_gap  # noqa: E402

DEFAULT_CHECKPOINT_BASENAME = "encounter_policy_foggernaut_low.pkl"
TEACHER_ENTRYPOINT = ("combat.encounter.train._heuristic_actions -> "
                      "combat.encounter.heuristic.heuristic_actions")
EVAL_TRACE = ("train._make_eval_body_fn opponent='heuristic' (masks+precomputed "
              "passed); train() greedy gate player='greedy', subset mid-evals "
              "player='learned' sampled")
TOP_EXAMPLES_DEFAULT = 6


def default_checkpoint():
    """The foggernaut-low harvested checkpoint: env override, the models dir,
    then `kaggle-out/slot3/` under any ancestor of this checkout."""
    env = os.environ.get("WSP_ENCOUNTER_CHECKPOINT")
    if env:
        return pathlib.Path(env)
    candidates = [BRAIN / "models" / DEFAULT_CHECKPOINT_BASENAME]
    roots = []
    for base in (REPO, pathlib.Path(__file__).resolve()):
        for ancestor in base.parents:
            if ancestor not in roots:
                roots.append(ancestor)
    for ancestor in roots:
        candidates.append(ancestor / "kaggle-out" / "slot3"
                          / DEFAULT_CHECKPOINT_BASENAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def classify_encounter(teacher_spell, teacher_target, head_spell, head_target,
                       teacher_has_cast, teacher_spell_in_mask, n_spells):
    """wsp_program `outcome_rules` class for one heuristic-teacher board.

    Delegates to `wsp_detector.classify_gap`, the mirror of those rules.
    """
    return classify_gap(int(teacher_spell), int(teacher_target),
                        int(head_spell), int(head_target),
                        bool(teacher_has_cast), bool(teacher_spell_in_mask),
                        int(n_spells))


def _legal_top_gap(logits, mask):
    legal = np.sort(np.asarray(logits, dtype=np.float64)[np.asarray(mask, dtype=bool)])
    return float(legal[-1] - legal[-2]) if legal.size > 1 else 0.0


def spell_margins(spell_logits, spell_mask, policy_spell, teacher_spell):
    """(legal top1-top2 margin, policy-minus-teacher logit gap)."""
    logits = np.asarray(spell_logits, dtype=np.float64)
    margin = _legal_top_gap(logits, spell_mask)
    gap = None
    if 0 <= int(policy_spell) < logits.size and 0 <= int(teacher_spell) < logits.size:
        gap = float(logits[int(policy_spell)] - logits[int(teacher_spell)])
    return margin, gap


def _stats(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return {"n": len(vals), "median": round(float(np.median(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "min": round(float(min(vals)), 4), "max": round(float(max(vals)), 4)}


def _error(document):
    print(json.dumps(document, indent=1), file=sys.stderr)
    return 2


def localise_episodes(policy, cfg, tables, spec, seed, rows):
    """Policy-vs-heuristic localisation over sampled pack rows.

    Returns (episodes, errors): one episode per sampled row the production
    bundle + heuristic both answered, one error record per binding failure.
    Policy pick/logits/masks come from `LivePolicy._bundle` on the conditioned
    spec (see module docstring); the heuristic teacher runs
    `train._heuristic_actions` on the identical state/masks.
    """
    from combat.encounter.backend import XP, at
    from combat.encounter.env import action_masks, initial_state
    from combat.encounter.train import _heuristic_actions, _heuristic_precompute

    rng = random.Random(seed)
    total = int(np.asarray(spec["hp"]).shape[0])
    sample = rng.sample(range(total), min(int(rows), total))
    first_teams = (np.asarray(spec["first_team"]) if "first_team" in spec else None)

    episodes, errors = [], []
    for row in sample:
        tables_row, spec_row = wr.encounter_row(tables, spec, row)
        ap, mp = wr.encounter_actor_resources(spec_row)
        pack_first_team = (int(first_teams[row]) if first_teams is not None
                           else None)
        try:
            # Unconditioned diagnostic: did the pack's own first_team mask
            # actor 0 out? (action_masks on the untouched spec.)
            orig_state = initial_state(spec_row, tables_row, cfg)
            orig_state["ap"] = at(orig_state["ap"])[:, 0].set(ap)
            orig_state["mp"] = at(orig_state["mp"])[:, 0].set(mp)
            orig_state["round"] = XP.asarray([0], dtype=XP.int32)
            orig_masks = action_masks(orig_state, tables_row, cfg)
            original_any = bool(np.asarray(orig_masks["spell"])[0, 0].any())

            conditioned = dict(spec_row)
            conditioned["first_team"] = XP.asarray([0], dtype=XP.int32)
            state = initial_state(conditioned, tables_row, cfg)
            state["ap"] = at(state["ap"])[:, 0].set(ap)
            state["mp"] = at(state["mp"])[:, 0].set(mp)
            state["round"] = XP.asarray([0], dtype=XP.int32)
            masks_state = action_masks(state, tables_row, cfg)

            logits, masks = policy._bundle(policy.params, conditioned,
                                           tables_row, ap, mp, 0)
            bundle_matches_state = all(
                key not in masks or key not in masks_state
                or bool(np.array_equal(np.asarray(masks[key]),
                                       np.asarray(masks_state[key])))
                for key in ("spell", "move", "target"))
            move, spell_slot, target_slot, probability, value = policy._choose(
                logits, masks)

            precomputed = _heuristic_precompute(tables_row)
            heur = _heuristic_actions(state, tables_row, cfg,
                                      masks=masks_state, precomputed=precomputed)
            teacher_spell = int(np.asarray(heur["spell"])[0, 0])
            teacher_target = int(np.asarray(heur["target"])[0, 0])
            teacher_move = int(np.asarray(heur["move"])[0, 0])
            teacher_dest = (int(np.asarray(heur["dest"])[0, 0])
                            if "dest" in heur else None)
        except Exception as exc:  # noqa: BLE001 - localise, do not hide
            errors.append({"row": int(row), "error": "%s: %s"
                           % (type(exc).__name__, exc)})
            continue

        spell_mask = np.asarray(masks["spell"])[0, 0].astype(bool)
        move_mask = np.asarray(masks["move"])[0, 0].astype(bool)
        target_mask = np.asarray(masks["target"])[0, 0].astype(bool)
        spell_logits = np.asarray(logits["spell"])[0, 0].astype(np.float64)
        move_logits = np.asarray(logits["move"])[0, 0].astype(np.float64)
        target_logits = np.asarray(logits["target"])[0, 0].astype(np.float64)

        teacher_has_cast = 0 <= teacher_spell < int(cfg.spells)
        teacher_in_spell_mask = bool(0 <= teacher_spell < spell_mask.size
                                     and spell_mask[teacher_spell])
        teacher_in_target_mask = bool(
            teacher_has_cast and 0 <= teacher_spell < target_mask.shape[0]
            and 0 <= teacher_target < target_mask.shape[1]
            and target_mask[teacher_spell, teacher_target])
        kind = classify_encounter(teacher_spell, teacher_target, spell_slot,
                                  target_slot, teacher_has_cast,
                                  teacher_in_spell_mask, int(cfg.spells))
        spell_margin, spell_gap = spell_margins(spell_logits, spell_mask,
                                                spell_slot, teacher_spell)
        move_margin = _legal_top_gap(move_logits, move_mask)
        move_gap = None
        if 0 <= teacher_move < move_logits.size:
            move_gap = float(move_logits[int(move)] - move_logits[teacher_move]) \
                if 0 <= int(move) < move_logits.size else None
        target_gap = None
        if (teacher_has_cast and spell_slot == teacher_spell
                and 0 <= teacher_target < target_logits.shape[1]
                and 0 <= target_slot < target_logits.shape[1]):
            target_gap = float(
                target_logits[teacher_spell, target_slot]
                - target_logits[teacher_spell, teacher_target])

        episodes.append({
            "row": int(row),
            "source": "encounter_pack",
            "pack_first_team": pack_first_team,
            "conditioned_first_team": 0,
            "original_actor0_spell_mask_any": original_any,
            "bundle_masks_match_state_masks": bool(bundle_matches_state),
            "class": kind,
            "move": int(move), "spell_slot": int(spell_slot),
            "target_slot": int(target_slot),
            "probability": round(float(probability), 4),
            "value": round(float(value), 4),
            "teacher_move": teacher_move, "teacher_spell": teacher_spell,
            "teacher_target": teacher_target, "teacher_dest": teacher_dest,
            "teacher_has_cast": bool(teacher_has_cast),
            "teacher_in_spell_mask": teacher_in_spell_mask,
            "teacher_in_target_mask": teacher_in_target_mask,
            "teacher_pair_in_mask": bool(teacher_in_spell_mask
                                         and teacher_in_target_mask)
            if teacher_has_cast else teacher_in_spell_mask,
            "move_mismatch": bool(int(move) != teacher_move),
            "teacher_move_in_mask": bool(0 <= teacher_move < move_mask.size
                                         and move_mask[teacher_move]),
            "spell_margin_legal_top1_top2": round(float(spell_margin), 4),
            "spell_logit_gap_policy_minus_teacher": (
                round(float(spell_gap), 4) if spell_gap is not None else None),
            "move_margin_legal_top1_top2": round(float(move_margin), 4),
            "move_logit_gap_policy_minus_teacher": (
                round(float(move_gap), 4) if move_gap is not None else None),
            "target_logit_gap_on_teacher_spell": (
                round(float(target_gap), 4) if target_gap is not None else None),
            "spell_logits": [round(float(x), 3) for x in spell_logits],
            "move_logits": [round(float(x), 3) for x in move_logits],
            "spell_mask": [bool(x) for x in spell_mask],
        })
    return episodes, errors


def summarise(episode_rows, error_rows, attempted, source, checkpoint, seed,
              rows_requested, cfg, backend, top_n=TOP_EXAMPLES_DEFAULT):
    counts = {kind: 0 for kind in ALL_CLASSES}
    for ep in episode_rows:
        counts[ep["class"]] = counts.get(ep["class"], 0) + 1
    # Per-stratum split: pooled counts mix forced-actor0 counterfactual
    # enemy-first rows (pack_first_team=1, forced to 0 above) with
    # production-real player-first rows (pack_first_team=0).
    counts_by_ft = {}
    for ft in (0, 1):
        stratum = {kind: 0 for kind in ALL_CLASSES}
        for ep in episode_rows:
            if ep["pack_first_team"] == ft:
                stratum[ep["class"]] = stratum.get(ep["class"], 0) + 1
        counts_by_ft[str(ft)] = stratum
    if any(ep["pack_first_team"] is None for ep in episode_rows):
        stratum = {kind: 0 for kind in ALL_CLASSES}
        for ep in episode_rows:
            if ep["pack_first_team"] is None:
                stratum[ep["class"]] = stratum.get(ep["class"], 0) + 1
        counts_by_ft["none"] = stratum
    move_disagree = [ep for ep in episode_rows if ep["move_mismatch"]]
    ranked = sorted(
        (ep for ep in episode_rows if ep["class"] != "agree"
         and ep["spell_logit_gap_policy_minus_teacher"] is not None),
        key=lambda ep: -ep["spell_logit_gap_policy_minus_teacher"])
    return {
        "backend": backend,
        "board_source": source,
        "feat_dim": source["feat_dim"],
        "global_dim": source["global_dim"],
        "checkpoint": str(checkpoint),
        "seed": int(seed),
        "rows_requested": int(rows_requested),
        "boards_attempted": int(attempted),
        "policy_decisions": len(episode_rows),
        "binding_errors": len(error_rows),
        "first_error": (error_rows[0]["error"] if error_rows else None),
        "conditioning": {
            "first_team_forced": 0,
            "pack_first_team_counts": {
                str(ft): sum(1 for ep in episode_rows
                             if ep["pack_first_team"] == ft)
                for ft in sorted({ep["pack_first_team"] for ep in episode_rows
                                  if ep["pack_first_team"] is not None})},
            "original_actor0_all_masked": sum(
                1 for ep in episode_rows
                if not ep["original_actor0_spell_mask_any"]),
            "bundle_masks_match_state_masks": sum(
                1 for ep in episode_rows
                if ep["bundle_masks_match_state_masks"]),
        },
        "teacher": {"entrypoint": TEACHER_ENTRYPOINT, "eval_trace": EVAL_TRACE,
                    "deterministic": True},
        "class_counts": counts,
        "class_counts_sum": int(sum(counts.values())),
        "class_counts_by_pack_first_team": counts_by_ft,
        "pack_first_team_totals": {
            ft: int(sum(stratum.values()))
            for ft, stratum in counts_by_ft.items()},
        "pooled_counts_note": (
            "pooled class_counts are a forced-actor0 counterfactual mixture: "
            "enemy-first pack rows (pack_first_team=1) are forced to "
            "first_team=0, while production would not query the policy on "
            "enemy-first pack-initial boards; the player-first subset "
            "(pack_first_team=0) is the production-real rate -- read the "
            "per-stratum split in class_counts_by_pack_first_team"),
        "mask_forced": int(sum(v for k, v in counts.items()
                               if k.endswith("_masked"))),
        "fixable_in_weight_space": int(sum(
            v for k, v in counts.items()
            if k.endswith("_legal") or k == "wrong_target")),
        "fixable_in_weight_space_note": (
            "fixable = legal-teacher classes under shared masks (not "
            "beam-style independence): heuristic teacher and policy share "
            "masks, so *_masked/mask_forced classes are near-empty by "
            "construction and the legal/masked split audits "
            "heuristic-vs-env mask consistency only"),
        "teacher_spell_masked_out": int(sum(
            1 for ep in episode_rows if not ep["teacher_in_spell_mask"])),
        "teacher_pair_masked_out": int(sum(
            1 for ep in episode_rows
            if ep["teacher_has_cast"] and not ep["teacher_pair_in_mask"])),
        "move_disagreements": len(move_disagree),
        "move_disagreements_teacher_legal": int(sum(
            1 for ep in move_disagree if ep["teacher_move_in_mask"])),
        "move_disagreements_teacher_masked": int(sum(
            1 for ep in move_disagree if not ep["teacher_move_in_mask"])),
        "spell_margin_legal_top1_top2": _stats(
            [ep["spell_margin_legal_top1_top2"] for ep in episode_rows]),
        "spell_logit_gap_policy_minus_teacher": _stats(
            [ep["spell_logit_gap_policy_minus_teacher"] for ep in episode_rows]),
        "move_margin_legal_top1_top2": _stats(
            [ep["move_margin_legal_top1_top2"] for ep in episode_rows]),
        "move_logit_gap_policy_minus_teacher": _stats(
            [ep["move_logit_gap_policy_minus_teacher"] for ep in episode_rows]),
        "policy_spell_counts": {
            str(s): sum(1 for ep in episode_rows if ep["spell_slot"] == s)
            for s in range(int(cfg.spells) + 1)},
        "teacher_spell_counts": {
            str(s): sum(1 for ep in episode_rows if ep["teacher_spell"] == s)
            for s in range(int(cfg.spells) + 1)},
        "top_margin_examples": [{
            "row": ep["row"], "class": ep["class"],
            "policy_spell": ep["spell_slot"], "teacher_spell": ep["teacher_spell"],
            "policy_target": ep["target_slot"],
            "teacher_target": ep["teacher_target"],
            "spell_logit_gap_policy_minus_teacher":
                ep["spell_logit_gap_policy_minus_teacher"],
            "spell_margin_legal_top1_top2": ep["spell_margin_legal_top1_top2"],
            "teacher_in_spell_mask": ep["teacher_in_spell_mask"],
            "pack_first_team": ep["pack_first_team"],
        } for ep in ranked[:int(top_n)]],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=96)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--checkpoint", default=None,
                    help="default: encounter_policy_foggernaut_low.pkl under "
                         "kaggle-out/slot3 (or $WSP_ENCOUNTER_CHECKPOINT)")
    ap.add_argument("--pack-dir", default=None,
                    help="encounter pack dir/file; default: dataset dir named "
                         "by the checkpoint's data basename")
    ap.add_argument("--top", type=int, default=TOP_EXAMPLES_DEFAULT)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    checkpoint = pathlib.Path(args.checkpoint or default_checkpoint())
    if not checkpoint.is_file():
        return _error({"error": "checkpoint not found: %s" % checkpoint,
                       "hint": "pass --checkpoint <encounter .pkl> or set "
                               "$WSP_ENCOUNTER_CHECKPOINT",
                       "default_basename": DEFAULT_CHECKPOINT_BASENAME})
    payload = pickle.loads(checkpoint.read_bytes())
    if not isinstance(payload, dict):
        return _error({"error": "checkpoint payload is not a dict: %s" % checkpoint})
    source = wr.board_source_info(payload, pack_dir=args.pack_dir,
                                  checkpoint=checkpoint)
    if source["source"] != "encounter_pack":
        return _error({
            "error": "wsp_encounter handles encounter-pack checkpoints only "
                     "(feat_dim != 49); this checkpoint is feat_dim=%r and "
                     "routes to the selfplay path" % (source["feat_dim"],),
            "board_source": source, "checkpoint": str(checkpoint),
            "hint": "use tools/wsp_program.py for feat-49 selfplay checkpoints"})
    if not source["pack"]:
        return _error({
            "error": "encounter pack not found for checkpoint data %r"
                     % (source["data"],),
            "board_source": source, "checkpoint": str(checkpoint),
            "hint": "pass --pack-dir <dataset dir> or set "
                    "$WSP_ENCOUNTER_PACK_DIR"})

    from combat.encounter.backend import BACKEND
    from combat.encounter.checkpoint import config_from_payload
    from combat.live_policy import LivePolicy

    cfg = config_from_payload(payload)
    policy = LivePolicy(checkpoint=checkpoint, beam_width=16, max_actions=3)
    source = wr.board_source_info(payload, params=policy.params,
                                  pack_dir=args.pack_dir, checkpoint=checkpoint)
    if source["source"] != "encounter_pack" or not source["pack"]:
        return _error({
            "error": "checkpoint params do not resolve to an encounter pack "
                     "(feat_dim=%r)" % (source["feat_dim"],),
            "board_source": source, "checkpoint": str(checkpoint),
            "hint": "use tools/wsp_program.py for feat-49 selfplay checkpoints"})

    tables, spec = wr.load_encounter_pack(source["pack"])
    attempted = min(int(args.rows), int(np.asarray(spec["hp"]).shape[0]))
    episodes, errors = localise_episodes(policy, cfg, tables, spec,
                                         args.seed, args.rows)
    summary = summarise(episodes, errors, attempted, source, checkpoint,
                        args.seed, args.rows, cfg, BACKEND, top_n=args.top)
    if args.json:
        pathlib.Path(args.json).write_text(
            json.dumps({"summary": summary, "episodes": episodes,
                        "errors": errors}, indent=1), encoding="utf-8")
    print(json.dumps({"summary": summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
