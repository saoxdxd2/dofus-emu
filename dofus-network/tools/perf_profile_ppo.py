"""Profile-first PPO wall-clock split (w50-profile): one warmup + one timed
iteration per mode, JAX sync timers (perf_counter + block_until_ready).

Buckets per timed iteration (eval excluded, reported separately):
  (a) learner_update   - prepare_batch's minibatch/epoch grad+adam steps,
                         synced per step (train.py:2913-2931 single-device
                         branch replicated exactly; prod train.py syncs only
                         once per iteration at :2974, so (a) carries the
                         extra per-step sync cost - disclosed here).
  (b) rollout_policy   - policy forward share INSIDE rollout collect,
                         estimated from jit-compiled single-step microbenches
                         (see below) x sim_steps actually executed.
  (c) env_step_observe - env.step + observe(+action_masks, +token builder
                         in token mode) share, same microbench method.
  prepare_batch        - the flatten/GAE call itself (train.py:2294),
                         reported inside rollout_collect_total's ledger as
                         its own line (it follows collect in prod).
  rollout_collect_total- the prod jitted chunked rollout as-is
                         (train.make_rollout(...).chunked, train.py:1678):
                         a `jax.lax.scan` body (train.py:1571) - sub-timers
                         cannot be injected inside a scan without editing
                         train.py, so (b)/(c) are estimated by timing each
                         body component as its OWN jitted function on the
                         initial state (observe/action_masks, token builder,
                         _policy_logits/_token_policy_logits, heuristic
                         opponent, env.step), median of reps after warm
                         reps, scaled by sim_steps. The residual
                         (rollout_total - sum of scaled components) is
                         reported as `rollout_residual`: sample_actions,
                         masks merge, phi stamps, scan/pad overhead and
                         initial-vs-midfight state drift. A negative or
                         >20% residual invalidates a precise (b)/(c) split
                         - read it before quoting the buckets.

Config mirrors the shipped entry (tools/build_encounter_training.py
ENTRY_TEMPLATE argv, ~:605/:776): --samples B (entry 1024; profile default
32 - the one deliberate deviation, speed only), --epochs 2 --ent-coef 0.02
--minibatch 16384 --max-rounds 60 --sequential --stochastic-damage
--opponent heuristic. pbrs off (legacy returns in prepare_batch).

Run (CPU caps mirror the local wrapper discipline):
  cd dofus-network && JAX_PLATFORMS=cpu JAX_PREALLOCATE=false \
    OMP_NUM_THREADS=2 nice -n 10 python tools/perf_profile_ppo.py \
    [--modes legacy,token] [--B 32] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

# JAX caps must be set before combat.encounter.train imports jax.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = Path(__file__).resolve().parent.parent  # dofus-network/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from combat.encounter import model, model2  # noqa: E402
from combat.encounter import tokens as token_builder  # noqa: E402
from combat.encounter import train as T  # noqa: E402
from combat.encounter.env import (Config, observe, action_masks,  # noqa: E402
                                  initial_state, sample_actions, step)

DEFAULT_PACK = "/home/sao/kaggle-out/regenwave3/packs2/enc_eniripsa_default.npz"


def log(msg):
    print(msg, flush=True)


def sync_tree(x):
    """block_until_ready on every JAX leaf (numpy/python leaves skipped)."""
    if isinstance(x, (jax.Array,)):
        x.block_until_ready()
        return x
    if isinstance(x, dict):
        for v in x.values():
            sync_tree(v)
    elif isinstance(x, (tuple, list)):
        for v in x:
            sync_tree(v)
    return x


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    sync_tree(out)
    return out, time.perf_counter() - t0


def microbench(name, fn, reps, warm=2):
    """Median wall of a jitted single-step component, sync per rep."""
    fn = jax.jit(fn)
    for _ in range(warm):
        sync_tree(fn())
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        sync_tree(fn())
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    log(f"  micro[{name}] median={med*1e3:.2f}ms min={min(times)*1e3:.2f}ms "
        f"max={max(times)*1e3:.2f}ms reps={reps}")
    return med


def static_survey():
    """Sync-site counts, jit/pmap inventory, precision usage (grep-based)."""
    enc = ROOT / "combat" / "encounter"
    files = ["train.py", "env.py", "tokens.py", "model.py", "model2.py"]
    counts = {}
    for f in files:
        text = (enc / f).read_text(encoding="utf-8", errors="replace")
        counts[f] = {
            "block_until_ready": text.count("block_until_ready"),
            ".item()": len(re.findall(r"\.item\(\)", text)),
            "np.asarray_host_sync_lines": len(re.findall(
                r"np\.asarray\(|bool\(np\.|float\(|int\(np\.", text)),
        }
    jit_lines = []
    for f in files:
        for i, line in enumerate((enc / f).read_text(
                encoding="utf-8", errors="replace").splitlines(), 1):
            if re.search(r"jax\.(jit|pmap)\b|@jax\.jit|partial\(jax\.jit", line):
                jit_lines.append(f"{f}:{i}: {line.strip()}")
    prec = {}
    for f in files:
        text = (enc / f).read_text(encoding="utf-8", errors="replace")
        prec[f] = {
            "bfloat16": text.count("bfloat16"),
            "matmul_precision": text.count("matmul_precision"),
            "Precision": text.count("Precision"),
            "float32_refs": text.count("float32"),
        }
    return {"sync_counts": counts, "jit_pmap_sites": jit_lines,
            "precision_refs": prec}


def run_mode(mode, args):
    token_model = mode == "token"
    # Mirror train.py:3626 resolution; threaded explicitly below into
    # make_rollout/prepare_batch (train.py:3827/:4023) and the replicated
    # minibatch slice's pad_tail (train.py:4056-4058).
    gather_active = bool(getattr(args, "gather_active", False))
    log(f"=== mode={mode} B={args.B} gather_active={gather_active} ===")
    cfg = Config(allies=1, enemies=4, max_rounds=args.max_rounds, spells=4,
                 sequential_casts=True, stochastic_damage=True)
    length = 2 * cfg.max_rounds
    if cfg.sequential_casts:
        length = length * cfg.n_actors * 2  # train.py:2528-2536
    tables, spec = T.load_encounters(Path(args.data), args.B)
    T.require_stochastic_tables(tables, cfg, source=str(args.data))
    if token_model:
        T._inject_token_static_tables(tables, spec, Path(args.data))
    state0 = initial_state(spec, tables, cfg)
    blind = ()
    obs0, glob0, _ = observe(state0, tables, cfg, blind=blind)
    if token_model:
        params = model2.init_params(jax.random.PRNGKey(args.seed), cfg)
    else:
        params = model.init_params(jax.random.PRNGKey(args.seed),
                                   obs0.shape[-1], glob0.shape[-1], cfg,
                                   hidden=96, layers=2)
    opt = T.adam_init(params)
    loss_fn = T.make_loss(cfg, ent_coef=args.ent_coef,
                          token_model=token_model)
    rollout_fn, chunked_rollout, _ = T.make_rollout(
        cfg, length, opponent="heuristic", blind=blind,
        token_model=token_model, gather_active=gather_active)
    grad = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
    adam_step = jax.jit(T.adam_update)
    key = jax.random.PRNGKey(args.seed)

    def one_iteration(key_in, params_in, opt_in, label):
        """Replicated prod iteration (train.py:2891-2979, single device)."""
        res = {"label": label}
        key_in, k_roll = jax.random.split(key_in)
        traj, t_roll = timed(
            lambda: chunked_rollout(params_in, state0, tables, k_roll))
        res["rollout_collect_s"] = t_roll
        batch, t_prep = timed(lambda: T.prepare_batch(
            traj, cfg, gather_active=gather_active))
        res["prepare_batch_s"] = t_prep
        # --- learner: train.py minibatch branch (:2921-2931) or legacy ---
        t0 = time.perf_counter()
        n_steps = 0
        params_cur, opt_cur = params_in, opt_in
        key_cur = key_in
        n0 = int(batch["obs"].shape[0]) if not token_model else int(
            batch["valid"].shape[0])
        # Token mode at the entry minibatch (16384) OOMs on a 7.7GiB CPU
        # host (one grad alloc of 24,594,874,368 bytes, measured w50):
        # --minibatch-token (default 1024) keeps row-epochs identical
        # (every padded row still processed `epochs` times) at the cost
        # of more launches; disclosed deviation, legacy keeps 16384.
        eff_mb = args.minibatch_token if token_model else args.minibatch
        res["effective_minibatch"] = eff_mb
        if eff_mb > 0:
            for _ep in range(args.epochs):
                key_cur, k_perm = jax.random.split(key_cur)
                perm = jax.random.permutation(k_perm, n0)
                shuffled = jax.tree_util.tree_map(lambda x: x[perm], batch)
                for s in range(0, n0, eff_mb):
                    mb = T._slice_single_minibatch(
                        shuffled, s, eff_mb, pad_tail=gather_active)
                    t_s = time.perf_counter()
                    (loss, aux), grads = grad(params_cur, mb)
                    sync_tree(loss)
                    params_cur, opt_cur = adam_step(params_cur, grads,
                                                    opt_cur, lr=args.lr)
                    sync_tree(params_cur)
                    res.setdefault("learner_step_s", []).append(
                        time.perf_counter() - t_s)
                    n_steps += 1
        else:
            for _ep in range(args.epochs):
                t_s = time.perf_counter()
                (loss, aux), grads = grad(params_cur, batch)
                sync_tree(loss)
                params_cur, opt_cur = adam_step(params_cur, grads, opt_cur,
                                                 lr=args.lr)
                sync_tree(params_cur)
                res.setdefault("learner_step_s", []).append(
                    time.perf_counter() - t_s)
                n_steps += 1
        res["learner_update_s"] = time.perf_counter() - t0
        res["learner_steps"] = n_steps
        res["batch_rows"] = n0
        # active ratios from the (padded) trajectory + flattened batch
        T_steps, B = traj["team"].shape
        sim_steps = int(np.asarray(traj["sim_steps"])) \
            if "sim_steps" in traj else T_steps
        valid = int(np.asarray(batch["valid"]).sum())
        learned = int(np.asarray(traj["learned"]).sum())
        done_before = int(np.asarray(traj["done_before"]).sum())
        res.update({
            "T_padded": T_steps, "B": B, "sim_steps": sim_steps,
            "padded_slots": T_steps * B,
            "executed_slots": sim_steps * B,
            "active_valid": valid, "learned": learned,
            "done_before": done_before,
            "active_ratio_padded": valid / float(T_steps * B),
            "active_ratio_executed": valid / float(max(1, sim_steps * B)),
            "executed_ratio": sim_steps / float(T_steps),
        })
        log(f"[{label}] rollout={t_roll:.3f}s prepare={t_prep:.3f}s "
            f"learner={res['learner_update_s']:.3f}s steps={n_steps} "
            f"T={T_steps} sim={sim_steps} valid={valid} "
            f"active/padded={res['active_ratio_padded']:.3f}")
        return res, params_cur, opt_cur, key_cur, traj, batch

    # Warmup iteration: compiles rollout scan + grad + adam (untimed ledger).
    log(f"[{mode}] warmup iteration (compile excluded from timers)...")
    t_w0 = time.perf_counter()
    warm_res, params, opt, key, _, _ = one_iteration(
        key, params, opt, f"{mode}-warmup")
    warm_wall = time.perf_counter() - t_w0
    log(f"[{mode}] warmup wall (compile+exec): {warm_wall:.2f}s")

    # Timed iteration.
    timed_res, params, opt, key, traj, batch = one_iteration(
        key, params, opt, f"{mode}-timed")

    # --- single-step microbenches (jitted components, initial state) ---
    log(f"[{mode}] microbenches (per micro-step, B={args.B}):")
    key_m = jax.random.PRNGKey(args.seed + 12345)
    pre = T._heuristic_precompute(tables)
    sync_tree(pre)
    masks0 = action_masks(state0, tables, cfg)

    def f_observe():
        o, g, am = observe(state0, tables, cfg, blind=blind)
        m = action_masks(state0, tables, cfg)
        return o, g, am, m["move"]
    comp = {"observe_masks": microbench("observe+action_masks", f_observe,
                                        args.micro_reps)}
    if token_model:
        def f_tok():
            return token_builder.build_tokens_from_state(state0, tables, cfg)
        comp["token_builder"] = microbench("token_builder", f_tok,
                                           args.micro_reps)
        toks0 = f_tok()
        sync_tree(toks0)

        def f_policy():
            return T._token_policy_logits(params, toks0, state0, cfg)
    else:
        _, _, amask0 = observe(state0, tables, cfg, blind=blind)

        def f_policy():
            return T._policy_logits(params, obs0, glob0, amask0, state0, cfg)
    comp["policy_forward"] = microbench("policy_forward", f_policy,
                                        args.micro_reps)
    logits0 = f_policy()
    sync_tree(logits0)
    acts0 = sample_actions(key_m, logits0, masks0, cfg)
    sync_tree(acts0)

    def f_step():
        return step(state0, acts0, tables, cfg, key=key_m)
    comp["env_step"] = microbench("env_step", f_step, args.micro_reps)

    def f_opp():
        other, _ = T._opponent_actions(state0, tables, cfg, "heuristic",
                                       key_m, masks=masks0, precomputed=pre)
        return other["move"]
    comp["opponent_heuristic"] = microbench("opponent_heuristic", f_opp,
                                            args.micro_reps)

    sim = timed_res["sim_steps"]
    scaled = {k: v * sim for k, v in comp.items()}
    roll_total = timed_res["rollout_collect_s"]
    resid = roll_total - sum(scaled.values())
    bucket_b = scaled["policy_forward"]
    bucket_c = scaled["env_step"] + scaled["observe_masks"] \
        + scaled.get("token_builder", 0.0)
    iter_total = roll_total + timed_res["prepare_batch_s"] \
        + timed_res["learner_update_s"]
    log(f"[{mode}] sim_steps={sim} rollout_total={roll_total:.3f}s "
        f"scaled sum={sum(scaled.values()):.3f}s residual={resid:.3f}s "
        f"({100*resid/max(roll_total,1e-9):.1f}% of rollout)")
    for k, v in scaled.items():
        log(f"  scaled[{k}]={v:.3f}s ({100*v/max(iter_total,1e-9):.1f}% of iter)")

    # Partial flush: a hard timeout during eval/microbenches must not
    # lose the timed iteration (token warmup alone measured 540s).
    if args.out:
        Path(args.out).write_text(json.dumps({
            "partial_mode": mode, "timed": timed_res,
            "iteration_total_s": iter_total,
            "pct_of_iteration": {
                "learner_update": 100 * timed_res["learner_update_s"] / iter_total,
                "prepare_batch": 100 * timed_res["prepare_batch_s"] / iter_total,
                "rollout_collect_total": 100 * roll_total / iter_total,
                "bucket_b_policy_forward_est": 100 * bucket_b / iter_total,
                "bucket_c_env_observe_est": 100 * bucket_c / iter_total,
                "rollout_residual": 100 * resid / iter_total},
            "microbench_per_step_s": comp,
            "microbench_scaled_by_sim_steps_s": scaled,
            "rollout_residual_s": resid,
            "warmup_wall_s": warm_wall, "warmup": warm_res},
            indent=2, default=str), encoding="utf-8")
        log(f"[{mode}] partial JSON written to {args.out}")

    # --- eval, separate line (first call: includes its own scan compile) ---
    eval_s = None
    if not args.no_eval:
        eval_fn = T.make_eval_chunked_rollout(
            cfg, length, opponent="heuristic", blind=blind,
            token_model=token_model)
        key, k_eval = jax.random.split(key)
        _, eval_s = timed(lambda: eval_fn(params, state0, tables, k_eval))
        log(f"[{mode}] eval_first_call_incl_compile_s={eval_s:.3f} "
            f"(separate, excluded from iteration buckets)")

    out = {
        "mode": mode, "token_model": token_model, "B": args.B,
        "cfg": {"max_rounds": args.max_rounds, "length_T": length,
                "n_actors": cfg.n_actors, "sequential": True,
                "epochs": args.epochs, "minibatch": args.minibatch,
                "minibatch_token": args.minibatch_token,
                "gather_active": gather_active,
                "ent_coef": args.ent_coef, "lr": args.lr,
                "opponent": "heuristic", "pbrs": False},
        "warmup_wall_s": warm_wall, "warmup": warm_res,
        "timed": timed_res,
        "iteration_total_s": iter_total,
        "pct_of_iteration": {
            "learner_update": 100 * timed_res["learner_update_s"] / iter_total,
            "prepare_batch": 100 * timed_res["prepare_batch_s"] / iter_total,
            "rollout_collect_total": 100 * roll_total / iter_total,
            "bucket_b_policy_forward_est": 100 * bucket_b / iter_total,
            "bucket_c_env_observe_est": 100 * bucket_c / iter_total,
            "rollout_residual": 100 * resid / iter_total,
        },
        "microbench_per_step_s": comp,
        "microbench_scaled_by_sim_steps_s": scaled,
        "rollout_residual_s": resid,
        "eval_first_call_incl_compile_s": eval_s,
    }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=DEFAULT_PACK)
    p.add_argument("--B", type=int, default=32)
    p.add_argument("--modes", default="legacy,token",
                   help="comma list: legacy, token")
    p.add_argument("--max-rounds", type=int, default=60)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=16384,
                   help="entry default; 0 = legacy full-batch epochs")
    p.add_argument("--minibatch-token", type=int, default=1024,
                   help="token-mode minibatch (16384 OOMs on CPU hosts; "
                        "see run_mode)")
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--micro-reps", type=int, default=8)
    p.add_argument("--gather-active", action="store_true",
                   help="thread gather_active=True into make_rollout + "
                        "prepare_batch (explicit kwarg, mirrors train.py) "
                        "and pad_tail in the replicated minibatch slice")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--out", default="", help="JSON results path")
    args = p.parse_args()
    if not Path(args.data).is_file():
        raise SystemExit(f"BLOCKED: pack not found: {args.data}")
    log(f"devices={jax.local_devices()} B={args.B} "
        f"modes={args.modes} pack={args.data}")
    results = {"args": vars(args), "static": static_survey(), "modes": []}
    log(f"static sync counts: {json.dumps(results['static']['sync_counts'])}")
    log(f"jit/pmap sites: {len(results['static']['jit_pmap_sites'])} "
        f"(see JSON)")
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        results["modes"].append(run_mode(mode, args))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, default=str),
                                  encoding="utf-8")
        log(f"wrote {args.out}")
    log("=== SUMMARY ===")
    for m in results["modes"]:
        pct = m["pct_of_iteration"]
        log(f"{m['mode']}: iter={m['iteration_total_s']:.2f}s "
            f"learner={pct['learner_update']:.1f}% "
            f"rollout={pct['rollout_collect_total']:.1f}% "
            f"(policy={pct['bucket_b_policy_forward_est']:.1f}% "
            f"env/obs={pct['bucket_c_env_observe_est']:.1f}% "
            f"residual={pct['rollout_residual']:.1f}%) "
            f"prepare={pct['prepare_batch']:.1f}% "
            f"active/padded={m['timed']['active_ratio_padded']:.3f} "
            f"active/exec={m['timed']['active_ratio_executed']:.3f} "
            f"eval1st={m['eval_first_call_incl_compile_s']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
