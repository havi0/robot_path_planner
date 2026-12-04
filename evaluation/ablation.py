"""Ablation study for the policy upgrade (leave-one-out design, 5 training seeds per configuration).

  baseline         the original setup (memoryless Double DQN, random maps only)
  full             every improvement switched on
  full - X         full with one improvement removed, to measure what X contributes

Every trained model (best checkpoint by validation; the benchmark is never used for selection)
is evaluated on the shared benchmark (45 unseen scenarios x 2 = 90 episodes) under:
  raw        policy alone, no shield            -> the project's validation criterion
  shield     policy + safety shield
  recovery   policy + stuck-recovery, no shield
  latency    raw, with 0.10 s command delay and 0.08 s motor lag (robustness to the Wi-Fi robot)

    python -m evaluation.ablation run   [--configs ...] [--seeds 0 1 2 3 4] [--workers 10] [--steps 250000]
    python -m evaluation.ablation report

Resumable: a run whose result.json exists is skipped.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.environ.get("ABLATION_ROOT", "runs/ablation")
COMMON = ["training.eval_episodes=60", "training.validation_scenarios_per_type=3",
          "training.selection_collision_weight=2.0"]
FULL = {
    "dueling": ["dqn.dueling=true"],
    "per": ["dqn.prioritized_replay=true"],
    "nstep": ["dqn.n_step=3"],
    "memory": ["dqn.frame_stack=3", "dqn.progress_memory=true"],
    "mix": ["training.scenario_mix.p_scenario=0.5"],
    "lag": ["randomization.cmd_latency_s=[0.0, 0.12]", "randomization.motor_tau_s=[0.0, 0.12]"],
    "sectormin": ["sensor.sector_min=true"],
}
LABELS = {"dueling": "dueling heads", "per": "prioritized replay", "nstep": "3-step returns",
          "memory": "observation memory", "mix": "scenario-type training mix", "lag": "delay + motor-lag randomisation",
          "sectormin": "sector-minimum LiDAR beams"}


def configs():
    out = {"baseline": [], "full": COMMON + [o for v in FULL.values() for o in v]}
    for k in FULL:
        out[f"full-{k}"] = COMMON + [o for kk, v in FULL.items() if kk != k for o in v]
    return out


CONDITIONS = {
    "raw": {"shield": False, "policy": "dqn"},
    "shield": {"shield": True, "policy": "dqn"},
    "recovery": {"shield": False, "policy": "dqn_recovery"},
    "latency": {"shield": False, "policy": "dqn", "cmd_latency": 0.10, "motor_tau": 0.08},
}


def run_one(name, overrides, seed, steps):
    """Train one configuration/seed and evaluate its best checkpoint. Runs in a worker process."""
    import torch
    from config import load_config
    from evaluation.benchmark import evaluate_on_benchmark, save_json
    from evaluation.evaluate import load_dqn
    from training.train_dqn import DQNTrainer
    torch.set_num_threads(1)
    run_dir = os.path.join(ROOT, name, f"s{seed}")
    res_path = os.path.join(run_dir, "result.json")
    if os.path.exists(res_path):
        return json.load(open(res_path))
    cfg = load_config(overrides=overrides + [f"training.total_steps={steps}", f"training.seed={seed}"])
    t0 = time.perf_counter()
    trainer = DQNTrainer(cfg, run_dir=run_dir, quiet=True)
    best = trainer.train()
    train_s = time.perf_counter() - t0
    agent, acfg = load_dqn(best)
    base = load_config()
    evals = {}
    for cname, c in CONDITIONS.items():
        cond = {k: v for k, v in c.items() if k != "policy"}
        r = evaluate_on_benchmark(base, c["policy"], agent, acfg, conditions=cond)
        evals[cname] = {k: r[k] for k in ("episodes", "success", "collision", "timeout", "collision_causes", "by_type")}
    best_eval = torch.load(best, map_location="cpu", weights_only=True)
    out = {"config": name, "seed": seed, "overrides": overrides, "steps": steps, "train_seconds": round(train_s),
           "best_checkpoint": best, "best_step": best_eval.get("total_steps"), "validation": best_eval.get("eval"),
           "mix_counts": trainer.mixer.counts if trainer.mixer else None, "benchmark": evals}
    save_json(out, res_path)
    return out


def prebuild_pool():
    from config import load_config
    from training.mix import EpisodeMixer
    cfg = load_config(overrides=["training.scenario_mix.p_scenario=0.5"])
    EpisodeMixer(cfg, 0)          # builds and caches the training scenario pool once


def cmd_run(args):
    cfgs = configs()
    names = args.configs or list(cfgs)
    prebuild_pool()
    jobs = [(n, cfgs[n], s) for s in args.seeds for n in names]       # seed-major: every config progresses evenly
    todo = [j for j in jobs if not os.path.exists(os.path.join(ROOT, j[0], f"s{j[2]}", "result.json"))]
    print(f"{len(jobs)} runs, {len(todo)} to do, {args.workers} workers, {args.steps} steps each", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, n, o, s, args.steps): (n, s) for n, o, s in todo}
        for i, f in enumerate(as_completed(futs), 1):
            n, s = futs[f]
            try:
                r = f.result()
                b = r["benchmark"]["raw"]
                print(f"[{i}/{len(todo)} {time.perf_counter() - t0:5.0f}s] {n:16s} s{s}  raw success "
                      f"{b['success']['rate']:.2f} collision {b['collision']['rate']:.2f}", flush=True)
            except Exception as e:  # keep the rest of the study running
                print(f"[{i}/{len(todo)}] {n} s{s} FAILED: {e!r}", flush=True)
    cmd_report(args)


# ------------------------------------------------------------------ report
def _mean_ci(xs):
    import numpy as np
    from scipy import stats
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 2:
        return float(xs.mean()) if len(xs) else float("nan"), float("nan")
    return float(xs.mean()), float(stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / math.sqrt(len(xs)))


def cmd_report(args=None):
    from scipy import stats
    from config import load_config
    from evaluation.benchmark import check_validation, rate, save_json
    vcfg = load_config().validation
    results = {}
    for name in configs():
        d = os.path.join(ROOT, name)
        if not os.path.isdir(d):
            continue
        rs = [json.load(open(os.path.join(d, s, "result.json"))) for s in sorted(os.listdir(d))
              if os.path.exists(os.path.join(d, s, "result.json"))]
        if rs:
            results[name] = rs
    if not results:
        print("no results yet")
        return
    summary = {}
    for name, rs in results.items():
        row = {"seeds": [r["seed"] for r in rs]}
        for c in CONDITIONS:
            per_s = [r["benchmark"][c]["success"]["rate"] for r in rs]
            per_c = [r["benchmark"][c]["collision"]["rate"] for r in rs]
            k_s = sum(r["benchmark"][c]["success"]["k"] for r in rs)
            k_c = sum(r["benchmark"][c]["collision"]["k"] for r in rs)
            n = sum(r["benchmark"][c]["episodes"] for r in rs)
            row[c] = {"pooled_success": rate(k_s, n), "pooled_collision": rate(k_c, n),
                      "seed_success": _mean_ci(per_s), "seed_collision": _mean_ci(per_c),
                      "per_seed_success": per_s, "per_seed_collision": per_c}
        row["validated_seeds"] = [r["seed"] for r in rs if check_validation(
            {"episodes": r["benchmark"]["raw"]["episodes"], "success": r["benchmark"]["raw"]["success"],
             "collision": r["benchmark"]["raw"]["collision"]}, vcfg)["passed"]]
        summary[name] = row

    def welch(a, b, metric):
        if a not in summary or b not in summary or len(summary[a]["seeds"]) < 2 or len(summary[b]["seeds"]) < 2:
            return None
        x, y = summary[a]["raw"][f"per_seed_{metric}"], summary[b]["raw"][f"per_seed_{metric}"]
        return float(stats.ttest_ind(x, y, equal_var=False).pvalue)

    def cell(r):
        return f"{r['rate']:.1%} [{r['ci_low']:.1%}–{r['ci_high']:.1%}]"

    def mc(t):
        m, h = t
        return f"{m:.1%} ± {h:.1%}" if not math.isnan(h) else f"{m:.1%}"

    best_name = max(summary, key=lambda k: summary[k]["raw"]["pooled_success"]["rate"] - 2 * summary[k]["raw"]["pooled_collision"]["rate"])
    lines = ["# Policy upgrade: ablation study", "",
             "Each configuration trained with 5 seeds x 250k steps; best checkpoint chosen on validation maps and "
             "validation scenarios (never the benchmark). Evaluated on the shared benchmark: 45 unseen scenarios x 2 repeats "
             "= 90 episodes per model, sensor noise 0.02 m, motion noise 0.05. Pooled rates use 95% Wilson intervals over all "
             "seeds' episodes; 'per seed' is the mean across seeds ± 95% t-interval.",
             f"Generated by `python -m evaluation.ablation report` on {time.strftime('%Y-%m-%d %H:%M')}.", "",
             "## Policy alone (no shield): the validation condition", "",
             "| Configuration | Seeds | Success (pooled) | Collision (pooled) | Success per seed | Collision per seed | Seeds passing validation |",
             "|---|---|---|---|---|---|---|"]
    order = ["baseline", "full"] + [k for k in summary if k.startswith("full-")]
    for name in [n for n in order if n in summary]:
        s = summary[name]
        lab = name if name in ("baseline", "full") else f"full without {LABELS[name[5:]]}"
        lines.append(f"| {lab} | {len(s['seeds'])} | {cell(s['raw']['pooled_success'])} | {cell(s['raw']['pooled_collision'])} | "
                     f"{mc(s['raw']['seed_success'])} | {mc(s['raw']['seed_collision'])} | {len(s['validated_seeds'])}/{len(s['seeds'])} |")
    lines += ["", "## Other conditions (pooled over seeds)", "",
              "| Configuration | + shield: success / collision | + recovery: success / collision | delay 0.10 s + lag 0.08 s: success / collision |",
              "|---|---|---|---|"]
    for name in [n for n in order if n in summary]:
        s = summary[name]
        f = lambda c: f"{s[c]['pooled_success']['rate']:.1%} / {s[c]['pooled_collision']['rate']:.1%}"  # noqa: E731
        lines.append(f"| {name} | {f('shield')} | {f('recovery')} | {f('latency')} |")
    lines += ["", "## Significance (Welch t-test across seeds, policy alone)", ""]
    if "full" in summary and "baseline" in summary:
        lines.append(f"* full vs baseline: success p = {welch('full', 'baseline', 'success'):.3g}, "
                     f"collision p = {welch('full', 'baseline', 'collision'):.3g}")
    for name in [n for n in order if n.startswith("full-") and n in summary]:
        ps, pc = welch("full", name, "success"), welch("full", name, "collision")
        if ps is not None:
            d_s = summary["full"]["raw"]["seed_success"][0] - summary[name]["raw"]["seed_success"][0]
            d_c = summary["full"]["raw"]["seed_collision"][0] - summary[name]["raw"]["seed_collision"][0]
            lines.append(f"* removing {LABELS[name[5:]]}: success {-d_s:+.1%} (p = {ps:.3g}), collision {-d_c:+.1%} (p = {pc:.3g})")
    lines += ["", "With 5 seeds per configuration, only large effects reach p < 0.05; a non-significant difference means "
              "the evidence is insufficient, not that the component has no effect.", "",
              "## Per scenario type (policy alone, pooled over seeds)", ""]
    types = list(results[next(iter(results))][0]["benchmark"]["raw"]["by_type"])
    lines.append("| Configuration | " + " | ".join(t.replace("_", " ") for t in types) + " |")
    lines.append("|---|" + "---|" * len(types))
    for name in [n for n in ("baseline", "full", best_name) if n in summary][:3]:
        rs = results[name]
        cells = []
        for t in types:
            k = sum(r["benchmark"]["raw"]["by_type"][t]["success"]["k"] for r in rs)
            n = sum(r["benchmark"]["raw"]["by_type"][t]["success"]["n"] for r in rs)
            kc = sum(r["benchmark"]["raw"]["by_type"][t]["collision"]["k"] for r in rs)
            cells.append(f"{k / n:.0%} ({kc / n:.0%} coll.)")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    os.makedirs("results", exist_ok=True)
    open("results/ablation.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    save_json({"summary": summary, "runs": results, "best_config": best_name}, "results/ablation.json")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--configs", nargs="*")
    r.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    r.add_argument("--steps", type=int, default=250_000)
    r.set_defaults(func=cmd_run)
    sub.add_parser("report").set_defaults(func=cmd_report)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
