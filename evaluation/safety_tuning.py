"""Safety tuning of the best ablation configuration (policy alone, no shield).

Goal: bring the policy-alone collision rate under 5 % without losing success.
Most remaining collisions in the best configuration ("full-sectormin") are the robot clipping an
obstacle beside it, so two changes are tested, each with 5 training seeds:

  safe-select   best configuration, checkpoint chosen with a stronger collision weight
  safe-reward   safe-select + a stronger, wider proximity penalty (keep side clearance)
  safe-reward2  an even stronger, wider proximity penalty

Same training budget, benchmark and conditions as evaluation.ablation (results land next to it).

    python -m evaluation.safety_tuning run [--configs ...] [--seeds 0 1 2 3 4] [--workers 5]
    python -m evaluation.safety_tuning report
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import ablation  # noqa: E402

BEST = ablation.configs()["full-sectormin"]
SELECT = [o for o in BEST if not o.startswith("training.selection_collision_weight")] + \
    ["training.selection_collision_weight=4.0"]
CONFIGS = {
    "safe-select": SELECT,
    "safe-reward": SELECT + ["reward.proximity_penalty=-0.2", "reward.proximity_threshold=0.40"],
    "safe-reward2": SELECT + ["reward.proximity_penalty=-0.3", "reward.proximity_threshold=0.45"],
}


def cmd_run(args):
    names = args.configs or list(CONFIGS)
    ablation.prebuild_pool()
    jobs = [(n, CONFIGS[n], s) for s in args.seeds for n in names]
    todo = [j for j in jobs if not os.path.exists(os.path.join(ablation.ROOT, j[0], f"s{j[2]}", "result.json"))]
    print(f"{len(jobs)} runs, {len(todo)} to do, {args.workers} workers, {args.steps} steps", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(ablation.run_one, n, o, s, args.steps): (n, s) for n, o, s in todo}
        for i, f in enumerate(as_completed(futs), 1):
            n, s = futs[f]
            try:
                b = f.result()["benchmark"]["raw"]
                print(f"[{i}/{len(todo)} {time.perf_counter() - t0:5.0f}s] {n:12s} s{s}  raw success "
                      f"{b['success']['rate']:.3f} collision {b['collision']['rate']:.3f}", flush=True)
            except Exception as e:
                print(f"[{i}/{len(todo)}] {n} s{s} FAILED: {e!r}", flush=True)
    cmd_report(args)


def _pooled(name):
    rs = []
    for s in range(10):
        p = os.path.join(ablation.ROOT, name, f"s{s}", "result.json")
        if os.path.exists(p):
            rs.append(json.load(open(p)))
    return rs


def cmd_report(args=None):
    from evaluation.metrics import wilson_interval as wilson
    lines = ["| Configuration | Seeds | Success (pooled) | Collision (pooled) | + shield: success / collision |",
             "|---|---|---|---|---|"]
    for name in ["full-sectormin"] + list(CONFIGS):
        rs = _pooled(name)
        if not rs:
            continue
        tot = lambda cond, m: (sum(r["benchmark"][cond][m]["k"] for r in rs), sum(r["benchmark"][cond][m]["n"] for r in rs))
        ks, n = tot("raw", "success"); kc, _ = tot("raw", "collision")
        ss, sn = tot("shield", "success"); sc, _ = tot("shield", "collision")
        lo, hi = wilson(ks, n); clo, chi = wilson(kc, n)
        lines.append(f"| {name} | {len(rs)} | {ks / n:.1%} [{lo:.1%}–{hi:.1%}] | {kc / n:.1%} [{clo:.1%}–{chi:.1%}] | "
                     f"{ss / sn:.1%} / {sc / sn:.1%} |")
        lines.append("|  per seed | | " + ", ".join(f"{r['benchmark']['raw']['success']['rate']:.0%}" for r in rs) +
                     " | " + ", ".join(f"{r['benchmark']['raw']['collision']['rate']:.1%}" for r in rs) + " | |")
    text = "# Safety tuning (policy alone)\n\n" + "\n".join(lines) + "\n"
    print(text)
    summary = {}
    for name in ["full-sectormin"] + list(CONFIGS):
        rs = _pooled(name)
        if not rs:
            continue
        summary[name] = {"seeds": [r["seed"] for r in rs]}
        for cond in ("raw", "shield"):
            summary[name][cond] = {}
            for m in ("success", "collision"):
                k = sum(r["benchmark"][cond][m]["k"] for r in rs)
                n = sum(r["benchmark"][cond][m]["n"] for r in rs)
                lo, hi = wilson(k, n)
                summary[name][cond]["pooled_" + m] = {"k": k, "n": n, "rate": k / n, "ci_low": lo, "ci_high": hi}
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "safety_tuning.json")
    json.dump({"configs": {k: v for k, v in CONFIGS.items()}, "summary": summary}, open(out, "w"), indent=1)
    return text


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--configs", nargs="*")
    r.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    r.add_argument("--workers", type=int, default=5)
    r.add_argument("--steps", type=int, default=250000)
    sub.add_parser("report")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
