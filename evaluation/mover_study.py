"""Moving-obstacle training study (roadmap M2).

Reference = the best ablation configuration ("full without sector-minimum beams"). Two variants:
    movers           reference + 0-3 extra moving obstacles per training episode (half aimed
                     across the robot's path or at it, speed 0.1-0.35 m/s)
    movers+features  as `movers`, and the observation also carries the position and velocity of
                     the 2 nearest tracked movers within 2 m (sensor.mover_slots=2)

Every model gets the static benchmark (same as the ablation) and the moving-obstacle benchmark
(evaluation.dynamic_benchmark: 40 unseen maps x 1/2/3 movers, 4 shield settings). Resumable.

    python -m evaluation.mover_study run [--seeds 0 1 2 3 4] [--workers 10]
    python -m evaluation.mover_study report
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import ablation  # noqa: E402

ROOT = os.environ.get("MOVER_STUDY_ROOT", "runs/mover_study")
REF_ROOT = os.environ.get("ABLATION_ROOT", "runs/ablation")
REF = ablation.configs()["full-sectormin"]
MOVERS = ["randomization.moving_obstacles=[0, 3]", "randomization.moving_obstacle_speed=[0.1, 0.35]",
          "randomization.p_targeted_mover=0.5"]
CONFIGS = {"movers": REF + MOVERS, "movers+features": REF + MOVERS + ["sensor.mover_slots=2"]}
LABELS = {"reference": "reference (no movers in training)", "movers": "+ movers in training",
          "movers+features": "+ movers in training + mover features"}


def dynamic_eval(model, out):
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    from evaluation.dynamic_benchmark import SHIELDS, run_block
    blocks = [run_block("dqn_recovery", sh, k, model, 40) for sh in SHIELDS for k in (1, 2, 3)]
    rows = {}
    for sh in SHIELDS:
        bs = [b for b in blocks if b["shield"] == sh]
        rows[sh] = {str(b["movers"]): b["outcomes"] for b in bs}
    json.dump(rows, open(out + ".json", "w"))
    return rows


def job(name, seed, steps):
    if name == "reference":
        run_dir = os.path.join(REF_ROOT, "full-sectormin", f"s{seed}")
        res = json.load(open(os.path.join(run_dir, "result.json")))
    else:
        ablation.ROOT = ROOT
        res = ablation.run_one(name, CONFIGS[name], seed, steps)
        run_dir = os.path.join(ROOT, name, f"s{seed}")
    os.makedirs(os.path.join(ROOT, "dynamic"), exist_ok=True)
    dyn = dynamic_eval(os.path.join(run_dir, "best.pt"), os.path.join(ROOT, "dynamic", f"{name}_s{seed}"))
    return {"name": name, "seed": seed, "static": res["benchmark"], "dynamic": dyn}


def cmd_run(a):
    ablation.prebuild_pool()
    names = ["movers", "movers+features", "reference"]
    jobs = [(n, s) for n in names for s in a.seeds]
    t0 = time.perf_counter()
    print(f"{len(jobs)} jobs, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job, n, s, a.steps): (n, s) for n, s in jobs}
        for f in as_completed(futs):
            n, s = futs[f]
            try:
                r = f.result()
                d = r["dynamic"]["none"]
                c = sum(o.count("collision") for o in d.values()) / sum(len(o) for o in d.values())
                print(f"[{time.perf_counter() - t0:5.0f}s] {n:16s} s{s} movers, policy alone: collision {c:.1%}", flush=True)
            except Exception as e:
                print(f"{n} s{s} FAILED: {e!r}", flush=True)
    cmd_report(a)


def cmd_report(a=None):
    import numpy as np
    from evaluation.benchmark import rate
    from evaluation.dynamic_benchmark import SHIELDS
    rows = []
    for name in ["reference", "movers", "movers+features"]:
        dyn, stat = [], []
        for f in sorted(os.listdir(os.path.join(ROOT, "dynamic"))):
            if f.rsplit("_s", 1)[0] == name:
                dyn.append(json.load(open(os.path.join(ROOT, "dynamic", f))))
        base = os.path.join(REF_ROOT, "full-sectormin") if name == "reference" else os.path.join(ROOT, name)
        for s in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            p = os.path.join(base, s, "result.json")
            if os.path.exists(p):
                stat.append(json.load(open(p))["benchmark"]["raw"])
        if dyn:
            rows.append((name, dyn, stat))

    def pooled(dyn, sh, k=None):
        outs = [o for d in dyn for kk, v in d[sh].items() if k is None or kk == str(k) for o in v]
        return rate(outs.count("collision"), len(outs)), rate(outs.count("success"), len(outs))

    lines = ["# Moving-obstacle training study", "",
             "Reference = best ablation configuration (full without sector-minimum beams). Pooled over seeds; "
             "moving-obstacle benchmark = 40 unseen maps x 1/2/3 movers per seed (DQN + recovery). "
             "Collision: 95% Wilson interval. M2 target: <= 10% collisions with 1-3 movers. "
             "Generated by `python -m evaluation.mover_study report`.", "",
             "## Moving obstacles", "",
             "| Training | Seeds | Shield | Success | Collision | 1 / 2 / 3 movers |", "|---|---|---|---|---|---|"]
    for name, dyn, _ in rows:
        for sh in SHIELDS:
            if not all(sh in d for d in dyn):
                continue
            c, s = pooled(dyn, sh)
            per = " / ".join(f"{pooled(dyn, sh, k)[0]['rate']:.0%}" for k in (1, 2, 3))
            lines.append(f"| {LABELS[name]} | {len(dyn)} | {sh} | {s['rate']:.1%} | {c['rate']:.1%} "
                         f"[{c['ci_low']:.1%}–{c['ci_high']:.1%}] | {per} |")
    lines += ["", "## Static benchmark (policy alone, no movers) - checks the static skills are not lost", "",
              "| Training | Seeds | Success (mean ± sd) | Collision (mean ± sd) |", "|---|---|---|---|"]
    for name, _, stat in rows:
        if stat:
            sc = np.array([r["success"]["rate"] for r in stat]); co = np.array([r["collision"]["rate"] for r in stat])
            lines.append(f"| {LABELS[name]} | {len(stat)} | {sc.mean():.1%} ± {sc.std(ddof=1) if len(sc) > 1 else 0:.1%} "
                         f"| {co.mean():.1%} ± {co.std(ddof=1) if len(co) > 1 else 0:.1%} |")
    text = "\n".join(lines) + "\n"
    os.makedirs("results", exist_ok=True)
    open("results/mover_study.md", "w", encoding="utf-8").write(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    r.add_argument("--workers", type=int, default=10)
    r.add_argument("--steps", type=int, default=250_000)
    sub.add_parser("report")
    a = p.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    main()
