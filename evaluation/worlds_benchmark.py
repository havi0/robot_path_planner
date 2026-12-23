"""3D Worlds benchmark: does a cheap depth camera close the 2D LiDAR's blind spots?

Every real-life place x difficulty x fresh seed is driven by the deployed system (trained DQN +
recovery + safety shield + route guide + bumper) twice on the identical world: LiDAR only, and
LiDAR + camera assist (depth points inside the robot's height feed the safety shield only).
Collisions are split into "seen" (the LiDAR could see the obstacle) and blind spots: above the
scan plane, below it, or glass. Rates come with Wilson 95% intervals.

    python -m evaluation.worlds_benchmark [--seeds 20] [--places a b] [--difficulties easy normal hard]
                                          [--workers 6] [--out results/worlds.json]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEED_BASE = 8_000_000            # fresh: no training, tuning or other study uses these seeds
CONDITIONS = ("lidar", "lidar+camera")
BLIND = ("above", "below", "glass")


def run_block(model, place, difficulty, seeds):
    """All seeds of one place/difficulty, both conditions. Returns per-episode records."""
    import copy

    import torch
    from backends.simulation_backend import SimulationBackend
    from config import load_config
    from evaluation.evaluate import dqn_method, enable_bumper, load_dqn, run_episode, with_recovery
    from safety.modes import DEFAULT_SIM, apply_mode
    from scenarios.places import generate_place
    torch.set_num_threads(1)
    cfg = copy.deepcopy(load_config())
    apply_mode(cfg.safety, DEFAULT_SIM)
    bcfg = enable_bumper(cfg)
    agent, tcfg = load_dqn(model)
    method = with_recovery(dqn_method(agent), tcfg, escape="open_space")
    out = []
    for seed in seeds:
        for cond in CONDITIONS:
            w = generate_place(place, seed, difficulty, robot_radius=cfg.robot.radius)   # fresh copy per run
            b = SimulationBackend(bcfg)
            b.camera_assist = cond == "lidar+camera"
            ep = run_episode(cfg, method, seed, use_safety=True, world=w, obs_cfg=tcfg, route=True, bumper=True, backend=b)
            ci = b.collision_info or {}
            out.append({"place": place, "difficulty": difficulty, "seed": seed, "condition": cond, "outcome": ep.outcome,
                        "steps": ep.steps, "blind_spot": ci.get("blind_spot") if ep.outcome == "collision" else None})
    return out


def _stats(eps):
    from evaluation.metrics import wilson_interval
    n = len(eps)
    k = lambda o: sum(e["outcome"] == o for e in eps)
    succ, coll = k("success"), k("collision")
    blind = {b: sum(e["blind_spot"] == b for e in eps) for b in BLIND}
    return {"n": n, "success": succ / n if n else 0.0, "success_ci": list(wilson_interval(succ, n)),
            "collision": coll / n if n else 0.0, "collision_ci": list(wilson_interval(coll, n)),
            "timeout": k("timeout") / n if n else 0.0,
            "seen": coll - sum(blind.values()), "blind_spot": blind}


def summarise(records, cfg):
    rows = []
    keys = sorted({(r["place"], r["difficulty"]) for r in records}, key=lambda t: (t[0], ["easy", "normal", "hard"].index(t[1])))
    for place, diff in keys:
        for cond in CONDITIONS:
            eps = [r for r in records if r["place"] == place and r["difficulty"] == diff and r["condition"] == cond]
            rows.append({"place": place, "difficulty": diff, "condition": cond, **_stats(eps)})
    summary = {c: _stats([r for r in records if r["condition"] == c]) for c in CONDITIONS}
    return {"config": cfg, "rows": rows, "summary": summary, "episodes": records}


def main(argv=None):
    from scenarios.places import PLACES
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/dqn.pt")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--places", nargs="*", default=None)
    p.add_argument("--difficulties", nargs="*", default=["easy", "normal", "hard"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="results/worlds.json")
    a = p.parse_args(argv)
    places = a.places or list(PLACES)
    seeds = [SEED_BASE + i for i in range(a.seeds)]
    jobs = [(a.model, pl, d, seeds) for pl in places for d in a.difficulties]
    t0 = time.time()
    records = []
    if a.workers <= 1:
        for j in jobs:
            records += run_block(*j)
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(run_block, *zip(*jobs)):
                records += r
    cfg = {"model": a.model, "seeds": a.seeds, "seed_base": SEED_BASE, "places": places, "difficulties": a.difficulties,
           "system": "DQN + recovery + shield + route guide + bumper", "seconds": round(time.time() - t0, 1)}
    doc = summarise(records, cfg)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    for c in CONDITIONS:
        s = doc["summary"][c]
        print(f"{c:13s} n={s['n']:4d} success {s['success']:.1%} [{s['success_ci'][0]:.1%}, {s['success_ci'][1]:.1%}]  "
              f"collision {s['collision']:.1%}  seen {s['seen']}  blind {s['blind_spot']}")
    return doc


if __name__ == "__main__":
    main()
