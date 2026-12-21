"""Confirmation of the safety-tuning result on maps no model or decision has seen.

The safety-tuning configurations were compared on the shared benchmark, so picking the best of them
could flatter it. This re-tests the previous best ("full-sectormin") and the chosen one
("safe-reward2") on fresh maps: policy alone (no shield, no recovery), the nine benchmark map types,
sensor noise 0.02 m, motion noise 0.05, every trained seed of each configuration.

    ABLATION_ROOT=D:/rl-ablation python -m evaluation.safety_confirm [--maps 12] [--workers 6]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.route_study import SEED_BASE  # noqa: E402

ROOT = os.environ.get("ABLATION_ROOT", "runs/ablation")
FRESH_OFFSET = 5_000          # route/bumper studies used maps 0..59 per type; these start far beyond
CONFIGS = ["full-sectormin", "safe-reward2"]


def run_block(model, kind, maps):
    import torch
    from config import load_config
    from evaluation.evaluate import dqn_method, load_dqn, run_episode
    from scenarios.generator import SCENARIO_TYPES, generate_scenario
    torch.set_num_threads(1)
    cfg = load_config()
    agent, tcfg = load_dqn(model)
    method = dqn_method(agent)
    out = []
    for i in range(maps):
        seed = SEED_BASE + list(SCENARIO_TYPES).index(kind) * 10_000 + FRESH_OFFSET + i
        world, _, _ = generate_scenario(kind, seed, robot_radius=cfg.robot.radius)
        ep = run_episode(cfg, method, seed, use_safety=False, world=world, obs_cfg=tcfg,
                         sensor_noise=0.02, motion_noise=0.05)
        out.append(ep.outcome)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maps", type=int, default=12)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="results/safety_confirm.json")
    a = p.parse_args()
    from evaluation.metrics import wilson_interval
    from scenarios.generator import SCENARIO_TYPES
    kinds = [k for k in SCENARIO_TYPES if k != "blocked_shortcut"]
    t0 = time.time()
    jobs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for name in CONFIGS:
            for s in range(10):
                m = os.path.join(ROOT, name, f"s{s}", "best.pt")
                if os.path.exists(m):
                    jobs += [(name, s, k, ex.submit(run_block, m, k, a.maps)) for k in kinds]
        res = {}
        for name, s, k, f in jobs:
            res.setdefault(name, {}).setdefault(k, []).extend(f.result())
    summary = {}
    for name, by in res.items():
        allr = [o for v in by.values() for o in v]
        c = Counter(allr)
        n = len(allr)
        summary[name] = {
            "episodes": n,
            "success": {"k": c["success"], "rate": c["success"] / n, "ci": wilson_interval(c["success"], n)},
            "collision": {"k": c["collision"], "rate": c["collision"] / n, "ci": wilson_interval(c["collision"], n)},
            "by_type": {k: dict(Counter(v)) for k, v in by.items()},
        }
        s, cl = summary[name]["success"], summary[name]["collision"]
        print(f"{name:15s} n={n}  success {s['rate']:.1%} [{s['ci'][0]:.1%}-{s['ci'][1]:.1%}]  "
              f"collision {cl['rate']:.1%} [{cl['ci'][0]:.1%}-{cl['ci'][1]:.1%}]", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"maps_per_type": a.maps, "fresh_offset": FRESH_OFFSET, "seconds": round(time.time() - t0),
               "results": summary}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
