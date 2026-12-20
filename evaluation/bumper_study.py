"""Bumper study: does a robot-vacuum bumper switch (navigation/bumper.py) help the robot stop
being over-cautious, without more crashes?

Same fresh maps as the route guide study (results/route_guide.json), DQN + recovery + the default
shield + route guide, with and without the bumper. A bump is a slow touch on the front bumper
(robot backs off and turns away); a collision is still any faster or non-bumper contact.

    python -m evaluation.bumper_study [--model models/dqn.pt] [--maps 60] [--workers 6]
"""
import argparse
import copy
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.route_study import MOVER_OFFSET, SEED_BASE


def run_block(model, kind, bumper, maps, start=0):
    import torch
    from config import load_config
    from evaluation.evaluate import dqn_method, load_dqn, run_episode, with_recovery
    from safety.modes import DEFAULT_SIM, apply_mode
    from scenarios.generator import SCENARIO_TYPES, generate_scenario
    torch.set_num_threads(1)
    cfg = load_config()
    c = copy.deepcopy(cfg)
    apply_mode(c.safety, DEFAULT_SIM)
    agent, tcfg = load_dqn(model)
    method = with_recovery(dqn_method(agent), tcfg, escape="open_space")
    rows = []
    for i in range(start, start + maps):
        n = [0]
        count = lambda res: n.__setitem__(0, n[0] + (res.bumped is not None))
        if kind.startswith("movers"):
            ep = run_episode(c, method, cfg.evaluation.heldout_seed_offset + MOVER_OFFSET + i, use_safety=True,
                             num_movers=1 + i % 3, sensor_noise=0.02, motion_noise=0.05, obs_cfg=tcfg, route=True,
                             bumper=bumper, on_step=count)
        else:
            seed = SEED_BASE + list(SCENARIO_TYPES).index(kind) * 10_000 + i
            world, _, _ = generate_scenario(kind, seed, robot_radius=cfg.robot.radius)
            ep = run_episode(c, method, seed, use_safety=True, world=world, obs_cfg=tcfg, route=True,
                             bumper=bumper, on_step=count)
        rows.append((ep.outcome, ep.steps, n[0]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/dqn.pt")
    p.add_argument("--maps", type=int, default=60)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--kinds", nargs="*")
    p.add_argument("--out", default="results/bumper.json")
    a = p.parse_args()
    from evaluation.benchmark import rate
    from scenarios.generator import SCENARIO_TYPES
    kinds = a.kinds or [k for k in SCENARIO_TYPES if k != "blocked_shortcut"] + ["movers 1-3"]
    t0 = time.time()
    chunk = 20
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [(k, b, ex.submit(run_block, a.model, k, b, min(chunk, a.maps - s0), s0))
                for k in kinds for b in (False, True) for s0 in range(0, a.maps, chunk)]
        res = {}
        for k, b, f in futs:
            res.setdefault(k, {}).setdefault("on" if b else "off", []).extend(f.result())
    out, tot = {}, {"off": [], "on": []}
    for k, v in res.items():
        out[k] = {}
        for b, rows in v.items():
            tot[b] += rows
            c = Counter(r[0] for r in rows)
            ok = [r[1] for r in rows if r[0] == "success"]
            out[k][b] = {"n": len(rows), "success": rate(c["success"], len(rows)),
                         "collision": rate(c["collision"], len(rows)), "timeout": rate(c["timeout"], len(rows)),
                         "bumps": sum(r[2] for r in rows),
                         "mean_steps_success": round(sum(ok) / len(ok), 1) if ok else None}
    summary = {}
    for b, rows in tot.items():
        c = Counter(r[0] for r in rows)
        summary[b] = {"n": len(rows), "success": rate(c["success"], len(rows)),
                      "collision": rate(c["collision"], len(rows)), "timeout": rate(c["timeout"], len(rows)),
                      "bumps": sum(r[2] for r in rows)}
    doc = {"model": a.model, "maps_per_type": a.maps, "seconds": round(time.time() - t0),
           "setup": "DQN + recovery + improved shield + route guide; bumper off vs on", "types": out, "all": summary}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    pct = lambda r: f"{100 * r['rate']:.0f}%"
    print(f"{'map type':20s} {'succ off':>9s} {'succ on':>8s} {'coll off':>9s} {'coll on':>8s} {'bumps':>6s} {'steps off/on':>13s}")
    for k, v in list(out.items()) + [("ALL", summary)]:
        so = v["off"].get("mean_steps_success", ""), v["on"].get("mean_steps_success", "")
        print(f"{k:20s} {pct(v['off']['success']):>9s} {pct(v['on']['success']):>8s} {pct(v['off']['collision']):>9s} "
              f"{pct(v['on']['collision']):>8s} {v['on']['bumps']:>6d} {str(so[0]) + '/' + str(so[1]):>13s}")
    print(f"({doc['seconds']} s)")


if __name__ == "__main__":
    main()
