"""Route guide study: does going the long way round (navigation.route_guide) help where the direct
gap is too narrow, without hurting anything else?

Fresh maps (seeds not used for anything else), DQN + recovery + the default shield, with and without
the route guide: every scenario type, plus random maps with 1-3 moving obstacles.

    python -m evaluation.route_study [--model models/dqn.pt] [--maps 40] [--workers 6]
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

SEED_BASE = 5_000_000          # fresh: no other study, tuning or training run uses these
MOVER_OFFSET = 40_000          # heldout_seed_offset + 40000 + i


def run_block(model, kind, route, maps, shield=True, start=0):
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
    outs = []
    for i in range(start, start + maps):
        if kind.startswith("movers"):
            ep = run_episode(c, method, cfg.evaluation.heldout_seed_offset + MOVER_OFFSET + i, use_safety=shield,
                             num_movers=1 + i % 3, sensor_noise=0.02, motion_noise=0.05, obs_cfg=tcfg, route=route)
        else:
            seed = SEED_BASE + list(SCENARIO_TYPES).index(kind) * 10_000 + i
            world, _, _ = generate_scenario(kind, seed, robot_radius=cfg.robot.radius)
            ep = run_episode(c, method, seed, use_safety=shield, world=world, obs_cfg=tcfg, route=route)
        outs.append(ep.outcome)
    return {"kind": kind, "route": route, "outcomes": outs}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/dqn.pt")
    p.add_argument("--maps", type=int, default=40)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--kinds", nargs="*", help="only these map types (default: all + 'movers 1-3')")
    p.add_argument("--out", default="results/route_guide.json")
    a = p.parse_args()
    from scenarios.generator import SCENARIO_TYPES
    kinds = a.kinds or list(SCENARIO_TYPES) + ["movers 1-3"]
    t0 = time.time()
    chunk = 20                                   # split big blocks across workers
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [(k, r, ex.submit(run_block, a.model, k, r, min(chunk, a.maps - s0), start=s0))
                for k in kinds for r in (False, True) for s0 in range(0, a.maps, chunk)]
        blocks = {}
        for k, r, f in futs:
            blocks.setdefault((k, r), {"kind": k, "route": r, "outcomes": []})["outcomes"] += f.result()["outcomes"]
        blocks = list(blocks.values())
    report(blocks, a, time.time() - t0)


def report(blocks, a, seconds):
    from evaluation.benchmark import rate
    rows = {}
    for b in blocks:
        c = Counter(b["outcomes"])
        n = len(b["outcomes"])
        rows.setdefault(b["kind"], {})["on" if b["route"] else "off"] = {
            "n": n, "success": rate(c["success"], n), "collision": rate(c["collision"], n)}
    tot = {}
    for r in ("off", "on"):
        n = sum(v[r]["n"] for k, v in rows.items() if k not in ("blocked_shortcut",))
        s = sum(round(v[r]["success"]["rate"] * v[r]["n"]) for k, v in rows.items() if k != "blocked_shortcut")
        cl = sum(round(v[r]["collision"]["rate"] * v[r]["n"]) for k, v in rows.items() if k != "blocked_shortcut")
        tot[r] = {"n": n, "success": rate(s, n), "collision": rate(cl, n)}
    out = {"model": a.model, "maps_per_type": a.maps, "seconds": round(seconds), "types": rows,
           "all_except_blocked_shortcut": tot}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    pct = lambda r: f"{100 * r['rate']:.0f}%"
    print(f"{'map type':22s} {'success off':>12s} {'success on':>11s} {'coll off':>9s} {'coll on':>8s}")
    for k, v in list(rows.items()) + [("ALL but blocked_shortcut", tot)]:
        print(f"{k:22s} {pct(v['off']['success']):>12s} {pct(v['on']['success']):>11s} "
              f"{pct(v['off']['collision']):>9s} {pct(v['on']['collision']):>8s}")
    print(f"({seconds:.0f} s)")


if __name__ == "__main__":
    main()
