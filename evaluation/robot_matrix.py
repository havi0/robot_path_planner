"""Controller x robot validation matrix (simulation).

Every controller (DQN, DQN + recovery, Q-learning, A*, Dijkstra) is run on every robot profile
(Scout, Hauler, Glide, Courier, Custom) on the shared benchmark (45 unseen scenarios x 2 repeats),
with and without the safety shield. Learned policies were trained for one robot; on the others
the robot catalogue marks them "unvalidated" - this matrix measures them. Pairs the catalogue
marks "incompatible" (e.g. a 4-action policy on the 8-action mecanum robot) are reported with
the reason instead of being run.

Fairness: the benchmark maps were generated for a 0.15 m robot. For each robot we check which
maps still have a collision-free route for ITS footprint; success is reported over all 90
episodes and over the feasible ones only, so impossible maps are not blamed on the controller.

    python -m evaluation.robot_matrix [--dqn models/dqn.pt --dqn-label v1] [--dqn path --dqn-label v2] ...
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROBOTS = ["diff_drive", "skid_steer", "mecanum", "delivery", "custom"]
CONTROLLERS = ["dqn", "dqn_recovery", "qlearning", "astar", "dijkstra"]


def _feasible(robot_id):
    from navigation.robots import get_profile
    from scenarios.analyzer import analyze_world
    from scenarios.io import world_from_dict
    from evaluation.benchmark import benchmark_scenarios
    r = get_profile(robot_id)["radius"]
    return {sc["id"]: bool(analyze_world(world_from_dict(sc["world"]), r)["route_exists"]) for sc in benchmark_scenarios()}


def run_cell(robot_id, controller, shield, model_path, model_label):
    """One matrix cell. Runs in a worker process."""
    import torch
    from config import load_config
    from evaluation.benchmark import benchmark_scenarios, evaluate_on_benchmark, rate
    from evaluation.evaluate import load_dqn, load_qlearning
    from navigation.robots import get_profile, policy_compatibility
    torch.set_num_threads(1)
    cfg = load_config()
    prof = get_profile(robot_id)
    agent = acfg = None
    if controller in ("dqn", "dqn_recovery"):
        agent, acfg = load_dqn(model_path)
    elif controller == "qlearning":
        agent, acfg = load_qlearning(model_path)
    compat = policy_compatibility(controller, prof, acfg)
    cell = {"robot": robot_id, "robot_name": prof["name"], "controller": controller, "model": model_label,
            "shield": shield, "compatibility": compat["status"], "detail": compat["detail"]}
    if not compat["ok"]:
        return cell
    feasible = _feasible(robot_id)
    scen = benchmark_scenarios()
    cond = {"shield": shield, "robot": {"id": robot_id, "custom": None}}
    res = evaluate_on_benchmark(cfg, controller, agent, acfg, conditions=cond, scenarios=scen, keep_episodes=True)
    eps = res.pop("episode_records")
    ok_ids = {sc["id"] for sc in scen if feasible[sc["id"]]}
    sc_of = [sc["id"] for sc in scen for _ in range(res["repeats"])]
    feas = [e["outcome"] for e, sid in zip(eps, sc_of) if sid in ok_ids]
    cell.update({k: res[k] for k in ("episodes", "success", "collision", "timeout", "collision_causes", "by_type")})
    cell["feasible_scenarios"] = len(ok_ids)
    cell["feasible"] = {"episodes": len(feas), "success": rate(feas.count("success"), len(feas)),
                        "collision": rate(feas.count("collision"), len(feas))}
    return cell


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dqn", action="append", default=None, help="DQN checkpoint(s) (default models/dqn.pt)")
    p.add_argument("--dqn-label", action="append", default=None)
    p.add_argument("--qlearning", default="models/qlearning.pt")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", default="results/robot_matrix")
    a = p.parse_args()
    dqns = a.dqn or ["models/dqn.pt"]
    labels = a.dqn_label or [os.path.basename(x) for x in dqns]
    jobs = []
    for rid in ROBOTS:
        for shield in (False, True):
            for ctl in CONTROLLERS:
                if ctl in ("dqn", "dqn_recovery"):
                    jobs += [(rid, ctl, shield, d, lab) for d, lab in zip(dqns, labels)]
                elif ctl == "qlearning":
                    jobs.append((rid, ctl, shield, a.qlearning, "qlearning"))
                else:
                    jobs.append((rid, ctl, shield, None, "planner"))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        cells = list(ex.map(run_cell, *zip(*jobs)))
    report(cells, a.out, time.perf_counter() - t0)


NAMES = {"dqn": "DQN", "dqn_recovery": "DQN + recovery", "qlearning": "Q-learning", "astar": "A* (known map)",
         "dijkstra": "Dijkstra (known map)"}


def report(cells, out, seconds):
    from evaluation.benchmark import save_json
    save_json({"cells": cells, "seconds": round(seconds)}, out + ".json")
    robots = []
    for c in cells:
        if c["robot"] not in [r[0] for r in robots]:
            robots.append((c["robot"], c["robot_name"]))
    lines = ["# Controller x robot validation matrix (simulation)", "",
             "Shared benchmark: 45 unseen scenarios x 2 repeats = 90 episodes per cell, sensor noise 0.02 m, motion noise 0.05. "
             "Cells show success / collision rate with the 95% Wilson interval for success. 'Feasible' counts only maps that "
             "still have a collision-free route for that robot's footprint (the maps were generated for a 0.15 m robot). "
             "Learned policies were trained on the Scout; on other robots they are 'unvalidated' by design - this table is "
             "that validation. Generated by `python -m evaluation.robot_matrix`.", ""]
    for shield in (False, True):
        lines += [f"## {'With' if shield else 'Without'} the safety shield", "",
                  "| Controller | " + " | ".join(f"{n} ({rid.replace('_', ' ')})" for rid, n in robots) + " |",
                  "|---|" + "---|" * len(robots)]
        keys = []
        for c in cells:
            k = (c["controller"], c["model"])
            if k not in keys:
                keys.append(k)
        for ctl, model in keys:
            row = []
            for rid, _ in robots:
                c = next((x for x in cells if x["robot"] == rid and x["controller"] == ctl and x["model"] == model
                          and x["shield"] == shield), None)
                if c is None:
                    row.append("–")
                elif "success" not in c:
                    row.append(f"n/a ({c['compatibility']})")
                else:
                    s, col, f = c["success"], c["collision"], c["feasible"]
                    row.append(f"{s['rate']:.0%} / {col['rate']:.0%} [{s['ci_low']:.0%}–{s['ci_high']:.0%}]; "
                               f"feasible {f['success']['rate']:.0%} ({c['feasible_scenarios']}/45 maps)")
            label = NAMES[ctl] + (f" ({model})" if ctl in ("dqn", "dqn_recovery") else "")
            lines.append(f"| {label} | " + " | ".join(row) + " |")
        lines.append("")
    notes = {(c["robot"], c["controller"]): c["detail"] for c in cells if c["compatibility"] in ("incompatible", "unvalidated")}
    if notes:
        lines += ["## Compatibility notes (from the robot catalogue)", ""]
        for (rid, ctl), d in notes.items():
            lines.append(f"* **{NAMES[ctl]} on {rid.replace('_', ' ')}:** {d}")
    lines += ["", f"Total run time {seconds / 60:.0f} min."]
    open(out + ".md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
