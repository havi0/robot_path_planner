"""Test arenas for real-robot trials, and their simulated twins (sim-vs-real comparison).

An arena is described ONCE, measured from the real floor (metres, origin at a floor mark,
x along one wall, y along the other, angles in degrees CCW from +x):

    name: lab-3x3
    width: 3.0
    height: 3.0
    boxes:                 # obstacles as axis-aligned rectangles [x_min, y_min, x_max, y_max]
      - [1.0, 1.2, 1.4, 1.6]
    start: [0.4, 0.4, 0]   # x, y, heading_deg - where the robot is placed (and odometry starts)
    goals:                 # goals in the same frame
      - [2.6, 2.6]
      - [2.6, 0.5]

The arena border is a wall (the simulator treats the arena edges as walls). Odometry on the
real robot starts at zero at `start`, so goals are converted into the odometry frame.
"""
import csv
import math
import os
import time

import yaml

from environment.world import World

TRIAL_FIELDS = ["time", "where", "arena", "goal_index", "goal_x", "goal_y", "model", "speed_limit", "shield",
                "outcome_auto", "outcome", "measured_x", "measured_y", "odom_x", "odom_y", "odom_error_m",
                "final_distance_m", "duration_s", "steps", "path_length_m", "safety_interventions", "safety_reasons",
                "inference_ms", "loop_latency_mean_ms", "loop_latency_max_ms", "notes"]


def load_arena(path):
    a = yaml.safe_load(open(path, encoding="utf-8"))
    for k in ("width", "height", "start", "goals"):
        if k not in a:
            raise ValueError(f"arena file {path} is missing '{k}'")
    a.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    a.setdefault("boxes", [])
    return a


def arena_world(a, goal_index=0):
    sx, sy, sh = a["start"]
    gx, gy = a["goals"][goal_index]
    return World(float(a["width"]), float(a["height"]), [list(map(float, b)) for b in a["boxes"]],
                 (float(sx), float(sy), math.radians(float(sh))), (float(gx), float(gy)))


def goal_in_odometry(a, goal_index):
    """Arena goal -> robot odometry frame (odometry starts at (0, 0, 0) at the start pose)."""
    sx, sy, sh = a["start"]
    gx, gy = a["goals"][goal_index]
    th = math.radians(float(sh))
    dx, dy = gx - sx, gy - sy
    return (math.cos(-th) * dx - math.sin(-th) * dy, math.sin(-th) * dx + math.cos(-th) * dy)


def odometry_to_arena(a, x, y):
    sx, sy, sh = a["start"]
    th = math.radians(float(sh))
    return (sx + math.cos(th) * x - math.sin(th) * y, sy + math.sin(th) * x + math.cos(th) * y)


def append_trial(row, path="results/real_trials.csv"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in TRIAL_FIELDS})


def read_trials(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_sim_twin(cfg, a, model_path, repeats=5, shield=True, recovery=True, conditions=None,
                 out="results/sim_trials.csv"):
    """Run every arena goal in simulation with the same model, shield and recovery as the real trials.
    Domain noise is on (sensor 0.02 m, motion 0.05, plus delay/lag) so repeats differ like real runs."""
    from evaluation.evaluate import load_dqn
    from evaluation.recorder import record_episode
    from scenarios.io import world_to_dict
    agent, acfg = load_dqn(model_path)
    cond = {"sensor_noise": 0.02, "motion_noise": 0.05, "shield": shield, "recovery": "open_space",
            "cmd_latency": 0.08, "motor_tau": 0.06, **(conditions or {})}
    rows = []
    for gi in range(len(a["goals"])):
        wd = world_to_dict(arena_world(a, gi))
        for r in range(repeats):
            ep = record_episode(cfg, wd, "dqn_recovery" if recovery else "dqn", cond, 50_000 + 100 * gi + r,
                                agent, acfg, source="arena-sim")
            m = ep["metrics"]
            row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "where": "sim", "arena": a["name"], "goal_index": gi,
                   "goal_x": a["goals"][gi][0], "goal_y": a["goals"][gi][1], "model": model_path,
                   "speed_limit": acfg.actions.forward[0], "shield": shield, "outcome_auto": ep["outcome"],
                   "outcome": "contact" if ep["outcome"] == "collision" else ep["outcome"],
                   "steps": len(ep["steps"]["action"]), "path_length_m": round(m.get("path_length", 0.0), 3),
                   "final_distance_m": round(ep["steps"]["dist"][-1], 3)}
            rows.append(row)
            append_trial(row, out)
    return rows


def compare(real_path="results/real_trials.csv", sim_path="results/sim_trials.csv", arena=None, model=None):
    """Sim-vs-real table per arena goal and overall (success with 95% Wilson intervals)."""
    from evaluation.metrics import wilson_interval

    def pick(rows):
        return [r for r in rows if (arena is None or r["arena"] == arena) and (model is None or r["model"] == model)]
    real, sim = pick(read_trials(real_path)), pick(read_trials(sim_path))

    def stats(rows):
        n = len(rows)
        k = sum(r["outcome"] == "success" for r in rows)
        c = sum(r["outcome"] == "contact" for r in rows)
        lo, hi = wilson_interval(k, n) if n else (float("nan"), float("nan"))
        return {"n": n, "success": k, "contact": c, "rate": k / n if n else float("nan"), "ci": (lo, hi)}
    goals = sorted({(r["arena"], r["goal_index"]) for r in real + sim})
    lines = ["| Arena / goal | Real: success | Real: contacts | Sim: success | Gap (sim - real) |", "|---|---|---|---|---|"]
    for ar, gi in goals:
        rs = stats([r for r in real if r["arena"] == ar and r["goal_index"] == gi])
        ss = stats([r for r in sim if r["arena"] == ar and r["goal_index"] == gi])
        lines.append(f"| {ar} / {gi} | {rs['success']}/{rs['n']} | {rs['contact']} | {ss['success']}/{ss['n']} | "
                     f"{(ss['rate'] - rs['rate']) * 100:+.0f} pts |" if rs["n"] and ss["n"] else
                     f"| {ar} / {gi} | {rs['success']}/{rs['n']} | {rs['contact']} | {ss['success']}/{ss['n']} | – |")
    R, S = stats(real), stats(sim)
    gap = (S["rate"] - R["rate"]) * 100 if R["n"] and S["n"] else float("nan")
    lines += ["", f"Overall real: {R['success']}/{R['n']} success "
                  f"({R['rate']:.0%}, 95% CI {R['ci'][0]:.0%}–{R['ci'][1]:.0%}), {R['contact']} contacts. "
                  f"Simulation: {S['success']}/{S['n']} ({S['rate']:.0%}). Sim-to-real gap: {gap:+.0f} points "
                  "(project target: at most 15)."]
    return {"real": R, "sim": S, "gap_points": gap, "table": "\n".join(lines)}
