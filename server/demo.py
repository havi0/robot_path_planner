"""Side-by-side demo: the same map driven twice.

Run A = the raw learned policy (DQN alone: no safety shield, no route guide, no stuck recovery).
Run B = the full NEXUS stack (DQN + recovery + safety shield + route guide).

mode="bumper" compares the full stack with the bumper switch off (A) and on (B) on narrow
passages, where the LiDAR margin alone makes the robot too cautious to go through.

Both runs use headless SimSession instances (no background thread), so the physics, sensing and
policies are exactly the ones the Live Simulation uses. The frontend only animates the frames.
"""
import copy
import time

from scenarios.generator import generate_scenario
from scenarios.io import world_to_dict
from server.sim_session import SimSession

DEMO_KINDS = ("u_trap", "dead_end", "blocked_shortcut", "dense_field", "moving", "narrow_passage")
DEMO_SEED_BASE = 7_000_000       # fresh maps: never used for training (< 1e6) or benchmark-v1 (3e6..)
BUMP_KINDS = ("narrow_passage",)
BUMP_SEED_BASE = 7_100_014       # first map tried in bumper mode: stuck without the bumper, one touch and through with it
VARIANTS = {
    "raw": {"label": "AI policy alone", "policy": "dqn", "shield": False, "route_guide": False},
    "safe": {"label": "AI + safety shield + route guide", "policy": "dqn_recovery", "shield": True, "route_guide": True},
    "nobump": {"label": "Full system, bumper off", "policy": "dqn_recovery", "shield": True, "route_guide": True, "bumper": False},
    "bump": {"label": "Full system + bumper switch", "policy": "dqn_recovery", "shield": True, "route_guide": True, "bumper": True},
}
MODES = {"safety": ("raw", "safe"), "bumper": ("nobump", "bump")}


class _QuietEvents:
    def emit(self, *a, **k):
        pass


def _run(session, world, variant):
    v = VARIANTS[variant]
    s = session
    s.policy_key, s.shield, s.route_guide = v["policy"], v["shield"], v["route_guide"]
    s.bumper = bool(v.get("bumper", False))                 # read by load_world (config + backend + reaction)
    s.load_world(world_to_dict(world))
    movers = [s.env.backend.world.movers[:, :2].round(3).tolist()]
    bump_steps = []
    cap = int(s.cfg.training.max_episode_steps) + 5
    while not s.outcome and s.steps < cap:
        nb = len(s.bumps)
        s._step()
        if len(s.bumps) > nb:
            bump_steps.append(s.steps)
        movers.append(s.env.backend.world.movers[:, :2].round(3).tolist())
    rec = s.rec
    return {
        "label": v["label"], "outcome": s.outcome or "timeout", "steps": s.steps,
        "path_length": round(float(s.env.core.path_length), 3),
        "interventions": s.rec_interventions,
        "collision_cause": (s.rec_collision or {}).get("cause") if s.rec_collision else None,
        "collision_at": s.collisions[0] if s.collisions else None,
        "x": rec["x"], "y": rec["y"], "theta": rec["theta"],
        "shield": [bool(r) for r in rec["safety"]],      # per step: did the shield change the command
        "movers": movers,
        "bumps": [list(b) for b in s.bumps], "bump_steps": bump_steps,
    }


def _world_json(world, cfg):
    return {"width": world.width, "height": world.height, "rects": [list(map(float, r)) for r in world.rects],
            "start": list(world.start), "goal": list(world.goal), "mover_radius": float(world.mover_radius),
            "goal_radius": float(cfg.world.goal_radius), "robot_radius": float(cfg.robot.radius)}


def side_by_side(base_cfg, models, kind="auto", seed=None, find_contrast=True, budget_s=25.0, mode="safety"):
    """Run both variants on one map. With find_contrast, try fresh maps until the left variant fails
    and the right one succeeds (the case the demo is meant to show), within a time budget.
    The two runs are returned as runs.raw (left) and runs.safe (right) in both modes."""
    if not models.get("dqn"):
        raise ValueError("No DQN model loaded - the demo needs models/dqn.pt")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    left, right = MODES[mode]
    if mode == "bumper":
        kinds = BUMP_KINDS
    else:
        kinds = DEMO_KINDS if kind in (None, "", "auto") else (kind,)
        if kinds[0] not in DEMO_KINDS:
            raise ValueError(f"kind must be 'auto' or one of {', '.join(DEMO_KINDS)}")
    a = SimSession(base_cfg, models, _QuietEvents())
    b = SimSession(base_cfg, models, _QuietEvents())
    radius = float(a.cfg.robot.radius)
    start_seed = (BUMP_SEED_BASE if mode == "bumper" else DEMO_SEED_BASE) if seed is None else int(seed)
    t0, tried, best, contrast_found = time.perf_counter(), 0, None, None
    for i in range(80):
        k = kinds[i % len(kinds)]
        sd = start_seed + i
        try:
            world, _, _ = generate_scenario(k, sd, robot_radius=radius)
        except RuntimeError:
            continue
        tried += 1
        raw = _run(a, copy.deepcopy(world), left)
        if find_contrast and mode == "bumper" and raw["outcome"] == "success":
            continue                                          # bumper off already gets through: nothing to show
        safe = _run(b, copy.deepcopy(world), right)
        result = {"kind": k, "seed": sd, "mode": mode, "world": _world_json(world, a.cfg), "runs": {"raw": raw, "safe": safe}}
        contrast = raw["outcome"] != "success" and safe["outcome"] == "success"
        if best is None:
            best = result
        if not find_contrast:
            break
        clearest = safe["bumps"] if mode == "bumper" else raw["outcome"] == "collision"
        if contrast and clearest:      # safety: plain AI crashes, full stack arrives; bumper: it touched and got through
            best = result
            break
        if contrast and contrast_found is None:
            contrast_found = result
        if time.perf_counter() - t0 > (budget_s if contrast_found is None else min(budget_s, 12.0)):
            break
    if best is None:
        raise ValueError("No usable map found - try again")
    best_clear = best["runs"]["safe"]["bumps"] if mode == "bumper" else best["runs"]["raw"]["outcome"] == "collision"
    if not (best_clear and best["runs"]["raw"]["outcome"] != "success") and contrast_found is not None:
        best = contrast_found
    best["maps_tried"] = tried
    best["contrast"] = best["runs"]["raw"]["outcome"] != "success" and best["runs"]["safe"]["outcome"] == "success"
    best["next_seed"] = best["seed"] + 1
    return best


def _rate(ci):
    return None if ci is None else round(float(ci["rate"]), 4)


def results_summary(root):
    """Key results for the presentation page, read from the saved result files in results/."""
    import json
    import os

    def load(name):
        p = os.path.join(root, "results", name)
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    out = {"route_guide": None, "moving": None, "ablation": None, "worlds": None}
    wd = load("worlds.json")
    if wd:
        def cond(c):
            x = wd["summary"][c]
            return {"success": round(x["success"], 4), "collision": round(x["collision"], 4),
                    "blind": int(sum(x["blind_spot"].values())), "seen": int(x["seen"]), "blind_spot": x["blind_spot"]}
        out["worlds"] = {"lidar": cond("lidar"), "camera": cond("lidar+camera"), "episodes": wd["summary"]["lidar"]["n"],
                         "places": len(wd["config"].get("places", [])) or None, "seeds": wd["config"].get("seeds")}
    rg = load("route_guide.json")
    if rg:
        rows = []
        for kind, d in rg["types"].items():
            rows.append({"kind": kind, "success_off": _rate(d["off"]["success"]), "success_on": _rate(d["on"]["success"]),
                         "collision_off": _rate(d["off"]["collision"]), "collision_on": _rate(d["on"]["collision"]),
                         "n": d["on"]["n"]})
        allk = rg.get("all_except_blocked_shortcut")
        out["route_guide"] = {"maps_per_type": rg.get("maps_per_type"), "rows": rows,
                              "all": None if not allk else {"success_off": _rate(allk["off"]["success"]), "success_on": _rate(allk["on"]["success"]),
                                                           "collision_off": _rate(allk["off"]["collision"]), "collision_on": _rate(allk["on"]["collision"]),
                                                           "n": allk["on"]["n"]}}
    mv = load("moving_obstacles_shield.json")
    if mv:
        out["moving"] = {"protocol": mv.get("protocol"), "target_collision": mv.get("target_collision"),
                         "moving": mv.get("moving"), "static": mv.get("static")}
    ab = load("ablation.json")
    if ab:
        names = {"baseline": "Original training", "full": "All improvements", "full-sectormin": "Best configuration"}
        rows = []
        for key, label in names.items():
            s = ab["summary"].get(key)
            if not s:
                continue
            rows.append({"key": key, "label": label,
                         "raw_success": _rate(s["raw"]["pooled_success"]), "raw_collision": _rate(s["raw"]["pooled_collision"]),
                         "shield_success": _rate(s["shield"]["pooled_success"]), "shield_collision": _rate(s["shield"]["pooled_collision"]),
                         "episodes": s["raw"]["pooled_success"]["n"]})
        st = load("safety_tuning.json")
        safe = st and st["summary"].get("safe-reward2")
        if safe:
            rows.append({"key": "safe-reward2", "label": "Safer training (keeps clearance)",
                         "raw_success": _rate(safe["raw"]["pooled_success"]), "raw_collision": _rate(safe["raw"]["pooled_collision"]),
                         "shield_success": _rate(safe["shield"]["pooled_success"]), "shield_collision": _rate(safe["shield"]["pooled_collision"]),
                         "episodes": safe["raw"]["pooled_success"]["n"]})
        out["ablation"] = {"rows": rows, "seeds": len(ab["summary"]["baseline"]["seeds"])}
    return out
