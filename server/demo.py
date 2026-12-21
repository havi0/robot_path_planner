"""Side-by-side demo: the same map driven twice.

Run A = the raw learned policy (DQN alone: no safety shield, no route guide, no stuck recovery).
Run B = the full NEXUS stack (DQN + recovery + safety shield + route guide).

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
VARIANTS = {
    "raw": {"label": "AI policy alone", "policy": "dqn", "shield": False, "route_guide": False},
    "safe": {"label": "AI + safety shield + route guide", "policy": "dqn_recovery", "shield": True, "route_guide": True},
}


class _QuietEvents:
    def emit(self, *a, **k):
        pass


def _run(session, world, variant):
    v = VARIANTS[variant]
    s = session
    s.policy_key, s.shield, s.route_guide = v["policy"], v["shield"], v["route_guide"]
    s.load_world(world_to_dict(world))
    movers = [s.env.backend.world.movers[:, :2].round(3).tolist()]
    cap = int(s.cfg.training.max_episode_steps) + 5
    while not s.outcome and s.steps < cap:
        s._step()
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
    }


def _world_json(world, cfg):
    return {"width": world.width, "height": world.height, "rects": [list(map(float, r)) for r in world.rects],
            "start": list(world.start), "goal": list(world.goal), "mover_radius": float(world.mover_radius),
            "goal_radius": float(cfg.world.goal_radius), "robot_radius": float(cfg.robot.radius)}


def side_by_side(base_cfg, models, kind="auto", seed=None, find_contrast=True, budget_s=25.0):
    """Run both variants on one map. With find_contrast, try fresh maps until the raw policy fails
    and the full stack succeeds (the case the demo is meant to show), within a time budget."""
    if not models.get("dqn"):
        raise ValueError("No DQN model loaded - the demo needs models/dqn.pt")
    kinds = DEMO_KINDS if kind in (None, "", "auto") else (kind,)
    if kinds[0] not in DEMO_KINDS:
        raise ValueError(f"kind must be 'auto' or one of {', '.join(DEMO_KINDS)}")
    a = SimSession(base_cfg, models, _QuietEvents())
    b = SimSession(base_cfg, models, _QuietEvents())
    radius = float(a.cfg.robot.radius)
    start_seed = DEMO_SEED_BASE if seed is None else int(seed)
    t0, tried, best, contrast_found = time.perf_counter(), 0, None, None
    for i in range(80):
        k = kinds[i % len(kinds)]
        sd = start_seed + i
        try:
            world, _, _ = generate_scenario(k, sd, robot_radius=radius)
        except RuntimeError:
            continue
        tried += 1
        raw = _run(a, copy.deepcopy(world), "raw")
        safe = _run(b, copy.deepcopy(world), "safe")
        result = {"kind": k, "seed": sd, "world": _world_json(world, a.cfg), "runs": {"raw": raw, "safe": safe}}
        contrast = raw["outcome"] != "success" and safe["outcome"] == "success"
        if best is None:
            best = result
        if not find_contrast:
            break
        if contrast and raw["outcome"] == "collision":      # the clearest case: plain AI crashes, full stack arrives
            best = result
            break
        if contrast and contrast_found is None:
            contrast_found = result
        if time.perf_counter() - t0 > (budget_s if contrast_found is None else min(budget_s, 12.0)):
            break
    if best["runs"]["raw"]["outcome"] != "collision" and contrast_found is not None:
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

    out = {"route_guide": None, "moving": None, "ablation": None}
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
