"""Per-decision explanations for the DQN policy (occlusion analysis).

For one observation the network is re-run with single inputs replaced by a neutral
value - each LiDAR beam set to "clear" (max range), the goal direction set to "straight
ahead", the previous command set to "stopped" - all in one batched forward pass.
A feature's importance is how much the chosen action's lead over the runner-up
(the Q-value margin) drops when that feature is neutralised; if the best action
changes, that feature alone flipped the decision.

This is an approximation: features are removed one at a time, so interactions between
them are not captured. It explains the network, not the recovery behaviour or the
safety layer, which can override it.
"""
import math

import numpy as np
import torch


def _margin(q, a):
    others = np.delete(q, a)
    return float(q[a] - others.max()) if others.size else 0.0


def _side(deg):
    if abs(deg) < 8:
        return "straight ahead"
    if abs(deg) > 172:
        return "behind"
    return f"{abs(deg):.0f}° {'left' if deg > 0 else 'right'}"


def explain_decision(agent, obs, action_names, beam_angles, max_range, source="policy"):
    obs = np.asarray(obs, dtype=np.float32)
    n = len(beam_angles)
    rows = [obs.copy()]
    for i in range(n):                      # each beam "clear"
        r = obs.copy(); r[i] = 1.0; rows.append(r)
    g = obs.copy(); g[n + 1], g[n + 2] = 0.0, 1.0            # goal straight ahead
    rows.append(g)
    c = obs.copy(); c[n + 3], c[n + 4] = 0.0, 0.0            # previous command: stopped
    rows.append(c)
    with torch.no_grad():
        Q = agent.q(torch.as_tensor(np.stack(rows))).numpy()
    q0 = Q[0]
    a = int(q0.argmax())
    m0 = _margin(q0, a)
    name = lambda k: action_names[k].replace("_", " ")  # noqa: E731

    beams = []
    for i in range(n):
        qi = Q[1 + i]
        alt = int(qi.argmax())
        beams.append({
            "index": i, "angle_deg": round(math.degrees(beam_angles[i]), 1),
            "range_m": round(float(obs[i]) * max_range, 3), "obstacle": bool(obs[i] < 0.97),
            "importance": round(m0 - _margin(qi, a), 4),
            "flips_to": name(alt) if alt != a else None,
        })
    bearing = math.degrees(math.atan2(float(obs[n + 1]), float(obs[n + 2])))
    goal_q, cmd_q = Q[1 + n], Q[2 + n]
    groups = [
        {"label": f"goal direction ({_side(bearing)})", "importance": round(m0 - _margin(goal_q, a), 4),
         "flips_to": name(int(goal_q.argmax())) if int(goal_q.argmax()) != a else None},
        {"label": "previous command", "importance": round(m0 - _margin(cmd_q, a), 4),
         "flips_to": name(int(cmd_q.argmax())) if int(cmd_q.argmax()) != a else None},
    ]

    # plain-language summary from the strongest supporting factors
    obstacles = sorted((b for b in beams if b["obstacle"] and b["importance"] > 0), key=lambda b: -b["importance"])
    factors = [{"label": f"obstacle {_side(b['angle_deg'])} at {b['range_m']:.2f} m", "importance": b["importance"],
                "flips_to": b["flips_to"], "beam": b["index"]} for b in obstacles[:3]]
    factors += [f for f in groups if f["importance"] > 0]
    factors.sort(key=lambda f: -f["importance"])
    runner = name(int(np.argsort(q0)[-2])) if q0.size > 1 else None
    parts = [f"Chose {name(a)} (lead of {m0:.2f} in Q-value over {runner})." if runner else f"Chose {name(a)}."]
    if factors:
        top = factors[0]
        parts.append(f"Strongest reason: {top['label']}.")
        flip = next((f for f in factors if f["flips_to"]), None)
        if flip:
            parts.append(f"Without the {flip['label']}, it would {flip['flips_to']} instead.")
    else:
        parts.append("No single input clearly drives this choice.")
    if source == "recovery":
        parts.insert(0, "Recovery behaviour is driving right now (robot was stuck); below is what the network itself prefers.")
    return {
        "available": True, "source": source, "method": "occlusion (one input neutralised at a time)",
        "q_values": {name(k): round(float(v), 4) for k, v in enumerate(q0)},
        "network_choice": name(a), "margin": round(m0, 4), "runner_up": runner,
        "beams": beams, "groups": groups, "factors": factors[:5], "summary": " ".join(parts),
    }
