"""Failure finder: search for maps the policy fails on, then train on them.

1. Generate `per_type` fresh scenarios of each of the 9 types from TRAINING-range seeds
   (disjoint from the training pool, validation scenarios and the benchmark).
2. Run the policy on each (raw policy, no shield, benchmark noise levels) and record the outcome.
3. Save every failure (collision or timeout) with its full map as a "hard pool", plus per-type
   failure rates with 95% Wilson intervals, so the weak spots are measured, not guessed.

Training with `--hard-pool` then replays these maps with probability training.scenario_mix.p_hard.
Run it again on the retrained model to see whether the failure rate per type went down.
"""
import time

from evaluation.benchmark import rate, save_json
from evaluation.recorder import record_episode
from scenarios.generator import SCENARIO_TYPES, TRAIN_SEED_LIMIT, generate_scenario
from scenarios.io import world_to_dict

FINDER_SEED_BASE = 600_000          # training range, disjoint from the mix pool (200k+)


def find_failures(cfg, agent, agent_cfg, per_type=40, policy="dqn", conditions=None, seed_base=FINDER_SEED_BASE,
                  types=None, progress=None):
    cond = {"sensor_noise": 0.02, "motion_noise": 0.05, "shield": False, **(conditions or {})}
    types = list(types or SCENARIO_TYPES)
    per, failures, t0 = {}, [], time.perf_counter()
    for ti, kind in enumerate(types):
        outcomes, s = [], seed_base + SCENARIO_TYPES_INDEX[kind] * 10_000
        while len(outcomes) < per_type:
            assert s < TRAIN_SEED_LIMIT
            try:
                world, analysis, _ = generate_scenario(kind, s, cfg.robot.radius)
            except RuntimeError:
                s += 1
                continue
            wd = world_to_dict(world)
            ep = record_episode(cfg, wd, policy, cond, s, agent, agent_cfg, source="failure-finder")
            outcomes.append(ep["outcome"])
            if ep["outcome"] != "success":
                cause = ep["metrics"]["collision"]["cause"] if ep["outcome"] == "collision" else "timeout"
                failures.append({"type": kind, "seed": s, "outcome": ep["outcome"], "cause": cause,
                                 "difficulty": (analysis.get("difficulty") or {}).get("score"),
                                 "local_minimum_trap": bool(analysis.get("local_minimum_trap")),
                                 "world": wd})
            s += 1
            if progress:
                progress(ti * per_type + len(outcomes), len(types) * per_type, kind)
        n = len(outcomes)
        per[kind] = {"episodes": n, "success": rate(outcomes.count("success"), n),
                     "collision": rate(outcomes.count("collision"), n), "timeout": rate(outcomes.count("timeout"), n)}
    total = sum(p["episodes"] for p in per.values())
    fails = len(failures)
    return {"policy": policy, "conditions": cond, "per_type_requested": per_type, "seed_base": seed_base,
            "created": time.time(), "seconds": round(time.perf_counter() - t0, 1),
            "overall": {"episodes": total, "failure": rate(fails, total),
                        "collision": rate(sum(f["outcome"] == "collision" for f in failures), total)},
            "per_type": per, "failures": failures}


SCENARIO_TYPES_INDEX = {k: i for i, k in enumerate(SCENARIO_TYPES)}


def report_lines(doc, title="Failure finder"):
    lines = [f"# {title}", "",
             f"Raw policy, no shield, {doc['per_type_requested']} fresh training-range scenarios per type "
             f"(seeds from {doc['seed_base']}). Failures = collision or timeout.", "",
             "| Scenario type | Success | Collision | Timeout |", "|---|---|---|---|"]
    for t, p in doc["per_type"].items():
        lines.append(f"| {t.replace('_', ' ')} | {p['success']['rate']:.0%} | {p['collision']['rate']:.0%} | {p['timeout']['rate']:.0%} |")
    o = doc["overall"]
    lines += ["", f"Overall failure rate {o['failure']['rate']:.1%} [{o['failure']['ci_low']:.1%}–{o['failure']['ci_high']:.1%}], "
              f"{len(doc['failures'])} failing maps saved for training."]
    return lines


def save_pool(doc, path):
    save_json(doc, path)
