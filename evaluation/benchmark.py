"""Headless evaluation on the shared benchmark (benchmark-v1: 9 scenario types x 5 = 45 unseen
scenarios), used by the validation check, the ablation study, the failure finder report and the
controller x robot matrix. Same episode runner and seeds as NEXUS benchmark runs, so numbers are
directly comparable with the studio's Reliability page.
"""
import json
import os

from evaluation.metrics import wilson_interval
from evaluation.recorder import record_episode
from server.stores import JsonCollection

BENCHMARK_ID = "benchmark-v1"
DEFAULT_CONDITIONS = {"sensor_noise": 0.02, "motion_noise": 0.05, "shield": False, "recovery": "open_space"}


def benchmark_scenarios(set_id=BENCHMARK_ID, data_dir="data"):
    scen = JsonCollection(os.path.join(data_dir, "scenarios"), "sc")
    sset = JsonCollection(os.path.join(data_dir, "scenario_sets"), "set").get(set_id)
    if sset is None:
        raise FileNotFoundError(f"scenario set {set_id} not found - open NEXUS once (it builds the benchmark) "
                                "or run a benchmark from the Model Registry")
    return [scen.get(i) for i in sset["scenario_ids"]]


def rate(k, n):
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": k / n if n else 0.0, "ci_low": lo, "ci_high": hi}


def evaluate_on_benchmark(cfg, policy_key, agent=None, agent_cfg=None, repeats=2, conditions=None,
                          scenarios=None, keep_episodes=False):
    """Runs every benchmark scenario `repeats` times (seed rule identical to NEXUS benchmark runs)."""
    cond = dict(DEFAULT_CONDITIONS, **(conditions or {}))
    scenarios = scenarios or benchmark_scenarios()
    outcomes, by_type, causes, eps = [], {}, {}, []
    for sc in scenarios:
        for r in range(repeats):
            seed = 10_000 * (1 + r) + (sc["seed"] % 10_000)
            ep = record_episode(cfg, sc["world"], policy_key, cond, seed, agent, agent_cfg, source="benchmark-cli")
            o = ep["outcome"]
            outcomes.append(o)
            by_type.setdefault(sc["type"], []).append(o)
            if o == "collision":
                c = ep["metrics"]["collision"]["cause"]
                causes[c] = causes.get(c, 0) + 1
            if keep_episodes:
                eps.append(ep)
    n = len(outcomes)
    res = {"policy": policy_key, "conditions": cond, "repeats": repeats, "episodes": n,
           "success": rate(outcomes.count("success"), n), "collision": rate(outcomes.count("collision"), n),
           "timeout": rate(outcomes.count("timeout"), n), "collision_causes": causes,
           "by_type": {t: {"success": rate(v.count("success"), len(v)), "collision": rate(v.count("collision"), len(v))}
                       for t, v in sorted(by_type.items())}}
    if keep_episodes:
        res["episode_records"] = eps
    return res


def check_validation(res, vcfg):
    """The project's validation criterion (config `validation`), applied to a benchmark result."""
    reasons = []
    if res["episodes"] < vcfg.min_episodes:
        reasons.append(f"only {res['episodes']} episodes (< {vcfg.min_episodes})")
    if res["collision"]["ci_high"] > vcfg.max_collision_upper_ci:
        reasons.append(f"collision 95% upper bound {res['collision']['ci_high']:.1%} > {vcfg.max_collision_upper_ci:.0%}")
    if res["success"]["ci_low"] < vcfg.min_success_lower_ci:
        reasons.append(f"success 95% lower bound {res['success']['ci_low']:.1%} < {vcfg.min_success_lower_ci:.0%}")
    return {"passed": not reasons, "reasons": reasons}


def fmt_rate(r):
    return f"{r['rate']:.1%} [{r['ci_low']:.1%}–{r['ci_high']:.1%}]"


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
