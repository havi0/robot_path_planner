"""Sim-to-Real Autonomous Robot Path Planning with Deep Reinforcement Learning.

Commands (run `python main.py <command> -h` for options):
    train-dqn        train the DQN agent in simulation
    train-qlearning  train the tabular Q-learning baseline
    evaluate         evaluate methods on held-out (unseen) maps
    experiments      run the full experiment suite and write results/
    demo             interactive Pygame simulator (train / evaluate live)
    safety-test      validate the safety layer with injected faults (no hardware)
    calibrate        estimate linear/angular motion scale factors
    monitor          monitoring window for a robot backend (sim or ROS 2)
    deploy           run a trained policy on a backend (sim or ROS 2 hardware)
    studio           NEXUS web studio (FastAPI backend + React UI) on http://127.0.0.1:8000
    validate         check a model against the validation criterion (shared benchmark)
    find-failures    find maps the policy fails on, saved as a hard pool for training
    virtual-robot    simulated robot speaking the ESP32 Wi-Fi protocol (rehearse without hardware)
    arena-sim        run a real test arena's goals in simulation (sim-vs-real twin)
    sim-vs-real      compare logged real trials with their simulated twin
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config  # noqa: E402


def cmd_studio(args, cfg):
    import uvicorn
    from server.app import create_app
    if not os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "studio", "dist")):
        print("Frontend not built yet: run `npm install && npm run build` in studio/ (API still starts).")
    print(f"NEXUS studio -> http://{args.host}:{args.port}")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


def cmd_train_dqn(args, cfg):
    from training.train_dqn import train_dqn
    from visualization.plots import plot_training_run
    if args.steps:
        cfg.training.total_steps = args.steps
    hard = None
    if args.hard_pool:
        from training.mix import load_hard_pool
        hard = load_hard_pool(args.hard_pool)
        if cfg.training.scenario_mix.p_hard <= 0:
            cfg.training.scenario_mix.p_hard = 0.3
        print(f"Hard pool: {len(hard)} failing maps, replayed in {cfg.training.scenario_mix.p_hard:.0%} of episodes")
    trainer = train_dqn(cfg, args.run_dir, export_to=args.export, init_from=args.init_from, hard_pool=hard)
    plot_training_run(trainer.run_dir, "DQN")
    print(f"Training plots saved in {trainer.run_dir}")


def cmd_train_qlearning(args, cfg):
    from training.train_qlearning import train_qlearning
    from visualization.plots import plot_training_run
    if args.episodes:
        cfg.qlearning.episodes = args.episodes
    run_dir = train_qlearning(cfg, args.run_dir, export_to=args.export)
    plot_training_run(run_dir, "Q-learning")


def cmd_arena_sim(args, cfg):
    """Simulated twin of a real test arena: same goals, model, shield and recovery as the real trials."""
    from evaluation.arena import load_arena, run_sim_twin
    a = load_arena(args.arena)
    rows = run_sim_twin(cfg, a, args.model, repeats=args.repeats, shield=not args.no_shield, out=args.out)
    for gi in range(len(a["goals"])):
        rs = [r for r in rows if r["goal_index"] == gi]
        print(f"goal {gi}: {sum(r['outcome'] == 'success' for r in rs)}/{len(rs)} success, "
              f"{sum(r['outcome'] == 'contact' for r in rs)} contacts")
    print(f"Appended {len(rows)} simulated trials to {args.out}")


def cmd_sim_vs_real(args, cfg):
    from evaluation.arena import compare
    r = compare(args.real, args.sim, arena=args.arena_name, model=args.model)
    print(r["table"])


def cmd_virtual_robot(args, cfg):
    from backends.wifi_sim_robot import serve
    serve(cfg, port=args.port, map_seed=args.map_seed, host=args.host)


def cmd_validate(args, cfg):
    """Check a model against the project's validation criterion on the shared benchmark."""
    from evaluation.benchmark import check_validation, evaluate_on_benchmark, fmt_rate, save_json
    from evaluation.evaluate import load_dqn
    agent, acfg = load_dqn(args.model)
    cond = {"shield": args.shield}
    if args.latency:
        cond.update(cmd_latency=args.latency[0], motor_tau=args.latency[1])
    r = evaluate_on_benchmark(cfg, "dqn_recovery" if args.recovery else "dqn", agent, acfg, repeats=args.repeats, conditions=cond)
    v = check_validation(r, cfg.validation)
    print(f"{args.model}: {r['episodes']} episodes, shield={'on' if args.shield else 'off'}, recovery={'on' if args.recovery else 'off'}")
    print(f"  success   {fmt_rate(r['success'])}")
    print(f"  collision {fmt_rate(r['collision'])}   causes: {r['collision_causes']}")
    print(f"  timeout   {fmt_rate(r['timeout'])}")
    for t, b in r["by_type"].items():
        print(f"    {t:22s} success {b['success']['rate']:.0%}  collision {b['collision']['rate']:.0%}")
    crit = "policy alone, no shield" if not (args.shield or args.recovery) else "NOTE: criterion is defined for the policy alone"
    print(f"VALIDATION ({crit}): {'PASSED' if v['passed'] else 'FAILED'}" + ("" if v["passed"] else " - " + "; ".join(v["reasons"])))
    if args.out:
        save_json({"model": args.model, "result": r, "validation": v}, args.out)


def cmd_find_failures(args, cfg):
    from evaluation.evaluate import load_dqn
    from scenarios.failure_finder import find_failures, report_lines, save_pool
    agent, acfg = load_dqn(args.model)
    doc = find_failures(cfg, agent, acfg, per_type=args.per_type,
                        progress=lambda i, n, k: print(f"\r  {i}/{n} {k:22s}", end="", flush=True))
    print()
    doc["model"] = args.model
    save_pool(doc, args.out)
    print("\n".join(report_lines(doc)))
    print(f"Saved to {args.out} - train on it with: python main.py train-dqn --init-from {args.model} --hard-pool {args.out}")


def _load_methods(names, cfg, dqn_path, q_path):
    from evaluation.evaluate import dqn_method, load_dqn, load_qlearning, planner_methods, qlearning_method
    methods = []
    if "dqn" in names:
        methods.append(dqn_method(load_dqn(dqn_path)[0]))
    if "qlearning" in names:
        methods.append(qlearning_method(load_qlearning(q_path)[0]))
    planners = {m.name.lower().replace("*", "star"): m for m in planner_methods(cfg)}
    methods += [planners[n] for n in ("astar", "dijkstra") if n in names]
    return methods


def cmd_evaluate(args, cfg):
    from evaluation.evaluate import evaluate_method, heldout_seeds
    names = ["dqn", "qlearning", "astar", "dijkstra"] if "all" in args.methods else args.methods
    seeds = heldout_seeds(cfg, args.episodes)
    print(f"Evaluating on {len(seeds)} held-out maps (density={args.density or cfg.world.obstacle_density}, "
          f"safety shield={'on' if args.safety else 'off'})")
    print(f"{'method':<12}{'success':>9}{'95% CI':>15}{'collision':>11}{'timeout':>9}"
          f"{'path/opt':>10}{'steps':>8}{'infer ms':>10}{'plan ms':>9}")
    for m in _load_methods(names, cfg, args.model, args.qmodel):
        s, _ = evaluate_method(cfg, m, seeds, use_safety=args.safety, density=args.density,
                               sensor_noise=args.sensor_noise, motion_noise=args.motion_noise,
                               num_movers=args.movers)
        print(f"{m.name:<12}{s['success_rate']:>9.2f}   [{s['success_ci_low']:.2f}, {s['success_ci_high']:.2f}]"
              f"{s['collision_rate']:>11.2f}{s['timeout_rate']:>9.2f}{s['mean_path_ratio_success']:>10.2f}"
              f"{s['mean_steps_success']:>8.1f}{s['mean_inference_ms']:>10.3f}{s['mean_planning_ms']:>9.1f}")


def cmd_experiments(args, cfg):
    from evaluation.experiments import run_all
    if args.episodes:
        cfg.evaluation.episodes_per_setting = args.episodes
    run_all(cfg, args.model, args.qmodel, args.out, args.only,
            run_dirs={"DQN": args.dqn_run, "Q-learning": args.q_run})


def cmd_demo(args, cfg):
    from visualization.pygame_app import SimulatorApp
    SimulatorApp(cfg, args.model, args.qmodel).run()


def cmd_safety_test(args, cfg):
    from evaluation.safety_validation import run_safety_validation
    ok = run_safety_validation(cfg, args.model)
    sys.exit(0 if ok else 1)


def _make_backend(name, cfg, profile_path=None, robot_ip=None):
    if name == "sim":
        from backends.simulation_backend import SimulationBackend
        backend = SimulationBackend(cfg)
        backend.new_episode(map_seed=cfg.evaluation.heldout_seed_offset + 999, randomize=True)
        return backend
    from config import load_robot_profile
    profile = load_robot_profile(profile_path)
    if name == "wifi":
        from backends.wifi_backend import WifiBackend
        backend = WifiBackend(profile, cfg.sensor, robot_ip=robot_ip)
    else:
        from backends.hardware_backend import HardwareBackend
        backend = HardwareBackend(profile, cfg.sensor)
    backend.connect()
    return backend


def cmd_calibrate(args, cfg):
    from navigation.calibration import calibrate
    backend = _make_backend(args.backend, cfg, args.profile, getattr(args, "robot_ip", None))
    try:
        calibrate(backend, cfg, distance=args.distance, angle_deg=args.angle,
                  interactive=args.backend != "sim")
    finally:
        backend.disconnect()


def cmd_monitor(args, cfg):
    from visualization.hardware_monitor import HardwareMonitor
    backend = _make_backend(args.backend, cfg, args.profile, getattr(args, "robot_ip", None))
    try:
        HardwareMonitor(backend, cfg, args.model if args.drive else None).run()
    finally:
        backend.disconnect()


def cmd_deploy(args, cfg):
    from evaluation.evaluate import Method, load_dqn, with_recovery
    from navigation.actions import DiscreteActionSpace
    from navigation.controller import NavigationController
    from navigation.policies import DQNPolicy
    from safety.safety_layer import SafetyLayer
    from sensors.observation import observation_builder_from_config

    agent, train_cfg = load_dqn(args.model)    # use the TRAINING config for obs/actions
    policy = DQNPolicy(agent)
    if not args.no_recovery:
        policy = with_recovery(Method("DQN", policy), train_cfg, escape="open_space").policy
    arena = None
    if args.arena:
        from evaluation.arena import arena_world, goal_in_odometry, load_arena
        arena = load_arena(args.arena)
    backend = _make_backend(args.backend, train_cfg, args.profile, getattr(args, "robot_ip", None))
    if arena and args.backend == "sim":
        backend.new_episode(map_seed=args.goal_index, world=arena_world(arena, args.goal_index))
    if args.goal:
        goal = tuple(args.goal)
    elif arena:
        goal = backend.world.goal if args.backend == "sim" else goal_in_odometry(arena, args.goal_index)
    elif hasattr(backend, "world"):
        goal = backend.world.goal
    else:
        backend.disconnect()
        raise SystemExit("A goal is required on a real robot: --goal X Y (odometry frame) or --arena FILE --goal-index N")
    if args.predictive:
        cfg.safety.predictive = cfg.safety.evasive = True
    if args.bumper:      # creep into tight spots; only safe with a physical bumper switch (BUILD_GUIDE)
        cfg.safety["bumper_creep_speed"] = cfg.bumper.creep_speed
        if args.backend == "sim":
            backend.bumper = True
    safety = SafetyLayer(cfg.safety, train_cfg.robot.radius)       # safety is never optional here
    ctrl = NavigationController(backend, policy, observation_builder_from_config(train_cfg),
                                DiscreteActionSpace.from_config(train_cfg), train_cfg.robot.control_dt,
                                train_cfg.world.goal_radius, safety)
    if args.route:
        from navigation.route_guide import RouteGuide
        ctrl.core.route = RouteGuide(train_cfg.robot.radius)
    if args.bumper:
        from navigation.bumper import BumpReaction
        ctrl.core.bumper = BumpReaction(cfg.bumper, train_cfg.robot.control_dt)
    print(f"Deploying on '{backend.name}' to goal {goal}. Ctrl+C = emergency stop.")
    try:
        res = ctrl.run(goal, args.max_steps,
                       on_step=lambda r: print(f"\rpose=({r.pose.x:.2f},{r.pose.y:.2f}) "
                                               f"dist={r.distance_to_goal:.2f} cmd=({r.executed.v:.2f},{r.executed.w:.2f}) "
                                               f"{','.join(r.safety.reasons) if r.safety else ''}      ", end="")
                       if r.pose else None)
        print(f"\nResult: {res.outcome} after {res.steps} steps, path {res.path_length:.2f} m, "
              f"safety interventions {res.safety_interventions} {res.safety_reasons}, bumps {res.bumps}")
        if args.log or args.backend != "sim":
            _log_trial(args, train_cfg, backend, res, goal, arena)
    except KeyboardInterrupt:
        safety.estop.trigger("keyboard")
        backend.stop()
        print("\nEMERGENCY STOP: robot stopped.")
    finally:
        backend.disconnect()


def _ask(prompt, default=""):
    try:
        v = input(prompt).strip()
    except EOFError:
        v = ""
    return v or default


def _log_trial(args, train_cfg, backend, res, goal, arena):
    """Append one trial to results/real_trials.csv. On a real robot the operator confirms the outcome
    (the robot has no contact sensor) and enters the end position measured on the floor."""
    import math
    import time as _t
    from evaluation.arena import append_trial, odometry_to_arena
    real = args.backend != "sim"
    pose = backend.get_pose()
    auto = {"success": "success", "collision": "contact", "timeout": "timeout", "aborted": "e-stop"}.get(res.outcome, res.outcome)
    st = backend.status() if hasattr(backend, "status") else {}
    if st.get("estop"):
        auto = "e-stop"
    outcome, mx, my, notes = auto, "", "", ""
    if real:
        ans = _ask(f"Outcome? [s]uccess / [c]ontact / [e]-stop / [t]imeout (Enter = {auto}): ").lower()
        outcome = {"s": "success", "c": "contact", "e": "e-stop", "t": "timeout"}.get(ans[:1], auto)
        m = _ask("Measured end position 'x y' in the arena frame, metres (Enter to skip): ")
        if m:
            mx, my = (float(v) for v in m.replace(",", " ").split()[:2])
        notes = _ask("Notes (Enter to skip): ")
    if pose is not None:
        ox, oy = odometry_to_arena(arena, pose.x, pose.y) if (arena and real) else (pose.x, pose.y)
    else:
        ox = oy = ""
    gx, gy = arena["goals"][args.goal_index] if arena else goal
    err = round(math.hypot(ox - mx, oy - my), 3) if mx != "" and ox != "" else ""
    if mx != "" and outcome == "success" and math.hypot(mx - gx, my - gy) > train_cfg.world.goal_radius:
        print(f"NOTE: measured end point is {math.hypot(mx - gx, my - gy):.2f} m from the goal (more than the goal radius); "
              "odometry drifted - consider recording this trial as a timeout.")
    lat = st.get("latency_ms") or {}
    limits = (getattr(backend, "profile", None) or {}).get("limits") or {}
    row = {"time": _t.strftime("%Y-%m-%d %H:%M:%S"), "where": "real" if real else "sim",
           "arena": arena["name"] if arena else "", "goal_index": args.goal_index if arena else "",
           "goal_x": gx, "goal_y": gy, "model": args.model, "speed_limit": limits.get("max_linear_speed", ""),
           "shield": True, "outcome_auto": res.outcome, "outcome": outcome, "measured_x": mx, "measured_y": my,
           "odom_x": round(ox, 3) if ox != "" else "", "odom_y": round(oy, 3) if oy != "" else "", "odom_error_m": err,
           "duration_s": round(res.duration, 2), "steps": res.steps, "path_length_m": round(res.path_length, 3),
           "safety_interventions": res.safety_interventions, "safety_reasons": res.safety_reasons,
           "inference_ms": round(res.mean_inference_ms, 3), "loop_latency_mean_ms": lat.get("mean") or "",
           "loop_latency_max_ms": lat.get("max") or "", "notes": notes}
    path = "results/real_trials.csv" if real else "results/sim_deploy_trials.csv"
    append_trial(row, path)
    print(f"Trial logged to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML config (default: config/default.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                   help="override a config value (repeatable), e.g. --set training.total_steps=1000")
    sub = p.add_subparsers(dest="command", required=True)

    def model_args(sp):
        sp.add_argument("--model", default="models/dqn.pt")
        sp.add_argument("--qmodel", default="models/qlearning.pt")

    sp = sub.add_parser("train-dqn")
    sp.add_argument("--steps", type=int)
    sp.add_argument("--run-dir")
    sp.add_argument("--export", default="models/dqn.pt")
    sp.add_argument("--init-from", help="warm-start from this checkpoint (fine-tuning)")
    sp.add_argument("--hard-pool", help="failure-finder pool (JSON) to replay during training")
    sp.set_defaults(func=cmd_train_dqn)

    sp = sub.add_parser("validate", help="check a model against the validation criterion on the shared benchmark")
    sp.add_argument("--model", default="models/dqn.pt")
    sp.add_argument("--repeats", type=int, default=2)
    sp.add_argument("--shield", action="store_true")
    sp.add_argument("--recovery", action="store_true")
    sp.add_argument("--latency", type=float, nargs=2, metavar=("DELAY_S", "MOTOR_TAU_S"))
    sp.add_argument("--out")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("arena-sim", help="run a real test arena's goals in simulation (sim-vs-real twin)")
    sp.add_argument("--arena", required=True)
    sp.add_argument("--model", default="models/dqn.pt")
    sp.add_argument("--repeats", type=int, default=5)
    sp.add_argument("--no-shield", action="store_true")
    sp.add_argument("--out", default="results/sim_trials.csv")
    sp.set_defaults(func=cmd_arena_sim)

    sp = sub.add_parser("sim-vs-real", help="compare real trials with their simulated twin")
    sp.add_argument("--real", default="results/real_trials.csv")
    sp.add_argument("--sim", default="results/sim_trials.csv")
    sp.add_argument("--arena-name", default=None)
    sp.add_argument("--model", default=None)
    sp.set_defaults(func=cmd_sim_vs_real)

    sp = sub.add_parser("virtual-robot", help="simulated robot speaking the ESP32 Wi-Fi protocol (rehearse without hardware)")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=4210)
    sp.add_argument("--map-seed", type=int, default=1)
    sp.set_defaults(func=cmd_virtual_robot)

    sp = sub.add_parser("find-failures", help="search fresh training-range scenarios for maps the policy fails on")
    sp.add_argument("--model", default="models/dqn.pt")
    sp.add_argument("--per-type", type=int, default=40)
    sp.add_argument("--out", default="data/hard_pools/hard-pool.json")
    sp.set_defaults(func=cmd_find_failures)

    sp = sub.add_parser("train-qlearning")
    sp.add_argument("--episodes", type=int)
    sp.add_argument("--run-dir")
    sp.add_argument("--export", default="models/qlearning.pt")
    sp.set_defaults(func=cmd_train_qlearning)

    sp = sub.add_parser("evaluate")
    model_args(sp)
    sp.add_argument("--methods", nargs="+", default=["all"],
                    choices=["all", "dqn", "qlearning", "astar", "dijkstra"])
    sp.add_argument("--episodes", type=int, default=100)
    sp.add_argument("--density", type=float)
    sp.add_argument("--sensor-noise", type=float)
    sp.add_argument("--motion-noise", type=float)
    sp.add_argument("--movers", type=int, help="number of moving obstacles")
    sp.add_argument("--safety", action="store_true", help="run with the safety shield")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("experiments")
    model_args(sp)
    sp.add_argument("--episodes", type=int, help="episodes per setting")
    sp.add_argument("--out", default="results")
    sp.add_argument("--only", nargs="*",
                    help="subset of: training comparison density generalization noise dynamic")
    sp.add_argument("--dqn-run", help="DQN training run dir (for training curves)")
    sp.add_argument("--q-run", help="Q-learning training run dir (for training curves)")
    sp.set_defaults(func=cmd_experiments)

    sp = sub.add_parser("demo")
    model_args(sp)
    sp.set_defaults(func=cmd_demo)

    sp = sub.add_parser("studio")
    sp.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other machines on the network")
    sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(func=cmd_studio)

    sp = sub.add_parser("safety-test")
    model_args(sp)
    sp.set_defaults(func=cmd_safety_test)

    for name, fn in (("calibrate", cmd_calibrate), ("monitor", cmd_monitor), ("deploy", cmd_deploy)):
        sp = sub.add_parser(name)
        sp.add_argument("--backend", choices=["sim", "ros2", "wifi"], default="sim")
        sp.add_argument("--robot-ip", default=None, help="wifi backend: robot address (default from the profile)")
        sp.add_argument("--profile", default=None, help="robot profile YAML (hardware)")
        model_args(sp)
        if name == "calibrate":
            sp.add_argument("--distance", type=float, default=1.0)
            sp.add_argument("--angle", type=float, default=360.0)
        if name == "monitor":
            sp.add_argument("--drive", action="store_true", help="let the DQN drive while monitoring")
        if name == "deploy":
            sp.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"))
            sp.add_argument("--max-steps", type=int, default=400)
            sp.add_argument("--no-recovery", action="store_true", help="disable stuck-recovery behaviour")
            sp.add_argument("--arena", help="arena YAML (see evaluation/arena.py); goal chosen with --goal-index")
            sp.add_argument("--goal-index", type=int, default=0)
            sp.add_argument("--log", action="store_true", help="also log simulated runs (real runs are always logged)")
            sp.add_argument("--predictive", action="store_true",
                            help="shield also tracks moving obstacles and may evade (results/dynamic_benchmark.md)")
            sp.add_argument("--route", action="store_true",
                            help="go the long way round gaps too narrow for the robot (results/route_guide.md)")
            sp.add_argument("--bumper", action="store_true",
                            help="robot has a front bumper switch: creep into tight spots, back off + turn after a "
                                 "touch (results/bumper.json). Do NOT use on a robot without the switch")
        sp.set_defaults(func=fn)

    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    args.func(args, cfg)


if __name__ == "__main__":
    main()
