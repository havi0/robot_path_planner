import clsx from "clsx";
import { motion } from "framer-motion";
import { Activity, AlertTriangle, ArrowRight, ArrowUpRight, Bot, Boxes, CheckCircle2, CircleDot, Cpu, FlaskConical, Info, ListVideo, Map as MapIcon, Rocket, Route, Shapes, ShieldCheck, Shuffle, XCircle, Zap } from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { SimCanvas } from "../components/sim/SimCanvas";
import { Scene3DView } from "../components/three/Scene3DView";
import { AnimatedNumber, LidarRadar, rolling, Sparkline, TelemetryTicker } from "../components/dashboard/widgets";
import { HowItLearns } from "../components/story/HowItLearns";
import { HeroSection } from "../components/ui/hero-section-dark";
import { useTilt } from "../components/ui/tilt";
import { WorkflowSteps } from "../components/workflow/WorkflowSteps";
import { Button } from "../components/ui/button";
import { Collapsible } from "../components/ui/collapsible";
import { Badge, EmptyState, StatusDot } from "../components/ui/feedback";
import { Metric } from "../components/ui/metric";
import { useAction } from "../components/ui/overlay";
import { KeyValue, Panel } from "../components/ui/panel";
import { api, type TrainRequest } from "../lib/api";
import { clock, fmt, int, pct } from "../lib/format";
import { useLive } from "../lib/live";
import { usePrefs } from "../lib/prefs";
import type { EventLevel, Experiment } from "../lib/types";

const PRESETS: { label: string; desc: string; req: TrainRequest }[] = [
  { label: "Quick DQN", desc: "300 episodes · ~2 min", req: { name: "Quick DQN", algorithm: "dqn", episodes: 300, eval_every: 10000 } },
  { label: "Standard DQN", desc: "1,500 episodes · report settings", req: { name: "Standard DQN", algorithm: "dqn", episodes: 1500 } },
  { label: "Q-learning baseline", desc: "3,000 episodes · tabular", req: { name: "Q-learning baseline", algorithm: "qlearning", episodes: 3000, eps_decay: 2000 } },
];

const levelIcon: Record<EventLevel, { icon: typeof Info; cls: string }> = {
  info: { icon: Info, cls: "text-cyan" },
  success: { icon: CheckCircle2, cls: "text-good" },
  warning: { icon: AlertTriangle, cls: "text-warn" },
  error: { icon: XCircle, cls: "text-bad" },
};

export function Overview() {
  const nav = useNavigate();
  const run = useAction();
  const connection = useLive((s) => s.connection);
  const sim = useLive((s) => s.sim);
  const training = useLive((s) => s.training);
  const episodes = useLive((s) => s.episodes);
  const events = useLive((s) => s.events);
  const models = useLive((s) => s.models);
  const hardware = useLive((s) => s.hardware);
  const { uiMode, reduceMotion } = usePrefs();
  const [leaving, setLeaving] = useState(false);
  /** Cinematic hand-off to the simulator: the scene pushes in, then the route changes (instant with reduced motion). */
  const launch = () => {
    if (reduceMotion || window.matchMedia("(prefers-reduced-motion: reduce)").matches) { nav("/simulation"); return; }
    setLeaving(true);
    window.setTimeout(() => nav("/simulation"), 420);
  };
  const beginner = uiMode === "beginner";
  const [experiments, setExperiments] = useState<Experiment[] | null>(null);
  const lastEvalSeq = events.filter((e) => e.category === "evaluation" || e.category === "training").slice(-1)[0]?.seq ?? 0;

  useEffect(() => {
    api.experiments.list().then(setExperiments).catch(() => setExperiments([]));
  }, [lastEvalSeq]);

  const online = connection === "online";
  const navOnline = online && !!sim && !!models?.dqn;
  const running = training?.status === "running" || training?.status === "paused";
  const robotUntrainable = sim?.robot_profile ? !sim.robot_profile.training : false;

  const sparks = useMemo(() => {
    const ep = episodes.slice(-200);
    return {
      reward: rolling(ep.map((e) => e.reward), 20),
      success: rolling(ep.map((e) => (e.outcome === "success" ? 1 : 0)), 20),
      collision: rolling(ep.map((e) => (e.outcome === "collision" ? 1 : 0)), 20),
    };
  }, [episodes]);

  const trend = useMemo(() => {
    if (episodes.length < 100) return null;
    const a = episodes.slice(-50), b = episodes.slice(-100, -50);
    const rate = (xs: typeof a) => xs.filter((e) => e.outcome === "success").length / xs.length;
    const d = rate(a) - rate(b);
    return { delta: d, goodWhenUp: true, label: `${(d * 100).toFixed(0)} pts vs prev. 50` };
  }, [episodes]);

  const systemRows = (
    <>
            <KeyValue label="Backend API" value={connection} tone={online ? "good" : "bad"} />
            <KeyValue label="Simulation engine" value={sim ? sim.status : "—"} tone={sim ? undefined : "muted"} />
            <KeyValue label="Navigation policy (DQN)" value={models?.dqn ? models.dqn.label : "not loaded"} tone={models?.dqn ? undefined : "warn"} />
            <KeyValue label="Training" value={training?.status ?? "—"} />
            <KeyValue label="Hardware bridge" value={hardware ? (hardware.status === "connected" ? (hardware.simulated ? "loopback (simulated)" : "robot connected") : "disconnected") : "—"}
              tone={hardware?.status === "connected" && !hardware.simulated ? "good" : "muted"} />
            <KeyValue label="ROS 2" value={hardware?.ros2_available ? "available" : "not installed"} tone={hardware?.ros2_available ? "good" : "muted"} />
            <Button variant="ghost" size="sm" className="mt-2 w-full" onClick={() => nav("/hardware")} icon={<Cpu className="h-3.5 w-3.5" />}>Hardware Bridge</Button>
    </>
  );

  const lastTest = useMemo(() => {
    for (const e of experiments ?? []) {
      const t = e.evaluations.filter((v) => v.kind === "test" && v.results).slice(-1)[0];
      if (t?.results) return { exp: e, res: Object.values(t.results)[0] };
    }
    return null;
  }, [experiments]);

  return (
    <div className="space-y-5 p-4">
      <HeroSection
        className="-mx-4 -mt-4"
        title={<>Welcome to NEXUS · explore the robots</>}
        onTitleClick={() => nav("/robots")}
        subtitle={{ regular: "Teach robots ", gradient: "to navigate." }}
        description="Reinforcement learning lets a robot learn by trial and error - rewarded for reaching goals, penalised for collisions. Pick a robot, train its policy and watch it navigate on its own."
        ctaText="Launch Simulation"
        onCtaClick={launch}
        secondaryActions={
          <>
            <button onClick={() => nav("/robots")} className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-6 py-[15px] text-[14px] text-gray-200 transition-colors hover:border-white/20 hover:bg-white/[0.06]">
              <Shapes className="h-4 w-4" /> Explore Robots
            </button>
            <button onClick={() => nav("/training")} className="group inline-flex items-center gap-1.5 px-3 py-3 text-[14px] text-gray-400 hover:text-white">
              Open Training Lab <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
            </button>
          </>
        }
        meta={
          <div className="mono flex flex-wrap justify-center gap-x-4 gap-y-1 pt-4 text-[10.5px] tracking-[0.12em] text-ink-3">
            <span>DOUBLE DQN</span><span>Q-LEARNING</span><span>A* / DIJKSTRA</span><span>24-BEAM LIDAR</span><span>SAFETY SHIELD</span><span>ROS 2 BRIDGE</span>
          </div>
        }
        gridOptions={{ angle: 65, opacity: 0.55, cellSize: 50, lineColor: "#3b3852" }}
        preview={
          <motion.div initial={{ opacity: 0, y: 40 }} animate={leaving ? { opacity: 1, y: 0, scale: 1.04 } : { opacity: 1, y: 0, scale: 1 }}
            transition={{ duration: leaving ? 0.42 : 0.9, delay: leaving ? 0 : 0.25, ease: [0.2, 0.8, 0.2, 1] }}
            className="overflow-hidden rounded-xl border border-white/10 bg-[#0c0d11] shadow-[0_40px_120px_-40px_rgba(139,124,246,0.45)]">
            <div className="flex items-center gap-3 border-b border-white/[0.06] bg-white/[0.02] px-4 py-2.5">
              <span className="flex gap-1.5" aria-hidden><span className="h-2.5 w-2.5 rounded-full bg-white/15" /><span className="h-2.5 w-2.5 rounded-full bg-white/15" /><span className="h-2.5 w-2.5 rounded-full bg-white/15" /></span>
              <span className="text-[12px] text-ink-3">Live simulation</span>
              <span className="ml-auto inline-flex items-center gap-2 text-[11.5px]">
                {navOnline ? <><StatusDot tone="good" pulse /><span className="text-good">Policy loaded</span></>
                  : <><StatusDot tone={online ? "warn" : "bad"} /><span className="text-ink-2">{online ? "No navigation policy loaded" : "Backend offline"}</span></>}
              </span>
            </div>
            <div className="relative h-[420px] md:h-[520px]">
              {sim ? (
                <Scene3DView variant="hero" heroFraming="center" world={sim.world} robot={sim.robot} robotVisual={sim.robot_profile?.visual} trail={sim.trail} sensor={sim.sensor}
                  plannedPath={sim.planned_path} referencePath={sim.reference_path} routeFromReference collisions={sim.collisions} outcome={sim.outcome} active={sim.status === "running"}
                  fallback={<SimCanvas world={sim.world} robot={sim.robot} trail={sim.trail} sensor={sim.sensor} collisions={sim.collisions} outcome={sim.outcome}
                    compact active={sim.status === "running"} options={{ grid: true, trail: true, sensors: true }} />} />
              ) : (
                <div className="flex h-full items-center"><EmptyState icon={<Bot className="h-4 w-4" />} title="Simulation not connected">The live robot appears here once the backend is online.</EmptyState></div>
              )}
              {sim && (
                <div className="pointer-events-none absolute bottom-4 left-4 flex items-center gap-2.5 rounded-xl border border-white/[0.07] bg-[#0d0e13]/75 px-3 py-2 backdrop-blur-md">
                  <Badge tone={sim.status === "running" ? "violet" : "muted"} pulse={sim.status === "running"}>Live · {sim.status}</Badge>
                  <span className="text-[11.5px] text-ink-2">{sim.robot_profile ? <><span className="text-ink">{sim.robot_profile.name}</span> · </> : null}{sim.policies[sim.policy]} · episode <span className="mono">{sim.episode}</span></span>
                </div>
              )}
              {sim && sim.reference_path.length > 1 && !sim.planned_path.length && (
                <span className="pointer-events-none absolute bottom-5 right-5 hidden text-[11px] text-ink-3 md:inline">blue route = A* reference path</span>
              )}
            </div>
          </motion.div>
        }
      />

      {/* -------- live telemetry ticker -------- */}
      <TelemetryTicker sim={sim} />

      {/* -------- mission control: live LiDAR + performance -------- */}
      <Reveal className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)]">
        <div className="panel flex flex-col p-4">
          <div className="flex items-baseline justify-between">
            <div>
              <div className="eyebrow mb-1">Live sensor</div>
              <h2 className="text-[16px] font-semibold tracking-[-0.01em] text-ink" data-learn="lidar">LiDAR scan</h2>
            </div>
            <span className="mono text-[10.5px] text-ink-3">{sim ? `${sim.sensor.ranges.length} beams · heading up` : ""}</span>
          </div>
          <div className="mt-3 flex-1"><LidarRadar sim={sim} /></div>
        </div>
        <div className="flex min-w-0 flex-col gap-3">
          <div className="flex flex-wrap items-end justify-between gap-2 px-1">
            <div>
              <div className="eyebrow mb-1">Performance</div>
              <h2 className="text-[22px] font-semibold leading-tight tracking-[-0.02em] text-ink">Latest training run</h2>
            </div>
            <p className="text-[12px] text-ink-3">Real episodes only{episodes.length > 1 ? ` · sparklines = last ${Math.min(episodes.length, 200)} training episodes` : ""}</p>
          </div>
          <div className="grid flex-1 grid-cols-2 gap-3 md:grid-cols-3">
            <Metric label="Current episode" value={training?.episode ? <AnimatedNumber value={training.episode} format={(v) => int(Math.round(v))} /> : null} accent={running}
              sub={training?.experiment_id ? `${training.algorithm?.toUpperCase()} · ${training.status}` : "no run this session"} icon={<CircleDot className="h-3.5 w-3.5" />}
              empty="Start a training run to see progress" />
            <Metric label="Mean reward" value={training?.mean_reward != null ? <AnimatedNumber value={training.mean_reward} format={(v) => fmt(v, 1)} /> : null}
              sub={training?.window ? `last ${training.window} episodes` : "train to populate"} icon={<Zap className="h-3.5 w-3.5" />}
              empty="Appears after training episodes finish" spark={<Sparkline values={sparks.reward} />} />
            <Metric label="Goal success" value={training?.success_rate != null ? <AnimatedNumber value={training.success_rate} format={pct} /> : null} trend={trend}
              sub={!trend && training?.window ? `last ${training.window} episodes` : !training?.window ? "train to populate" : undefined} icon={<CheckCircle2 className="h-3.5 w-3.5" />}
              empty="Share of episodes reaching the goal" spark={<Sparkline values={sparks.success} domain={[0, 1]} color="#3fb950" />} />
            <Metric label="Collision rate" value={training?.collision_rate != null ? <AnimatedNumber value={training.collision_rate} format={pct} /> : null}
              sub={training?.window ? `last ${training.window} episodes` : "train to populate"} icon={<XCircle className="h-3.5 w-3.5" />}
              empty="Share of episodes ending in a crash" spark={<Sparkline values={sparks.collision} domain={[0, 1]} color="#d95926" />} />
            <Metric label="Avg path length" value={lastTest?.res.mean_path_length_success != null ? <AnimatedNumber value={lastTest.res.mean_path_length_success} format={(v) => fmt(v)} /> : null} unit="m"
              sub={lastTest ? `last evaluation · ${lastTest.exp.name}` : "evaluate a policy"} icon={<Route className="h-3.5 w-3.5" />}
              empty="Press Evaluate in the Training Lab" />
            <Metric label="Training speed" value={training?.status === "running" && training.throughput ? <AnimatedNumber value={training.throughput} format={(v) => int(Math.round(v))} /> : null} unit="steps/s"
              sub={training?.status === "running" ? "measured, 10 s window" : "no active run"} icon={<Rocket className="h-3.5 w-3.5" />}
              empty="Measured while training runs" />
          </div>
        </div>
      </Reveal>

      {beginner && (
        <Reveal className="panel p-4">
          <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
            <h2 className="text-[14px] font-semibold text-ink">Your workflow</h2>
            <span className="text-[11.5px] text-ink-3">Each step shows live status · hover a label for an explanation · switch to Advanced for every setting</span>
          </div>
          <WorkflowSteps />
        </Reveal>
      )}

      {/* -------- scrollytelling -------- */}
      <HowItLearns experiments={experiments} reduceMotion={reduceMotion} />

      <Reveal className="grid gap-4 xl:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        {/* -------- activity -------- */}
        <Panel className="self-start" title="Recent activity" eyebrow="Event stream" actions={<span className="mono text-[10.5px] text-ink-3">{events.length} events</span>} bodyClassName="!p-0">
          {events.length === 0 ? (
            <EmptyState icon={<Activity className="h-4 w-4" />} title="No events yet">Training, simulation and hardware events appear here in real time.</EmptyState>
          ) : (
            <ol className="max-h-[380px] divide-y divide-line overflow-y-auto">
              {[...events].reverse().slice(0, 40).map((e) => {
                const L = levelIcon[e.level];
                return (
                  <motion.li key={e.seq} initial={{ opacity: 0, x: -4 }} animate={{ opacity: 1, x: 0 }} className="flex items-start gap-3 px-4 py-2.5">
                    <span className={clsx("mt-px flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-white/[0.04]", L.cls)}><L.icon className="h-3.5 w-3.5" /></span>
                    <div className="min-w-0 flex-1 text-[12.5px] leading-5 text-ink-2">{e.message}</div>
                    <span className="mono shrink-0 rounded-md bg-white/[0.04] px-1.5 py-px text-[10px] uppercase text-ink-3">{e.category}</span>
                    <span className="mono w-16 shrink-0 text-right text-[10.5px] leading-5 text-ink-3">{clock(e.time)}</span>
                  </motion.li>
                );
              })}
            </ol>
          )}
        </Panel>

        <div className="space-y-4">
          {/* -------- quick launch -------- */}
          <Panel title="Quick launch" eyebrow="Predefined experiments" dense>
            <div className="space-y-2.5">
              {PRESETS.map((p) => (
                <LaunchTile key={p.label} label={p.label} desc={p.desc} disabled={!online || running || robotUntrainable}
                  onClick={async () => {
                    const robot = sim?.robot_profile;
                    const req = robot && !robot.reference ? { ...p.req, robot: { id: robot.id, custom: robot.custom } } : p.req;
                    const r = await run(() => api.training.start(req), `${p.label} started`); if (r) nav("/training");
                  }} />
              ))}
              <div className="grid grid-cols-2 gap-2 pt-1">
                <Button variant="outline" size="md" onClick={() => nav("/experiments")} icon={<FlaskConical className="h-3.5 w-3.5" />}>Open checkpoint</Button>
                <Button variant="outline" size="md" disabled={!online}
                  onClick={async () => { await run(() => api.sim.control("regenerate")); nav("/simulation"); }} icon={<Shuffle className="h-3.5 w-3.5" />}>New simulation</Button>
              </div>
              {running && <div className="text-[11.5px] text-ink-3">A training run is active - stop it to launch another.</div>}
              {robotUntrainable && <div className="text-[11.5px] text-warn">Training is not available for the selected {sim?.robot_profile?.name}. Choose a trainable robot on the Robots page.</div>}
              {sim?.robot_profile && !sim.robot_profile.reference && !robotUntrainable && <div className="text-[11.5px] text-ink-3">Presets train for the selected {sim.robot_profile.name}.</div>}
            </div>
          </Panel>

          {/* -------- system -------- */}
          {beginner ? (
            <Collapsible title="System status" description="Backend, policy, training, hardware and ROS 2 details" className="panel">
              {systemRows}
            </Collapsible>
          ) : (
            <Panel title="System status" eyebrow="Subsystems" dense>{systemRows}</Panel>
          )}
        </div>
      </Reveal>

      {/* -------- deeper tools -------- */}
      <Reveal>
        <div className="mb-3 flex items-end justify-between gap-3 px-1">
          <div>
            <div className="eyebrow mb-1">Go deeper</div>
            <h2 className="text-[18px] font-semibold tracking-[-0.01em] text-ink">Research & analysis tools</h2>
          </div>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {DEEPER.map((d) => <ToolTile key={d.to} {...d} />)}
        </div>
      </Reveal>
    </div>
  );
}

const DEEPER: { to: string; title: string; text: string; icon: typeof Info }[] = [
  { to: "/reliability", title: "Reliability", text: "Validation verdict, outcome rates with 95% intervals and collision causes.", icon: ShieldCheck },
  { to: "/episodes", title: "Episodes & Behaviour", text: "Replay any episode step by step and branch a what-if counterfactual.", icon: ListVideo },
  { to: "/scenarios", title: "Scenario Lab", text: "Generate traps, corridors and clutter; build benchmark scenario sets.", icon: MapIcon },
  { to: "/models", title: "Model Registry", text: "Every saved policy with its origin, compatibility and validation.", icon: Boxes },
];

function Reveal({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <motion.section className={className} initial={{ opacity: 0, y: 18 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.12 }}
      transition={{ duration: 0.55, ease: [0.2, 0.8, 0.2, 1] }}>
      {children}
    </motion.section>
  );
}

function LaunchTile({ label, desc, disabled, onClick }: { label: string; desc: string; disabled: boolean; onClick: () => void }) {
  const tilt = useTilt(3);
  return (
    <button disabled={disabled} onClick={onClick} {...(disabled ? {} : tilt)}
      className="tile group flex w-full items-center gap-3 rounded-xl px-3.5 py-3 text-left disabled:opacity-40">
      <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[linear-gradient(145deg,#8b7cf633,#5aa2ff1a)] text-[#c4bcff] shadow-[inset_0_1px_0_#ffffff14]">
        <FlaskConical className="h-4 w-4" />
      </span>
      <div className="flex-1">
        <div className="text-[13px] font-medium text-ink">{label}</div>
        <div className="mono text-[10.5px] text-ink-3">{desc}</div>
      </div>
      <ArrowRight className="h-4 w-4 text-ink-3 transition-transform group-hover:translate-x-0.5 group-hover:text-[#c4bcff]" />
    </button>
  );
}

function ToolTile({ to, title, text, icon: Icon }: { to: string; title: string; text: string; icon: typeof Info }) {
  const tilt = useTilt(4);
  return (
    <Link to={to} {...tilt} className="tile group flex flex-col rounded-2xl p-4">
      <div className="flex items-center justify-between">
        <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-[linear-gradient(145deg,#8b7cf633,#5aa2ff1a)] text-[#c4bcff] shadow-[inset_0_1px_0_#ffffff14]"><Icon className="h-4 w-4" /></span>
        <ArrowUpRight className="h-4 w-4 text-ink-3 transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-ink" />
      </div>
      <div className="mt-4 text-[14px] font-semibold text-ink">{title}</div>
      <p className="mt-1 text-[12.5px] leading-relaxed text-ink-3">{text}</p>
    </Link>
  );
}
