/**
 * Scrollytelling: "How NEXUS learns to navigate". A sticky visual on the left changes
 * as the reader scrolls through five steps on the right. Diagrams are conceptual
 * illustrations; every number in them is the project's real configuration, and the
 * learning curve in the last step is real validation data when an experiment has it.
 */
import clsx from "clsx";
import { AnimatePresence, motion, useInView } from "framer-motion";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Experiment } from "../../lib/types";

const VIOLET = "var(--color-violet)", CYAN = "var(--color-cyan)", BLUE = "var(--color-cyan)", GOOD = "var(--color-good)", BAD = "var(--color-bad)", INK3 = "var(--color-ink-3)";

interface Step { id: string; kicker: string; title: string; text: string; facts: string[] }
const STEPS: Step[] = [
  { id: "sense", kicker: "01 · Sense", title: "A ring of laser beams",
    text: "A 360° LiDAR casts 24 beams up to 3 m at every 0.25 s decision. During training the simulator randomises sensor noise and beam dropout, so the policy learns to cope with imperfect sensors.",
    facts: ["24 beams", "360° field of view", "3.0 m range", "4 decisions / s"] },
  { id: "observe", kicker: "02 · Observe", title: "29 numbers, no map",
    text: "The ranges are normalised and joined with the distance and bearing to the goal and the last command. That 29-value vector is everything the policy ever sees - it never gets the map.",
    facts: ["24 ranges", "goal distance", "bearing sin / cos", "last v, ω"] },
  { id: "decide", kicker: "03 · Decide", title: "A neural network scores every move",
    text: "A Double-DQN network maps the observation to one Q-value per action - its estimate of future reward. The robot takes the highest; while training it sometimes explores at random (ε-greedy).",
    facts: ["29 → 128 → 128 → 4", "Double DQN", "argmax Q(s, a)", "ε: 1.0 → 0.05"] },
  { id: "act", kicker: "04 · Act safely", title: "A shield the network can't bypass",
    text: "Every command passes the safety layer first. It sweeps the robot's footprint along the commanded arc against a dense 168-ray scan and strips motion that would collide; stale sensors or a lost link stop the robot. It also tracks moving obstacles in the scan, predicts where they will be, and steers the robot out of their way - checking twice per decision.",
    facts: ["swept-arc check", "168-ray safety scan", "moving-obstacle escape", "latched e-stop", "watchdog"] },
  { id: "learn", kicker: "05 · Learn", title: "Rewards become better decisions",
    text: "Each step stores (s, a, r, s′) in a replay buffer. Mini-batches nudge Q toward r + γ·Q_target(s′, argmax Q(s′)). +10 at the goal, −40 for a crash, a small cost per step. Success on unseen maps climbs early, but DQN training is unstable later - which is why the best-validated checkpoint is kept, not the last.",
    facts: ["γ = 0.99", "200 000 replay", "batch 128", "target sync 2 000"] },
];

// ------------------------------------------------------------------ shared scene geometry (viewBox 520 x 420)
const ROBOT = { x: 170, y: 250 };
const RECTS: [number, number, number, number][] = [[260, 120, 340, 180], [300, 260, 390, 330], [80, 90, 140, 160], [60, 300, 130, 360], [200, 340, 250, 395]];
const MAXR = 190;

function castRays(n = 24) {
  return Array.from({ length: n }, (_, i) => {
    const a = (i / n) * Math.PI * 2;
    const dx = Math.cos(a), dy = -Math.sin(a);
    let t = MAXR;
    for (const [x0, y0, x1, y1] of RECTS) {
      const tx0 = (x0 - ROBOT.x) / dx, tx1 = (x1 - ROBOT.x) / dx, ty0 = (y0 - ROBOT.y) / dy, ty1 = (y1 - ROBOT.y) / dy;
      const tmin = Math.max(Math.min(tx0, tx1), Math.min(ty0, ty1)), tmax = Math.min(Math.max(tx0, tx1), Math.max(ty0, ty1));
      if (tmax >= Math.max(tmin, 0) && tmin > 0) t = Math.min(t, tmin);
    }
    return { a, t, hit: t < MAXR, x: ROBOT.x + dx * t, y: ROBOT.y + dy * t };
  });
}

function Obstacles({ dim = false }: { dim?: boolean }) {
  return <>{RECTS.map(([x0, y0, x1, y1], i) => (
    <rect key={i} x={x0} y={y0} width={x1 - x0} height={y1 - y0} rx={6} fill="var(--color-surface-2)" stroke="var(--color-ink)" strokeOpacity={dim ? 0.05 : 0.12} />
  ))}</>;
}

function Robot({ x = ROBOT.x, y = ROBOT.y }: { x?: number; y?: number }) {
  return (
    <g>
      <circle cx={x} cy={y} r={30} fill={VIOLET} opacity={0.12} />
      <circle cx={x} cy={y} r={15} fill="var(--color-ink)" stroke={VIOLET} strokeWidth={2} />
      <circle cx={x} cy={y} r={5} fill="var(--color-surface)" />
      <path d={`M${x + 15},${y} l-6,-5 v10 z`} fill={BLUE} />
    </g>
  );
}

// ------------------------------------------------------------------ scenes
function SenseScene({ still }: { still: boolean }) {
  const rays = useMemo(() => castRays(), []);
  return (
    <g>
      <Obstacles />
      {rays.map((r, i) => (
        <motion.line key={i} x1={ROBOT.x} y1={ROBOT.y} x2={r.x} y2={r.y} stroke={VIOLET} strokeOpacity={0.55} strokeWidth={1.2}
          initial={{ pathLength: still ? 1 : 0 }} animate={{ pathLength: 1 }} transition={{ duration: 0.6, delay: still ? 0 : i * 0.025 }} />
      ))}
      {rays.filter((r) => r.hit).map((r, i) => (
        <motion.circle key={i} cx={r.x} cy={r.y} r={3.5} fill="var(--color-violet)" initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ delay: still ? 0 : 0.6 + i * 0.03 }} />
      ))}
      {!still && (
        <motion.g style={{ originX: `${ROBOT.x}px`, originY: `${ROBOT.y}px` }} animate={{ rotate: -360 }} transition={{ duration: 4, ease: "linear", repeat: Infinity }}>
          <path d={`M${ROBOT.x},${ROBOT.y} L${ROBOT.x + MAXR},${ROBOT.y} A${MAXR},${MAXR} 0 0,0 ${ROBOT.x + MAXR * Math.cos(0.5)},${ROBOT.y - MAXR * Math.sin(0.5)} Z`} fill={CYAN} opacity={0.12} />
        </motion.g>
      )}
      <circle cx={ROBOT.x} cy={ROBOT.y} r={MAXR} fill="none" stroke="var(--color-ink)" strokeOpacity={0.06} strokeDasharray="3 5" />
      <Robot />
      <text x={ROBOT.x + MAXR - 30} y={ROBOT.y + 16} fontSize={11} fill={INK3} fontFamily="JetBrains Mono, monospace">3 m</text>
    </g>
  );
}

function ObserveScene({ still }: { still: boolean }) {
  const rays = useMemo(() => castRays(), []);
  const extras = [{ k: "d", v: 0.55, c: GOOD }, { k: "sin", v: 0.72, c: BLUE }, { k: "cos", v: 0.38, c: BLUE }, { k: "v", v: 0.9, c: CYAN }, { k: "ω", v: 0.2, c: CYAN }];
  const bw = 13, gap = 3, x0 = 30, base = 330;
  return (
    <g>
      <text x={x0} y={70} fontSize={13} fill="var(--color-ink)" fontFamily="JetBrains Mono, monospace">observation s ∈ ℝ²⁹</text>
      <text x={x0} y={92} fontSize={11} fill={INK3}>each bar is one input value (0 = touching, 1 = clear / max)</text>
      {rays.map((r, i) => {
        const h = (r.t / MAXR) * 200;
        return (
          <motion.rect key={i} x={x0 + i * (bw + gap)} width={bw} rx={2} fill={VIOLET} fillOpacity={0.35 + 0.65 * (1 - r.t / MAXR)}
            initial={{ y: base, height: 0 }} animate={{ y: base - h, height: h }} transition={{ duration: 0.7, delay: still ? 0 : i * 0.02 }} />
        );
      })}
      {extras.map((e, j) => {
        const i = 24 + j, h = e.v * 200;
        return (
          <g key={e.k}>
            <motion.rect x={x0 + i * (bw + gap) + 8} width={bw} rx={2} fill={e.c} initial={{ y: base, height: 0 }} animate={{ y: base - h, height: h }} transition={{ duration: 0.7, delay: still ? 0 : 0.5 + j * 0.06 }} />
            <text x={x0 + i * (bw + gap) + 8 + bw / 2} y={base + 16} fontSize={9.5} fill={INK3} textAnchor="middle" fontFamily="JetBrains Mono, monospace">{e.k}</text>
          </g>
        );
      })}
      <line x1={x0} x2={x0 + 29 * (bw + gap) + 8} y1={base} y2={base} stroke="var(--color-ink)" strokeOpacity={0.15} />
      <text x={x0} y={base + 16} fontSize={9.5} fill={INK3} fontFamily="JetBrains Mono, monospace">r₀ … r₂₃ (24 LiDAR ranges)</text>
      <text x={x0} y={base + 50} fontSize={11} fill={INK3}>bar heights illustrate the scan on the left; the real values come from the live sensor</text>
    </g>
  );
}

function DecideScene({ still }: { still: boolean }) {
  const layers = [{ n: 9, label: "29 inputs", x: 70 }, { n: 10, label: "128", x: 190 }, { n: 10, label: "128", x: 310 }, { n: 4, label: "4 actions", x: 420 }];
  const ys = (n: number) => Array.from({ length: n }, (_, i) => 70 + ((i + 0.5) / n) * 280);
  const acts = ["forward", "turn left", "turn right", "stop"];
  const q = [0.82, 0.41, 0.27, 0.12];
  const edges = useMemo(() => {
    const out: { x1: number; y1: number; x2: number; y2: number }[] = [];
    for (let l = 0; l < layers.length - 1; l++) {
      const a = ys(layers[l].n), b = ys(layers[l + 1].n);
      a.forEach((y1) => b.forEach((y2) => out.push({ x1: layers[l].x, y1, x2: layers[l + 1].x, y2 })));
    }
    return out;
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const pulses = useMemo(() => Array.from({ length: 18 }, (_, i) => edges[(i * 37) % edges.length]), [edges]);
  return (
    <g>
      {edges.map((e, i) => <line key={i} {...e} stroke="var(--color-ink)" strokeOpacity={0.045} />)}
      {!still && pulses.map((e, i) => (
        <motion.circle key={i} r={2.6} fill={CYAN} initial={{ cx: e.x1, cy: e.y1, opacity: 0 }}
          animate={{ cx: [e.x1, e.x2], cy: [e.y1, e.y2], opacity: [0, 1, 0] }}
          transition={{ duration: 1.1, delay: (i % 6) * 0.35 + Math.floor(i / 6) * 0.18, repeat: Infinity, repeatDelay: 0.6, ease: "easeInOut" }} />
      ))}
      {layers.map((L, li) => (
        <g key={li}>
          {ys(L.n).map((y, i) => {
            const best = li === 3 && i === 0;
            return (
              <g key={i}>
                <circle cx={L.x} cy={y} r={li === 3 ? 9 : 6} fill={best ? VIOLET : "var(--color-surface-2)"} stroke={best ? "var(--color-violet)" : "var(--color-ink)"} strokeOpacity={best ? 1 : 0.25} />
                {li === 0 && i === 4 && <text x={L.x - 26} y={y + 4} fontSize={14} fill={INK3}>⋮</text>}
                {li === 3 && (
                  <g>
                    <motion.rect x={L.x + 16} y={y - 6} height={12} rx={2} fill={best ? VIOLET : "var(--color-line-strong)"} initial={{ width: 0 }} animate={{ width: q[i] * 50 }} transition={{ duration: 0.8, delay: still ? 0 : 0.3 + i * 0.1 }} />
                    <text x={L.x + 16} y={y - 10} fontSize={9.5} fill={best ? "var(--color-ink)" : INK3} fontFamily="JetBrains Mono, monospace">{acts[i]}</text>
                  </g>
                )}
              </g>
            );
          })}
          <text x={L.x} y={378} fontSize={10.5} fill={INK3} textAnchor="middle" fontFamily="JetBrains Mono, monospace">{L.label}</text>
        </g>
      ))}
      <text x={30} y={40} fontSize={13} fill="var(--color-ink)" fontFamily="JetBrains Mono, monospace">a* = argmax Q(s, a)  →  forward</text>
      <text x={30} y={408} fontSize={10.5} fill={INK3}>Q-values shown are illustrative; layer sizes are the real network</text>
    </g>
  );
}

function ActScene({ still }: { still: boolean }) {
  const [blocked, setBlocked] = useState(false);
  useEffect(() => {
    if (still) return;
    const t = window.setInterval(() => setBlocked((b) => !b), 2600);
    return () => window.clearInterval(t);
  }, [still]);
  const r = { x: 150, y: 250 };
  const arcClear = `M${r.x},${r.y} Q${r.x + 90},${r.y - 10} ${r.x + 150},${r.y - 90}`;
  const arcHit = `M${r.x},${r.y} Q${r.x + 70},${r.y + 10} ${r.x + 140},${r.y + 40}`;
  const d = blocked ? arcHit : arcClear;
  return (
    <g>
      <rect x={270} y={265} width={110} height={70} rx={6} fill="var(--color-surface-2)" stroke="var(--color-ink)" strokeOpacity={0.12} />
      <rect x={330} y={70} width={90} height={60} rx={6} fill="var(--color-surface-2)" stroke="var(--color-ink)" strokeOpacity={0.12} />
      <motion.path d={d} fill="none" stroke={blocked ? BAD : GOOD} strokeOpacity={0.18} strokeWidth={34} strokeLinecap="round"
        initial={false} animate={{ d }} transition={{ duration: 0.5 }} />
      <motion.path d={d} fill="none" stroke={blocked ? BAD : GOOD} strokeWidth={2} strokeDasharray="6 5"
        initial={false} animate={{ d }} transition={{ duration: 0.5 }} />
      <Robot x={r.x} y={r.y} />
      <g transform="translate(40,40)">
        <rect width={440} height={58} rx={10} fill="var(--color-ink)" fillOpacity={0.03} stroke="var(--color-ink)" strokeOpacity={0.08} />
        <text x={16} y={24} fontSize={12} fill={INK3} fontFamily="JetBrains Mono, monospace">policy → (v, ω) → SafetyLayer.filter()</text>
        <AnimatePresence mode="wait">
          <motion.text key={String(blocked)} x={16} y={44} fontSize={13} fontFamily="JetBrains Mono, monospace" fill={blocked ? BAD : GOOD}
            initial={{ opacity: 0, y: 50 }} animate={{ opacity: 1, y: 44 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}>
            {blocked ? "✕ swept footprint hits obstacle → proximity_stop (v = 0)" : "✓ swept footprint clear → command executed"}
          </motion.text>
        </AnimatePresence>
      </g>
      <text x={40} y={400} fontSize={10.5} fill={INK3}>band = robot footprint swept along the commanded arc (+5 cm margin)</text>
    </g>
  );
}

function LearnScene({ still, curve }: { still: boolean; curve: { x: number; y: number }[] | null; }) {
  const X0 = 60, X1 = 480, Y0 = 330, Y1 = 150;
  const path = curve && curve.length > 1
    ? curve.map((p, i) => `${i ? "L" : "M"}${(X0 + p.x * (X1 - X0)).toFixed(1)},${(Y0 - p.y * (Y0 - Y1)).toFixed(1)}`).join(" ")
    : null;
  return (
    <g>
      <text x={40} y={50} fontSize={14} fill="var(--color-ink)" fontFamily="JetBrains Mono, monospace">Q(s,a) ← r + γ · Q′(s′, argmax Q(s′, ·))</text>
      {/* replay buffer */}
      <g transform="translate(40,74)">
        <text y={0} fontSize={10.5} fill={INK3} fontFamily="JetBrains Mono, monospace">replay buffer</text>
        {Array.from({ length: 16 }).map((_, i) => (
          <motion.rect key={i} x={i * 27} y={8} width={23} height={14} rx={3} fill={i === 15 ? VIOLET : "var(--color-line)"}
            initial={still ? false : { opacity: 0.3 }} animate={{ opacity: [0.35, 1, 0.35] }} transition={{ duration: 1.6, delay: i * 0.08, repeat: still ? 0 : Infinity }} />
        ))}
      </g>
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <line x1={X0} x2={X1} y1={Y0 - v * (Y0 - Y1)} y2={Y0 - v * (Y0 - Y1)} stroke="var(--color-ink)" strokeOpacity={0.06} strokeDasharray="2 4" />
          <text x={X0 - 8} y={Y0 - v * (Y0 - Y1) + 4} fontSize={10} fill={INK3} textAnchor="end" fontFamily="JetBrains Mono, monospace">{v * 100}%</text>
        </g>
      ))}
      {path ? (
        <>
          <motion.path d={path} fill="none" stroke={VIOLET} strokeWidth={2.5} strokeLinejoin="round" initial={{ pathLength: still ? 1 : 0 }} animate={{ pathLength: 1 }} transition={{ duration: 1.6, ease: "easeInOut" }} />
          <text x={X0} y={Y0 + 22} fontSize={10.5} fill={INK3}>real validation success on unseen maps vs. training steps</text>
        </>
      ) : (
        <text x={X0} y={(Y0 + Y1) / 2} fontSize={12} fill={INK3}>Train a DQN in the Training Lab to see its real learning curve here.</text>
      )}
      <text x={40} y={400} fontSize={10.5} fill={INK3}>reward: +10 goal · −40 collision · −0.05 per step · +1 per metre of progress</text>
    </g>
  );
}

// ------------------------------------------------------------------ section
function StepCard({ step, index, onActive, active }: { step: Step; index: number; onActive: (i: number) => void; active: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { margin: "-45% 0px -45% 0px" });
  useEffect(() => { if (inView) onActive(index); }, [inView, index, onActive]);
  return (
    <div ref={ref} className="flex min-h-[62vh] items-center py-8">
      <motion.div animate={{ opacity: active ? 1 : 0.35, x: active ? 0 : 8 }} transition={{ duration: 0.4 }} className="max-w-[460px]">
        <div className="mono mb-3 text-[11px] tracking-[0.18em] text-violet">{step.kicker.toUpperCase()}</div>
        <h3 className="text-[28px] font-semibold leading-tight tracking-[-0.02em] text-ink">{step.title}</h3>
        <p className="mt-3 text-[14.5px] leading-relaxed text-ink-2">{step.text}</p>
        <div className="mt-4 flex flex-wrap gap-1.5">
          {step.facts.map((f) => <span key={f} className="mono rounded-md border border-ink/7 bg-ink/3 px-2 py-1 text-[11px] text-ink-2">{f}</span>)}
        </div>
      </motion.div>
    </div>
  );
}

export function HowItLearns({ experiments, reduceMotion }: { experiments: Experiment[] | null; reduceMotion: boolean }) {
  const [active, setActive] = useState(0);
  const curve = useMemo(() => {
    let best: Experiment | null = null, n = 0;
    for (const e of experiments ?? []) {
      const k = e.evaluations.filter((v) => v.kind === "validation" && v.success_rate != null).length;
      if (k > n) { n = k; best = e; }
    }
    if (!best || n < 2) return null;
    const pts = best.evaluations.filter((v) => v.kind === "validation" && v.success_rate != null).map((v) => ({ s: v.total_steps ?? 0, y: v.success_rate! }));
    const max = Math.max(...pts.map((p) => p.s)) || 1;
    return { name: best.name, pts: pts.map((p) => ({ x: p.s / max, y: p.y })) };
  }, [experiments]);
  const still = reduceMotion;
  const scenes = [
    <SenseScene still={still} />, <ObserveScene still={still} />, <DecideScene still={still} />, <ActScene still={still} />,
    <LearnScene still={still} curve={curve?.pts ?? null} />,
  ];
  return (
    <section aria-label="How NEXUS learns to navigate" className="relative">
      <div className="mx-auto max-w-2xl px-4 pb-4 pt-10 text-center">
        <div className="mono mb-3 text-[11px] tracking-[0.22em] text-violet">UNDER THE HOOD</div>
        <h2 className="text-[36px] font-semibold leading-tight tracking-[-0.03em] text-ink md:text-[44px]">How NEXUS learns to navigate</h2>
        <p className="mt-3 text-[14.5px] text-ink-2">Scroll through one decision - from laser beams to a learned action.</p>
      </div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <div className="lg:sticky lg:top-6 lg:h-[calc(100vh-120px)] lg:self-start">
          <div className="hero-shell relative flex h-[440px] items-center overflow-hidden rounded-2xl lg:h-full">
            <div className="absolute inset-0 bg-[linear-gradient(to_right,color-mix(in_oklab,var(--foreground)_4%,transparent)_1px,transparent_1px),linear-gradient(to_bottom,color-mix(in_oklab,var(--foreground)_4%,transparent)_1px,transparent_1px)] bg-[size:32px_32px]" />
            <AnimatePresence mode="wait">
              <motion.svg key={active} viewBox="0 0 520 420" className="relative mx-auto h-full max-h-[560px] w-full"
                initial={{ opacity: 0, scale: 0.97 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 1.02 }} transition={{ duration: 0.35 }}>
                {scenes[active]}
              </motion.svg>
            </AnimatePresence>
            <div className="absolute left-5 top-5 flex items-center gap-2">
              {STEPS.map((s, i) => (
                <span key={s.id} className={clsx("h-1.5 rounded-full transition-all duration-500", i === active ? "w-8 bg-violet" : i < active ? "w-3 bg-violet/50" : "w-3 bg-ink/15")} />
              ))}
              <span className="mono ml-2 text-[11px] text-ink-3">{STEPS[active].kicker}</span>
            </div>
            {active === 4 && curve && <span className="absolute bottom-5 right-5 text-[11px] text-ink-3">{curve.name}</span>}
          </div>
        </div>
        <div className="px-2 lg:px-6">
          {STEPS.map((s, i) => <StepCard key={s.id} step={s} index={i} active={i === active} onActive={setActive} />)}
        </div>
      </div>
    </section>
  );
}
