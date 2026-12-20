/** Live dashboard widgets: sparkline, count-up number, LiDAR radar, telemetry ticker. All read real data. */
import { animate, useMotionValue, useMotionValueEvent } from "framer-motion";
import { useEffect, useId, useMemo, useState } from "react";
import type { SimSnapshot } from "../../lib/types";
import { usePrefs } from "../../lib/prefs";

/** Tiny line + area sparkline. `values` are plotted as given (no smoothing). */
export function Sparkline({ values, color = "var(--color-violet)", height = 28, domain }: { values: number[]; color?: string; height?: number; domain?: [number, number] }) {
  const id = useId().replace(/:/g, "");
  if (values.length < 2) return null;
  const lo = domain?.[0] ?? Math.min(...values), hi = domain?.[1] ?? Math.max(...values);
  const span = hi - lo || 1, W = 100;
  const pts = values.map((v, i) => [(i / (values.length - 1)) * W, height - 2 - ((v - lo) / span) * (height - 4)]);
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
  const last = pts[pts.length - 1];
  return (
    <svg viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="h-7 w-full overflow-visible" aria-hidden>
      <defs>
        <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity={0.28} />
          <stop offset="100%" stopColor={color} stopOpacity={0} />
        </linearGradient>
      </defs>
      <path d={`${line} L${W},${height} L0,${height} Z`} fill={`url(#${id})`} />
      <path d={line} fill="none" stroke={color} strokeWidth={1.6} vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
      <circle cx={last[0]} cy={last[1]} r={2.2} fill={color} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

/** Number that counts toward its new value (instant with reduced motion). */
export function AnimatedNumber({ value, format }: { value: number; format: (v: number) => string }) {
  const { reduceMotion } = usePrefs();
  const mv = useMotionValue(value);
  const [shown, setShown] = useState(value);
  useMotionValueEvent(mv, "change", (v) => setShown(v));
  useEffect(() => {
    if (reduceMotion) { mv.set(value); return; }
    const c = animate(mv, value, { duration: 0.9, ease: [0.2, 0.8, 0.2, 1] });
    return () => c.stop();
  }, [value, mv, reduceMotion]);
  return <>{format(shown)}</>;
}

/** Rolling mean of the last `w` values for each point. */
export function rolling(xs: number[], w: number) {
  const out: number[] = [];
  let s = 0;
  xs.forEach((x, i) => { s += x; if (i >= w) s -= xs[i - w]; out.push(s / Math.min(i + 1, w)); });
  return out;
}

/** Polar plot of the live LiDAR scan (robot frame, heading up). */
export function LidarRadar({ sim }: { sim: SimSnapshot | null }) {
  const R = 120, C = 140;
  const scan = sim?.sensor;
  const pts = useMemo(() => {
    if (!scan) return [];
    return scan.angles.map((a, i) => {
      const r = scan.ranges[i];
      const d = Math.min(r ?? scan.max_range, scan.max_range) / scan.max_range;
      // robot frame: angle 0 = forward -> screen up; CCW positive -> screen left
      return { x: C - Math.sin(a) * d * R, y: C - Math.cos(a) * d * R, hit: r !== null && r < scan.max_range - 1e-3, r, a };
    });
  }, [scan]);
  const nearest = useMemo(() => {
    if (!scan) return null;
    let best: { r: number; a: number } | null = null;
    scan.ranges.forEach((r, i) => { if (r !== null && (!best || r < best.r)) best = { r, a: scan.angles[i] }; });
    return best as { r: number; a: number } | null;
  }, [scan]);
  const radius = sim?.world.robot_radius ?? 0.15;
  const infl = useMemo(() => {
    const e = sim?.explanation;
    if (!e?.available || !e.beams?.length) return [] as number[];
    const max = Math.max(...e.beams.map((b) => b.importance), 1e-6);
    return e.beams.map((b) => (b.obstacle && b.importance > 0 ? b.importance / max : 0));
  }, [sim?.explanation]);
  const clearance = nearest ? nearest.r - radius : null;
  return (
    <div className="relative">
      <svg viewBox="0 0 280 280" className="mx-auto block w-full max-w-[300px]" role="img"
        aria-label={nearest ? `LiDAR scan, nearest obstacle ${nearest.r.toFixed(2)} metres` : "LiDAR scan unavailable"}>
        <defs>
          <radialGradient id="radar-fill">
            <stop offset="0%" stopColor="var(--color-violet)" stopOpacity={0.35} />
            <stop offset="100%" stopColor="var(--color-violet)" stopOpacity={0.06} />
          </radialGradient>
          <linearGradient id="radar-sweep" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0%" stopColor="var(--color-cyan)" stopOpacity={0} />
            <stop offset="100%" stopColor="var(--color-cyan)" stopOpacity={0.35} />
          </linearGradient>
        </defs>
        {[1, 2, 3].map((m) => (
          <g key={m}>
            <circle cx={C} cy={C} r={(R * m) / 3} fill="none" stroke="var(--color-ink)" strokeOpacity={0.07} strokeDasharray={m === 3 ? undefined : "2 4"} />
            <text x={C + 4} y={C - (R * m) / 3 + 11} fontSize={9} fill="var(--color-ink-3)" fontFamily="JetBrains Mono, monospace">{m} m</text>
          </g>
        ))}
        {[0, 45, 90, 135].map((d) => (
          <line key={d} x1={C - Math.sin((d * Math.PI) / 180) * R} y1={C - Math.cos((d * Math.PI) / 180) * R}
            x2={C + Math.sin((d * Math.PI) / 180) * R} y2={C + Math.cos((d * Math.PI) / 180) * R} stroke="var(--color-ink)" strokeOpacity={0.05} />
        ))}
        {/* rotating sweep (decorative, shows the scanner is live) */}
        <g className="origin-[140px_140px] animate-[spin_4s_linear_infinite]">
          <path d={`M${C},${C} L${C},${C - R} A${R},${R} 0 0,1 ${C + R * Math.sin(Math.PI / 5)},${C - R * Math.cos(Math.PI / 5)} Z`} fill="url(#radar-sweep)" />
        </g>
        {pts.length > 0 && (
          <>
            <polygon points={pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")} fill="url(#radar-fill)" stroke="var(--color-violet)" strokeOpacity={0.7} strokeWidth={1.2} strokeLinejoin="round" />
            {pts.map((p, i) => (
              <g key={i}>
                <line x1={C} y1={C} x2={p.x} y2={p.y} stroke={infl[i] > 0.15 ? "var(--color-serious)" : "var(--color-violet)"} strokeOpacity={infl[i] > 0.15 ? 0.3 + 0.6 * infl[i] : 0.18} strokeWidth={infl[i] > 0.15 ? 1.6 : 1} />
                {p.hit && <circle cx={p.x} cy={p.y} r={2.4} fill={p.r !== null && p.r - radius < 0.25 ? "var(--color-bad)" : "var(--color-violet)"} />}
              </g>
            ))}
          </>
        )}
        <circle cx={C} cy={C} r={Math.max(3, (radius / 3) * R)} fill="var(--color-ink)" stroke="var(--brand)" strokeWidth={1.5} />
        <path d={`M${C},${C - 12} l-4,6 h8 z`} fill="var(--color-cyan)" />
      </svg>
      <div className="mt-2 grid grid-cols-3 gap-2 text-center">
        <Stat k="Nearest" v={nearest ? `${nearest.r.toFixed(2)} m` : "-"} />
        <Stat k="Bearing" v={nearest ? `${Math.round((nearest.a * 180) / Math.PI)}°` : "-"} />
        <Stat k="Clearance" v={clearance !== null ? `${clearance.toFixed(2)} m` : "-"} warn={clearance !== null && clearance < 0.1} />
      </div>
    </div>
  );
}

function Stat({ k, v, warn }: { k: string; v: string; warn?: boolean }) {
  return (
    <div className="rounded-lg bg-ink/3 px-2 py-1.5">
      <div className="text-[10.5px] text-ink-3">{k}</div>
      <div className={`mono text-[13px] ${warn ? "text-warn" : "text-ink"}`}>{v}</div>
    </div>
  );
}

/** Endless strip of live telemetry values. */
export function TelemetryTicker({ sim }: { sim: SimSnapshot | null }) {
  if (!sim) return null;
  const t = sim.telemetry;
  const items: [string, string][] = [
    ["robot", sim.robot_profile?.name ?? "-"], ["controller", sim.policies[sim.policy]], ["status", sim.status],
    ["x", `${t.x.toFixed(2)} m`], ["y", `${t.y.toFixed(2)} m`], ["θ", `${t.heading_deg.toFixed(1)}°`],
    ["action", t.action ?? "-"], ["d_goal", `${t.distance_to_goal.toFixed(2)} m`], ["reward", t.reward.toFixed(2)],
    ["steps", `${t.steps}/${t.max_steps}`], ["sim", `${t.sim_hz} Hz`], ["shield", sim.shield ? (t.safety.length ? t.safety.join(",") : "nominal") : "off"],
    ["beams", `${sim.sensor.ranges.length}`], ["episode", String(sim.episode)],
  ];
  const row = (k: string) => (
    <div className="flex shrink-0 items-center gap-6 pr-6" aria-hidden={k === "b"}>
      {items.map(([a, b]) => (
        <span key={a} className="mono whitespace-nowrap text-[11px]">
          <span className="text-ink-3">{a}</span> <span className="text-violet">{b}</span>
        </span>
      ))}
    </div>
  );
  return (
    <div className="relative overflow-hidden rounded-xl border border-ink/6 bg-ink/2 py-2 [mask-image:linear-gradient(90deg,transparent,black_6%,black_94%,transparent)]"
      aria-label="Live telemetry">
      <div className="flex w-max animate-[ticker_40s_linear_infinite]">{row("a")}{row("b")}</div>
    </div>
  );
}
