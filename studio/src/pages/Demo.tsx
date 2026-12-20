import { Pause, Play, RotateCcw, Shuffle, Sparkles } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "../components/ui/button";
import { Segmented, Select } from "../components/ui/controls";
import { Badge, EmptyState, type Tone } from "../components/ui/feedback";
import { useAction } from "../components/ui/overlay";
import { post } from "../lib/api";
import { tok, useThemeVersion } from "../lib/theme";

interface DemoRun {
  label: string; outcome: "success" | "collision" | "timeout"; steps: number; path_length: number; interventions: number;
  collision_cause: string | null; collision_at: [number, number] | null;
  x: number[]; y: number[]; theta: number[]; shield: boolean[]; movers: [number, number][][];
}
interface DemoWorld {
  width: number; height: number; rects: number[][]; start: number[]; goal: number[];
  mover_radius: number; goal_radius: number; robot_radius: number;
}
interface DemoResult { kind: string; seed: number; next_seed: number; maps_tried: number; contrast: boolean; world: DemoWorld; runs: { raw: DemoRun; safe: DemoRun } }

const KINDS = [
  { value: "auto", label: "Any hard map" }, { value: "moving", label: "Moving obstacles" }, { value: "u_trap", label: "U-trap" },
  { value: "dead_end", label: "Dead end" }, { value: "blocked_shortcut", label: "Blocked shortcut" },
  { value: "narrow_passage", label: "Narrow passage" }, { value: "dense_field", label: "Dense clutter" },
];
const KIND_NAME: Record<string, string> = Object.fromEntries(KINDS.map((k) => [k.value, k.label]));
const OUTCOME: Record<DemoRun["outcome"], { tone: Tone; text: string }> = {
  success: { tone: "good", text: "Reached the goal" }, collision: { tone: "bad", text: "Crashed" }, timeout: { tone: "warn", text: "Got stuck (timed out)" },
};
const C = { get floor() { return tok("canvas"); }, get grid() { return tok("line"); }, get obstacle() { return tok("ink", 0.14); }, get edge() { return tok("ink", 0.3); }, get goal() { return tok("good"); }, get start() { return tok("ink-3"); },
  get trailRaw() { return tok("serious"); }, get trailSafe() { return tok("violet"); }, get mover() { return tok("warn"); }, get robot() { return tok("ink"); }, get bad() { return tok("bad"); }, get shield() { return tok("cyan"); } };
type TrailKey = "trailRaw" | "trailSafe";
const BASE_SPS = 16;   // animation steps per second at 1x

function drawRun(cv: HTMLCanvasElement, w: DemoWorld, run: DemoRun, t: number, trailKey: TrailKey) {
  const trail = C[trailKey];
  const dpr = window.devicePixelRatio || 1;
  const cssW = cv.clientWidth, cssH = cv.clientHeight;
  if (cv.width !== Math.round(cssW * dpr) || cv.height !== Math.round(cssH * dpr)) { cv.width = Math.round(cssW * dpr); cv.height = Math.round(cssH * dpr); }
  const ctx = cv.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  const pad = 10, s = Math.min((cssW - 2 * pad) / w.width, (cssH - 2 * pad) / w.height);
  const ox = (cssW - w.width * s) / 2, oy = (cssH - w.height * s) / 2;
  const X = (x: number) => ox + x * s, Y = (y: number) => oy + (w.height - y) * s;
  ctx.fillStyle = C.floor; ctx.fillRect(X(0), Y(w.height), w.width * s, w.height * s);
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
  for (let g = 1; g < w.width; g++) { ctx.beginPath(); ctx.moveTo(X(g), Y(0)); ctx.lineTo(X(g), Y(w.height)); ctx.stroke(); }
  for (let g = 1; g < w.height; g++) { ctx.beginPath(); ctx.moveTo(X(0), Y(g)); ctx.lineTo(X(w.width), Y(g)); ctx.stroke(); }
  for (const [a, b, c, d] of w.rects) {
    ctx.fillStyle = C.obstacle; ctx.fillRect(X(a), Y(d), (c - a) * s, (d - b) * s);
    ctx.strokeStyle = C.edge; ctx.strokeRect(X(a) + 0.5, Y(d) + 0.5, (c - a) * s - 1, (d - b) * s - 1);
  }
  ctx.strokeStyle = C.edge; ctx.lineWidth = 1.5; ctx.strokeRect(X(0), Y(w.height), w.width * s, w.height * s);
  // goal + start
  ctx.beginPath(); ctx.arc(X(w.goal[0]), Y(w.goal[1]), w.goal_radius * s, 0, Math.PI * 2);
  ctx.fillStyle = tok("good", 0.13); ctx.fill(); ctx.strokeStyle = C.goal; ctx.lineWidth = 1.5; ctx.stroke();
  ctx.fillStyle = C.goal; ctx.font = "600 10px Inter, system-ui, sans-serif"; ctx.fillText("GOAL", X(w.goal[0]) + w.goal_radius * s + 4, Y(w.goal[1]) + 3);
  ctx.beginPath(); ctx.arc(X(w.start[0]), Y(w.start[1]), 3, 0, Math.PI * 2); ctx.fillStyle = C.start; ctx.fill();
  const n = Math.min(t, run.x.length - 1);
  // trail; points where the shield changed the command are marked
  ctx.strokeStyle = trail; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.beginPath();
  for (let i = 0; i <= n; i++) { const px = X(run.x[i]), py = Y(run.y[i]); if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); }
  ctx.stroke();
  ctx.fillStyle = C.shield;
  for (let i = 1; i <= n; i++) if (run.shield[i - 1]) { ctx.beginPath(); ctx.arc(X(run.x[i]), Y(run.y[i]), 1.8, 0, Math.PI * 2); ctx.fill(); }
  // moving obstacles
  for (const [mx, my] of run.movers[n] ?? []) {
    ctx.beginPath(); ctx.arc(X(mx), Y(my), w.mover_radius * s, 0, Math.PI * 2);
    ctx.fillStyle = tok("warn", 0.20); ctx.fill(); ctx.strokeStyle = C.mover; ctx.lineWidth = 1.5; ctx.stroke();
  }
  // robot
  const rx = X(run.x[n]), ry = Y(run.y[n]), rr = Math.max(w.robot_radius * s, 4), th = run.theta[n];
  const crashed = run.outcome === "collision" && n === run.x.length - 1;
  const shieldNow = n > 0 && run.shield[n - 1];
  if (shieldNow) { ctx.beginPath(); ctx.arc(rx, ry, rr + 5, 0, Math.PI * 2); ctx.strokeStyle = C.shield; ctx.lineWidth = 2; ctx.stroke(); }
  ctx.beginPath(); ctx.arc(rx, ry, rr, 0, Math.PI * 2);
  ctx.fillStyle = crashed ? C.bad : trail; ctx.fill(); ctx.strokeStyle = tok("canvas"); ctx.lineWidth = 2; ctx.stroke();
  ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(rx + Math.cos(th) * rr * 1.6, ry - Math.sin(th) * rr * 1.6);
  ctx.strokeStyle = C.robot; ctx.lineWidth = 2; ctx.stroke();
  if (crashed) {
    const k = rr + 7; ctx.strokeStyle = C.bad; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(rx - k, ry - k); ctx.lineTo(rx + k, ry + k); ctx.moveTo(rx + k, ry - k); ctx.lineTo(rx - k, ry + k); ctx.stroke();
    ctx.fillStyle = C.bad; ctx.font = "700 12px Inter, system-ui, sans-serif"; ctx.fillText("CRASH", rx + k + 4, ry - k);
  }
}

function RunPanel({ world, run, t, trail, title, subtitle }: { world: DemoWorld; run: DemoRun; t: number; trail: TrailKey; title: string; subtitle: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const themeV = useThemeVersion();
  useEffect(() => {
    const cv = ref.current; if (!cv) return;
    drawRun(cv, world, run, t, trail);
    const ro = new ResizeObserver(() => drawRun(cv, world, run, t, trail));
    ro.observe(cv);
    return () => ro.disconnect();
  }, [world, run, t, trail, themeV]);
  const n = Math.min(t, run.steps);
  const done = t >= run.steps;
  const shieldSoFar = run.shield.slice(0, n).filter(Boolean).length;
  return (
    <section className="panel flex min-w-0 flex-col">
      <header className="flex items-center justify-between gap-3 border-b border-line px-4 py-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-[14px] font-semibold text-ink"><span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: C[trail] }} />{title}</div>
          <div className="text-[11.5px] text-ink-3">{subtitle}</div>
        </div>
        {done ? <Badge tone={OUTCOME[run.outcome].tone}>{OUTCOME[run.outcome].text}</Badge> : <Badge tone="info" pulse>driving</Badge>}
      </header>
      <canvas ref={ref} className="h-[58vh] min-h-[300px] w-full" role="img" aria-label={`${title}: ${done ? OUTCOME[run.outcome].text : "driving"} after ${n} steps`} />
      <div className="grid grid-cols-3 gap-2 border-t border-line px-4 py-2.5 text-[12px]">
        <div><div className="text-ink-3">Steps</div><div className="mono text-ink">{n}</div></div>
        <div><div className="text-ink-3">Shield stepped in</div><div className="mono text-ink">{shieldSoFar}×</div></div>
        <div><div className="text-ink-3">Result</div><div className="text-ink">{done ? (run.outcome === "success" ? `${run.path_length.toFixed(1)} m driven` : run.collision_cause ?? OUTCOME[run.outcome].text) : "—"}</div></div>
      </div>
    </section>
  );
}

/** Presentation demo: the same map driven by the raw AI and by the full NEXUS stack, side by side. */
export function Demo() {
  const [kind, setKind] = useState("auto");
  const [data, setData] = useState<DemoResult | null>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<"1" | "2" | "4">("2");
  const [busy, setBusy] = useState(false);
  const [next, setNext] = useState<{ kind: string; seed: number } | null>(null);   // where "Next map" continues searching
  const run = useAction();
  const last = useRef(0);

  const total = data ? Math.max(data.runs.raw.steps, data.runs.safe.steps) : 0;

  const load = useCallback(async (seed?: number) => {
    setBusy(true); setPlaying(false);
    await run(async () => {
      const d = await post<DemoResult>("/api/demo/side_by_side", { kind, seed });
      setData(d); setNext({ kind, seed: d.next_seed }); setT(0); setPlaying(true);
    });
    setBusy(false);
  }, [kind, run]);

  useEffect(() => {
    if (!playing || !data) return;
    let raf = 0, acc = 0;
    last.current = performance.now();
    const tick = (now: number) => {
      acc += ((now - last.current) / 1000) * BASE_SPS * Number(speed);
      last.current = now;
      if (acc >= 1) {
        const k = Math.floor(acc); acc -= k;
        setT((v) => { const nv = Math.min(v + k, total); if (nv >= total) setPlaying(false); return nv; });
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, data, speed, total]);

  const finished = data && t >= total;
  const raw = data?.runs.raw, safe = data?.runs.safe;
  return (
    <div className="space-y-4 p-4">
      <section className="panel px-4 py-3.5">
        <div className="flex flex-wrap items-center gap-3">
          <Sparkles className="h-5 w-5 text-violet" />
          <div className="min-w-0 flex-1">
            <div className="text-[15px] font-semibold">Side-by-side demo</div>
            <div className="text-[12px] text-ink-3">Same map, same trained AI. Left: the AI on its own. Right: the AI with the safety shield and route guide. Every frame is a real simulation step.</div>
          </div>
          <div className="w-44"><Select value={kind} onChange={setKind} options={KINDS} /></div>
          <Button variant="primary" icon={<Shuffle className="h-3.5 w-3.5" />} loading={busy} onClick={() => load(next && next.kind === kind ? next.seed : undefined)}>
            {data ? "Next map" : "Find a map"}
          </Button>
          {data && (
            <>
              <Button icon={playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />} disabled={busy}
                onClick={() => { if (finished) setT(0); setPlaying((p) => !p); }}>{playing ? "Pause" : finished ? "Replay" : "Play"}</Button>
              <Button icon={<RotateCcw className="h-3.5 w-3.5" />} disabled={busy} onClick={() => { setT(0); setPlaying(true); }}>Restart</Button>
              <Segmented value={speed} onChange={setSpeed} size="sm" options={[{ value: "1", label: "1×" }, { value: "2", label: "2×" }, { value: "4", label: "4×" }]} />
            </>
          )}
        </div>
        {busy && <div className="mt-2 text-[12px] text-ink-3">Searching fresh maps for one where the difference is clear (up to ~15 s)…</div>}
      </section>

      {!data ? (
        <div className="panel"><EmptyState icon={<Sparkles className="h-4 w-4" />} title="Press “Find a map” to start">
          NEXUS generates maps the AI has never seen and runs both versions on each until it finds one where the plain AI fails and the full system succeeds. Then it replays both runs side by side.
        </EmptyState></div>
      ) : (
        <>
          <div className="grid gap-4 lg:grid-cols-2">
            <RunPanel world={data.world} run={raw!} t={t} trail="trailRaw" title="AI alone" subtitle="Trained DQN policy · no safety shield · no route guide" />
            <RunPanel world={data.world} run={safe!} t={t} trail="trailSafe" title="NEXUS full system" subtitle="Same DQN · + safety shield · + route guide · + stuck recovery" />
          </div>
          <section className="panel px-4 py-3 text-[12.5px] text-ink-2">
            <div className="mb-1.5 flex flex-wrap items-center gap-2 text-[11.5px] text-ink-3">
              <span>Map: {KIND_NAME[data.kind] ?? data.kind} · seed <span className="mono">{data.seed}</span> · never used in training</span>
              <span className="flex items-center gap-1.5"><span className="inline-block h-2 w-2 rounded-full" style={{ background: C.shield }} />shield changed the command</span>
              <span className="flex items-center gap-1.5"><span className="inline-block h-2 w-2 rounded-full" style={{ background: C.mover }} />moving obstacle</span>
            </div>
            {finished ? (
              <p>
                <b className="text-ink">AI alone:</b> {raw!.outcome === "collision" ? `crashed after ${raw!.steps} steps (${raw!.collision_cause}).` : raw!.outcome === "timeout" ? `got stuck and timed out after ${raw!.steps} steps.` : `reached the goal in ${raw!.steps} steps.`}{" "}
                <b className="text-ink">Full system:</b> {safe!.outcome === "success" ? `reached the goal in ${safe!.steps} steps (${safe!.path_length.toFixed(1)} m); the safety shield corrected ${safe!.interventions} risky commands.` : `${OUTCOME[safe!.outcome].text.toLowerCase()} after ${safe!.steps} steps.`}
                {!data.contrast && " (No contrasting map was found within the time limit; this is the closest one.)"}
              </p>
            ) : <p>Playing… step {Math.min(t, total)} of {total}</p>}
          </section>
        </>
      )}
    </div>
  );
}
