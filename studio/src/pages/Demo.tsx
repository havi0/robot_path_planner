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
  bumps?: [number, number][]; bump_steps?: number[];
}
interface DemoWorld {
  width: number; height: number; rects: number[][]; start: number[]; goal: number[];
  mover_radius: number; goal_radius: number; robot_radius: number;
}
type Mode = "safety" | "bumper";
interface DemoResult { kind: string; seed: number; mode?: Mode; next_seed: number; maps_tried: number; contrast: boolean; world: DemoWorld; runs: { raw: DemoRun; safe: DemoRun } }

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
const BUMP_FLASH = 14; // steps the "BUMP" label stays up (covers the back-off + turn)
const TEXT: Record<Mode, { intro: string; left: [string, string]; right: [string, string]; empty: string; search: string }> = {
  safety: {
    intro: "Same map, same trained AI. Left: the AI on its own. Right: the AI with the safety shield and route guide. Every frame is a real simulation step.",
    left: ["AI alone", "Trained DQN policy · no safety shield · no route guide"],
    right: ["NEXUS full system", "Same DQN · + safety shield · + route guide · + stuck recovery"],
    empty: "NEXUS generates maps the AI has never seen and runs both versions on each until it finds one where the plain AI fails and the full system succeeds. Then it replays both runs side by side.",
    search: "Searching fresh maps for one where the difference is clear (up to ~15 s)…",
  },
  bumper: {
    intro: "Robot-vacuum bumper switch. Same narrow-passage map, same full system. Left: bumper off, the LiDAR margin keeps the robot from squeezing through. Right: bumper on, it creeps in slowly, and after a touch it backs off, turns and tries another way.",
    left: ["Bumper off", "Full system · keeps its LiDAR safety margin · will not touch anything"],
    right: ["Bumper on", "Full system · creeps in slowly · touch → back off → turn → new route"],
    empty: "NEXUS runs narrow-passage maps the AI has never seen, with the bumper off and on, until it finds one where the bumper makes the difference. Then it replays both runs side by side.",
    search: "Searching narrow-passage maps where the bumper makes the difference (up to ~15 s)…",
  },
};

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
  // bumper touches: a mark where it touched, and a label while it backs off and turns
  const bs = run.bump_steps ?? [];
  bs.forEach((st, i) => {
    if (st > n || !run.bumps?.[i]) return;
    const [bx, by] = run.bumps[i];
    ctx.strokeStyle = C.mover; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(X(bx), Y(by), 5, 0, Math.PI * 2); ctx.stroke();
    for (let k = 0; k < 8; k++) {                       // little burst
      const a = (k * Math.PI) / 4;
      ctx.beginPath(); ctx.moveTo(X(bx) + Math.cos(a) * 7, Y(by) + Math.sin(a) * 7); ctx.lineTo(X(bx) + Math.cos(a) * 11, Y(by) + Math.sin(a) * 11); ctx.stroke();
    }
  });
  const flashing = bs.some((st) => n >= st && n < st + BUMP_FLASH);
  // robot
  const rx = X(run.x[n]), ry = Y(run.y[n]), rr = Math.max(w.robot_radius * s, 4), th = run.theta[n];
  const crashed = run.outcome === "collision" && n === run.x.length - 1;
  const shieldNow = n > 0 && run.shield[n - 1];
  if (shieldNow) { ctx.beginPath(); ctx.arc(rx, ry, rr + 5, 0, Math.PI * 2); ctx.strokeStyle = C.shield; ctx.lineWidth = 2; ctx.stroke(); }
  ctx.beginPath(); ctx.arc(rx, ry, rr, 0, Math.PI * 2);
  ctx.fillStyle = crashed ? C.bad : trail; ctx.fill(); ctx.strokeStyle = tok("canvas"); ctx.lineWidth = 2; ctx.stroke();
  ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(rx + Math.cos(th) * rr * 1.6, ry - Math.sin(th) * rr * 1.6);
  ctx.strokeStyle = C.robot; ctx.lineWidth = 2; ctx.stroke();
  if (flashing && !crashed) {
    ctx.beginPath(); ctx.arc(rx, ry, rr + 6, 0, Math.PI * 2); ctx.strokeStyle = C.mover; ctx.lineWidth = 3; ctx.stroke();
    const label = "BUMP! backing off + turning";
    ctx.font = "700 12px Inter, system-ui, sans-serif";
    const tw = ctx.measureText(label).width;
    const lx = Math.min(rx + rr + 10, cssW - tw - 12), ly = Math.max(ry - rr - 12, 18);
    ctx.fillStyle = tok("canvas", 0.85); ctx.fillRect(lx - 5, ly - 13, tw + 10, 18);
    ctx.fillStyle = C.mover; ctx.fillText(label, lx, ly);
  }
  if (crashed) {
    const k = rr + 7; ctx.strokeStyle = C.bad; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(rx - k, ry - k); ctx.lineTo(rx + k, ry + k); ctx.moveTo(rx + k, ry - k); ctx.lineTo(rx - k, ry + k); ctx.stroke();
    ctx.fillStyle = C.bad; ctx.font = "700 12px Inter, system-ui, sans-serif"; ctx.fillText("CRASH", rx + k + 4, ry - k);
  }
}

function RunPanel({ world, run, t, trail, title, subtitle, mode }: { world: DemoWorld; run: DemoRun; t: number; trail: TrailKey; title: string; subtitle: string; mode: Mode }) {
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
  const bumpsSoFar = (run.bump_steps ?? []).filter((st) => st <= n).length;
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
        {mode === "bumper"
          ? <div><div className="text-ink-3">Bumper touches</div><div className="mono text-ink">{bumpsSoFar}×</div></div>
          : <div><div className="text-ink-3">Shield stepped in</div><div className="mono text-ink">{shieldSoFar}×</div></div>}
        <div><div className="text-ink-3">Result</div><div className="text-ink">{done ? (run.outcome === "success" ? `${run.path_length.toFixed(1)} m driven` : run.collision_cause ?? OUTCOME[run.outcome].text) : "—"}</div></div>
      </div>
    </section>
  );
}

/** Presentation demo: the same map driven by the raw AI and by the full NEXUS stack, side by side. */
export function Demo() {
  const [kind, setKind] = useState("auto");
  const [mode, setMode] = useState<Mode>("safety");
  const [data, setData] = useState<DemoResult | null>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<"1" | "2" | "4">("2");
  const [busy, setBusy] = useState(false);
  const [next, setNext] = useState<{ kind: string; seed: number; mode: Mode } | null>(null);   // where "Next map" continues searching
  const run = useAction();
  const last = useRef(0);

  const total = data ? Math.max(data.runs.raw.steps, data.runs.safe.steps) : 0;

  const load = useCallback(async (seed?: number) => {
    setBusy(true); setPlaying(false);
    await run(async () => {
      const d = await post<DemoResult>("/api/demo/side_by_side", { kind, seed, mode });
      setData(d); setNext({ kind, seed: d.next_seed, mode }); setT(0); setPlaying(true);
    });
    setBusy(false);
  }, [kind, mode, run]);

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
  const shownMode: Mode = data?.mode ?? "safety";
  const tx = TEXT[mode], shownTx = TEXT[shownMode];
  const sameSearch = next && next.mode === mode && (mode === "bumper" || next.kind === kind);
  return (
    <div className="space-y-4 p-4">
      <section className="panel px-4 py-3.5">
        <div className="flex flex-wrap items-center gap-3">
          <Sparkles className="h-5 w-5 text-violet" />
          <div className="min-w-0 flex-1">
            <div className="text-[15px] font-semibold">Side-by-side demo</div>
            <div className="text-[12px] text-ink-3">{tx.intro}</div>
          </div>
          <Segmented value={mode} onChange={(m: Mode) => setMode(m)} size="sm" options={[{ value: "safety", label: "Safety layers" }, { value: "bumper", label: "Bumper switch" }]} />
          {mode === "safety" && <div className="w-44"><Select value={kind} onChange={setKind} options={KINDS} /></div>}
          <Button variant="primary" icon={<Shuffle className="h-3.5 w-3.5" />} loading={busy} onClick={() => load(sameSearch ? next!.seed : undefined)}>
            {data && sameSearch ? "Next map" : "Find a map"}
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
        {busy && <div className="mt-2 text-[12px] text-ink-3">{tx.search}</div>}
      </section>

      {!data ? (
        <div className="panel"><EmptyState icon={<Sparkles className="h-4 w-4" />} title="Press “Find a map” to start">
          {tx.empty}
        </EmptyState></div>
      ) : (
        <>
          <div className="grid gap-4 lg:grid-cols-2">
            <RunPanel world={data.world} run={raw!} t={t} trail="trailRaw" title={shownTx.left[0]} subtitle={shownTx.left[1]} mode={shownMode} />
            <RunPanel world={data.world} run={safe!} t={t} trail="trailSafe" title={shownTx.right[0]} subtitle={shownTx.right[1]} mode={shownMode} />
          </div>
          <section className="panel px-4 py-3 text-[12.5px] text-ink-2">
            <div className="mb-1.5 flex flex-wrap items-center gap-2 text-[11.5px] text-ink-3">
              <span>Map: {KIND_NAME[data.kind] ?? data.kind} · seed <span className="mono">{data.seed}</span> · never used in training</span>
              <span className="flex items-center gap-1.5"><span className="inline-block h-2 w-2 rounded-full" style={{ background: C.shield }} />shield changed the command</span>
              <span className="flex items-center gap-1.5"><span className="inline-block h-2 w-2 rounded-full" style={{ background: C.mover }} />{shownMode === "bumper" ? "bumper touch" : "moving obstacle"}</span>
            </div>
            {finished && shownMode === "bumper" ? (
              <p>
                <b className="text-ink">Bumper off:</b> {raw!.outcome === "success" ? `reached the goal in ${raw!.steps} steps.` : raw!.outcome === "timeout" ? `kept its distance from the walls, could not get through and timed out after ${raw!.steps} steps.` : `crashed after ${raw!.steps} steps.`}{" "}
                <b className="text-ink">Bumper on:</b> {safe!.outcome === "success" ? `crept into the gap, ${(safe!.bump_steps ?? []).length ? `touched ${(safe!.bump_steps ?? []).length}× (backed off and turned each time) ` : ""}and reached the goal in ${safe!.steps} steps.` : `${OUTCOME[safe!.outcome].text.toLowerCase()} after ${safe!.steps} steps.`}
                {!data.contrast && " (No contrasting map was found within the time limit; this is the closest one.)"}
              </p>
            ) : finished ? (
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
