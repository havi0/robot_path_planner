import { Award } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "../components/ui/button";
import { EmptyState, Skeleton } from "../components/ui/feedback";
import { Panel } from "../components/ui/panel";
import { get } from "../lib/api";

interface RouteRow { kind: string; success_off: number; success_on: number; collision_off: number; collision_on: number; n: number }
interface MovingRow { model: string; shield: string; episodes: number; success: number; collision: number }
interface AblationRow { key: string; label: string; raw_success: number; raw_collision: number; shield_success: number; shield_collision: number; episodes: number }
interface Summary {
  route_guide: { maps_per_type: number; rows: RouteRow[]; all: Omit<RouteRow, "kind"> | null } | null;
  moving: { protocol: string; target_collision: number; moving: MovingRow[]; static: MovingRow[] } | null;
  ablation: { rows: AblationRow[]; seeds: number } | null;
  worlds?: { episodes: number; places: number | null; seeds: number | null; lidar: WorldsCond; camera: WorldsCond } | null;
}
interface WorldsCond { success: number; collision: number; blind: number; seen: number; blind_spot: { above: number; below: number; glass: number } }

const BEFORE = "var(--color-ink-3)";   // context (before)
const AFTER = "var(--color-violet)";    // series 1 (after)
const pc = (v: number | null | undefined, d = 0) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);
const KIND: Record<string, string> = {
  open: "Open room", dense_field: "Dense clutter", narrow_passage: "Narrow passage", dead_end: "Dead end", u_trap: "U-trap",
  multi_route: "Two routes", moving: "Moving obstacles", temporary_blockage: "Temporary blockage",
  difficult_start_goal: "Tight start / goal", blocked_shortcut: "Blocked shortcut", "movers 1-3": "1–3 moving obstacles",
};

function Hero({ label, before, after, note, better = "up" }: { label: string; before: string; after: string; note: string; better?: "up" | "down" }) {
  return (
    <div className="panel px-4 py-3.5">
      <div className="text-[11.5px] uppercase tracking-wide text-ink-3">{label}</div>
      <div className="mt-1.5 flex items-baseline gap-2">
        <span className="mono text-[20px] text-ink-3 line-through decoration-1">{before}</span>
        <span className="text-ink-3">→</span>
        <span className="mono text-[34px] font-semibold leading-none text-ink">{after}</span>
        <span className={better === "up" ? "text-[12px] text-good" : "text-[12px] text-good"}>{better === "up" ? "▲" : "▼"}</span>
      </div>
      <div className="mt-1.5 text-[11.5px] text-ink-3">{note}</div>
    </div>
  );
}

/** Paired horizontal bars: before (gray, context) vs after (violet). Values printed at bar ends; hover shows exact numbers. */
function PairedBars({ rows }: { rows: { name: string; before: number; after: number; n: number }[] }) {
  return (
    <div>
      <div className="mb-3 flex items-center gap-4 text-[11.5px] text-ink-2">
        <span className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: BEFORE }} />Without route guide</span>
        <span className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: AFTER }} />With route guide</span>
      </div>
      <div className="space-y-2.5">
        {rows.map((r) => (
          <div key={r.name} className="grid grid-cols-[150px_1fr] items-center gap-3" title={`${r.name}: ${pc(r.before)} → ${pc(r.after)} success (${r.n} fresh maps each)`}>
            <div className="truncate text-[12px] text-ink-2">{r.name}</div>
            <div className="space-y-[2px]">
              {[{ v: r.before, c: BEFORE }, { v: r.after, c: AFTER }].map((b, i) => (
                <div key={i} className="flex items-center gap-2">
                  <div className="h-[9px] rounded-r-[4px]" style={{ width: `calc(${Math.max(b.v * 100, 0.5)}% - 40px)`, background: b.c }} />
                  <span className="mono text-[11px] text-ink-2">{pc(b.v)}</span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

/** One-page summary of the project's measured results, read from the saved result files (results/*.json). */
export function KeyResults() {
  const [s, setS] = useState<Summary | null | "error">(null);
  useEffect(() => { get<Summary>("/api/demo/summary").then(setS).catch(() => setS("error")); }, []);
  if (s === null) return <div className="p-4"><Skeleton className="h-64" /></div>;
  if (s === "error") return <div className="p-4"><div className="panel"><EmptyState title="Could not load results">Is the backend running?</EmptyState></div></div>;

  const rg = s.route_guide;
  const dqnMoving = s.moving?.moving.filter((r) => r.model === "models/dqn.pt") ?? [];
  const mvOld = dqnMoving.find((r) => r.shield === "original"), mvNew = dqnMoving.find((r) => r.shield === "improved");
  const ab = s.ablation?.rows ?? [];
  const base = ab.find((r) => r.key === "baseline"), best = ab.find((r) => r.key === "full-sectormin");
  const bars = (rg?.rows ?? []).filter((r) => r.kind !== "open").map((r) => ({ name: KIND[r.kind] ?? r.kind, before: r.success_off, after: r.success_on, n: r.n }))
    .sort((a, b) => (b.after - b.before) - (a.after - a.before));

  return (
    <div className="space-y-4 p-4">
      <section className="panel px-4 py-3.5">
        <div className="flex flex-wrap items-center gap-3">
          <Award className="h-5 w-5 text-violet" />
          <div className="min-w-0 flex-1">
            <div className="text-[15px] font-semibold">Key results</div>
            <div className="text-[12px] text-ink-3">Every number comes from saved benchmark runs on maps the AI never trained on (files in <span className="mono">results/</span>).</div>
          </div>
          <Link to="/demo"><Button variant="primary">Watch the side-by-side demo</Button></Link>
        </div>
      </section>

      <div className="grid gap-4 md:grid-cols-3">
        {rg?.all && <Hero label="Success on all map types" before={pc(rg.all.success_off)} after={pc(rg.all.success_on)} note={`Route guide on vs off · ${rg.all.n} fresh maps`} />}
        {mvOld && mvNew && <Hero label="Collisions with moving obstacles" before={pc(mvOld.collision, 1)} after={pc(mvNew.collision, 1)} better="down" note={`Improved safety shield · ${mvNew.episodes} episodes · target ≤ ${pc(s.moving?.target_collision)}`} />}
        {base && best && <Hero label="AI alone: success rate" before={pc(base.raw_success)} after={pc(best.raw_success)} note={`Better training · ${best.episodes} episodes over ${s.ablation?.seeds} training seeds`} />}
      </div>

      {s.worlds && (() => {
        const w = s.worlds!;
        const row = (name: string, c: WorldsCond, color: string) => (
          <div className="grid grid-cols-[130px_1fr_auto] items-center gap-3" title={`${name}: ${pc(c.success, 1)} success, ${c.blind} blind-spot crashes (above ${c.blind_spot.above}, below ${c.blind_spot.below}, glass ${c.blind_spot.glass}), ${c.seen} crashes into things the LiDAR saw`}>
            <div className="text-[12px] text-ink-2">{name}</div>
            <div className="flex items-center gap-2">
              <div className="h-[9px] rounded-r-[4px]" style={{ width: `calc(${Math.max(c.success * 100, 0.5)}% - 40px)`, background: color }} />
              <span className="mono text-[11px] text-ink-2">{pc(c.success, 1)}</span>
            </div>
            <div className="mono text-[11px] text-ink-3">{c.blind} blind-spot · {c.seen} other crashes</div>
          </div>
        );
        return (
          <Panel eyebrow="3D Worlds" title="Real-life places: LiDAR only vs LiDAR + depth camera">
            <div className="space-y-2.5">
              {row("LiDAR only", w.lidar, BEFORE)}
              {row("LiDAR + camera", w.camera, AFTER)}
            </div>
            <div className="mt-3 text-[11.5px] text-ink-3">
              Success rate · {w.episodes} episodes each{w.places ? ` across ${w.places} places` : ""} (homes, warehouse, hospital, office, restaurant, shop, classroom), easy to hard.
              A blind-spot crash hits something the flat LiDAR scan can't see: above it (table tops, rack beams), below it (pallets, toys) or glass. People give way to the robot, except two distracted people on hard. <Link to="/worlds" className="text-violet underline">Open 3D Worlds</Link>
            </div>
          </Panel>
        );
      })()}

      <div className="grid gap-4 xl:grid-cols-[1.4fr_1fr]">
        {rg && (
          <Panel eyebrow="Route guide" title="Success rate by map type">
            <PairedBars rows={bars} />
            <div className="mt-3 text-[11.5px] text-ink-3">{rg.maps_per_type} fresh maps per type. The route guide maps what the LiDAR has seen and plans around gaps too narrow for the robot, so the AI stops getting trapped.</div>
          </Panel>
        )}
        <div className="space-y-4">
          {s.moving && (
            <Panel eyebrow="Safety shield" title="Moving obstacles (1–3 per map)">
              <table className="w-full text-[12px]">
                <thead><tr className="text-left text-ink-3"><th className="pb-1.5 font-normal">Model · shield</th><th className="pb-1.5 text-right font-normal">Success</th><th className="pb-1.5 text-right font-normal">Collisions</th></tr></thead>
                <tbody>
                  {s.moving.moving.map((r, i) => (
                    <tr key={i} className="border-t border-line">
                      <td className="py-1.5 text-ink-2">{r.model === "models/dqn.pt" ? "Deployed model" : r.model} · {r.shield}</td>
                      <td className="mono py-1.5 text-right text-ink">{pc(r.success, 1)}</td>
                      <td className="mono py-1.5 text-right text-ink">{pc(r.collision, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
          )}
          {ab.length > 0 && (
            <Panel eyebrow="Training improvements" title="AI alone vs AI + shield">
              <table className="w-full text-[12px]">
                <thead><tr className="text-left text-ink-3"><th className="pb-1.5 font-normal">Version</th><th className="pb-1.5 text-right font-normal">Success</th><th className="pb-1.5 text-right font-normal">Collisions</th><th className="pb-1.5 text-right font-normal">+ shield coll.</th></tr></thead>
                <tbody>
                  {ab.map((r) => (
                    <tr key={r.key} className="border-t border-line">
                      <td className="py-1.5 text-ink-2">{r.label}</td>
                      <td className="mono py-1.5 text-right text-ink">{pc(r.raw_success)}</td>
                      <td className="mono py-1.5 text-right text-ink">{pc(r.raw_collision, 1)}</td>
                      <td className="mono py-1.5 text-right text-ink">{pc(r.shield_collision, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="mt-2 text-[11.5px] text-ink-3">{s.ablation?.seeds} training seeds each, {ab[0]?.episodes} benchmark episodes per version.</div>
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
