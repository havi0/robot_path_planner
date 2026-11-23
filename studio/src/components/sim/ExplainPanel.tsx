/** "Why this action?" - live occlusion explanation of the DQN's decision (from the backend). */
import clsx from "clsx";
import { Lightbulb } from "lucide-react";
import { Panel } from "../ui/panel";
import type { SimSnapshot } from "../../lib/types";

export function ExplainPanel({ sim }: { sim: SimSnapshot | null }) {
  const e = sim?.explanation;
  const dqn = sim && ["dqn", "dqn_recovery"].includes(sim.policy);
  return (
    <Panel title="Why this action?" eyebrow="Decision explanation" dense
      actions={<Lightbulb className="h-3.5 w-3.5 text-[#c4bcff]" />}>
      {!dqn ? (
        <p className="text-[12px] leading-relaxed text-ink-3">Explanations are available for the learned DQN controllers. Planners follow a computed path, so there is no network decision to explain.</p>
      ) : !e || !e.available ? (
        <p className="text-[12px] text-ink-3">{e?.summary ?? "Waiting for the first decision..."}</p>
      ) : (
        <div className="space-y-3">
          <p className={clsx("text-[12.5px] leading-relaxed", e.source === "recovery" ? "text-warn" : "text-ink")} data-learn="explanation">{e.summary}</p>
          <div>
            <div className="mb-1.5 text-[11px] text-ink-3">Q-values {e.source === "preview" ? "(next decision)" : "(this decision)"}</div>
            <QBars q={e.q_values} chosen={e.network_choice} />
          </div>
          {e.factors.length > 0 && (
            <div>
              <div className="mb-1.5 text-[11px] text-ink-3">What drove it (drop in lead when removed)</div>
              <ul className="space-y-1.5">
                {e.factors.map((f) => {
                  const max = Math.max(...e.factors.map((x) => x.importance), 1e-6);
                  return (
                    <li key={f.label} className="text-[11.5px]">
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="truncate text-ink-2">{f.label}</span>
                        <span className="mono shrink-0 text-ink-3">{f.importance.toFixed(2)}</span>
                      </div>
                      <div className="mt-0.5 h-1 rounded-full bg-white/[0.05]">
                        <div className="h-full rounded-full bg-gradient-to-r from-[#ec835a] to-[#ffb38a]" style={{ width: `${(f.importance / max) * 100}%` }} />
                      </div>
                      {f.flips_to && <div className="mt-0.5 text-[10.5px] text-[#ffb38a]">alone flips the choice → {f.flips_to}</div>}
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
          <p className="text-[10.5px] leading-relaxed text-ink-3">
            Method: {e.method}. Orange beams in the 3D view mark the obstacles that mattered. The safety layer can still override this choice.
          </p>
        </div>
      )}
    </Panel>
  );
}

function QBars({ q, chosen }: { q: Record<string, number>; chosen: string }) {
  const vals = Object.values(q);
  const lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1;
  return (
    <div className="space-y-1">
      {Object.entries(q).map(([k, v]) => (
        <div key={k} className="flex items-center gap-2 text-[11.5px]">
          <span className={clsx("w-[72px] shrink-0", k === chosen ? "font-medium text-ink" : "text-ink-3")}>{k}</span>
          <div className="h-2 flex-1 rounded-full bg-white/[0.04]">
            <div className={clsx("h-full rounded-full transition-[width] duration-300", k === chosen ? "bg-violet" : "bg-white/20")}
              style={{ width: `${12 + ((v - lo) / span) * 88}%` }} />
          </div>
          <span className="mono w-12 shrink-0 text-right text-ink-3">{v.toFixed(2)}</span>
        </div>
      ))}
    </div>
  );
}

/** Per-beam influence in [0, 1] (positive support only), aligned with the sensor's beam order. */
export function beamInfluence(sim: SimSnapshot | null): number[] | null {
  const e = sim?.explanation;
  if (!e?.available || !e.beams?.length) return null;
  const max = Math.max(...e.beams.map((b) => b.importance), 1e-6);
  return e.beams.map((b) => (b.obstacle && b.importance > 0 ? Math.min(1, b.importance / max) : 0));
}
