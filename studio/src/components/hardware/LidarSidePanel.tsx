import { Navigation, Pause, Play, Power, Radar, Unplug } from "lucide-react";
import { useState } from "react";
import { api } from "../../lib/api";
import { fmt, humanize, pct } from "../../lib/format";
import { useLive } from "../../lib/live";
import type { HardwareSnapshot } from "../../lib/types";
import { Button } from "../ui/button";
import { Field, NumberInput } from "../ui/controls";
import { Badge } from "../ui/feedback";
import { useAction } from "../ui/overlay";
import { KeyValue, Panel } from "../ui/panel";
import { describeCmd } from "./LidarView";

export function LidarSidePanel({ hw, frozen, setFrozen }: { hw: HardwareSnapshot; frozen: boolean; setFrozen: (v: boolean) => void }) {
  const run = useAction();
  const models = useLive((s) => s.models);
  const [gx, setGx] = useState<number | null>(2);
  const [gy, setGy] = useState<number | null>(0);
  const t = hw.telemetry;
  const pts = t?.points ?? [];
  let nearest: [number, number] | null = null;
  let front: number | null = null;
  for (const p of pts) {
    if (!nearest || p[1] < nearest[1]) nearest = p;
    if (Math.abs(p[0]) <= 10 && (front === null || p[1] < front)) front = p[1];
  }
  const auto = hw.mode === "autonomous";
  const shownX = auto && hw.goal ? hw.goal[0] : gx;
  const shownY = auto && hw.goal ? hw.goal[1] : gy;
  const changed = auto && t?.requested && t?.executed &&
    (Math.abs(t.requested.v - t.executed.v) > 0.01 || Math.abs(t.requested.w - t.executed.w) > 0.05);
  const deg = (d: number) => `${((d + 360) % 360).toFixed(0)}°`;

  return (
    <div className="flex flex-col gap-4">
      <section className="panel px-4 py-3.5">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-good/33 bg-good/8 text-good"><Radar className="h-5 w-5" /></div>
          <div className="min-w-0 flex-1">
            <div className="text-[14.5px] font-semibold">USB LiDAR · {hw.lidar?.port}</div>
            <div className="text-[11.5px] text-ink-3">Real scan · sensor only · no motors</div>
          </div>
          <Badge tone={frozen ? "info" : "good"} pulse={!frozen}>{frozen ? "frozen" : "live"}</Badge>
        </div>
        <div className="mt-3 grid grid-cols-2 gap-2">
          <Button variant={frozen ? "primary" : "secondary"} onClick={() => setFrozen(!frozen)} icon={frozen ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}>{frozen ? "Resume" : "Freeze"}</Button>
          <Button variant="outline" onClick={() => run(() => api.hardware.disconnect(), "Disconnected")} icon={<Unplug className="h-3.5 w-3.5" />}>Disconnect</Button>
        </div>
      </section>

      <Panel title="Scan" eyebrow="Live readings" dense>
        <KeyValue label="Scan rate" value={hw.lidar?.rate_hz ? `${fmt(hw.lidar.rate_hz, 1)} Hz` : "—"} />
        <KeyValue label="Points per scan" value={pts.length || "—"} tone={pts.length ? undefined : "bad"} />
        <KeyValue label="Nearest object" value={nearest ? `${fmt(nearest[1] / 1000, 2)} m at ${deg(nearest[0])}` : "—"}
          tone={nearest && nearest[1] < 300 ? "warn" : undefined} />
        <KeyValue label="Straight ahead (±10°)" value={front !== null ? `${fmt(front / 1000, 2)} m` : "clear"} />
        <KeyValue label="Model beams with a reading" value={t?.sensor ? pct(t.sensor.valid_fraction) : "—"} />
        <div className="mt-1.5 text-[11px] leading-relaxed text-ink-3">Angles go counter-clockwise from the LiDAR's front mark: 90° is its left. Hover the view to read any spot.</div>
      </Panel>

      <Panel title="Policy preview" eyebrow="What the robot would do" dense>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Goal ahead x (m)"><NumberInput value={shownX} onChange={(v) => setGx(v)} disabled={auto} /></Field>
          <Field label="Goal left y (m)"><NumberInput value={shownY} onChange={(v) => setGy(v)} disabled={auto} /></Field>
        </div>
        <div className="mt-3 flex gap-2">
          <Button variant="primary" className="flex-1" disabled={auto || shownX === null || shownY === null || !models?.dqn}
            onClick={() => run(() => api.hardware.deploy([shownX!, shownY!]), "Policy preview started")} icon={<Navigation className="h-3.5 w-3.5" />}>Preview policy</Button>
          <Button variant="outline" disabled={!auto} onClick={() => run(() => api.hardware.stop(), "Preview stopped")} icon={<Power className="h-3.5 w-3.5" />}>Stop</Button>
        </div>
        {auto && t?.executed ? (
          <div className="mt-3 rounded-lg border border-good/25 bg-good/6 px-3 py-2.5 text-[12.5px]">
            <div className="text-ink-3 text-[11px]">Would drive</div>
            <div className="text-[15px] font-semibold text-good">{describeCmd(t.executed)}</div>
            <div className="mt-0.5 font-mono text-[11px] text-ink-3">v {fmt(t.executed.v)} m/s · ω {fmt(t.executed.w)} rad/s</div>
            {changed && <div className="mt-1.5 text-[11.5px] text-warn">Policy wanted “{describeCmd(t.requested!)}” - changed by safety ({humanize(t.safety.join(", "))})</div>}
          </div>
        ) : (
          <div className="mt-3 text-[11.5px] leading-relaxed text-ink-3">Runs the trained model and the safety shield on the real scan. Nothing moves: the arrow shows its choice from this spot. Move objects around to see it react.</div>
        )}
        <div className="mt-2 text-[11px] text-ink-3">Model: {models?.dqn?.label ?? "none loaded"}</div>
      </Panel>
    </div>
  );
}
