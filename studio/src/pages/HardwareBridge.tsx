import clsx from "clsx";
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Cable, Lock, Radar, OctagonX, Plug, PlugZap, Power, ShieldAlert, ShieldCheck, Square, Unplug, Navigation, Wifi } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { SimCanvas } from "../components/sim/SimCanvas";
import { Button } from "../components/ui/button";
import { Field, NumberInput, Segmented, Select, Slider, Switch, TextInput } from "../components/ui/controls";
import { Badge, EmptyState, Tag } from "../components/ui/feedback";
import { ConfirmDialog, Dialog, useAction } from "../components/ui/overlay";
import { KeyValue, Panel } from "../components/ui/panel";
import { api } from "../lib/api";
import { tok } from "../lib/theme";
import { fmt, humanize, isTypingTarget, pct } from "../lib/format";
import { useLive } from "../lib/live";
import { nearTracks, type HardwareKind, type HardwareSnapshot } from "../lib/types";
import { Link } from "react-router-dom";
import { LidarSidePanel } from "../components/hardware/LidarSidePanel";
import { describeCmd, LidarView } from "../components/hardware/LidarView";

export function HardwareBridge() {
  const hw = useLive((s) => s.hardware);
  const mode = useLive((s) => s.operatingMode);
  const online = useLive((s) => s.connection === "online");
  const run = useAction();
  const [kind, setKind] = useState<HardwareKind>("usb_lidar");
  const [robotIp, setRobotIp] = useState("192.168.4.1");
  const [armOpen, setArmOpen] = useState(false);
  const [modeOpen, setModeOpen] = useState(false);
  const [profile, setProfile] = useState<Record<string, any> | null>(null);
  useEffect(() => { api.hardware.profile().then(setProfile).catch(() => setProfile(null)); }, []);

  const connected = hw?.status === "connected";
  const hwMode = mode === "hardware";
  const sensorOnly = connected && !!hw?.sensor_only;
  const canMove = hwMode && connected && !!hw?.armed && !hw?.estop && !sensorOnly;
  const [frozen, setFrozen] = useState(false);

  if (sensorOnly && hw) {
    // USB LiDAR: no motors, so the robot controls give way to a full-size scan view
    return (
      <div className="grid gap-4 p-4 lg:grid-cols-[minmax(0,1fr)_320px]">
        <section className="panel relative h-[calc(100vh-140px)] min-h-[480px] overflow-hidden">
          <LidarView hw={hw} frozen={frozen} />
        </section>
        <LidarSidePanel hw={hw} frozen={frozen} setFrozen={setFrozen} />
      </div>
    );
  }

  return (
    <div className="space-y-4 p-4">
      {!hwMode && (
        <div className="flex items-center gap-3 rounded-[10px] border border-warn/20 bg-warn/5 px-4 py-2.5 text-[12.5px] text-warn">
          <Lock className="h-4 w-4 shrink-0" />
          <span className="flex-1">Simulation mode: hardware motion controls are locked. You can still inspect the bridge and connect a backend.</span>
          <Button size="sm" variant="secondary" onClick={() => setModeOpen(true)}>Switch to Hardware mode</Button>
        </div>
      )}

      {/* -------- connection -------- */}
      <section className="panel flex flex-wrap items-center gap-x-8 gap-y-4 px-5 py-4">
        <div className="flex items-center gap-3">
          <div className={clsx("flex h-11 w-11 items-center justify-center rounded-xl border", connected ? (hw?.simulated ? "border-cyan/33 bg-cyan-soft text-cyan" : "border-good/33 bg-good/8 text-good") : "border-line-strong bg-surface-2 text-ink-3")}>
            {connected ? <PlugZap className="h-5 w-5" /> : <Unplug className="h-5 w-5" />}
          </div>
          <div>
            <div className="text-[15px] font-semibold">
              {connected ? (hw?.kind === "virtual_wifi" ? "Virtual Wi-Fi robot" : hw?.simulated ? "Simulation loopback" : sensorOnly ? `USB LiDAR · ${hw?.lidar?.port ?? ""}` : hw?.kind === "wifi" ? "Wi-Fi robot (ESP32)" : "Physical robot (ROS 2)") : hw?.status === "error" ? "Connection error" : "No robot connected"}
            </div>
            <div className="text-[12px] text-ink-3">
              {connected ? (hw?.kind === "virtual_wifi" ? "SIMULATED robot speaking the real ESP32 Wi-Fi protocol - rehearse here before the parts arrive" : hw?.simulated ? "SIMULATED backend behind the hardware bridge - no physical robot is moving" : sensorOnly ? `Real scan, sensor only - no motors · ${hw?.lidar?.points_per_scan ?? 0} points per scan` : "Live link to the robot driver")
                : hw?.last_error ?? "Hardware mode stays disconnected until a real backend is configured and connected."}
            </div>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone={connected ? (hw?.simulated ? "info" : "good") : hw?.status === "error" ? "bad" : "muted"}>{connected ? (hw?.simulated ? (hw?.kind === "virtual_wifi" ? "virtual · simulated" : "loopback · simulated") : sensorOnly ? "sensor only" : "connected") : hw?.status ?? "—"}</Badge>
          <Badge tone={hw?.armed ? "warn" : "muted"} pulse={hw?.armed}>{hw?.armed ? "ARMED" : "disarmed"}</Badge>
          <Badge tone={hw?.estop ? "bad" : "good"}>{hw?.estop ? "E-STOP engaged" : "E-stop released"}</Badge>
          <Badge tone={hw?.ros2_available ? "good" : "muted"}>ROS 2 {hw?.ros2_available ? "available" : "not installed"}</Badge>
        </div>
        <div className="ml-auto flex items-center gap-2">
          {!connected ? (
            <>
              <Segmented value={kind} onChange={setKind} options={[
                { value: "ros2", label: <><Cable className="h-3.5 w-3.5" /> ROS 2 robot</>, title: hw?.ros2_available ? "" : "ROS 2 not installed" },
                { value: "wifi", label: <><Wifi className="h-3.5 w-3.5" /> Wi-Fi robot</>, title: "The ESP32 robot: join its Wi-Fi network (default 'pathbot') first" },
                { value: "virtual_wifi", label: <>Virtual Wi-Fi robot</>, title: "A simulated ESP32 robot that speaks the same Wi-Fi protocol - practise without hardware" },
                { value: "loopback", label: <>Simulation loopback</> },
                { value: "usb_lidar", label: <><Radar className="h-3.5 w-3.5" /> USB LiDAR</>, title: "A LiDAR plugged into this laptop - sensor only, no motors" },
              ]} />
              {kind === "wifi" && <TextInput value={robotIp} onChange={(e) => setRobotIp(e.target.value)} className="w-[130px]" aria-label="Robot IP address" />}
              <Button variant="primary" disabled={!online} onClick={() => run(() => api.hardware.connect(kind, kind === "wifi" ? robotIp : undefined), kind === "loopback" ? "Loopback connected (simulated)" : kind === "virtual_wifi" ? "Virtual Wi-Fi robot connected (simulated)" : kind === "usb_lidar" ? "USB LiDAR connected" : "Connected")} icon={<Plug className="h-3.5 w-3.5" />}>Connect</Button>
            </>
          ) : (
            <Button variant="outline" onClick={() => run(() => api.hardware.disconnect(), "Disconnected")} icon={<Unplug className="h-3.5 w-3.5" />}>Disconnect</Button>
          )}
        </div>
      </section>

      <div className="grid gap-4 xl:grid-cols-[360px_minmax(0,1fr)_340px]">
        {/* -------- safety -------- */}
        <div className="space-y-4">
          <Panel title="Safety controls" eyebrow="Operator" dense>
            <button
              onClick={() => run(() => api.hardware.estop(!hw?.estop))}
              disabled={!online}
              className={clsx("flex w-full flex-col items-center justify-center gap-1 rounded-xl border-2 py-5 font-semibold tracking-wide transition-colors disabled:opacity-40",
                hw?.estop ? "border-line-strong bg-surface-3 text-ink-2 hover:bg-surface-2" : "border-bad bg-bad text-white shadow-md hover:bg-bad active:bg-bad")}
            >
              <OctagonX className="h-7 w-7" />
              {hw?.estop ? "RELEASE E-STOP" : "EMERGENCY STOP"}
              <span className="text-[10.5px] font-normal opacity-80">{hw?.estop ? "robot stays disarmed after release" : "stops motion and disarms immediately"}</span>
            </button>
            <div className="mt-3 grid grid-cols-2 gap-2">
              <Button variant={hw?.armed ? "secondary" : "primary"} disabled={!hwMode || !connected || hw?.armed || hw?.estop || sensorOnly} onClick={() => setArmOpen(true)} icon={<ShieldAlert className="h-3.5 w-3.5" />}>Arm robot</Button>
              <Button variant="outline" disabled={!hw?.armed} onClick={() => run(() => api.hardware.disarm(), "Disarmed")} icon={<ShieldCheck className="h-3.5 w-3.5" />}>Disarm</Button>
            </div>
            <div className="mt-3 rounded-lg border border-warn/20 bg-warn/4 p-2.5 text-[11.5px] leading-relaxed text-warn">
              The software e-stop depends on this computer, the network and the robot driver. It does <b>not</b> replace a physical emergency stop that cuts motor power.
            </div>
          </Panel>
          <Panel title="Safety mode" eyebrow="Moving obstacles" dense>
            {hw?.shield_modes && (
              <>
                <Select
                  value={hw.shield_mode ?? "basic"}
                  disabled={!online || hw.mode === "autonomous"}
                  onChange={(v) => run(() => api.hardware.shieldMode(v), `Safety mode: ${hw.shield_modes?.find((m) => m.id === v)?.label}`)}
                  options={hw.shield_modes.map((m) => ({ value: m.id, label: m.label }))}
                />
                <div className="mt-2 text-[11px] leading-relaxed text-ink-3">{hw.shield_modes.find((m) => m.id === hw.shield_mode)?.detail}</div>
                {hw.shield_mode !== "basic" && (
                  <div className="mt-2 rounded-lg border border-warn/20 bg-warn/4 p-2.5 text-[11.5px] leading-relaxed text-warn">
                    Not yet tested on the real robot. {hw.shield_mode === "improved" ? "Checks every 0.125 s: the LiDAR should deliver a scan at least every ~0.15 s. " : ""}The escape can back up at up to {hw.shield_mode === "improved" ? "0.25" : "0.15"} m/s - keep the area behind the robot clear.
                  </div>
                )}
                {hw.mode === "autonomous" && <div className="mt-2 text-[11px] text-ink-3">Stop autonomous navigation to change the mode.</div>}
              </>
            )}
            {connected && hw?.shield_mode !== "basic" && (
              <KeyValue label="Moving obstacles tracked" value={`${nearTracks(hw?.tracked_movers).length} within 2 m${(hw?.telemetry?.safety ?? []).includes("evasive") ? " · escaping" : ""}`}
                tone={(hw?.telemetry?.safety ?? []).includes("evasive") ? "warn" : undefined} />
            )}
          </Panel>
          <Panel title="Command limits" eyebrow="Enforced server-side" dense>
            {hw && <>
              <KeyValue label="Max linear (safety layer)" value={`${hw.limits.max_linear} m/s`} />
              <KeyValue label="Max angular (safety layer)" value={`${hw.limits.max_angular} rad/s`} />
              <KeyValue label="Robot profile linear cap" value={`${hw.limits.profile_max_linear} m/s`} />
              <KeyValue label="Robot profile angular cap" value={`${hw.limits.profile_max_angular} rad/s`} />
              <KeyValue label="Proximity stop distance" value={`${hw.limits.stop_distance} m`} />
              <KeyValue label="Sensor timeout" value={`${hw.limits.sensor_timeout} s`} />
              <KeyValue label="Manual dead-man timeout" value={`${hw.limits.manual_timeout} s`} />
            </>}
            <div className="mt-2 text-[11px] leading-relaxed text-ink-3">Link loss → stop + disarm. Stale or invalid scans → stop. The policy only chooses actions; it never commands motors directly.</div>
          </Panel>
        </div>

        {/* -------- telemetry / view -------- */}
        <div className="flex min-w-0 flex-col gap-4">
          <section className="panel relative h-[380px] overflow-hidden">
            {connected && hw?.world ? (
              <>
                <SimCanvas world={hw.world} robot={hw.telemetry?.pose ?? null} trail={hw.trail}
                  trackedMovers={hw.tracked_movers ?? []} escaping={(hw.telemetry?.safety ?? []).includes("evasive")}
                  sensor={hw.telemetry?.sensor ? { ranges: hw.telemetry.sensor.ranges, angles: hw.telemetry.sensor.angles, max_range: hw.telemetry.sensor.max_range } : null}
                  options={{ grid: true, trail: true, sensors: true }} active={hw.mode !== "idle"} showControls annotation={hw.kind === "virtual_wifi" ? "VIRTUAL WI-FI ROBOT · SIMULATED" : "LOOPBACK · SIMULATED BACKEND"}
                  markers={(hw.bumper?.bumps ?? []).map(([x, y]) => ({ x, y, color: tok("warn"), label: "BUMP" }))}
                  routePath={hw.route_guide?.path} routeWaypoint={hw.route_guide?.waypoint} />
                <div className="pointer-events-none absolute left-3 top-8"><Badge tone="info">Simulated - not a physical robot</Badge></div>
              </>
            ) : connected ? (
              <ScanView hw={hw!} />
            ) : (
              <EmptyState icon={<Unplug className="h-4 w-4" />} title="No telemetry"
                action={<Link to="/prototype"><Button size="sm" variant="secondary">Robot prototype progress</Button></Link>}>
                To see the real LiDAR: plug in its USB board, pick <b>USB LiDAR</b> above and press <b>Connect</b>. For the robot itself, follow the build steps on the prototype page.
              </EmptyState>
            )}
          </section>
          <Panel title="Telemetry" eyebrow="Live" dense>
            {!connected || !hw?.telemetry ? <div className="text-[12px] text-ink-3">Disconnected.</div> : (
              <div className="grid gap-x-8 md:grid-cols-2">
                <div>
                  <KeyValue label="Pose x / y" value={hw.telemetry.pose ? `${fmt(hw.telemetry.pose.x)} / ${fmt(hw.telemetry.pose.y)} m` : "NO DATA"} tone={hw.telemetry.pose ? undefined : "bad"} />
                  <KeyValue label="Heading" value={hw.telemetry.pose ? `${fmt((hw.telemetry.pose.theta * 180) / Math.PI, 1)}°` : "—"} />
                  <KeyValue label="Odometry age" value={hw.telemetry.pose ? `${fmt(hw.telemetry.pose.age, 2)} s` : "—"} tone={hw.telemetry.pose && hw.telemetry.pose.age > hw.limits.sensor_timeout ? "bad" : undefined} />
                  <KeyValue label="Mode" value={hw.mode} tone={hw.mode === "idle" ? "muted" : "warn"} />
                </div>
                <div>
                  <KeyValue label="Scan valid beams" value={hw.telemetry.sensor ? pct(hw.telemetry.sensor.valid_fraction) : "NO DATA"} tone={hw.telemetry.sensor ? (hw.telemetry.sensor.valid_fraction < 0.5 ? "bad" : undefined) : "bad"} />
                  <KeyValue label="Scan age" value={hw.telemetry.sensor ? `${fmt(hw.telemetry.sensor.age, 2)} s` : "—"} tone={hw.telemetry.sensor && hw.telemetry.sensor.age > hw.limits.sensor_timeout ? "bad" : undefined} />
                  <KeyValue label="Requested v / ω" value={hw.telemetry.requested ? `${fmt(hw.telemetry.requested.v)} / ${fmt(hw.telemetry.requested.w)}` : "—"} />
                  <KeyValue label="Executed v / ω" value={hw.telemetry.executed ? `${fmt(hw.telemetry.executed.v)} / ${fmt(hw.telemetry.executed.w)}` : "—"} />
                </div>
                <div className="md:col-span-2">
                  <KeyValue label="Safety layer" value={hw.telemetry.safety.length ? humanize(hw.telemetry.safety.join(", ")) : "nominal"} tone={hw.telemetry.safety.length ? "warn" : "good"} />
                </div>
              </div>
            )}
          </Panel>
        </div>

        {/* -------- control -------- */}
        <div className="space-y-4">
          <ManualControl hw={hw} enabled={canMove} />
          <Deployment hw={hw} enabled={canMove || sensorOnly} />
          <Panel title="Robot profile" eyebrow="config/robot_profile.yaml" dense>
            {profile ? (
              <>
                <KeyValue label="Model" value={profile.name} />
                <KeyValue label="Radius / wheel base" value={`${profile.geometry?.radius} / ${profile.geometry?.wheel_base} m`} />
                <KeyValue label="Calibration (lin / ang)" value={`${profile.calibration?.linear_scale} / ${profile.calibration?.angular_scale}`} />
                <KeyValue label="cmd_vel topic" value={profile.ros2?.cmd_vel_topic} />
                <KeyValue label="scan / odom topics" value={`${profile.ros2?.scan_topic} · ${profile.ros2?.odom_topic}`} />
                <div className="mt-2 text-[11px] text-ink-3">Edit the YAML on the robot computer and restart the server. See docs/HARDWARE.md for the bench-test procedure.</div>
              </>
            ) : <div className="text-[12px] text-ink-3">Profile unavailable.</div>}
          </Panel>
        </div>
      </div>

      <ArmDialog open={armOpen} onClose={() => setArmOpen(false)} hw={hw} />
      <ConfirmDialog open={modeOpen} onClose={() => setModeOpen(false)} title="Switch to Hardware mode?" confirmLabel="Switch mode"
        onConfirm={() => run(() => api.setMode("hardware"))}>
        This only unlocks the bridge controls. Motion still requires a connected backend and an explicit arm confirmation.
      </ConfirmDialog>
    </div>
  );
}

/** Arrow from the sensor: direction = where the command turns the robot (w), length = speed (v). */
function CmdArrow({ c, maxV, color, dashed }: { c: { v: number; w: number }; maxV: number; color: string; dashed?: boolean }) {
  const ang = Math.max(-1.2, Math.min(1.2, c.w * 0.8));          // CCW = left
  const len = Math.abs(c.v) < 0.01 ? 0 : 30 + 70 * Math.min(1, Math.abs(c.v) / (maxV || 1));
  if (len === 0) {
    if (Math.abs(c.w) < 0.05) return <rect x={-7} y={-7} width={14} height={14} fill="none" stroke={color} strokeWidth={2.5} />;
    const d = c.w > 0 ? -1 : 1;                                    // rotate-in-place: curved arrow
    return <path d={`M ${-14 * d} -16 A 20 20 0 0 ${d > 0 ? 1 : 0} ${14 * d} -16`} fill="none" stroke={color} strokeWidth={3} markerEnd={`url(#ah-${color.slice(1)})`} />;
  }
  const sgn = c.v > 0 ? 1 : -1;
  const x = -Math.sin(ang) * len * sgn, y = -Math.cos(ang) * len * sgn;
  return <line x1={0} y1={0} x2={x} y2={y} stroke={color} strokeWidth={dashed ? 2 : 3.5} strokeDasharray={dashed ? "5 4" : undefined} markerEnd={`url(#ah-${color.slice(1)})`} />;
}

function ScanView({ hw }: { hw: HardwareSnapshot }) {
  const s = hw.telemetry?.sensor;
  if (!s) return <EmptyState title="Waiting for scan data" />;
  const R = 150, cx = 0, cy = 0;
  const t = hw.telemetry;
  const showCmd = hw.mode === "autonomous" && t?.executed && t?.requested;
  const changed = showCmd && (Math.abs(t!.requested!.v - t!.executed!.v) > 0.01 || Math.abs(t!.requested!.w - t!.executed!.w) > 0.05);
  const goal = hw.mode === "autonomous" && hw.goal && hw.sensor_only ? hw.goal : null;
  const gs = R / s.max_range;
  return (
    <div className="flex h-full items-center justify-center">
      <svg viewBox="-170 -170 340 340" className="h-full max-h-[360px]">
        {[1, 2, 3].map((k) => <circle key={k} cx={cx} cy={cy} r={(R * k) / 3} fill="none" stroke="var(--color-surface-2)" />)}
        {s.angles.map((a, i) => {
          const r = s.ranges[i];
          const rr = ((r ?? s.max_range) / s.max_range) * R;
          return <line key={i} x1={0} y1={0} x2={-Math.sin(a) * rr} y2={-Math.cos(a) * rr} stroke={r === null ? "var(--color-bad)" : r < 0.5 ? "var(--color-serious)" : "var(--color-violet)"} strokeOpacity={0.7} />;
        })}
        <defs>
          {["var(--color-good)", "var(--color-ink-3)"].map((c) => (
            <marker key={c} id={`ah-${c.slice(1)}`} viewBox="0 0 10 10" refX="5" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill={c} /></marker>
          ))}
        </defs>
        {goal && <g transform={`translate(${-goal[1] * gs},${-goal[0] * gs})`}><circle r={7} fill="none" stroke="var(--color-warn)" strokeWidth={2} /><text y={-11} textAnchor="middle" fill="var(--color-warn)" fontSize="10">goal</text></g>}
        {changed && <CmdArrow c={t!.requested!} maxV={hw.limits.max_linear} color="var(--color-ink-3)" dashed />}
        {showCmd && <CmdArrow c={t!.executed!} maxV={hw.limits.max_linear} color="var(--color-good)" />}
        <circle r={8} fill="var(--color-surface-2)" stroke="var(--brand)" />
        <text y={R + 14} textAnchor="middle" fill="var(--color-ink-3)" fontSize="10" fontFamily="JetBrains Mono">range scan · forward = up · rings 1 m</text>
      </svg>
      {showCmd && (
        <div className="absolute left-3 top-3 rounded-lg border border-line-strong bg-surface-2/90 px-3 py-2 text-[12px] leading-relaxed">
          <div><span className="text-good">■</span> {hw.sensor_only ? "Would drive" : "Driving"}: <b>{describeCmd(t!.executed!)}</b></div>
          {changed && <div className="text-ink-3"><span className="text-ink-2">┅</span> Policy wanted: {describeCmd(t!.requested!)} · changed by safety ({humanize(t!.safety.join(", "))})</div>}
        </div>
      )}
    </div>
  );
}

function ManualControl({ hw, enabled }: { hw: HardwareSnapshot | null; enabled: boolean }) {
  const run = useAction();
  const [speed, setSpeed] = useState(0.5);
  const timer = useRef<number | undefined>(undefined);
  const lim = hw?.limits;
  const drive = (dv: number, dw: number) => {
    window.clearInterval(timer.current);
    if (!enabled || !lim) return;
    const send = () => api.hardware.manual(dv * lim.max_linear * speed, dw * lim.max_angular * speed).catch(() => window.clearInterval(timer.current));
    send();
    timer.current = window.setInterval(send, 150);
  };
  const release = () => {
    window.clearInterval(timer.current);
    timer.current = undefined;
  };
  useEffect(() => {
    const keys: Record<string, [number, number]> = { ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowLeft: [0, 1], ArrowRight: [0, -1] };
    const down = (e: KeyboardEvent) => { if (keys[e.key] && enabled && !e.repeat && !isTypingTarget(e)) { e.preventDefault(); drive(...keys[e.key]); } };
    const up = (e: KeyboardEvent) => keys[e.key] && release();
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); release(); };
  });
  const Pad = ({ dv, dw, icon, label }: { dv: number; dw: number; icon: React.ReactNode; label: string }) => (
    <button aria-label={label} disabled={!enabled} onPointerDown={() => drive(dv, dw)} onPointerUp={release} onPointerLeave={release}
      className="flex h-12 items-center justify-center rounded-lg border border-line-strong bg-surface-2 text-ink-2 transition-colors hover:bg-surface-3 active:border-violet active:bg-violet-soft active:text-violet disabled:opacity-30">
      {icon}
    </button>
  );
  return (
    <Panel title="Manual control" eyebrow="Override · hold to drive" dense actions={<Tag>arrow keys</Tag>}>
      <div className="mx-auto grid w-48 grid-cols-3 gap-1.5">
        <span /><Pad dv={1} dw={0} label="Forward" icon={<ArrowUp className="h-4 w-4" />} /><span />
        <Pad dv={0} dw={1} label="Turn left" icon={<ArrowLeft className="h-4 w-4" />} />
        <button aria-label="Stop" disabled={!enabled} onClick={() => run(() => api.hardware.stop())} className="flex h-12 items-center justify-center rounded-lg border border-line-strong bg-surface-3 text-ink-2 hover:text-ink disabled:opacity-30"><Square className="h-4 w-4" /></button>
        <Pad dv={0} dw={-1} label="Turn right" icon={<ArrowRight className="h-4 w-4" />} />
        <span /><Pad dv={-1} dw={0} label="Reverse" icon={<ArrowDown className="h-4 w-4" />} /><span />
      </div>
      <div className="mt-3"><Field label="Speed (fraction of limit)"><Slider value={speed} min={0.1} max={1} step={0.05} onChange={setSpeed} format={(v) => `${Math.round(v * 100)}%`} /></Field></div>
      <div className="mt-1 text-[11px] text-ink-3">{hw?.sensor_only && hw?.status === "connected" ? "USB LiDAR only - no motors to drive." : enabled ? "Commands expire 0.5 s after release (dead-man). Reverse is blocked by the safety layer unless enabled in config." : "Requires Hardware mode, a connected backend and an armed robot."}</div>
    </Panel>
  );
}

function Deployment({ hw, enabled }: { hw: HardwareSnapshot | null; enabled: boolean }) {
  const run = useAction();
  const models = useLive((s) => s.models);
  const [gx, setGx] = useState<number | null>(null);
  const [gy, setGy] = useState<number | null>(null);
  const [confirm, setConfirm] = useState(false);
  const [route, setRoute] = useState(true);
  const [bumper, setBumper] = useState(false);
  const preview = !!hw?.sensor_only && hw?.status === "connected";
  const bumperOk = ["wifi", "virtual_wifi", "loopback"].includes(hw?.kind ?? "");
  useEffect(() => {
    if (hw?.world && gx === null) { setGx(+hw.world.goal[0].toFixed(2)); setGy(+hw.world.goal[1].toFixed(2)); }
  }, [hw?.world, gx]);
  const auto = hw?.mode === "autonomous";
  // preview: show the running goal, else the 2 m-ahead default until the user types one
  const ux = auto && preview && hw?.goal ? hw.goal[0] : gx ?? (preview ? 2 : null);
  const uy = auto && preview && hw?.goal ? hw.goal[1] : gy ?? (preview ? 0 : null);
  return (
    <Panel title={preview ? "Policy preview" : "Autonomous deployment"} eyebrow={preview ? "Real scan · no motors" : "DQN + recovery + safety layer"} dense>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Goal x (m)"><NumberInput value={ux} onChange={(v) => setGx(v)} disabled={!enabled || auto} /></Field>
        <Field label="Goal y (m)"><NumberInput value={uy} onChange={(v) => setGy(v)} disabled={!enabled || auto} /></Field>
      </div>
      {!preview && (
        <div className="mt-3 space-y-2">
          <Switch checked={auto ? !!hw?.route_guide?.enabled : route} onChange={setRoute} disabled={auto} label="Route planning" description="Map what the LiDAR sees and go the long way round gaps too narrow for the robot" />
          <Switch checked={auto ? !!hw?.bumper?.enabled : bumper && bumperOk} onChange={setBumper} disabled={auto || !bumperOk} label="Bumper reaction"
            description={bumperOk ? "Only if the robot HAS a front bumper switch: creep into tight spots, back off and turn after a touch" : "Needs the Wi-Fi robot (with a bumper switch) or simulation"} />
          {hw?.bumper?.enabled && auto && <div className="text-[11.5px] text-ink-3">Bumps this run: <span className="mono text-ink">{hw.bumper.bumps.length}</span>{hw.bumper.reacting && <span className="ml-2 text-warn">backing off…</span>}</div>}
        </div>
      )}
      <div className="mt-3 flex gap-2">
        <Button variant="primary" className="flex-1" disabled={!enabled || auto || ux === null || uy === null || !models?.dqn}
          onClick={() => preview ? run(() => api.hardware.deploy([ux!, uy!]), "Policy preview started") : setConfirm(true)} icon={<Navigation className="h-3.5 w-3.5" />}>{preview ? "Preview policy" : "Deploy policy"}</Button>
        <Button variant="outline" disabled={!auto} onClick={() => run(() => api.hardware.stop(), "Stopped")} icon={<Power className="h-3.5 w-3.5" />}>Stop</Button>
      </div>
      {preview && <div className="mt-2 text-[11px] leading-relaxed text-ink-3">The goal is in metres from the LiDAR: x = ahead (its front mark), y = left. The robot never moves here, so the arrow shows the policy's FIRST choice from this spot. Move objects around to see it react.</div>}
      <div className="mt-2 flex items-center justify-between text-[11.5px]">
        <span className="text-ink-3">Policy: {models?.dqn?.label ?? "none loaded"}</span>
        {hw?.deploy_outcome && <Badge tone={hw.deploy_outcome === "success" ? "good" : "bad"}>{hw.deploy_outcome}</Badge>}
      </div>
      <ConfirmDialog open={confirm} onClose={() => setConfirm(false)} title="Start autonomous navigation?" confirmLabel="Start" danger={!hw?.simulated}
        onConfirm={() => run(() => api.hardware.deploy([gx!, gy!], { route, bumper: bumper && bumperOk }), "Autonomous navigation started")}>
        {hw?.simulated ? `The policy will drive the SIMULATED ${hw?.kind === "virtual_wifi" ? "virtual Wi-Fi" : "loopback"} robot.` : <>The learned policy will move the <b className="text-ink">physical robot</b> toward ({gx}, {gy}). Keep a hand on the physical e-stop. Any manual command overrides it.</>}
      </ConfirmDialog>
    </Panel>
  );
}

function ArmDialog({ open, onClose, hw }: { open: boolean; onClose: () => void; hw: HardwareSnapshot | null }) {
  const run = useAction();
  const [text, setText] = useState("");
  const [checks, setChecks] = useState([false, false, false]);
  useEffect(() => { if (open) { setText(""); setChecks([false, false, false]); } }, [open]);
  const items = ["The test area is clear of people and fragile objects", "An operator can reach the physical emergency stop", "Wheels / motors were bench-tested (docs/HARDWARE.md)"];
  const ok = checks.every(Boolean) && text === hw?.arm_phrase;
  return (
    <Dialog open={open} onClose={onClose} title={hw?.simulated ? "Arm loopback robot (simulated)" : "Arm physical robot"}
      footer={<><Button variant="ghost" onClick={onClose}>Cancel</Button>
        <Button variant="danger" disabled={!ok} onClick={async () => { const r = await run(() => api.hardware.arm(text), "Robot armed"); if (r) onClose(); }}>Arm robot</Button></>}>
      <div className="space-y-2">
        {items.map((it, i) => (
          <label key={i} className="flex cursor-pointer items-start gap-2.5 text-[12.5px] text-ink-2">
            <input type="checkbox" checked={checks[i]} onChange={(e) => { const v = e.target.checked; setChecks((prev) => prev.map((c, j) => (j === i ? v : c))); }} className="mt-0.5 accent-violet" />
            {it}
          </label>
        ))}
      </div>
      <div className="mt-4">
        <Field label={`Type ${hw?.arm_phrase ?? "ARM"} to confirm`}><TextInput value={text} onChange={(e) => setText(e.target.value)} placeholder={hw?.arm_phrase} /></Field>
      </div>
    </Dialog>
  );
}
