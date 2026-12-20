import clsx from "clsx";
import { CheckCircle2, Circle, CircleDot, Copy, Cpu, Wrench } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "../components/ui/button";
import { Badge } from "../components/ui/feedback";
import { useToast } from "../components/ui/overlay";
import { Panel } from "../components/ui/panel";

/** Prototype build tracker: parts, wiring and the bring-up steps from docs/BUILD_GUIDE.md.
 *  Progress is stored in this browser (localStorage) - tick items off as the robot comes together. */

type PartState = "have" | "buy" | "check";
interface Part { id: string; name: string; qty: string; note?: string; initial: PartState }
interface Step { id: string; title: string; detail: string; cmd?: string; initial?: boolean }
interface Stage { id: string; title: string; steps: Step[] }

const PARTS: Part[] = [
  { id: "lidar", name: "YDLIDAR X2 + USB board", qty: "1", note: "Tested on COM11: ~11 scans/s, ~240 points", initial: "have" },
  { id: "esp32", name: "ESP32-WROOM dev kit", qty: "1 (+1 spare)", initial: "have" },
  { id: "driver", name: "TB6612FNG motor driver (DFRobot Fermion)", qty: "1 (+1 spare)", initial: "have" },
  { id: "battery", name: "3S Li-ion battery 11.1 V 2500 mAh", qty: "1", initial: "have" },
  { id: "bms", name: "3S BMS board", qty: "1", note: "Only if the pack has no protection", initial: "have" },
  { id: "caster", name: "Metal ball caster", qty: "1-2", initial: "have" },
  { id: "screws", name: "M3 screws + short standoffs", qty: "kit", initial: "have" },
  { id: "motors", name: "12 V gear motors with encoder (JGA25-370, 150-200 rpm)", qty: "2", note: "Need gear ratio + encoder PPR for the firmware", initial: "check" },
  { id: "wheels", name: "Wheels with 4 mm coupling (125 mm)", qty: "2", note: "The Engineer Store", initial: "buy" },
  { id: "brackets", name: "25 mm motor brackets", qty: "2", note: "The Engineer Store", initial: "buy" },
  { id: "buck", name: "LM2596 buck converter (set to 5.0 V)", qty: "1", note: "The Engineer Store", initial: "buy" },
  { id: "charger", name: "12.6 V 3S charger (plug fits battery)", qty: "1", initial: "buy" },
  { id: "estop", name: "Mushroom e-stop, latching, NC", qty: "1", initial: "buy" },
  { id: "switch", name: "Rocker switch 6 A", qty: "1", initial: "buy" },
  { id: "fuse", name: "3 A fuse + inline holder", qty: "1", initial: "buy" },
  { id: "plates", name: "Chassis plates, 20-25 cm", qty: "2", initial: "buy" },
  { id: "standoffs", name: "M3 standoffs 30-40 mm", qty: "4-6", initial: "buy" },
  { id: "wires", name: "Jumper wires, 20 AWG wire, DC jack", qty: "set", initial: "buy" },
  { id: "passives", name: "470 µF cap, 10k ×2, 100k, 22k resistors, perfboard", qty: "set", initial: "buy" },
];

const STAGES: Stage[] = [
  { id: "software", title: "Software (ready before the parts)", steps: [
    { id: "sw-lidar", title: "LiDAR driver + live view", detail: "Hardware Bridge → USB LiDAR shows the real scan, room map and policy preview.", initial: true },
    { id: "sw-fw", title: "ESP32 firmware compiles", detail: "Wi-Fi access point, motor PID, encoders, watchdog, e-stop sense.", cmd: "cd firmware/esp32_robot && pio run", initial: true },
    { id: "sw-rehearse", title: "Rehearse with the virtual robot", detail: "Same Wi-Fi protocol as the real robot, no hardware needed.", cmd: "python main.py virtual-robot", initial: true },
  ] },
  { id: "build", title: "Build", steps: [
    { id: "b-power", title: "Power chain", detail: "Battery → 3 A fuse → switch → e-stop (NC) → TB6612 VM. Buck converter set to 5.0 V BEFORE connecting the ESP32 and LiDAR. All grounds common." },
    { id: "b-motors", title: "Motors, brackets, wheels", detail: "Mount both motors on the bottom plate; caster at the back. Robot must fit a 30 cm circle." },
    { id: "b-wiring", title: "Signal wiring", detail: "LiDAR TX → GPIO 16 · left motor PWMA/AIN1/AIN2 → 25/26/27 · right PWMB/BIN1/BIN2 → 14/12/13 · STBY → 4 · encoders → 34/35 and 36/39 (3.3 V)." },
    { id: "b-lidar", title: "LiDAR on top, centred", detail: "0° mark facing the robot's front, nothing taller around it. 470 µF across the LiDAR power." },
  ] },
  { id: "flash", title: "Firmware", steps: [
    { id: "f-config", title: "Set the encoder constant", detail: "ENCODER_COUNTS_PER_REV = 2 × 11 × gear ratio in firmware/esp32_robot/include/config.h, then measure: 10 hand turns ÷ 10." },
    { id: "f-flash", title: "Flash and check the serial monitor", detail: "Expect “pathbot fw 1: Wi-Fi 'pathbot' at 192.168.4.1”.", cmd: "cd firmware/esp32_robot && pio run -t upload && pio device monitor" },
  ] },
  { id: "bench", title: "Bench test (wheels off the ground)", steps: [
    { id: "t-5v", title: "5.0 V at the buck output", detail: "Measure with a multimeter before plugging anything in." },
    { id: "t-monitor", title: "Connect over Wi-Fi", detail: "Join the 'pathbot' Wi-Fi, then open the monitor.", cmd: "python main.py monitor --backend wifi" },
    { id: "t-dir", title: "Directions", detail: "Forward turns both wheels forward; left turns the robot left. Fix with LEFT_REVERSED / RIGHT_REVERSED." },
    { id: "t-enc", title: "Encoders", detail: "Ticks increase when the wheels turn forward." },
    { id: "t-scan", title: "LiDAR orientation", detail: "A box in front shortens the FRONT beams. Otherwise set sensor.scan_angle_offset_deg." },
    { id: "t-watchdog", title: "Watchdog", detail: "Close the monitor or turn Wi-Fi off while driving: wheels stop within 0.5 s." },
    { id: "t-estop", title: "E-stop", detail: "Press it while driving: wheels stop immediately, monitor shows the e-stop flag." },
    { id: "t-pid", title: "Speed loop", detail: "At 0.10 m/s the wheels turn smoothly; if they oscillate, lower KP/KI." },
  ] },
  { id: "floor", title: "On the floor", steps: [
    { id: "c-cal", title: "Calibrate distance and rotation", detail: "Copy the two scale factors into calibration: in config/robot_profile.yaml.", cmd: "python main.py calibrate --backend wifi" },
    { id: "s-1", title: "Stage 1: 0.10 m/s", detail: "5 floor runs without contact. Someone holds the e-stop in every run." },
    { id: "s-2", title: "Stage 2: 0.20 m/s", detail: "5 arena runs without contact or e-stop." },
    { id: "s-3", title: "Stage 3: 0.30 m/s + 20 recorded trials", detail: "Then compare with the simulator (target gap ≤ 15 points).", cmd: "python main.py sim-vs-real" },
  ] },
];

const KEY = "nexus.prototype.v1";
interface Saved { parts: Record<string, PartState>; steps: Record<string, boolean> }

function load(): Saved {
  const base: Saved = { parts: Object.fromEntries(PARTS.map((p) => [p.id, p.initial])), steps: {} };
  for (const s of STAGES) for (const st of s.steps) base.steps[st.id] = !!st.initial;
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) { const j = JSON.parse(raw) as Partial<Saved>; return { parts: { ...base.parts, ...j.parts }, steps: { ...base.steps, ...j.steps } }; }
  } catch { /* corrupt or blocked storage: start from the defaults */ }
  return base;
}

const NEXT: Record<PartState, PartState> = { buy: "have", have: "check", check: "buy" };
const PART_LOOK: Record<PartState, { tone: "good" | "warn" | "muted"; label: string }> = {
  have: { tone: "good", label: "have" }, buy: { tone: "muted", label: "to buy" }, check: { tone: "warn", label: "check" },
};

function Progress({ value, label }: { value: number; label: string }) {
  return (
    <div>
      <div className="mb-1 flex justify-between text-[11.5px]"><span className="text-ink-3">{label}</span><span className="mono text-ink">{Math.round(value * 100)}%</span></div>
      <div className="h-2 rounded-full bg-surface-3"><div className="h-2 rounded-full bg-violet transition-[width] duration-300" style={{ width: `${value * 100}%` }} /></div>
    </div>
  );
}

export function Prototype() {
  const [s, setS] = useState<Saved>(load);
  const toast = useToast();
  useEffect(() => { try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* ignore */ } }, [s]);

  const have = PARTS.filter((p) => s.parts[p.id] === "have").length;
  const allSteps = STAGES.flatMap((x) => x.steps);
  const done = allSteps.filter((x) => s.steps[x.id]).length;
  const nextStep = allSteps.find((x) => !s.steps[x.id]);
  const copy = (cmd: string) => { navigator.clipboard?.writeText(cmd).then(() => toast("success", "Copied", cmd)).catch(() => undefined); };

  return (
    <div className="space-y-4 p-4">
      <section className="panel px-4 py-3.5">
        <div className="flex flex-wrap items-center gap-4">
          <Wrench className="h-5 w-5 text-violet" />
          <div className="min-w-0 flex-1">
            <div className="text-[15px] font-semibold">Robot prototype</div>
            <div className="text-[12px] text-ink-3">Two-wheel robot with a YDLIDAR X2 and an ESP32; the trained policy runs on the laptop over Wi-Fi. Click items to update them (saved in this browser).</div>
          </div>
          <div className="w-52"><Progress value={have / PARTS.length} label={`Parts: ${have} / ${PARTS.length}`} /></div>
          <div className="w-52"><Progress value={done / allSteps.length} label={`Bring-up: ${done} / ${allSteps.length} steps`} /></div>
          <Link to="/hardware"><Button icon={<Cpu className="h-3.5 w-3.5" />}>Hardware Bridge</Button></Link>
        </div>
        {nextStep && <div className="mt-3 rounded-lg border border-line bg-surface-2 px-3 py-2 text-[12px]"><span className="text-ink-3">Next step: </span><span className="text-ink">{nextStep.title}</span><span className="text-ink-3"> - {nextStep.detail}</span></div>}
      </section>

      <div className="grid gap-4 xl:grid-cols-[1fr_1.25fr]">
        <div className="space-y-4">
          <Panel eyebrow="Bill of materials" title="Parts" actions={<span className="text-[11px] text-ink-3">click a status to change it</span>}>
            <div className="divide-y divide-line">
              {PARTS.map((p) => {
                const st = s.parts[p.id];
                return (
                  <div key={p.id} className="flex items-center gap-3 py-2">
                    <div className="min-w-0 flex-1">
                      <div className={clsx("text-[12.5px]", st === "have" ? "text-ink" : "text-ink-2")}>{p.name} <span className="mono text-[11px] text-ink-3">× {p.qty}</span></div>
                      {p.note && <div className="text-[11px] text-ink-3">{p.note}</div>}
                    </div>
                    <button onClick={() => setS((v) => ({ ...v, parts: { ...v.parts, [p.id]: NEXT[st] } }))} aria-label={`${p.name}: ${PART_LOOK[st].label}, click to change`}>
                      <Badge tone={PART_LOOK[st].tone}>{PART_LOOK[st].label}</Badge>
                    </button>
                  </div>
                );
              })}
            </div>
          </Panel>
          <Panel eyebrow="Matches firmware/esp32_robot/include/config.h" title="Power wiring">
            <pre className="mono overflow-x-auto rounded-lg border border-line bg-surface-2 p-3 text-[11.5px] leading-relaxed text-ink-2">{`Battery 3S ─ fuse 3A ─ switch ─┬─ E-STOP (NC) ─ TB6612 VM ── motors
                               └─ buck 5.0 V ─┬─ ESP32 5V/VIN
                                              └─ LiDAR 5V (+470 µF)
All grounds common.`}</pre>
          </Panel>
        </div>

        <div className="space-y-4">
          {STAGES.map((stage) => {
            const n = stage.steps.filter((x) => s.steps[x.id]).length;
            return (
              <Panel key={stage.id} title={stage.title} actions={<Badge tone={n === stage.steps.length ? "good" : n ? "info" : "muted"}>{n} / {stage.steps.length}</Badge>} dense>
                <div className="space-y-1">
                  {stage.steps.map((st) => {
                    const on = !!s.steps[st.id];
                    const isNext = nextStep?.id === st.id;
                    return (
                      <div key={st.id} className={clsx("flex gap-2.5 rounded-lg px-2 py-1.5", isNext && "bg-violet-soft")}>
                        <button className="mt-[1px] shrink-0" onClick={() => setS((v) => ({ ...v, steps: { ...v.steps, [st.id]: !on } }))} aria-label={`${st.title}: ${on ? "done" : "not done"}`}>
                          {on ? <CheckCircle2 className="h-4 w-4 text-good" /> : isNext ? <CircleDot className="h-4 w-4 text-violet" /> : <Circle className="h-4 w-4 text-ink-3" />}
                        </button>
                        <div className="min-w-0 flex-1">
                          <div className={clsx("text-[12.5px]", on ? "text-ink-2" : "text-ink")}>{st.title}</div>
                          <div className="text-[11.5px] leading-relaxed text-ink-3">{st.detail}</div>
                          {st.cmd && (
                            <button onClick={() => copy(st.cmd!)} className="mono mt-1 inline-flex max-w-full items-center gap-1.5 truncate rounded border border-line bg-surface-2 px-1.5 py-0.5 text-[11px] text-ink-2 hover:text-ink" title="Copy command">
                              <Copy className="h-3 w-3 shrink-0" />{st.cmd}
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </Panel>
            );
          })}
        </div>
      </div>
    </div>
  );
}
