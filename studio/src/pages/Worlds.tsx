/**
 * 3D Worlds: real-life indoor places (homes, warehouse, hospital, office, restaurant, supermarket,
 * classroom) with real heights. The 2D LiDAR only sees what crosses its scan plane; this page
 * shows where that goes wrong ("blind spots") and whether a depth camera helps.
 */
import { Box, Camera, Flag, Map as MapIcon, MapPin, Orbit, Play, RotateCcw, ScanLine, Shield, Shuffle, Video } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { Button } from "../components/ui/button";
import { NumberInput, Segmented, Select, Switch } from "../components/ui/controls";
import { Badge, type Tone } from "../components/ui/feedback";
import { useAction } from "../components/ui/overlay";
import { Panel } from "../components/ui/panel";
import { DepthImage, LidarMini, PlaceThumb, type DepthSnap } from "../components/worlds/SensorPanel";
import type { World3D } from "../components/worlds/furniture";
import type { WorldCamera } from "../components/worlds/WorldScene3D";
import { api, get, post } from "../lib/api";
import { useLive } from "../lib/live";
import { usePrefs } from "../lib/prefs";

const WorldScene3D = lazy(() => import("../components/worlds/WorldScene3D"));

interface PlaceInfo { name: string; title: string; size: [number, number]; palette: string; targets: string[] }
type Difficulty = "easy" | "normal" | "hard";

const BLURB: Record<string, string> = {
  apartment: "Living room, kitchen, bedroom. Raised sofa, chair legs, toys on the floor.",
  house: "Six rooms and a hallway. Table tops, beds, a glass divider.",
  warehouse: "Pallet racks, empty pallets, parked pallet jacks, glass site office.",
  hospital_ward: "Patient rooms, beds with low frames, IV poles, trolleys, glass nurses' station.",
  office: "Desk clusters, office-chair bases, glass meeting room.",
  restaurant: "Tables and chairs, bar with stools, kitchen.",
  supermarket: "Shelf aisles with low lips, trolleys, glass freezers, checkouts.",
  classroom: "Rows of desks and chairs, teacher's desk, bags on the floor.",
};
const PRETTY = (s: string) => s.replace(/_/g, " ");
const BLIND_TEXT: Record<string, string> = {
  above: "BLIND SPOT: above the scan plane",
  below: "BLIND SPOT: below the scan plane",
  glass: "BLIND SPOT: glass (laser passes through)",
};
const OUTCOME: Record<string, { tone: Tone; text: string }> = {
  success: { tone: "good", text: "Reached the goal" }, collision: { tone: "bad", text: "Crashed" }, timeout: { tone: "warn", text: "Timed out" },
};

function useDark() {
  return usePrefs().theme !== "light";        // "dark" and the original NEXUS look are both dark
}

export function Worlds() {
  const sim = useLive((s) => s.sim) as any;
  const run = useAction();
  const dark = useDark();
  const [places, setPlaces] = useState<PlaceInfo[]>([]);
  const [previews, setPreviews] = useState<Record<string, any>>({});
  const [pick, setPick] = useState("apartment");
  const [difficulty, setDifficulty] = useState<Difficulty>("normal");
  const [seed, setSeed] = useState(1);
  const [task, setTask] = useState<"point" | "object">("point");
  const [target, setTarget] = useState("");
  const [assist, setAssist] = useState(true);
  const [camera, setCamera] = useState<WorldCamera>("orbit");
  const [plane, setPlane] = useState(true);
  const [busy, setBusy] = useState(false);
  const [world3d, setWorld3d] = useState<{ version: number; world: World3D; place: any } | null>(null);
  const [gallery, setGallery] = useState(true);
  const [flash, setFlash] = useState<string | null>(null);
  const [pickMode, setPickMode] = useState<"start" | "goal" | null>(null);
  useEffect(() => {
    if (!pickMode) return;
    const k = (e: KeyboardEvent) => { if (e.key === "Escape") setPickMode(null); };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [pickMode]);

  useEffect(() => {
    get<{ places: PlaceInfo[] }>("/api/places").then((r) => setPlaces(r.places)).catch(() => {});
  }, []);
  useEffect(() => {
    places.forEach((p) => {
      if (previews[p.name]) return;
      get<any>(`/api/places/${p.name}/preview`).then((w) => setPreviews((v) => ({ ...v, [p.name]: w }))).catch(() => {});
    });
  }, [places]); // eslint-disable-line react-hooks/exhaustive-deps

  const info = places.find((p) => p.name === pick);
  useEffect(() => { if (info && !info.targets.includes(target)) setTarget(info.targets[0] ?? ""); }, [info, target]);

  // the live sim's 3D world (fetched once per world version)
  const version: number | undefined = sim?.world_version;
  const is3d = !!sim?.world3d;
  useEffect(() => {
    if (!is3d || version === undefined || world3d?.version === version) return;
    get<{ world_version: number; world: World3D; place: any }>("/api/sim/world3d")
      .then((r) => { setWorld3d({ version: r.world_version, world: r.world, place: r.place }); setGallery(false); })
      .catch(() => {});
  }, [is3d, version, world3d?.version]);

  // blind-spot flash on contact
  const blind: string | null = sim?.blind_spot ?? null;
  useEffect(() => {
    if (!blind || blind === "seen") return;
    setFlash(BLIND_TEXT[blind]);
    const t = window.setTimeout(() => setFlash(null), 2600);
    return () => window.clearTimeout(t);
  }, [blind, sim?.episode]);

  const start = useCallback(async () => {
    setBusy(true);
    await run(async () => {
      await post("/api/sim/place", { name: pick, seed, difficulty, task, target_label: task === "object" ? target : null, camera_assist: assist });
      if (sim?.policies?.dqn_recovery) await api.sim.policy("dqn_recovery");
      await api.sim.shield(true);
      await api.sim.shieldMode("improved");
      await api.sim.routeGuide(true);
      await api.sim.bumper(true);
      await api.sim.control("start");
      setGallery(false);
    });
    setBusy(false);
  }, [run, pick, seed, difficulty, task, target, assist, sim?.policies]);

  const placeName: string | undefined = world3d?.place?.name;
  const palette = places.find((p) => p.name === placeName)?.palette ?? info?.palette ?? "home";
  const showScene = is3d && world3d && !gallery;
  const outcome: string | null = sim?.outcome ?? null;
  const contact = useMemo(() => {
    if (!sim?.robot?.collided || !sim?.collisions?.length) return null;
    const [x, y] = sim.collisions[sim.collisions.length - 1];
    return { x, y, blind: !!blind && blind !== "seen" };
  }, [sim?.robot?.collided, sim?.collisions, blind]);
  const depth: DepthSnap | null = sim?.depth ?? null;
  const onPick = useCallback((x: number, y: number) => {
    const mode = pickMode;
    if (!mode) return;
    run(async () => {
      if (mode === "start") await api.sim.start(x, y); else await api.sim.goal(x, y);
      setPickMode(null);
    });
  }, [pickMode, run]);
  const safety = [
    { key: "shield", label: "Safety shield", desc: "Blocks moves into obstacles; tracks people and dodges them (improved mode).",
      on: !!sim?.shield && sim?.shield_mode === "improved", set: async (v: boolean) => { await api.sim.shield(v); if (v) await api.sim.shieldMode("improved"); } },
    { key: "route", label: "Route guide", desc: "Plans around gaps too narrow for the robot.", on: !!sim?.route_guide?.enabled, set: (v: boolean) => api.sim.routeGuide(v) },
    { key: "bumper", label: "Bumper", desc: "A slow touch stops the robot and backs it off.", on: !!sim?.bumper?.enabled, set: (v: boolean) => api.sim.bumper(v) },
    { key: "camera", label: "Camera assist", desc: "Depth camera covers the LiDAR's blind spots.", on: !!sim?.camera_assist, set: (v: boolean) => api.sim.cameraAssist(v) },
    { key: "recovery", label: "Recovery", desc: "Escapes when stuck (AI + recovery policy).", on: sim?.policy === "dqn_recovery", set: (v: boolean) => api.sim.policy(v ? "dqn_recovery" : "dqn") },
  ];

  return (
    <div className="flex h-full min-h-0 flex-col gap-3 p-4">
      <section className="panel flex flex-wrap items-center gap-3 px-4 py-3">
        <Box className="h-5 w-5 text-violet" />
        <div className="min-w-0 flex-1">
          <h1 className="text-[15px] font-semibold tracking-tight text-ink">3D Worlds</h1>
          <p className="text-[12px] text-ink-3">Real places with real heights. The LiDAR only sees what crosses its scan plane, so table tops, pallets and glass can surprise it.</p>
        </div>
        {showScene && <Button size="sm" icon={<MapIcon className="h-3.5 w-3.5" />} onClick={() => setGallery(true)}>Change place</Button>}
      </section>

      {!showScene || gallery ? (
        <div className="grid min-h-0 flex-1 gap-3 overflow-auto lg:grid-cols-[1fr_300px]">
          <div className="grid content-start gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {places.map((p) => (
              <button key={p.name} onClick={() => setPick(p.name)}
                className={`panel group overflow-hidden text-left transition-all hover:-translate-y-0.5 ${pick === p.name ? "ring-2 ring-violet" : ""}`}>
                <div className="relative h-36 bg-surface-2">
                  {previews[p.name] ? <PlaceThumb world={previews[p.name]} palette={p.palette} /> : <div className="grid h-full place-items-center text-[11px] text-ink-3">building…</div>}
                </div>
                <div className="px-3 py-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[13px] font-semibold text-ink">{p.title}</span>
                    <span className="mono text-[11px] text-ink-3">{p.size[0]}×{p.size[1]} m</span>
                  </div>
                  <p className="mt-1 text-[11.5px] leading-snug text-ink-3">{BLURB[p.name]}</p>
                </div>
              </button>
            ))}
          </div>
          <Panel title={info ? info.title : "Pick a place"} eyebrow="Set up the run" className="h-fit">
            <div className="space-y-3 text-[12px]">
              <div>
                <div className="mb-1.5 text-ink-2">Difficulty</div>
                <Segmented value={difficulty} onChange={setDifficulty} options={[{ value: "easy", label: "Easy" }, { value: "normal", label: "Normal" }, { value: "hard", label: "Hard" }]} />
                <p className="mt-1 text-[11px] text-ink-3">{difficulty === "easy" ? "Less clutter, no people, no glass." : difficulty === "normal" ? "Clutter, 2 people (they give way), glass." : "More clutter, 5 people (2 distracted, they don't give way), glass, narrow doors."}</p>
              </div>
              <div className="flex items-end gap-2">
                <div className="flex-1">
                  <div className="mb-1.5 text-ink-2">Layout seed</div>
                  <NumberInput value={seed} integer min={0} max={999999} onChange={(v, ok) => ok && v !== null && setSeed(v)} />
                </div>
                <Button size="sm" icon={<Shuffle className="h-3.5 w-3.5" />} onClick={() => setSeed(Math.floor(Math.random() * 100000))}>New</Button>
              </div>
              <div>
                <div className="mb-1.5 text-ink-2">Task</div>
                <Segmented value={task} onChange={setTask} options={[{ value: "point", label: "Go to a point" }, { value: "object", label: "Go to an object" }]} />
                {task === "object" && info && (
                  <div className="mt-2"><Select value={target} onChange={setTarget} options={info.targets.map((t) => ({ value: t, label: PRETTY(t) }))} /></div>
                )}
              </div>
              <Switch checked={assist} onChange={setAssist} label="Camera assist" description="A depth camera adds what the LiDAR misses to the safety shield. The AI's input is unchanged." />
              <Button variant="primary" className="w-full" loading={busy} icon={<Play className="h-3.5 w-3.5" />} onClick={start} disabled={!info}>Start</Button>
              <p className="text-[11px] text-ink-3">Runs the trained AI with everything on: safety shield (people tracking), route guide, bumper and recovery.</p>
            </div>
          </Panel>
        </div>
      ) : (
        <div className="grid min-h-0 flex-1 gap-3 lg:grid-cols-[1fr_300px]">
          <section className="panel relative min-h-[420px] overflow-hidden">
            <Suspense fallback={<div className="grid h-full place-items-center text-ink-3">Loading 3D…</div>}>
              <WorldScene3D world={world3d!.world} palette={palette} dark={dark} movers={sim?.world?.movers} robot={sim?.robot}
                robotRadius={sim?.world?.robot_radius} scan={sim?.sensor} trail={sim?.trail} goal={sim?.world?.goal} goalRadius={sim?.world?.goal_radius}
                contact={contact} camera={camera} showPlane={plane} intro pickMode={pickMode} onPick={onPick}
                active={sim?.status === "running" && !outcome} />
            </Suspense>
            <div className="absolute left-3 top-3 flex flex-wrap items-center gap-2">
              <Segmented size="sm" value={camera} onChange={setCamera} options={[
                { value: "orbit", label: <><Orbit className="h-3 w-3" />Orbit</> },
                { value: "top", label: <><MapIcon className="h-3 w-3" />Floor plan</> },
                { value: "follow", label: <><Video className="h-3 w-3" />Follow</> },
              ]} />
              <Button size="sm" active={plane} icon={<ScanLine className="h-3.5 w-3.5" />} onClick={() => setPlane((v) => !v)}>Scan plane</Button>
            </div>
            <div className="absolute right-3 top-3 flex items-center gap-2">
              {outcome ? <Badge tone={OUTCOME[outcome]?.tone ?? "muted"}>{OUTCOME[outcome]?.text ?? outcome}</Badge>
                : sim?.status === "running" ? <Badge tone="info" pulse>driving</Badge> : <Badge>ready</Badge>}
            </div>
            {flash && (
              <div className="pointer-events-none absolute inset-x-0 top-14 flex justify-center">
                <div className="rounded-xl bg-bad px-4 py-2 text-[14px] font-bold tracking-wide text-white shadow-lg">{flash}</div>
              </div>
            )}
            {pickMode && (
              <div className="pointer-events-none absolute inset-x-0 top-14 flex justify-center">
                <div className="rounded-lg bg-surface/90 px-3 py-1.5 text-[12px] text-ink shadow">Click the floor to place the {pickMode}. Esc or click the button again to cancel.</div>
              </div>
            )}
            <div className="absolute bottom-3 left-3 flex flex-wrap gap-2">
              <Button size="sm" variant="primary" icon={<RotateCcw className="h-3.5 w-3.5" />} onClick={() => run(async () => { setPickMode(null); await api.sim.control("reset"); await api.sim.control("start"); })}>{outcome || sim?.status !== "running" ? "Run" : "Run again"}</Button>
              <Button size="sm" active={pickMode === "start"} icon={<MapPin className="h-3.5 w-3.5" />} onClick={() => { if (pickMode !== "start") api.sim.control("pause"); setPickMode((m) => (m === "start" ? null : "start")); }}>Set start</Button>
              <Button size="sm" active={pickMode === "goal"} icon={<Flag className="h-3.5 w-3.5" />} onClick={() => { if (pickMode !== "goal") api.sim.control("pause"); setPickMode((m) => (m === "goal" ? null : "goal")); }}>Set goal</Button>
            </div>
          </section>
          <div className="flex min-h-0 flex-col gap-3 overflow-auto">
            <Panel dense title={world3d?.place ? `${places.find((p) => p.name === placeName)?.title ?? PRETTY(placeName ?? "")} · ${world3d.place.difficulty}` : "Place"} eyebrow="Run">
              <div className="grid grid-cols-3 gap-2 text-[12px]">
                <div><div className="text-ink-3">Steps</div><div className="mono text-ink">{sim?.telemetry?.steps ?? 0}<span className="text-ink-3">/{sim?.telemetry?.max_steps ?? "—"}</span></div></div>
                <div><div className="text-ink-3">To goal</div><div className="mono text-ink">{sim?.telemetry ? `${sim.telemetry.distance_to_goal.toFixed(1)} m` : "—"}</div></div>
                <div><div className="text-ink-3">Camera</div><div className="text-ink">{sim?.camera_assist ? "assist on" : "off"}</div></div>
              </div>
              {world3d?.world.target && <p className="mt-2 text-[11.5px] text-ink-3">Target: <span className="text-ink">{PRETTY(world3d.world.target.label)}</span></p>}
              {outcome === "collision" && (
                <p className="mt-2 text-[11.5px]">{blind && blind !== "seen" ? <span className="text-bad">{BLIND_TEXT[blind]}</span> : <span className="text-ink-2">Hit something the LiDAR could see.</span>}</p>
              )}
            </Panel>
            <Panel dense title="Safety" eyebrow={<span className="inline-flex items-center gap-1"><Shield className="h-3 w-3" />{safety.filter((x) => x.on).length}/{safety.length} on</span>}>
              <div className="space-y-2">
                {safety.map((x) => <Switch key={x.key} checked={x.on} onChange={(v) => run(async () => { await x.set(v); })} label={x.label} description={x.desc} />)}
              </div>
            </Panel>
            <Panel dense title="LiDAR scan" eyebrow={<span className="inline-flex items-center gap-1"><ScanLine className="h-3 w-3" />at {Math.round((world3d?.world.lidar_height ?? 0.18) * 100)} cm</span>}>
              <div className="h-40"><LidarMini scan={sim?.sensor} /></div>
            </Panel>
            <Panel dense title="Depth camera" eyebrow={<span className="inline-flex items-center gap-1"><Camera className="h-3 w-3" />near = bright</span>}>
              <div className="aspect-[4/3]"><DepthImage snap={depth} mode="depth" palette={palette} /></div>
            </Panel>
            <Panel dense title="What the camera sees" eyebrow="labels">
              <div className="aspect-[4/3]"><DepthImage snap={depth} mode="labels" palette={palette} /></div>
            </Panel>
          </div>
        </div>
      )}
    </div>
  );
}

export default Worlds;
