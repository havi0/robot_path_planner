/**
 * 3D view of a real-life place: dressed furniture at real heights, people, the robot and its
 * LiDAR scan plane, goal / target object, trail and contact markers. Soft shadows on capable
 * machines, none on low-power ones (lib/perf.ts). Pure view: never talks to the backend.
 */
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GL_QUALITY, LOW_POWER } from "../../lib/perf";
import { Floors, Furniture, OuterWalls, People, RoomNames, toScene, type Frame, type World3D } from "./furniture";
import { PALETTES, type Palette } from "./palettes";

export type WorldCamera = "orbit" | "top" | "follow";

export interface WorldScene3DProps {
  world: World3D;
  palette: string;
  dark: boolean;
  movers?: number[][];
  robot?: { x: number; y: number; theta: number; collided?: boolean } | null;
  robotRadius?: number;
  scan?: { ranges: (number | null)[]; angles: number[]; max_range: number } | null;
  trail?: number[][];
  goal?: number[];
  goalRadius?: number;
  contact?: { x: number; y: number; blind: boolean } | null;
  camera?: WorldCamera;
  showPlane?: boolean;
  intro?: boolean;            // slow fly-over when the place loads
  interactive?: boolean;      // false = static thumbnail (no controls)
  active?: boolean;           // robot driving: redraw every frame; otherwise only on change (+ slow tick)
  pickMode?: "start" | "goal" | null;   // click the floor to place the start or the goal
  onPick?: (x: number, y: number) => void;
  className?: string;
}

/** Invisible floor that turns a click into world (x, y); a ring follows the pointer while picking. */
function FloorPicker({ f, mode, onPick, radius }: { f: Frame; mode: "start" | "goal"; onPick: (x: number, y: number) => void; radius: number }) {
  const [hover, setHover] = useState<THREE.Vector3 | null>(null);
  const color = mode === "goal" ? "#2fd17a" : "#7c6cff";
  useEffect(() => { document.body.style.cursor = "crosshair"; return () => { document.body.style.cursor = ""; }; }, []);
  return (
    <>
      <mesh rotation-x={-Math.PI / 2} position-y={0.004}
        onPointerMove={(e) => setHover(e.point.clone())} onPointerOut={() => setHover(null)}
        onClick={(e) => { if (e.delta > 4) return; e.stopPropagation(); onPick(e.point.x + f.W / 2, -e.point.z + f.H / 2); }}>
        <planeGeometry args={[f.W, f.H]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>
      {hover && (
        <mesh position={[hover.x, 0.02, hover.z]} rotation-x={-Math.PI / 2}>
          <ringGeometry args={[radius * 0.8, radius * 1.15, 40]} />
          <meshBasicMaterial color={color} transparent opacity={0.9} />
        </mesh>
      )}
    </>
  );
}

function Lights({ f, dark, shadows }: { f: Frame; dark: boolean; shadows: boolean }) {
  const key = useRef<THREE.DirectionalLight>(null);
  useEffect(() => {
    const l = key.current;
    if (!l) return;
    const s = Math.max(f.W, f.H) * 0.7;
    Object.assign(l.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 0.5, far: 60 });
    l.shadow.camera.updateProjectionMatrix();
    l.shadow.mapSize.set(2048, 2048);
    l.shadow.bias = -0.0005;
    l.shadow.normalBias = 0.02;
    l.shadow.radius = 5;
  }, [f]);
  const m = Math.max(f.W, f.H);
  return (
    <>
      <hemisphereLight args={[dark ? "#9fb2d8" : "#e4eeff", dark ? "#2a2520" : "#b9ab98", dark ? 0.55 : 0.85]} />
      <ambientLight intensity={dark ? 0.12 : 0.2} />
      <directionalLight ref={key} position={[-m * 0.45, m * 0.9, m * 0.55]} intensity={dark ? 1.7 : 2.2} color="#fff0d9" castShadow={shadows} />
      <directionalLight position={[m * 0.6, m * 0.5, -m * 0.4]} intensity={dark ? 0.35 : 0.45} color="#cfe0ff" />
    </>
  );
}

function presets(f: Frame) {
  const m = Math.max(f.W, f.H);
  return {
    orbit: { pos: new THREE.Vector3(-f.W * 0.18, m * 0.78, f.H * 0.95), target: new THREE.Vector3(0, 0, 0) },
    top: { pos: new THREE.Vector3(0, m * 1.25, 0.001), target: new THREE.Vector3(0, 0, 0) },
  };
}

function Rig({ f, mode, robotPos, intro, interactive }: { f: Frame; mode: WorldCamera; robotPos: React.MutableRefObject<THREE.Vector3>; intro: boolean; interactive: boolean }) {
  const { camera, gl, invalidate } = useThree();
  const controls = useMemo(() => {
    if (!interactive) return null;
    const c = new OrbitControls(camera, gl.domElement);
    c.enableDamping = true; c.dampingFactor = 0.08;
    c.maxPolarAngle = Math.PI * 0.46; c.minDistance = 1.5; c.maxDistance = 60;
    c.screenSpacePanning = true;
    return c;
  }, [camera, gl, interactive]);
  useEffect(() => () => controls?.dispose(), [controls]);
  useEffect(() => {
    if (!controls) return;
    const on = () => invalidate();
    controls.addEventListener("change", on);
    return () => controls.removeEventListener("change", on);
  }, [controls, invalidate]);
  const moving = useRef(true);
  const t0 = useRef<number | null>(intro ? null : -1);
  useEffect(() => { moving.current = true; invalidate(); }, [mode, f, invalidate]);
  useEffect(() => { t0.current = intro ? null : -1; moving.current = true; invalidate(); }, [f, intro, invalidate]);
  useFrame(({ clock }, dt) => {
    const P = presets(f);
    const m = Math.max(f.W, f.H);
    if (t0.current === null) t0.current = clock.elapsedTime;
    const age = t0.current < 0 ? 99 : clock.elapsedTime - t0.current;
    if (age < 4.0) {                                           // intro fly-over: a slow descending half-orbit
      const u = age / 4.0, e = 1 - Math.pow(1 - u, 3);
      const az = Math.PI * 0.9 * (1 - e) - 0.19, el = 1.15 - 0.45 * e, d = m * (1.7 - 0.45 * e);
      camera.position.set(d * Math.cos(el) * Math.sin(az), d * Math.sin(el), d * Math.cos(el) * Math.cos(az));
      camera.lookAt(0, 0, 0);
      if (controls) controls.target.set(0, 0, 0);
      moving.current = true;
      invalidate();
      return;
    }
    const k = 1 - Math.exp(-Math.max(dt, 1 / 60) * 5);
    if (mode === "follow") {
      const p = robotPos.current;
      const off = new THREE.Vector3(-1.6, 3.2, 1.6);
      controls?.target.lerp(p, k);
      const want = p.clone().add(off);
      if (camera.position.distanceTo(want) > 0.005) invalidate();
      camera.position.lerp(want, k);
    } else if (moving.current) {
      const pr = P[mode];
      camera.position.lerp(pr.pos, k);
      if (controls) controls.target.lerp(pr.target, k); else camera.lookAt(pr.target);
      invalidate();
      if (camera.position.distanceTo(pr.pos) < 0.05) {          // land exactly (top view: no leftover tilt/rotation)
        camera.position.copy(pr.pos);
        if (controls) controls.target.copy(pr.target);
        moving.current = false;
      }
    }
    if (controls?.update()) invalidate();          // damping still settling
  });
  return null;
}

function Robot({ f, pose, radius, scan, lidarH, showPlane, poseRef }: {
  f: Frame; pose: { x: number; y: number; theta: number; collided?: boolean }; radius: number;
  scan?: WorldScene3DProps["scan"]; lidarH: number; showPlane: boolean; poseRef: React.MutableRefObject<THREE.Vector3>;
}) {
  const g = useRef<THREE.Group>(null);
  const puck = useRef<THREE.Mesh>(null);
  const target = useMemo(() => toScene(f, pose.x, pose.y), [f, pose.x, pose.y]);
  const first = useRef(true);
  useFrame(({ invalidate }, dt) => {
    const o = g.current;
    if (!o) return;
    if (first.current) { o.position.copy(target); o.rotation.y = pose.theta; first.current = false; }
    if (o.position.distanceToSquared(target) > 1e-6 || Math.abs(Math.atan2(Math.sin(pose.theta - o.rotation.y), Math.cos(pose.theta - o.rotation.y))) > 1e-3) invalidate();
    const k = 1 - Math.exp(-dt * 12);
    o.position.lerp(target, k);
    let d = pose.theta - o.rotation.y;
    d = Math.atan2(Math.sin(d), Math.cos(d));
    o.rotation.y += d * k;
    poseRef.current.copy(o.position);
    if (puck.current) puck.current.rotation.y += dt * 9;
  });
  const beams = useMemo(() => {
    if (!scan) return null;
    const pos: number[] = [], hits: number[] = [];
    scan.angles.forEach((a, i) => {
      const r = scan.ranges[i] ?? scan.max_range;
      const x = Math.cos(a) * r, z = -Math.sin(a) * r;
      pos.push(0, lidarH, 0, x, lidarH, z);
      if (scan.ranges[i] !== null && r < scan.max_range - 1e-3) hits.push(x, lidarH, z);
    });
    const lg = new THREE.BufferGeometry(); lg.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    const hg = new THREE.BufferGeometry(); hg.setAttribute("position", new THREE.Float32BufferAttribute(hits, 3));
    return { lg, hg };
  }, [scan, lidarH]);
  useEffect(() => () => { beams?.lg.dispose(); beams?.hg.dispose(); }, [beams]);
  const bad = !!pose.collided;
  const bodyTop = Math.max(0.12, lidarH - 0.03);
  return (
    <group ref={g}>
      <mesh position-y={bodyTop / 2} castShadow>
        <cylinderGeometry args={[radius, radius, bodyTop, 40]} />
        <meshStandardMaterial color={bad ? "#e5534b" : "#f4f5f8"} roughness={0.35} metalness={0.1} />
      </mesh>
      <mesh position-y={bodyTop * 0.45}>
        <torusGeometry args={[radius * 1.005, 0.008, 8, 64]} />
        <meshStandardMaterial color="#8b7cf6" emissive="#8b7cf6" emissiveIntensity={1.4} />
      </mesh>
      {/* heading notch */}
      <mesh position={[radius * 0.68, bodyTop + 0.004, 0]} rotation-x={-Math.PI / 2}>
        <circleGeometry args={[0.025, 20]} />
        <meshBasicMaterial color="#8b7cf6" />
      </mesh>
      <mesh ref={puck} position-y={lidarH}>
        <cylinderGeometry args={[0.04, 0.045, 0.035, 24]} />
        <meshStandardMaterial color="#20232b" roughness={0.4} metalness={0.5} />
      </mesh>
      {showPlane && scan && (
        <mesh position-y={lidarH} rotation-x={-Math.PI / 2}>
          <circleGeometry args={[scan.max_range, 72]} />
          <meshBasicMaterial color="#8b7cf6" transparent opacity={0.07} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
      )}
      {beams && (
        <>
          <lineSegments geometry={beams.lg}>
            <lineBasicMaterial color="#a99bff" transparent opacity={0.35} depthWrite={false} />
          </lineSegments>
          <points geometry={beams.hg}>
            <pointsMaterial color="#ff8a5b" size={0.07} sizeAttenuation transparent opacity={0.95} depthWrite={false} />
          </points>
        </>
      )}
    </group>
  );
}

function Goal({ f, x, y, r }: { f: Frame; x: number; y: number; r: number }) {
  const ring = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    const t = (clock.elapsedTime * 0.6) % 1;
    if (ring.current) { ring.current.scale.setScalar(1 + t * 0.8); (ring.current.material as THREE.MeshBasicMaterial).opacity = 0.6 * (1 - t); }
  });
  return (
    <group position={toScene(f, x, y)}>
      <mesh rotation-x={-Math.PI / 2} position-y={0.006}>
        <circleGeometry args={[r, 48]} />
        <meshBasicMaterial color="#3fb950" transparent opacity={0.18} depthWrite={false} />
      </mesh>
      <mesh ref={ring} rotation-x={-Math.PI / 2} position-y={0.01}>
        <ringGeometry args={[r * 0.94, r, 64]} />
        <meshBasicMaterial color="#3fb950" transparent opacity={0.6} depthWrite={false} />
      </mesh>
      <mesh position-y={0.9}>
        <cylinderGeometry args={[0.012, 0.012, 1.8, 8]} />
        <meshBasicMaterial color="#3fb950" transparent opacity={0.5} />
      </mesh>
      <mesh position-y={1.8}>
        <sphereGeometry args={[0.06, 16, 12]} />
        <meshStandardMaterial color="#3fb950" emissive="#3fb950" emissiveIntensity={1.5} />
      </mesh>
    </group>
  );
}

function TargetOutline({ f, world }: { f: Frame; world: World3D }) {
  const t = world.target;
  const geo = useMemo(() => {
    if (!t) return null;
    const b = world.boxes[t.box];
    return { edges: new THREE.EdgesGeometry(new THREE.BoxGeometry(b[3] - b[0] + 0.06, b[5] - b[2] + 0.06, b[4] - b[1] + 0.06)), pos: toScene(f, (b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2) };
  }, [t, world.boxes, f]);
  const mat = useRef<THREE.LineBasicMaterial>(null);
  useFrame(({ clock }) => { if (mat.current) mat.current.opacity = 0.55 + 0.45 * Math.sin(clock.elapsedTime * 3); });
  useEffect(() => () => geo?.edges.dispose(), [geo]);
  if (!geo) return null;
  return (
    <lineSegments geometry={geo.edges} position={geo.pos}>
      <lineBasicMaterial ref={mat} color="#3fb950" transparent />
    </lineSegments>
  );
}

function Trail({ f, points }: { f: Frame; points: number[][] }) {
  const geo = useMemo(() => {
    if (points.length < 2) return null;
    const g = new THREE.BufferGeometry().setFromPoints(points.map(([x, y]) => toScene(f, x, y, 0.02)));
    return g;
  }, [points, f]);
  useEffect(() => () => geo?.dispose(), [geo]);
  if (!geo) return null;
  return (
    <line>
      <primitive object={geo} attach="geometry" />
      <lineBasicMaterial color="#8b7cf6" transparent opacity={0.85} />
    </line>
  );
}

function Contact({ f, c }: { f: Frame; c: { x: number; y: number; blind: boolean } }) {
  const m = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => { if (m.current) m.current.scale.setScalar(1 + 0.35 * Math.sin(clock.elapsedTime * 8)); });
  return (
    <mesh ref={m} position={toScene(f, c.x, c.y, 0.25)}>
      <sphereGeometry args={[0.09, 20, 14]} />
      <meshStandardMaterial color={c.blind ? "#ff4d6d" : "#f0a33c"} emissive={c.blind ? "#ff4d6d" : "#f0a33c"} emissiveIntensity={2} transparent opacity={0.85} />
    </mesh>
  );
}

/** On-demand rendering: every frame while the robot drives; otherwise a slow 12 fps tick keeps the
 * pulsing goal / contact markers alive. Camera moves, smoothing and prop changes request frames themselves. */
function FramePacer({ active }: { active: boolean }) {
  const { invalidate } = useThree();
  useFrame(() => { if (active) invalidate(); });
  useEffect(() => {
    invalidate();
    if (active) return;
    const id = window.setInterval(() => invalidate(), 83);
    return () => window.clearInterval(id);
  }, [active, invalidate]);
  return null;
}

function Scene(p: WorldScene3DProps & { pal: Palette; shadows: boolean }) {
  const f = useMemo<Frame>(() => ({ W: p.world.width, H: p.world.height }), [p.world.width, p.world.height]);
  const robotPos = useRef(new THREE.Vector3());
  const { scene } = useThree();
  const bg = p.dark ? "#0d1016" : "#eef1f5";
  useEffect(() => {
    scene.background = new THREE.Color(bg);
    scene.fog = new THREE.Fog(bg, Math.max(f.W, f.H) * 1.6, Math.max(f.W, f.H) * 4);
  }, [scene, bg, f]);
  return (
    <>
      {p.interactive !== false && <FramePacer active={!!p.active} />}
      <Lights f={f} dark={p.dark} shadows={p.shadows} />
      <mesh rotation-x={-Math.PI / 2} position-y={-0.01} receiveShadow={p.shadows}>
        <planeGeometry args={[f.W * 4, f.H * 4]} />
        <meshStandardMaterial color={p.dark ? "#151922" : "#dfe3ea"} roughness={1} />
      </mesh>
      <Floors world={p.world} f={f} shadows={p.shadows} />
      <OuterWalls f={f} palette={p.pal} shadows={p.shadows} />
      <Furniture world={p.world} palette={p.pal} f={f} shadows={p.shadows} />
      <RoomNames world={p.world} f={f} dark={p.dark} visible={p.camera === "top" || p.interactive === false} />
      <People f={f} movers={p.movers ?? []} radius={p.world.mover_radius ?? 0.25} palette={p.pal} animate={p.interactive !== false} />
      {p.goal && <Goal f={f} x={p.goal[0]} y={p.goal[1]} r={p.goalRadius ?? 0.3} />}
      <TargetOutline f={f} world={p.world} />
      {p.trail && <Trail f={f} points={p.trail} />}
      {p.contact && <Contact f={f} c={p.contact} />}
      {p.robot && (
        <Robot f={f} pose={p.robot} radius={p.robotRadius ?? 0.15} scan={p.scan} lidarH={p.world.lidar_height ?? 0.18}
          showPlane={p.showPlane !== false} poseRef={robotPos} />
      )}
      {p.pickMode && p.onPick && <FloorPicker f={f} mode={p.pickMode} onPick={p.onPick} radius={p.pickMode === "goal" ? p.goalRadius ?? 0.3 : p.robotRadius ?? 0.15} />}
      <Rig f={f} mode={p.camera ?? "orbit"} robotPos={robotPos} intro={!!p.intro} interactive={p.interactive !== false} />
    </>
  );
}

export default function WorldScene3D(props: WorldScene3DProps) {
  const wrap = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(true);
  useEffect(() => {
    const el = wrap.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting), { threshold: 0.01 });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  const pal = PALETTES[props.palette] ?? PALETTES.home;
  const shadows = !LOW_POWER && props.interactive !== false;
  const m = Math.max(props.world.width, props.world.height);
  return (
    <div ref={wrap} className={props.className} style={{ position: "absolute", inset: 0 }}>
      <Canvas
        shadows={shadows ? GL_QUALITY.shadows : false}
        dpr={GL_QUALITY.dpr}
        frameloop={!visible ? "never" : props.interactive === false ? "always" : "demand"}
        gl={{ antialias: GL_QUALITY.antialias, powerPreference: "high-performance", preserveDrawingBuffer: props.interactive === false }}
        camera={{ fov: 38, near: 0.05, far: 200, position: [0, m * 1.2, m * 1.2] }}
        onCreated={({ gl }) => { gl.toneMapping = THREE.ACESFilmicToneMapping; gl.toneMappingExposure = props.dark ? 1.05 : 1.0; }}
        aria-label="3D view of the place"
      >
        <Scene {...props} pal={pal} shadows={shadows} />
      </Canvas>
    </div>
  );
}
