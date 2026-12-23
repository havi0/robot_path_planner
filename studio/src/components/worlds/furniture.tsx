/**
 * Dresses the simulator's boxes for the 3D Worlds page: instanced meshes per shape (rounded
 * boxes, cylinders, cushions, plants, glass), floors per room with procedural textures, low
 * cut-away walls with a coloured top edge, room names, and people. Visual only.
 */
import { useFrame } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { FLOORS, LABEL_STYLE, WALL_VIEW_HEIGHT, type Palette, type Role, type Shape } from "./palettes";

export interface World3D {
  width: number; height: number;
  boxes: number[][]; materials: string[]; labels: string[];
  rooms?: { name: string; rect: number[]; floor: string }[];
  start: number[]; goal: number[];
  lidar_height?: number; body_height?: number;
  target?: { label: string; box: number; rect: number[] } | null;
  mover_radius?: number;
}

export type Frame = { W: number; H: number };
export const toScene = (f: Frame, x: number, y: number, h = 0) => new THREE.Vector3(x - f.W / 2, h, -(y - f.H / 2));

function hash(n: number) {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return s - Math.floor(s);
}

const GEOS: Record<Exclude<Shape, "glass">, () => THREE.BufferGeometry> = {
  box: () => new THREE.BoxGeometry(1, 1, 1),
  round: () => new RoundedBoxGeometry(1, 1, 1, 3, 0.08),
  cushion: () => new RoundedBoxGeometry(1, 1, 1, 4, 0.22),
  cyl: () => new THREE.CylinderGeometry(0.5, 0.5, 1, 20),
  plant: () => new THREE.IcosahedronGeometry(0.5, 1),
};

const isWall = (label: string) => label === "wall" || label === "glass_wall";

/** Box rows grouped by draw shape, with per-instance colour and matrix. */
function useInstances(world: World3D, palette: Palette, f: Frame) {
  return useMemo(() => {
    const groups: Partial<Record<Shape, { m: THREE.Matrix4[]; c: THREE.Color[] }>> = {};
    const tops: THREE.Matrix4[] = [];
    const glassEdges: THREE.Matrix4[] = [];
    const tmp = new THREE.Object3D();
    world.boxes.forEach((b, i) => {
      const label = world.labels[i];
      const style = LABEL_STYLE[label] ?? { shape: "round" as Shape, role: "plastic" as Role };
      const glass = world.materials[i] === "glass";
      const shape: Shape = glass ? "glass" : style.shape;
      let [x0, y0, z0, x1, y1, z1] = b;
      if (isWall(label)) z1 = Math.min(z1, WALL_VIEW_HEIGHT);
      const w = x1 - x0, d = y1 - y0, h = z1 - z0;
      tmp.position.copy(toScene(f, (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2));
      tmp.scale.set(w, h, d);
      tmp.rotation.set(0, 0, 0);
      tmp.updateMatrix();
      const g = (groups[shape] ??= { m: [], c: [] });
      g.m.push(tmp.matrix.clone());
      let col = palette.roles[style.role];
      if (style.role === "goods") col = palette.goods[Math.floor(hash(i * 3.7) * palette.goods.length)];
      const c = new THREE.Color(col);
      if (style.role !== "glass") c.offsetHSL(0, 0, (hash(i * 1.3) - 0.5) * 0.06);   // gentle variety
      g.c.push(c);
      if (isWall(label) && !glass) {
        tmp.position.copy(toScene(f, (x0 + x1) / 2, (y0 + y1) / 2, z1 + 0.012));
        tmp.scale.set(w + 0.01, 0.024, d + 0.01);
        tmp.updateMatrix();
        tops.push(tmp.matrix.clone());
      }
      if (glass) {                                  // bright frame strips at the top and bottom of a pane
        for (const zz of [z0 + 0.015, z1 - 0.015]) {
          tmp.position.copy(toScene(f, (x0 + x1) / 2, (y0 + y1) / 2, zz));
          tmp.scale.set(w + 0.012, 0.03, d + 0.012);
          tmp.updateMatrix();
          glassEdges.push(tmp.matrix.clone());
        }
      }
    });
    return { groups, tops, glassEdges };
  }, [world, palette, f]);
}

function Instanced({ geometry, material, matrices, colors, shadows }: {
  geometry: THREE.BufferGeometry; material: THREE.Material; matrices: THREE.Matrix4[]; colors?: THREE.Color[]; shadows: boolean;
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    matrices.forEach((m, i) => mesh.setMatrixAt(i, m));
    colors?.forEach((c, i) => mesh.setColorAt(i, c));
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
  }, [matrices, colors]);
  if (!matrices.length) return null;
  return <instancedMesh key={matrices.length} ref={ref} args={[geometry, material, matrices.length]} castShadow={shadows} receiveShadow={shadows} />;
}

export function Furniture({ world, palette, f, shadows }: { world: World3D; palette: Palette; f: Frame; shadows: boolean }) {
  const { groups, tops, glassEdges } = useInstances(world, palette, f);
  const geos = useMemo(() => Object.fromEntries(Object.entries(GEOS).map(([k, g]) => [k, g()])) as Record<string, THREE.BufferGeometry>, []);
  const mats = useMemo(() => ({
    solid: new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.72, metalness: 0.05 }),
    plant: new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.9, flatShading: true }),
    glass: new THREE.MeshPhysicalMaterial({ color: palette.roles.glass, roughness: 0.05, metalness: 0, transparent: true, opacity: 0.22, depthWrite: false, side: THREE.DoubleSide }),
    glassEdge: new THREE.MeshStandardMaterial({ color: "#e8f6ff", emissive: "#bfe6ff", emissiveIntensity: 0.9 }),
    top: new THREE.MeshStandardMaterial({ color: palette.roles.wallTop, roughness: 0.5 }),
  }), [palette]);
  const unitBox = useMemo(() => new THREE.BoxGeometry(1, 1, 1), []);
  useEffect(() => () => { Object.values(geos).forEach((g) => g.dispose()); unitBox.dispose(); }, [geos, unitBox]);
  useEffect(() => () => Object.values(mats).forEach((m) => m.dispose()), [mats]);
  return (
    <group>
      {(["box", "round", "cushion", "cyl"] as const).map((s) => groups[s] && (
        <Instanced key={s} geometry={geos[s]} material={mats.solid} matrices={groups[s]!.m} colors={groups[s]!.c} shadows={shadows} />
      ))}
      {groups.plant && <Instanced geometry={geos.plant} material={mats.plant} matrices={groups.plant.m} colors={groups.plant.c} shadows={shadows} />}
      {groups.glass && <Instanced geometry={unitBox} material={mats.glass} matrices={groups.glass.m} shadows={false} />}
      <Instanced geometry={unitBox} material={mats.glassEdge} matrices={glassEdges} shadows={false} />
      <Instanced geometry={unitBox} material={mats.top} matrices={tops} shadows={false} />
    </group>
  );
}

// ------------------------------------------------------------------ floors
const texCache = new Map<string, HTMLCanvasElement>();
function floorCanvas(kind: string, color: string, line: string) {
  const key = `${kind}|${color}`;
  const hit = texCache.get(key);
  if (hit) return hit;
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d")!;
  g.fillStyle = color; g.fillRect(0, 0, 256, 256);
  g.strokeStyle = line; g.fillStyle = line;
  if (kind === "tile") {
    g.lineWidth = 3;
    for (let i = 0; i <= 256; i += 128) { g.beginPath(); g.moveTo(i, 0); g.lineTo(i, 256); g.moveTo(0, i); g.lineTo(256, i); g.stroke(); }
  } else if (kind === "planks") {
    g.lineWidth = 2;
    for (let y = 0; y < 256; y += 32) {
      g.beginPath(); g.moveTo(0, y); g.lineTo(256, y); g.stroke();
      const off = (y / 32) % 2 ? 64 : 160;
      g.beginPath(); g.moveTo(off, y); g.lineTo(off, y + 32); g.stroke();
      g.globalAlpha = 0.08;
      g.fillRect(0, y + 4, 256, 6);
      g.globalAlpha = 1;
    }
  } else if (kind === "carpet" || kind === "concrete") {
    const n = kind === "carpet" ? 5000 : 1800;
    for (let i = 0; i < n; i++) {
      g.globalAlpha = kind === "carpet" ? 0.12 : 0.18;
      g.fillRect(hash(i * 1.7) * 256, hash(i * 2.9) * 256, kind === "carpet" ? 1.5 : 2, kind === "carpet" ? 1.5 : 2);
    }
    g.globalAlpha = 1;
    if (kind === "concrete") { g.lineWidth = 1.5; g.globalAlpha = 0.35; g.strokeRect(0, 0, 256, 256); g.globalAlpha = 1; }
  }
  texCache.set(key, c);
  return c;
}

export function Floors({ world, f, shadows }: { world: World3D; f: Frame; shadows: boolean }) {
  const items = useMemo(() => (world.rooms ?? []).map((r) => {
    const st = FLOORS[r.floor] ?? FLOORS.linoleum;
    const [x0, y0, x1, y1] = r.rect;
    const tex = new THREE.CanvasTexture(floorCanvas(st.kind, st.color, st.line));
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    const scale = st.kind === "tile" ? 1 : st.kind === "planks" ? 1.4 : 2;
    tex.repeat.set((x1 - x0) / scale, (y1 - y0) / scale);
    tex.anisotropy = 4;
    return { tex, pos: toScene(f, (x0 + x1) / 2, (y0 + y1) / 2, 0.001), w: x1 - x0, d: y1 - y0 };
  }), [world.rooms, f]);
  useEffect(() => () => items.forEach((i) => i.tex.dispose()), [items]);
  return (
    <group>
      {items.map((it, i) => (
        <mesh key={i} position={it.pos} rotation-x={-Math.PI / 2} receiveShadow={shadows}>
          <planeGeometry args={[it.w, it.d]} />
          <meshStandardMaterial map={it.tex} roughness={0.85} />
        </mesh>
      ))}
    </group>
  );
}

/** Outer walls of the place (the simulator's arena boundary). */
export function OuterWalls({ f, palette, shadows }: { f: Frame; palette: Palette; shadows: boolean }) {
  const t = 0.12, h = WALL_VIEW_HEIGHT;
  const segs: [number, number, number, number][] = [
    [0, f.H / 2 + t / 2, f.W + 2 * t, t], [0, -f.H / 2 - t / 2, f.W + 2 * t, t],
    [f.W / 2 + t / 2, 0, t, f.H], [-f.W / 2 - t / 2, 0, t, f.H],
  ];
  return (
    <group>
      {segs.map(([x, z, w, d], i) => (
        <group key={i}>
          <mesh position={[x, h / 2, z]} castShadow={shadows} receiveShadow={shadows}>
            <boxGeometry args={[w, h, d]} />
            <meshStandardMaterial color={palette.roles.wall} roughness={0.8} />
          </mesh>
          <mesh position={[x, h + 0.012, z]}>
            <boxGeometry args={[w + 0.01, 0.024, d + 0.01]} />
            <meshStandardMaterial color={palette.roles.wallTop} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

// ------------------------------------------------------------------ room names
function labelTexture(text: string, dark: boolean) {
  const c = document.createElement("canvas");
  const g = c.getContext("2d")!;
  const font = "600 44px Inter, system-ui, sans-serif";
  g.font = font;
  const w = Math.ceil(g.measureText(text).width) + 48;
  c.width = w; c.height = 76;
  g.font = font;
  g.fillStyle = dark ? "rgba(12,14,20,0.62)" : "rgba(255,255,255,0.8)";
  g.beginPath(); g.roundRect(0, 0, w, 76, 38); g.fill();
  g.fillStyle = dark ? "#e9ecf2" : "#2a2f3a";
  g.textBaseline = "middle";
  g.fillText(text, 24, 40);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return { tex, aspect: w / 76 };
}

export function RoomNames({ world, f, dark, visible }: { world: World3D; f: Frame; dark: boolean; visible: boolean }) {
  const items = useMemo(() => (world.rooms ?? []).map((r) => {
    const [x0, y0, x1, y1] = r.rect;
    const { tex, aspect } = labelTexture(r.name, dark);
    return { tex, aspect, pos: toScene(f, (x0 + x1) / 2, (y0 + y1) / 2, 1.5) };
  }), [world.rooms, f, dark]);
  useEffect(() => () => items.forEach((i) => i.tex.dispose()), [items]);
  if (!visible) return null;
  const s = Math.max(f.W, f.H) / 34;
  return (
    <group>
      {items.map((it, i) => (
        <sprite key={i} position={it.pos} scale={[s * it.aspect, s, 1]} renderOrder={10}>
          <spriteMaterial map={it.tex} transparent depthTest={false} />
        </sprite>
      ))}
    </group>
  );
}

// ------------------------------------------------------------------ people
function Person({ f, x, y, color, radius, animate }: { f: Frame; x: number; y: number; color: string; radius: number; animate: boolean }) {
  const g = useRef<THREE.Group>(null);
  const target = useMemo(() => toScene(f, x, y), [f, x, y]);
  const first = useRef(true);
  useFrame(({ invalidate }, dt) => {
    const o = g.current;
    if (!o) return;
    if (first.current || !animate) { o.position.copy(target); first.current = false; return; }
    if (o.position.distanceToSquared(target) > 1e-6) invalidate();       // still walking to the latest position
    const dir = target.clone().sub(o.position);
    if (dir.lengthSq() > 1e-6) o.rotation.y = Math.atan2(dir.x, dir.z);
    o.position.lerp(target, 1 - Math.exp(-dt * 8));
  });
  const r = radius * 0.8;
  return (
    <group ref={g}>
      <mesh position-y={0.42} castShadow>
        <capsuleGeometry args={[r * 0.55, 0.7, 4, 12]} />
        <meshStandardMaterial color="#3b4150" roughness={0.8} />
      </mesh>
      <mesh position-y={1.12} castShadow>
        <capsuleGeometry args={[r, 0.45, 6, 16]} />
        <meshStandardMaterial color={color} roughness={0.7} />
      </mesh>
      <mesh position-y={1.58} castShadow>
        <sphereGeometry args={[0.11, 20, 14]} />
        <meshStandardMaterial color="#e3b896" roughness={0.6} />
      </mesh>
      <mesh rotation-x={-Math.PI / 2} position-y={0.003}>
        <circleGeometry args={[radius, 32]} />
        <meshBasicMaterial color="#000000" transparent opacity={0.16} depthWrite={false} />
      </mesh>
    </group>
  );
}

export function People({ f, movers, radius, palette, animate }: { f: Frame; movers: number[][]; radius: number; palette: Palette; animate: boolean }) {
  return (
    <group>
      {movers.map(([x, y], i) => <Person key={i} f={f} x={x} y={y} radius={radius} color={palette.person[i % palette.person.length]} animate={animate} />)}
    </group>
  );
}
