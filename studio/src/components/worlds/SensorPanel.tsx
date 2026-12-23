/**
 * Side panel of the 3D Worlds page: what the robot senses. The LiDAR scan (top view of the
 * scan plane), the depth camera image (near = bright) and the label image from the same rays.
 */
import { useEffect, useMemo, useRef } from "react";
import { tok, useThemeVersion } from "../../lib/theme";
import { hashColor, PALETTES } from "./palettes";

export interface DepthSnap {
  width: number; height: number; min_range: number; max_range: number;
  depth: string; labels: string; label_names: string[];
}

function decode(b64: string) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

function fitCanvas(cv: HTMLCanvasElement) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export function LidarMini({ scan }: { scan?: { ranges: (number | null)[]; angles: number[]; max_range: number } | null }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const tv = useThemeVersion();
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const { ctx, w, h } = fitCanvas(cv);
    ctx.clearRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - 6;
    ctx.strokeStyle = tok("line");
    ctx.lineWidth = 1;
    for (const k of [1 / 3, 2 / 3, 1]) { ctx.beginPath(); ctx.arc(cx, cy, R * k, 0, Math.PI * 2); ctx.stroke(); }
    if (scan) {
      const s = R / scan.max_range;
      ctx.fillStyle = tok("violet", 0.12);
      ctx.beginPath();
      scan.angles.forEach((a, i) => {
        const r = (scan.ranges[i] ?? scan.max_range) * s;
        const px = cx - Math.sin(a) * r, py = cy - Math.cos(a) * r;          // heading up, left = CCW
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.closePath(); ctx.fill();
      ctx.fillStyle = tok("serious");
      scan.angles.forEach((a, i) => {
        const r = scan.ranges[i];
        if (r === null || r >= scan.max_range - 1e-3) return;
        ctx.beginPath(); ctx.arc(cx - Math.sin(a) * r * s, cy - Math.cos(a) * r * s, 2.6, 0, Math.PI * 2); ctx.fill();
      });
    }
    ctx.fillStyle = tok("violet");
    ctx.beginPath(); ctx.moveTo(cx, cy - 7); ctx.lineTo(cx - 5, cy + 5); ctx.lineTo(cx + 5, cy + 5); ctx.closePath(); ctx.fill();
  }, [scan, tv]);
  return <canvas ref={ref} className="h-full w-full" />;
}

export function DepthImage({ snap, mode, palette }: { snap: DepthSnap | null; mode: "depth" | "labels"; palette: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const colors = useMemo(() => {
    const pal = PALETTES[palette] ?? PALETTES.home;
    return (snap?.label_names ?? []).map((n, i) => (i === 0 ? [0, 0, 0] : n === "person" ? [255, 92, 140] : hexRgb(hashColor(n, pal))));
  }, [snap?.label_names, palette]);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !snap) return;
    const data = decode(mode === "depth" ? snap.depth : snap.labels);
    cv.width = snap.width; cv.height = snap.height;
    const ctx = cv.getContext("2d")!;
    const img = ctx.createImageData(snap.width, snap.height);
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      let r: number, g: number, b: number;
      if (mode === "depth") {
        if (v === 255) { r = 18; g = 20; b = 28; }
        else { const t = 1 - v / 254; r = 40 + 215 * t; g = 30 + 170 * t * t; b = 90 + 120 * (1 - t) * t * 2; }   // near = warm and bright
      } else {
        [r, g, b] = colors[v] ?? [0, 0, 0];
        if (v === 0) { r = 18; g = 20; b = 28; }
      }
      img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [snap, mode, colors]);
  if (!snap) return <div className="grid h-full place-items-center text-[11px] text-ink-3">No camera image yet</div>;
  return <canvas ref={ref} className="h-full w-full rounded-md" style={{ imageRendering: "pixelated" }} />;
}

function hexRgb(h: string): number[] {
  const n = parseInt(h.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Top-down "floor plan" thumbnail of a place for the gallery cards. */
export function PlaceThumb({ world, palette }: { world: any; palette: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const tv = useThemeVersion();
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !world) return;
    const { ctx, w, h } = fitCanvas(cv);
    const pal = PALETTES[palette] ?? PALETTES.home;
    const s = Math.min((w - 12) / world.width, (h - 12) / world.height);
    const ox = (w - world.width * s) / 2, oy = (h - world.height * s) / 2;
    const X = (x: number) => ox + x * s, Y = (y: number) => oy + (world.height - y) * s;
    ctx.clearRect(0, 0, w, h);
    const floors: Record<string, string> = { wood: "#d6b48c", tile: "#ece8e0", carpet: "#a3abb6", concrete: "#b5b6b3", linoleum: "#d9e8e4" };
    for (const r of world.rooms ?? []) {
      const [x0, y0, x1, y1] = r.rect;
      ctx.fillStyle = floors[r.floor] ?? "#ddd";
      ctx.fillRect(X(x0), Y(y1), (x1 - x0) * s, (y1 - y0) * s);
    }
    const order = world.boxes.map((_: number[], i: number) => i).sort((a: number, b: number) => world.boxes[a][5] - world.boxes[b][5]);
    for (const i of order) {
      const [x0, y0, , x1, y1] = world.boxes[i];
      const lab: string = world.labels[i];
      const glass = world.materials[i] === "glass";
      ctx.fillStyle = glass ? "rgba(120,190,255,0.85)" : lab === "wall" ? pal.roles.wallTop : hashColor(lab, pal);
      if (lab.includes("goods")) ctx.fillStyle = pal.goods[i % pal.goods.length];
      ctx.fillRect(X(x0), Y(y1), Math.max(1, (x1 - x0) * s), Math.max(1, (y1 - y0) * s));
    }
    ctx.strokeStyle = pal.roles.wallTop; ctx.lineWidth = 2;
    ctx.strokeRect(X(0), Y(world.height), world.width * s, world.height * s);
    ctx.fillStyle = "#ff5c8a";
    for (const [mx, my] of world.movers ?? []) { ctx.beginPath(); ctx.arc(X(mx), Y(my), Math.max(2, 0.25 * s), 0, Math.PI * 2); ctx.fill(); }
  }, [world, palette, tv]);
  return <canvas ref={ref} className="h-full w-full" />;
}
