import { useEffect, useRef, useState } from "react";
import type { HardwareSnapshot } from "../../lib/types";
import { tok, useThemeVersion } from "../../lib/theme";

/** Full-size LiDAR scan for USB LiDAR mode: every raw point, forward = up, left = left. */

const ZOOMS = [1, 2, 4, 8];
const HISTORY = 1;                 // current scan only: no fading copies of older scans (they read as ghosts)
const ROBOT_R = 0.15;
const CELL = 0.04;                 // room map cell size (m)
const MAP_MIN_HITS = 2;            // a cell must be hit in >= 2 scans to count as a wall (filters noise)
type Cell = { ix: number; iy: number; c: number };

type Pt = [number, number];        // [deg CCW from front, mm]

/** near red -> orange -> yellow -> green -> blue far, over the visible range */
function colorFor(d: number, range: number) {
  const t = Math.max(0, Math.min(1, d / range));
  const hue = 0 + t * 220;
  return `hsl(${hue} 85% 60%)`;
}

const toXY = (deg: number, m: number): [number, number] => {
  const a = (deg * Math.PI) / 180;
  return [-Math.sin(a) * m, -Math.cos(a) * m];
};

export function describeCmd(c: { v: number; w: number }) {
  const turn = Math.abs(c.w) < 0.05 ? "" : c.w > 0 ? "left" : "right";
  if (Math.abs(c.v) < 0.01) return turn ? `turn ${turn} on the spot` : "stop";
  return `${c.v > 0 ? "forward" : "reverse"}${turn ? `, bearing ${turn}` : ""}`;
}

export function LidarView({ hw, frozen }: { hw: HardwareSnapshot; frozen: boolean }) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 800, h: 600 });
  const themeV = useThemeVersion();   // redraw in the new colours when the theme changes
  const [range, setRange] = useState(4);
  const [beams, setBeams] = useState(false);
  const [outline, setOutline] = useState(true);
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null);
  const history = useRef<Pt[][]>([]);
  const lastScan = useRef(-1);
  const [mapOn, setMapOn] = useState(false);
  const grid = useRef(new Map<number, Cell>());          // room map: hit count per 4 cm cell (sensor frame)
  const mapScans = useRef(0);

  // keep the last few scans (new scan = scan counter moved)
  const scanNo = hw.lidar?.scans ?? 0;
  const pts = hw.telemetry?.points;
  if (!frozen && pts && scanNo !== lastScan.current) {
    lastScan.current = scanNo;
    history.current = [pts, ...history.current].slice(0, HISTORY);
    if (mapOn) {
      mapScans.current += 1;
      for (const [deg, mm] of pts) {
        const m = mm / 1000;
        if (m > 8) continue;
        const [x, y] = toXY(deg, m);
        const ix = Math.round(x / CELL), iy = Math.round(y / CELL);
        const key = (ix + 1000) * 4000 + (iy + 1000);
        const cell = grid.current.get(key);
        if (cell) cell.c += 1; else grid.current.set(key, { ix, iy, c: 1 });
      }
    }
  }
  const current = history.current[0] ?? [];

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(el);
    // native, non-passive wheel listener so zooming does not also scroll the page
    const wheel = (e: WheelEvent) => { e.preventDefault(); setRange((r) => Math.max(0.5, Math.min(8, r * (e.deltaY > 0 ? 1.25 : 0.8)))); };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => { ro.disconnect(); el.removeEventListener("wheel", wheel); };
  }, []);

  const scale = (Math.min(size.w, size.h) / 2 - 28) / range;      // px per metre
  const cx = size.w / 2, cy = size.h / 2;

  // nearest point (current scan)
  let nearest: Pt | null = null;
  for (const p of current) if (!nearest || p[1] < nearest[1]) nearest = p;

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = size.w * dpr;
    c.height = size.h * dpr;
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, size.w, size.h);
    // soft radar background so the scan pops on a projector
    const bgR = Math.min(size.w, size.h) / 2;
    const bg = g.createRadialGradient(cx, cy, 0, cx, cy, bgR * 1.15);
    bg.addColorStop(0, tok("violet", 0.10));
    bg.addColorStop(0.6, tok("violet", 0.04));
    bg.addColorStop(1, "transparent");
    g.fillStyle = bg;
    g.fillRect(0, 0, size.w, size.h);
    const P = (deg: number, m: number) => { const [x, y] = toXY(deg, m); return [cx + x * scale, cy + y * scale] as const; };

    // rings + labels
    const step = range <= 1 ? 0.25 : range <= 2 ? 0.5 : range <= 4 ? 1 : 2;
    g.font = "10px JetBrains Mono, monospace";
    for (let r = step; r <= range + 1e-6; r += step) {
      g.beginPath();
      g.arc(cx, cy, r * scale, 0, Math.PI * 2);
      g.strokeStyle = tok("line");
      g.lineWidth = 1;
      g.stroke();
      g.fillStyle = tok("ink-3");
      g.fillText(`${+r.toFixed(2)} m`, cx + 5, cy - r * scale + 12);
    }
    // cross-hair spokes every 45 deg
    g.strokeStyle = tok("surface-2");
    for (let k = 0; k < 8; k++) {
      const [x, y] = P(k * 45, range);
      g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke();
    }
    // degree labels
    g.fillStyle = tok("ink-3");
    g.textAlign = "center";
    for (const [deg, label] of [[0, "front 0°"], [90, "left 90°"], [180, "back 180°"], [-90, "right 270°"]] as const) {
      const [x, y] = P(deg, range + 14 / scale);
      g.fillText(label, x, y + 3);
    }
    g.textAlign = "left";

    // model beams (24) on request
    const s = hw.telemetry?.sensor;
    if (beams && s) {
      g.strokeStyle = tok("violet", 0.67);
      g.lineWidth = 1.5;
      s.angles.forEach((a, i) => {
        const r = s.ranges[i] ?? s.max_range;
        const [x, y] = P((a * 180) / Math.PI, Math.min(r, range));
        g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke();
      });
    }

    // room map: free space of this scan, then every wall cell seen so far
    const sortedNow = current.length > 2 ? [...current].sort((a, b) => a[0] - b[0]) : [];
    if (sortedNow.length) {                                         // free space the sensor sees right now
      g.beginPath();
      sortedNow.forEach(([deg, mm], i) => { const [x, y] = P(deg, Math.min(mm / 1000, range)); if (i === 0) g.moveTo(x, y); else g.lineTo(x, y); });
      g.closePath();
      g.fillStyle = tok("cyan", mapOn ? 0.07 : 0.09);
      g.fill();
    }
    if (mapOn) {
      const px = Math.max(CELL * scale, 2);
      for (const { ix, iy, c } of grid.current.values()) {
        if (c < MAP_MIN_HITS) continue;
        const x = cx + ix * CELL * scale, y = cy + iy * CELL * scale;
        if (Math.abs(x - cx) > range * scale + px || Math.abs(y - cy) > range * scale + px) continue;
        g.globalAlpha = Math.min(1, 0.35 + c / 12);
        g.fillStyle = tok("ink");
        g.fillRect(x - px / 2, y - px / 2, px, px);
      }
      g.globalAlpha = 1;
    }

    // wall outlines: join neighbouring points of this scan that are close together (walls, furniture)
    if (outline && sortedNow.length > 1) {
      g.lineCap = "round";
      for (let i = 0; i < sortedNow.length; i++) {
        const a = sortedNow[i], b = sortedNow[(i + 1) % sortedNow.length];
        const ma = a[1] / 1000, mb = b[1] / 1000;
        if (ma > range || mb > range) continue;
        const [ax, ay] = toXY(a[0], ma), [bx, by] = toXY(b[0], mb);
        const gap = Math.hypot(ax - bx, ay - by);
        if (gap > Math.max(0.12, 0.06 * Math.max(ma, mb))) continue;   // a real jump = a gap between objects
        const col = colorFor((ma + mb) / 2, range);
        const [x1, y1] = P(a[0], ma), [x2, y2] = P(b[0], mb);
        g.strokeStyle = col;
        g.globalAlpha = 0.22; g.lineWidth = 7;                     // soft glow (cheap: no shadowBlur)
        g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
        g.globalAlpha = 1; g.lineWidth = 2.2;
        g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
      }
    }

    // points: oldest first, fading; the current scan glows
    for (let h = history.current.length - 1; h >= 0; h--) {
      const alpha = h === 0 ? 1 : 0.45 / (h + 0.5);
      const rad = mapOn ? (h === 0 ? 1.8 : 1.2) : h === 0 ? 2.6 : 1.8;
      for (const [deg, mm] of history.current[h]) {
        const m = mm / 1000;
        if (m > range) continue;
        const [x, y] = P(deg, m);
        g.fillStyle = colorFor(m, range);
        if (h === 0) {                                             // halo for the current scan (cheap glow)
          g.globalAlpha = 0.25;
          g.beginPath(); g.arc(x, y, rad * 2.2, 0, Math.PI * 2); g.fill();
        }
        g.globalAlpha = alpha;
        g.beginPath(); g.arc(x, y, rad, 0, Math.PI * 2); g.fill();
      }
    }
    g.globalAlpha = 1;

    // stop ring + robot body + front tick
    const stop = ROBOT_R + (hw.limits?.stop_distance ?? 0);
    g.setLineDash([4, 4]);
    g.strokeStyle = tok("warn", 0.60);
    g.beginPath(); g.arc(cx, cy, stop * scale, 0, Math.PI * 2); g.stroke();
    g.setLineDash([]);
    g.fillStyle = tok("surface", 0.80);
    g.strokeStyle = tok("violet");
    g.lineWidth = 2;
    g.beginPath(); g.arc(cx, cy, Math.max(ROBOT_R * scale, 6), 0, Math.PI * 2); g.fill(); g.stroke();
    g.fillStyle = tok("violet");
    const fr = Math.max(ROBOT_R * scale, 6);
    g.beginPath(); g.moveTo(cx, cy - fr - 7); g.lineTo(cx - 5, cy - fr + 1); g.lineTo(cx + 5, cy - fr + 1); g.closePath(); g.fill();

    // goal (clamped to the view edge)
    const t = hw.telemetry;
    if (hw.mode === "autonomous" && hw.goal) {
      let [gx, gy] = [-hw.goal[1] * scale, -hw.goal[0] * scale];
      const lim = range * scale, len = Math.hypot(gx, gy);
      const off = len > lim;
      if (off) { gx *= lim / len; gy *= lim / len; }
      g.strokeStyle = tok("warn"); g.lineWidth = 2;
      g.beginPath(); g.arc(cx + gx, cy + gy, 7, 0, Math.PI * 2); g.stroke();
      g.fillStyle = tok("warn"); g.textAlign = "center";
      g.fillText(off ? "goal ›" : "goal", cx + gx, cy + gy - 11);
      g.textAlign = "left";
    }
    // policy arrow: executed (green), requested (grey dashed) when the shield changed it
    const arrow = (c: { v: number; w: number }, color: string, dashed: boolean) => {
      const ang = Math.max(-1.2, Math.min(1.2, c.w * 0.8));
      g.strokeStyle = color; g.fillStyle = color; g.lineWidth = dashed ? 2 : 4;
      g.setLineDash(dashed ? [6, 5] : []);
      if (Math.abs(c.v) < 0.01) {
        if (Math.abs(c.w) < 0.05) { g.strokeRect(cx - 9, cy - 9, 18, 18); g.setLineDash([]); return; }
        const r = fr + 14, left = c.w > 0;
        const a0 = -Math.PI / 2 + (left ? 0.9 : -0.9), a1 = -Math.PI / 2 + (left ? -0.9 : 0.9);
        g.beginPath(); g.arc(cx, cy, r, a0, a1, left); g.stroke();
        const ex = cx + Math.cos(a1) * r, ey = cy + Math.sin(a1) * r, d = left ? -1 : 1;
        g.setLineDash([]);
        g.beginPath(); g.moveTo(ex + d * 9, ey - 2); g.lineTo(ex, ey - 6); g.lineTo(ex + 2, ey + 6); g.closePath(); g.fill();
        return;
      }
      const L = (0.35 + 0.65 * Math.min(1, Math.abs(c.v) / (hw.limits.max_linear || 1))) * Math.min(range, 1.5) * scale;
      const sg = c.v > 0 ? 1 : -1;
      const ex = cx - Math.sin(ang) * L * sg, ey = cy - Math.cos(ang) * L * sg;
      g.beginPath(); g.moveTo(cx, cy); g.lineTo(ex, ey); g.stroke();
      g.setLineDash([]);
      const h = Math.atan2(ey - cy, ex - cx);
      g.beginPath();
      g.moveTo(ex + Math.cos(h) * 6, ey + Math.sin(h) * 6);
      g.lineTo(ex + Math.cos(h + 2.5) * 10, ey + Math.sin(h + 2.5) * 10);
      g.lineTo(ex + Math.cos(h - 2.5) * 10, ey + Math.sin(h - 2.5) * 10);
      g.closePath(); g.fill();
    };
    if (hw.mode === "autonomous" && t?.executed && t?.requested) {
      const changed = Math.abs(t.requested.v - t.executed.v) > 0.01 || Math.abs(t.requested.w - t.executed.w) > 0.05;
      if (changed) arrow(t.requested, tok("ink-3"), true);
      arrow(t.executed, tok("good"), false);
    }

    // nearest label
    if (nearest && nearest[1] / 1000 <= range) {
      const [x, y] = P(nearest[0], nearest[1] / 1000);
      g.strokeStyle = tok("ink"); g.lineWidth = 1.5;
      g.beginPath(); g.arc(x, y, 6, 0, Math.PI * 2); g.stroke();
      g.font = "11px JetBrains Mono, monospace";
      const label = `nearest ${(nearest[1] / 1000).toFixed(2)} m`;
      const tw = g.measureText(label).width;
      const lx = x + 10 + tw > size.w - 8 ? x - 10 - tw : x + 10;     // flip left near the edge
      g.fillStyle = tok("surface", 0.90);
      g.fillRect(lx - 4, y - 19, tw + 8, 17);
      g.fillStyle = tok("ink");
      g.fillText(label, lx, y - 6);
    }

    if (current.length === 0) {
      g.fillStyle = tok("ink-3"); g.textAlign = "center"; g.font = "13px Inter, sans-serif";
      g.fillText(frozen ? "frozen - no points" : "no returns", cx, cy + 40);
      g.textAlign = "left";
    }
  }, [size, range, beams, outline, mapOn, scanNo, frozen, themeV, hw.mode, hw.goal, hw.telemetry, hw.limits]);

  // hover readout: the cursor's own angle + distance
  let hoverText: string | null = null;
  if (hover) {
    const dx = hover.x - cx, dy = hover.y - cy;
    const m = Math.hypot(dx, dy) / scale;
    let deg = (Math.atan2(-dx, -dy) * 180) / Math.PI;     // CCW from front
    if (deg < 0) deg += 360;
    hoverText = `${deg.toFixed(0)}° · ${m.toFixed(2)} m`;
  }

  return (
    <div ref={wrap} className="relative h-full w-full select-none"
      onMouseMove={(e) => { const b = e.currentTarget.getBoundingClientRect(); setHover({ x: e.clientX - b.left, y: e.clientY - b.top }); }}
      onMouseLeave={() => setHover(null)}>
      <canvas ref={canvas} style={{ width: size.w, height: size.h }} className="absolute inset-0" />
      <div className="absolute left-3 top-3 flex items-center gap-1 rounded-lg border border-line-strong bg-surface-2/90 p-1 text-[11.5px]">
        {ZOOMS.map((z) => (
          <button key={z} onClick={() => setRange(z)}
            className={`rounded-md px-2 py-1 ${Math.abs(range - z) < 0.01 ? "bg-violet-soft text-violet" : "text-ink-2 hover:text-ink"}`}>{z} m</button>
        ))}
        <span className="mx-1 h-4 w-px bg-line-strong" />
        <button onClick={() => setBeams((b) => !b)}
          className={`rounded-md px-2 py-1 ${beams ? "bg-violet-soft text-violet" : "text-ink-2 hover:text-ink"}`}>model beams</button>
        <button onClick={() => setOutline((v) => !v)} title="Join nearby points into wall outlines"
          className={`rounded-md px-2 py-1 ${outline ? "bg-violet-soft text-violet" : "text-ink-2 hover:text-ink"}`}>outlines</button>
        <button onClick={() => { if (!mapOn) { grid.current.clear(); mapScans.current = 0; } setMapOn((v) => !v); }}
          title="Build a top-down map of the room from every scan"
          className={`rounded-md px-2 py-1 ${mapOn ? "bg-violet-soft text-violet" : "text-ink-2 hover:text-ink"}`}>room map</button>
        {mapOn && <button onClick={() => { grid.current.clear(); mapScans.current = 0; }} className="rounded-md px-2 py-1 text-ink-2 hover:text-ink">clear</button>}
      </div>
      {mapOn && (() => {
        let walls = 0;
        for (const c of grid.current.values()) if (c.c >= MAP_MIN_HITS) walls += 1;
        return (
          <div className="absolute left-3 top-14 rounded-lg border border-line-strong bg-surface-2/90 px-2.5 py-1.5 text-[11px] text-ink-2">
            <div className="font-medium text-ink">Room map</div>
            <div className="mono">{mapScans.current} scans · {walls} wall cells (4 cm)</div>
            <div className="text-ink-3">white = walls seen in ≥ {MAP_MIN_HITS} scans · tint = free space now</div>
          </div>
        );
      })()}
      <div className="pointer-events-none absolute right-3 top-3 min-w-[170px] rounded-xl border border-line-strong bg-surface-2/90 px-3.5 py-2.5 shadow-lg">
        <div className="flex items-center gap-2 text-[12px] font-semibold tracking-wide">
          {frozen
            ? <span className="text-cyan">FROZEN</span>
            : <><span className="relative flex h-2.5 w-2.5"><span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-good opacity-60" /><span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-good" /></span><span className="text-good">LIVE LIDAR</span></>}
        </div>
        <div className="mt-1.5 grid grid-cols-2 gap-x-4 gap-y-0.5">
          <div className="mono text-[22px] font-semibold leading-tight text-ink">{(hw.lidar?.rate_hz ?? 0).toFixed(1)}</div>
          <div className="mono text-[22px] font-semibold leading-tight text-ink">{current.length}</div>
          <div className="text-[11px] text-ink-3">scans / s</div>
          <div className="text-[11px] text-ink-3">points</div>
        </div>
        {nearest && <div className="mt-1.5 text-[12px] text-ink-2">nearest <span className="mono font-semibold text-ink">{(nearest[1] / 1000).toFixed(2)} m</span></div>}
      </div>
      {hoverText && (
        <div className="pointer-events-none absolute rounded-md border border-line-strong bg-surface-3/95 px-2 py-1 font-mono text-[11px] text-ink"
          style={{ left: hover!.x + 14, top: hover!.y + 10 }}>{hoverText}</div>
      )}
      <div className="pointer-events-none absolute bottom-3 left-3 flex items-center gap-2 text-[10.5px] text-ink-3">
        <span>near</span>
        <span className="h-2 w-28 rounded-full" style={{ background: "linear-gradient(90deg, hsl(0 85% 60%), hsl(60 85% 60%), hsl(130 85% 60%), hsl(220 85% 60%))" }} />
        <span>far</span>
        <span className="ml-3"><span className="text-violet">●</span> robot (15 cm)</span>
        <span><span className="text-warn">┅</span> safety stop ring</span>
        <span>· scroll to zoom</span>
      </div>
    </div>
  );
}
