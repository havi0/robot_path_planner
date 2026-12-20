import { useEffect, useState } from "react";
import type { ThemeName } from "./prefs";

/** Puts the theme classes on <html>: .dark for the dark and classic themes, .classic for the original look. */
export function applyTheme(t: ThemeName) {
  const c = document.documentElement.classList;
  c.toggle("dark", t !== "light");
  c.toggle("classic", t === "classic");
  themeVersion += 1;
  cache.clear();
  listeners.forEach((l) => l());
}

let themeVersion = 0;
const listeners = new Set<() => void>();
const cache = new Map<string, string>();
let probe: HTMLSpanElement | null = null;
let px: CanvasRenderingContext2D | null = null;

/** Resolve any CSS colour expression that may use theme variables (e.g. "var(--color-ink)") to "#rrggbb"
 *  or "rgba(...)" - usable by <canvas> and three.js, which cannot read CSS variables themselves. */
export function cssColor(expr: string): string {
  const hit = cache.get(expr);
  if (hit) return hit;
  if (typeof document === "undefined") return "#888888";
  if (!probe) {
    probe = document.createElement("span");
    probe.style.display = "none";
    document.body.appendChild(probe);
    px = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  }
  probe.style.color = "";
  probe.style.color = expr;
  const computed = getComputedStyle(probe).color;
  let out = computed || "#888888";
  if (px) {                       // normalise oklch()/color-mix()/color() to sRGB through a 1x1 canvas
    px.clearRect(0, 0, 1, 1);
    px.fillStyle = "#000";
    px.fillStyle = computed;
    px.fillRect(0, 0, 1, 1);
    const [r, g, b, a] = px.getImageData(0, 0, 1, 1).data;
    out = a >= 255 ? `#${[r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("")}` : `rgba(${r},${g},${b},${(a / 255).toFixed(3)})`;
  }
  cache.set(expr, out);
  return out;
}

/** A theme token (Tailwind colour name such as "ink", "surface-2", "violet") resolved to a canvas colour. */
export const tok = (name: string, alpha?: number) =>
  cssColor(alpha === undefined ? `var(--color-${name})` : `color-mix(in oklch, var(--color-${name}) ${Math.round(alpha * 100)}%, transparent)`);

/** Re-render when the theme changes (canvases read colours at draw time). Returns a changing number. */
export function useThemeVersion() {
  const [, set] = useState(0);
  useEffect(() => {
    const l = () => set((v) => v + 1);
    listeners.add(l);
    return () => { listeners.delete(l); };
  }, []);
  return themeVersion;
}

/** "rgba(r,g,b," prefix of a resolved colour, for code that appends its own alpha. */
export function rgbaPrefix(c: string) {
  if (c.startsWith("#")) return `rgba(${parseInt(c.slice(1, 3), 16)},${parseInt(c.slice(3, 5), 16)},${parseInt(c.slice(5, 7), 16)},`;
  return c.replace(/,[^,]*\)$/, ",");
}
