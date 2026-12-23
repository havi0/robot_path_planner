/**
 * Low-power devices (few CPU cores, little memory, or a phone/tablet): the studio drops the costly
 * extras there - 3D shadows, high-DPI 3D rendering, frosted-glass blur - so it stays smooth.
 * Force it either way with localStorage "nexus.lowPower" = "1" / "0".
 */
function detect(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const forced = localStorage.getItem("nexus.lowPower");
    if (forced === "1") return true;
    if (forced === "0") return false;
  } catch { /* storage blocked */ }
  const nav = navigator as Navigator & { deviceMemory?: number };
  const cores = nav.hardwareConcurrency || 4;
  const memory = nav.deviceMemory ?? 8;
  const touchOnly = window.matchMedia?.("(pointer: coarse)").matches && !window.matchMedia?.("(any-pointer: fine)").matches;
  return cores <= 4 || memory <= 4 || !!touchOnly;
}

export const LOW_POWER = detect();

/** Canvas settings for three.js scenes: full quality on capable machines, light on weak ones. */
export const GL_QUALITY = LOW_POWER
  ? { dpr: 1 as const, shadows: false as const, antialias: false }
  : { dpr: [1, 1.75] as [number, number], shadows: "soft" as const, antialias: true };

if (typeof document !== "undefined") document.documentElement.classList.toggle("low-power", LOW_POWER);
