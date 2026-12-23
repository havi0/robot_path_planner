/**
 * Look of the 3D places: one material palette per place, floor styles per room, and how each
 * furniture label is drawn (shape + colour role). Physics stays boxes; this only dresses them.
 */

export type Role =
  | "wall" | "wallTop" | "wood" | "woodDark" | "fabric" | "fabric2" | "metal" | "chrome" | "white"
  | "accent" | "cardboard" | "concrete" | "plastic" | "goods" | "plant" | "pot" | "mattress" | "glass";

export type Shape = "box" | "round" | "cyl" | "cushion" | "plant" | "glass";

export interface Palette {
  name: string;
  roles: Record<Role, string>;
  person: string[];          // clothing colours for people
  goods: string[];           // shelf goods / boxes variety
}

const base: Record<Role, string> = {
  wall: "#e9e4dc", wallTop: "#7c6f64", wood: "#b9895a", woodDark: "#6b4a33", fabric: "#7d8fa6", fabric2: "#c9a27e",
  metal: "#8a9099", chrome: "#cfd5dc", white: "#f2f2ef", accent: "#d9774e", cardboard: "#c49a6c", concrete: "#9a9a96",
  plastic: "#4f6d8a", goods: "#d9774e", plant: "#5f9e5a", pot: "#b5643f", mattress: "#eef0f3", glass: "#9fd3ff",
};

export const PALETTES: Record<string, Palette> = {
  home: {
    name: "Warm home",
    roles: { ...base, wall: "#efe7dc", wallTop: "#8a6d55", wood: "#c08a57", woodDark: "#7a5236", fabric: "#6f8fa3", fabric2: "#d4a373", accent: "#e07a5f" },
    person: ["#e07a5f", "#3d5a80", "#81b29a", "#f2cc8f"],
    goods: ["#e07a5f", "#81b29a", "#f2cc8f", "#3d5a80"],
  },
  office: {
    name: "Light office",
    roles: { ...base, wall: "#eef0f2", wallTop: "#5c6773", wood: "#d6b98c", woodDark: "#9c8060", fabric: "#55606e", fabric2: "#8fa3b8", accent: "#2f80ed", plastic: "#2b2f36" },
    person: ["#2f80ed", "#353b45", "#9aa5b1", "#e8c07d"],
    goods: ["#2f80ed", "#9aa5b1", "#e8c07d"],
  },
  warehouse: {
    name: "Industrial warehouse",
    roles: { ...base, wall: "#c9ccd0", wallTop: "#f2b33d", wood: "#c8a272", woodDark: "#8c6a45", metal: "#3f6fb5", chrome: "#aab3bd", accent: "#f2b33d", cardboard: "#c69c6d", concrete: "#8d8f92" },
    person: ["#f2b33d", "#f26b3a", "#3f6fb5"],
    goods: ["#c69c6d", "#b8895a", "#d8b48a", "#a77d50"],
  },
  hospital: {
    name: "Clean hospital",
    roles: { ...base, wall: "#f4f7f6", wallTop: "#5fb3a1", wood: "#d9cbb5", fabric: "#8fd3c1", fabric2: "#b9e3d8", metal: "#b6bec7", chrome: "#dfe6ec", accent: "#5fb3a1", plastic: "#d9e3ea" },
    person: ["#5fb3a1", "#7fb2e5", "#ffffff"],
    goods: ["#ffffff", "#8fd3c1", "#7fb2e5"],
  },
  restaurant: {
    name: "Cosy restaurant",
    roles: { ...base, wall: "#e9d8c4", wallTop: "#5a3825", wood: "#6e4430", woodDark: "#3f2619", fabric: "#a4453a", fabric2: "#c8793d", metal: "#b8925a", chrome: "#d4b07a", accent: "#c8793d" },
    person: ["#2b2b2b", "#a4453a", "#f2efe9"],
    goods: ["#a4453a", "#c8793d", "#7d8c4e"],
  },
  supermarket: {
    name: "Bright supermarket",
    roles: { ...base, wall: "#f5f5f2", wallTop: "#e63946", wood: "#d9c7a7", metal: "#e9ecef", chrome: "#cfd6dd", accent: "#e63946", plastic: "#457b9d" },
    person: ["#e63946", "#457b9d", "#f1c453", "#2a9d8f"],
    goods: ["#e63946", "#f1c453", "#2a9d8f", "#457b9d", "#f4a261", "#8ab17d"],
  },
  school: {
    name: "Classroom",
    roles: { ...base, wall: "#f1ede4", wallTop: "#3a7d44", wood: "#d2a86e", woodDark: "#8a6239", fabric: "#3a7d44", metal: "#4a6fa5", plastic: "#4a6fa5", accent: "#e9a23b" },
    person: ["#4a6fa5", "#e9a23b", "#c0504d", "#3a7d44"],
    goods: ["#e9a23b", "#4a6fa5", "#c0504d"],
  },
};

/** How a furniture label is drawn. Unknown labels fall back to a plain box. */
export const LABEL_STYLE: Record<string, { shape: Shape; role: Role }> = {
  wall: { shape: "box", role: "wall" },
  partition: { shape: "round", role: "fabric" },
  glass_wall: { shape: "glass", role: "glass" }, glass_door: { shape: "glass", role: "glass" },
  table_top: { shape: "round", role: "wood" }, table_leg: { shape: "cyl", role: "woodDark" },
  chair_seat: { shape: "cushion", role: "fabric2" }, chair_leg: { shape: "cyl", role: "woodDark" }, chair_back: { shape: "round", role: "woodDark" },
  chair_base: { shape: "cyl", role: "plastic" }, chair_column: { shape: "cyl", role: "chrome" },
  stool_base: { shape: "cyl", role: "metal" }, stool_leg: { shape: "cyl", role: "chrome" }, stool_seat: { shape: "cyl", role: "fabric" },
  sofa_base: { shape: "cushion", role: "fabric" }, sofa_back: { shape: "cushion", role: "fabric" }, sofa_foot: { shape: "cyl", role: "woodDark" },
  bed_base: { shape: "round", role: "woodDark" }, mattress: { shape: "cushion", role: "mattress" }, headboard: { shape: "round", role: "wood" },
  bed_post: { shape: "cyl", role: "chrome" }, bed_frame: { shape: "round", role: "metal" },
  desk_top: { shape: "round", role: "wood" }, desk_panel: { shape: "round", role: "woodDark" },
  counter: { shape: "round", role: "white" }, counter_top: { shape: "round", role: "woodDark" },
  rack_post: { shape: "box", role: "metal" }, rack_beam: { shape: "box", role: "accent" }, box: { shape: "round", role: "cardboard" },
  shelf_base: { shape: "box", role: "metal" }, shelf_back: { shape: "box", role: "metal" }, shelf_side: { shape: "box", role: "metal" },
  shelf_lip: { shape: "box", role: "accent" }, shelf_board: { shape: "box", role: "chrome" }, goods: { shape: "round", role: "goods" },
  freezer: { shape: "round", role: "white" },
  pallet: { shape: "box", role: "wood" }, fork: { shape: "box", role: "accent" }, jack_body: { shape: "round", role: "accent" },
  iv_base: { shape: "cyl", role: "chrome" }, iv_pole: { shape: "cyl", role: "chrome" },
  trolley_leg: { shape: "cyl", role: "chrome" }, trolley_deck: { shape: "round", role: "plastic" },
  plant_pot: { shape: "cyl", role: "pot" }, plant: { shape: "plant", role: "plant" },
  bin: { shape: "cyl", role: "plastic" }, toy: { shape: "round", role: "accent" },
};

export const FLOORS: Record<string, { color: string; line: string; kind: "tile" | "planks" | "carpet" | "concrete" | "plain" }> = {
  wood: { color: "#c49a6c", line: "#a87d52", kind: "planks" },
  tile: { color: "#e6e2da", line: "#c9c3b8", kind: "tile" },
  carpet: { color: "#8c95a1", line: "#7f8894", kind: "carpet" },
  concrete: { color: "#a3a4a2", line: "#8f908e", kind: "concrete" },
  linoleum: { color: "#cfe0dc", line: "#b9cdc8", kind: "plain" },
};

/** Low wall height used for drawing (a dollhouse cut-away so rooms read from above). */
export const WALL_VIEW_HEIGHT = 1.05;

export function hashColor(name: string, palette: Palette) {
  let h = 0;
  for (const c of name) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  const list = [...palette.goods, ...Object.values(palette.roles)];
  return list[h % list.length];
}
