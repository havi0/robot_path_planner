"""Builds 3D indoor layouts from rooms, walls with doorway gaps and box furniture.

Every piece of furniture is made of axis-aligned boxes [xmin, ymin, zmin, xmax, ymax, zmax]
with a material (solid | glass) and a label the studio uses to draw it nicely. Sizes are
realistic (metres) and noted per helper. What matters for the research is HOW each piece
meets a robot with a LiDAR plane at ~0.18 m and a body up to ~0.22 m:

  seen      crosses the scan plane: legs, posts, walls, counters, sofa/bed bases, people
  below     low enough to slip under the plane: pallets, office-chair star bases, IV-pole feet
  above     between the plane and the body top: raised sofa frames, low rack beams,
            trolley lower decks, supermarket bottom-shelf lips
  glass     the laser goes through: glass walls, doors, freezer fronts
  harmless  everything above the body: table tops, seats, desk tops (the robot drives under)
"""
import numpy as np

from environment.world import World


class Layout:
    def __init__(self, width, height):
        self.width, self.height = float(width), float(height)
        self.boxes, self.materials, self.labels, self.rooms = [], [], [], []

    # ---------- primitives ----------
    def add(self, box, material="solid", label="box"):
        x0, y0, z0, x1, y1, z1 = map(float, box)
        x0, x1 = max(0.0, min(x0, x1)), min(self.width, max(x0, x1))
        y0, y1 = max(0.0, min(y0, y1)), min(self.height, max(y0, y1))
        if x1 - x0 < 1e-6 or y1 - y0 < 1e-6 or z1 <= z0:
            return
        self.boxes.append([x0, y0, z0, x1, y1, z1])
        self.materials.append(material)
        self.labels.append(label)

    def _centred(self, cx, cy, w, d, z0, z1, label, material="solid"):
        self.add([cx - w / 2, cy - d / 2, z0, cx + w / 2, cy + d / 2, z1], material, label)

    def room(self, x0, y0, x1, y1, name, floor="wood"):
        self.rooms.append({"name": name, "rect": [x0, y0, x1, y1], "floor": floor})

    def wall(self, x0, y0, x1, y1, thickness=0.1, height=2.5, doors=(), label="wall", material="solid"):
        """Axis-aligned wall from (x0, y0) to (x1, y1). doors: [(start, width)] measured as an
        absolute coordinate along the wall's axis; each leaves an open gap (no door leaf)."""
        horizontal = abs(y1 - y0) < 1e-9
        a0, a1 = (min(x0, x1), max(x0, x1)) if horizontal else (min(y0, y1), max(y0, y1))
        cuts = sorted((float(s), float(s) + float(wd)) for s, wd in doors)
        segs, cur = [], a0
        for s, e in cuts:
            if s > cur:
                segs.append((cur, s))
            cur = max(cur, e)
        if cur < a1:
            segs.append((cur, a1))
        h = thickness / 2
        for s, e in segs:
            if horizontal:
                self.add([s, y0 - h, 0, e, y0 + h, height], material, label)
            else:
                self.add([x0 - h, s, 0, x0 + h, e, height], material, label)

    # ---------- furniture (cx, cy = centre of the footprint) ----------
    def table(self, cx, cy, w=1.2, d=0.8, h=0.75):
        """Dining/café table: 4 cm top on four 4 cm legs. The top is above the robot."""
        self._centred(cx, cy, w, d, h - 0.04, h, "table_top")
        for sx in (-1, 1):
            for sy in (-1, 1):
                self._centred(cx + sx * (w / 2 - 0.05), cy + sy * (d / 2 - 0.05), 0.04, 0.04, 0, h - 0.04, "table_leg")

    def chair(self, cx, cy, facing=0.0):
        """Dining chair 0.44 x 0.44, seat at 0.45, back to 0.9; only the 3 cm legs reach the floor."""
        s = 0.44
        self._centred(cx, cy, s, s, 0.42, 0.46, "chair_seat")
        for sx in (-1, 1):
            for sy in (-1, 1):
                self._centred(cx + sx * (s / 2 - 0.03), cy + sy * (s / 2 - 0.03), 0.03, 0.03, 0, 0.42, "chair_leg")
        bx, by = -np.cos(facing) * (s / 2 - 0.02), -np.sin(facing) * (s / 2 - 0.02)
        bw, bd = (0.04, s) if abs(np.cos(facing)) > 0.7 else (s, 0.04)
        self._centred(cx + bx, cy + by, bw, bd, 0.46, 0.9, "chair_back")

    def office_chair(self, cx, cy):
        """Office chair: 5-star base 0.6 wide but only 0.10 high (slips under the scan plane),
        thin gas column, seat at 0.48."""
        self._centred(cx, cy, 0.6, 0.6, 0, 0.10, "chair_base")
        self._centred(cx, cy, 0.06, 0.06, 0.10, 0.44, "chair_column")
        self._centred(cx, cy, 0.5, 0.5, 0.44, 0.52, "chair_seat")

    def stool(self, cx, cy, h=0.75):
        """Bar stool: one 5 cm column on a 0.4 m disc 2 cm high, seat 0.36."""
        self._centred(cx, cy, 0.4, 0.4, 0, 0.02, "stool_base")
        self._centred(cx, cy, 0.05, 0.05, 0.02, h - 0.04, "stool_leg")
        self._centred(cx, cy, 0.36, 0.36, h - 0.04, h, "stool_seat")

    def sofa(self, cx, cy, w=2.0, d=0.9, raised=True):
        """Sofa: frame from 0.20 (raised on 2 cm-thin feet: the robot-vacuum trap - above the scan
        plane, below the body top) or from the floor, seat to 0.45, back to 0.85."""
        z0 = 0.20 if raised else 0.0
        if raised:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    self._centred(cx + sx * (w / 2 - 0.06), cy + sy * (d / 2 - 0.06), 0.03, 0.03, 0, z0, "sofa_foot")
        self._centred(cx, cy, w, d, z0, 0.45, "sofa_base")
        self._centred(cx, cy + d / 2 - 0.1, w, 0.2, 0.45, 0.85, "sofa_back")

    def bed(self, cx, cy, w=1.4, d=2.0):
        """Bed with a solid base to the floor (seen), mattress to 0.55, headboard to 1.0."""
        self._centred(cx, cy, w, d, 0, 0.35, "bed_base")
        self._centred(cx, cy, w - 0.04, d - 0.04, 0.35, 0.55, "mattress")
        self._centred(cx, cy + d / 2 - 0.03, w, 0.06, 0, 1.0, "headboard")

    def hospital_bed(self, cx, cy, w=0.95, d=2.1):
        """Hospital bed: 4 thin posts with castors, lower frame at 0.20-0.24 (above the plane),
        mattress platform at 0.55-0.70. Mostly open beneath."""
        for sx in (-1, 1):
            for sy in (-1, 1):
                self._centred(cx + sx * (w / 2 - 0.04), cy + sy * (d / 2 - 0.04), 0.05, 0.05, 0, 0.55, "bed_post")
        self._centred(cx, cy, w, d, 0.20, 0.24, "bed_frame")
        self._centred(cx, cy, w, d, 0.55, 0.70, "mattress")
        self._centred(cx, cy + d / 2 - 0.03, w, 0.05, 0.55, 1.1, "headboard")

    def desk(self, cx, cy, w=1.4, d=0.7):
        """Office/school desk: top at 0.72-0.75 on two side panels (seen)."""
        self._centred(cx, cy, w, d, 0.72, 0.75, "desk_top")
        for sx in (-1, 1):
            self._centred(cx + sx * (w / 2 - 0.02), cy, 0.04, d - 0.04, 0, 0.72, "desk_panel")

    def counter(self, cx, cy, w=2.0, d=0.6, h=0.9, overhang=0.0):
        """Kitchen / bar counter: solid cabinet to h with a 4 cm top; overhang makes the top wider
        than the cabinet (a bar)."""
        self._centred(cx, cy, w, d, 0, h - 0.04, "counter")
        self._centred(cx, cy, w + 2 * overhang, d + 2 * overhang, h - 0.04, h, "counter_top")

    def rack(self, x0, y0, w, d, levels=4, first_board=0.12, gap=0.5, label_load="box"):
        """Warehouse pallet rack: 8 cm posts at the corners (and every 2.7 m), beams/boards at
        first_board + k*gap, 2 cm thick. A low first beam is a below-plane hazard."""
        n = max(1, int(np.ceil(w / 2.7)))
        xs = np.linspace(x0, x0 + w, n + 1)
        top = first_board + (levels - 1) * gap + 0.4
        for x in xs:
            for y in (y0, y0 + d):
                xx = min(max(x, x0 + 0.04), x0 + w - 0.04)
                yy = min(max(y, y0 + 0.04), y0 + d - 0.04)
                self._centred(xx, yy, 0.08, 0.08, 0, top, "rack_post")
        for k in range(levels):
            z = first_board + k * gap
            self.add([x0, y0, z, x0 + w, y0 + d, z + 0.02], "solid", "rack_beam")
            if k and label_load:
                self.add([x0 + 0.1, y0 + 0.05, z + 0.02, x0 + w - 0.1, y0 + d - 0.05, z + 0.32], "solid", label_load)

    def shelf(self, x0, y0, w, d, levels=5, lip=True):
        """Supermarket gondola shelf: solid back/base to 0.12, bottom shelf lip protruding
        12 cm at 0.19-0.25 (above the plane), shelves above."""
        self.add([x0, y0 + 0.12, 0, x0 + w, y0 + d, 0.12], "solid", "shelf_base")
        self.add([x0, y0 + d - 0.05, 0, x0 + w, y0 + d, 1.8], "solid", "shelf_back")
        for x in (x0, x0 + w - 0.03):
            self.add([x, y0 + 0.12, 0, x + 0.03, y0 + d, 1.8], "solid", "shelf_side")
        if lip:
            self.add([x0, y0, 0.19, x0 + w, y0 + 0.12, 0.25], "solid", "shelf_lip")
        for k in range(1, levels):
            z = 0.25 + k * 0.33
            self.add([x0, y0 + 0.02, z, x0 + w, y0 + d - 0.05, z + 0.02], "solid", "shelf_board")
            self.add([x0 + 0.05, y0 + 0.05, z + 0.02, x0 + w - 0.05, y0 + d - 0.08, z + 0.25], "solid", "goods")

    def freezer(self, x0, y0, w, d):
        """Upright freezer: cabinet with a full-height glass front (laser passes, robot hits)."""
        self.add([x0, y0 + 0.06, 0, x0 + w, y0 + d, 2.0], "solid", "freezer")
        self.add([x0, y0, 0, x0 + w, y0 + 0.06, 2.0], "glass", "glass_door")

    def pallet(self, cx, cy, w=1.2, d=0.8, load=0.0):
        """EUR pallet 1.2 x 0.8 x 0.144 (below the plane); optional load on top."""
        self._centred(cx, cy, w, d, 0, 0.144, "pallet")
        if load > 0:
            self._centred(cx, cy, w - 0.1, d - 0.1, 0.144, 0.144 + load, "box")

    def fork(self, cx, cy, w=1.2, d=0.6):
        """Parked pallet-jack forks: two 16 cm prongs 8 cm high (below the plane) + handle post."""
        for s in (-1, 1):
            self._centred(cx + s * 0.18, cy, 0.16, d, 0, 0.08, "fork")
        self._centred(cx, cy - d / 2 - 0.1, 0.5, 0.2, 0, 1.2, "jack_body")

    def iv_pole(self, cx, cy):
        """IV drip stand: 5-star foot 0.55 wide, 6 cm high (below the plane), 2.5 cm pole to 1.9."""
        self._centred(cx, cy, 0.55, 0.55, 0, 0.06, "iv_base")
        self._centred(cx, cy, 0.025, 0.025, 0.06, 1.9, "iv_pole")

    def trolley(self, cx, cy, w=0.9, d=0.55):
        """Hospital / shopping trolley: 3 cm corner legs, lower deck at 0.19-0.21 (above the
        plane), upper deck at 0.85."""
        for sx in (-1, 1):
            for sy in (-1, 1):
                self._centred(cx + sx * (w / 2 - 0.02), cy + sy * (d / 2 - 0.02), 0.03, 0.03, 0, 0.9, "trolley_leg")
        self._centred(cx, cy, w, d, 0.19, 0.21, "trolley_deck")
        self._centred(cx, cy, w, d, 0.85, 0.88, "trolley_deck")

    def glass_wall(self, x0, y0, x1, y1, thickness=0.02, doors=()):
        """Full-height glass partition with a thin metal frame strip at the floor (2 cm, below)."""
        self.wall(x0, y0, x1, y1, thickness=thickness, height=2.4, doors=doors, label="glass_wall", material="glass")

    def partition(self, x0, y0, x1, y1):
        """Office cubicle partition: 5 cm panel to 1.4 m on the floor (seen)."""
        self.wall(x0, y0, x1, y1, thickness=0.05, height=1.4, label="partition")

    def plant(self, cx, cy):
        """Potted plant: 0.35 pot to 0.4, foliage above."""
        self._centred(cx, cy, 0.35, 0.35, 0, 0.4, "plant_pot")
        self._centred(cx, cy, 0.6, 0.6, 0.4, 1.2, "plant")

    def bin(self, cx, cy):
        """Waste bin 0.3 x 0.3 x 0.45."""
        self._centred(cx, cy, 0.3, 0.3, 0, 0.45, "bin")

    # ---------- result ----------
    def to_world(self, start, goal, movers=None, mover_radius=0.25, mover_routes=None,
                 body_height=0.22, lidar_height=0.18):
        w = World(self.width, self.height, [], tuple(start), tuple(goal), movers=movers, mover_radius=mover_radius,
                  boxes=np.array(self.boxes).reshape(-1, 6), materials=self.materials, labels=self.labels,
                  body_height=body_height, lidar_height=lidar_height)
        w.rooms = [dict(r, rect=[float(v) for v in r["rect"]]) for r in self.rooms]
        if mover_routes is not None:
            w.mover_routes = mover_routes
        return w


# ---------- placement helpers used by the place modules ----------
def spot(L, rect, w, d, rng, gap=0.55, margin=0.15, tries=60, keepout=()):
    """A centre for a w x d piece inside rect, not within `gap` of other furniture or door zones."""
    x0, y0, x1, y1 = rect
    if x1 - x0 < w + 2 * margin or y1 - y0 < d + 2 * margin:
        return None
    boxes = np.array([bx for bx, lab in zip(L.boxes, L.labels) if lab not in ("wall", "glass_wall")]).reshape(-1, 6)
    zones = list(getattr(L, "keepout", [])) + list(keepout)
    for _ in range(tries):
        cx = rng.uniform(x0 + margin + w / 2, x1 - margin - w / 2)
        cy = rng.uniform(y0 + margin + d / 2, y1 - margin - d / 2)
        a = (cx - w / 2 - gap, cy - d / 2 - gap, cx + w / 2 + gap, cy + d / 2 + gap)
        if len(boxes) and ((boxes[:, 0] < a[2]) & (boxes[:, 3] > a[0]) & (boxes[:, 1] < a[3]) & (boxes[:, 4] > a[1])).any():
            continue
        if any(zx0 < cx + w / 2 and zx1 > cx - w / 2 and zy0 < cy + d / 2 and zy1 > cy - d / 2 for zx0, zy0, zx1, zy1 in zones):
            continue
        return cx, cy
    return None


def door_walls(L, x0, y0, x1, y1, doors, **kw):
    """Wall with doorways that also keeps furniture 0.9 m clear of each doorway."""
    L.wall(x0, y0, x1, y1, doors=doors, **kw)
    if not hasattr(L, "keepout"):
        L.keepout = []
    horizontal = abs(y1 - y0) < 1e-9
    for s, wd in doors:
        if horizontal:
            L.keepout.append((s - 0.2, y0 - 0.9, s + wd + 0.2, y0 + 0.9))
        else:
            L.keepout.append((x0 - 0.9, s - 0.2, x0 + 0.9, s + wd + 0.2))


def scatter(L, rect, rng, count, items):
    """Place `count` small items (method name, w, d) at random free spots in rect."""
    for _ in range(int(round(count))):
        fn, w, d = items[int(rng.integers(len(items)))]
        p = spot(L, rect, w, d, rng, gap=0.45)
        if p is not None:
            getattr(L, fn)(*p)


def toy(L, cx, cy):
    """A toy / shoebox on the floor: 0.25 x 0.2 x 0.08 (below the scan plane)."""
    L._centred(cx, cy, 0.25, 0.2, 0, 0.08, "toy")


Layout.toy = toy
