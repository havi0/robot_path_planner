# 3D Worlds: real-life indoor scenarios for LiDAR navigation research

Date: 2026-12-23 · Status: draft for approval

## Why

NEXUS's simulator is flat: every obstacle is a 2D rectangle and the 24-beam LiDAR sees all of it.
Real indoor robots with a 2D LiDAR fail for reasons this cannot show: a table top or a shelf above
the scan plane that the robot drives into, a low box or pallet below it, glass the laser passes
through, thin chair legs that return one point, doorways between rooms, people walking about.

The user wants a flexible, fast 3D simulator in the spirit of habitat-sim, with many real-life
scenarios (households, warehouses, hospitals, offices, restaurants and more), and it must serve
**their own research**: LiDAR navigation with the trained DQN, the safety shield, route guide and
bumper, measured with the existing confidence-interval tooling.

## Goals

1. **Height-aware worlds.** Every object is a 3D box with a material and a label. The LiDAR is a
   scan plane at its real mounting height and sees only what crosses that plane; the robot body
   collides with everything up to its own height. Glass lets the laser through.
2. **Real-life places**, procedurally generated, seeded, with difficulty levels:
   apartment, multi-room house, warehouse, hospital ward, office, restaurant, supermarket, classroom.
3. **A depth camera** (plus a label image from the same rays), fast enough to train with, so the
   research question "does a cheap depth camera close the LiDAR's blind spots?" can be answered.
4. **Camera assist (optional)** in the safety layer: depth points inside the robot's height are
   flattened into extra obstacles for the shield. Off by default; the benchmark compares on/off.
5. **Tasks:** go to a point (today's task) and go to an object ("the kitchen table").
6. **A beautiful 3D Worlds page** in the studio: pick place, difficulty, seed, task and sensors; watch it in
   3D with real heights; side panel with the LiDAR scan, depth image and label image; blind-spot
   contacts highlighted.
7. **A benchmark** across all places: success / collision with Wilson 95% CIs, collisions split
   into *seen* vs *blind spot* (above plane, below plane, glass), LiDAR-only vs LiDAR + camera
   assist. Results in `results/worlds.json` and a row on Key Results.
8. **Training on the new places** through the same scenario mix the trainer already uses.

## Non-goals

Photo-realism, scanned-mesh import, a physics engine (wheel slip, pushing objects), stairs or
multiple floors, outdoors, opening/closing doors (doorways are open gaps), object manipulation,
an exploration task. Any of these can come later.

## Anti-goals (a failure even if it works)

- Existing 2D scenarios, trained models or saved results change behaviour. An old world loaded
  into the new code must give the identical LiDAR scan and collisions.
- The current training loop gets slower.
- A GPU, Linux, or a heavy new dependency becomes necessary.

## Constraints

Windows laptop, Python + numpy (already used), three.js studio (already used). All 229 current
tests stay green. Every app change is committed and pushed (standing rule).

## Approaches considered

- **A. Extend NEXUS's own simulator with heights (chosen by the user).** Boxes with z-ranges and
  materials; the LiDAR plane and the body slice are 2D views of the same 3D world, so the existing
  vectorised raycaster, policy, shield, route guide, bumper and evaluation keep working. Fast on a
  CPU. Not photo-real.
- **B. habitat-sim through WSL.** Photo-real scans, but Linux-only, gigabytes of data, a GPU, and
  camera-based: the 24-beam LiDAR would be faked from depth and none of the safety/training stack
  plugs in directly.
- **C. PyBullet / MuJoCo.** Real 3D physics, ~10x slower to train with, a new dependency and a
  re-plumbed backend. Better kept for a later "test the real robot's driving" step.

## Design (decided)

### World model
- New optional `boxes` on `World`: rows `[xmin, ymin, zmin, xmax, ymax, zmax]` with a parallel
  `material` (`solid` | `glass`) and `label` (wall, door_frame, table_top, table_leg, chair, sofa,
  bed, shelf, rack_beam, rack_post, pallet, counter, desk, partition, glass_wall, ...).
- Derived 2D views, recomputed when boxes change:
  - **body rects**: boxes overlapping `[0, body_height]` -> used for collision (unchanged code path);
  - **LiDAR rects**: solid boxes whose z-range contains `lidar_height` -> used by the raycaster;
  - glass boxes collide but the laser passes through (a small, configurable chance of a return).
- People are movers (circles) with height 1.7 m: always seen and always colliding.
- **Nothing cheats.** The safety shield, route guide and bumper only know what the sensors report
  (the LiDAR rects, plus camera points when camera assist is on). Only collision checking uses the
  true body rects. Otherwise the blind spots this work exists to study would be invisible.
- A world without boxes behaves exactly as today (old worlds are boxes of height 1 m, seen and hit).
- `robot_profile.yaml` and the sim config gain `lidar_height` and `body_height` so the simulated
  robot matches the real build.

### Places (generators)
One generator per place, each producing a multi-room layout from rooms, walls with doorway gaps
and furniture built from boxes (a table = top slab + four thin legs; an office chair = low base +
seat; a rack = thin posts + shelf boards; a hospital bed = high frame with open space beneath).
Each place has difficulty `easy | normal | hard` (clutter, people, glass, narrow gaps) and a seed.
Start and goal are always reachable for the robot's footprint (same guarantee the 2D generator
gives today). Typical sizes: apartment 10x8 m, house 14x10, warehouse 20x14, hospital ward 18x10,
office 16x12, restaurant 14x10, supermarket 18x12, classroom 10x8. Every place deliberately
contains the blind-spot hazards that occur there in real life (low pallets, overhanging shelves,
glass partitions, table tops, IV poles, parked trolleys).

### Sensors
- **LiDAR**: the existing ring of beams, cast against the LiDAR rects (glass excluded). Same noise,
  dropout and dense safety scan as today.
- **Depth camera**: forward-facing, mounted at a configurable height/tilt, default 87x58 deg FOV,
  80x60 pixels, 0.2-4 m; numpy ray-vs-box casting against all boxes and movers; noise model;
  returns depth and a label image. Target >= 200 frames/s on a laptop CPU in a 150-box world.
- LiDAR-only simulation target: >= 2,000 steps/s in the same world.

### Camera assist
Depth pixels whose 3D point lies between the floor clearance and `body_height` are projected to
the floor plane and merged into the safety layer's obstacle view (not into the policy's input, so
the trained DQN is unchanged). Switch: off by default; on in the benchmark's second condition.

### Tasks
- *Point*: today's task.
- *Object*: the goal is the nearest reachable approach point (0.5 m clearance) of an object with
  the chosen label; success = within 0.5 m of that object. The trained policy drives it as a point
  goal, so no retraining is required.

### Studio: 3D Worlds page
Gallery of the 8 places -> pick difficulty, seed, task, sensors -> Start. The 3D view draws real
heights (table tops on legs, racks, glass in translucent blue, people). Side panel: LiDAR scan,
depth image, label image. A contact with something the LiDAR could not see flashes "BLIND SPOT:
above scan plane / below / glass". Live Simulation keeps working as today.

### Look and feel (as aesthetic as possible)
The user wants the worlds to look beautiful, not like grey blocks. The physics stays boxes; the
view dresses them up by label:
- **Furniture shapes from labels:** rounded tops, cylinders for poles, pedestals and stool legs,
  cushioned sofas and beds, rack frames with boards, plants, a stylised person for each mover.
- **A material palette per place:** warm wood and fabric at home, light oak and grey carpet in the
  office, steel racks, cardboard and concrete in the warehouse, white and mint with chrome in the
  hospital, dark wood, brass and terracotta in the restaurant, bright shelving in the supermarket.
  Glass is a translucent, slightly blue pane with a bright edge.
- **Floors per room** (tile kitchen, wooden living room, carpet office, polished concrete
  warehouse, linoleum ward) and walls with a thin top edge so rooms read clearly from above.
- **Soft lighting:** warm key light, sky fill, soft shadows and contact shadows on capable machines;
  on low-power devices (lib/perf.ts) the same scene without shadows so it stays smooth.
- **Camera presets:** orbit, top-down "floor plan", follow-robot; a slow intro fly-over when a
  place loads; room names floating in the plan view.
- **Gallery cards** show a rendered thumbnail of each place.
- Light and dark themes both look right; repeated furniture uses instanced meshes so big places
  still run at a smooth frame rate.

### Benchmark
`python -m evaluation.worlds_benchmark`: places x difficulty x seeds, policy + shield + route guide
+ bumper, LiDAR-only vs LiDAR + camera assist. Reports success, collisions (seen vs blind spot),
timeouts with Wilson CIs; writes `results/worlds.json`; Key Results shows a short summary row.

### Training
The trainer's scenario mix accepts place names next to today's scenario types, so a policy can be
trained or fine-tuned on the new places with the existing tools.

## Left to the builder
- Exact furniture dimensions and room-layout algorithm per place (realistic, documented in code).
- Default `lidar_height` / `body_height` for the sim robot (proposal: 0.18 m / 0.22 m; the user
  will measure the real robot later).
- Large maps and the policy's goal-distance input (clipped at the training map's diagonal,
  ~8.5 m): verify the route guide keeps the policy's target within range; if not, feed the
  route guide's waypoint as the goal for the policy in these worlds.
- How people move (waypoint routes between rooms is the expected default).
- File layout, following the existing packages (environment/, sensors/, scenarios/, evaluation/,
  server/, studio/).
