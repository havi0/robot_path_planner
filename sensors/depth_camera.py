"""Simulated forward depth camera for 3D worlds (numpy ray vs axis-aligned box).

Pinhole model, default 87 x 58 deg field of view at 80 x 60 px, 0.2-4.0 m (a cheap
RealSense-class camera, downscaled). Returns per-pixel depth along the optical axis, a label
image from the same rays and the world-frame 3D points of every valid pixel.

Hit by the rays: every box of the world (solid AND glass - a depth camera sees glass frames
and is often fooled by panes; we keep it simple and treat glass as opaque), people (movers,
1.7 m tall, as their bounding boxes), the floor (z = 0) and the arena boundary walls (2.5 m).
"""
from dataclasses import dataclass

import numpy as np

LABEL_NONE = -1          # floor, boundary wall, or no return
LABEL_PERSON = -2        # a mover
PERSON_HEIGHT = 1.7
WALL_HEIGHT = 2.5


@dataclass
class DepthFrame:
    depth: np.ndarray        # (H, W) float32, metres along the optical axis; nan = no return
    label: np.ndarray        # (H, W) int16: box index, LABEL_PERSON, or LABEL_NONE
    points: np.ndarray       # (K, 3) world-frame xyz of the valid pixels


class DepthCamera:
    def __init__(self, width_px=80, height_px=60, hfov_deg=87.0, vfov_deg=58.0, min_range=0.2, max_range=4.0,
                 mount_height=0.20, tilt_deg=0.0, noise_std=0.0):
        self.w, self.h = int(width_px), int(height_px)
        self.min_range, self.max_range = float(min_range), float(max_range)
        self.mount_height, self.noise_std = float(mount_height), float(noise_std)
        self.hfov = np.deg2rad(hfov_deg)
        xi = np.linspace(-1, 1, self.w)                      # left -> right
        yi = np.linspace(-1, 1, self.h)                      # top -> bottom
        X, Y = np.meshgrid(xi, yi)
        # camera frame: forward = 1 (so the ray parameter t IS the depth), left, up
        f = np.ones_like(X)
        left = -X * np.tan(np.deg2rad(hfov_deg) / 2)
        up = -Y * np.tan(np.deg2rad(vfov_deg) / 2)
        t = np.deg2rad(tilt_deg)                             # + = looking up
        self._fwd = (f * np.cos(t) - up * np.sin(t)).ravel()
        self._left = left.ravel()
        self._up = (f * np.sin(t) + up * np.cos(t)).ravel()

    def render(self, world, x, y, theta, rng=None):
        c, s = np.cos(theta), np.sin(theta)
        dx = self._fwd * c - self._left * s
        dy = self._fwd * s + self._left * c
        dz = self._up
        ox, oy, oz = float(x), float(y), self.mount_height
        n = dx.size
        eps = 1e-9
        dx = np.where(np.abs(dx) < eps, eps, dx)
        dy = np.where(np.abs(dy) < eps, eps, dy)
        dz = np.where(np.abs(dz) < eps, eps, dz)
        inv = (1.0 / dx, 1.0 / dy, 1.0 / dz)

        # floor and boundary walls (label NONE)
        t = np.where(dz < 0, -oz / dz, np.inf)
        tw = np.minimum(np.where(dx > 0, (world.width - ox) / dx, -ox / dx),
                        np.where(dy > 0, (world.height - oy) / dy, -oy / dy))
        tw = np.where(oz + tw * dz <= WALL_HEIGHT, tw, np.inf)
        t = np.minimum(t, tw)
        label = np.full(n, LABEL_NONE, dtype=np.int16)

        boxes, ids = self._candidates(world, ox, oy, theta)
        if len(boxes):
            # slab test, every ray x every candidate box, in float32 (half the memory traffic; depth
            # precision ~1e-7 relative, far below the camera's own noise)
            f32 = np.float32
            o3 = (ox, oy, oz)
            ivs = [iv.astype(f32)[:, None] for iv in inv]
            t_near = t_far = None
            for k in range(3):
                a_ = (boxes[:, k] - o3[k]).astype(f32) * ivs[k]
                b_ = (boxes[:, k + 3] - o3[k]).astype(f32) * ivs[k]
                lo_, hi_ = np.minimum(a_, b_), np.maximum(a_, b_)
                if t_near is None:
                    t_near, t_far = lo_, hi_
                else:
                    np.maximum(t_near, lo_, out=t_near)
                    np.minimum(t_far, hi_, out=t_far)
            t_hit = np.where((t_far >= t_near) & (t_far > 0), np.maximum(t_near, f32(0.0)), f32(np.inf))
            j = np.argmin(t_hit, axis=1)
            tb = t_hit[np.arange(n), j]
            closer = tb < t
            t = np.where(closer, tb, t)
            label = np.where(closer, ids[j], label).astype(np.int16)

        depth = t.astype(np.float64)
        if rng is not None and self.noise_std > 0:
            depth = depth + rng.normal(0, self.noise_std, n) * depth          # noise grows with distance
        valid = (depth >= self.min_range) & (depth <= self.max_range)
        pts = np.column_stack([ox + dx * depth, oy + dy * depth, np.maximum(oz + dz * depth, 0.0)])[valid]
        depth = np.where(valid, depth, np.nan).astype(np.float32)
        label = np.where(valid, label, LABEL_NONE).astype(np.int16)
        return DepthFrame(depth.reshape(self.h, self.w), label.reshape(self.h, self.w), pts)

    def _candidates(self, world, ox, oy, theta):
        """Boxes and people within range and roughly inside the horizontal field of view."""
        parts, ids = [], []
        b = getattr(world, "boxes", None)
        if b is not None and len(b):
            parts.append(b)
            ids.append(np.arange(len(b)))
        m = world.mover_circles
        if len(m):
            r = m[:, 2]
            parts.append(np.column_stack([m[:, 0] - r, m[:, 1] - r, np.zeros(len(m)),
                                          m[:, 0] + r, m[:, 1] + r, np.full(len(m), PERSON_HEIGHT)]))
            ids.append(np.full(len(m), LABEL_PERSON))
        if not parts:
            return np.zeros((0, 6)), np.zeros(0, dtype=int)
        boxes, ids = np.vstack(parts), np.concatenate(ids)
        # nearest point of each box footprint to the camera
        px = np.clip(ox, boxes[:, 0], boxes[:, 3]) - ox
        py = np.clip(oy, boxes[:, 1], boxes[:, 4]) - oy
        keep = px * px + py * py <= self.max_range ** 2
        # field-of-view wedge: keep a box if any footprint corner, or the box itself, is in front
        cx = np.stack([boxes[:, 0], boxes[:, 3], boxes[:, 0], boxes[:, 3]], 1) - ox
        cy = np.stack([boxes[:, 1], boxes[:, 1], boxes[:, 4], boxes[:, 4]], 1) - oy
        signed = (np.arctan2(cy, cx) - theta + np.pi) % (2 * np.pi) - np.pi
        ang = np.abs(signed)
        inside = (px == 0) & (py == 0)
        # corners left AND right of straight ahead, all in front: the box crosses the whole view
        across = (signed.min(axis=1) < 0) & (signed.max(axis=1) > 0) & (ang.max(axis=1) < np.pi / 2)
        keep &= inside | (ang <= self.hfov / 2 + 0.05).any(axis=1) | across | self._straddles(ang)
        return boxes[keep], ids[keep]

    @staticmethod
    def _straddles(ang):
        # a big box can cover the view with every corner outside the wedge (e.g. a wall right ahead)
        return (ang.min(axis=1) < np.pi / 2) & (ang.max(axis=1) >= np.pi / 2) | (ang.max(axis=1) - ang.min(axis=1) > 1.0)
