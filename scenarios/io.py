"""World <-> JSON serialisation (scenarios, recorded episodes)."""
import numpy as np

from environment.world import World


def world_to_dict(w):
    """Lossless (full float precision) so a saved world re-simulates bit-for-bit."""
    d = {
        "width": float(w.width), "height": float(w.height),
        "rects": np.asarray(w.static_rects, dtype=float).tolist(),
        "timed": np.asarray(w.timed, dtype=float).tolist(),
        "movers": np.asarray(w.movers, dtype=float).tolist(),
        "mover_radius": float(w.mover_radius),
        "start": [float(v) for v in w.start],
        "goal": [float(v) for v in w.goal],
    }
    if getattr(w, "has_boxes", False):
        d.update(boxes=np.asarray(w.boxes, dtype=float).tolist(), materials=list(w.materials),
                 labels=list(w.labels), body_height=w.body_height, lidar_height=w.lidar_height)
    if getattr(w, "rooms", None):
        d["rooms"] = [dict(r) for r in w.rooms]
    if getattr(w, "target", None):
        d["target"] = dict(w.target)
    if getattr(w, "place", None):
        d["place"] = dict(w.place)
    if getattr(w, "mover_routes", None):
        d["mover_routes"] = [[list(p) for p in r] for r in w.mover_routes]
    if getattr(w, "mover_yields", None) is not None:
        d["mover_yields"] = [bool(v) for v in w.mover_yields]
    return d


def world_from_dict(d):
    w = World(d["width"], d["height"], d.get("rects", []), tuple(d["start"]), tuple(d["goal"]),
                 movers=np.asarray(d.get("movers", []), dtype=np.float64).reshape(-1, 4),
                 mover_radius=d.get("mover_radius", 0.2), timed=d.get("timed") or None,
                 boxes=d.get("boxes"), materials=d.get("materials"), labels=d.get("labels"),
                 body_height=d.get("body_height", 0.22), lidar_height=d.get("lidar_height", 0.18))
    w.rooms = [dict(r) for r in d.get("rooms", [])]
    w.target = dict(d["target"]) if d.get("target") else None
    w.place = dict(d["place"]) if d.get("place") else None
    w.mover_routes = [[tuple(p) for p in r] for r in d["mover_routes"]] if d.get("mover_routes") else None
    w.mover_yields = [bool(v) for v in d["mover_yields"]] if d.get("mover_yields") is not None else None
    return w
