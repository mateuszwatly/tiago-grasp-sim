"""Shared gripper geometry and scene features."""
import math

import torch


WRIST_TO_PAD = 0.241575  # metres along wrist +Z


def scene_observation(objects):
    """Use only the initial local scene geometry. Object order is immaterial."""
    target = next(obj for obj in objects if obj["is_target"])
    x, y, z = target["initial_position"]
    proxy = target["collision_proxy"]
    radius = proxy["radius"]
    features = [x, y, z, radius, proxy.get("height", 2 * radius)]
    clutter_xy = [o["initial_position"][:2] for o in objects if not o["is_target"]]
    for i in range(8):
        angle = i * math.tau / 8
        wx = x - WRIST_TO_PAD * math.cos(angle)
        wy = y - WRIST_TO_PAD * math.sin(angle)
        features.append(min((math.hypot(wx - ox, wy - oy) for ox, oy in clutter_xy), default=1.0))
    return torch.tensor(features, dtype=torch.float32)
