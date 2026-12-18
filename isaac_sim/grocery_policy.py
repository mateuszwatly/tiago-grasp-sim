"""Scene-conditioned residual actions on the pretrained TIAGo wrist path."""
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal

if __package__:
    from .grasp_path import GraspPathPolicy
else:
    from grasp_path import GraspPathPolicy


def rotate(points, quaternion):
    w, *xyz = quaternion
    v = np.asarray(xyz)
    cross = 2 * np.cross(v, points)
    return points + w * cross + np.cross(v, cross)


class GroceryPolicy(nn.Module):
    """Common scene features and action distribution for the physical policy."""
    def __init__(self):
        super().__init__()
        self.base = GraspPathPolicy().requires_grad_(False)

    def features(self, obs, objects):
        target = next(o for o in objects if o["is_target"])
        xyz = np.asarray(target["initial_position"])
        hull = target["collision_proxy"]
        axis = rotate(np.array([1.,0.,0.]), target["initial_orientation_wxyz"])
        yaw = math.atan2(axis[1], axis[0])
        extra = [math.cos(2*yaw), math.sin(2*yaw), (max(hull["widths"][:2])-.08)/.05,
                 (hull["height"]-.09)/.07, (len(objects)-4)/3]
        clutter = [o for o in objects if not o["is_target"]]
        for i in range(8):
            wrist = xyz[:2] - .241575*np.array([math.cos(i*math.pi/4), math.sin(i*math.pi/4)])
            nearby = [(np.linalg.norm(wrist-o["initial_position"][:2])-o["collision_proxy"]["footprint_radius"],
                       o["initial_position"][2]+o["collision_proxy"]["height"]/2-xyz[2]) for o in clutter]
            gap, top = min(nearby, default=(.5, 0.))
            extra.extend((gap/.2, top/.12))
        normalized = (obs-self.base.obs_mean)/self.base.obs_scale
        return torch.cat((normalized, obs.new_tensor(extra))).clamp(-5,5)

    def distribution(self, features):
        return Independent(Normal(self.actor(features), self.log_std.clamp(-2.8, .2).exp()), 1)

    @classmethod
    def load(cls, checkpoint):
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["spec"]["version"] not in (3, 4, 5):
            raise ValueError("Expected physical or mixed grasp weights")
        if __package__:
            from .physical_policy import MixedPolicy
        else:
            from physical_policy import MixedPolicy
        model = MixedPolicy()
        model.initialize_from(state["model"])
        return model.eval()
