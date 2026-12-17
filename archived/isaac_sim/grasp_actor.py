"""One continuous grasp action per scene, executed by the TIAGo Cartesian controller."""
import math

import torch
from torch import nn
from torch.distributions import Independent, Normal


WRIST_TO_PAD = 0.241575  # metres along wrist +Z
ACTION_NAMES = ("approach_yaw_rad", "height_above_target_m", "finger_joint_m")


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


class GraspActor(nn.Module):
    """forward returns a mean in normalized action space for BC or policy gradients."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(13, 32), nn.Tanh(), nn.Linear(32, 32),
                                 nn.Tanh(), nn.Linear(32, 3))
        self.log_std = nn.Parameter(torch.full((3,), -0.7))
        self.register_buffer("obs_mean", torch.zeros(13))
        self.register_buffer("obs_scale", torch.ones(13))
        self.register_buffer("act_mean", torch.zeros(3))
        self.register_buffer("act_scale", torch.ones(3))

    def forward(self, observation):
        return self.net((observation - self.obs_mean) / self.obs_scale)

    def distribution(self, observation):
        return Independent(Normal(self(observation), self.log_std.exp()), 1)

    def decode(self, action):
        """Decode a mean or Gaussian sample into the simulator's physical units."""
        yaw, height, finger = (self.act_mean + action * self.act_scale).unbind(-1)
        return torch.stack((yaw, height.clamp(-0.02, 0.08), finger.clamp(0, 0.044)), dim=-1)

    @classmethod
    def load(cls, checkpoint):
        model = cls()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return model.eval()
