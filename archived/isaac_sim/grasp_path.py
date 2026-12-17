"""One-shot prediction of a phase-ordered TIAGo wrist path in scene-local coordinates."""
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .grasp_actor import WRIST_TO_PAD, scene_observation
else:
    from grasp_actor import WRIST_TO_PAD, scene_observation


MOTION_PHASES = ("clearance", "overhead", "pregrasp", "approach", "lift")
PATH_STAGES = ("start", "clearance_mid", "clearance", "overhead_mid", "overhead",
               "pregrasp_mid", "pregrasp", "approach_mid", "approach", "close",
               "lift_mid", "lift")
CLOSE_ROW = PATH_STAGES.index("close")
MOTION_ROWS = tuple(i for i in range(1, len(PATH_STAGES)) if i != CLOSE_ROW)
OUTPUT_DIM = 7 * len(MOTION_ROWS) + 1  # wrist poses and one closure command


def canonical_quaternion(q):
    unit = F.normalize(q, dim=-1)
    return torch.where(unit[..., :1] < 0, -unit, unit)


def path_observation(objects, initial_wrist_pose):
    """Concatenate 13 scene geometry values and measured local wrist XYZ + WXYZ."""
    start = torch.as_tensor(initial_wrist_pose, dtype=torch.float32)
    if start.shape != (7,):
        raise ValueError("Expected one wrist pose with seven values (XYZ and WXYZ)")
    return torch.cat((scene_observation(objects).to(start.device), start[:3], canonical_quaternion(start[3:])))


def wrist_to_pad_vector(q):
    # Wrist +Z in the scene frame, scaled by the fixed wrist-to-pad offset.
    w, x, y, z = q.unbind(-1)
    return WRIST_TO_PAD * torch.stack((2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y)), -1)


class GraspPathPolicy(nn.Module):
    """forward([...,20]) returns [...,12,8] with local wrist XYZ, unit WXYZ and finger metres."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20, 64), nn.Tanh(), nn.Linear(64, 64),
                                 nn.Tanh(), nn.Linear(64, OUTPUT_DIM))
        self.register_buffer("obs_mean", torch.zeros(20))
        self.register_buffer("obs_scale", torch.ones(20))
        self.register_buffer("label_mean", torch.zeros(OUTPUT_DIM))
        self.register_buffer("label_scale", torch.ones(OUTPUT_DIM))
        # Reference translations for the ten motion rows. The model learns
        # offsets from these origins, including every phase's vertical profile.
        self.register_buffer("target_weight", torch.tensor([0, 0, .5, 1, 1, 1, 1, 1, 1, 1])[:, None])

    def pad_origins(self, obs):
        initial_pad = obs[..., 13:16] + wrist_to_pad_vector(obs[..., 16:20])
        return torch.lerp(initial_pad.unsqueeze(-2), obs[..., None, :3], self.target_weight)

    def encode_labels(self, obs, path):
        poses = path[..., MOTION_ROWS, :]
        q = canonical_quaternion(poses[..., 3:7])
        pad_offset = poses[..., :3] + wrist_to_pad_vector(q) - self.pad_origins(obs)
        values = torch.cat((pad_offset, q), -1).flatten(-2)
        return torch.cat((values, path[..., CLOSE_ROW, 7:8]), -1)

    def normalized_prediction(self, obs):
        return self.net((obs - self.obs_mean) / self.obs_scale)

    def forward(self, obs):
        prediction = self.normalized_prediction(obs) * self.label_scale + self.label_mean
        poses = prediction[..., :-1].unflatten(-1, (len(MOTION_ROWS), 7))
        q = canonical_quaternion(poses[..., 3:])
        xyz = self.pad_origins(obs) + poses[..., :3] - wrist_to_pad_vector(q)
        motion = torch.cat((xyz, q), -1)
        # During closure the controller holds the approach pose. The last two
        # motion rows execute the lift with the learned finger position.
        full = torch.cat((obs[..., None, 13:20], motion[..., :8, :],
                          motion[..., 7:8, :], motion[..., 8:, :]), -2)
        closed = prediction[..., -1:].clamp(0, .044)
        finger = torch.cat((torch.full_like(full[..., :CLOSE_ROW, 0], .044),
                            closed.expand_as(full[..., CLOSE_ROW:, 0])), -1)
        return torch.cat((full, finger.unsqueeze(-1)), -1)

    @classmethod
    def load(cls, checkpoint):
        model = cls()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        return model.eval()
