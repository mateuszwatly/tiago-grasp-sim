"""Scene-conditioned residual actions on the pretrained TIAGo wrist path."""
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal

if __package__:
    from .grasp_path import GraspPathPolicy, wrist_to_pad_vector
else:
    from grasp_path import GraspPathPolicy, wrist_to_pad_vector


def rotate(points, quaternion):
    w, *xyz = quaternion
    v = np.asarray(xyz)
    cross = 2 * np.cross(v, points)
    return points + w * cross + np.cross(v, cross)


def enclosure_section(collision, orientation, separation, midpoint_offset):
    """Project the convex scan section within the finger pad's 5 cm vertical band."""
    vertices = rotate(np.asarray(collision["points"]), orientation)
    lo, hi = midpoint_offset[2] + np.array([-.025, .025])
    z = vertices[:, 2]
    overlap = min(hi, z.max()) - max(lo, z.min())
    axis = np.asarray(separation[:2], dtype=float)
    length = np.linalg.norm(axis)
    if overlap <= 0 or length < 1e-8:
        return 0., 1., float(overlap)
    triangles = vertices[np.asarray(collision["faces"])]
    a = triangles.reshape(-1, 3)
    b = np.roll(triangles, 1, axis=1).reshape(-1, 3)
    section = [vertices[(z >= lo) & (z <= hi)]]
    for plane in (lo, hi):
        crossing = (a[:, 2] < plane) != (b[:, 2] < plane)
        start = a[crossing]
        delta = b[crossing] - start
        section.append(start + delta * ((plane-start[:, 2])/delta[:, 2])[:, None])
    axis = axis / length
    basis = np.stack((axis, [-axis[1], axis[0]]), axis=1)
    xy = np.concatenate(section)[:, :2] @ basis
    center = (xy.max(0) + xy.min(0))/2
    error = np.linalg.norm(midpoint_offset[:2] @ basis - center)
    return float(np.ptp(xy[:, 0])), float(error), float(overlap)


class GroceryPolicy(nn.Module):
    """The bounded action adjusts yaw, height, transit XY, clearance, grip and lift."""
    def __init__(self):
        super().__init__()
        self.base = GraspPathPolicy().requires_grad_(False)
        self.actor = nn.Sequential(nn.Linear(41, 64), nn.Tanh(), nn.Linear(64, 8))
        self.critic = nn.Sequential(nn.Linear(41, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((8,), -.95))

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

    def plan(self, obs, objects, latent=None, yaw_offset=0.):
        """Return [12,8] with the same frame and column convention as GraspPathPolicy."""
        if latent is None:
            latent = self.actor(self.features(obs, objects))
        yaw, height, dx, dy, transit, pregrasp, grip, lift = latent[:8].tanh().unbind(-1)
        path = self.base(obs).clone()
        q = path[:,3:7].clone()
        pad = path[:,:3] + wrist_to_pad_vector(q)
        target = next(o for o in objects if o["is_target"])
        center = obs[:3]
        hull = target["collision_proxy"]
        # Apply yaw about each pad midpoint. Rotating about the wrist would
        # sweep the grasp off the target by the 24 cm tool offset.
        half_angle = (1.3*yaw + yaw_offset).clamp(-1.3,1.3) * .5 * obs.new_tensor([0,0,0,.5,1,1,1,1,1,1,1,1])
        c,s = half_angle.cos(), half_angle.sin()
        w,x,y,z = q.unbind(-1)
        q = torch.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w), -1)
        blend = obs.new_tensor([0, .4, 1, 1, .7, .35, 0, 0, 0, 0, 0, 0])
        pad[:,0] += .075 * dx * blend
        pad[:,1] += .075 * dy * blend
        pad[:,2] += .07 * transit * blend
        pad[5:8,2] += pregrasp * obs.new_tensor([.022, .045, .022])
        high = center[2] + min(.04, hull["height"]*.4)
        correction = (high - pad[8,2]).clamp(max=0) + .025*height
        pad[7:,2] += correction * obs.new_tensor([.5,1,1,1,1])
        pad[10:,2] += lift * obs.new_tensor([.009,.018])
        if latent.numel() > 8:
            lateral_x, lateral_y, pitch, roll = latent[8:12].tanh()
            blend = obs.new_tensor([0,0,0,0,0,.25,.5,.75,1,1,1,1])
            pad[:,0] += .035 * lateral_x * blend
            pad[:,1] += .035 * lateral_y * blend
            # Local wrist pitch and roll, pivoting about the pad midpoint.
            for axis, angle in ((1, pitch*.35), (2, roll*.45)):
                half = angle * blend / 2
                vector = torch.zeros_like(q[:,1:])
                vector[:,axis] = half.sin()
                scalar = q[:,:1]*half.cos()[:,None] - (q[:,1:]*vector).sum(-1, keepdim=True)
                xyz = q[:,:1]*vector + q[:,1:]*half.cos()[:,None] + torch.linalg.cross(q[:,1:],vector)
                q = torch.cat((scalar,xyz),dim=-1)
        path[:,:3] = pad-wrist_to_pad_vector(q)
        path[:,3:7] = q
        if latent.numel() > 8:
            axis = rotate(np.array([0.,1.,0.]), q[8].detach().cpu().numpy())
        else:
            forward = wrist_to_pad_vector(q[8]).detach().cpu().numpy()
            axis = [-forward[1],forward[0]]
        diameter, _, overlap = enclosure_section(hull, target["initial_orientation_wxyz"],
            axis, (pad[8]-center).detach().cpu().numpy())
        if overlap <= 0:
            diameter = 2 * hull["radius"]
        path[9:,7] = (.5*diameter + .005 + .009*grip).clamp(.004, .044)
        return path

    @classmethod
    def load(cls, checkpoint):
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state.get("spec", {}).get("version") == 4:
            if __package__:
                from .physical_policy import MixedPolicy
            else:
                from physical_policy import MixedPolicy
            model = MixedPolicy()
        elif state.get("spec", {}).get("version") == 3:
            if __package__:
                from .physical_policy import PhysicalPolicy
            else:
                from physical_policy import PhysicalPolicy
            model = PhysicalPolicy()
        elif "ranker.0.weight" in state["model"]:
            model = RankedGroceryPolicy()
        else:
            model = GroceryPolicy()
        model.load_state_dict(state["model"])
        return model.eval()


class RankedGroceryPolicy(GroceryPolicy):
    """Compare approach angles with the same sampled wrist and arm controls."""

    yaw_offsets = (0., -1.05, 1.05)

    def __init__(self):
        super().__init__()
        self.actor[-1] = nn.Linear(64, 13)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        # Begin the five new residuals near the verified grasp (about 4 mm
        # of lateral exploration); PPO can widen them during training.
        self.log_std = nn.Parameter(torch.cat((torch.full((8,), -.95), torch.full((5,), -2.1))))
        self.ranker = nn.Sequential(nn.Linear(46, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.zeros_(self.ranker[-1].weight)
        nn.init.zeros_(self.ranker[-1].bias)

    def initialize_from(self, state):
        weights = self.state_dict()
        for key, value in state.items():
            if key in ("actor.2.weight", "actor.2.bias", "log_std"):
                weights[key][:len(value)].copy_(value)
            else:
                weights[key].copy_(value)
        self.load_state_dict(weights)

    def candidates(self, obs, objects, latent, features):
        paths, descriptors = [], []
        target = next(o for o in objects if o["is_target"])
        for offset in self.yaw_offsets:
            path = super().plan(obs, objects, latent, offset)
            wrist = path[3:9,:3]
            pads = wrist + wrist_to_pad_vector(path[3:9,3:7])
            # Sample swept tool segments between successive approach waypoints.
            tool = torch.lerp(wrist[:,None,:], pads[:,None,:], obs.new_tensor([0,.5,1])[None,:,None])
            sweep = torch.cat((tool, (tool[:-1]+tool[1:])/2)).reshape(-1,3)
            clearance = .5
            for obj in objects:
                if obj["is_target"]:
                    continue
                center = obs.new_tensor(obj["initial_position"])
                hull = obj["collision_proxy"]
                horizontal = (sweep[:,:2]-center[:2]).norm(dim=1)-hull["footprint_radius"]-.045
                vertical = (sweep[:,2]-center[2]).abs()-hull["height"]/2-.025
                clearance = min(clearance,float(torch.maximum(horizontal, vertical).min()))
            axis = rotate(np.array([0.,1.,0.]), path[8,3:7].detach().cpu().numpy())
            width, error, _ = enclosure_section(target["collision_proxy"],target["initial_orientation_wxyz"],
                axis, (pads[-1]-obs[:3]).detach().cpu().numpy())
            reach = float(wrist[:,:2].norm(dim=1).max())
            yaw = float((1.3 * latent[0].tanh() + offset).clamp(-1.3, 1.3))
            geometry = obs.new_tensor([yaw,clearance/.1,reach,width/.088,error/.012]).clamp(-5,5)
            descriptors.append(torch.cat((features,geometry)))
            paths.append(path)
        return torch.stack(paths), torch.stack(descriptors)

    def plan(self, obs, objects, latent=None):
        features = self.features(obs, objects)
        paths, descriptors = self.candidates(obs,objects,self.actor(features) if latent is None else latent,features)
        return paths[self.preferred_candidate(descriptors)]

    def preferred_candidate(self, descriptors):
        scores = self.ranker(descriptors).squeeze(-1)
        # Keep the pretrained approach when estimated returns are nearly tied.
        best = int(scores.argmax())
        return best if float(scores[best]-scores[0]) > .15 else 0
