"""Generate and score local contacts for an articulated parallel-jaw gripper."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

if __package__:
    from .arm_reach import rotation_matrix
    from .grasp_actor import WRIST_TO_PAD
    from .grasp_parts import local_sites
    from .grocery_policy import RankedGroceryPolicy
else:
    from arm_reach import rotation_matrix
    from grasp_actor import WRIST_TO_PAD
    from grasp_parts import local_sites
    from grocery_policy import RankedGroceryPolicy


@dataclass
class Proposal:
    kind: str
    pad: np.ndarray
    rotation: np.ndarray
    width: float
    depth: float
    clearance: float = 0.
    position_error: float = 0.
    angle_error: float = 0.
    feasible: bool = True
    lift_roll: float = 0.
    insertion_penalty: float = 0.
    under_lip: bool = False

    @property
    def wrist(self):
        return self.pad - WRIST_TO_PAD * self.rotation[:,2]

    def summary(self):
        return {
            "part": self.kind, "pad_xyz": self.pad.tolist(), "jaw_axis": self.rotation[:,1].tolist(),
            "width_m": float(self.width), "depth_m": float(self.depth), "clearance_m": self.clearance,
            "forward": self.rotation[:,2].tolist(),
            "ik_position_m": self.position_error, "ik_rotation_rad": self.angle_error,
            "feasible": bool(self.feasible),
            "lift_roll_rad": self.lift_roll, "under_lip": self.under_lip,
            "insertion_penalty": self.insertion_penalty,
        }


def tool_rotation(yaw, pitch, roll):
    # Local +Z points from wrist to fingertips, local Y is the closing axis.
    return Rotation.from_euler("ZYZ", [yaw, math.pi/2+pitch, roll]).as_matrix()


def pad_section(vertices, faces, pad, rotation):
    """Clip the scan to the finite 50 x 110 mm pads in the wrist frame."""
    local = (vertices-pad) @ rotation
    triangles = local[faces]
    limits = ((0, .025), (2, .055))
    intersects = np.ones(len(faces), dtype=bool)
    for axis, extent in limits:
        intersects &= ((triangles[:,:,axis].min(1) <= extent) &
                       (triangles[:,:,axis].max(1) >= -extent))
    section = []
    for triangle in triangles[intersects]:
        polygon = list(triangle)
        for axis, extent in limits:
            for sign in (-1, 1):
                if not polygon:
                    break
                clipped = []
                previous = polygon[-1]
                for point in polygon:
                    a = extent-sign*previous[axis]
                    b = extent-sign*point[axis]
                    if (a >= 0) != (b >= 0):
                        clipped.append(previous + (point-previous)*(a/(a-b)))
                    if b >= 0:
                        clipped.append(point)
                    previous = point
                polygon = clipped
        section.extend(polygon)
    if not section:
        return 0., 0., 0.
    points = np.asarray(section)
    low, high = points[:,1].min(), points[:,1].max()
    return float(high-low), float((low+high)/2), float(np.ptp(points[:,0]))


def contact_sites(target, action, base_yaw, table_height, mixed=False):
    shape = target["collision_proxy"]
    center = np.array(target["initial_position"])
    orientation = target["initial_orientation_wxyz"]
    offset = np.array([.012*action[8], .012*action[9], .012*action[1]])
    if shape["shape"] == "compound":
        transform = rotation_matrix(orientation)
        for point, normal, width, kind in local_sites(shape):
            normal = transform @ normal
            angle = math.atan2(normal[1], normal[0])
            surface = center + transform @ point
            tangent = np.array([-normal[1],normal[0],0.])
            surface += .018*action[13]*tangent
            depth = min(.024, shape["height"]*.48) + .008*action[14]
            if mixed and kind == "rim" and shape["lip"]:
                # Place the outside pad below the 5 mm lip, with a different
                # inside insertion depth via the signed roll of the closing axis.
                for flip in (0., math.pi):
                    for tilt, cant in ((.40, -.10), (.51, .10), (.72, -.06), (.93, .08)):
                        yaw = angle-math.pi/2 + flip + .08*action[0]
                        pitch = tilt + .14*action[10]
                        roll = (.07*action[11] + cant*math.cos(flip))
                        rotation = tool_rotation(yaw, pitch, roll)
                        insertion = min(shape["height"]-width-.004, .026+.005*action[14])
                        pad = surface + .30*offset - .033*rotation[:,2]
                        pad[2] = (surface[2] + .055*math.sin(pitch) + .025*math.cos(pitch)
                                  - insertion + .002*action[1])
                        yield Proposal(kind, pad, rotation, width, insertion, under_lip=True)
            for flip, tilt in ((0.,1.22), (math.pi,1.22), (0.,.55), (math.pi,.55),
                               (0.,.34), (math.pi,.34), (0.,.20), (math.pi,.20)):
                yaw = angle-math.pi/2 + flip + .22*action[0]
                pitch = tilt + .28*action[10]
                rotation = tool_rotation(yaw, pitch, .28*action[11])
                # The pad extends 55 mm past its midpoint. Place its tip
                # inside the opening while keeping the palm above the lip.
                pad = surface + offset - .020*rotation[:,2]
                if kind != "handle":
                    pad[2] = surface[2] + .055*math.sin(pitch) + .023*math.cos(pitch) - depth + offset[2]
                else:
                    pad[2] = surface[2] + .022 + offset[2] - .012*action[14]
                yield Proposal(kind, pad, rotation, width, depth)
        return

    # Regular objects retain the pretrained approach and get nearby yaws.
    # An elongated object also exposes a band near either end.
    dims = shape["widths"]
    transform = rotation_matrix(orientation)
    vertices = center + np.asarray(shape["points"]) @ transform.T
    faces = np.asarray(shape["faces"])
    long_axis = transform[:,int(np.argmax(dims[:2]))]
    elongated = max(dims[:2]) > 1.4*min(dims[:2])
    sweep = .28 + .16*abs(action[0])
    yaws = [base_yaw, base_yaw-sweep, base_yaw+sweep, 0., .45, -.45]
    if elongated:
        major_yaw = math.atan2(long_axis[1], long_axis[0])
        yaws.extend([major_yaw, major_yaw+math.pi])
    for yaw in yaws:
        rotation = tool_rotation(yaw, .10+.24*action[10], .18*action[11])
        for fraction in ((0., -.26, .26) if elongated else (0.,)):
            pad = center + offset + long_axis * (fraction+.12*action[13])*max(dims[:2])
            pad[2] = max(table_height+.039, center[2]+min(.02, shape["height"]*.16)) + offset[2]-.01*action[14]
            width, correction, overlap = pad_section(vertices, faces, pad, rotation)
            if overlap < .003 or width < .003:
                continue
            # Center the local cross-section while preserving the actor's
            # intentional lateral offset. The far end may be much wider.
            pad += rotation[:,1]*(correction+offset @ rotation[:,1])
            yield Proposal("end" if fraction else "body", pad, rotation, width, overlap)


class PhysicalPolicy(RankedGroceryPolicy):
    action_names = ("yaw", "height", "transit_x", "transit_y", "clearance", "pregrasp",
                    "grip", "lift_height", "grasp_x", "grasp_y", "pitch", "roll", "posture",
                    "along_part", "depth", "approach_x", "approach_y", "approach_speed",
                    "close_speed", "lift_x", "lift_y", "lift_speed", "preshape", "lift_roll")
    scene_size = 47
    mixed = False

    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(self.scene_size, 64), nn.Tanh(), nn.Linear(64,len(self.action_names)))
        self.critic = nn.Sequential(nn.Linear(self.scene_size, 64), nn.Tanh(), nn.Linear(64,1))
        self.ranker = nn.Sequential(nn.Linear(self.scene_size+16, 64), nn.Tanh(), nn.Linear(64,1))
        self.log_std = nn.Parameter(torch.full((len(self.action_names),), -1.9))
        for network in (self.actor, self.ranker):
            nn.init.zeros_(network[-1].weight)
            nn.init.zeros_(network[-1].bias)

    def initialize_from(self, state):
        # The old value function and ranking scores predict attachment-based
        # rewards. Transfer the learned trajectory and the matching actor rows.
        self.base.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith("base.")})
        with torch.no_grad():
            self.actor[0].weight.zero_()
            for name, value in self.actor.state_dict().items():
                source = state["actor."+name]
                value[tuple(slice(0,n) for n in source.shape)].copy_(source)

    @staticmethod
    def prior_observation(obs):
        # The frozen trajectory and the transferred actor were trained with
        # the start wrist 19 cm below our collision-free clearance pose.
        prior = obs.clone()
        prior[15] -= .19
        return prior

    def features(self, obs, objects):
        target = next(o for o in objects if o["is_target"])
        hull = target["collision_proxy"]
        extra = [hull.get("wall",0.)/.01, float(bool(hull.get("handle"))),
                 float(hull.get("rectangular",False)), target["mass_kg"]/.3,
                 target["friction"], hull["footprint_radius"]/.1]
        return torch.cat((super().features(self.prior_observation(obs),objects), obs.new_tensor(extra)))

    def propose(self, obs, objects, action, features, table_height, reach):
        base = self.base(self.prior_observation(obs)).detach().numpy()
        base[0,:7] = obs[13:].numpy()
        forward = rotation_matrix(base[8,3:7])[:,2]
        yaw = math.atan2(forward[1],forward[0]) + 1.3*action[0]
        target = next(o for o in objects if o["is_target"])
        center = np.asarray(target["initial_position"])
        sites = list(contact_sites(target, action, yaw, table_height, self.mixed))
        if not sites:
            sites = [Proposal("body", center, tool_rotation(yaw,0,0), 2*target["collision_proxy"]["radius"], 0.)]
        wrists = np.stack([s.wrist for s in sites])
        rotations = np.stack([s.rotation for s in sites])
        poses = np.column_stack((wrists, np.roll(Rotation.from_matrix(rotations).as_quat(),1,axis=1)))
        upward = np.array([.04*action[15], .04*action[16], .10+.035*action[5]])
        lifted = np.array([.045*action[19], .045*action[20], .14+.018*action[7]])
        # A hanging dish loads the pinch with a moment about the tool axis.
        # Let the wrist roll with it while lifting. Rotation about local Z
        # keeps the pad midpoint on the desired lift line.
        for site in sites:
            lever = (site.pad-center) @ site.rotation[:,1]
            bias = np.clip(lever*6.,-.52,.52) if site.kind in ("rim","edge") else 0.
            site.lift_roll = float(bias+.65*action[23])
        if self.mixed and target["collision_proxy"].get("lip"):
            screen_lip(sites, target, upward, action)
        rolls = Rotation.from_rotvec([[0., 0., s.lift_roll] for s in sites]).as_matrix()
        goals = np.tile(poses,(3,1))
        goals[len(sites):2*len(sites),:3] += upward
        goals[2*len(sites):,:3] += lifted
        goals[2*len(sites):,3:7] = np.roll(Rotation.from_matrix(rotations @ rolls).as_quat(),1,axis=1)
        if self.mixed and target["collision_proxy"].get("lip"):
            # Rank for some headroom when the dish swings below the wrist.
            raised = goals[2*len(sites):].copy()
            raised[:,2] += min(.065, .55*target["collision_proxy"]["radius"])
            extra_pos, extra_rot = reach.errors(raised)
            for site, penalty in zip(sites, extra_pos+.08*extra_rot):
                site.insertion_penalty += float(min(.035, penalty))
        linear, angular = reach.errors(goals)
        linear = linear.reshape(3,-1).max(0)
        angular = angular.reshape(3,-1).max(0)
        # Compare local tool clearance through descent and along the lift.
        sweep = wrists[:,None,:] + rotations[:,None,:,2]*np.linspace(0,.29,7)[None,:,None]
        sweep = np.concatenate((sweep, sweep+upward/2, sweep+upward, sweep+lifted),1)
        clearance = np.full(len(sites), .25)
        for obj in objects:
            if obj["is_target"]:
                continue
            delta = sweep - obj["initial_position"]
            hull = obj["collision_proxy"]
            xy = np.linalg.norm(delta[:,:,:2],axis=2) - hull["footprint_radius"] - .045
            z = abs(delta[:,:,2]) - hull["height"]/2 - .025
            clearance = np.minimum(clearance,np.maximum(xy,z).min(1))

        def cost(site):
            residual = site.position_error + .1*site.angle_error
            # A shallow descent catches the back of the inner pad on the lip.
            tilt_cost = .08*max(0., .33+site.rotation[2,2]) if site.kind in ("rim", "edge") else 0.
            return (not site.feasible, residual + site.insertion_penalty + max(0., .025-site.clearance) + tilt_cost
                    + .035*abs(math.atan2(site.rotation[1,2],site.rotation[0,2]))
                    + .04*np.linalg.norm(site.wrist[:2]))

        for i, site in enumerate(sites):
            site.position_error = float(linear[i])
            site.angle_error = float(angular[i])
            site.clearance = float(clearance[i])
            site.feasible = (site.width <= .086 and site.depth > 0 and linear[i] < .035
                             and angular[i] < .20 and clearance[i] > -.04)
        sites.sort(key=cost)
        chosen = []
        for site in sites:
            if any(np.linalg.norm(site.pad-other.pad) < .012 and
                   np.linalg.norm(site.rotation-other.rotation) < .24 for other in chosen):
                continue
            chosen.append(site)
            if len(chosen) == 3:
                break
        if self.mixed and any(s.under_lip for s in sites):
            # Compare a deeper hook with a standard grasp on the same scene.
            for hook in (True, False):
                if not any(s.under_lip == hook and s.feasible for s in chosen):
                    option = next((s for s in sites if s.under_lip == hook and s.feasible), None)
                    if option is not None:
                        chosen[-1] = option
        # Reserve a comparison for a reachable handle or narrow end when
        # three similar rim or body poses would otherwise crowd it out.
        for kind in ("handle", "end"):
            option = next((s for s in sites if s.feasible and s.kind == kind), None)
            if option is not None and not any(s.kind == kind for s in chosen):
                chosen[-1] = option
        # A layout can have fewer than three reachable grips. Keep the
        # remaining failed proposals as explicit preflight outcomes.
        while len(chosen) < 3:
            chosen.append(sites[len(chosen) % len(sites)])
        descriptors = []
        paths = []
        for site in chosen:
            relative = (site.pad-center)/.1
            local = [*relative, *site.rotation[:,1], *site.rotation[:,2], site.width/.088,
                     site.depth/.03, site.clearance/.1, site.position_error/.02, site.angle_error/.1,
                     float(site.kind in ("rim","edge")), float(site.kind=="handle")]
            descriptors.append(torch.cat((features,obs.new_tensor(local).clamp(-5,5))))
            paths.append(self.trajectory(base,site,action,upward,lifted))
        return chosen, paths, torch.stack(descriptors)

    def trajectory(self, base, site, action, upward, lifted):
        path = base.copy()
        path[2,:3] += [.04*action[2],.04*action[3],.04*action[4]]
        path[2,2] = np.clip(path[2,2],path[0,2],path[0,2]+.025)
        path[1:3,3:7] = path[0,3:7]
        path[1,:3] = (path[0,:3]+path[2,:3])/2
        quat = np.roll(Rotation.from_matrix(site.rotation).as_quat(),1)
        if quat @ path[2,3:7] < 0:
            quat = -quat
        path[4:,3:7] = quat
        midpoint = 3*path[2,3:7]+quat
        path[3,3:7] = midpoint/np.linalg.norm(midpoint)
        path[4,:3] = site.wrist + upward + [0,0,.022+.015*action[4]]
        path[3,:3] = (path[2,:3]+path[4,:3])/2
        path[6,:3] = site.wrist + upward
        path[5,:3] = (path[4,:3]+path[6,:3])/2
        path[7,:3] = site.wrist + upward/2
        path[8:10,:3] = site.wrist
        path[10,:3] = site.wrist + lifted*.45
        path[11,:3] = site.wrist + lifted
        for i, fraction in ((10,.42),(11,1.)):
            rot = site.rotation @ Rotation.from_rotvec([0.,0.,fraction*site.lift_roll]).as_matrix()
            path[i,3:7] = np.roll(Rotation.from_matrix(rot).as_quat(),1)
        path[:9,7] = np.clip(site.width/2+.021+.009*action[22], .012, .044)
        path[9:,7] = np.clip(site.width/2-.004+.003*action[6], 0., .043)
        return torch.from_numpy(path)

    def plan(self, obs, objects, *, table_height, reach):
        features = self.features(obs,objects)
        action = self.actor(features).tanh().detach().numpy()
        sites, paths, desc = self.propose(obs,objects,action,features,table_height,reach)
        index = self.choose(sites,desc)
        if not sites[index].feasible:
            raise ValueError("No reachable grasp found for this target")
        return paths[index]

    def choose(self, sites, descriptors):
        scores = self.ranker(descriptors).squeeze(-1)
        scores = scores.masked_fill(torch.tensor([not s.feasible for s in sites]), -torch.inf)
        best = int(scores.argmax())
        return best if float(scores[best]-scores[0]) > .05 else 0


def screen_lip(sites, target, upward, action):
    """Estimate interference of open pads with the polygonal lip during descent."""
    hull = target["collision_proxy"]
    # Sample the inner and outer edges and the middle of the lip facets.
    theta = np.arange(12)*math.tau/12
    vertices = np.stack((np.cos(theta),np.sin(theta)), axis=1)
    xy = np.concatenate([vertices*(1-t)+np.roll(vertices, -1, axis=0)*t
                         for t in (0., .25, .5, .75)])
    ring = np.concatenate([xy*r for r in (hull["radius"]-hull["wall"],
                                          hull["radius"], hull["radius"]+hull["lip"])])
    rim = np.column_stack((ring, np.full(len(ring), hull["height"]/2-.0025)))
    rim = rim @ rotation_matrix(target["initial_orientation_wxyz"]).T + target["initial_position"]
    rotations = np.stack([s.rotation for s in sites])
    pads = np.stack([s.pad for s in sites])
    gap = np.clip(hull["wall"]/2+.021+.009*action[22], .012, .044)
    interference = np.zeros(len(sites))
    for fraction in (0., .08, .16, .24, .32):
        local = np.abs((rim[None,:,:]-pads[:,None,:]-fraction*upward) @ rotations)
        overlap = np.minimum(np.minimum(.027-local[:,:,0], .057-local[:,:,2]),
                             .007-np.abs(local[:,:,1]-gap-.005))
        interference = np.maximum(interference, overlap.max(axis=1))
    for site, overlap in zip(sites, interference):
        site.insertion_penalty = float(6*overlap)
        # Keep a smaller initial roll on deeper grips to avoid peeling off the lip.
        if site.under_lip:
            site.lift_roll *= .55


class MixedPolicy(PhysicalPolicy):
    mixed = True

    def initialize_from(self, state):
        # The physical checkpoint already has the 24-action actor and contact ranker.
        self.load_state_dict(state, strict=True)
