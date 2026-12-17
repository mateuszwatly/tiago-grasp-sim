"""Train local grasp selection and arm motion using finger contact in Isaac Sim."""
import json
import math
import random

from train_grocery_rl import GroceryTraining, main, sim
from arm_reach import ArmReach, rotation_matrix
from grasp_parts import dishware
from grasp_actor import WRIST_TO_PAD
from grasp_path import PATH_STAGES, path_observation, wrist_to_pad_vector
from physical_policy import PhysicalPolicy
from pxr import PhysxSchema, UsdPhysics, UsdShade
import numpy as np
import torch


STAGES = (
    (0, ("apple", "orange", "tomato_soup_can")),
    (32, ("mustard_bottle", "lemon", "pear", "plum", "banana", "potted_meat_can")),
    (72, ("small_bowl", "bowl", "large_bowl", "cup")),
    (126, ("mug", "pan")),
    (178, ("plate", "tray", "open_box", "gelatin_box")),
    (226, ("cracker_box", "strawberry", "master_chef_can", "pudding_box")),
    (284, ("deep_bowl", "wide_mug")),
)
DIAGNOSTIC = ("bowl", "apple", "mug", "pan", "tray", "plate", "large_bowl", "tomato_soup_can")
SELECTION = ("bowl", "apple", "mug", "orange", "pan", "plate", "tray", "cup",
             "large_bowl", "wide_plate", "wide_tray", "open_box", "lemon", "pear", "peach", "sugar_box")


class PhysicalTraining(GroceryTraining):
    version = 3
    policy_type = PhysicalPolicy
    held_out = ("peach", "sugar_box", "wide_plate", "wide_tray")

    def task_spec(self):
        return {"start_stage": sim.args.start_stage, "actions": self.policy.action_names,
                "curriculum": STAGES, "diagnostic": DIAGNOSTIC, "selection": SELECTION,
                "dishware": dishware()}

    def __init__(self):
        super().__init__()
        # Reset at the measured clearance posture. The dataset's low starting
        # wrist can intersect a large dish or close around a mug during reset.
        self.config.update(physical_grasps=True, phase_timeout_steps=200,
                           arm_reset=[.154, .268, -1.927, 2.212, 2.067, .914, 1.46])
        self.object_assets.update(dishware())
        self.material = None
        self.session_dir.joinpath("physical.json").write_text(json.dumps({
            **self.task_spec(), "stages": self.run_spec["curriculum"],
            "assets": dishware(), "actions": self.policy.action_names, "controller": self.config,
        }, indent=2))

    def select_target(self, rng, groceries):
        progress = STAGES[sim.args.start_stage-1][0] + self.update_number
        self.stage_index = max(i for i, (start, _) in enumerate(STAGES) if progress >= start)
        if self.evaluating:
            # Reserve seeds retain the identity at the original panel slot.
            slot = self.trial_id % 100_000_000
            if slot < self.run_spec["selection_start"]:
                return DIAGNOSTIC[(slot-10_000_000) % len(DIAGNOSTIC)]
            return SELECTION[(slot-self.run_spec["selection_start"]) % len(SELECTION)]
        stage = self.stage_index
        if stage and rng.random() < (.75 if stage >= 5 else .35):
            stage = rng.randrange(stage)
        return rng.choice(STAGES[stage][1])

    def adjust_layout(self, target, rng, x, y, height, count):
        difficulty = 5 if self.evaluating else self.stage_index
        if difficulty < 5:
            count = min(count, 1 + difficulty)
            x, y = rng.uniform(.63,.73), rng.uniform(-.10,.10)
            height = rng.uniform(.535,.565)
        if self.evaluating and self.trial_id < 50_000_000:
            x, y, height, count = .685, -.025, .55, 1
        radius = self.object_assets[target]["collision"]["footprint_radius"]
        x = np.clip(x, .45+radius, 1.07-radius)
        return float(x), y, height, count

    def configure_physics(self):
        record = self.episode_records[0]
        obj = record["target"]
        rng = random.Random(record["seed"]+519)
        spread = .25 if self.evaluating or self.stage_index == 6 else .08
        obj["mass_kg"] = self.object_assets[obj["type"]]["mass_kg"] * rng.uniform(1-spread,1+spread)
        obj["friction"] = rng.uniform(.65,1.15) if self.evaluating or self.stage_index == 6 else .95
        body = self.stage.GetPrimAtPath(self.env_paths[0]+"/objects/slot_0")
        UsdPhysics.MassAPI(body).GetMassAttr().Set(obj["mass_kg"])
        if self.material is None:
            self.material = UsdShade.Material.Define(self.stage, "/World/target_material")
            rubber = UsdShade.Material.Define(self.stage, "/World/pad_material")
            pad = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
            pad.CreateStaticFrictionAttr(1.35)
            pad.CreateDynamicFrictionAttr(1.15)
            UsdShade.MaterialBindingAPI.Apply(body).Bind(self.material, materialPurpose="physics")
            for prim in self.stage.Traverse():
                if str(prim.GetPath()).endswith("finger_link/box"):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(rubber, materialPurpose="physics")
            physics = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
            physics.CreateSolverPositionIterationCountAttr(16)
            physics.CreateSolverVelocityIterationCountAttr(4)
        material = UsdPhysics.MaterialAPI.Apply(self.material.GetPrim())
        material.CreateStaticFrictionAttr(obj["friction"])
        material.CreateDynamicFrictionAttr(.88*obj["friction"])

    def configure_batch(self, ids):
        self.tracking = False
        self.grasped = False
        self.contact_trace = []
        self.max_slip = 0.
        self.highest = 0.
        self.wrong_lift = False
        self.attempts = []
        self.stable = False
        self.held = False
        self.transported = False
        self.drop = False
        self.approached = False
        self.best_force = 0.
        self.extra_lift = 0.
        self.peak_tilt = 0.
        self.config["max_control_step_m"] = .01
        super().configure_batch(ids)

    def forces(self):
        forces = self.object_views[0].get_contact_force_matrix(dt=self.config["physics_dt"])
        if forces is None or forces.shape != (1,2,3):
            raise RuntimeError(f"Expected target contact forces for both fingers, got {forces}")
        left, right = forces[0].numpy()
        a, b = np.linalg.norm(left), np.linalg.norm(right)
        opposing = min(a,b) > .12 and left @ right < -.35*a*b
        if opposing:
            self.best_force = max(self.best_force,float(min(a,b)))
        return float(a), float(b), bool(opposing)

    def record_control(self, phase, start_time, before, command):
        if super().record_control(phase,start_time,before,command):
            return True
        if not self.tracking:
            return False
        left,right,opposed = self.forces()
        positions, rotations = self.object_views[0].get_world_poses()
        pos = positions[0].numpy()
        rise = float(pos[2]-self.initial_objects[0][2])
        self.contact_trace.append((self.world.current_time, left, right, opposed, rise))
        if self.grasped:
            self.highest = max(self.highest, rise)
            wrist, quat = self.get_link_world_poses(self.ee_link_index)
            # Track the pinched point. The center can swing below a secure
            # off-center grip without the wall sliding through the fingers.
            rot = rotation_matrix(rotations[0].numpy())
            point = pos+rot @ self.local_grip
            relative = rotation_matrix(quat[0].numpy()).T @ (point-wrist[0].numpy())
            self.peak_tilt = max(self.peak_tilt,math.acos(float(np.clip(rot[:,2] @ self.up_at_grip,-1,1))))
            self.max_slip = max(self.max_slip,float(np.linalg.norm(relative-self.grasp_offset)))
            if len(self.contact_trace) % 6 == 0:
                for i, initial in enumerate(self.initial_objects[1:],1):
                    if float(self.object_views[i].get_world_poses()[0][0,2])-initial[2] >= .025:
                        self.wrong_lift = True
            if self.highest >= .03 and rise < self.highest-.035:
                self.drop = True
                return True
        return False

    def wait_steps(self, phase, steps):
        for _ in range(steps):
            self.world.step(render=False)
            if self.record_control(phase,None,None,None):
                return False
        return True

    def move(self, pose, phase, speed=.01):
        self.config["max_control_step_m"] = speed
        target = torch.as_tensor(pose,dtype=torch.float32).reshape(1,-1)
        scale = {"clearance_mid": 4., "clearance": 2.5, "overhead_mid": 4., "pregrasp": 3.,
                 "pregrasp_mid": 3., "overhead": 3., "backoff": 2.5,
                 "approach_mid": 3.5, "lift": 2., "raise": 2., "transport": 2.}.get(
                     phase, 2.5 if phase.endswith("_mid") else 1.)
        ok = self.move_end_effectors(target[:,:3],target[:,3:7],phase,[True],scale)[0]
        p,q = self.get_link_world_poses(self.ee_link_index)
        self.phase_errors[phase] = {
            "position_m": float((p-target[:,:3]).norm()),
            "orientation_error": float(sim.quaternion_error(target[:,3:7],q).norm()),
            "position_tolerance_m": self.config["ik_position_tolerance"]*scale,
            "orientation_tolerance": self.config["ik_orientation_tolerance"]*scale,
            "actual_pad_xyz": (p[0]+wrist_to_pad_vector(q[0])).tolist(),
            "actual_finger_m": self.robots.get_joint_positions()[0,self.finger_indices].tolist(),
        }
        self.save_target(phase)
        return ok

    def save_target(self, phase):
        pos,quat = self.object_views[0].get_world_poses()
        self.target_poses[phase] = [*pos[0].tolist(), *quat[0].tolist()]

    def close_on_target(self, opening, site):
        start = float(self.joint_targets[0,self.finger_indices[0]])
        speed = .035+.014*self.action[18]
        steps = max(1,math.ceil((start-opening)/speed/self.config["physics_dt"]))
        self.tracking = True
        for position in np.linspace(start,opening,steps+1)[1:]:
            self.joint_targets[:,self.finger_indices] = float(position)
            self.robots.set_joint_position_targets(self.joint_targets)
            if not self.wait_steps("close",1):
                return False
        if not self.wait_steps("settle_grip",24):
            return False
        if sum(sample[3] for sample in self.contact_trace[-18:]) < 14:
            return False
        self.stable = self.grasped = True
        wrist,quat = self.get_link_world_poses(self.ee_link_index)
        pos,rotation = self.object_views[0].get_world_poses()
        rot = rotation_matrix(rotation[0].numpy())
        self.up_at_grip = rot[:,2]
        self.grasp_offset = np.array([0.,0.,WRIST_TO_PAD])
        if site.kind in ("rim", "edge", "handle"):
            self.grasp_offset += [.017,0.,.020]
        point = wrist[0].numpy() + rotation_matrix(quat[0].numpy()) @ self.grasp_offset
        self.local_grip = rot.T @ (point-pos[0].numpy())
        return True

    @torch.inference_mode()
    def propose(self, retry):
        objects = self.current_objects()
        p,q = self.get_link_world_poses(self.ee_link_index)
        if not retry:
            self.initial_wrist = torch.cat((p[0],q[0]))
            obs = path_observation(objects,self.initial_wrist)
            self.features = self.policy.features(obs,objects)
            dist = self.policy.distribution(self.features)
            self.latent = self.shared_action
            if self.latent is None:
                self.latent = dist.mean if self.evaluating else dist.sample()
            self.old_logp = dist.log_prob(self.latent)
            self.action = self.latent.tanh().numpy()
            arm = self.robots.get_joint_positions()[0,self.arm_indices]
            self.posture_target = float(arm[2]+self.action[12]*.9)
            self.posture_strength = abs(float(self.action[12]))
        reach = ArmReach(self.robots,self.arm_indices,self.ee_link_index,p[0],q[0],
                         self.lower_limits,self.upper_limits)
        obs = path_observation(objects,self.initial_wrist)
        features = self.policy.features(obs,objects)
        sites,paths,desc = self.policy.propose(obs,objects,self.action,features,self.table_height,reach)
        preferred = self.policy.choose(sites,desc)
        if not retry:
            self.descriptors = desc
            self.preferred = preferred
            self.candidate = preferred if self.forced_candidate is None else self.forced_candidate
            index = self.candidate
        else:
            index = preferred
            previous = np.asarray(self.attempts[-1]["proposals"][self.candidate]["pad_xyz"])
            for i,site in enumerate(sites):
                if site.feasible and np.linalg.norm(site.pad-previous) > .015:
                    index = i
                    break
        self.attempts.append({"candidate":index,"proposals":[s.summary() for s in sites]})
        self.target_reference = np.array(objects[0]["initial_position"])
        self.reference_quat = torch.tensor(objects[0]["initial_orientation_wxyz"])
        return sites[index],paths[index]

    def recover_lift(self, phases):
        return False

    def verify_load(self, site, phases):
        return True

    def execute_path(self, count):
        for retry in (False,True):
            self.phase_errors, self.target_poses = {}, {}
            self.target_shifted = False
            self.watch_target = self.tracking = False
            site,path = self.propose(retry)
            self.path = path
            if not site.feasible:
                return {"preflight":[False]}
            self.command_gripper([float(path[0,7])],"preshape",[True])
            phases = {}
            for i in range(4 if retry else 1,9):
                name = PATH_STAGES[i]
                self.watch_target = i >= 5
                speed = .006+.003*self.action[17] if i >= 6 else .01
                phases[name] = [self.move(path[i],name,speed)]
                if not phases[name][0]:
                    break
            if phases.get("approach") == [True]:
                self.approached = True
                phases["close"] = [self.close_on_target(float(path[9,7]),site)]
                self.save_target("close")
            self.watch_target = False
            if self.grasped and self.verify_load(site, phases):
                phases["lift_mid"] = [self.move(path[10], "lift_mid", .004+.002*self.action[21])]
                if phases["lift_mid"][0]:
                    break
                if not self.recover_lift(phases):
                    return phases
            if self.drop or self.wrong_lift or phases.get("lower") == [False]:
                return phases
            if retry or not (self.target_shifted or "approach" in phases):
                return phases
            self.tracking = False
            self.recovery.append({"target_poses":self.target_poses,"phase_errors":self.phase_errors,
                                  "phase":next((k for k, v in phases.items() if not v[0]), name)})
            self.command_gripper([.044],"reopen",[True])
            p,q = self.get_link_world_poses(self.ee_link_index)
            retreat = torch.cat((p[0]+p.new_tensor([0.,0.,.08]),q[0]))
            if not self.move(retreat,"backoff"):
                return {"backoff":[False]}

        phases["lift"] = [self.move(path[11], "lift", .004+.002*self.action[21])]
        if not phases["lift"][0]:
            return phases
        destination = path[11].clone()
        rise = float(self.object_views[0].get_world_poses()[0][0,2])-self.initial_objects[0][2]
        while self.forces()[2] and .025 <= rise < .105 and self.extra_lift < .099:
            # A tilted dish can hang a radius below the grasp. Raise the
            # wrist further using the measured height, within the arm limits.
            increment = min(.10-self.extra_lift, .115-float(rise))
            self.extra_lift += increment
            destination[2] += increment
            phases["raise"] = [self.move(destination,"raise",.003)]
            if not phases["raise"][0]:
                return phases
            rise = float(self.object_views[0].get_world_poses()[0][0,2])-self.initial_objects[0][2]
        steps = math.ceil(2/self.config["physics_dt"])
        self.held = (self.wait_steps("hold",steps)
                     and min(s[4] for s in self.contact_trace[-steps:]) >= .10
                     and sum(s[3] for s in self.contact_trace[-steps:]) >= .9*steps)
        phases["hold"] = [self.held]
        self.save_target("hold")
        if self.held:
            before = self.object_views[0].get_world_poses()[0][0].numpy().copy()
            destination[1] += .065 if before[1] < 0 else -.065
            self.transported = self.move(destination,"transport",.004) and self.wait_steps("transport_settle",30)
            after = self.object_views[0].get_world_poses()[0][0].numpy()
            self.transported &= bool(np.linalg.norm(after[:2]-before[:2]) >= .05)
            phases["transport"] = [self.transported]
        return phases

    def finish_batch(self, phases):
        record = self.episode_records[0]
        end = np.array([view.get_world_poses()[0][0].numpy() for view in self.object_views[:len(record["objects"])]])
        change = end-np.array(self.initial_objects)
        rise = float(change[0,2])
        disturbed = float(np.linalg.norm(change[1:,:2],axis=1).max(initial=0.))
        wrong = self.wrong_lift or bool(np.any(change[1:,2] >= .025))
        final_contact = self.forces()[2] if self.grasped else False
        self.drop |= self.highest >= .03 and (not final_contact or rise < .025)
        ok = self.transported and final_contact and rise >= .10 and not wrong and not self.drop
        failed = next((name for name,flags in phases.items() if not flags[0]),None)
        if not ok and not failed:
            failed = "verification"
        shaping = 0.
        if failed in self.phase_errors:
            error = self.phase_errors[failed]
            shaping = .25/(1+error["position_m"]/.01+error["orientation_error"]/.1)
        elif failed == "preflight":
            shaping = -.25
        terms = {
            "approach": .5*self.approached, "contact": float(self.best_force>0),
            "stable": 1.5*self.stable, "lift_3cm": 3.*(self.highest>=.03),
            "lift_10cm": 5.*(self.highest>=.10), "hold": 5.*self.held,
            "transport": 5.*ok, "slip": -2.*min(self.max_slip/.04,1.),
            "drop": -5.*self.drop, "wrong_target": -5.*wrong,
            "clutter": -2.*min(disturbed/.08,1.), "shaping": shaping,
        }
        terms = self.reward_terms(terms, wrong, ok)
        self.result = {
            "seed":record["seed"],"target":record["target"]["type"],"spawn_xy":self.spawn_xy,
            "settled_position":self.initial_objects[0].tolist(),"table_height_m":self.table_height,
            "scene_items":[o["type"] for o in record["objects"]],"mass_kg":record["target"]["mass_kg"],
            "friction":record["target"]["friction"],"stage":self.stage_index+1,"reset_attempts":self.reset_attempts,
            "candidate":self.candidate,"preferred_candidate":self.preferred,"attempts":self.attempts,
            "action":self.action.tolist(),"success":bool(ok),"wrong_lift":wrong,"rise_m":rise,
            "peak_rise_m":self.highest,"max_slip_m":self.max_slip,"opposed_contact":self.best_force>0,
            "peak_tilt_rad":self.peak_tilt,"extra_lift_m":self.extra_lift,
            "peak_opposing_force_n":self.best_force,"stable_grip":self.stable,"held":self.held,
            "dropped":self.drop,"final_contact":final_contact,"max_clutter_displacement_m":disturbed,
            "phase_errors":self.phase_errors,"first_failed_phase":failed,"target_poses":self.target_poses,
            "recovery":self.recovery,"terms":terms,"reward":sum(terms.values()),
            "time_s":float(self.world.current_time-self.samples[0][0]),
        }
        if ok:
            self.result["successful_path"] = self.path.tolist()
        print("Physical grasp",record["episode_id"],self.result["target"],
              self.attempts[-1]["proposals"][self.attempts[-1]["candidate"]]["part"],
              failed or "success", "force",round(self.best_force,2),"rise",round(self.highest,3),flush=True)

    def reward_terms(self, terms, wrong, ok):
        return terms


if __name__ == "__main__":
    main(PhysicalTraining)
