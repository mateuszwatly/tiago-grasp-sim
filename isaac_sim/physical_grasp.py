"""Train local grasp selection and arm motion using finger contact in Isaac Sim."""
import json
import math

from grasp_skill import TEST, lift_goal, outcome, reward_terms
from ppo import GroceryTraining, sim
from arm_reach import ArmReach, rotation_matrix
from grasp_parts import dishware
from observation import WRIST_TO_PAD
from grasp_path import PATH_STAGES, path_observation, wrist_to_pad_vector
from pxr import PhysxSchema, UsdPhysics, UsdShade
import numpy as np
import torch


class PhysicalTraining(GroceryTraining):
    held_out = ("peach", "sugar_box", "wide_plate", "wide_tray")

    def __init__(self):
        super().__init__()
        # Reset at the measured clearance posture. The dataset's low starting
        # wrist can intersect a large dish or close around a mug during reset.
        self.config.update(physical_grasps=True, phase_timeout_steps=200,
                           arm_reset=[.154, .268, -1.927, 2.212, 2.067, .914, 1.46])
        self.object_assets.update(dishware())
        self.material = None
        self.finger_gains = None
        self.session_dir.joinpath("physical.json").write_text(json.dumps({
            **self.task_spec(), "stages": self.run_spec["curriculum"],
            "assets": dishware(), "actions": self.policy.action_names, "controller": self.config,
        }, indent=2))

    def configure_physics(self):
        obj = self.episode_records[0]["target"]
        spec = self.recipe["spec"]
        obj.update(mass_kg=spec["mass_kg"], friction=spec["friction"])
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
        material.CreateStaticFrictionAttr().Set(obj["friction"])
        material.CreateDynamicFrictionAttr().Set(.88*obj["friction"])

    def configure_batch(self, ids):
        self.tracking = False
        self.lifting = False
        self.contact_trace = []
        self.max_slip = 0.
        self.highest = 0.
        self.wrong_lift = False
        self.attempts = []
        self.stable = False
        self.held = False
        self.drop = False
        self.approached = False
        self.best_force = 0.
        self.hold_samples = []
        self.lift_forces = []
        self.peak_tilt = 0.
        self.config["max_control_step_m"] = .01
        super().configure_batch(ids)
        self.ready_to_grasp = True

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
        if self.lifting:
            if phase == "lift":
                self.lift_forces.append(min(left, right) if opposed else 0.)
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
                 "pregrasp_mid": 3., "overhead": 3.,
                 "approach_mid": 3.5, "lift": 2.}.get(
                     phase, 2.5 if phase.endswith("_mid") else 1.)
        # The single lift covers the entire 14 cm in one motion.
        timeout = TEST.lift_timeout_steps if phase == "lift" else None
        ok = self.move_end_effectors(target[:,:3],target[:,3:7],phase,[True],scale,timeout)[0]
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

    def hold_finger_effort(self):
        # A saturated position target can unload one pad as the rim rotates.
        # Turn off only the finger drives before applying direct closing effort.
        ids = self.finger_indices
        limits = self.robots.get_max_efforts()[:, ids]
        if not torch.isfinite(limits).all() or (limits <= 0).any():
            raise ValueError("Invalid gripper effort limits")
        self.finger_gains = tuple(g[:, ids].clone() for g in self.robots.get_gains())
        zero = torch.zeros_like(limits)
        self.robots.set_gains(zero, zero, joint_indices=ids)
        self.robots.set_joint_efforts(-limits.clamp(max=TEST.finger_effort_n), joint_indices=ids)

    def restore_finger_drives(self):
        # Keep holding after a successful skill call until reset or explicit release.
        if self.finger_gains is None:
            return
        kp, kd = self.finger_gains
        self.robots.set_joint_efforts(torch.zeros_like(kp), joint_indices=self.finger_indices)
        self.robots.set_gains(kp, kd, joint_indices=self.finger_indices)
        self.finger_gains = None

    def close_on_target(self, site):
        start = float(self.joint_targets[0,self.finger_indices[0]])
        # Request full closure. The authored finger drives cap effort at 16 N each.
        speed = TEST.close_speed_m_s
        opening = TEST.closed_m
        steps = max(1,math.ceil((start-opening)/speed/self.config["physics_dt"]))
        self.tracking = True
        for position in np.linspace(start,opening,steps+1)[1:]:
            self.joint_targets[:,self.finger_indices] = float(position)
            self.robots.set_joint_position_targets(self.joint_targets)
            if not self.wait_steps("close",1):
                return False
        self.hold_finger_effort()
        if not self.wait_steps("settle_grip", math.ceil(TEST.settle_s/self.config["physics_dt"])):
            return False
        # Record closure quality without vetoing the lift on a transient signal.
        self.stable = sum(sample[3] for sample in self.contact_trace[-18:]) >= 14
        self.lifting = True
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
    def propose(self):
        objects = self.current_objects()
        p,q = self.get_link_world_poses(self.ee_link_index)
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
        self.posture_target = float(arm[2]+self.action[10]*.9)
        self.posture_strength = abs(float(self.action[10]))
        reach = ArmReach(self.robots,self.arm_indices,self.ee_link_index,p[0],q[0],
                         self.lower_limits,self.upper_limits)
        sites, paths, self.descriptors = self.policy.propose(
            obs, objects, self.action, self.features, self.table_height, reach)
        self.preferred = self.policy.choose(sites, self.descriptors)
        self.candidate = self.preferred if self.forced_candidate is None else self.forced_candidate
        self.attempts.append({"candidate": self.candidate, "proposals": [s.summary() for s in sites]})
        self.target_reference = np.array(objects[0]["initial_position"])
        self.reference_quat = torch.tensor(objects[0]["initial_orientation_wxyz"])
        return sites[self.candidate], paths[self.candidate]

    def grasp(self, instance_id):
        """One inference call on the prepared live scene. Leave the fingers commanded closed."""
        if not getattr(self, "ready_to_grasp", False):
            raise RuntimeError("Prepare a fresh target before calling grasp")
        if instance_id != self.episode_records[0]["target"]["instance_id"]:
            raise ValueError("Grasp target must match the instance with contact sensors")
        if self.shared_action is not None or self.forced_candidate is not None:
            raise RuntimeError("Cannot invoke the skill during a training comparison")
        self.evaluating = True
        self.execute_attempt()
        return self.result["skill_result"]

    def execute_attempt(self):
        self.ready_to_grasp = False
        phases = self.execute_path()
        self.finish_batch(phases)

    def execute_path(self):
        site, self.path = self.propose()
        if not site.feasible:
            return {"preflight": [False]}
        self.command_gripper([float(self.path[0,7])], "preshape", [True])
        phases = {}
        for i in range(1, len(self.path)):
            name = PATH_STAGES[i]
            self.watch_target = i >= 5
            phases[name] = [self.move(self.path[i], name, .006 if i >= 6 else .01)]
            if not phases[name][0]:
                return phases
        self.watch_target = False
        self.approached = True
        self.posture_strength = 0.
        phases["close"] = [self.close_on_target(site)]
        self.save_target("close")
        if not phases["close"][0]:
            return phases

        p, q = self.get_link_world_poses(self.ee_link_index)
        goal = lift_goal(torch.cat((p[0], q[0])))
        phases["lift"] = [self.move(goal, "lift", TEST.lift_step_m)]
        if not phases["lift"][0]:
            return phases
        dt = self.config["physics_dt"]
        start = len(self.contact_trace)
        self.wait_steps("hold", math.ceil(TEST.hold_s/dt))
        self.hold_samples = self.contact_trace[start:]
        self.held = TEST.passed(self.hold_samples, dt)
        phases["hold"] = [self.held]
        self.save_target("hold")
        return phases

    def finish_batch(self, phases):
        record = self.episode_records[0]
        end = np.array([view.get_world_poses()[0][0].numpy() for view in self.object_views[:len(record["objects"])]])
        change = end-np.array(self.initial_objects)
        rise = float(change[0,2])
        disturbed = float(np.linalg.norm(change[1:,:2],axis=1).max(initial=0.))
        wrong = self.wrong_lift or bool(np.any(change[1:,2] >= .025))
        final_contact = self.forces()[2] if self.tracking else False
        self.drop |= self.highest >= .03 and (not final_contact or rise < .025)
        failed = next((name for name,flags in phases.items() if not flags[0]), None)
        if failed == "hold" and not self.stable and self.highest < .03:
            failed = "no_grip"
        result = outcome(record["target"]["type"], failed, rise, final_contact, wrong, self.drop)
        result["instance_id"] = record["target"]["instance_id"]
        ok = result["success"]
        terms = reward_terms(self.approached, self.stable, self.highest, result)
        lift_force = float(np.median(self.lift_forces)) if self.lift_forces else None
        self.result = {
            "seed":record["seed"],"target":record["target"]["type"],"spawn_xy":self.spawn_xy,
            "settled_position":self.initial_objects[0].tolist(),"table_height_m":self.table_height,
            "scene_items":[o["type"] for o in record["objects"]],"mass_kg":record["target"]["mass_kg"],
            "friction":record["target"]["friction"],"stage":self.stage_index+1,"reset_attempts":self.reset_attempts,
            "candidate":self.candidate,"preferred_candidate":self.preferred,"attempts":self.attempts,
            "action":self.action.tolist(),"success":bool(ok),"wrong_lift":wrong,"rise_m":rise,
            "peak_rise_m":self.highest,"max_slip_m":self.max_slip,"opposed_contact":self.best_force>0,
            "peak_tilt_rad":self.peak_tilt,"skill_result":result,
            "hold_min_rise_m":min((s[4] for s in self.hold_samples), default=None),
            "hold_contact_steps":sum(s[3] for s in self.hold_samples), "hold_steps":len(self.hold_samples),
            "peak_opposing_force_n":self.best_force,"median_lift_force_n":lift_force,
            "stable_grip":self.stable,"held":self.held,
            "dropped":self.drop,"final_contact":final_contact,"max_clutter_displacement_m":disturbed,
            "phase_errors":self.phase_errors,"first_failed_phase":failed or result["failure"],"target_poses":self.target_poses,
            "terms":terms,"reward":sum(terms.values()),
            "time_s":float(self.world.current_time-self.samples[0][0]),
        }
        if ok:
            self.result["successful_path"] = self.path.tolist()
        print("Physical grasp",record["episode_id"],self.result["target"],
              self.attempts[-1]["proposals"][self.attempts[-1]["candidate"]]["part"],
              result["failure"] or "success", "peak_N",round(self.best_force,2),
              "lift_median_N",round(lift_force,2) if lift_force is not None else "-",
              "peak_m",round(self.highest,3),"final_m",round(rise,3),flush=True)
