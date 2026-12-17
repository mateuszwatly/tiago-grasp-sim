"""Run episodic PPO on procedurally generated grocery pickups in Isaac Sim."""
import hashlib
import json
import math
import traceback

import dataset_generator as sim  # initializes Isaac before importing the physics libraries
from grocery_policy import RankedGroceryPolicy
from grasp_path import CLOSE_ROW, PATH_STAGES, path_observation, wrist_to_pad_vector
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
import numpy as np
import torch
from torch.nn import functional as F


HELD_OUT = ("peach", "sugar_box")
SCENES_PER_UPDATE = 12
BATCH = SCENES_PER_UPDATE * len(RankedGroceryPolicy.yaw_offsets)
EVAL_COUNT = 8
EVAL_INTERVAL = 8


class InvalidTargetReset(Exception):
    """The authored target cannot settle near its requested tabletop pose."""


def atomic_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def stats(rows):
    wins = [r for r in rows if r["success"]]
    if "stable_grip" in rows[0]:
        return {
            "attempts": len(rows),
            "lifts": sum(r["peak_rise_m"] >= .03 and not r["wrong_lift"] for r in rows),
            "stable_grips": sum(r["stable_grip"] for r in rows),
            "lifts_10cm": sum(r["peak_rise_m"] >= .10 and not r["wrong_lift"] for r in rows),
            "holds": sum(r["held"] for r in rows),
            "transports": len(wins),
            "drops": sum(r["dropped"] for r in rows),
            "preflight_failures": sum(r["first_failed_phase"] == "preflight" for r in rows),
            "retries": sum(bool(r["recovery"]) for r in rows),
            "reward": float(np.mean([r["reward"] for r in rows])),
        }
    return {"attempts": len(rows), "lifts": len(wins),
            "reward": float(np.mean([r["reward"] for r in rows])),
            "successful_time_s": float(np.mean([r["time_s"] for r in wins])) if wins else None,
            "successful_hand_jerk_rms_m_s3": float(np.mean([r["hand_jerk_rms_m_s3"] for r in wins])) if wins else None}


class GroceryTraining(sim.IsaacDatasetGenerator):
    policy_type = RankedGroceryPolicy
    version = 2
    held_out = HELD_OUT

    def __init__(self):
        if sim.args.num_envs != 1 or not sim.args.path_policy or not sim.args.seed:
            raise ValueError("Grocery RL uses one independent timed trial and an explicit seed and path checkpoint")
        super().__init__()
        self.config.update(clutter_min_objects=2, clutter_max_objects=8, enable_arm_collisions=True)
        self.root = sim.args.output
        self.updates = self.root / "updates"
        self.updates.mkdir(exist_ok=True)
        torch.set_num_threads(1)
        torch.manual_seed(sim.seed)
        if sim.args.episodes % BATCH:
            raise ValueError(f"--episodes must be a multiple of {BATCH} physical training attempts")
        self.policy = self.policy_type()
        self.policy.base.load_state_dict(self.actor.state_dict())
        self.optimizer = torch.optim.Adam([p for p in self.policy.parameters() if p.requires_grad], lr=.0006)
        self.update_number = 0
        self.best = (-1, -float("inf"))
        self.run_spec = {
            "version": self.version, "selection_start": 50_000_000, "selection_count": 32,
            "seed": sim.seed, "base_sha256": self.checkpoint_sha256, "batch": BATCH,
            "objects_sha256": hashlib.sha256(sim.args.objects.read_bytes()).hexdigest(),
            "held_out": list(self.held_out),
        }
        self.run_spec.update(self.task_spec())
        self.selection_panel = None
        self.latest = self.root / "latest.pt"
        if self.latest.exists():
            state = torch.load(self.latest, weights_only=True, map_location="cpu")
            if state["spec"] != self.run_spec:
                raise ValueError("Resume requires matching seeds, models, assets and curriculum")
            self.policy.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            self.update_number = state["update"]
            self.best = tuple(state["best"])
            self.selection_panel = state.get("selection_panel")
            if self.selection_panel is None:
                report = json.loads((self.updates / "selection_00000.json").read_text())
                self.selection_panel = [r["episode_id"] for r in report["trials"]]
            if len(set(self.selection_panel)) != self.run_spec["selection_count"]:
                raise ValueError("Incomplete checkpoint-selection panel")
            self.restore_training(state)
            print("Resuming committed PPO update", self.update_number, flush=True)

        elif sim.args.warm_start:
            state = torch.load(sim.args.warm_start, weights_only=True, map_location="cpu")
            for key in ("base_sha256", "objects_sha256"):
                if state["spec"][key] != self.run_spec[key]:
                    raise ValueError(f"Warm-start checkpoint has incompatible {key}")
            self.policy.initialize_from(state["model"])
            print("Initialized policy from", sim.args.warm_start, "update", state["update"], flush=True)
        self.forced_candidate = None
        self.shared_action = None
        self.paired_start = None

    def restore_training(self, state):
        pass

    def training_state(self):
        return {}

    def update_report(self, preferred_rows):
        return {}

    def retention_loss(self, features):
        return 0.

    def task_spec(self):
        return {}

    def select_target(self, rng, groceries):
        if self.evaluating and self.trial_id % 2:
            return HELD_OUT[(self.trial_id // 2) % len(HELD_OUT)]
        return rng.choice([k for k in groceries if self.object_assets[k]["collision"]["radius"] <= .040])

    def scene_layout(self, rng, count, env_index):
        groceries = [k for k,v in self.object_assets.items()
                     if not v.get("obstacle") and not v.get("target_only") and k not in HELD_OUT]
        target = self.select_target(rng, groceries)
        broad = rng.random() < .55
        x = rng.uniform(.58,.82) if broad else rng.uniform(.66,.78)
        y = rng.uniform(-.24,.24) if broad else rng.uniform(-.14,.14)
        height = rng.uniform(.51,.59) if broad else rng.uniform(.535,.565)
        if self.config.get("physical_grasps"):
            x, y, height, count = self.adjust_layout(target, rng, x, y, height, count)
        selected, kinds = [(x,y)], [target]
        obstacles = rng.choices([0,1,2], weights=[2,5,3])[0]
        for j in range(count-1):
            kind = rng.choice(["barrier","post"]) if j < obstacles else rng.choice(groceries)
            radius = self.object_assets[kind]["collision"]["footprint_radius"]
            for attempt in range(160):
                # Include near-target obstacles as well as unconstrained clutter.
                if j == 0 and attempt < 30:
                    angle, distance = rng.uniform(0,math.tau), rng.uniform(.10,.24)
                    px, py = x+distance*math.cos(angle), y+distance*math.sin(angle)
                else:
                    px, py = rng.uniform(.45+radius,1.07-radius), rng.uniform(-.44+radius,.44-radius)
                if not (.45+radius <= px <= 1.07-radius and abs(py) <= .44-radius):
                    continue
                if all(math.hypot(px-ox,py-oy) > radius + self.object_assets[k]["collision"]["footprint_radius"] + .025
                       for (ox,oy),k in zip(selected,kinds)):
                    selected.append((px,py))
                    kinds.append(kind)
                    break
        env_path = self.env_paths[env_index]
        table = UsdGeom.Xform.Define(self.stage, env_path+"/table").GetPrim()
        sim.set_xform(table, translation=[0.,0.,height-self.config["table_height"]])
        top = UsdGeom.Gprim(self.stage.GetPrimAtPath(env_path+"/table/top"))
        top.GetDisplayColorAttr().Set([Gf.Vec3f(*[rng.uniform(.15,.7) for _ in range(3)])])
        UsdLux.DomeLight.Get(self.stage, "/World/domeLight").GetIntensityAttr().Set(rng.uniform(650,1500))
        self.table_height = height
        return selected,kinds,height

    def validate_spawn(self, record):
        expected = np.asarray(record["target"]["initial_position"])
        for attempt in range(4):
            measured = self.object_views[0].get_world_poses()[0][0].numpy()-self.env_origins[0]
            valid = (np.linalg.norm(measured[:2]-expected[:2]) <= .04 and
                    abs(measured[2]-expected[2]) <= .06 and measured[2] >= self.table_height-.005)
            if valid:
                return attempt + 1
            self.log("invalid_target_reset", episode=record["episode_id"],
                     expected=expected.tolist(), measured=measured.tolist())
            if attempt == 3:
                raise InvalidTargetReset(f"Expected {expected.tolist()}, settled at {measured.tolist()}")
            # Changing the active collision hull can rebuild the PhysX body on the
            # first step. Reapply the intended poses after that rebuild has settled.
            for obj in record["objects"]:
                view = self.object_views[obj["slot"]]
                pose = torch.tensor([obj["initial_position"]],dtype=torch.float32)
                rotation = torch.tensor([obj["initial_orientation_wxyz"]],dtype=torch.float32)
                view.set_world_poses(positions=pose+torch.as_tensor(self.env_origins[:1],dtype=pose.dtype),
                                     orientations=rotation)
                view.set_velocities(torch.zeros((1,6),dtype=pose.dtype))
            for _ in range(self.config["settle_steps"]):
                self.world.step(render=False)

    def configure_batch(self, ids):
        super().configure_batch(ids)
        r = self.episode_records[0]
        views = self.object_views[:len(r["objects"])]
        if self.paired_start is None:
            self.reset_attempts = self.validate_spawn(r)
            if not self.evaluating:
                # Identical seeds set the requested poses. Capture the actual
                # settled state as well, including residual object velocities.
                bodies = []
                for view in views:
                    position, orientation = view.get_world_poses()
                    bodies.append((position.clone(), orientation.clone(), view.get_velocities().clone()))
                self.paired_start = (self.robots.get_joint_positions().clone(),
                                     self.robots.get_joint_velocities().clone(), bodies)
        else:
            joints, velocities, bodies = self.paired_start
            self.robots.set_joint_positions(joints)
            self.robots.set_joint_velocities(velocities)
            for view, (p, q, velocity) in zip(views, bodies, strict=True):
                view.set_world_poses(positions=p, orientations=q)
                view.set_velocities(velocity)
            self.reset_attempts = self.validate_spawn(r)
        self.phase_errors = {}
        self.target_poses = {}
        self.recovery = []
        self.watch_target = False
        self.spawn_xy = r["target"]["initial_position"][:2]
        self.initial_objects = []
        self.fixed_bodies = []
        for obj in r["objects"]:
            if self.object_assets[obj["type"]].get("obstacle"):
                prim = self.stage.GetPrimAtPath(f'{self.env_paths[0]}/objects/slot_{obj["slot"]}')
                body = UsdPhysics.RigidBodyAPI(prim)
                body.CreateKinematicEnabledAttr(True)
                self.fixed_bodies.append(body)
            p,q = self.object_views[obj["slot"]].get_world_poses()
            self.initial_objects.append(p[0].numpy().copy())
            obj["initial_position"] = (p[0].numpy()-self.env_origins[0]).tolist()
            obj["initial_orientation_wxyz"] = q[0].tolist()
        self.samples = []
        self.record_control("start", None, None, None)

    def arm_posture_delta(self, jacobian, regularized, arm_positions):
        # Bias upper-arm rotation in the redundant direction of the 7-DOF arm.
        desired = torch.zeros_like(arm_positions)
        desired[:,2] = .08*(self.posture_target-arm_positions[:,2])
        along_task = jacobian.transpose(1,2) @ torch.linalg.solve(
            regularized, jacobian @ desired.unsqueeze(-1))
        return self.posture_strength*(desired-along_task.squeeze(-1))

    def current_objects(self):
        objects = []
        for obj in self.episode_records[0]["objects"]:
            p,q = self.object_views[obj["slot"]].get_world_poses()
            objects.append(dict(obj, initial_position=(p[0].numpy()-self.env_origins[0]).tolist(),
                                initial_orientation_wxyz=q[0].tolist()))
        return objects

    def execute_path(self, count):
        origin = torch.as_tensor(self.env_origins[:1], dtype=torch.float32)
        p,q = self.get_link_world_poses(self.ee_link_index)
        initial_wrist = torch.cat((p[0]-origin[0],q[0]))
        def options(objects, action=None):
            obs = path_observation(objects,initial_wrist)
            features = self.policy.features(obs,objects)
            dist = self.policy.distribution(features)
            if action is None:
                action = dist.mean if self.evaluating else dist.sample()
            paths, desc = self.policy.candidates(obs,objects,action,features)
            return paths, desc, features, action, dist.log_prob(action)

        with torch.inference_mode():
            paths, self.descriptors, self.features, self.latent, self.old_logp = options(
                self.episode_records[0]["objects"], self.shared_action)
            self.preferred = self.policy.preferred_candidate(self.descriptors)
            self.candidate = self.preferred if self.forced_candidate is None else self.forced_candidate
            path = paths[self.candidate]
        record = self.episode_records[0]
        record["predicted_path"] = path.tolist()
        arm = self.robots.get_joint_positions()[0,self.arm_indices]
        self.posture_target = float(arm[2]+self.latent[12].tanh()*.9)
        self.posture_strength = abs(float(self.latent[12].tanh()))
        self.target_reference = self.initial_objects[0]
        self.reference_quat = torch.tensor(record["target"]["initial_orientation_wxyz"])
        phases = {name: [False] for name in PATH_STAGES[1:]}
        i = 1
        while i < len(PATH_STAGES):
            phase = PATH_STAGES[i]
            self.watch_target = PATH_STAGES.index("pregrasp_mid") <= i <= CLOSE_ROW and not self.recovery
            self.target_shifted = False
            if i == CLOSE_ROW:
                self.command_gripper([float(path[i,7])],phase,[True])
                ok = [False] if self.target_shifted else self.attach_targets([True])
            else:
                scale = 2.5 if phase.endswith("_mid") else 1.
                target, orientation = path[i:i+1,:3]+origin, path[i:i+1,3:7]
                ok = self.move_end_effectors(target,orientation,phase,[True],scale)
                p,q = self.get_link_world_poses(self.ee_link_index)
                self.phase_errors[phase] = {
                    "position_m": float((p-target).norm()),
                    "orientation_error": float(sim.quaternion_error(orientation,q).norm()),
                    "position_tolerance_m": scale*self.config["ik_position_tolerance"],
                    "orientation_tolerance": scale*self.config["ik_orientation_tolerance"]}
            position, rotation = self.object_views[0].get_world_poses()
            self.target_poses[phase] = [*position[0].tolist(), *rotation[0].tolist()]
            self.watch_target = False
            if self.target_shifted:
                self.recovery.append({"phase":phase,"pose":self.target_poses[phase],
                                      "target_poses":dict(self.target_poses),
                                      "phase_errors":dict(self.phase_errors),
                                      "original_path":path.tolist()})
                self.command_gripper([.044],"reopen",[True])
                p,q = self.get_link_world_poses(self.ee_link_index)
                backoff = p + p.new_tensor([[0.,0.,.07]])
                if not self.move_end_effectors(backoff,q,"backoff",[True])[0]:
                    self.recovery[-1]["backoff_failed"] = True
                    break
                with torch.inference_mode():
                    paths, desc, _, _, _ = options(self.current_objects(),self.latent)
                    retry = self.policy.preferred_candidate(desc)
                    path = paths[retry]
                self.recovery[-1]["candidate"] = retry
                record["predicted_path"] = path.tolist()
                # The frozen trajectory was trained from the reset pose. The
                # arm is already clear and above the displaced target.
                i = PATH_STAGES.index("overhead")
                for remaining in PATH_STAGES[i:]:
                    phases[remaining] = [False]
                    self.phase_errors.pop(remaining,None)
                    self.target_poses.pop(remaining,None)
                continue
            phases[phase] = ok
            if not ok[0]:
                break
            i += 1
        return phases

    def record_control(self, phase, start_time, before, command):
        p,q = self.get_link_world_poses(self.ee_link_index)
        center = p[0] + wrist_to_pad_vector(q[0])
        self.samples.append([float(self.world.current_time), *center.tolist()])
        if self.watch_target:
            p,q = self.object_views[0].get_world_poses()
            rotation = abs(float(q[0] @ self.reference_quat))
            if np.linalg.norm(p[0].numpy()-self.target_reference) > .015 or rotation < math.cos(math.radians(15)/2):
                self.target_shifted = True
                return True
        return False

    def finish_batch(self, phases):
        record = self.episode_records[0]
        end = np.array([view.get_world_poses()[0][0].numpy().copy()
                        for view in self.object_views[:len(record["objects"])]])
        change = end-np.array(self.initial_objects)
        rise = float(change[0,2])
        wrong_lift = bool(np.any(change[1:,2] >= .025))
        disturbed = float(np.linalg.norm(change[1:,:2],axis=1).max(initial=0.))
        ok = all(flags[0] for flags in phases.values()) and rise >= self.config["minimum_verified_lift"] and not wrong_lift
        samples = np.asarray(self.samples)
        t = samples[:,0] - samples[0,0]
        elapsed = float(t[-1])
        uniform = np.arange(0, elapsed+1e-8, 1/30)
        hand = np.column_stack([np.interp(uniform,t,samples[:,i]) for i in (1,2,3)])
        jerk = np.diff(hand,n=3,axis=0)*30**3
        rms = float(np.sqrt(np.mean(np.sum(jerk**2,axis=1)))) if len(jerk) else 0.
        progress = sum(flags[0] for flags in phases.values())/len(phases)
        reward = .7*progress - min(disturbed/.08, 1.)*.4 - float(wrong_lift)
        failed = next((name for name,flags in phases.items() if not flags[0]), None)
        enclosure = record.get("pre_attachment_enclosure")
        shaping = 0.
        if failed in self.phase_errors:
            error = self.phase_errors[failed]
            distance = max(error["position_m"]/error["position_tolerance_m"],
                           error["orientation_error"]/error["orientation_tolerance"])
            shaping = .05 / max(1.,distance)
        elif failed == "close" and enclosure:
            gap = enclosure["horizontal_pad_separation"]
            gap_error = max(0., enclosure["minimum_pad_separation"]-gap, gap-enclosure["maximum_pad_separation"])
            tilt = abs(enclosure["left_pad_center"][2]-enclosure["right_pad_center"][2])
            distance = (gap_error/.01 + max(0.,tilt-.012)/.012 +
                        max(0.,enclosure["midpoint_xy_error"]-.012)/.012 +
                        max(0.,.005-enclosure["vertical_pad_object_overlap"])/.005)
            shaping = .05/(1+distance)
        reward += shaping
        if ok:
            reward += 10 - 1.5*elapsed/(elapsed+6.) - rms/(rms+12.)
        self.result = {"seed":record["seed"],"target":record["target"]["type"],"spawn_xy":self.spawn_xy,
                       "table_height_m":self.table_height,"scene_items":[o["type"] for o in record["objects"]],
                       "success":bool(ok),"wrong_lift":wrong_lift,"rise_m":rise,"time_s":elapsed,
                       "hand_jerk_rms_m_s3":rms,"max_clutter_displacement_m":disturbed,
                       "phases_completed":sum(flags[0] for flags in phases.values()),"reward":float(reward)}
        self.result.update(first_failed_phase=failed, phase_errors=self.phase_errors, enclosure=enclosure,
                           target_poses=self.target_poses, settled_position=self.initial_objects[0].tolist(),
                           reset_attempts=self.reset_attempts, recovery=self.recovery, shaping=shaping,
                           candidate=self.candidate, preferred_candidate=self.preferred,
                           action=self.latent.tanh().tolist(), candidate_geometry=self.descriptors[:,41:].tolist())
        if ok:
            self.result["successful_path"] = record["predicted_path"]

    def trial(self, episode_id, evaluate):
        self.trial_id = episode_id
        self.evaluating = evaluate
        self.fixed_bodies = []
        try:
            self.run_batch([episode_id])
            return self.result
        finally:
            for body in self.fixed_bodies:
                body.GetKinematicEnabledAttr().Set(False)

    def ppo(self, buffer, comparisons):
        x,actions,old,rewards = (torch.stack(v) for v in zip(*buffer))
        with torch.no_grad():
            advantage = rewards-self.policy.critic(x).squeeze(-1)
            advantage = (advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(.01)
        descriptors, returns = (torch.stack(v) for v in zip(*comparisons))
        # Center and scale paired returns so the ranker learns within-scene differences.
        targets = (returns-returns.mean(-1, keepdim=True))/returns.std(-1,keepdim=True).clamp_min(.05)
        # One action is a whole path, so the value target is the measured episode return.
        before = self.policy.actor[-1].weight.detach().clone()
        ranker_before = self.policy.ranker[-1].weight.detach().clone()
        for _ in range(4):
            dist = self.policy.distribution(x)
            ratio = (dist.log_prob(actions)-old).exp()
            surrogate = torch.minimum(ratio*advantage, ratio.clamp(.8,1.2)*advantage)
            value = F.smooth_l1_loss(self.policy.critic(x).squeeze(-1), rewards)
            scores = self.policy.ranker(descriptors).squeeze(-1)
            ranking_loss = F.smooth_l1_loss(scores-scores.mean(-1,keepdim=True), targets)
            loss = ranking_loss-surrogate.mean()+.35*value-.003*dist.entropy().mean()
            loss = loss + self.retention_loss(x)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite PPO objective")
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), .8, error_if_nonfinite=True)
            self.optimizer.step()
        return {
            "loss": float(loss.detach()), "rank_loss": float(ranking_loss.detach()),
            "actor_weight_change_l2": float((self.policy.actor[-1].weight.detach()-before).norm()),
            "ranker_weight_change_l2": float((self.policy.ranker[-1].weight.detach()-ranker_before).norm()),
        }

    def evaluate(self):
        for name, start, count in (("eval", 10_000_000, EVAL_COUNT),
                                   ("selection", self.run_spec["selection_start"], self.run_spec["selection_count"])):
            rows, invalid = [], []
            for slot in range(count):
                fixed = name == "selection" and self.selection_panel is not None
                episode = self.selection_panel[slot] if fixed else start+slot
                for _ in range(16):
                    try:
                        row = self.trial(episode, True)
                        rows.append(dict(row, panel_slot=slot, episode_id=episode))
                        break
                    except InvalidTargetReset as error:
                        invalid.append({"slot":slot, "episode_id":episode, "reason":str(error)})
                        if name == "eval" or fixed:
                            break
                        episode += 100_000_000
                else:
                    raise RuntimeError(f"No valid selection scene for slot {slot}")
            metrics = stats(rows) if rows else {"attempts":0,"lifts":0,"reward":None}
            atomic_json(self.updates / f"{name}_{self.update_number:05}.json",
                        {"update":self.update_number,"metrics":metrics,"trials":rows,"invalid_resets":invalid})
            print(name, self.update_number, metrics, "invalid resets", len(invalid), flush=True)
        if metrics["attempts"] != self.run_spec["selection_count"]:
            print("Incomplete selection panel; skipping best-checkpoint comparison", flush=True)
            return
        if self.selection_panel is None:
            self.selection_panel = [r["episode_id"] for r in rows]
        score = (metrics.get("transports",metrics["lifts"]), metrics["reward"])
        if score > self.best:
            self.best = score
            save(self.root / "best.pt", {"model":self.policy.state_dict(),"update":self.update_number,
                                        "spec":self.run_spec,"metrics":metrics})
        print("Evaluation", self.update_number, metrics, flush=True)

    def checkpoint(self):
        save(self.latest, {"model":self.policy.state_dict(),"optimizer":self.optimizer.state_dict(),
                           "rng":torch.get_rng_state(),"update":self.update_number,"spec":self.run_spec,
                           "best":self.best, "selection_panel":self.selection_panel, **self.training_state()})

    def run(self):
        self.create_world()
        if not self.latest.exists():
            self.evaluate()
            self.checkpoint()
        total = sim.args.episodes // BATCH
        while self.update_number < total and not self.stop_requested:
            rows, buffer, comparisons = [], [], []
            n = len(self.policy.yaw_offsets)
            for j in range(SCENES_PER_UPDATE):
                episode = 1_000_000 + self.update_number * SCENES_PER_UPDATE + j
                for _ in range(16):
                    group = []
                    self.shared_action = None
                    self.paired_start = None
                    try:
                        for index in range(n):
                            self.forced_candidate = index
                            group.append(self.trial(episode,False))
                            if index == 0:
                                self.shared_action = self.latent
                                sample = self.features,self.latent,self.old_logp
                                preferred = self.preferred
                                descriptors = self.descriptors
                    except InvalidTargetReset:
                        episode += 100_000_000
                        continue
                    break
                else:
                    raise RuntimeError(f"No valid paired training scene for group {j}")
                rows.extend(group)
                returns = torch.tensor([row["reward"] for row in group])
                comparisons.append((descriptors,returns))
                buffer.append((*sample, returns[preferred]))
                self.forced_candidate = None
                self.shared_action = None
                self.paired_start = None
            update = self.ppo(buffer, comparisons)
            self.update_number += 1
            metrics = stats(rows)
            preferred_rows = [rows[i + rows[i]["preferred_candidate"]] for i in range(0, BATCH, n)]
            selected = stats(preferred_rows)
            alternatives = stats([row for row in rows if row["candidate"] != row["preferred_candidate"]])
            atomic_json(self.updates / f"train_{self.update_number:05}.json",
                        {"update":self.update_number,"metrics":metrics,"preferred":selected,
                         "alternatives":alternatives,"ppo":update,"trials":rows,
                         **self.update_report(preferred_rows)})
            if self.update_number == 2 or self.update_number % EVAL_INTERVAL == 0 or self.update_number == total:
                self.evaluate()
            self.checkpoint()
            print("PPO update", self.update_number, "preferred", selected, "alternatives", alternatives,
                  "all attempts", metrics, update, flush=True)


def main(trainer_type):
    exit_code = 0
    try:
        trainer = trainer_type()
        try:
            trainer.run()
        finally:
            trainer.close()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        sim.app.close(exit_code=exit_code)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main(GroceryTraining)
