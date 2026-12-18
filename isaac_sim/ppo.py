"""Run episodic PPO on procedurally generated grocery pickups in Isaac Sim."""
import hashlib
import json
import math
import traceback

import isaac_runtime as sim  # initializes Isaac before importing the physics libraries
from grasp_path import wrist_to_pad_vector
from pxr import UsdPhysics
import numpy as np
import torch
from torch.nn import functional as F


SCENES_PER_UPDATE = 24
CANDIDATES = 3
BATCH = SCENES_PER_UPDATE * CANDIDATES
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
    return {
        "attempts": len(rows),
        "lifts": sum(r["peak_rise_m"] >= .03 and not r["wrong_lift"] for r in rows),
        "stable_grips": sum(r["stable_grip"] for r in rows),
        "lifts_10cm": sum(r["peak_rise_m"] >= .10 and not r["wrong_lift"] for r in rows),
        "holds": sum(r["held"] for r in rows),
        "grasps": len(wins),
        "drops": sum(r["dropped"] for r in rows),
        "preflight_failures": sum(r["first_failed_phase"] == "preflight" for r in rows),
        "wrong_lifts": sum(r["wrong_lift"] for r in rows),
        "reward": float(np.mean([r["reward"] for r in rows])),
    }


class GroceryTraining(sim.IsaacRuntime):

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
            n = CANDIDATES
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
                # Shared action produces the entire set. Credit useful alternatives
                # while prioritizing the decision that would execute at inference.
                buffer.append((*sample, .75*returns[preferred] + .25*returns.max()))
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
