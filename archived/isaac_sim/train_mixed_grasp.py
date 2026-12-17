"""Interleaved physical grasp training with load verification and skill retention."""
import copy
import math

from train_physical_grasp import PhysicalTraining
from grasp_parts import dishware
import numpy as np
import torch
from train_grocery_rl import BATCH, SCENES_PER_UPDATE, InvalidTargetReset, atomic_json, main, save, sim, stats
from physical_policy import MixedPolicy

BOWLS = ("small_bowl", "bowl", "large_bowl", "deep_bowl")
DRINK = ("cup", "mug", "wide_mug")
OTHER = ("pan", "plate", "tray", "open_box")
GROCERY = (("apple", "orange", "tomato_soup_can"), ("banana", "lemon", "pear"),
           ("plum", "mustard_bottle", "strawberry", "banana", "apple"),
           ("potted_meat_can", "cracker_box", "gelatin_box", "tomato_soup_can"))
DISHES = BOWLS + DRINK + OTHER
# Two extra scenes emphasize the current skill. Every stage retains the other ten.
FOCUS = ((BOWLS[:1], .75), (BOWLS[1:2], .70), (BOWLS[2:], .60),
         (DISHES, .60), (DISHES, .50))
SELECTION = (("apple", "banana", "orange", "tomato_soup_can", "apple", "banana",
              "pear", "lemon", "plum", "mustard_bottle", "cracker_box", "strawberry",
              "potted_meat_can", "gelatin_box", "orange", "tomato_soup_can")
             + BOWLS*2 + DRINK + OTHER + ("cup",))
AUDIT = BOWLS*20 + DRINK + OTHER + ("wide_plate", "wide_tray", "peach", "sugar_box",
                                    "master_chef_can", "pudding_box") + SELECTION[:16]


def report(rows):
    if not rows:
        return {"attempts": 0}
    grips = [r for r in rows if r["stable_grip"]]
    return dict(stats(rows), verified=sum(r["verified_load"] for r in rows),
                early_losses=sum(r["early_loss"] for r in rows),
                retained_3cm=sum(r["verified_load"] and r["peak_rise_m"] >= .03
                                 and not r["wrong_lift"] and not r["dropped"] for r in rows),
                mean_peak_tilt_deg=(math.degrees(sum(r["peak_tilt_rad"] for r in grips)/len(grips))
                                    if grips else None),
                upright_transports=sum(r["success"] and r["peak_tilt_rad"] <= math.pi/4 for r in rows),
                mean_terms={k: sum(r["terms"][k] for r in rows)/len(rows) for k in rows[0]["terms"]})


class MixedTraining(PhysicalTraining):
    version = 4
    policy_type = MixedPolicy

    def task_spec(self):
        return dict(actions=self.policy.action_names, curriculum=FOCUS, groceries=GROCERY,
                    selection=SELECTION, audit=AUDIT, dishware=dishware(), window=48, probe_step_m=(.0018, .004))

    def __init__(self):
        self.level = 0
        self.window = []
        self.family_best = {}
        self.anchor_state = None
        super().__init__()
        if SCENES_PER_UPDATE != 12 or len(SELECTION) != self.run_spec["selection_count"]:
            raise ValueError("Mixed curriculum needs 12 scenes and 32 selection slots")
        if not self.latest.exists() and not sim.args.warm_start:
            raise ValueError("Mixed training needs a physical warm start")
        self.anchor = copy.deepcopy(self.policy.actor).requires_grad_(False)
        if self.anchor_state is not None:
            self.anchor.load_state_dict(self.anchor_state)
        for group in self.optimizer.param_groups:
            group["lr"] = .00025

    def restore_training(self, state):
        self.level = state["level"]
        self.window = state["window"]
        self.family_best = state["family_best"]
        self.anchor_state = state["anchor"]

    def training_state(self):
        return dict(level=self.level, window=self.window, family_best=self.family_best,
                    anchor=self.anchor.state_dict())

    def retention_loss(self, features):
        # The first four rows always contain the replay groceries, even after reset retries.
        x = features[:4]
        deviation = (self.policy.actor(x) - self.anchor(x)) / .15
        return .04*deviation.square().mean()

    def select_target(self, rng, groceries):
        if self.evaluating:
            self.stage_index = 6
            return self.eval_target
        self.slot = (self.trial_id % 100_000_000 - 1_000_000) % SCENES_PER_UPDATE
        self.stage_index = self.level
        if self.slot < 4:
            pool = GROCERY[self.slot]
        elif self.slot < 8:
            return BOWLS[self.slot-4]
        elif self.slot < 10:
            pool = (DRINK, OTHER)[self.slot-8]
        else:
            pool = FOCUS[self.level][0]
            return pool[(2*self.update_number + self.slot-10) % len(pool)]
        return pool[self.update_number % len(pool)]

    def adjust_layout(self, target, rng, x, y, height, count):
        if self.evaluating or self.slot < 4 or self.level == 4:
            # Keep varied grocery layouts and physics in every update.
            self.stage_index = 6
        elif self.slot >= 10:
            self.stage_index = (0, 0, 1, 3)[self.level]
        else:
            self.stage_index = rng.choice((0, 1, 2, 6))
        return super().adjust_layout(target, rng, x, y, height, count)

    def update_report(self, preferred_rows):
        focus = preferred_rows[10:]
        level = self.level
        if level < 3:
            outcomes = [r["verified_load"] and r["peak_rise_m"] >= .03 and
                        not r["wrong_lift"] and not r["dropped"] for r in focus]
        else:
            outcomes = [r["success"] for r in focus]
        size = self.run_spec["window"]
        self.window = (self.window + outcomes)[-size:]
        rate = sum(self.window)/len(self.window)
        progress = dict(level=level+1, samples=len(self.window), rate=rate, threshold=FOCUS[level][1])
        if len(self.window) == size and rate >= FOCUS[level][1] and level+1 < len(FOCUS):
            self.level += 1
            self.window = []
            print("Advancing mixed focus", self.level+1, flush=True)
        return dict(focus=progress, groceries=report(preferred_rows[:4]),
                    dishware=report(preferred_rows[4:]), bowls=report(preferred_rows[4:8]))

    def configure_batch(self, ids):
        self.probes = []
        self.verified = False
        self.early_loss = False
        super().configure_batch(ids)

    def verify_load(self, site, phases):
        p,q = self.get_link_world_poses(self.ee_link_index)
        original = torch.cat((p[0], q[0])).clone()
        self.before_probe = original
        probe = original.clone()
        probe[2] += .016
        self.probe_steps = 0
        moved = self.move(probe, "probe", self.run_spec["probe_step_m"][0])
        settled = moved and self.wait_steps("probe_settle", 12)
        recent = self.contact_trace[-12:]
        opposed = sum(s[3] for s in recent)
        gap = float(self.robots.get_joint_positions()[0,self.finger_indices].sum())
        rise = recent[-1][4]
        # An off-center pickup can pivot on the table during these first millimetres.
        # Require loading, not the full wrist displacement at the object's center.
        retained = opposed >= 9 and gap >= min(.006, site.width*.55) and self.max_slip < .014
        self.verified = bool(settled and retained and rise >= .0015 and not self.wrong_lift)
        self.probes.append(dict(verified=self.verified, gap_m=gap, rise_m=rise, opposed=opposed,
                                slip_m=self.max_slip, moved=moved, steps=self.probe_steps))
        phases["probe"] = [self.verified]
        if self.verified:
            return True
        self.early_loss = True
        self.tracking = self.grasped = False
        if not self.drop and not self.wrong_lift:
            phases["lower"] = [self.move(original, "lower", .003)]
        return False

    def recover_lift(self, phases):
        if not self.lost_during_lift or self.drop or self.wrong_lift:
            return False
        # Both fingers have lost contact. Open above the object before descent.
        self.tracking = self.grasped = self.verified = False
        self.command_gripper([.044], "release", [True])
        phases["lower"] = [self.move(self.before_probe, "lower", .003)]
        return phases["lower"][0]

    def propose(self, retry):
        self.lost_during_lift = False
        if retry:
            self.max_slip = 0.
            self.contact_trace.clear()
        return super().propose(retry)

    def record_control(self, phase, start_time, before, command):
        if super().record_control(phase, start_time, before, command):
            return True
        if phase == "probe":
            # The position servo commands a bounded offset from *measured*
            # joints. A fixed small offset can stall against gravity forever.
            self.probe_steps += 1
            low, high = self.run_spec["probe_step_m"]
            fraction = min(1., max(0., (self.probe_steps-12)/16))
            self.config["max_control_step_m"] = low + (high-low)*fraction
        if self.verified and phase == "lift_mid" and self.highest < .03:
            if self.max_slip > .025 and not any(s[3] for s in self.contact_trace[-5:]):
                self.lost_during_lift = self.early_loss = True
                return True
        return False

    def reward_terms(self, terms, wrong, ok):
        loaded = self.verified and not wrong
        safe_rise = min(self.highest/.10, 1.) if loaded and not self.drop else 0.
        target = self.episode_records[0]["target"]["type"]
        tilt = max(0., self.peak_tilt-math.pi/4) if target in BOWLS+DRINK else 0.
        terms.update(approach=.2*self.approached, contact=.15*(self.best_force>0),
                     stable=.25*self.stable, loaded=1.5*loaded, progress=3.*safe_rise,
                     lift_3cm=1.*(loaded and self.highest>=.03), lift_10cm=2.*(loaded and self.highest>=.10),
                     hold=4.*(self.held and loaded), transport=10.*ok,
                     early_loss=-.5*self.early_loss, tilt=-min(1.5, 2.*tilt),
                     drop=-(3.+3.*min(1., self.highest/.10))*self.drop,
                     slip=-1.5*min(self.max_slip/.04,1.) if self.verified else 0.)
        return terms

    def finish_batch(self, phases):
        super().finish_batch(phases)
        self.result.update(probes=self.probes, verified_load=self.verified,
                           early_loss=self.early_loss, focus_level=self.level+1,
                           family="dishware" if self.result["target"] in self.run_spec["dishware"] else "groceries")

    def panel(self, name, targets, start):
        rows, invalid = [], []
        fixed = name == "selection" and self.selection_panel is not None
        for slot, self.eval_target in enumerate(targets):
            episode = self.selection_panel[slot] if fixed else start+slot
            for _ in range(1 if fixed else 16):
                try:
                    row = self.trial(episode, True)
                    rows.append(dict(row, panel_slot=slot, episode_id=episode))
                    break
                except InvalidTargetReset as error:
                    invalid.append(dict(slot=slot, episode_id=episode, reason=str(error)))
                    episode += 100_000_000
        metrics = report(rows)
        groups = {key: report([r for r in rows if r["target"] == key]) for key in sorted(set(targets))}
        families = {key: report([r for r in rows if r["family"] == key])
                    for key in ("groceries", "dishware")}
        atomic_json(self.updates / f"{name}_{self.update_number:05}.json",
                    dict(update=self.update_number, metrics=metrics, families=families, by_target=groups,
                         trials=rows, invalid_resets=invalid))
        print(name, self.update_number, "transports", metrics.get("transports",0), "/",len(rows),
              "invalid resets", len(invalid), flush=True)
        return rows, metrics, families

    def evaluate(self):
        rows, metrics, families = self.panel("selection", SELECTION, self.run_spec["selection_start"])
        if len(rows) == len(SELECTION):
            if self.selection_panel is None:
                self.selection_panel = [r["episode_id"] for r in rows]
            state = dict(model=self.policy.state_dict(), update=self.update_number,
                         spec=self.run_spec, metrics=metrics, families=families)
            for name, result in families.items():
                score = (result["transports"], result["holds"], result["retained_3cm"], result["reward"])
                if score > self.family_best.get(name, (-1,)):
                    self.family_best[name] = score
                    save(self.root / f"best_{name}.pt", state)
            # Same number of scenes per family. Break transport ties toward balance.
            score = (metrics["transports"], min(m["transports"] for m in families.values()),
                     metrics["upright_transports"], metrics["holds"], metrics["reward"])
            if score > self.best:
                self.best = score
                save(self.root / "best.pt", state)
        elif self.selection_panel is None:
            raise RuntimeError("Unable to establish the balanced panel")
        else:
            print("Incomplete selection panel, leaving best checkpoints untouched", flush=True)
        # Disjoint, rotating seeds never participate in model or curriculum selection.
        self.panel("eval", BOWLS*2, 60_000_000+self.update_number*100)
        if (self.update_number and self.update_number % 64 == 0) or self.update_number == sim.args.episodes//BATCH:
            self.panel("audit", AUDIT, 70_000_000+self.update_number*200)


if __name__ == "__main__":
    main(MixedTraining)
