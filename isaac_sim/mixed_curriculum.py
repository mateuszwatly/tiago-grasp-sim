"""Interleaved physical grasp training with load verification and skill retention."""
import copy
import math

from physical_grasp import PhysicalTraining
from grasp_parts import dishware
from dataclasses import asdict
from grasp_skill import TEST
from ppo import BATCH, SCENES_PER_UPDATE, InvalidTargetReset, atomic_json, save, sim, stats
from physical_policy import MixedPolicy

BOWLS = ("small_bowl", "bowl", "large_bowl", "deep_bowl")
DRINK = ("cup", "mug", "wide_mug")
OTHER = ("pan", "plate", "tray", "open_box")
GROCERY = (("apple", "orange", "tomato_soup_can"), ("banana", "lemon", "pear"),
           ("plum", "mustard_bottle", "strawberry", "banana", "apple"),
           ("potted_meat_can", "cracker_box", "gelatin_box", "tomato_soup_can"))
DISHES = BOWLS + DRINK + OTHER
# Four grocery anchors and four rotating dishware scenes precede the focus block.
FOCUS_START = 8
FOCUS = ((BOWLS[:1], .95), (BOWLS[:1], .85), (BOWLS[:1], .75),
         (BOWLS, .65), (DISHES, .55))
SELECTION = (("apple", "banana", "orange", "tomato_soup_can", "apple", "banana",
              "pear", "lemon", "plum", "mustard_bottle", "cracker_box", "strawberry",
              "potted_meat_can", "gelatin_box", "orange", "tomato_soup_can")
             + BOWLS*2 + DRINK + OTHER + ("cup",))
AUDIT = BOWLS*20 + DRINK + OTHER + ("wide_plate", "wide_tray", "peach", "sugar_box",
                                    "master_chef_can", "pudding_box") + SELECTION[:16]


def report(rows):
    if not rows:
        return {"attempts": 0}
    return dict(stats(rows), upright_grasps=sum(
        r["success"] and r["peak_tilt_rad"] <= math.pi/4 for r in rows))


class MixedTraining(PhysicalTraining):
    version = 5
    policy_type = MixedPolicy

    def task_spec(self):
        return dict(actions=self.policy.action_names, curriculum=FOCUS, groceries=GROCERY,
                    selection=SELECTION, audit=AUDIT, dishware=dishware(), window=48, lift_test=asdict(TEST))

    def __init__(self):
        self.level = 0
        self.window = []
        self.family_best = {}
        self.anchor_state = None
        super().__init__()
        if SCENES_PER_UPDATE != 24 or len(SELECTION) != self.run_spec["selection_count"]:
            raise ValueError("Mixed curriculum needs 24 scenes and 32 selection slots")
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
        elif self.slot < FOCUS_START:
            return DISHES[(4*self.update_number + self.slot-4) % len(DISHES)]
        else:
            pool = FOCUS[self.level][0]
            index = (SCENES_PER_UPDATE-FOCUS_START)*self.update_number + self.slot-FOCUS_START
            return pool[index % len(pool)]
        return pool[self.update_number % len(pool)]

    def update_report(self, preferred_rows):
        level = self.level
        outcomes = [r["success"] for r in preferred_rows[FOCUS_START:]]
        size = self.run_spec["window"]
        self.window = (self.window + outcomes)[-size:]
        rate = sum(self.window)/len(self.window)
        progress = dict(level=level+1, samples=len(self.window), rate=rate, threshold=FOCUS[level][1])
        if len(self.window) == size and rate >= FOCUS[level][1] and level+1 < len(FOCUS):
            self.level += 1
            self.window = []
            print("Advancing mixed focus", self.level+1, flush=True)
        return dict(focus=progress, groceries=report(preferred_rows[:4]),
                    dishware=report(preferred_rows[4:]), bowls=report([r for r in preferred_rows if r["target"] in BOWLS]))

    def finish_batch(self, phases):
        super().finish_batch(phases)
        self.result.update(focus_level=self.level+1,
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
        print(name, self.update_number, "grasps", metrics.get("grasps",0), "/",len(rows),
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
                score = (result["grasps"], result["holds"], result["lifts"], result["reward"])
                if score > self.family_best.get(name, (-1,)):
                    self.family_best[name] = score
                    save(self.root / f"best_{name}.pt", state)
            # Same number of scenes per family. Break grasp ties toward balance.
            score = (metrics["grasps"], min(m["grasps"] for m in families.values()),
                     metrics["upright_grasps"], metrics["holds"], metrics["reward"])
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
