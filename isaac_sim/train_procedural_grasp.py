"""Generate physical TIAGo scenes on demand and train or record policy rollouts."""
import json
import os
from pathlib import Path

from mixed_curriculum import MixedTraining, report
from ppo import main, sim, atomic_json, InvalidTargetReset
from grasp_parts import create_compound
from procedural_scenes import VERSION, make_scene
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics


class ProceduralTraining(MixedTraining):
    def task_spec(self):
        return dict(super().task_spec(), scene_version=VERSION, replay_capacity=128)

    def __init__(self):
        self.replay = []
        self.requested = None
        super().__init__()
        self.templates = self.object_assets.copy()

    def training_state(self):
        return dict(super().training_state(), replay=self.replay)

    def restore_training(self, state):
        super().restore_training(state)
        self.replay = state["replay"]

    def update_report(self, preferred_rows):
        summary = super().update_report(preferred_rows)
        # Revisit reachable failures. Do not feed impossible preflights or
        # validation scenes back into training. Retire a scene after one replay.
        for row in preferred_rows:
            recipe = row["scene"]
            if row["replayed"]:
                self.replay.remove(recipe)
            elif not row["success"] and row["opposed_contact"] and recipe not in self.replay:
                self.replay.append(recipe)
        self.replay = self.replay[-self.run_spec["replay_capacity"]:]
        return dict(summary, replay_size=len(self.replay),
                    replayed=sum(r["replayed"] for r in preferred_rows))

    def create_surface(self, source_env):
        super().create_surface(source_env)
        for i in range(4):
            box = UsdGeom.Cube.Define(self.stage, f"{source_env}/table/panel_{i}")
            box.CreateSizeAttr(1.)
            box.CreateDisplayColorAttr([Gf.Vec3f(.45,.47,.51)])
            UsdPhysics.CollisionAPI.Apply(box.GetPrim()).CreateCollisionEnabledAttr(False)
            box.MakeInvisible()

    def set_surface(self, path, recipe):
        height, depth, width = recipe["table_height"], recipe["depth"], recipe["width"]
        top = self.stage.GetPrimAtPath(path+"/top")
        thickness = self.config["table_size"][2]
        sim.set_xform(top, translation=(.76,0,height-thickness/2), scale=(depth,width,thickness))
        UsdGeom.Gprim(top).GetDisplayColorAttr().Set([Gf.Vec3f(*recipe["table_rgb"])])
        for i in range(4):
            x = .76 + (-1 if i<2 else 1)*(depth/2-.055)
            y = (-1 if i%2==0 else 1)*(width/2-.055)
            sim.set_xform(self.stage.GetPrimAtPath(f"{path}/leg_{i}"),
                          translation=(x,y,(height-thickness)/2), scale=(.055,.055,height-thickness))
            box = self.stage.GetPrimAtPath(f"{path}/panel_{i}")
            enabled = i < len(recipe["panels"])
            UsdPhysics.CollisionAPI(box).GetCollisionEnabledAttr().Set(enabled)
            if enabled:
                panel = recipe["panels"][i]
                sim.set_xform(box, translation=panel["center"], scale=panel["size"])
                UsdGeom.Imageable(box).MakeVisible()
            else:
                UsdGeom.Imageable(box).MakeInvisible()
        UsdLux.DomeLight.Get(self.stage, "/World/domeLight").GetIntensityAttr().Set(recipe["light"])

    def set_target(self, root, recipe):
        kind, spec = recipe["target"], recipe["spec"]
        original = self.templates[kind]
        path = root+"/proxy_"+kind
        if "collision" in spec:
            shape = spec["collision"]
            create_compound(self.stage, path, shape)
        else:
            # Only slot zero is scaled. Leave every clutter slot at scan scale.
            scale = spec["scale"]
            shape = original["collision"].copy()
            shape["points"] = [[v*scale for v in p] for p in shape["points"]]
            shape["widths"] = [v*scale for v in shape["widths"]]
            for key in ("radius","height","footprint_radius"):
                shape[key] *= scale
            sim.set_xform(self.stage.GetPrimAtPath(path), scale=(scale,)*3)
            appearance = self.stage.GetPrimAtPath(root+"/appearance_"+kind)
            if appearance.IsValid():
                transform = original.get("appearance_transform", {})
                sim.set_xform(appearance, translation=[scale*v for v in transform.get("translation",[0]*3)],
                              orientation=transform.get("orientation_wxyz",[1,0,0,0]),
                              scale=[scale*v for v in transform.get("scale",[1]*3)])
        self.object_assets = dict(self.templates)
        self.object_assets[kind] = dict(original, collision=shape, mass_kg=spec["mass_kg"])

    def choose_recipe(self):
        self.replayed = False
        if self.requested is not None:
            self.stage_index = 6
            recipe = self.requested
        else:
            kind = self.select_target(None, ())
            seed = sim.seed + self.trial_id * 104729
            replay = None
            layout = None
            nominal = False
            if not self.evaluating:
                # Match replay type to the scheduled slot to preserve the grocery
                # anchor, the four bowl sizes and the two fresh mastery trials.
                if self.slot == self.update_number % 10 and self.trial_id < 100_000_000:
                    replay = next((r for r in self.replay if r["target"] == kind), None)
                    self.replayed = replay is not None
                if self.slot >= 10 and self.level < 4:
                    layout = ("isolated","isolated","table","counter")[self.level]
                nominal = self.slot < 4 and (self.update_number+self.slot)%2 == 0
            recipe = replay if self.replayed else make_scene(seed,self.templates,kind,layout,nominal)
        return recipe

    def run_batch(self, episode_ids):
        recipe = self.choose_recipe()
        if recipe != getattr(self, "recipe", None):
            # Editing a live mesh can invalidate PhysX tensor views or leave the
            # old convex hull active until the next reset. Author before reset.
            self.world.stop()
            self.recipe = recipe
            env = self.env_paths[0]
            self.set_surface(env+"/table", recipe)
            root = env+"/objects/slot_0"
            self.set_target(root, recipe)
            sim.activate_object(self.stage, root, recipe["target"], "blue", self.object_assets)
        super().run_batch(episode_ids)

    def scene_layout(self, rng, count, env_index):
        self.table_height = self.recipe["table_height"]
        items = self.recipe["objects"]
        return [o["xy"] for o in items], [o["kind"] for o in items], self.table_height

    def arm_reset_seed(self, episode_id):
        return self.recipe["seed"] % (2**63)

    def spawn_pose(self, env_random, slot, position):
        return *position, self.recipe["objects"][slot]["yaw"]

    def finish_batch(self, phases):
        super().finish_batch(phases)
        self.result.update(scene=self.recipe, replayed=self.replayed,
                           settled_xyz=[p.tolist() for p in self.initial_objects])

    def run(self):
        manifest = os.environ.get("TIAGO_MANIFEST")
        if not manifest:
            return super().run()
        self.create_world()
        rows = []
        with Path(manifest).open() as stream:
            for index, line in enumerate(stream):
                if self.stop_requested:
                    break
                self.requested = json.loads(line)
                if self.requested["version"] != VERSION:
                    raise ValueError("Incompatible scene recipe")
                try:
                    row = self.trial(80_000_000+index, True)
                except InvalidTargetReset as error:
                    row = dict(scene=self.requested, invalid_reset=str(error))
                else:
                    rows.append(row)
                atomic_json(self.updates/f"rollout_{index:05}.json", row)
        atomic_json(self.root/"summary.json", report(rows))
        print("Completed procedural rollouts", len(rows), flush=True)


if __name__ == "__main__":
    main(ProceduralTraining)
