"""Single-environment TIAGo world, rigid body resets and arm control for Isaac Sim."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import signal
from typing import Any

from isaacsim import SimulationApp


ARM_JOINTS = [f"arm_{index}_joint" for index in range(1, 8)]
FINGER_JOINTS = ["gripper_left_finger_joint", "gripper_right_finger_joint"]
EE_LINK_CANDIDATES = ["gripper_grasping_frame", "gripper_link", "arm_7_link"]
COLORS = {
    "red": [0.82, 0.10, 0.08],
    "orange": [0.92, 0.34, 0.06],
    "yellow": [0.88, 0.76, 0.08],
    "green": [0.10, 0.68, 0.18],
    "cyan": [0.08, 0.70, 0.72],
    "blue": [0.08, 0.25, 0.84],
    "purple": [0.52, 0.14, 0.76],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--objects", type=Path, required=True)
    parser.add_argument("--tiago-usd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--renderer", default="RaytracedLighting")
    parser.add_argument("--multi-gpu-rendering", action="store_true")
    parser.add_argument("--successes-only", action="store_true", help="Suppress verbose per-motion logs")
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--path-policy", type=Path, required=True)
    parsed = parser.parse_args()
    if parsed.episodes < 1 or parsed.num_envs != 1 or parsed.seed < 1:
        parser.error("Use a positive episode count, a positive seed and --num-envs 1")
    return parsed


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_value(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (float, int, str, bool)) or value is None:
        return value
    return list(value)


args = parse_args()
base_config = json.loads(args.config.read_text(encoding="utf-8"))
seed = args.seed
app = SimulationApp(
    {
        "headless": True,
        "renderer": args.renderer,
        "multi_gpu": args.multi_gpu_rendering,
        "active_gpu": 0,
        "physics_gpu": 0,
        "sync_loads": True,
    }
)


import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import GroundPlane  # noqa: E402
from isaacsim.core.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from pxr import Gf, Sdf, Semantics, UsdGeom, UsdLux, UsdPhysics  # noqa: E402


def set_xform(prim, translation=None, orientation=None, scale=None) -> None:
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    if translation is not None:
        xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
    if orientation is not None:
        xform.AddOrientOp().Set(Gf.Quatf(*orientation))
    if scale is not None:
        xform.AddScaleOp().Set(Gf.Vec3f(*scale))


def create_table(stage, env_path: str, config: dict[str, Any]) -> None:
    height = float(config["table_height"])
    size = config["table_size"]
    top = UsdGeom.Cube.Define(stage, f"{env_path}/table/top")
    top.CreateSizeAttr(1.0)
    set_xform(
        top.GetPrim(),
        translation=(0.76, 0.0, height - float(size[2]) / 2.0),
        scale=size,
    )
    UsdPhysics.CollisionAPI.Apply(top.GetPrim())
    top.CreateDisplayColorAttr([Gf.Vec3f(0.58, 0.39, 0.20)])

    for index, (x_pos, y_pos) in enumerate(
        ((0.50, -0.40), (0.50, 0.40), (1.02, -0.40), (1.02, 0.40))
    ):
        leg = UsdGeom.Cube.Define(stage, f"{env_path}/table/leg_{index}")
        leg.CreateSizeAttr(1.0)
        set_xform(
            leg.GetPrim(),
            translation=(x_pos, y_pos, (height - float(size[2])) / 2.0),
            scale=(0.055, 0.055, height - float(size[2])),
        )
        UsdPhysics.CollisionAPI.Apply(leg.GetPrim())
        leg.CreateDisplayColorAttr([Gf.Vec3f(0.28, 0.21, 0.14)])


def create_object_slot(stage, path: str, object_assets: dict[str, Any]) -> None:
    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass_api = UsdPhysics.MassAPI.Apply(root)
    mass_api.CreateMassAttr(0.15)

    for kind, definition in object_assets.items():
        if definition.get("target_only") and not path.endswith("/slot_0"):
            continue
        shape_path = f"{path}/proxy_{kind}"
        collision = definition["collision"]
        if collision["shape"] == "compound":
            from grasp_parts import create_compound
            create_compound(stage, shape_path, collision)
            continue
        if collision["shape"] == "hull":
            geom = UsdGeom.Mesh.Define(stage, shape_path)
            geom.CreatePointsAttr([Gf.Vec3f(*xyz) for xyz in collision["points"]])
            faces = collision["faces"]
            geom.CreateFaceVertexCountsAttr([3] * len(faces))
            geom.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
            geom.CreateSubdivisionSchemeAttr("none")
            UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("convexHull")
        elif collision["shape"] == "sphere":
            geom = UsdGeom.Sphere.Define(stage, shape_path)
            geom.CreateRadiusAttr(float(collision["radius"]))
        elif collision["shape"] == "cylinder":
            geom = UsdGeom.Cylinder.Define(stage, shape_path)
            geom.CreateAxisAttr("Z")
            geom.CreateRadiusAttr(float(collision["radius"]))
            geom.CreateHeightAttr(float(collision["height"]))
        else:
            raise ValueError(f"Unsupported collision proxy: {collision['shape']}")
        geom.CreateDisplayColorAttr([Gf.Vec3f(0.5, 0.5, 0.5)])
        imageable = UsdGeom.Imageable(geom.GetPrim())
        imageable.MakeInvisible()
        collision_api = UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        collision_api.CreateCollisionEnabledAttr(False)

        appearance = str(definition.get("appearance_usd", "")).strip()
        if appearance:
            appearance_path = f"{path}/appearance_{kind}"
            appearance_prim = UsdGeom.Xform.Define(stage, appearance_path).GetPrim()
            appearance_prim.GetReferences().AddReference(str(Path(appearance).resolve()))
            appearance_transform = definition.get("appearance_transform", {})
            set_xform(
                appearance_prim,
                translation=appearance_transform.get("translation", [0.0, 0.0, 0.0]),
                orientation=appearance_transform.get(
                    "orientation_wxyz", [1.0, 0.0, 0.0, 0.0]
                ),
                scale=appearance_transform.get("scale", [1.0, 1.0, 1.0]),
            )
            if collision["shape"] == "hull":
                appearance_prim.SetInstanceable(True)
            UsdGeom.Imageable(appearance_prim).MakeInvisible()

    semantics = Semantics.SemanticsAPI.Apply(root, "Class")
    semantics.CreateSemanticTypeAttr("class")
    semantics.CreateSemanticDataAttr("inactive")
    color_semantics = Semantics.SemanticsAPI.Apply(root, "Color")
    color_semantics.CreateSemanticTypeAttr("color")
    color_semantics.CreateSemanticDataAttr("inactive")


def enable_proxy(proxy, enabled):
    if proxy.IsA(UsdGeom.Xform):
        for piece in proxy.GetChildren():
            UsdPhysics.CollisionAPI(piece).GetCollisionEnabledAttr().Set(enabled)
    else:
        UsdPhysics.CollisionAPI(proxy).GetCollisionEnabledAttr().Set(enabled)


def activate_object(stage, slot_path: str, kind: str, color_name: str, assets) -> None:
    slot = stage.GetPrimAtPath(slot_path)
    UsdPhysics.MassAPI(slot).GetMassAttr().Set(float(assets[kind]["mass_kg"]))
    for candidate in assets:
        if assets[candidate].get("target_only") and not slot_path.endswith("/slot_0"):
            continue
        proxy = stage.GetPrimAtPath(f"{slot_path}/proxy_{candidate}")
        enabled = candidate == kind
        enable_proxy(proxy, enabled)
        imageable = UsdGeom.Imageable(proxy)
        imageable.MakeVisible() if enabled and not assets[kind].get("appearance_usd") else imageable.MakeInvisible()
        appearance = stage.GetPrimAtPath(f"{slot_path}/appearance_{candidate}")
        if appearance.IsValid():
            appearance_imageable = UsdGeom.Imageable(appearance)
            appearance_imageable.MakeVisible() if enabled else appearance_imageable.MakeInvisible()
    if assets[kind]["collision"]["shape"] != "compound":
        proxy_geom = UsdGeom.Gprim(stage.GetPrimAtPath(f"{slot_path}/proxy_{kind}"))
        proxy_geom.GetDisplayColorAttr().Set([Gf.Vec3f(*COLORS[color_name])])
    Semantics.SemanticsAPI.Get(slot, "Class").GetSemanticDataAttr().Set(kind)
    Semantics.SemanticsAPI.Get(slot, "Color").GetSemanticDataAttr().Set(color_name)


def find_relative_prim(stage, root_path: str, names: list[str], require_articulation=False):
    root = Sdf.Path(root_path)
    for prim in stage.Traverse():
        path = prim.GetPath()
        if not path.HasPrefix(root):
            continue
        if require_articulation and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            return path.MakeRelativePath(root).pathString
        if not require_articulation and prim.GetName() in names:
            return path.MakeRelativePath(root).pathString
    requested = "articulation root" if require_articulation else f"one of {names}"
    raise RuntimeError(f"TIAGo USD does not contain {requested}")


def quaternion_error(target: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    target = target / torch.linalg.norm(target, dim=-1, keepdim=True).clamp_min(1e-9)
    current = current / torch.linalg.norm(current, dim=-1, keepdim=True).clamp_min(1e-9)
    tw, tx, ty, tz = target.unbind(-1)
    cw, cx, cy, cz = current.unbind(-1)
    error = torch.stack(
        (
            -tw * cx + tx * cw - ty * cz + tz * cy,
            -tw * cy + tx * cz + ty * cw - tz * cx,
            -tw * cz - tx * cy + ty * cx + tz * cw,
        ),
        dim=-1,
    )
    scalar = tw * cw + tx * cx + ty * cy + tz * cz
    return 2.0 * torch.where((scalar < 0.0).unsqueeze(-1), -error, error)


class IsaacRuntime:
    def __init__(self) -> None:
        from grasp_path import GraspPathPolicy

        self.checkpoint_sha256 = hashlib.sha256(args.path_policy.read_bytes()).hexdigest()
        self.actor = GraspPathPolicy.load(args.path_policy)
        self.config = dict(base_config)
        self.stop_requested = False
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)
        self.config["num_envs"] = args.num_envs
        self.config["episodes"] = args.episodes
        self.object_assets = json.loads(args.objects.read_text(encoding="utf-8"))
        self.device = "cpu"
        self.stage = omni.usd.get_context().get_stage()
        self.env_paths: list[str] = []
        self.env_origins = None
        self.episode_records: list[dict[str, Any]] = []
        session_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.session_dir = args.output / f"isaac_{session_stamp}_worker0_seed{seed}"
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self.events_path = self.session_dir / "events.jsonl"
        (self.session_dir / "config.json").write_text(json.dumps(
            {"generator": self.config, "objects": self.object_assets,
             "seed": seed, "successes_only": args.successes_only,
             "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2))
        self.log(
            "session_started",
            episodes=args.episodes,
            num_envs=args.num_envs,
            seed=seed,
        )

    def request_stop(self, *_args) -> None:
        self.stop_requested = True

    def log(self, event: str, **fields) -> None:
        if args.successes_only and event in (
            "episode_started", "episode_failed", "motion_phase_finished"
        ):
            return
        record = {"wall_time": utc_now(), "event": event, **fields}
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        print(f"[isaac-dataset] {event}: {fields}", flush=True)

    def create_world(self) -> None:
        SimulationManager.set_device("cpu")
        settings = carb.settings.get_settings()
        settings.set("/renderer/multiGpu/enabled", args.multi_gpu_rendering)
        settings.set("/renderer/multiGpu/maxGpuCount", 2)
        settings.set("/physics/cudaDevice", 0)
        settings.set("/physics/useGpu", False)
        settings.set("/persistent/physics/useFabric", False)

        self.world = World(
            physics_dt=float(self.config["physics_dt"]),
            rendering_dt=float(self.config["rendering_dt"]),
            backend="torch",
            device=self.device,
        )
        self.world.scene.add(GroundPlane("/World/groundPlane", size=100.0))
        dome_light = UsdLux.DomeLight.Define(self.stage, "/World/domeLight")
        dome_light.CreateIntensityAttr(1000.0)
        dome_light.CreateColorTemperatureAttr(5500.0)
        dome_light.CreateEnableColorTemperatureAttr(True)
        source_env = "/World/envs/env_0"
        UsdGeom.Scope.Define(self.stage, "/World/envs")
        UsdGeom.Xform.Define(self.stage, source_env)
        add_reference_to_stage(str(args.tiago_usd.resolve()), f"{source_env}/Tiago")
        tiago_prim = self.stage.GetPrimAtPath(f"{source_env}/Tiago")
        physics_variant = tiago_prim.GetVariantSets().GetVariantSet("Physics")
        available_physics_variants = physics_variant.GetVariantNames()
        if "physx" in available_physics_variants:
            physics_variant.SetVariantSelection("physx")
        elif available_physics_variants:
            raise RuntimeError(
                "TIAGo USD does not provide the required PhysX variant; "
                f"available variants are {available_physics_variants}"
            )
        robot_root = Sdf.Path(f"{source_env}/Tiago")
        # URDF damping (and Newton attributes) is not a PhysX position servo.
        # Author gains before cloning/reset so every environment gets active drives.
        for prim in self.stage.Traverse():
            if not prim.GetPath().HasPrefix(robot_root):
                continue
            if prim.IsA(UsdPhysics.FixedJoint) and prim.GetName() == "root_joint":
                # A world joint has no body0; the imported Xform is not a rigid body.
                UsdPhysics.Joint(prim).GetBody0Rel().ClearTargets(True)
            if prim.IsA(UsdPhysics.RevoluteJoint):
                axis, stiffness, damping = "angular", 200.0, 10.0
            elif prim.IsA(UsdPhysics.PrismaticJoint):
                axis, stiffness, damping = "linear", 200000.0, 3000.0
            else:
                continue
            drive = UsdPhysics.DriveAPI.Apply(prim, axis)
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(stiffness)
            drive.CreateDampingAttr(damping)
            drive.CreateTargetVelocityAttr(0.0)

        enabled_robot_colliders = []
        disabled_robot_colliders = []
        for prim in self.stage.Traverse():
            if not prim.GetPath().HasPrefix(robot_root):
                continue
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            prim_path = str(prim.GetPath())
            is_finger_pad = (
                "gripper_left_finger_link" in prim_path
                or "gripper_right_finger_link" in prim_path
            ) and prim.GetName() == "box"
            if is_finger_pad and self.config.get("physical_grasps"):
                from pxr import PhysxSchema
                collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                collision.CreateRestOffsetAttr(0.)
                collision.CreateContactOffsetAttr(.002)
            enabled = is_finger_pad or (self.config.get("enable_arm_collisions", False)
                                        and "/arm_1_link/" in prim_path)
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(enabled)
            destination = enabled_robot_colliders if enabled else disabled_robot_colliders
            destination.append(prim_path)
        self.log(
            "robot_colliders_configured",
            enabled=enabled_robot_colliders,
            disabled_count=len(disabled_robot_colliders),
        )
        self.create_surface(source_env)
        for slot in range(int(self.config["clutter_max_objects"])):
            create_object_slot(
                self.stage, f"{source_env}/objects/slot_{slot}", self.object_assets
            )
        self.env_paths = [source_env]
        self.env_origins = np.zeros((1, 3), dtype=np.float32)
        articulation_rel = find_relative_prim(
            self.stage, f"{source_env}/Tiago", [], require_articulation=True
        )
        ee_rel = find_relative_prim(
            self.stage, f"{source_env}/Tiago", EE_LINK_CANDIDATES
        )
        left_finger_rel = find_relative_prim(
            self.stage, f"{source_env}/Tiago", ["gripper_left_finger_link"]
        )
        right_finger_rel = find_relative_prim(
            self.stage, f"{source_env}/Tiago", ["gripper_right_finger_link"]
        )
        articulation_paths = [
            f"{env}/Tiago/{articulation_rel}".rstrip("/") for env in self.env_paths
        ]
        ee_paths = [f"{env}/Tiago/{ee_rel}".rstrip("/") for env in self.env_paths]
        self.ee_paths = ee_paths
        left_finger_paths = [
            f"{env}/Tiago/{left_finger_rel}".rstrip("/") for env in self.env_paths
        ]
        right_finger_paths = [
            f"{env}/Tiago/{right_finger_rel}".rstrip("/") for env in self.env_paths
        ]
        self.robots = Articulation(
            prim_paths_expr=articulation_paths,
            name="tiago_view",
            reset_xform_properties=False,
        )
        self.world.scene.add(self.robots)
        self.object_views = []
        for slot in range(int(self.config["clutter_max_objects"])):
            filters = []
            if slot == 0 and self.config.get("physical_grasps"):
                filters = left_finger_paths + right_finger_paths
            view = RigidPrim(
                prim_paths_expr=[f"{env}/objects/slot_{slot}" for env in self.env_paths],
                name=f"object_slot_{slot}",
                reset_xform_properties=False,
                contact_filter_prim_paths_expr=filters,
                max_contact_count=128 if filters else 0,
            )
            self.world.scene.add(view)
            self.object_views.append(view)

        self.world.reset()
        self.reset_joint_positions = self.robots.get_joint_positions().clone()
        self.arm_indices = [self.robots.get_dof_index(name) for name in ARM_JOINTS]
        self.finger_indices = [self.robots.get_dof_index(name) for name in FINGER_JOINTS]
        self.ee_link_name = self.stage.GetPrimAtPath(ee_paths[0]).GetName()
        self.ee_link_index = self.robots.get_link_index(self.ee_link_name)
        self.left_finger_link_index = self.robots.get_link_index(
            self.stage.GetPrimAtPath(left_finger_paths[0]).GetName()
        )
        self.right_finger_link_index = self.robots.get_link_index(
            self.stage.GetPrimAtPath(right_finger_paths[0]).GetName()
        )
        limits = self.robots.get_dof_limits()
        self.lower_limits = limits[:, :, 0]
        self.upper_limits = limits[:, :, 1]
        self.log(
            "world_ready",
            articulation_paths=articulation_paths,
            end_effector_paths=ee_paths,
            dof_names=list(self.robots.dof_names),
            body_names=list(self.robots.body_names),
        )

    def get_link_world_poses(self, link_index: int):
        transforms = self.robots._physics_view.get_link_transforms()
        positions = transforms[:, link_index, :3]
        xyzw = transforms[:, link_index, 3:7]
        orientations = torch.cat((xyzw[:, 3:4], xyzw[:, :3]), dim=-1)
        return positions, orientations

    def create_surface(self, source_env):
        create_table(self.stage, source_env, self.config)

    def configure_batch(self, episode_ids: list[int]) -> None:
        self.episode_records = []
        object_positions = [np.zeros((len(episode_ids), 3), dtype=np.float32) for _ in self.object_views]
        object_orientations = [
            np.tile(
                np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                (len(episode_ids), 1),
            )
            for _ in self.object_views
        ]
        for env_index, episode_id in enumerate(episode_ids):
            env_random = random.Random(seed + episode_id * 104729)
            count = env_random.randint(
                int(self.config["clutter_min_objects"]),
                int(self.config["clutter_max_objects"]),
            )
            selected, kinds, table_height = self.scene_layout(env_random, count, env_index)
            count = len(kinds)
            color_names = list(COLORS)
            env_random.shuffle(color_names)
            scene_objects = []
            for slot, position in enumerate(selected):
                kind = kinds[slot]
                color_name = color_names[slot % len(color_names)]
                collision = self.object_assets[kind]["collision"]
                center_height = (
                    float(collision["radius"])
                    if collision["shape"] == "sphere"
                    else float(collision["height"]) / 2.0
                )
                x, y, object_yaw = self.spawn_pose(env_random, slot, position)
                local = np.array(
                    [
                        x, y,
                        table_height + center_height + 0.002,
                    ],
                    dtype=np.float32,
                )
                world_position = self.env_origins[env_index] + local
                object_positions[slot][env_index] = world_position
                object_orientations[slot][env_index] = np.asarray(
                    [math.cos(object_yaw / 2.0), 0.0, 0.0, math.sin(object_yaw / 2.0)],
                    dtype=np.float32,
                )
                slot_path = f"{self.env_paths[env_index]}/objects/slot_{slot}"
                activate_object(self.stage, slot_path, kind, color_name, self.object_assets)
                scene_objects.append(
                    {
                        "instance_id": f"env{env_index}_slot{slot}",
                        "slot": slot,
                        "type": kind,
                        "color": color_name,
                        "is_target": slot == 0,
                        "initial_position": local.tolist(),
                        "initial_orientation_wxyz": object_orientations[slot][
                            env_index
                        ].tolist(),
                        "collision_proxy": collision,
                        "appearance_usd": self.object_assets[kind].get("appearance_usd", ""),
                    }
                )
            far_position = self.env_origins[env_index] + np.array([0.0, 0.0, -2.0])
            for slot in range(count, len(self.object_views)):
                object_positions[slot][env_index] = far_position
                for kind in self.object_assets:
                    if self.object_assets[kind].get("target_only"):
                        continue
                    proxy = self.stage.GetPrimAtPath(
                        f"{self.env_paths[env_index]}/objects/slot_{slot}/proxy_{kind}"
                    )
                    enable_proxy(proxy, False)
                    UsdGeom.Imageable(proxy).MakeInvisible()
                    appearance = self.stage.GetPrimAtPath(
                        f"{self.env_paths[env_index]}/objects/slot_{slot}/appearance_{kind}"
                    )
                    if appearance.IsValid():
                        UsdGeom.Imageable(appearance).MakeInvisible()

            self.episode_records.append({
                "episode_id": episode_id, "seed": seed + episode_id * 104729,
                "objects": scene_objects, "target": scene_objects[0],
            })

        self.configure_physics()
        for slot, view in enumerate(self.object_views):
            padded = np.zeros((args.num_envs, 3), dtype=np.float32)
            padded_orientations = np.zeros((args.num_envs, 4), dtype=np.float32)
            padded_orientations[:, 0] = 1.0
            padded[: len(episode_ids)] = object_positions[slot]
            padded_orientations[: len(episode_ids)] = object_orientations[slot]
            if len(episode_ids) < args.num_envs:
                padded[len(episode_ids) :] = self.env_origins[len(episode_ids) :] + [0, 0, -2]
            view.set_world_poses(
                positions=torch.as_tensor(padded, device=self.device),
                orientations=torch.as_tensor(
                    padded_orientations, device=self.device
                ),
            )
            view.set_velocities(
                torch.zeros((args.num_envs, 6), device=self.device)
            )

        q = self.reset_joint_positions.clone()
        anchor = torch.tensor(
            self.config.get("arm_reset", [0.17, -0.27, -1.35, 2.28, 1.22, 0.92, 1.57]),
            device=q.device,
            dtype=q.dtype,
        )
        for env_index, episode_id in enumerate(episode_ids):
            generator = torch.Generator(device=q.device)
            generator.manual_seed(self.arm_reset_seed(episode_id))
            jitter = (torch.rand(7, generator=generator, device=q.device) - 0.5) * 0.06
            q[env_index, self.arm_indices] = anchor + jitter
            q[env_index, self.finger_indices] = 0.044
        self.joint_targets = q.clone()
        self.robots.set_joint_positions(q)
        self.robots.set_joint_velocities(torch.zeros_like(q))
        self.robots.set_joint_position_targets(q)
        for _ in range(int(self.config["settle_steps"])):
            self.world.step(render=False)

        initial_positions, _ = self.object_views[0].get_world_poses()
        for env_index, record in enumerate(self.episode_records):
            record["initial_target_world_position"] = json_value(initial_positions[env_index])
            self.log("episode_started", episode=record["episode_id"], target=record["target"])

    def move_end_effectors(self, targets, orientations, phase: str, active=None, tolerance_scale=1.0) -> list[bool]:
        count = len(self.episode_records)
        target_pos = torch.as_tensor(targets, device=self.device, dtype=torch.float32)
        target_quat = torch.as_tensor(orientations, device=self.device, dtype=torch.float32)
        active = torch.as_tensor(
            [True] * count if active is None else active, device=self.device, dtype=torch.bool
        )
        converged = torch.zeros(count, dtype=torch.bool, device=self.device)
        if not bool(torch.any(active)):
            return [False] * count
        eye = torch.eye(6, device=self.device).unsqueeze(0).repeat(count, 1, 1)
        damping = float(self.config["ik_damping"])
        gain = float(self.config["ik_gain"])
        for step in range(int(self.config["phase_timeout_steps"])):
            positions, quaternions = self.get_link_world_poses(self.ee_link_index)
            positions = positions[:count]
            quaternions = quaternions[:count]
            position_error = target_pos - positions
            rotation_error = quaternion_error(target_quat, quaternions)
            converged = (
                torch.linalg.norm(position_error, dim=-1)
                <= tolerance_scale * float(self.config["ik_position_tolerance"])
            ) & (
                torch.linalg.norm(rotation_error, dim=-1)
                <= tolerance_scale * float(self.config["ik_orientation_tolerance"])
            )
            if bool(torch.all(converged | ~active)):
                break
            jacobians = self.robots.get_jacobians()[:count]
            fixed_base = jacobians.shape[1] == len(self.robots.body_names) - 1
            jacobian_index = self.ee_link_index - int(fixed_base)
            column_offset = 0 if fixed_base else 6
            jacobian = jacobians[:, jacobian_index, :, :][:, :, [i + column_offset for i in self.arm_indices]]
            # Bound Cartesian corrections so descent does not sweep a finger
            # sideways through the object while solving the final waypoint.
            position_error = position_error * torch.clamp(
                self.config.get("max_control_step_m", .01) /
                torch.linalg.norm(position_error, dim=-1, keepdim=True).clamp_min(1e-9), max=1.0)
            rotation_error = rotation_error * torch.clamp(
                0.05 / torch.linalg.norm(rotation_error, dim=-1, keepdim=True).clamp_min(1e-9), max=1.0)
            error = torch.cat((position_error, rotation_error), dim=-1).unsqueeze(-1)
            jj_t = jacobian @ jacobian.transpose(1, 2)
            regularized = jj_t + (damping * damping) * eye
            delta = jacobian.transpose(1, 2) @ torch.linalg.solve(regularized, error)
            q = self.robots.get_joint_positions()
            current_arm = q[:count, self.arm_indices]
            posture = self.arm_posture_delta(jacobian, regularized, current_arm)
            arm_q = current_arm + torch.clamp(gain * delta.squeeze(-1) + posture, -0.08, 0.08)
            arm_q = torch.maximum(
                torch.minimum(arm_q, self.upper_limits[:count, self.arm_indices]),
                self.lower_limits[:count, self.arm_indices],
            )
            q[:count, self.arm_indices] = torch.where(
                (converged | ~active).unsqueeze(-1), self.joint_targets[:count, self.arm_indices], arm_q
            )
            self.joint_targets[:count, self.arm_indices] = q[:count, self.arm_indices]
            control_start = float(self.world.current_time)
            before = self.robots.get_joint_positions().clone()
            command = self.joint_targets.clone()
            self.robots.set_joint_position_targets(self.joint_targets)
            for _ in range(int(self.config["control_decimation"])):
                self.world.step(render=False)
            if self.record_control(phase, control_start, before, command):
                return [False] * count
        positions, quaternions = self.get_link_world_poses(self.ee_link_index)
        converged = (
            torch.linalg.norm(target_pos - positions[:count], dim=-1)
            <= tolerance_scale * float(self.config["ik_position_tolerance"])
        ) & (
            torch.linalg.norm(quaternion_error(target_quat, quaternions[:count]), dim=-1)
            <= tolerance_scale * float(self.config["ik_orientation_tolerance"])
        )
        self.log("motion_phase_finished", phase=phase,
                 converged=json_value(converged & active),
                 joint_positions=json_value(self.robots.get_joint_positions()),
                 joint_targets=json_value(self.joint_targets))
        return json_value(converged & active)

    def command_gripper(self, openings: list[float], phase: str, active=None) -> None:
        if active is not None and not any(active):
            return
        q = self.joint_targets.clone()
        target = torch.as_tensor(openings, device=q.device, dtype=q.dtype).unsqueeze(-1)
        if active is not None:
            mask = torch.as_tensor(active, device=q.device).unsqueeze(-1)
            target = torch.where(mask, target, q[:len(openings), self.finger_indices])
        q[: len(openings), self.finger_indices] = target
        self.joint_targets = q
        self.robots.set_joint_position_targets(q)
        for step in range(30):
            control_start = float(self.world.current_time)
            before = self.robots.get_joint_positions().clone()
            command = self.joint_targets.clone()
            self.world.step(render=False)
            if self.record_control(phase, control_start, before, command):
                return

    def run_batch(self, episode_ids: list[int]) -> None:
        self.world.reset()
        self.configure_batch(episode_ids)
        phases = self.execute_path(len(episode_ids))
        for _ in range(int(self.config["settle_steps"])):
            self.world.step(render=False)
        self.finish_batch(phases)

    def close(self) -> None:
        if hasattr(self, "world"):
            self.world.stop()
