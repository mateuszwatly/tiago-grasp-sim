"""Behavior clone successful high-level actions from an Isaac ML snapshot."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from grasp_actor import ACTION_NAMES, GraspActor, scene_observation


def load_examples(root):
    splits = {key: [] for key in ("train", "validation", "test")}
    seen = set()
    for line in (root / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        if not (row["success"] and row["controls"] and row["scene_key"] not in seen):
            continue
        meta = json.loads((root / row["metadata"]).read_text())
        if not (meta["simulated_lift_verified"] and all(meta["phase_results"].values())
                and meta["object_rise"] >= meta["minimum_verified_lift"]):
            continue
        finger = row["joint_names"].index("gripper_left_finger_joint")
        with (root / row["controls"]).open() as stream:
            close = next(c for c in map(json.loads, stream) if c["phase"] == "close_gripper")
        # Legacy GridCloner sessions used the same horizontal grid (origin Z = 0).
        origin_z = meta.get("environment_origin_world", [0, 0, 0])[2]
        target_z = origin_z + meta["target"]["initial_position"][2]
        action = [math.remainder(meta["approach_selection"]["selected_yaw"], math.tau),
                  meta["waypoints"]["grasp"][2] - target_z, close["joint_position_command"][finger]]
        seen.add(row["scene_key"])
        splits[row["split"]].append((scene_observation(meta["objects"]), action, row["scene_key"]))
    data = {}
    seeds = {}
    for split, samples in splits.items():
        if not samples:
            raise ValueError(f"No command-labelled successes in {split}")
        features, labels, keys = zip(*samples)
        data[split] = torch.stack(features), torch.tensor(labels, dtype=torch.float32)
        seeds[split] = list(keys)
    return data, seeds


def train(root, output, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    data, seeds = load_examples(root)
    x, y = data["train"]
    actor = GraspActor()
    actor.obs_mean.copy_(x.mean(0))
    actor.obs_scale.copy_(x.std(0, unbiased=False).clamp_min(1e-5))
    actor.act_mean.copy_(y.mean(0))
    actor.act_scale.copy_(y.std(0, unbiased=False).clamp_min(0.001))
    optimizer = torch.optim.AdamW(actor.net.parameters(), lr=0.003)
    best = float("inf")
    vx, vy = data["validation"]
    for epoch in range(1, 1001):
        loss = F.mse_loss(actor(x), (y - actor.act_mean) / actor.act_scale)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            validation = F.mse_loss(actor(vx), (vy - actor.act_mean) / actor.act_scale).item()
        if validation < best:
            best, best_epoch, best_weights = validation, epoch, copy.deepcopy(actor.state_dict())
    actor.load_state_dict(best_weights)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(actor.state_dict(), output / "actor.pt")
    restored = GraspActor.load(output / "actor.pt")
    report = {"snapshot": root.as_posix(), "index_sha256": hashlib.sha256(
        (root / "episodes.jsonl").read_bytes()).hexdigest(), "training_seed": seed,
        "selected_epoch": best_epoch, "validation_normalized_mse": best,
        "parameters": sum(p.numel() for p in actor.parameters()), "scene_seeds": seeds}
    for split, (features, labels) in data.items():
        with torch.no_grad():
            error = (restored.decode(restored(features)) - labels).abs().mean(0)
            baseline = (restored.act_mean - labels).abs().mean(0)
        report[split] = {"episodes": len(features), "mae": dict(zip(ACTION_NAMES, error.tolist())),
                         "train_mean_baseline_mae": dict(zip(ACTION_NAMES, baseline.tolist()))}
        print(split, report[split], flush=True)
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    train(args.dataset, args.output, args.seed)
