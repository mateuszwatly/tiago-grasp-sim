"""Distill verified teacher rollouts into one ordered wrist-pose sequence per scene."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from grasp_path import (CLOSE_ROW, MOTION_PHASES, MOTION_ROWS, GraspPathPolicy, canonical_quaternion,
                        path_observation)
from grasp_actor import WRIST_TO_PAD


def rotation_distance(a, b):
    # Quaternion chord lengths remain accurate near identical orientations.
    b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
    return 4 * torch.atan2((a - b).norm(dim=-1), (a + b).norm(dim=-1))


def teacher_path(row):
    """Sample measured phase interiors at half travelled distance and retain the commanded endpoints."""
    samples = row["wrist_samples"]
    start = torch.tensor(samples[0]["wrist_local_wxyz"])
    if samples[0]["phase"] != "start":
        raise ValueError("Missing initial wrist pose")
    observation = path_observation(row["objects"], start)
    opening = samples[0]["finger_joint_command"]
    closed = row["finger_joint_command"]
    path = [torch.cat((observation[-7:], torch.tensor([opening])))]
    previous = start
    for phase in MOTION_PHASES:
        measured = [s["wrist_local_wxyz"] for s in samples if s["phase"] == phase]
        points = torch.tensor([previous.tolist(), *measured])
        q = canonical_quaternion(points[:, 3:])
        # Combine translation with the arc swept by the tool when the wrist rotates.
        angle = rotation_distance(q[1:], q[:-1])
        distance = torch.linalg.vector_norm(points[1:, :3] - points[:-1, :3], dim=-1) + WRIST_TO_PAD * angle
        progress = torch.cat((torch.zeros(1), distance.cumsum(0)))
        middle = points[(progress - 0.5 * progress[-1]).abs().argmin()]
        goal = torch.tensor(row["phase_goals"][phase])
        finger = torch.tensor([closed if phase == "lift" else opening])
        for pose in (middle, goal):
            path.append(torch.cat((pose[:3], canonical_quaternion(pose[3:]), finger)))
        if phase == "approach":
            path.append(torch.cat((path[-1][:7], torch.tensor([closed]))))
            closure = [s["wrist_local_wxyz"] for s in samples if s["phase"] == "close_gripper"]
            previous = torch.tensor(closure[-1])
        else:
            previous = points[-1]
    return observation, torch.stack(path)


def load_data(session):
    summary = json.loads((session / "summary.json").read_text())
    if not summary["final"]:
        raise ValueError("Teacher collection is still running")
    rows = []
    seeds = set()
    with (session / "rollouts.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            if not (r["success"] and r["pre_attachment_enclosure"]["validated"]
                    and all(r["phase_results"].values()) and r["object_rise"] >= r["minimum_verified_lift"]):
                raise ValueError("Teacher path did not pass the lift criterion")
            if (r["teacher_sha256"] != summary["checkpoint_sha256"]
                    or r["approach_selection"]["method"] != "grasp_actor" or r["seed"] in seeds):
                raise ValueError("Unexpected teacher or duplicate scene")
            seeds.add(r["seed"])
            rows.append((r["seed"], *teacher_path(r)))
    if len(rows) < 10 or len(rows) != summary["completed"]:
        raise ValueError("Insufficient or incomplete teacher trajectories")
    # Hash-sort unique scene seeds, then partition whole episodes. Reproducible
    # counts with small corpora and no dependence on physics completion order.
    rows.sort(key=lambda r: hashlib.sha256(str(r[0]).encode()).digest())
    n = len(rows)
    held = max(1, n // 10)
    data = {}
    for split, subset in (("train", rows[:n-2*held]), ("validation", rows[n-2*held:n-held]),
                          ("test", rows[n-held:])):
        keys, observations, paths = zip(*subset)
        data[split] = list(keys), torch.stack(observations), torch.stack(paths)
    return data, summary


def train(session, output, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    data, summary = load_data(session)
    model = GraspPathPolicy()
    _, x, path = data["train"]
    y = model.encode_labels(x, path)
    model.obs_mean.copy_(x.mean(0))
    model.obs_scale.copy_(x.std(0, unbiased=False).clamp_min(.001))
    model.label_mean.copy_(y.mean(0))
    # Keep sub-millimetre variation and quaternion round-off from dominating the loss.
    floor = torch.tensor(([.002] * 3 + [.008] * 4) * len(MOTION_ROWS) + [.001])
    model.label_scale.copy_(torch.maximum(y.std(0, unbiased=False), floor))
    _, vx, vp = data["validation"]
    vy = (model.encode_labels(vx, vp) - model.label_mean) / model.label_scale
    y = (y - model.label_mean) / model.label_scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    best = float("inf")
    for epoch in range(1, 1501):
        loss = F.mse_loss(model.normalized_prediction(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            validation = F.mse_loss(model.normalized_prediction(vx), vy).item()
        if validation < best:
            best, best_epoch, weights = validation, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    output.mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), output / "path.pt")
    model = GraspPathPolicy.load(output / "path.pt")
    report = {"teacher_session": str(session), "teacher_sha256": summary["checkpoint_sha256"],
              "teacher_attempts": summary["episode_count"], "teacher_successes": summary["completed"],
              "training_seed": seed, "selected_epoch": best_epoch,
              "parameters": sum(p.numel() for p in model.parameters()), "splits": {}}
    for split, (keys, obs, paths) in data.items():
        with torch.no_grad():
            prediction = model(obs)
            # Unique predicted poses only, excluding the input pose and closure hold.
            error = (prediction[:, MOTION_ROWS, :3] - paths[:, MOTION_ROWS, :3]).norm(dim=-1)
            angle = rotation_distance(prediction[:, MOTION_ROWS, 3:7], paths[:, MOTION_ROWS, 3:7])
            report["splits"][split] = {"seeds": keys, "episodes": len(keys),
                  "mean_wrist_position_error_m": error.mean().item(),
                  "mean_wrist_angle_error_deg": angle.rad2deg().mean().item(),
                  "mean_closure_error_m": (prediction[:, CLOSE_ROW, 7] - paths[:, CLOSE_ROW, 7]).abs().mean().item()}
        print(split, len(keys), "mean wrist error (m)", error.mean().item(), flush=True)
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    train(args.session, args.output, args.seed)
