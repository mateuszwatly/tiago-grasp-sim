# TIAGo procedural grasp training

Train a single TIAGo grasp skill in Isaac Sim 6.2. A higher-level planner selects a target. The policy chooses an approach using simulator geometry, poses, mass and friction. The controller closes the fingers and tests the grasp. The planner owns retries, carrying, placing and releasing.

## Skill contract

On a prepared Isaac scene, call `trainer.grasp(instance_id)` once. The caller must bind the intended object to the instrumented slot (`env0_slot0`) before configuration. The method checks the ID, uses the policy mean, and leaves the simulation live with the current joint targets. An invalid ID or unprepared scene raises an exception before motion. The existing preview command prepares each scene and writes this result under `skill_result` in the rollout JSON.

The 16 learned controls end at the approach pose. The simulated fingers then close at a commanded 40 mm/s to their lower joint limit and switch to direct closing effort. The controller disables just the finger position drives and commands up to 16 N per finger, capped by the asset limits. Effort persists through the lift and hold. Call `restore_finger_drives()` before commanding a release. The next trial restores the drives automatically. After 0.2 s of settling, the wrist moves up 14 cm from its measured pose at fixed orientation. There is one attempt, with no regrasp or transport.

A pass requires the target center to remain at least 5 cm above its initial height for one second, opposing target contact for at least 90% of hold samples and at the end, and no detected drop or wrong lift. The result includes `success`, `failure`, `instance_id`, target type, rise in metres, final opposing contact, wrong lift and drop flags. On failure, inspect the scene before another action. A pass establishes short-term retention only. Tilt, slip and clutter displacement are diagnostics. This is a simulator interface and uses privileged object state. Real hardware needs its own force and object handling limits.

## Run

From the repository root, with the [local inputs](#local-inputs) in place, start or resume training and inspect progress.

```bash
./scripts/procedural-rl.sh train
python3 scripts/grocery_progress.py
docker logs --tail 30 -f tiago-procedural-rl-810208
```

Each physical log line gives the scene ID, object, grasp site and outcome. `peak_N` is the maximum weaker-finger force during opposing contact. `lift_median_N` is the median weaker-finger force over lift control samples, counting lost opposition as zero. A dash means no lift samples. `peak_m` and `final_m` are maximum and final target rise in metres. Only `success` means the hold passed.

The default run uses seed 810208, 36,000 grasp attempts and 500 PPO updates. Evaluation is additional. Each update uses 24 scene groups with three grasp candidates per scene. The progress report distinguishes preferred grasps from successes with any candidate. Use the fixed selection panel to compare checkpoints, and the fresh bowl scenes and larger audits to assess generalization.

To stop after the current update and its scheduled evaluation, signal Python inside the container.

```bash
docker exec tiago-procedural-rl-810208 sh -c 'kill -TERM "$(pgrep -P 1 -x python3)"'
```

The same train command restarts the existing container with its original settings. To create another run, choose a new `SEED`. You can also set `EPISODES_RL` to a multiple of 72 and `CHECKPOINT` to a project-relative path. Use `python3 scripts/grocery_progress.py --procedural SEED` with that numeric seed.

The effort controller changes the task specification. Use a new run for it. To start from the policy evaluated during the controller investigation, run `CHECKPOINT=recordings/procedural_rl_810206/best.pt ./scripts/procedural-rl.sh train` before creating the new container. Run `python3 scripts/grocery_progress.py --procedural 810206` to inspect the earlier position-controlled run.

The current model can warm-start from the old 24-action weights by selecting the retained actor outputs. Use a fresh seed for the new task. A previous optimizer checkpoint and transport scores are incompatible with this task. To track the older run use `python3 scripts/grocery_progress.py --procedural 810205`.

Outputs live under `recordings/procedural_rl_<seed>/`. The trainer saves the policy, optimizer, random state, curriculum, selection panel and replay queue in `latest.pt`. The overall and family checkpoints are `best.pt`, `best_groceries.pt` and `best_dishware.pt`.

## Generate and preview scenes

With Python 3.9+ and the local YCB metadata, generate scene descriptions without starting Isaac. Preview runs the policy once per scene in a separate container without updating the model.

```bash
python3 isaac_sim/procedural_scenes.py --fixed-bowl --count 10 > /tmp/fixed-bowl.jsonl
./scripts/procedural-rl.sh preview /tmp/fixed-bowl.jsonl
```

Wait for the preview to finish before starting another with the same seed. To preview different scenes, use a separate seed.

```bash
python3 isaac_sim/procedural_scenes.py --seed 920001 --count 16 > /tmp/scenes.jsonl
python3 isaac_sim/procedural_scenes.py --target bowl --layout shelf --seed 17
SEED=920001 ./scripts/procedural-rl.sh preview /tmp/scenes.jsonl
```

Recipes specify the target shape or scan scale, mass, friction, table geometry, fixed panels, lighting, clutter and requested poses. Layouts include isolated targets, cluttered tables, counters, bins and shelves. Furniture collides physically but is absent from the policy's clutter observation. PhysX settling can vary.

## Local inputs

A fresh clone contains source code. The two trained weights, scans, generated robot assets, credentials, simulator caches and training outputs stay local.

| Path | Purpose |
| --- | --- |
| `.env.isaac` | Local Docker image, GPU and license settings |
| `isaac_sim/assets/generated/tiago_direct/tiago.usd` | Imported robot with its referenced payloads |
| `datasets/ycb_grocery/objects.json` | Collision hulls and references to local YCB meshes |
| `models/tiago_grasp_path/path.pt` | Frozen wrist trajectory network |
| `recordings/grocery_rl_mixed/best.pt` | Default initial 24-action policy, selected at mixed update 8 |

Use Docker with NVIDIA GPU support. Copy `.env.isaac.example` to `.env.isaac` on a new machine and set `ACCEPT_EULA=Y` only after accepting the Isaac Sim license. Restore the two weights from the original training workspace. The trainer checks the trajectory and object metadata hashes against the checkpoint.

To rebuild missing assets, use the TIAGo source image and the Isaac container. The URDF export requires a local `tiago-grasp:jazzy-harmonic` image. Set `TIAGO_SOURCE_IMAGE` to use another image with the same ROS workspace.

```bash
./isaac_sim/scripts/export_tiago_urdf.sh
source .env.isaac
docker run --rm --gpus "device=$ISAAC_GPU_0" -e ACCEPT_EULA="$ACCEPT_EULA" \
  -e PRIVACY_CONSENT="$PRIVACY_CONSENT" -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "$PWD:/workspace" -w /workspace --entrypoint /isaac-sim/python.sh \
  "$ISAAC_SIM_IMAGE" isaac_sim/import_tiago.py \
  --urdf isaac_sim/assets/tiago_source/tiago.urdf \
  --output isaac_sim/assets/generated/tiago_direct/tiago.usd
docker run --rm -e ACCEPT_EULA="$ACCEPT_EULA" -v "$PWD:/workspace" -w /workspace \
  --entrypoint /isaac-sim/python.sh "$ISAAC_SIM_IMAGE" isaac_sim/prepare_grocery_assets.py
```

## Implementation

- [Training entry point](isaac_sim/train_procedural_grasp.py) generates scenes and replays previously failed grasps.
- [Curriculum](isaac_sim/mixed_curriculum.py) uses four groceries, four rotating dishes and 16 focus groups per update. Over 48 preferred focus attempts, require 95% on a fixed bowl, 85% with varied pose, 75% with randomized geometry and physics, then 65% across isolated bowl sizes. The last stage tracks mixed dishware in varied layouts. Training samples the actor even on the fixed scene.
- [PPO](isaac_sim/ppo.py) samples one action per group. Actor credit combines 75% preferred and 25% best measured reward. The ranker compares all three returns. A successful hold earns 1, with up to 0.30 total partial credit for approach, closure and lift. A wrong lift scores −1.
- [Physical policy](isaac_sim/physical_policy.py) proposes grasp sites. [Grasp execution](isaac_sim/physical_grasp.py) and the [Isaac runtime](isaac_sim/isaac_runtime.py) control the robot and measure contact.
- [Skill contract](isaac_sim/grasp_skill.py) defines the deterministic lift test, outcome and reward.
