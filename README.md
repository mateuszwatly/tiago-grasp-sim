# TIAGo procedural grasp training

Train a TIAGo arm and parallel gripper in Isaac Sim 6.2. The policy chooses a grasp and adjusts the wrist trajectory from simulator geometry, poses, mass and friction. The simulator verifies finger contact, lift, hold and transport.

## Run

From the repository root, with the [local inputs](#local-inputs) in place, start or resume training and inspect progress.

```bash
./scripts/procedural-rl.sh train
python3 scripts/grocery_progress.py
docker logs --tail 30 -f tiago-procedural-rl-810205
```

The default run uses seed 810205, 36,000 grasp attempts and 1,000 PPO updates. Evaluation is additional. Each update uses 12 scenes with three grasp candidates per scene. The progress report counts only the preferred candidate. Use the fixed selection panel to compare checkpoints, and the fresh bowl scenes and larger audits to assess generalization.

To stop after the current update and its scheduled evaluation, signal Python inside the container.

```bash
docker exec tiago-procedural-rl-810205 sh -c 'kill -TERM "$(pgrep -P 1 -x python3)"'
```

The same train command restarts the existing container with its original settings. To create another run, choose a new `SEED`. You can also set `EPISODES_RL` to a multiple of 36 and `CHECKPOINT` to a project-relative path. Use `python3 scripts/grocery_progress.py --procedural SEED` with that numeric seed.

Outputs live under `recordings/procedural_rl_<seed>/`. The trainer saves the policy, optimizer, random state, curriculum, selection panel and replay queue in `latest.pt`. The overall and family checkpoints are `best.pt`, `best_groceries.pt` and `best_dishware.pt`.

## Generate and preview scenes

With Python 3.9+ and the local YCB metadata, generate scene descriptions without starting Isaac. Preview runs the policy once per scene in a separate container without updating the model.

```bash
python3 isaac_sim/procedural_scenes.py --seed 920001 --count 16 > /tmp/scenes.jsonl
python3 isaac_sim/procedural_scenes.py --target bowl --layout shelf --seed 17
./scripts/procedural-rl.sh preview /tmp/scenes.jsonl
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

To rebuild missing assets, use the TIAGo source image and the Isaac container. The archived Docker build supplies the robot description if the source image is missing.

```bash
docker build -t tiago-grasp:jazzy-harmonic archived/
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
- [Curriculum](isaac_sim/mixed_curriculum.py) mixes four grocery scenes, four bowl sizes, two other dishware scenes and two focus scenes. The focus advances based on the last 48 preferred focus outcomes.
- [PPO](isaac_sim/ppo.py) learns from preferred returns and trains the grasp ranker on the three measured returns.
- [Physical policy](isaac_sim/physical_policy.py) proposes grasp sites. [Grasp execution](isaac_sim/physical_grasp.py) and the [Isaac runtime](isaac_sim/isaac_runtime.py) control the robot and measure contact.
- [Archived workflows](archived/README.md) cover the earlier Gazebo stack, dataset collection and previous training stages.
