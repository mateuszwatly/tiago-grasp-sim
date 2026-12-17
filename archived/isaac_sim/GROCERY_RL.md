# Training TIAGo to lift groceries and dishware

The default trainer uses finger contacts, friction and gravity throughout the pickup. The target stays a dynamic rigid body. The policy controls the seven arm joints through inverse kinematics and the two gripper fingers through a symmetric opening command. The wheels, torso and head keep their reset targets.

## Procedural scenes

Generate compact JSONL scene recipes with ordinary Python 3.9+ from the project root. This uses the local YCB metadata and does not start Isaac.

```bash
python3 isaac_sim/procedural_scenes.py --seed 920001 --count 16 > /tmp/scenes.jsonl
python3 isaac_sim/procedural_scenes.py --target bowl --layout shelf --seed 17
```

Each line contains the layout, target shape parameters or YCB scale, mass, friction, table geometry, fixed panels, lighting, clutter, positions and yaw angles. The seed also determines arm jitter. Keep the recipe and original assets to reproduce requested conditions. PhysX settling and outcomes can vary. Use distinct starting seeds and a common `--stride` to partition a sequence across workers, for example seeds 100 and 101 with stride 2.

- `isolated` gives one target. `table` adds nearby clutter. `counter` adds a backsplash. `bin` adds four low walls. `shelf` has a back, sides and a top. All use randomized table dimensions and heights.
- The generator varies dish radius, height, wall thickness, flare, lip and handle dimensions where applicable. Open boxes and trays have square bases. Groceries use uniformly scaled YCB scans and hulls. Material labels represent mass and friction priors. They do not model deformation or changes in appearance.
- Placement reserves room for the full footprint including handles. It does not guarantee reachability. Walls participate in simulation but are absent from the policy's clutter observation and preflight estimate.

### Preview or train

The preview executes one preferred grasp per recipe without optimizer updates. Both modes use detached containers, a read-only project mount, private simulator caches and a writable run directory. The first launch may spend several minutes compiling shaders.

```bash
./scripts/procedural-rl.sh preview /tmp/scenes.jsonl
docker logs -f tiago-procedural-preview-810205
```

Look for `summary.json` and `updates/rollout_*.json` in the printed preview directory. Invalid resets are recorded separately in the rollout files. Set `SEED` to give simultaneous previews different container names. Each worker runs its own Isaac process and requires GPU memory.

```bash
SEED=810205 EPISODES_RL=36000 CHECKPOINT=recordings/grocery_rl_mixed/best.pt ./scripts/procedural-rl.sh train
python3 scripts/grocery_progress.py --procedural 810205
docker logs --tail 30 -f tiago-procedural-rl-810205
```

The long run above uses the mixed policy selected at update 8, a fresh optimizer and 1,000 updates. It generates 12 scene slots per update and runs three grasps per slot. The launcher defaults for new containers without overrides are the original physical best checkpoint and 341 updates. Compare results with procedural update zero because the fixed scenes differ from the earlier mixed run.

To stop cleanly after the current update and its scheduled evaluation, run

```bash
docker exec tiago-procedural-rl-810205 sh -c 'kill -TERM "$(pgrep -P 1 -x python3)"'
```

Training generates new recipes directly at reset. Half of the grocery slots retain nominal geometry. A FIFO queue stores up to 128 preferred training failures with opposing contact. At most one of the ten regular slots per update can revisit a matching target from the queue. Each group of three candidates shares its scene. The two focus slots always use fresh recipes. Evaluation and selection never populate the queue.

Set `SEED`, `EPISODES_RL` (multiple of 36) and `CHECKPOINT` (project-relative physical or mixed weights) before creating a new training container. A repeated train command with the same seed starts the existing container with its original settings. The run writes `recordings/procedural_rl_<seed>/` and restores the replay queue, optimizer, RNG, panel and curriculum from `latest.pt`. Separate workers have independent policies and optimizers. The original mixed trainer continues using its own output and sampling rules.

## Mixed physical training

Start or resume the mixed run from the project root.

```bash
./scripts/grocery-rl.sh --mixed
docker logs --tail 30 -f tiago-grocery-rl-mixed
```

To compare the fixed panel with update zero and inspect recent preferred grasps and independent evaluations, run `python3 scripts/grocery_progress.py`. Counts show successes over attempts.

The first launch initializes the entire physical policy from `recordings/grocery_rl_physical/best.pt` and starts a fresh optimizer. Later launches resume `recordings/grocery_rl_mixed/latest.pt`. The output directory also contains `best.pt`, `best_groceries.pt` and `best_dishware.pt`. Each saves a complete policy. To stop after the next checkpoint, use

```bash
docker exec tiago-grocery-rl-mixed sh -c 'kill -TERM "$(pgrep -P 1 -x python3)"'
```

Every update mixes 12 new scenes and three candidate grasps per scene.

| Scenes | Targets |
|---|---|
| 4 | Rotating grocery groups including apples, bananas, cans, boxes and irregular fruit |
| 4 | One of each bowl size |
| 2 | One drinking vessel and one of pan, plate, tray or open box |
| 2 | Current focus skill |

A small penalty on changes to the actor's grocery outputs anchors them to the warm start. The focus advances using the last 48 preferred focus outcomes on fresh training scenes, with a new window after each promotion. The first three levels require 75% for small bowls, 70% for standard bowls and 60% for large and deep bowls together. These count verified lifts of 3 cm without drops or wrong lifts. Mixed dishware then requires 60% transport before moving to full clutter and physics variation, where the tracking goal is 50%. All categories remain in rotation even if promotion stalls. The two oversized targets that failed every preflight in the original run are confined to the audit.

The mixed planner adds deeper rim poses with different inner and outer pad depths, ranks them for open finger clearance and extra lift reach, and reduces roll for those poses. After closure a slow 16 mm wrist lift checks opposing contact, finger opening, slip and object rise. Failed probes and early contact loss during the first lift can use the single recovery attempt. The reward emphasizes verified loading, progress and completed transport. Tilt above 45 degrees costs reward for bowls and drinking vessels. Transport still permits tilt, so check `upright_transports` separately. The controller handles probing and recovery outside the learned trajectory.

Under `recordings/grocery_rl_mixed/updates/`, the preferred training summaries in `train_*.json` include `groceries`, `dishware`, `bowls` (the four regular bowl slots) and `focus`. The trial field `stage` describes layout difficulty, while `focus_level` identifies the curriculum level. The reports include mean reward components, peak tilt, early losses and load verification.

- `selection_*.json` uses 16 fixed grocery and 16 fixed dishware scenes. The overall checkpoint maximizes transports, then the weaker family's transport count, upright transports, holds and reward. Family checkpoints use their own transports, holds, retained lifts and reward.
- `eval_*.json` uses two fresh scenes per bowl size at each evaluation. The new panel differs from the original run. Compare against update zero of this run.
- `audit_*.json` runs every 64 updates and at completion with 20 fresh scenes per bowl size plus other dishware, groceries, held-out shapes and oversized objects. Neither rotating panel influences checkpoint selection or promotion. Check invalid resets and per-target denominators.

The sections below describe the original physical and ranked launchers. The mixed run shares their 341-update budget, evaluation cadence and physical success criteria.

## Start and resume

Run one of the following from the repository root. To begin with bowls and cups, use the rim curriculum.

```bash
./scripts/grocery-rl.sh --rims
docker logs --tail 50 -f tiago-grocery-rl-rims
```

To begin with unoccluded groceries and progress through all seven stages, use the default run.

```bash
./scripts/grocery-rl.sh
docker logs --tail 50 -f tiago-grocery-rl-physical
```

Each command creates a detached container or restarts its existing container. Use the same command after stopping. The default budget is 341 PPO updates, with 12 scene seeds and three simulated grasps per seed for 12,276 training attempts. Evaluation is additional.

| Launcher | First stage | Output under `recordings/` |
|---|---|---|
| `--rims` | Bowls and cups | `grocery_rl_rims/` |
| No arguments | Isolated groceries | `grocery_rl_physical/` |
| `--ranked` | Legacy three-yaw policy with attachment | `grocery_rl_ranked/` |

The physical runs initialize the trajectory and matching actor weights from `recordings/grocery_rl_ranked/best.pt`. The ranker and value function learn from the new physical rewards. Each output directory has a separate `latest.pt` with policy, optimizer, RNG, panel and committed update number. A restart restores that file first. The training budget counts committed updates from the beginning of that run.

To stop cleanly after the current update and its scheduled evaluation, signal the Python process. Substitute the corresponding container name for another launcher.

```bash
docker exec tiago-grocery-rl-rims sh -c 'kill -TERM "$(pgrep -P 1 -x python3)"'
```

The run requires the Isaac Sim 6.2 image, the generated TIAGo USD, `models/tiago_grasp_path/path.pt`, the ranked checkpoint and the prepared YCB grocery assets. See [Isaac setup](../ISAAC_SIM.md). To prepare missing groceries, run

```bash
docker compose --env-file .env.isaac -f compose.isaac.yaml run --rm --no-deps \
  --entrypoint /isaac-sim/python.sh isaac-worker-0 isaac_sim/prepare_grocery_assets.py
```

## Choosing a grip

The planner uses simulator poses, collision geometry, mass and friction. It needs this scene state at inference time. The procedural dishware is built from convex pieces with a hollow interior. A jaw can enter the bowl while the other stays outside. Mugs have a loop handle, pans have a bar handle, and trays and boxes have accessible edges. YCB groceries use convex scan hulls. The planner clips the hull against the finite finger pads to measure the local span, including near the ends of elongated items.

For each site the planner samples wrist orientations, estimates swept gripper clearance and checks inverse kinematics for the approach, pregrasp and lift against the measured arm and joint limits. The screen is approximate. It cannot certify collision-free motion for the entire arm. The simulator still measures tracking error, collisions, contact and displacement. If a candidate fails screening the trial records `preflight`.

The actor adjusts 24 controls per scene. They cover wrist position and orientation, upper-arm posture, transit and approach waypoints, position along the chosen part, insertion depth, preshape, grip, wrist roll during lift, lift displacement, and approach, closing and lift speeds. Each session's `physical.json` records their order, controller settings, curriculum and shape dimensions.

For each training layout, three trials share the same sampled action and settled robot and object states. The ranker learns from the relative measured returns. PPO uses the return of the candidate preferred before seeing the outcomes. During evaluation the policy chooses one candidate. A shift over 15 mm or a rotation over 15 degrees during descent or closure, a failed final approach or an unstable closure permits one reopen, 8 cm retreat and replan from current poses.

## Curriculum

| Stage | First update in the default run | Main targets |
|---|---:|---|
| 1 | 0 | Apple, orange and soup can |
| 2 | 32 | Irregular fruit, bottle and meat can |
| 3 | 72 | Small, standard and large bowls, and a cup |
| 4 | 126 | Mug and pan |
| 5 | 178 | Plate, tray, open box and gelatin box |
| 6 | 226 | Mixed groceries, wider layouts and up to eight items |
| 7 | 284 | Deep bowls, wider mugs, more mass and friction variation |

The rim run starts at stage 3 with update zero, so stage 4 begins after 54 updates. Earlier stages are mixed in throughout training. The last two stages draw more heavily from earlier tasks. Peach, sugar box, wide plate and wide tray are reserved for evaluation. The stage schedule is fixed by update number.

## Reading the results

Each update report separates the preferred candidates, alternatives and all attempts. The eight diagnostic scenes use single targets. A separate 32-scene selection panel mixes targets, clutter and physical properties. Both panels run initially, at update 2, every eight updates and at completion. The first selection pass establishes the panel using deterministic reserve seeds for invalid resets. An incomplete panel cannot replace `best.pt`. Checkpoint selection uses completed transports, with mean reward as the tiebreaker.

| Metric | Requirement |
|---|---|
| `stable_grips` | Opposing forces from both fingers on the target in at least 14 of the final 18 closure samples |
| `lifts` | At least 3 cm of target rise after establishing a grip and no wrong lift |
| `holds` | At least 10 cm of rise throughout two simulated seconds, with opposed contact on at least 90% of the steps |
| `transports` | A hold followed by at least 5 cm of horizontal object travel, verified final contact and 10 cm rise, with no drop or wrong lift |

A tilted dish can hang below the fingers. The controller can add up to 10 cm of wrist lift based on measured object height. Slip is measured at an estimated grasp point on the moving object. The reward credits approach, contact, stable grip, 3 cm and 10 cm lifts, hold and transport. It penalizes slip, drops, wrong lifts and clutter displacement. The legacy trainer uses a fixed joint after geometric enclosure and a 2.5 cm lift criterion. Its success rate is a different metric.

Inspect `updates/train_*.json`, `updates/eval_*.json` and `updates/selection_*.json`. Each trial includes candidate parts and poses, feasibility, phase errors, recovery, contact force, rise, tilt, slip, reward terms and the first failed phase. Successful trials also include the wrist plan. The simulator supplies the contact feedback, recovery, extra lift and transport separately from the plan.

To load a physical checkpoint use `GroceryPolicy.load(...)` from `isaac_sim.grocery_policy`. Its `plan` method takes a path observation, settled objects, `table_height` and a live `ArmReach` instance. See `PhysicalTraining.propose` for the controller integration.
