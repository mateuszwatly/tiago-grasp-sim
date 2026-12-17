# Archived TIAGo workflows

The [active project](../README.md) runs procedural, contact-based reinforcement learning in Isaac Sim. This directory preserves earlier workflows and the original versions of modules that also contained dataset collection or legacy training logic.

| Location | What it contains |
| --- | --- |
| [GAZEBO.md](GAZEBO.md), `Dockerfile`, `compose.yaml`, `docker/`, `ros_ws/` | ROS 2 Jazzy and Gazebo Harmonic setup, tabletop generation, MoveIt heuristics, calibration, recording and replay. The Dockerfile can still build the source image for a fresh TIAGo URDF export. |
| [ISAAC_SIM.md](ISAAC_SIM.md), `compose.isaac.yaml`, `isaac_sim/docker/` | Original Isaac Sim dataset workers, including the dual-GPU launcher. |
| [DATASET.md](isaac_sim/DATASET.md), `isaac_sim/dataset_generator.py`, `export_dataset.py`, `convert_splat.py`, `config/` | RGB-D and segmentation collection, teacher paths, geometric grasp attachment, data export and Gaussian splat conversion. |
| `isaac_sim/train_grasp_actor.py`, `train_grasp_path.py`, `grasp_actor.py`, `grasp_path.py` | Early actor and wrist trajectory training. The active runtime still uses the trained wrist trajectory. |
| [GROCERY_RL.md](isaac_sim/GROCERY_RL.md), `isaac_sim/train_grocery_rl.py`, `train_physical_grasp.py`, `train_mixed_grasp.py` and policy modules | Earlier ranked, physical and mixed curricula and their original training instructions. |
| `scripts/` | ROS launchers, X11 setup, dataset budget monitoring, and previous Isaac and RL launchers. |

## Using the archive

Historical commands assume the old repository root. To work on a retired pipeline, copy the repository to a separate directory and overlay the contents of `archived/` at that copy's root. Keep the shared asset tools, arm reach and dishware modules from the active tree. Restore the required data, environment files and weights locally. The earlier training scripts share some output paths and container names with historical runs.

The live trainer imports no archived Python modules. Archived dataset success labels sometimes used an attachment joint and a 2.5 cm lift. Compare them separately from physical transports, which require a sustained hold and horizontal travel.
