#!/usr/bin/env bash
# Independent Isaac processes with private Kit caches and disjoint output paths.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-}
seed=${SEED:-810205}
episodes=${EPISODES_RL:-36000}
checkpoint=${CHECKPOINT:-recordings/grocery_rl_mixed/best.pt}
options=()
case "$mode" in
    preview)
        [[ $# == 2 && -s $2 ]] || { echo "Supply a JSONL scene manifest" >&2; exit 2; }
        name=tiago-procedural-preview-$seed
        output=recordings/procedural_preview_${seed}_$(date -u +%Y%m%dT%H%M%SZ)
        options=(--rm --cpus=4 --env TIAGO_MANIFEST=/scenes.jsonl -v "$(realpath "$2"):/scenes.jsonl:ro")
        ;;
    train)
        [[ $# == 1 ]] || exit 2
        name=tiago-procedural-rl-$seed
        output=recordings/procedural_rl_$seed
        if docker container inspect "$name" >/dev/null 2>&1; then
            exec docker start "$name"
        fi
        ;;
    *) echo "Usage: $0 preview MANIFEST.jsonl | train" >&2; exit 2 ;;
esac
if [[ ! $seed =~ ^[1-9][0-9]*$ || ! $episodes =~ ^[1-9][0-9]*$ ]] || (( episodes % 36 )); then
    echo "Use a positive SEED and a positive EPISODES_RL divisible by 36." >&2
    exit 2
fi
inputs=(.env.isaac datasets/ycb_grocery/objects.json models/tiago_grasp_path/path.pt
        isaac_sim/assets/generated/tiago_direct/tiago.usd)
if [[ $mode == preview || ! -f $output/latest.pt ]]; then
    inputs+=("$checkpoint")
fi
for path in "${inputs[@]}"; do
    if [[ ! -s $path ]]; then
        echo "Missing $path. See Local inputs in README.md." >&2
        exit 2
    fi
done
source .env.isaac
cache=.isaac_cache/$name
mkdir -p "$output" "$cache"
echo "$name -> $output"
exec docker run -d --name "$name" --no-healthcheck --gpus "device=${ISAAC_GPU_0:-0}" \
    --shm-size=4g --user 0:0 -e ACCEPT_EULA="$ACCEPT_EULA" -e PRIVACY_CONSENT="${PRIVACY_CONSENT:-N}" \
    -e NVIDIA_DRIVER_CAPABILITIES=all -e NVIDIA_VISIBLE_DEVICES="${ISAAC_GPU_0:-0}" \
    -e PYTHONDONTWRITEBYTECODE=1 -w /workspace -v "$PWD:/workspace:ro" \
    -v "$PWD/$cache:/isaac-sim/kit/cache:rw" -v "$PWD/$output:/workspace/$output:rw" "${options[@]}" \
    --entrypoint /isaac-sim/python.sh "${ISAAC_SIM_IMAGE:-nvcr.io/nvidia/isaac-sim:6.2.0}" \
    isaac_sim/train_procedural_grasp.py --config isaac_sim/config/generator.json \
    --objects datasets/ycb_grocery/objects.json --path-policy models/tiago_grasp_path/path.pt \
    --tiago-usd isaac_sim/assets/generated/tiago_direct/tiago.usd --warm-start "$checkpoint" \
    --output "$output" --num-envs 1 --episodes "$episodes" --seed "$seed" --successes-only
