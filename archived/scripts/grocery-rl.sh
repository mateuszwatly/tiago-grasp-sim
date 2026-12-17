#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name=tiago-grocery-rl-physical
trainer=isaac_sim/train_physical_grasp.py
checkpoint=recordings/grocery_rl_ranked/best.pt
output=recordings/grocery_rl_physical
options=()
if [[ ${1:-} == --ranked ]]; then
    name=tiago-grocery-rl-ranked
    trainer=isaac_sim/train_grocery_rl.py
    checkpoint=recordings/grocery_rl/best.pt
    output=recordings/grocery_rl_ranked
    shift
elif [[ ${1:-} == --mixed ]]; then
    name=tiago-grocery-rl-mixed
    trainer=isaac_sim/train_mixed_grasp.py
    checkpoint=recordings/grocery_rl_physical/best.pt
    output=recordings/grocery_rl_mixed
    shift
elif [[ ${1:-} == --rims ]]; then
    name=tiago-grocery-rl-rims
    output=recordings/grocery_rl_rims
    options=(--start-stage 3)
    shift
fi
if (( $# )); then
    echo "Usage: $0 [--mixed | --rims | --ranked]" >&2
    exit 2
fi
if docker container inspect "$name" >/dev/null 2>&1; then
    exec docker start "$name"
fi
exec docker compose --env-file .env.isaac -f compose.isaac.yaml run -d --no-deps \
    --name "$name" --entrypoint /isaac-sim/python.sh isaac-worker-0 \
    "$trainer" --config isaac_sim/config/generator.json \
    --objects datasets/ycb_grocery/objects.json \
    --tiago-usd isaac_sim/assets/generated/tiago_direct/tiago.usd \
    --path-policy models/tiago_grasp_path/path.pt --warm-start "$checkpoint" \
    --output "$output" --num-envs 1 --episodes 12276 --seed 810203 --successes-only "${options[@]}"
