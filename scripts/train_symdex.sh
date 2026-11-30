#!/usr/bin/env bash
# load WANDB_API_KEY from ~/.bashrc if the calling shell doesn't have it
if [ -z "$WANDB_API_KEY" ]; then
  eval "$(grep '^export WANDB_API_KEY=' ~/.bashrc)"
fi
if [ -z "$WANDB_API_KEY" ]; then
  echo "WANDB_API_KEY not set -- aborting"; exit 1
fi
echo "wandb key loaded"

# Train Diffusion Policy on SymDex for all filter methods x seeds.
# Usage: bash scripts/train_symdex.sh [task] [K]
#   e.g. bash scripts/train_symdex.sh threading 100

TASK=${1:-threading}
K=${2:-100}
METHODS=(random deminf deminf_coord)
SEEDS=(1 2 3)

PY=~/miniconda3/envs/openx/bin/python       # openx env's python, no "conda activate" needed
REPO=~/demonstration-information
OUT=/home/qianhui/deminf/symdex_policies/${TASK}
mkdir -p "$OUT/logs"

cd "$REPO" || exit 1
for method in "${METHODS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    name=${method}_k${K}_s${seed}
    if [ -d "$OUT/$name/200000" ]; then        # skip runs that already finished
      echo "[skip] $name"
      continue
    fi
    echo "[$(date '+%F %T')] start $name"
    "$PY" scripts/train.py \
      --config "configs/bc/symdex_filter.py:${TASK},${method},${K},${seed}" \
      --path "$OUT" --name "$name" --include_timestamp=False \
      > "$OUT/logs/${name}.log" 2>&1
    echo "[$(date '+%F %T')] done  $name (exit $?)"
  done
done
