#!/bin/bash
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.err

set -euo pipefail

if [[ $# -ne 2 || ! "$1" =~ ^(10|20)$ || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
    echo "Use commands/slurm/submit_search.sh quantum [10|20]" >&2
    exit 2
fi
horizon="$1"
configurations="$2"
task="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
models=(QLSTM QNN iQTransformer)
if [[ ! "$task" =~ ^[0-9]+$ ]] || (( task >= configurations * ${#models[@]} )); then
    echo "Invalid quantum search task: $task" >&2
    exit 2
fi
model="${models[$(( task / configurations ))]}"
config_index=$(( task % configurations ))

cd "${SLURM_SUBMIT_DIR:?Submit from the project root with sbatch}"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
if [[ "$(python src/search_grid.py)" != "$configurations" ]]; then
    echo "The search grid size changed since submission" >&2
    exit 2
fi

base="results/3- Quantum and classical models/horizon_${horizon}/hyperparameters_search/grid_$configurations"
output_path="$base/config_shards/$model/seed_0/config_$config_index.csv"
if [[ -s "$output_path" ]]; then
    echo "Search output already exists: $output_path"
    exit 0
fi

exec python -u src/experiments/forecasting_models_hyperparameter_search.py mackey-glass \
    --model "$model" --window 5 --horizon "$horizon" --washout_steps 150 \
    --seeds 0 --config-index "$config_index" --output_path "$output_path"
