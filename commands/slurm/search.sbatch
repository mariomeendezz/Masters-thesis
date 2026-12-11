#!/bin/bash
#SBATCH --array=0-4
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.err

set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: sbatch commands/slurm/search.sbatch MODEL HORIZON [direct|qrc]" >&2
    exit 2
fi

model="$1"
horizon="$2"
mode="${3:-direct}"
case "$mode:$model" in
    direct:iTransformerRawJoint)
        experiment="src/experiments/forecasting_models_hyperparameter_search.py"
        section="4- QRC as Feature extractor"
        ;;
    direct:NN|direct:LSTM|direct:iTransformer)
        experiment="src/experiments/forecasting_models_hyperparameter_search.py"
        section="3- Quantum and classical models"
        ;;
    qrc:NN|qrc:LSTM|qrc:iTransformer)
        experiment="src/experiments/qrc_hybrid_hyperparameter_search.py"
        section="4- QRC as Feature extractor"
        ;;
    direct:QNN|direct:QLSTM|direct:iQTransformer)
        echo "Use commands/slurm/submit_search.sh quantum for configurations of quantum models" >&2
        exit 2
        ;;
    *)
        echo "Unsupported model and mode: $model $mode" >&2
        exit 2
        ;;
esac
case "$horizon" in
    10|20) ;;
    *) echo "Expected horizon 10 or 20" >&2; exit 2 ;;
esac

cd "${SLURM_SUBMIT_DIR:?Submit from the project root with sbatch}"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

seed="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
configurations=$(python src/search_grid.py)
base="results/$section/horizon_${horizon}/hyperparameters_search/grid_$configurations"
output_path="$base/shards/$model/seed_${seed}.csv"

if [[ -s "$output_path" ]]; then
    echo "Search output already exists: $output_path" >&2
    exit 1
fi

exec python -u "$experiment" mackey-glass \
    --model "$model" --window 5 --horizon "$horizon" \
    --washout_steps 150 --seeds "$seed" \
    --output_path "$output_path"
