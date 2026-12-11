#!/bin/bash
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.err

set -euo pipefail

if [[ $# -ne 3 || ! "$2" =~ ^(10|20)$ ]]; then
    echo "Use commands/slurm/submit_final.sh {classical|quantum} [10|20]" >&2
    exit 2
fi
model="$1"
horizon="$2"
mode="$3"
case "$mode:$model" in
    direct:iTransformerRawJoint)
        section="4- QRC as Feature extractor"
        experiment="src/experiments/forecasting_models_final_evaluation.py"
        ;;
    direct:NN|direct:LSTM|direct:iTransformer|direct:QNN|direct:QLSTM|direct:iQTransformer)
        section="3- Quantum and classical models"
        experiment="src/experiments/forecasting_models_final_evaluation.py"
        ;;
    qrc:NN|qrc:LSTM|qrc:iTransformer)
        section="4- QRC as Feature extractor"
        experiment="src/experiments/qrc_hybrid_final_evaluation.py"
        ;;
    *)
        echo "Unsupported final evaluation: $mode $model" >&2
        exit 2
        ;;
esac

cd "${SLURM_SUBMIT_DIR:?Submit from the project root with sbatch}"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

seed="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
grid="grid_$(python src/search_grid.py)"
root="results/$section/horizon_$horizon"
search_csv="$root/hyperparameters_search/$grid/$model.csv"
shard="$root/final_results/$grid/shards/$model/seed_$seed"
output_path="$shard/$model.csv"
predictions="$shard/predictions/${model}_seed_${seed}.npz"
if [[ ! -s "$search_csv" ]]; then
    echo "Consolidate the search first: $search_csv" >&2
    exit 1
fi
if [[ -s "$output_path" && -s "$predictions" ]]; then
    echo "Final output already exists: $output_path"
    exit 0
fi

exec python -u "$experiment" --seeds "$seed" \
    --hyperparameter_csv "$search_csv" --output_path "$output_path"
