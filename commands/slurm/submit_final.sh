#!/bin/bash
set -euo pipefail

batch_script="commands/slurm/final.sbatch"
if [[ ! -f "$batch_script" || ! "${1:-}" =~ ^(classical|quantum)$ ]]; then
    echo "From the project root: bash commands/slurm/submit_final.sh {classical|quantum} [10|20] ..." >&2
    exit 2
fi
group="$1"
shift
if [[ $# -eq 0 ]]; then
    set -- 10 20
fi
for horizon in "$@"; do
    if [[ ! "$horizon" =~ ^(10|20)$ ]]; then
        echo "Expected horizon 10 or 20" >&2
        exit 2
    fi
done

mkdir -p logs/slurm

for horizon in "$@"; do
    if [[ "$group" == quantum ]]; then
        for model in QLSTM QNN iQTransformer; do
            sbatch --array=1-7 --job-name="final-${model}-H${horizon}" \
                "$batch_script" "$model" "$horizon" direct
        done
    else
        for mode in direct qrc; do
            for model in NN LSTM iTransformer; do
                sbatch --array=5-24 --job-name="final-${mode}-${model}-H${horizon}" \
                    "$batch_script" "$model" "$horizon" "$mode"
            done
        done
    fi
done
