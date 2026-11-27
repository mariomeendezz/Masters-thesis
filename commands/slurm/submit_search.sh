#!/bin/bash
set -euo pipefail

batch_script="commands/slurm/search.sbatch"
if [[ ! -f "$batch_script" ]]; then
    echo "Run this script from the project root" >&2
    exit 2
fi

if [[ $# -eq 0 ]]; then
    set -- 10 20
fi
for horizon in "$@"; do
    case "$horizon" in
        10|20) ;;
        *) echo "Expected horizon 10 or 20" >&2; exit 2 ;;
    esac
done

mkdir -p logs/slurm

for horizon in "$@"; do
    for model in NN LSTM iTransformer QNN QLSTM iQTransformer; do
        sbatch --job-name="direct-${model}-H${horizon}" \
            "$batch_script" "$model" "$horizon" direct
    done
    for model in NN LSTM iTransformer; do
        sbatch --job-name="qrc-${model}-H${horizon}" \
            "$batch_script" "$model" "$horizon" qrc
    done
done
