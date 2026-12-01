#!/bin/bash
set -euo pipefail

batch_script="commands/slurm/search.sbatch"
quantum_script="commands/slurm/quantum_search.sbatch"
if [[ ! -f "$batch_script" ]]; then
    echo "Run this script from the project root" >&2
    exit 2
fi

group=all
case "${1:-}" in
    classical|quantum) group="$1"; shift ;;
esac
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

if [[ "$group" != classical ]]; then
    limit="${SLURM_ARRAY_LIMIT:-20}"
    if [[ ! "$limit" =~ ^[1-9][0-9]*$ ]]; then
        echo "SLURM_ARRAY_LIMIT must be a positive integer" >&2
        exit 2
    fi
    configurations=$(.venv/bin/python src/search_grid.py)
    last_task=$(( 3 * configurations - 1 ))
fi

for horizon in "$@"; do
    if [[ "$group" != quantum ]]; then
        for model in NN LSTM iTransformer; do
            sbatch --job-name="direct-${model}-H${horizon}" \
                "$batch_script" "$model" "$horizon" direct
        done
        for model in NN LSTM iTransformer; do
            sbatch --job-name="qrc-${model}-H${horizon}" \
                "$batch_script" "$model" "$horizon" qrc
        done
    fi
    if [[ "$group" != classical ]]; then
        sbatch --job-name="quantum-search-H${horizon}" --array="0-$last_task%$limit" \
            "$quantum_script" "$horizon" "$configurations"
    fi
done
