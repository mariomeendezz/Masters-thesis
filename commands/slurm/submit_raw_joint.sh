#!/bin/bash
set -euo pipefail

case "${1:-}" in
    search) seeds=0-4 ;;
    final) seeds=5-24 ;;
    *)
        echo "Usage: bash commands/slurm/submit_raw_joint.sh {search|final} [10|20] ..." >&2
        exit 2
        ;;
esac
phase="$1"
shift
batch_script="commands/slurm/$phase.sbatch"
if [[ ! -f "$batch_script" ]]; then
    echo "Run this script from the project root" >&2
    exit 2
fi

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
    sbatch --array="$seeds" --job-name="${phase}-raw-joint-H${horizon}" \
        "$batch_script" iTransformerRawJoint "$horizon" direct
done
