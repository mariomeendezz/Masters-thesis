"""Merge final evaluation metrics and prediction archives across Slurm seeds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from merge_search import (
    CLASSICAL_MODELS,
    DIRECT_SECTION,
    GRID_DIRECTORY,
    PROJECT_ROOT,
    QRC_SECTION,
    QUANTUM_MODELS,
    RAW_JOINT_MODEL,
    publish_outputs,
)
from summarize_results import summarize_results


def collect_model(base: Path, model: str, horizon: int, seeds: range) -> dict[Path, bytes]:
    shards = []
    outputs = {}
    for seed in seeds:
        shard_dir = base / "shards" / model / f"seed_{seed}"
        path = shard_dir / f"{model}.csv"
        shard = pd.read_csv(path)
        expected = {"seed": seed, "model": model, "horizon": horizon}
        if len(shard) != 1 or any(column not in shard or shard.at[0, column] != value for column, value in expected.items()):
            raise ValueError(f"Incomplete or incompatible final output: {path}")
        if shards and not shard.columns.equals(shards[0].columns):
            raise ValueError(f"Final columns differ between seeds: {path}")
        shards.append(shard)

        filename = f"{model}_seed_{seed}.npz"
        archive = shard_dir / "predictions" / filename
        with np.load(archive) as predictions:
            forecast = predictions["y_pred"]
            origins = predictions["target_start"]
            if (
                forecast.ndim != 3
                or not len(forecast)
                or forecast.shape[1:] != (horizon, int(shard.at[0, "out_channels"]))
                or origins.shape != (len(forecast),)
                or not np.isfinite(forecast).all()
            ):
                raise ValueError(f"Incomplete or incompatible predictions: {archive}")
        outputs[base / "predictions" / filename] = archive.read_bytes()

    merged = pd.concat(shards, ignore_index=True)
    summarize_results(merged)  # Check the seed set, metrics and common metadata.
    outputs[base / f"{model}.csv"] = merged.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("horizon", type=int, choices=(10, 20))
    parser.add_argument("--group", choices=("classical", "quantum", "raw-joint"), required=True)
    args = parser.parse_args()

    if args.group == "quantum":
        sections = ((DIRECT_SECTION, QUANTUM_MODELS),)
        seeds = range(1, 8)
    elif args.group == "raw-joint":
        sections = ((QRC_SECTION, (RAW_JOINT_MODEL,)),)
        seeds = range(5, 25)
    else:
        sections = ((DIRECT_SECTION, CLASSICAL_MODELS), (QRC_SECTION, CLASSICAL_MODELS))
        seeds = range(5, 25)
    outputs = {}
    for section, models in sections:
        base = PROJECT_ROOT / "results" / section / f"horizon_{args.horizon}" / "final_results" / GRID_DIRECTORY
        for model in models:
            outputs.update(collect_model(base, model, args.horizon, seeds))
    publish_outputs(outputs)


if __name__ == "__main__":
    main()
