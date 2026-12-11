"""Merge the Slurm search outputs for the direct and QRC experiments."""

import argparse
import sys
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from search_grid import GRID_DIRECTORY, SEARCH_CONFIGURATIONS
from summarize_hyper_search import RUN_RESULT_COLUMNS


CLASSICAL_MODELS = ("NN", "LSTM", "iTransformer")
RAW_JOINT_MODEL = "iTransformerRawJoint"
QUANTUM_MODELS = ("QNN", "QLSTM", "iQTransformer")
QUANTUM_SEARCH_SEEDS = (0, 25, 26)
DIRECT_SECTION = "3- Quantum and classical models"
QRC_SECTION = "4- QRC as Feature extractor"
HYPERPARAMETERS = ["batch_size", "dropout", "lr"]


def load_search_shard(path: Path, model: str, horizon: int, seed: int, configurations: tuple) -> pd.DataFrame:
    shard = pd.read_csv(path)
    metadata = {
        "model": model, "dataset": "mackey_glass", "window": 5,
        "horizon": horizon, "washout_steps": 150, "seed": seed,
    }
    metrics = ["best_epoch", "best_val_loss", "val_mae", "val_rmse"]
    required = set(metadata) | set(HYPERPARAMETERS) | set(metrics)
    if (
        len(shard) != len(configurations)
        or not required.issubset(shard.columns)
        or any(not shard[column].eq(value).all() for column, value in metadata.items())
        or set(shard[HYPERPARAMETERS].itertuples(index=False, name=None)) != set(configurations)
        or not ((shard[metrics] >= 0) & (shard[metrics] < float("inf"))).all().all()
        or not (shard["best_epoch"] >= 1).all()
    ):
        raise ValueError(f"Incomplete or incompatible search output: {path}")
    return shard


def load_model_shards(base: Path, model: str, horizon: int) -> pd.DataFrame:
    if model in QUANTUM_MODELS:
        shards = [
            load_search_shard(
                base / "config_shards" / model / f"seed_{seed}" / f"config_{index}.csv",
                model, horizon, seed, (config,),
            )
            for seed in QUANTUM_SEARCH_SEEDS
            for index, config in enumerate(SEARCH_CONFIGURATIONS)
        ]
    else:
        shards = [
            load_search_shard(
                base / "shards" / model / f"seed_{seed}.csv",
                model, horizon, seed, SEARCH_CONFIGURATIONS,
            )
            for seed in range(5)
        ]
    if any(not shard.columns.equals(shards[0].columns) for shard in shards[1:]):
        raise ValueError(f"Search columns differ between shards for {model} in {base}")
    results = pd.concat(shards, ignore_index=True)
    context = results.columns.difference(RUN_RESULT_COLUMNS | set(HYPERPARAMETERS))
    if len(results[context].drop_duplicates()) != 1:
        raise ValueError(f"Search metadata differ between shards for {model} in {base}")
    return results


def save_output(path: Path, content: bytes, previous: bytes | None) -> None:
    """Publish a complete CSV and guard against changes since validation."""
    temporary_file = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file:
            temporary_file.write(content)
        existing = path.read_bytes() if path.exists() else None
        if existing != previous:
            raise FileExistsError(f"Search CSV changed during consolidation: {path}")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def publish_outputs(outputs: dict[Path, bytes]) -> None:
    pending = {}
    for destination, content in outputs.items():
        previous = destination.read_bytes() if destination.exists() else None
        is_csv = destination.suffix == ".csv"
        comparable = previous.replace(b"\r\n", b"\n") if previous and is_csv else previous
        if comparable == content:
            print(f"Already consolidated: {destination}")
            continue
        if previous and (not is_csv or (previous.strip() and not pd.read_csv(BytesIO(previous)).empty)):
            raise FileExistsError(f"Output already contains other results: {destination}")
        pending[destination] = (content, previous)

    for destination, (content, previous) in pending.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        save_output(destination, content, previous)
        print(f"Saved: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("horizon", type=int, choices=(10, 20))
    parser.add_argument("--group", choices=("all", "classical", "quantum", "raw-joint"), default="all")
    args = parser.parse_args()

    sections = []
    if args.group in ("all", "classical"):
        sections.extend(((DIRECT_SECTION, CLASSICAL_MODELS), (QRC_SECTION, CLASSICAL_MODELS)))
    if args.group in ("all", "quantum"):
        sections.append((DIRECT_SECTION, QUANTUM_MODELS))
    if args.group == "raw-joint":
        sections.append((QRC_SECTION, (RAW_JOINT_MODEL,)))

    outputs = {}
    for section, models in sections:
        base = (
            PROJECT_ROOT / "results" / section
            / f"horizon_{args.horizon}" / "hyperparameters_search" / GRID_DIRECTORY
        )
        for model in models:
            results = load_model_shards(base, model, args.horizon)
            outputs[base / f"{model}.csv"] = results.to_csv(index=False, lineterminator="\n").encode("utf-8")
    publish_outputs(outputs)


if __name__ == "__main__":
    main()
