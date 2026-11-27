"""Merge the Slurm search outputs for the direct and QRC experiments."""

import argparse
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASSICAL_MODELS = ("NN", "LSTM", "iTransformer")
SECTIONS = (
    ("3- Quantum and classical models", CLASSICAL_MODELS + ("QNN", "QLSTM", "iQTransformer")),
    ("4- QRC as Feature extractor", CLASSICAL_MODELS),
)
HYPERPARAMETERS = ["dropout", "batch_size", "lr"]
N_CONFIGURATIONS = 27


def load_model_shards(base: Path, model: str, horizon: int) -> pd.DataFrame:
    shards = []
    expected_grid = None
    for seed in range(5):
        path = base / "shards" / model / f"seed_{seed}.csv"
        shard = pd.read_csv(path)
        expected_metadata = {
            "model": model,
            "dataset": "mackey_glass",
            "window": 5,
            "horizon": horizon,
            "washout_steps": 150,
            "seed": seed,
        }
        required_columns = set(expected_metadata) | set(HYPERPARAMETERS)
        if (
            len(shard) != N_CONFIGURATIONS
            or not required_columns.issubset(shard.columns)
            or any(not shard[column].eq(value).all() for column, value in expected_metadata.items())
            or shard.duplicated(HYPERPARAMETERS).any()
        ):
            raise ValueError(f"Incomplete or incompatible search output: {path}")

        grid = shard[HYPERPARAMETERS].sort_values(HYPERPARAMETERS).reset_index(drop=True)
        if not shards:
            expected_grid = grid
        elif not shard.columns.equals(shards[0].columns) or not grid.equals(expected_grid):
            raise ValueError(f"Search columns or hyperparameters differ between seeds: {path}")
        shards.append(shard)

    return pd.concat(shards, ignore_index=True)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("horizon", type=int, choices=(10, 20))
    args = parser.parse_args()

    outputs = {}
    for section, models in SECTIONS:
        base = (
            PROJECT_ROOT / "results" / section
            / f"horizon_{args.horizon}" / "hyperparameters_search"
        )
        for model in models:
            destination = base / f"{model}.csv"
            results = load_model_shards(base, model, args.horizon)
            content = results.to_csv(index=False, lineterminator="\n").encode("utf-8")
            previous = destination.read_bytes() if destination.exists() else None
            if previous is not None and previous.replace(b"\r\n", b"\n") == content:
                print(f"Already consolidated: {destination}")
                continue
            if previous and previous.strip() and not pd.read_csv(BytesIO(previous)).empty:
                raise FileExistsError(f"Search CSV already contains other results: {destination}")
            outputs[destination] = (content, previous, len(results))

    for destination, (content, previous, n_rows) in outputs.items():
        save_output(destination, content, previous)
        print(f"Saved {n_rows} rows to {destination}")


if __name__ == "__main__":
    main()
