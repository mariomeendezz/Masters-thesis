"""Summarize final forecasting results across seeds for every model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_COLUMNS = {
    "seed",
    "model",
    "test_mae",
    "test_rmse",
    "execution_time_seconds",
}

# These values are produced independently for every final-evaluation seed.
# Every other column is metadata and must therefore be constant for one model.
RUN_METRIC_COLUMNS = (
    "test_loss",
    "test_mae",
    "test_rmse",
    "execution_time_seconds",
)


def resolve_project_path(path: Path) -> Path:
    """Resolve relative CLI paths from the project root."""
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def same_path(left: Path, right: Path) -> bool:
    """Compare resolved paths using the platform's case-sensitivity rules."""
    return os.path.normcase(str(left.resolve())) == os.path.normcase(
        str(right.resolve())
    )


def load_final_results(results_dir: Path, output_path: Path) -> pd.DataFrame:
    """Load all final-result CSV files, excluding the requested output file."""
    csv_paths = [
        csv_path
        for csv_path in sorted(results_dir.glob("*.csv"))
        if not same_path(csv_path, output_path)
    ]
    if not csv_paths:
        raise ValueError(f"No final-result CSV files found in {results_dir}")

    frames: list[pd.DataFrame] = []
    for csv_path in csv_paths:
        try:
            frame = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"Empty CSV file: {csv_path}") from exc

        if frame.empty:
            raise ValueError(f"CSV file has no result rows: {csv_path}")

        missing_columns = REQUIRED_COLUMNS - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"Missing columns in {csv_path}: "
                f"{', '.join(sorted(missing_columns))}"
            )
        frames.append(frame)

    return pd.concat(frames, ignore_index=True, sort=False)


def validate_seeds(group: pd.DataFrame, model: str) -> pd.Series:
    """Return valid integer seeds and reject duplicates for one model."""
    numeric = pd.to_numeric(group["seed"], errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if (
        numeric.isna().any()
        or not np.isfinite(values).all()
        or not np.equal(values, np.floor(values)).all()
        or (numeric < 0).any()
    ):
        raise ValueError(
            f"Model '{model}' contains missing, negative or non-integer seeds"
        )

    seeds = numeric.astype("int64")
    if seeds.duplicated().any():
        duplicates = sorted(seeds[seeds.duplicated(keep=False)].unique())
        duplicate_text = ", ".join(str(seed) for seed in duplicates)
        raise ValueError(f"Duplicate seeds for model '{model}': {duplicate_text}")
    return seeds


def validate_metric(
    group: pd.DataFrame,
    column: str,
    model: str,
) -> pd.Series:
    """Return one finite, non-negative per-seed metric as numeric values."""
    numeric = pd.to_numeric(group[column], errors="coerce")
    if (
        numeric.isna().any()
        or not np.isfinite(numeric.to_numpy(dtype=float)).all()
        or (numeric < 0).any()
    ):
        raise ValueError(
            f"Column '{column}' contains invalid values for model '{model}'"
        )
    return numeric


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Return one row per model with final metrics averaged across seeds."""
    missing_columns = REQUIRED_COLUMNS - set(results.columns)
    if missing_columns:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing_columns))
        )
    if results.empty:
        raise ValueError("No final-result rows to summarize")
    if results["model"].isna().any():
        raise ValueError("Column 'model' contains missing values")

    model_names = results["model"].astype(str).str.strip()
    if model_names.eq("").any():
        raise ValueError("Column 'model' contains empty values")
    results = results.copy()
    results["model"] = model_names

    metric_columns = [
        column for column in RUN_METRIC_COLUMNS if column in results.columns
    ]
    metadata_columns = [
        column
        for column in results.columns
        if column not in {"seed", *metric_columns}
    ]

    records: list[dict[str, object]] = []
    for model, group in results.groupby("model", sort=True, dropna=False):
        validate_seeds(group, model)

        varying_columns = [
            column
            for column in metadata_columns
            if group[column].nunique(dropna=False) != 1
        ]
        if varying_columns:
            raise ValueError(
                f"Model '{model}' has attributes that change between seeds: "
                + ", ".join(varying_columns)
            )

        record = {
            column: group.iloc[0][column]
            for column in metadata_columns
        }
        record["n_seeds"] = len(group)
        for column in metric_columns:
            values = validate_metric(group, column, model)
            record[f"mean_{column}"] = float(values.mean())
        records.append(record)

    output_columns = [
        *metadata_columns,
        "n_seeds",
        *(f"mean_{column}" for column in metric_columns),
    ]
    return pd.DataFrame.from_records(records, columns=output_columns)


def summarize_directory(results_dir: Path, output_path: Path) -> Path:
    """Summarize a directory of per-seed result CSVs into ``output_path``."""
    results_dir = resolve_project_path(results_dir)
    output_path = resolve_project_path(output_path)

    if not results_dir.is_dir():
        raise ValueError(f"Final-results directory not found: {results_dir}")
    if output_path.suffix.casefold() != ".csv":
        raise ValueError(f"Output path must be a CSV file: {output_path}")

    results = load_final_results(results_dir, output_path)
    summary = summarize_results(results)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        summary.to_csv(temporary_path, index=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Average final MAE, RMSE, loss and execution time across seeds "
            "for every model in a directory."
        )
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        help="Directory containing the final per-seed model CSV files",
    )
    parser.add_argument(
        "output_path",
        type=Path,
        help="Destination CSV for the one-row-per-model summary",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_path = summarize_directory(args.results_dir, args.output_path)
    print(f"Saved final-results summary: {output_path}")


if __name__ == "__main__":
    main()
