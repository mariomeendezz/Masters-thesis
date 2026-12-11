from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_DIR = (
    PROJECT_ROOT
    / "results"
    / "2- Quantum and classical models"
    / "horizon_10"
    / "hyperparameters_search"
)
OUTPUT_FILENAME = "summarie.csv"

# Values that change between repeated executions of the same configuration.
RUN_RESULT_COLUMNS = {
    "seed",
    "best_epoch",
    "best_val_loss",
    "val_mae",
    "val_rmse",
    "trainable_parameters",
    "execution_time_seconds",
    "is_best",
}

INTEGER_OUTPUT_COLUMNS = {
    "rank",
    "window",
    "horizon",
    "n_points",
    "train_end",
    "val_end",
    "delay",
    "stride",
    "in_channels",
    "out_channels",
    "epochs",
    "patience",
    "batch_size",
    "n_seeds",
    "selected_epoch",
    "trainable_parameters",
    "qubits",
}


def resolve_search_dir(search_dir: Path) -> Path:
    """Resolve relative input paths from the project root."""
    if search_dir.is_absolute():
        return search_dir.resolve()
    return (PROJECT_ROOT / search_dir).resolve()


def load_search_results(search_dir: Path) -> pd.DataFrame:
    """Load every raw hyperparameter-search CSV from one directory."""
    csv_paths = [
        csv_path
        for csv_path in sorted(search_dir.glob("*.csv"))
        if csv_path.name.casefold() != OUTPUT_FILENAME.casefold()
    ]
    if not csv_paths:
        raise ValueError(f"No hyperparameter-search CSV files found in {search_dir}")

    required_columns = {"seed", "dataset", "model", "best_val_loss"}
    frames = []

    for csv_path in csv_paths:
        try:
            frame = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"Empty CSV file: {csv_path}") from exc

        missing_columns = required_columns - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"Missing columns in {csv_path}: "
                f"{', '.join(sorted(missing_columns))}"
            )
        if frame.empty:
            raise ValueError(f"CSV file has no result rows: {csv_path}")
        if frame[["dataset", "model"]].isna().any().any():
            raise ValueError(f"Missing dataset or model values in {csv_path}")

        frames.append(frame)

    return pd.concat(frames, ignore_index=True, sort=False)


def summarize_results(results: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Aggregate seeds and keep the best configurations for every model."""
    if top_n <= 0:
        raise ValueError("top_n must be positive")

    config_columns = [
        column
        for column in results.columns
        if column not in RUN_RESULT_COLUMNS
    ]

    duplicate_key = ["seed", *config_columns]
    if results.duplicated(subset=duplicate_key).any():
        raise ValueError(
            "Duplicate seed/configuration rows found across the input CSV files"
        )

    aggregations: dict[str, tuple[str, str]] = {
        "mean_best_val_loss": ("best_val_loss", "mean"),
        "std_best_val_loss": ("best_val_loss", "std"),
        "n_seeds": ("seed", "nunique"),
    }

    if "best_epoch" in results.columns:
        aggregations["mean_best_epoch"] = ("best_epoch", "mean")
    if "val_mae" in results.columns:
        aggregations["mean_val_mae"] = ("val_mae", "mean")
        aggregations["std_val_mae"] = ("val_mae", "std")
    if "val_rmse" in results.columns:
        aggregations["mean_val_rmse"] = ("val_rmse", "mean")
        aggregations["std_val_rmse"] = ("val_rmse", "std")
    if "trainable_parameters" in results.columns:
        aggregations["trainable_parameters"] = (
            "trainable_parameters",
            "first",
        )
    if "execution_time_seconds" in results.columns:
        aggregations["mean_execution_time_seconds"] = (
            "execution_time_seconds",
            "mean",
        )
        aggregations["std_execution_time_seconds"] = (
            "execution_time_seconds",
            "std",
        )
        aggregations["total_execution_time_seconds"] = (
            "execution_time_seconds",
            "sum",
        )

    summary = (
        results
        .groupby(config_columns, as_index=False, dropna=False)
        .agg(**aggregations)
    )

    if "mean_best_epoch" in summary.columns:
        summary["selected_epoch"] = (
            summary["mean_best_epoch"].round().astype("Int64")
        )

    summary = summary.sort_values(
        ["dataset", "model", "mean_best_val_loss"],
        kind="stable",
        ignore_index=True,
    )
    summary["rank"] = (
        summary
        .groupby(["dataset", "model"], dropna=False)
        .cumcount()
        .add(1)
    )
    summary = summary[summary["rank"] <= top_n].copy()

    aggregate_columns = [
        "mean_best_val_loss",
        "std_best_val_loss",
        "n_seeds",
        "mean_best_epoch",
        "selected_epoch",
        "mean_val_mae",
        "std_val_mae",
        "mean_val_rmse",
        "std_val_rmse",
        "trainable_parameters",
        "mean_execution_time_seconds",
        "std_execution_time_seconds",
        "total_execution_time_seconds",
    ]
    ordered_columns = [
        "dataset",
        "model",
        "rank",
        *[
            column
            for column in config_columns
            if column not in {"dataset", "model"}
        ],
        *[
            column
            for column in aggregate_columns
            if column in summary.columns
        ],
    ]
    summary = summary[ordered_columns].reset_index(drop=True)

    for column in INTEGER_OUTPUT_COLUMNS & set(summary.columns):
        summary[column] = pd.to_numeric(
            summary[column],
            errors="coerce",
        ).astype("Int64")

    return summary


def summarize_directory(search_dir: Path, top_n: int = 5) -> Path:
    """Create ``summarie.csv`` alongside a directory's raw result CSVs."""
    search_dir = resolve_search_dir(search_dir)
    if not search_dir.is_dir():
        raise ValueError(f"Hyperparameter-search directory not found: {search_dir}")

    results = load_search_results(search_dir)
    summary = summarize_results(results, top_n=top_n)
    output_path = search_dir / OUTPUT_FILENAME
    summary.to_csv(output_path, index=False)
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize every hyperparameter-search CSV in a directory and "
            "rank the best configurations for each dataset and model."
        )
    )
    parser.add_argument(
        "search_dir",
        type=Path,
        nargs="?",
        default=DEFAULT_SEARCH_DIR,
        help=(
            "Directory containing the raw CSV files. Relative paths are "
            "resolved from the project root."
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of configurations to keep per dataset and model (default: 5)",
    )
    args = parser.parse_args(argv)

    output_path = summarize_directory(
        search_dir=args.search_dir,
        top_n=args.top_n,
    )
    print(f"Saved hyperparameter summary: {output_path}")


if __name__ == "__main__":
    main()
