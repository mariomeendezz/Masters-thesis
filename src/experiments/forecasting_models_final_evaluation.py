"""Train selected forecasting configurations on train+validation and test them."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from experiments.forecasting_models_hyperparameter_search import (
    MODEL_NAMES,
    build_dataset,
    build_model,
)
from utils import (
    create_sequences,
    create_tensor_loader,
    reset_seeds,
    test_model,
    train_one_epoch,
)


SEARCH_RESULT_COLUMNS = {
    "seed",
    "best_epoch",
    "best_val_loss",
    "val_mae",
    "val_rmse",
    "trainable_parameters",
    "execution_time_seconds",
    "is_best",
}
TUNED_HYPERPARAMETERS = {"dropout", "batch_size", "lr"}

REQUIRED_SEARCH_COLUMNS = {
    "seed",
    "model",
    "window",
    "horizon",
    "dataset",
    "n_points",
    "train_end",
    "val_end",
    "h",
    "beta",
    "stride",
    "in_channels",
    "repeat_first_channel",
    "out_channels",
    "scale",
    "dropout",
    "batch_size",
    "lr",
    "best_epoch",
    "best_val_loss",
}


def resolve_project_path(path: Path) -> Path:
    """Resolve relative CLI paths from the project root."""
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def python_value(value: object) -> object:
    """Convert pandas/NumPy scalar values into CSV-friendly Python values."""
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def integer_value(
    values: dict[str, object],
    name: str,
    *,
    minimum: int = 1,
) -> int:
    """Read one finite integer-valued field from a selected configuration."""
    value = values.get(name)
    if value is None or pd.isna(value):
        raise ValueError(f"Missing integer field '{name}' in hyperparameter CSV")

    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"Invalid integer field '{name}': {value}")
    integer = int(number)
    if not np.isclose(number, integer):
        raise ValueError(f"Invalid integer field '{name}': {value}")
    if integer < minimum:
        raise ValueError(f"'{name}' must be at least {minimum}, got {integer}")
    return integer


def float_value(
    values: dict[str, object],
    name: str,
    *,
    minimum: float | None = None,
) -> float:
    """Read one finite floating-point field from a selected configuration."""
    value = values.get(name)
    if value is None or pd.isna(value):
        raise ValueError(f"Missing numeric field '{name}' in hyperparameter CSV")

    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"Invalid numeric field '{name}': {value}")
    if minimum is not None and number < minimum:
        raise ValueError(f"'{name}' must be at least {minimum}, got {number}")
    return number


def boolean_value(values: dict[str, object], name: str) -> bool:
    """Parse a strict boolean field without treating the string 'False' as true."""
    value = values.get(name)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
        return bool(int(value))
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
    raise ValueError(f"Invalid boolean field '{name}': {value}")


def validate_integer_series(
    values: pd.Series,
    name: str,
    *,
    minimum: int,
) -> pd.Series:
    """Validate and return one integer-valued search-result column."""
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"Column '{name}' contains missing or invalid values")
    rounded = numeric.round()
    if not np.allclose(numeric.to_numpy(dtype=float), rounded.to_numpy(dtype=float)):
        raise ValueError(f"Column '{name}' must contain integer values")
    if (rounded < minimum).any():
        raise ValueError(f"Column '{name}' must contain values >= {minimum}")
    return rounded.astype(int)


def build_experiment_args(config: dict[str, object]) -> argparse.Namespace:
    """Build the model/dataset namespace used by the search implementation."""
    dataset_name = str(config.get("dataset", "")).strip().replace("-", "_")
    if dataset_name not in {"lorenz", "mackey_glass"}:
        raise ValueError(f"Unsupported dataset in hyperparameter CSV: {dataset_name}")

    model_name = str(config.get("model", "")).strip()
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model in hyperparameter CSV: {model_name}")

    args = argparse.Namespace(
        dataset=dataset_name.replace("_", "-"),
        model=model_name,
        window=integer_value(config, "window"),
        horizon=integer_value(config, "horizon"),
        n_points=integer_value(config, "n_points"),
        train_end=integer_value(config, "train_end"),
        val_end=integer_value(config, "val_end"),
        h=float_value(config, "h", minimum=0.0),
        stride=integer_value(config, "stride"),
        in_channels=integer_value(config, "in_channels"),
        out_channels=integer_value(config, "out_channels"),
        repeat_first_channel=boolean_value(config, "repeat_first_channel"),
        scale=boolean_value(config, "scale"),
        beta=float_value(config, "beta", minimum=0.0),
    )

    if not 0 < args.train_end < args.val_end < args.n_points:
        raise ValueError("Require 0 < train_end < val_end < n_points")
    if args.h <= 0:
        raise ValueError("h must be positive")
    if args.horizon > min(
        args.val_end - args.train_end,
        args.n_points - args.val_end,
    ):
        raise ValueError("horizon must fit inside validation and test segments")
    if args.val_end < args.window + args.horizon:
        raise ValueError("train+validation must cover window and horizon")
    if args.in_channels not in (1, 2, 3) or args.out_channels not in (1, 2, 3):
        raise ValueError("in_channels and out_channels must be between 1 and 3")

    if dataset_name == "lorenz":
        args.sigma = float_value(config, "sigma", minimum=0.0)
        args.rho = float_value(config, "rho")
        if args.sigma <= 0 or args.beta <= 0:
            raise ValueError("Lorenz sigma and beta must be positive")
    else:
        args.delay = integer_value(config, "delay")
        args.coupling = float_value(config, "coupling")
        args.gamma = float_value(config, "gamma", minimum=0.0)
        args.power = float_value(config, "power", minimum=0.0)
        if args.delay / args.h < 1:
            raise ValueError("Mackey-Glass requires delay / h >= 1")
        if min(args.beta, args.gamma, args.power) <= 0:
            raise ValueError("Mackey-Glass beta, gamma and power must be positive")

    if args.model == "QNN" and args.window < 2:
        raise ValueError("QNN requires window >= 2")
    if args.model == "iQTransformer" and args.in_channels != args.out_channels:
        raise ValueError("iQTransformer requires in_channels == out_channels")

    return args


def load_best_configuration(csv_path: Path) -> dict[str, object]:
    """Aggregate a raw search CSV and return its best complete configuration."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        raise ValueError(f"Hyperparameter-search CSV not found or empty: {csv_path}")

    results = pd.read_csv(csv_path)
    if results.empty:
        raise ValueError(f"Hyperparameter-search CSV has no result rows: {csv_path}")

    missing_columns = REQUIRED_SEARCH_COLUMNS - set(results.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns in {csv_path}: {', '.join(sorted(missing_columns))}"
        )

    results["seed"] = validate_integer_series(results["seed"], "seed", minimum=0)
    results["best_epoch"] = validate_integer_series(
        results["best_epoch"],
        "best_epoch",
        minimum=1,
    )
    results["best_val_loss"] = pd.to_numeric(
        results["best_val_loss"],
        errors="coerce",
    )
    if (
        results["best_val_loss"].isna().any()
        or not np.isfinite(results["best_val_loss"].to_numpy(dtype=float)).all()
        or (results["best_val_loss"] < 0).any()
    ):
        raise ValueError("Column 'best_val_loss' contains invalid values")

    if results["model"].nunique(dropna=False) != 1:
        raise ValueError("The search CSV must contain exactly one model")
    if results["dataset"].nunique(dropna=False) != 1:
        raise ValueError("The search CSV must contain exactly one dataset")

    config_columns = [
        column
        for column in results.columns
        if column not in SEARCH_RESULT_COLUMNS
    ]
    context_columns = [
        column
        for column in config_columns
        if column not in TUNED_HYPERPARAMETERS
    ]
    if len(results[context_columns].drop_duplicates()) != 1:
        raise ValueError(
            "The search CSV mixes different experiment contexts. Keep model, "
            "dataset, splits, channels, window and horizon fixed in one file."
        )

    duplicate_columns = ["seed", *config_columns]
    if results.duplicated(subset=duplicate_columns).any():
        raise ValueError("Duplicate seed/configuration rows found in search CSV")

    seed_sets = [
        tuple(sorted(group["seed"].astype(int).tolist()))
        for _, group in results.groupby(config_columns, dropna=False, sort=False)
    ]
    reference_seeds = seed_sets[0]
    if any(seed_set != reference_seeds for seed_set in seed_sets[1:]):
        raise ValueError(
            "Every hyperparameter configuration must contain exactly the same "
            "set of search seeds before final selection"
        )

    summary = (
        results
        .groupby(config_columns, as_index=False, dropna=False)
        .agg(
            mean_best_val_loss=("best_val_loss", "mean"),
            std_best_val_loss=("best_val_loss", "std"),
            mean_best_epoch=("best_epoch", "mean"),
            search_n_seeds=("seed", "nunique"),
        )
        .sort_values(
            ["mean_best_val_loss", "std_best_val_loss"],
            kind="stable",
            na_position="last",
            ignore_index=True,
        )
    )
    best = summary.iloc[0]
    selected_epoch = max(int(round(float(best["mean_best_epoch"]))), 1)
    config = {column: python_value(best[column]) for column in config_columns}
    experiment_args = build_experiment_args(config)
    dropout = float_value(config, "dropout", minimum=0.0)
    batch_size = integer_value(config, "batch_size")
    learning_rate = float_value(config, "lr", minimum=0.0)
    if dropout >= 1:
        raise ValueError(f"dropout must be smaller than 1, got {dropout}")
    if learning_rate <= 0:
        raise ValueError(f"lr must be positive, got {learning_rate}")

    return {
        "args": experiment_args,
        "config": config,
        "dropout": dropout,
        "batch_size": batch_size,
        "lr": learning_rate,
        "mean_best_val_loss": float(best["mean_best_val_loss"]),
        "std_best_val_loss": python_value(best["std_best_val_loss"]),
        "mean_best_epoch": float(best["mean_best_epoch"]),
        "selected_epoch": selected_epoch,
        "search_n_seeds": int(best["search_n_seeds"]),
        "search_seeds": list(reference_seeds),
        "n_configurations": len(summary),
    }


def prepare_final_tensors(
    args: argparse.Namespace,
    dataset: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Build a complete train+validation split and an untouched test split."""
    input_data = dataset[:, :args.in_channels]
    if args.repeat_first_channel:
        input_data = np.repeat(dataset[:, :1], args.in_channels, axis=1)
    target_data = dataset[:, :args.out_channels]

    x_all, y_all, target_start = create_sequences(
        x_data=input_data,
        y_data=target_data,
        window=args.window,
        horizon=args.horizon,
    )
    target_end = target_start + args.horizon
    train_val_mask = target_end <= args.val_end
    test_mask = (
        (target_start >= args.val_end)
        & (target_end <= len(target_data))
    )

    if not train_val_mask.any():
        raise ValueError("No train+validation sequences were generated")
    if not test_mask.any():
        raise ValueError("No test sequences were generated")

    return {
        "x_train_val": torch.from_numpy(x_all[train_val_mask]).float(),
        "y_train_val": torch.from_numpy(y_all[train_val_mask]).float(),
        "x_test": torch.from_numpy(x_all[test_mask]).float(),
        "y_test": torch.from_numpy(y_all[test_mask]).float(),
    }


def source_path_text(path: Path) -> str:
    """Store project-local source paths without tying results to one machine."""
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def normalized_config(selection: dict[str, object]) -> dict[str, object]:
    """Return the selected search configuration with stable scalar types."""
    config = {
        key: python_value(value)
        for key, value in dict(selection["config"]).items()
    }
    args = selection["args"]
    config.update({
        "model": args.model,
        "window": args.window,
        "horizon": args.horizon,
        "dataset": args.dataset.replace("-", "_"),
        "n_points": args.n_points,
        "train_end": args.train_end,
        "val_end": args.val_end,
        "h": args.h,
        "stride": args.stride,
        "in_channels": args.in_channels,
        "repeat_first_channel": args.repeat_first_channel,
        "out_channels": args.out_channels,
        "scale": args.scale,
        "dropout": selection["dropout"],
        "batch_size": selection["batch_size"],
        "lr": selection["lr"],
    })
    return config


def build_result_metadata(
    selection: dict[str, object],
    search_csv: Path,
) -> dict[str, object]:
    """Build the invariant part of every final-evaluation result row."""
    metadata = normalized_config(selection)
    metadata.update({
        "search_n_seeds": selection["search_n_seeds"],
        "search_seeds": json.dumps(selection["search_seeds"]),
        "search_n_configurations": selection["n_configurations"],
        "mean_best_val_loss": selection["mean_best_val_loss"],
        "std_best_val_loss": selection["std_best_val_loss"],
        "mean_best_epoch": selection["mean_best_epoch"],
        "selected_epoch": selection["selected_epoch"],
        "final_train_end": selection["args"].val_end,
        "hyperparameter_csv": source_path_text(search_csv),
    })
    return metadata


def final_result_columns(metadata: dict[str, object]) -> list[str]:
    return [
        "seed",
        *metadata.keys(),
        "test_loss",
        "test_mae",
        "test_rmse",
        "trainable_parameters",
        "execution_time_seconds",
    ]


def series_matches_value(series: pd.Series, value: object) -> np.ndarray:
    """Compare one stored metadata column with its selected scalar value."""
    if value is None or pd.isna(value):
        return series.isna().to_numpy()
    if isinstance(value, (bool, np.bool_)):
        parsed = []
        for item in series:
            try:
                parsed.append(boolean_value({"value": item}, "value"))
            except ValueError:
                parsed.append(None)
        return np.asarray([item is value for item in parsed], dtype=bool)
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        return np.isclose(numeric, float(value), equal_nan=False)
    return (series.astype(str) == str(value)).to_numpy()


def read_existing_results(
    output_path: Path,
    metadata: dict[str, object],
) -> pd.DataFrame:
    """Read and validate a resumable final-result CSV."""
    columns = final_result_columns(metadata)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)

    stored = pd.read_csv(output_path)
    if stored.columns.tolist() != columns:
        raise ValueError(
            f"CSV columns in {output_path} do not match the final-result schema"
        )
    if stored.empty:
        return stored

    for name, value in metadata.items():
        if not series_matches_value(stored[name], value).all():
            raise ValueError(
                f"Existing results in {output_path} use a different '{name}'"
            )

    stored["seed"] = validate_integer_series(stored["seed"], "seed", minimum=0)
    if stored["seed"].duplicated().any():
        raise ValueError(f"Duplicate final-evaluation seeds in {output_path}")
    return stored


def select_final_seeds(
    stored: pd.DataFrame,
    search_seeds: list[int],
    n_seeds: int,
    manual_seeds: list[int] | None,
) -> list[int] | range:
    """Choose new automatic seeds or validate a manual seed list."""
    stored_seeds = set(stored["seed"].astype(int).tolist())

    if manual_seeds is not None:
        duplicates = sorted(stored_seeds & set(manual_seeds))
        if duplicates:
            raise ValueError(
                "Final-evaluation seeds already stored: "
                + ", ".join(str(seed) for seed in duplicates)
            )
        return manual_seeds

    if stored_seeds:
        first_seed = max(stored_seeds) + 1
    else:
        first_seed = max(search_seeds) + 1
    return range(first_seed, first_seed + n_seeds)


def train_and_evaluate_seed(
    seed: int,
    selection: dict[str, object],
    tensors: dict[str, torch.Tensor],
) -> dict[str, object]:
    """Train one fresh model for fixed epochs and evaluate test exactly once."""
    args = selection["args"]
    batch_size = int(selection["batch_size"])
    selected_epoch = int(selection["selected_epoch"])
    start_time = time.perf_counter()

    reset_seeds(seed)
    train_loader = create_tensor_loader(
        tensors["x_train_val"],
        tensors["y_train_val"],
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = create_tensor_loader(
        tensors["x_test"],
        tensors["y_test"],
        batch_size=batch_size,
        shuffle=False,
    )
    model = build_model(args, dropout=float(selection["dropout"]))
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(selection["lr"]),
        weight_decay=1e-4,
    )
    loss_fn = nn.MSELoss()

    for epoch in range(selected_epoch):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
        )
        if epoch == 0 or epoch + 1 == selected_epoch or (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1:3d}/{selected_epoch} | "
                f"train+val loss: {train_loss:.3e}"
            )

    test_result = test_model(
        model=model,
        test_loader=test_loader,
        loss_fn=loss_fn,
        horizon=args.horizon,
        n_channels=args.out_channels,
    )
    execution_time = time.perf_counter() - start_time
    run_result = {
        "test_loss": float(test_result["loss"]),
        "test_mae": float(test_result["mae"]),
        "test_rmse": float(test_result["rmse"]),
        "trainable_parameters": int(trainable_parameters),
        "execution_time_seconds": float(execution_time),
    }
    for name in ("test_loss", "test_mae", "test_rmse", "execution_time_seconds"):
        if not np.isfinite(run_result[name]) or run_result[name] < 0:
            raise RuntimeError(f"Final evaluation produced invalid {name}")
    return run_result


def append_final_result(
    output_path: Path,
    seed: int,
    metadata: dict[str, object],
    run_result: dict[str, object],
) -> None:
    """Atomically append one completed seed to the final-result CSV."""
    columns = final_result_columns(metadata)
    stored = read_existing_results(output_path, metadata)
    if int(seed) in set(stored["seed"].astype(int).tolist()):
        raise ValueError(f"Seed {seed} is already stored in {output_path}")

    record = {"seed": int(seed), **metadata, **run_result}
    row = pd.DataFrame([record], columns=columns)
    output = pd.concat([stored, row], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        output.to_csv(temporary_path, index=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select the best mean-validation configuration, retrain it on "
            "train+validation and evaluate it on test."
        )
    )
    parser.add_argument(
        "--hyperparameter_csv",
        type=Path,
        required=True,
        help="Raw hyperparameter-search CSV for exactly one model/setup",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        required=True,
        help="Final per-seed result CSV",
    )
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument(
        "--n_seeds",
        type=int,
        default=20,
        help=(
            "Number of new consecutive seeds. A new output starts after the "
            "largest search seed (default: 20)."
        ),
    )
    seeds.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Specific non-negative final-evaluation seeds",
    )
    args = parser.parse_args(argv)

    if args.seeds is None and args.n_seeds <= 0:
        parser.error("n_seeds must be positive")
    if args.seeds is not None:
        if any(seed < 0 for seed in args.seeds):
            parser.error("all seeds must be non-negative")
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("seeds cannot contain duplicates")
    return args


def print_selected_configuration(
    selection: dict[str, object],
    search_csv: Path,
    output_path: Path,
    seeds: list[int] | range,
) -> None:
    args = selection["args"]
    print("\n" + "=" * 64)
    print("FINAL EVALUATION CONFIGURATION")
    print("=" * 64)
    print(f"Search CSV:          {search_csv}")
    print(f"Output CSV:          {output_path}")
    print(f"Dataset:             {args.dataset.replace('-', '_')}")
    print(f"Model:               {args.model}")
    print(f"Search seeds:        {selection['search_seeds']}")
    print(f"Final seeds:         {list(seeds)}")
    print(f"Configurations:      {selection['n_configurations']}")
    print(f"Dropout:             {selection['dropout']}")
    print(f"Batch size:          {selection['batch_size']}")
    print(f"Learning rate:       {selection['lr']}")
    print(f"Mean best val loss:  {selection['mean_best_val_loss']:.6e}")
    print(f"Mean best epoch:     {selection['mean_best_epoch']:.3f}")
    print(f"Selected epoch:      {selection['selected_epoch']}")
    print("=" * 64)


def main(argv: list[str] | None = None) -> None:
    cli_args = parse_args(argv)
    search_csv = resolve_project_path(cli_args.hyperparameter_csv)
    output_path = resolve_project_path(cli_args.output_path)
    if search_csv == output_path:
        raise ValueError("hyperparameter_csv and output_path must be different files")

    selection = load_best_configuration(search_csv)
    dataset = build_dataset(selection["args"])
    tensors = prepare_final_tensors(selection["args"], dataset)
    metadata = build_result_metadata(selection, search_csv)
    stored = read_existing_results(output_path, metadata)
    seeds = select_final_seeds(
        stored=stored,
        search_seeds=selection["search_seeds"],
        n_seeds=cli_args.n_seeds,
        manual_seeds=cli_args.seeds,
    )
    print_selected_configuration(
        selection=selection,
        search_csv=search_csv,
        output_path=output_path,
        seeds=seeds,
    )

    for seed in seeds:
        print(f"\nRunning final {selection['args'].model} evaluation for seed {seed}")
        run_result = train_and_evaluate_seed(
            seed=seed,
            selection=selection,
            tensors=tensors,
        )
        append_final_result(
            output_path=output_path,
            seed=seed,
            metadata=metadata,
            run_result=run_result,
        )
        print(
            f"Saved seed {seed} | "
            f"MAE={run_result['test_mae']:.6e} | "
            f"RMSE={run_result['test_rmse']:.6e} | "
            f"time={run_result['execution_time_seconds']:.2f}s"
        )

    final_results = read_existing_results(output_path, metadata)
    test_mae = pd.to_numeric(final_results["test_mae"], errors="raise")
    test_rmse = pd.to_numeric(final_results["test_rmse"], errors="raise")
    print("\n" + "=" * 64)
    print(f"Stored final seeds: {len(final_results)}")
    print(f"Mean test MAE:      {test_mae.mean():.6e}")
    print(f"Std test MAE:       {test_mae.std(ddof=0):.6e}")
    print(f"Mean test RMSE:     {test_rmse.mean():.6e}")
    print(f"Std test RMSE:      {test_rmse.std(ddof=0):.6e}")
    print(f"Results saved to:   {output_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
