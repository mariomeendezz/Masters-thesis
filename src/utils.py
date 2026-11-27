import argparse
import os
import random
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler


# ==================================
# GENERAL UTILITIES
# ==================================

def validate_seed_arguments(args: argparse.Namespace) -> None:
    """Validate the automatic count or the explicit list of experiment seeds."""
    if args.seeds is None:
        if args.n_seeds <= 0:
            raise ValueError("n_seeds must be positive")
        return
    if any(seed < 0 for seed in args.seeds):
        raise ValueError("all seeds must be non-negative")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds cannot contain duplicates")


def reset_seeds(seed: int) -> None:
    """
    Reset random seeds for reproducibility across different libraries.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def append_mae_to_csv(
    csv_path: str,
    model_name: str,
    mae_list: list,
    mae: float,
    horizon_step: int = 1
) -> None:

    mae_array = np.asarray(mae_list)

    if mae_array.ndim == 2:
        mae_values = mae_array[:, horizon_step - 1]
    else:
        mae_values = mae_array.reshape(-1)

    df = pd.DataFrame({
        "model": model_name,
        "t": np.arange(len(mae_values)),
        "mae_list": mae_values,
        "mae": mae
    })

    csv_dir = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)

    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        stored_df = pd.read_csv(csv_path)
        stored_df = stored_df[stored_df["model"] != model_name]
        df = pd.concat([stored_df, df], ignore_index=True)

    df.to_csv(csv_path, index=False)

def _metadata_filter_mask(
    df: pd.DataFrame,
    filters: dict[str, object],
) -> pd.Series:
    """
    Return rows matching the provided metadata filters.
    """
    mask = pd.Series(True, index=df.index)

    for column, value in filters.items():
        if value is None:
            continue

        if column not in df.columns:
            raise ValueError(f"Missing '{column}' column in hyperparameter CSV")

        if isinstance(value, (int, float, np.integer, np.floating)):
            column_values = pd.to_numeric(df[column], errors="coerce")
            mask &= np.isclose(column_values.to_numpy(dtype=float), float(value))
        else:
            mask &= df[column].astype(str) == str(value)

    return mask


def get_next_hyperparameter_seed(
    csv_path: str,
    **filters: object,
) -> int:
    """
    Return the next seed to use for a hyperparameter search CSV.

    If the CSV does not exist yet, or it has no registered seeds, the first
    seed is 0. Otherwise, the next seed is max(seed) + 1. Optional filters
    scope the seed sequence to one setup, e.g. one window/horizon/qubits value.
    """
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return 0

    df = pd.read_csv(csv_path)
    if df.empty:
        return 0

    if "seed" not in df.columns:
        raise ValueError(f"Missing 'seed' column in {csv_path}")

    if filters:
        df = df[_metadata_filter_mask(df, filters)]

    seeds = pd.to_numeric(df["seed"], errors="coerce").dropna()

    if seeds.empty:
        return 0

    return int(seeds.max()) + 1

def append_hyperparameter_search_to_csv(
    csv_path: str,
    seed: int,
    search_summary: Sequence[dict[str, object]] | dict[str, object],
    overwrite_seed: bool = False,
    *,
    metadata: dict[str, object] | None = None,
    window: int | None = None,
    horizon: int | None = None,
    qubits: int | None = None,
) -> None:
    """
    Append hyperparameter search results to a CSV.

    The CSV stores one row per tried hyperparameter combination, so results can
    later be grouped by model setup, dropout, batch size, and learning rate
    across seeds.
    Existing results for the same seed are rejected by default to avoid
    accidental duplicate runs.
    """
    if isinstance(search_summary, dict):
        rows = [search_summary]
    else:
        rows = list(search_summary)

    if not rows:
        raise ValueError("search_summary is empty")

    metadata = dict(metadata or {})
    if window is not None:
        metadata["window"] = int(window)
    if horizon is not None:
        metadata["horizon"] = int(horizon)
    if qubits is not None:
        metadata["qubits"] = int(qubits)

    records = []
    for row in rows:
        try:
            records.append({
                "seed": int(seed),
                **metadata,
                "dropout": float(row["dropout"]),
                "batch_size": int(row["batch_size"]),
                "lr": float(row["lr"]),
                "best_epoch": int(row["best_epoch"]),
                "best_val_loss": float(row["best_val_loss"]),
                "val_mae": float(row["val_mae"]),
                "val_rmse": float(row["val_rmse"]),
                "trainable_parameters": int(row["trainable_parameters"]),
                "execution_time_seconds": float(row["execution_time_seconds"]),
            })
        except KeyError as exc:
            raise ValueError(f"Missing hyperparameter result field: {exc}") from exc

    columns = [
        "seed",
        *metadata.keys(),
        "dropout",
        "batch_size",
        "lr",
        "best_epoch",
        "best_val_loss",
        "val_mae",
        "val_rmse",
        "trainable_parameters",
        "execution_time_seconds",
    ]
    df = pd.DataFrame(records, columns=columns)

    csv_dir = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)

    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        stored_df = pd.read_csv(csv_path)
        if stored_df.empty:
            # A header-only output can be initialized with the current schema.
            stored_df = df.iloc[:0]
        missing_columns = [column for column in columns if column not in stored_df.columns]
        extra_columns = [column for column in stored_df.columns if column not in columns]

        if missing_columns or extra_columns:
            differences = []
            if missing_columns:
                differences.append(f"missing columns: {', '.join(missing_columns)}")
            if extra_columns:
                differences.append(f"unexpected columns: {', '.join(extra_columns)}")
            raise ValueError(f"Incompatible schema in {csv_path} ({'; '.join(differences)})")

        stored_seeds = pd.to_numeric(stored_df["seed"], errors="coerce")
        seed_mask = stored_seeds == int(seed)
        if metadata:
            metadata_mask = _metadata_filter_mask(stored_df, metadata)
            seed_exists = (seed_mask & metadata_mask).any()
        else:
            seed_exists = seed_mask.any()

        if seed_exists and not overwrite_seed:
            raise ValueError(
                f"Seed {seed} is already registered for this setup in {csv_path}. "
                "Use overwrite_seed=True to replace it."
            )

        if overwrite_seed:
            if metadata:
                stored_df = stored_df[~(seed_mask & metadata_mask)]
            else:
                stored_df = stored_df[~seed_mask]

        stored_df = stored_df[columns]
        df = pd.concat([stored_df, df], ignore_index=True)

    df.to_csv(csv_path, index=False)

def summarize_hyperparameter_search_csv(
    csv_path: str,
    filters: dict[str, object] | None = None,
) -> pd.DataFrame:
    """
    Summarize repeated hyperparameter searches.

    The returned DataFrame is sorted by mean validation loss. The first row is
    the selected hyperparameter combination under the mean validation criterion.
    """
    required_columns = [
        "seed",
        "dropout",
        "batch_size",
        "lr",
        "best_epoch",
        "best_val_loss",
        "val_mae",
        "val_rmse",
        "trainable_parameters",
        "execution_time_seconds",
    ]

    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        raise ValueError(f"No hyperparameter search results found in {csv_path}")

    df = pd.read_csv(csv_path)
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {csv_path}: {', '.join(missing_columns)}"
        )

    if filters:
        df = df[_metadata_filter_mask(df, filters)].copy()
        if df.empty:
            raise ValueError("No hyperparameter-search rows match the requested setup")

    result_columns = {
        "seed",
        "best_epoch",
        "best_val_loss",
        "val_mae",
        "val_rmse",
        "trainable_parameters",
        "execution_time_seconds",
    }
    group_columns = [
        column for column in df.columns
        if column not in result_columns
    ]

    summary = (
        df
        .groupby(group_columns, as_index=False, dropna=False)
        .agg(
            mean_best_val_loss=("best_val_loss", "mean"),
            std_best_val_loss=("best_val_loss", "std"),
            mean_val_mae=("val_mae", "mean"),
            std_val_mae=("val_mae", "std"),
            mean_val_rmse=("val_rmse", "mean"),
            std_val_rmse=("val_rmse", "std"),
            mean_best_epoch=("best_epoch", "mean"),
            trainable_parameters=("trainable_parameters", "first"),
            mean_execution_time_seconds=("execution_time_seconds", "mean"),
            total_execution_time_seconds=("execution_time_seconds", "sum"),
            n_runs=("seed", "nunique"),
        )
        .sort_values("mean_best_val_loss", ignore_index=True)
    )
    summary["selected_epoch"] = summary["mean_best_epoch"].round().astype(int)

    return summary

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


def read_results_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    """Read a nonempty results table and check its required columns."""
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Results CSV not found or empty: {path}")
    results = pd.read_csv(path)
    if results.empty:
        raise ValueError(f"Results CSV has no result rows: {path}")
    missing = required_columns - set(results.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {', '.join(sorted(missing))}")
    return results


def summarize_validation_runs(
    results: pd.DataFrame,
    config_columns: list[str],
) -> tuple[pd.DataFrame, list[int]]:
    """Aggregate validation runs with one row per seed and a matched seed set."""
    results = results.copy()
    results["seed"] = validate_integer_series(results["seed"], "seed", minimum=0)
    results["best_epoch"] = validate_integer_series(results["best_epoch"], "best_epoch", minimum=1)
    losses = pd.to_numeric(results["best_val_loss"], errors="coerce")
    if not np.isfinite(losses).all() or losses.lt(0).any():
        raise ValueError("Column 'best_val_loss' contains invalid values")
    results["best_val_loss"] = losses

    if results.duplicated(subset=["seed", *config_columns]).any():
        raise ValueError("Duplicate seed/configuration rows found in search CSV")
    seeds = sorted(results["seed"].unique().tolist())
    summary = results.groupby(config_columns, as_index=False, dropna=False).agg(
        mean_best_val_loss=("best_val_loss", "mean"),
        std_best_val_loss=("best_val_loss", "std"),
        mean_best_epoch=("best_epoch", "mean"),
        search_n_seeds=("seed", "nunique"),
    )
    if not summary["search_n_seeds"].eq(len(seeds)).all():
        raise ValueError("Each hyperparameter configuration must have the same search seeds")
    return summary, seeds


def read_seed_results(
    path: Path,
    metadata: dict[str, object],
    metric_columns: Sequence[str],
) -> pd.DataFrame:
    """Read per-seed results and validate the schema and experiment metadata."""
    columns = ["seed", *metadata, *metric_columns]
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    stored = pd.read_csv(path)
    if stored.empty:
        return pd.DataFrame(columns=columns)
    if set(stored.columns) != set(columns):
        raise ValueError(f"CSV columns in {path} do not match the results schema")

    for name, value in metadata.items():
        if not series_matches_value(stored[name], value).all():
            raise ValueError(f"Existing results in {path} use a different '{name}'")
    stored = stored[columns].copy()
    stored["seed"] = validate_integer_series(stored["seed"], "seed", minimum=0)
    if stored["seed"].duplicated().any():
        raise ValueError(f"Duplicate seeds in {path}")
    return stored


def _save_seed_predictions(
    results_path: Path,
    seed: int,
    y_pred: np.ndarray,
    target_start: np.ndarray,
) -> None:
    """Save test forecasts and their first target indices for one seed."""
    if y_pred.ndim != 3 or target_start.shape != (y_pred.shape[0],):
        raise ValueError("Expected one target start index per test forecast")

    directory = results_path.parent / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    archive_path = directory / f"{results_path.stem}_seed_{seed}.npz"
    temporary_file = NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False)
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file:
            np.savez_compressed(temporary_file, y_pred=y_pred, target_start=target_start)
        os.replace(temporary_path, archive_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def append_seed_result(
    path: Path,
    seed: int,
    metadata: dict[str, object],
    metrics: dict[str, object],
    *,
    y_pred: np.ndarray,
    target_start: np.ndarray,
) -> None:
    """Save predictions before publishing the completed seed in the CSV."""
    stored = read_seed_results(path, metadata, tuple(metrics))
    if seed in stored["seed"].values:
        raise ValueError(f"Seed {seed} is already stored in {path}")

    row = pd.DataFrame([{"seed": seed, **metadata, **metrics}])
    output = pd.concat([stored, row], ignore_index=True) if not stored.empty else row
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        output.to_csv(temporary, index=False)
        _save_seed_predictions(path, seed, y_pred, target_start)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sigmoid(
    x:float,
    k: float = 1.0,
    x0: float = 0.0
) -> float:
    """
    Compute the sigmoid function.
    """
    return 1 / (1 + np.exp(-k*(x-x0)))

def sigmoid_inverse(
    x:float,
    k: float = 1.0,
    x0: float = 0.0
) -> float:
    """
    Compute the inverse of the sigmoid function.
    """
    return x0 + np.log(x / (1 - x)) / k

# ==================================
# DATASET GENERATION AND PLOTTING
# ==================================

def plot_dataset(
    dataset: np.ndarray,
    time: np.ndarray,
    train_end: int,
    val_end: int,
    name: str
) -> None:
    """
    Plots a 3 dimensional dataset for training, validation, and test data.
    """
    fig, axes = plt.subplots(3, 1, figsize=(11, 5), sharex=True)

    # These slices are only used for plotting.
    train = dataset[:train_end]
    val = dataset[train_end:val_end]
    test = dataset[val_end:]

    time_tr = time[:train_end]
    time_val = time[train_end:val_end]
    time_test = time[val_end:]

    # Set y-axis limits and grid
    data = [train, val, test]
    for i, ax in enumerate(axes):
        ax.set_ylim(dataset[:, i].min(), dataset[:, i].max())
        ax.grid(alpha=0.3)

    # Plot x coordinate
    axes[0].plot(time_tr, train[:, 0], label="Train")
    axes[0].plot(time_val, val[:, 0], label="Validation")
    axes[0].plot(time_test, test[:,  0], label="Test")
    axes[0].legend()
    axes[0].set_ylabel("x")

    # Plot y coordinate
    axes[1].plot(time_tr, train[:, 1])
    axes[1].plot(time_val, val[:, 1])
    axes[1].plot(time_test, test[:, 1])
    axes[1].set_ylabel("y")

    # Plot z coordinate
    axes[2].plot(time_tr, train[:, 2])
    axes[2].plot(time_val, val[:, 2])
    axes[2].plot(time_test, test[:, 2])
    axes[2].set_ylabel("z")
    axes[2].set_xlabel("Time")
    axes[2].set_xlim(0, int(round(time_test[-1], 0)))

    fig.suptitle(f"{name} dataset", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.show()

def generate_lorenz(
    n_points: int,
    stride: int,
    h: float = 0.01,
    params: Sequence[float] = (10, 28, 8 / 3),
    init_point: Sequence[float] = (0, -0.01, 9),
    train_end: int | None = None,
    scale: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate the x, y, z Lorenz trajectory using Euler integration.

    Restored from commit 812f685^, retaining its initial condition, integration
    and subsampling. No transient is discarded. When scale=True, fit the
    MinMaxScaler on the training prefix only.
    """
    if not isinstance(n_points, (int, np.integer)) or n_points <= 0:
        raise ValueError("n_points must be a positive integer")
    if not isinstance(stride, (int, np.integer)) or stride <= 0:
        raise ValueError("stride must be a positive integer")
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be positive and finite")
    if scale and (train_end is None or not 0 < train_end <= n_points):
        raise ValueError("train_end must be between 1 and n_points when scale=True")

    simulation_points = stride * n_points
    # Lorenz system parameters
    sigma, rho, beta = params[0], params[1], params[2]

    # Initial conditions
    x, y, z = [init_point[0]], [init_point[1]], [init_point[2]]

    time = np.arange(simulation_points) * h

    # Solve the Lorenz system using Euler integration
    for _ in range(simulation_points - 1):
        x_t, y_t, z_t = x[-1], y[-1], z[-1]

        x.append(x_t + h * sigma * (y_t - x_t))
        y.append(y_t + h * (-y_t - z_t * x_t + rho * x_t))
        z.append(z_t + h * (-beta * z_t + x_t * y_t))

    # Combine the three coordinates into a single dataset
    dataset = np.column_stack((np.array(x), np.array(y), np.array(z)))

    # Subsample the simulated trajectory, preserving the historical initial point
    dataset = dataset[::stride][:n_points]
    time = time[::stride][:n_points]
    time = time - time[0]

    if scale:
        if train_end is None:
            raise ValueError("train_end must be provided when scale=True")
        # Fit only on train, then transform the complete time series.
        scaler = MinMaxScaler()
        scaler.fit(dataset[:train_end])
        dataset = np.asarray(scaler.transform(dataset))

    return dataset, time

def generate_mackey_glass(
    n_points: int,
    h: float = 0.1,
    delay: int = 25,
    stride: int = 10,
    coupling: float = 0.025,
    params: Sequence[float] = (0.2, 0.1, 10),
    init_point: Sequence[float] = (1.2, 1.1, 0.9),
    train_end: int | None = None,
    scale: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate three coupled Mackey-Glass trajectories using Euler integration.
    """
    # Mackey-Glass system parameters
    beta, gamma, power = params[0], params[1], params[2]

    delay_steps = int(round(delay / h))
    burn_in = 100 * delay
    simulation_points = burn_in + stride * n_points

    # Constant initial history for the three coupled coordinates
    history = np.empty(
        (delay_steps + simulation_points, 3),
        dtype=float
    )
    history[:delay_steps + 1] = np.asarray(init_point, dtype=float)

    time = np.arange(simulation_points) * h

    # Solve the delayed system using Euler integration
    for t in range(
        delay_steps,
        delay_steps + simulation_points - 1
    ):
        current = history[t]
        delayed = history[t - delay_steps]

        delayed_response = delayed / (1 + delayed ** power)
        coupled_response = np.roll(delayed_response, 1)

        derivative = (
            -gamma * current
            + beta * delayed_response
            + coupling * coupled_response
        )

        history[t + 1] = current + h * derivative

    dataset = history[delay_steps:]

    # Discard the transient and subsample the simulated trajectory
    dataset = dataset[burn_in::stride][:n_points]
    time = time[burn_in::stride][:n_points]
    time = time - time[0]

    if scale:
        if train_end is None:
            raise ValueError("train_end must be provided when scale=True")

        # Fit only on train, then transform the complete time series.
        scaler = MinMaxScaler()
        scaler.fit(dataset[:train_end])
        dataset = np.asarray(scaler.transform(dataset))

    return dataset, time

def generate_plot_mackey_glass(
    n_points: int,
    train_end: int,
    val_end: int,
    h: float = 0.1,
    delay: int = 15,
    stride: int = 10,
    coupling: float = 0.025,
    params: Sequence[float] = (0.2, 0.1, 10),
    init_point: Sequence[float] = (1.2, 1.1, 0.9),
    scale: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate, scale, plot, and return the Mackey-Glass dataset and time vector.
    """
    # Generate the dataset
    dataset, time = generate_mackey_glass(
        n_points=n_points,
        h=h,
        delay=delay,
        stride=stride,
        coupling=coupling,
        params=params,
        init_point=init_point,
        train_end=train_end,
        scale=scale
    )

    plot_dataset(
        dataset,
        time,
        train_end,
        val_end,
        name="Mackey-Glass"
    )

    return dataset, time

# ==================================
# TIME SERIES DATA PREPARATION
# ==================================

def validate_forecast_context(args: argparse.Namespace) -> None:
    """Validate dataset and window settings before preparing either input type."""
    if not 0 < args.train_end < args.val_end < args.n_points:
        raise ValueError("Require 0 < train_end < val_end < n_points")
    if min(args.window, args.horizon) <= 0:
        raise ValueError("window and horizon must be positive")
    if not np.isfinite(args.h) or args.h <= 0 or args.stride <= 0:
        raise ValueError("h must be positive and finite, and stride must be positive")
    if args.in_channels not in (1, 2, 3) or args.out_channels not in (1, 2, 3):
        raise ValueError("in_channels and out_channels must be between 1 and 3")
    if args.horizon > min(
        args.val_end - args.train_end,
        args.n_points - args.val_end,
    ):
        raise ValueError("horizon must fit inside validation and test segments")
    if args.washout_steps < 0:
        raise ValueError("washout_steps must be non-negative")
    if args.train_end < args.washout_steps + args.window + args.horizon:
        raise ValueError("train_end must cover washout, window and horizon")

    if args.dataset == "lorenz":
        if args.sigma <= 0 or args.beta <= 0:
            raise ValueError("Lorenz sigma and beta must be positive")
    else:
        if args.delay <= 0 or args.delay / args.h < 1:
            raise ValueError("Mackey-Glass requires positive delay and delay / h >= 1")
        if min(args.beta, args.gamma, args.power) <= 0:
            raise ValueError("Mackey-Glass beta, gamma and power must be positive")

def select_input_channels(args: argparse.Namespace, dataset: np.ndarray) -> np.ndarray:
    if args.repeat_first_channel:
        return np.repeat(dataset[:, :1], args.in_channels, axis=1)
    return dataset[:, :args.in_channels]


def create_sequences(
    x_data: np.ndarray,
    y_data: np.ndarray,
    window: int,
    horizon: int,
    target_offset: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create input-output sequences for time series forecasting.
    Each input uses the previous window_size points to predict the next horizon points.
    """
    x = []
    y = []
    target_start = []

    first_target_start = target_offset + window
    last_target_start = min(
        target_offset + len(x_data),
        len(y_data) - horizon
    )

    # Slide a window over the time series
    for i in range(first_target_start, last_target_start + 1):
        feature_end = i - target_offset

        x.append(x_data[feature_end-window:feature_end]) # Input sequence: previous window_size points
        y.append(y_data[i:i+horizon]) # Target sequence: next horizon points
        target_start.append(i)

    return (
        np.array(x),
        np.array(y),
        np.array(target_start)
    )

def create_split_tensors(
    x_data: np.ndarray,
    y_data: np.ndarray,
    window: int,
    horizon: int,
    train_end: int,
    val_end: int,
    target_offset: int = 0,
    normalize: bool = False
) -> dict[str, torch.Tensor]:
    """
    Create train, validation, and test tensors from time series data.
    """
    # Create all possible input-output sequences
    x_all, y_all, target_start = create_sequences(
        x_data,
        y_data,
        window,
        horizon,
        target_offset=target_offset
    )

    target_end = target_start + horizon

    # Split sequences using the target time positions
    train_mask = target_end <= train_end

    val_mask = (
        (target_start >= train_end)
        & (target_end <= val_end)
    )

    test_mask = (
        (target_start >= val_end)
        & (target_end <= len(y_data))
    )

    x_tr, y_tr = x_all[train_mask], y_all[train_mask]
    x_val, y_val = x_all[val_mask], y_all[val_mask]
    x_test, y_test = x_all[test_mask], y_all[test_mask]

    # Convert splits to PyTorch tensors
    tensors = {
        "x_train": torch.from_numpy(x_tr).float(),
        "y_train": torch.from_numpy(y_tr).float(),
        "x_val": torch.from_numpy(x_val).float(),
        "y_val": torch.from_numpy(y_val).float(),
        "x_test": torch.from_numpy(x_test).float(),
        "y_test": torch.from_numpy(y_test).float(),
    }

    if normalize:
        feature_mean = tensors["x_train"].mean(dim=(0, 1), keepdim=True)
        feature_std = tensors["x_train"].std(
            dim=(0, 1),
            keepdim=True,
            unbiased=False
        ).clamp_min(1e-6)

        for split in ("x_train", "x_val", "x_test"):
            tensors[split] = (
                tensors[split] - feature_mean
            ) / feature_std

    return tensors

def create_final_split_tensors(
    x_data: np.ndarray,
    y_data: np.ndarray,
    window: int,
    horizon: int,
    val_end: int,
    target_offset: int = 0,
) -> dict[str, torch.Tensor]:
    """Split aligned forecast windows into train+validation and test tensors."""
    x_all, y_all, target_start = create_sequences(
        x_data=x_data,
        y_data=y_data,
        window=window,
        horizon=horizon,
        target_offset=target_offset,
    )
    target_end = target_start + horizon
    train_val_mask = target_end <= val_end
    test_mask = (target_start >= val_end) & (target_end <= len(y_data))

    if not train_val_mask.any():
        raise ValueError("No train+validation sequences were generated")
    if not test_mask.any():
        raise ValueError("No test sequences were generated")

    return {
        "x_train_val": torch.from_numpy(x_all[train_val_mask]).float(),
        "y_train_val": torch.from_numpy(y_all[train_val_mask]).float(),
        "x_test": torch.from_numpy(x_all[test_mask]).float(),
        "y_test": torch.from_numpy(y_all[test_mask]).float(),
        "target_start_test": torch.from_numpy(target_start[test_mask]),
    }


def create_tensor_loader(
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    batch_size: int,
    shuffle: bool = False
) -> DataLoader:
    """
    Create a DataLoader from input and target tensors.
    """
    dataset = TensorDataset(
        x_tensor,
        y_tensor
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

def create_split_loaders_from_tensors(
    split_tensors: dict[str, torch.Tensor],
    batch_size: int,
    shuffle_train: bool = True
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test DataLoaders from split tensors.
    """
    tr_loader = create_tensor_loader(
        split_tensors["x_train"],
        split_tensors["y_train"],
        batch_size=batch_size,
        shuffle=shuffle_train
    )

    val_loader = create_tensor_loader(
        split_tensors["x_val"],
        split_tensors["y_val"],
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = create_tensor_loader(
        split_tensors["x_test"],
        split_tensors["y_test"],
        batch_size=batch_size,
        shuffle=False
    )

    return tr_loader, val_loader, test_loader

def create_train_val_loader_from_tensors(
    split_tensors: dict[str, torch.Tensor],
    batch_size: int,
    shuffle_train: bool = True
) -> DataLoader:
    """
    Create a single train loader using both train and validation tensors.
    """
    x_train_val = torch.cat(
        [
            split_tensors["x_train"],
            split_tensors["x_val"]
        ],
        dim=0
    )

    y_train_val = torch.cat(
        [
            split_tensors["y_train"],
            split_tensors["y_val"]
        ],
        dim=0
    )

    return create_tensor_loader(
        x_train_val,
        y_train_val,
        batch_size=batch_size,
        shuffle=shuffle_train
    )

def create_split_loaders(
    x_data: np.ndarray,
    y_data: np.ndarray,
    window: int,
    horizon: int,
    train_end: int,
    val_end: int,
    batch_size: int,
    shuffle_train: bool = True,
    target_offset: int = 0,
    return_tensors: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader] | tuple[
    DataLoader,
    DataLoader,
    DataLoader,
    dict[str, torch.Tensor]
]:
    """
    Compatibility wrapper. Prefer create_split_tensors plus
    create_split_loaders_from_tensors.
    """
    tensors = create_split_tensors(
        x_data=x_data,
        y_data=y_data,
        window=window,
        horizon=horizon,
        train_end=train_end,
        val_end=val_end,
        target_offset=target_offset
    )

    tr_loader, val_loader, test_loader = create_split_loaders_from_tensors(
        split_tensors=tensors,
        batch_size=batch_size,
        shuffle_train=shuffle_train
    )

    if return_tensors:
        return tr_loader, val_loader, test_loader, tensors

    return tr_loader, val_loader, test_loader


# ==================================
# PYTORCH MODEL TRAINING
# ==================================

def clone_model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """
    Clone the model state dictionary
    """
    return {
        name: param.detach().clone()
        for name, param in model.state_dict().items()
    }

def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
) -> float:
    """
    Train the model for one epoch and return the average loss.
    """
    model.train()

    total_loss = 0.0
    n_samples = 0

    for xb, yb in loader:

        optimizer.zero_grad()

        # Forward pass
        pred = model(xb)
        target = yb.reshape(yb.shape[0], -1)

        loss = loss_fn(pred, target)

        # Backpropagation step
        loss.backward()
        optimizer.step()

        # Accumulate weighted batch loss
        total_loss += loss.item() * xb.shape[0]
        n_samples += xb.shape[0]

    return total_loss / n_samples

def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
) -> float:
    """
    Evaluate the model and return the average loss.
    """
    model.eval()

    total_loss = 0.0
    n_samples = 0

    with torch.no_grad():

        for xb, yb in loader:

            # Forward pass
            pred = model(xb)
            target = yb.reshape(yb.shape[0], -1)

            loss = loss_fn(pred, target)

            # Accumulate weighted batch loss
            total_loss += loss.item() * xb.shape[0]
            n_samples += xb.shape[0]

    return total_loss / n_samples


def evaluate_regression_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
) -> dict[str, float]:
    """Return aggregate MAE and RMSE over every target value in a loader."""
    model.eval()

    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    n_values = 0

    with torch.no_grad():
        for xb, yb in loader:
            prediction = model(xb)
            target = yb.reshape(yb.shape[0], -1)

            if prediction.shape != target.shape:
                raise ValueError(
                    "Model output and flattened target shapes do not match: "
                    f"{tuple(prediction.shape)} != {tuple(target.shape)}"
                )

            error = prediction - target
            absolute_error_sum += torch.abs(error).sum().item()
            squared_error_sum += torch.square(error).sum().item()
            n_values += error.numel()

    if n_values == 0:
        raise ValueError("Cannot evaluate metrics on an empty loader")

    return {
        "mae": absolute_error_sum / n_values,
        "rmse": float(np.sqrt(squared_error_sum / n_values)),
    }

def train_with_config(
    lr: float,
    batch_size: int,
    dropout: float,
    epochs: int,
    tr_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: Callable,
    create_model: Callable,
    seed: int,
    patience: int | None = None,
) -> dict[str, object]:
    """
    Train a new model with one training configuration and keep its best
    validation state.
    """
    print(f"\nBatch size: {batch_size} | Learning rate: {lr} | Dropout: {dropout}")
    start_time = time.perf_counter()

    # Same initialization for every learning rate
    reset_seeds(seed)

    # New model from scratch
    model = create_model(dropout)
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # New optimizer for this model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    best_state = None
    best_val_loss = float("inf")

    patience_counter = 0

    history = {
        "Loss": [],
        "Val loss": []
    }

    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model,
            tr_loader,
            optimizer,
            loss_fn
        )

        val_loss = evaluate_loss(
            model,
            val_loader,
            loss_fn
        )

        history["Loss"].append(train_loss)
        history["Val loss"].append(val_loss)

        # Save best epoch for this learning rate

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = clone_model_state(model)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience is not None and patience_counter >= patience:
            print(
                f"EARLY STOPPING | "
                f"Epoch: {epoch + 1:3d} | "
                f"Loss: {train_loss:.3e} | "
                f"Val loss: {val_loss:.3e}"
            )
            break

        # Print progress
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(
                f"Epoch: {epoch + 1:3d} | "
                f"Loss: {train_loss:.3e} | "
                f"Val loss: {val_loss:.3e}"
            )

    if best_state is None:
        raise RuntimeError("Training finished without producing a model state")

    model.load_state_dict(best_state)
    validation_metrics = evaluate_regression_metrics(model, val_loader)
    execution_time_seconds = time.perf_counter() - start_time

    return {
        "lr": lr,
        "batch_size": batch_size,
        "dropout": dropout,
        "best_val_loss": best_val_loss,
        "val_mae": validation_metrics["mae"],
        "val_rmse": validation_metrics["rmse"],
        "trainable_parameters": trainable_parameters,
        "execution_time_seconds": execution_time_seconds,
        "best_state": best_state,
        "history": history,
        "best_epoch": int(np.argmin(history["Val loss"])) + 1
    }

def search_best_training_config(
    split_tensors: dict[str, torch.Tensor],
    lr_values: Sequence[float],
    batch_size_values: Sequence[int],
    dropout_values: Sequence[float],
    epochs: int,
    loss_fn: Callable,
    create_model: Callable,
    seed: int,
    patience: int | None = None,
    shuffle_train: bool = True,
    verbose: bool = True
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """
    Search the best batch size and learning rate using validation loss.
    """
    best_result = None
    search_summary = []

    for batch_size in batch_size_values:

        tr_loader = create_tensor_loader(
            split_tensors["x_train"],
            split_tensors["y_train"],
            batch_size=batch_size,
            shuffle=shuffle_train
        )

        val_loader = create_tensor_loader(
            split_tensors["x_val"],
            split_tensors["y_val"],
            batch_size=batch_size,
            shuffle=False
        )
        for dropout in dropout_values:
            for lr in lr_values:
                # Train one model for this hyperparameter combination
                result = train_with_config(
                    lr=lr,
                    batch_size=batch_size,  
                    dropout=dropout,
                    epochs=epochs,
                    tr_loader=tr_loader,
                    val_loader=val_loader,
                    loss_fn=loss_fn,
                    patience=patience,
                    create_model=create_model,
                    seed=seed
                )

                search_summary.append({
                    "batch_size": batch_size,
                    "lr": lr,
                    "dropout": dropout,
                    "history": result["history"],
                    "best_epoch": result["best_epoch"],
                    "best_val_loss": result["best_val_loss"],
                    "val_mae": result["val_mae"],
                    "val_rmse": result["val_rmse"],
                    "trainable_parameters": result["trainable_parameters"],
                    "execution_time_seconds": result["execution_time_seconds"],
                })

                # Keep the best result so far
                if best_result is None:
                    best_result = result
                elif result["best_val_loss"] < best_result["best_val_loss"]:
                    best_result = result

    if best_result is not None:
        search_summary = sorted(
            search_summary,
            key=lambda x: x["best_val_loss"]
        )

        if verbose:
            print("\nHyperparameter search results:")
            for row in search_summary:
                print(
                    f"Batch size: {row['batch_size']} | "
                    f"Learning rate: {row['lr']} | "
                    f"Dropout: {row['dropout']} | "
                    f"Best val loss: {row['best_val_loss']:.4e} | "
                    f"Val MAE: {row['val_mae']:.4e} | "
                    f"Val RMSE: {row['val_rmse']:.4e} | "
                    f"Time: {row['execution_time_seconds']:.2f}s"
                )

            print("\n" + 40 * "=")
            print(f"Best batch size: {best_result['batch_size']}")
            print(f"Best learning rate: {best_result['lr']}")
            print(f"Best dropout: {best_result['dropout']}")
            print(f"Best epoch: {best_result['best_epoch']}")
            print(f"Best validation loss: {best_result['best_val_loss']:.4e}")
            print(f"Validation MAE: {best_result['val_mae']:.4e}")
            print(f"Validation RMSE: {best_result['val_rmse']:.4e}")
            print(f"Trainable parameters: {best_result['trainable_parameters']}")
            print(f"Execution time: {best_result['execution_time_seconds']:.2f}s")
            print(40 * "=")

    return best_result, search_summary

# ==================================
# PYTORCH MODEL TESTING
# ==================================

def test_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    horizon: int,
    n_channels: int
) -> dict[str, object]:
    """
    Evaluate the model on the test set and return metrics, predictions, and targets.
    """
    model.eval()

    test_loss = 0.0
    n_test = 0

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for xb, yb in test_loader:
            pred = model(xb)
            target = yb.reshape(yb.shape[0], -1)

            loss = loss_fn(pred, target)

            test_loss += loss.item() * xb.shape[0]
            n_test += xb.shape[0]

            # Store predictions and targets
            all_preds.append(pred.cpu())
            all_targets.append(target.cpu())

    test_loss /= n_test

    # Restore the temporal output shape
    y_pred = torch.cat(all_preds, dim=0).reshape(
        -1,
        horizon,
        n_channels
    )

    y_true = torch.cat(all_targets, dim=0).reshape(
        -1,
        horizon,
        n_channels
    )

    test_error = y_pred - y_true


    rmse_per_sample = torch.sqrt(torch.mean(test_error ** 2, dim=2))
    mae_per_sample = torch.mean(torch.abs(test_error), dim=2)

    test_rmse = torch.sqrt(torch.mean(test_error ** 2)).item() # CAMBIADO
    test_mae = torch.mean(mae_per_sample).item()

    return {
        "y_pred": np.array(y_pred),  # (n_test_samples, horizon, n_channels)
        "y_true": np.array(y_true),  # (n_test_samples, horizon, n_channels)
        "loss": test_loss,  # scalar
        "rmse": test_rmse,  # scalar
        "mae": test_mae,  # scalar
        "rmse_list": np.array(rmse_per_sample.detach().cpu().tolist()),  # (n_test_samples, horizon)
        "mae_list": np.array(mae_per_sample.detach().cpu().tolist()),  # (n_test_samples, horizon)
    }

# ==================================
# QRC RIDGE VALIDATION
# ==================================

def evaluate_ridge_values(
    dataset: np.ndarray,
    ridge_values: Sequence[float],
    n_seeds: int,
    train_end: int,
    val_end: int,
    horizon: int,
    n_channels: int,
    initialize_qreservoir: Callable,
    show_progress: bool = True
) -> tuple[np.ndarray, np.ndarray, range]:
    """
    Evaluate all ridge values over seeds and validation forecast origins.
    """

    origins = range(
        train_end - 1,
        val_end - horizon
    )

    mae_ridge_all = np.empty(
        (
            len(ridge_values),
            n_seeds,
            len(origins),
            horizon,
            n_channels
        )
    )

    mse_ridge_all = np.empty_like(mae_ridge_all)

    seed_iterator = range(n_seeds)
    if show_progress:
        seed_iterator = tqdm(
            seed_iterator,
            desc="Seeds",
            position=0
        )

    for seed_index, seed in enumerate(seed_iterator):

        reset_seeds(seed)
        qreservoir = initialize_qreservoir(
            seed,
            ridge=float(ridge_values[0])
        )

        for origin_index, t in enumerate(origins):

            qreservoir.prepare_features(
                dataset[:t + 1]
            )

            y_val = dataset[
                t + 1:
                t + 1 + horizon
            ]

            for ridge_index, ridge in enumerate(ridge_values):

                qreservoir.fit_readout(
                    ridge=float(ridge)
                )

                preds = qreservoir.forecast()
                error = preds - y_val

                mae_ridge_all[
                    ridge_index,
                    seed_index,
                    origin_index
                ] = np.abs(error)

                mse_ridge_all[
                    ridge_index,
                    seed_index,
                    origin_index
                ] = error ** 2

    return mae_ridge_all, mse_ridge_all, origins

def select_best_ridge(
    ridge_values: Sequence[float],
    mae_ridge_all: np.ndarray,
    mse_ridge_all: np.ndarray
) -> dict[str, object]:
    """
    Select the ridge value with the lowest average validation MSE.
    """
    if len(ridge_values) != mse_ridge_all.shape[0]:
        raise ValueError("ridge_values must match the first error-array axis")

    ridge_val_mse = mse_ridge_all.mean(
        axis=(1, 2, 3, 4)
    )

    best_ridge_index = int(np.argmin(ridge_val_mse))
    best_ridge = float(ridge_values[best_ridge_index])
    best_ridge_val_mse = float(ridge_val_mse[best_ridge_index])

    return {
        "best_ridge_index": best_ridge_index,
        "best_ridge": best_ridge,
        "best_ridge_val_mse": best_ridge_val_mse,
        "ridge_val_mse": ridge_val_mse,
        "mae_all": mae_ridge_all[best_ridge_index],
        "mse_all": mse_ridge_all[best_ridge_index],
    }

def print_ridge_search_results(
    ridge_values: Sequence[float],
    ridge_val_mse: np.ndarray,
    best_ridge: float,
    best_ridge_val_mse: float
) -> None:
    """
    Print a formatted summary of the ridge validation search.
    """
    print("\n" + 40 * "=")
    print("RIDGE SEARCH")
    print(40 * "=")

    for ridge, val_mse in zip(
        ridge_values,
        ridge_val_mse
    ):
        print(
            f"Ridge: {ridge:.0e} | "
            f"Validation MSE: {val_mse:.6e}"
        )

    print("\n" + 40 * "=")
    print(f"Best ridge: {best_ridge:.0e}")
    print(f"Best validation MSE: {best_ridge_val_mse:.6e}")
    print(40 * "=")

def search_best_ridge(
    dataset: np.ndarray,
    ridge_values: Sequence[float],
    n_seeds: int,
    train_end: int,
    val_end: int,
    horizon: int,
    n_channels: int,
    initialize_qreservoir: Callable,
    show_progress: bool = True,
    verbose: bool = True
) -> dict[str, object]:
    """
    Run ridge validation search and return the best ridge and error arrays.
    """
    mae_ridge_all, mse_ridge_all, origins = evaluate_ridge_values(
        dataset=dataset,
        ridge_values=ridge_values,
        n_seeds=n_seeds,
        train_end=train_end,
        val_end=val_end,
        horizon=horizon,
        n_channels=n_channels,
        initialize_qreservoir=initialize_qreservoir,
        show_progress=show_progress
    )

    result = select_best_ridge(
        ridge_values=ridge_values,
        mae_ridge_all=mae_ridge_all,
        mse_ridge_all=mse_ridge_all
    )

    result["mae_ridge_all"] = mae_ridge_all
    result["mse_ridge_all"] = mse_ridge_all
    result["origins"] = origins

    if verbose:
        print_ridge_search_results(
            ridge_values=ridge_values,
            ridge_val_mse=result["ridge_val_mse"],
            best_ridge=result["best_ridge"],
            best_ridge_val_mse=result["best_ridge_val_mse"]
        )

    return result


# ==================================
# QRC TEST EVALUATION
# ==================================

def evaluate_qreservoir_test(
    dataset: np.ndarray,
    best_ridge: float,
    n_seeds: int,
    val_end: int,
    horizon: int,
    n_channels: int,
    initialize_qreservoir: Callable,
    show_progress: bool = True
) -> tuple[np.ndarray, np.ndarray, range]:
    """
    Forecast the test region with one fitted reservoir per seed and origin.
    """
    n_points = len(dataset)

    origins = range(
        val_end - 1,
        n_points - horizon
    )

    test_preds_all = np.empty(
        (
            n_seeds,
            len(origins),
            horizon,
            n_channels
        )
    )

    test_targets = np.empty(
        (
            len(origins),
            horizon,
            n_channels
        )
    )

    seed_iterator = range(n_seeds)
    if show_progress:
        seed_iterator = tqdm(
            seed_iterator,
            desc="Test seeds",
            position=0
        )

    for seed_index, seed in enumerate(seed_iterator):

        reset_seeds(seed)
        qreservoir = initialize_qreservoir(
            seed,
            ridge=best_ridge
        )

        for origin_index, t in enumerate(origins):

            qreservoir.fit(
                dataset[:t + 1]
            )

            preds = np.asarray(qreservoir.forecast()).reshape(
                horizon,
                n_channels
            )

            test_preds_all[
                seed_index,
                origin_index
            ] = preds

            test_targets[origin_index] = np.asarray(dataset[
                t + 1:
                t + 1 + horizon
            ]).reshape(
                horizon,
                n_channels
            )

    return test_preds_all, test_targets, origins

def compute_forecast_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray
) -> dict[str, object]:
    """
    Compute aggregate forecast errors from predictions and targets.
    """
    test_error = y_pred - y_true

    mse_list = np.mean(test_error ** 2, axis=2)
    rmse_list = np.sqrt(mse_list)
    mae_list = np.mean(np.abs(test_error), axis=2)

    test_mse = float(np.mean(test_error ** 2))
    test_rmse = float(np.sqrt(test_mse))
    test_mae = float(np.mean(np.abs(test_error)))

    return {
        "y_pred": y_pred,
        "y_true": y_true,
        "loss": test_mse,
        "rmse": test_rmse,
        "mae": test_mae,
        "mse_list": mse_list,
        "rmse_list": rmse_list,
        "mae_list": mae_list,
        "test_error": test_error,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_mse_list": mse_list,
        "test_rmse_list": rmse_list,
        "test_mae_list": mae_list,
    }

def print_qreservoir_test_results(
    best_ridge: float,
    test_mse: float,
    test_rmse: float,
    test_mae: float
) -> None:
    """
    Print a formatted summary of test metrics.
    """
    print("\n" + 40 * "=")
    print("TEST RESULTS")
    print(40 * "=")
    print(f"Best ridge: {best_ridge:.0e}")
    print(f"Test MSE:  {test_mse:.6e}")
    print(f"Test RMSE: {test_rmse:.6e}")
    print(f"Test MAE:  {test_mae:.6e}")
    print(40 * "=")

def test_qreservoir(
    dataset: np.ndarray,
    best_ridge: float,
    n_seeds: int,
    val_end: int,
    horizon: int,
    initialize_qreservoir: Callable,
    show_progress: bool = True,
    verbose: bool = True
) -> dict[str, object]:
    """
    Evaluate the best ridge value on the test region.
    """
    n_channels = dataset.shape[1]

    test_preds_all, test_targets, origins = evaluate_qreservoir_test(
        dataset=dataset,
        best_ridge=best_ridge,
        n_seeds=n_seeds,
        val_end=val_end,
        horizon=horizon,
        n_channels=n_channels,
        initialize_qreservoir=initialize_qreservoir,
        show_progress=show_progress
    )

    y_pred = test_preds_all.mean(axis=0)
    y_true = test_targets

    result = compute_forecast_metrics(
        y_pred=y_pred,
        y_true=y_true
    )

    result["test_preds_all"] = test_preds_all
    result["test_targets"] = test_targets
    result["origins"] = origins

    if verbose:
        print_qreservoir_test_results(
            best_ridge=best_ridge,
            test_mse=result["test_mse"],
            test_rmse=result["test_rmse"],
            test_mae=result["test_mae"]
        )

    return result


# ==================================
# PLOTTING
# ==================================

def plot_loss(
    history: dict[str, list[float]],
    history_final: list[float] | None = None,
    title: str | None = None
) -> None:
    """
    Plot the training and validation loss curves from the model history.
    """
    # Plot training and validation loss
    plt.plot(history["Loss"], label="Training loss")
    plt.plot(history["Val loss"], label="Validation loss")

    if history_final is not None:
        plt.plot(history_final, label="Final training loss")

    # Set plot labels and style
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.legend()

    # Add title if provided
    if title is not None:
        plt.title(title)

    plt.show()

def plot_search_summary(search_summary: list[dict[str, object]],) -> None:
    """
    Plot the val loss curves of the search summary
    """
    plt.figure(figsize=(10,8))

    for item in search_summary:
        lr = item["lr"]
        batch_size = item["batch_size"]
        val_loss_curve = item["history"]["Val loss"]
        best_val_loss = item["best_val_loss"]

        epoch_values = range(1, len(val_loss_curve) + 1)

        plt.plot(
            epoch_values,
            val_loss_curve,
            label=(
                f"lr = {lr} |" 
                f"batch_size = {batch_size} |" 
                f"best_loss = {best_val_loss}"
            )
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.title("Hyperparameter search validation curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


    plt.show()

def plot_preds_and_error(
    real_data: np.ndarray,
    pred: np.ndarray,
    time: np.ndarray,
    horizon_step: int = 1,
    title: str | None = None,
    channel_labels: str | None = None,
    xlims: Sequence | None = None
) -> None:
    """
    Plot real and predicted channels together with the per-sample MAE.
    Supports selecting a specific prediction step when using multi-step horizons.

    ``real_data`` and ``time`` are expected to start at the first target point
    of the prediction region, for example ``dataset[val_end:]``.
    """
    real_data = np.asarray(real_data)
    pred = np.asarray(pred)
    time = np.asarray(time)
    n_channels = real_data.shape[1]

    if pred.ndim != 3:
        raise ValueError("pred must have shape (samples, horizon, channels)")

    if real_data.ndim != 2:
        raise ValueError("real_data must have shape (time, channels)")

    if channel_labels == None:
        channel_labels = (
            ["x", "y", "z"]
            if n_channels == 3
            else [f"Channel {i + 1}" for i in range(n_channels)]
        )

    n_plot, horizon, n_channels = pred.shape
    h = horizon_step - 1

    if not 1 <= horizon_step <= horizon:
        raise ValueError("horizon_step must be between 1 and the prediction horizon")

    # Select and align the requested horizon step
    time_plot = time[h:h + n_plot]
    real_plot = real_data[h:h + n_plot]
    pred_plot = pred[:, h]
    mae_plot = np.mean(np.abs(pred_plot - real_plot), axis=1)
    step_mae = mae_plot.mean()

    targets = np.stack(
        [real_data[step:step + n_plot] for step in range(horizon)],
        axis=1
    )

    global_mae = np.mean(np.abs(pred - targets))

    fig, axes = plt.subplots(
        n_channels + 1,
        1,
        figsize=(13, 2 * (n_channels + 1)),
        sharex=True
    )

    # Plot real and predicted values for every channel
    for i, ax in enumerate(axes[:-1]):
        ax.plot(time_plot, real_plot[:, i], label="Real values")
        ax.plot(
            time_plot,
            pred_plot[:, i],
            label=f"Prediction t+{horizon_step}",
            linestyle="--"
        )
        ax.set_ylabel(channel_labels[i])
        ax.grid(alpha=0.3)
    axes[0].legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.)

    # Plot mean absolute error
    axes[-1].plot(time_plot, mae_plot, color="red", label="MAE")
    axes[-1].set_ylabel("MAE")
    axes[-1].set_xlabel("Time")
    if xlims == None:
        axes[-1].set_xlim(time_plot[0], time_plot[-1])
    else:
        axes[-1].set_xlim(xlims[0], xlims[1])
    axes[-1].grid(alpha=0.3)

    # Add title if provided
    if title is not None:
        title_text = (
            f"{title} - Global MAE = {global_mae:.3e} | "
            f"MAE t+{horizon_step} = {step_mae:.3e}"
        )

        fig.suptitle(
            title_text,
            fontsize=14,
            fontweight="bold"
        )
    plt.tight_layout(rect=[0, 0, 0.85, 0.95])
    plt.show()


# ==================================
# MODEL CHECKPOINTS AND INFO
# ==================================

def save_model(
    model: torch.nn.Module,
    history: dict[str, list[float]],
    model_path: str
) -> None:
    """
    Save a model checkpoint with its training history.
    """
    # Create the output directory if needed
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    # Store model weights and history
    checkpoint = {
        "state": model.state_dict(),
        "history": history
    }
    torch.save(
        checkpoint,
        model_path
    )

def load_model(
    model: torch.nn.Module,
    model_path: str
) -> dict[str, list[float]]:
    """
    Load a model checkpoint and return its training history.
    """
    # Load the checkpoint
    checkpoint = torch.load(
        model_path,
        map_location="cpu"
    )

    # Restore model weights
    model.load_state_dict(checkpoint["state"])

    return checkpoint["history"]

def count_parameters(model: torch.nn.Module) -> None:
    """
    Count the total and trainable parameters of a model.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total:,} | Trainable: {trainable:,}")


# ==================================
# FORECASTING BASELINES
# ==================================

def persistence_benchmark(
    dataset: np.ndarray,
    val_end: int,
    horizon: int,
) -> dict:
    """
    Evaluate a persistence baseline over the test region.
    """
    n_points = len(dataset)
    n_channels = dataset.shape[1]

    persistence_origins = range(
        val_end - 1,
        n_points - horizon
    )

    persistence_preds = np.empty(
        (
            len(persistence_origins),
            horizon,
            n_channels
        )
    )

    persistence_targets = np.empty_like(persistence_preds)

    for origin_index, t in enumerate(persistence_origins):
        persistence_preds[origin_index] = dataset[t]

        persistence_targets[origin_index] = dataset[
            t + 1:t + 1 + horizon
        ]

    test_result_persistence = compute_forecast_metrics(
        y_pred=persistence_preds,
        y_true=persistence_targets
    )

    return {
        "y_true": persistence_targets, # (n_origins, horizon, n_channels)
        "y_pred": persistence_preds, # (n_origins, horizon, n_channels)
        "rmse_list": test_result_persistence["rmse_list"], # (n_origins, horizon)
        "mae_list": test_result_persistence["mae_list"] # (n_origins, horizon)
    }
