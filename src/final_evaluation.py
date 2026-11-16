"""Shared utilities for repeated test runs of the selected models."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from utils import (
    create_tensor_loader,
    create_train_val_loader_from_tensors,
    generate_mackey_glass,
    reset_seeds,
    test_model,
    train_one_epoch,
)

if TYPE_CHECKING:
    from quantum_reservoir import QuantumReservoir


SUPPORTED_DATASETS = ("mackey_glass",)
RESULT_COLUMNS = ["seed", "predictions", "mean_mae"]
SELECTED_HYPERPARAMETERS = (
    "window",
    "horizon",
    "dropout",
    "batch_size",
    "lr",
    "selected_epoch",
    "qubits",
    "ridge",
)
INTEGER_DISPLAY_FIELDS = {
    "rank",
    "window",
    "horizon",
    "batch_size",
    "selected_epoch",
    "qubits",
    "n_seeds",
}


def parse_run_args(
    description: str,
    default_dataset: str,
    default_n_seeds: int,
) -> argparse.Namespace:
    """Parse the common command-line options used by the final-test scripts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default=default_dataset,
        help="Dataset whose hyperparameter summary and test split will be used.",
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--n-seeds",
        type=int,
        default=default_n_seeds,
        help="Number of new consecutive seeds to run and append.",
    )
    seed_group.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Manual list of seeds instead of automatic continuation, "
            "for example: --seeds 3 8 21."
        ),
    )
    args = parser.parse_args()

    if args.seeds is None and args.n_seeds < 1:
        parser.error("--n-seeds must be at least 1")
    if args.seeds is not None:
        if any(seed < 0 for seed in args.seeds):
            parser.error("all values passed to --seeds must be non-negative")
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("--seeds cannot contain duplicate values")

    return args


def load_best_hyperparameters(
    project_root: Path,
    dataset_name: str,
    model_name: str,
) -> pd.Series:
    """Load the rank-1 configuration for one model from a dataset summary."""
    summary_path = hyperparameter_summary_path(project_root, dataset_name)
    if not summary_path.is_file():
        raise FileNotFoundError(f"Hyperparameter summary not found: {summary_path}")

    summary = pd.read_csv(summary_path)
    required_columns = {"dataset", "model", "window", "horizon"}
    missing_columns = required_columns - set(summary.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns in {summary_path}: {', '.join(sorted(missing_columns))}"
        )

    candidates = summary[
        (summary["dataset"].astype(str) == dataset_name)
        & (summary["model"].astype(str) == model_name)
    ].copy()
    if candidates.empty:
        raise ValueError(
            f"No configuration for model '{model_name}' and dataset "
            f"'{dataset_name}' in {summary_path}"
        )

    if "rank" in candidates.columns:
        best = candidates[pd.to_numeric(candidates["rank"], errors="coerce") == 1]
        if len(best) != 1:
            raise ValueError(
                f"Expected exactly one rank-1 row for '{model_name}' in {summary_path}"
            )
        return best.iloc[0]

    if "mean_best_val_loss" not in candidates.columns:
        raise ValueError(
            f"Missing both 'rank' and 'mean_best_val_loss' in {summary_path}"
        )
    return candidates.sort_values("mean_best_val_loss").iloc[0]


def hyperparameter_summary_path(project_root: Path, dataset_name: str) -> Path:
    """Return the conventional summary CSV path for a dataset."""
    return (
        project_root
        / "results"
        / "hyperparameter_search"
        / "summaries"
        / f"{dataset_name}_hyperparameter_summary.csv"
    )


def print_run_configuration(
    project_root: Path,
    dataset_name: str,
    model_name: str,
    best_hyperparameters: pd.Series,
    seeds: Sequence[int],
    csv_path: Path,
    fixed_hyperparameters: dict[str, object] | None = None,
) -> None:
    """Print the selected row and effective model settings before a run."""
    separator = "=" * 64
    print(f"\n{separator}")
    print("TEST RUN CONFIGURATION")
    print(separator)
    print(f"Dataset:            {dataset_name}")
    print(f"Model:              {model_name}")
    print(
        "Summary CSV:        "
        f"{hyperparameter_summary_path(project_root, dataset_name)}"
    )
    print(f"Results CSV:        {csv_path}")
    if isinstance(seeds, range) and seeds.step == 1:
        seed_text = f"{seeds.start}..{seeds.stop - 1}"
        seed_mode = "automatic"
    else:
        seed_text = ", ".join(str(seed) for seed in seeds)
        seed_mode = "manual"
    print(f"Seed selection:     {seed_mode}")
    print(f"New seeds:          {seed_text} ({len(seeds)} runs)")

    print("\nSelected hyperparameters:")
    for name in SELECTED_HYPERPARAMETERS:
        if name in best_hyperparameters.index and not pd.isna(best_hyperparameters[name]):
            value = best_hyperparameters[name]
            if name in INTEGER_DISPLAY_FIELDS:
                value = int(value)
            print(f"  {name}: {value}")

    if fixed_hyperparameters:
        print("\nFixed hyperparameters:")
        for name, value in fixed_hyperparameters.items():
            print(f"  {name}: {value}")

    print("\nSelection statistics:")
    for name in ("rank", "mean_best_val_loss", "mean_best_epoch", "n_seeds"):
        if name in best_hyperparameters.index and not pd.isna(best_hyperparameters[name]):
            value = best_hyperparameters[name]
            if name in INTEGER_DISPLAY_FIELDS:
                value = int(value)
            print(f"  {name}: {value}")
    print(separator)


def integer_hyperparameter(row: pd.Series, name: str, minimum: int = 1) -> int:
    """Read and validate an integer-valued hyperparameter."""
    if name not in row.index or pd.isna(row[name]):
        raise ValueError(f"Missing hyperparameter '{name}' in the selected summary row")

    value_as_float = float(row[name])
    value = int(value_as_float)
    if not np.isclose(value_as_float, value) or value < minimum:
        raise ValueError(f"Invalid integer hyperparameter '{name}': {row[name]}")
    return value


def float_hyperparameter(row: pd.Series, name: str, minimum: float = 0.0) -> float:
    """Read and validate a finite floating-point hyperparameter."""
    if name not in row.index or pd.isna(row[name]):
        raise ValueError(f"Missing hyperparameter '{name}' in the selected summary row")

    value = float(row[name])
    if not np.isfinite(value) or value < minimum:
        raise ValueError(f"Invalid hyperparameter '{name}': {row[name]}")
    return value


def load_dataset(dataset_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the Mackey-Glass input and target series."""
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    dataset, _ = generate_mackey_glass(
        n_points=3000,
        train_end=2200,
        scale=False,
    )
    return dataset, dataset


def split_boundaries(dataset_name: str, n_points: int) -> tuple[int, int]:
    """Return the train and validation boundaries used in model selection."""
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    train_end, val_end = 2200, 2600

    if not 0 < train_end < val_end < n_points:
        raise ValueError(
            f"Invalid split boundaries for {dataset_name}: "
            f"train_end={train_end}, val_end={val_end}, n_points={n_points}"
        )
    return train_end, val_end


def result_csv_path(project_root: Path, dataset_name: str, model_name: str) -> Path:
    """Return the per-dataset, per-model result path."""
    return (
        project_root
        / "results"
        / "final_test"
        / "raw"
        / dataset_name
        / f"{model_name}.csv"
    )


def next_test_seed(csv_path: Path) -> int:
    """Return one more than the last seed stored in a result CSV."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return 0

    results = pd.read_csv(csv_path, usecols=lambda column: column == "seed")
    if "seed" not in results.columns:
        raise ValueError(f"Missing 'seed' column in {csv_path}")

    seeds = pd.to_numeric(results["seed"], errors="coerce").dropna()
    if seeds.empty:
        raise ValueError(f"No valid seeds found in {csv_path}")

    last_seed_as_float = float(seeds.iloc[-1])
    last_seed = int(last_seed_as_float)
    if not np.isclose(last_seed_as_float, last_seed) or last_seed < 0:
        raise ValueError(f"Invalid last seed in {csv_path}: {seeds.iloc[-1]}")
    return last_seed + 1


def pending_test_seeds(csv_path: Path, n_seeds: int) -> range:
    """Return the next ``n_seeds`` consecutive seeds for a result file."""
    first_seed = next_test_seed(csv_path)
    return range(first_seed, first_seed + n_seeds)


def select_test_seeds(
    csv_path: Path,
    n_seeds: int,
    manual_seeds: Sequence[int] | None = None,
) -> range | list[int]:
    """Select automatic seeds or validate an explicitly requested list."""
    if manual_seeds is None:
        return pending_test_seeds(csv_path, n_seeds)

    selected_seeds = [int(seed) for seed in manual_seeds]
    if any(seed < 0 for seed in selected_seeds):
        raise ValueError("Manual seeds must be non-negative")
    if len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError("Manual seeds cannot contain duplicate values")

    if csv_path.is_file() and csv_path.stat().st_size > 0:
        stored = pd.read_csv(csv_path, usecols=lambda column: column == "seed")
        if "seed" not in stored.columns:
            raise ValueError(f"Missing 'seed' column in {csv_path}")
        stored_seeds = set(
            pd.to_numeric(stored["seed"], errors="coerce")
            .dropna()
            .astype(int)
            .tolist()
        )
        duplicates = [seed for seed in selected_seeds if seed in stored_seeds]
        if duplicates:
            duplicate_text = ", ".join(str(seed) for seed in duplicates)
            raise ValueError(
                f"Manual seeds already registered in {csv_path}: {duplicate_text}"
            )

    return selected_seeds


def append_test_result(
    csv_path: Path,
    seed: int,
    predictions: np.ndarray,
    mean_mae: float,
) -> None:
    """Atomically append one seed, its predictions, and its mean MAE."""
    prediction_array = np.asarray(predictions, dtype=float)
    if prediction_array.ndim != 3:
        raise ValueError(
            "predictions must have shape (test_samples, horizon, channels)"
        )
    if not np.isfinite(prediction_array).all():
        raise ValueError("predictions contain non-finite values")
    if not np.isfinite(mean_mae) or mean_mae < 0:
        raise ValueError(f"Invalid mean MAE: {mean_mae}")

    row = pd.DataFrame(
        [{
            "seed": int(seed),
            "predictions": json.dumps(
                prediction_array.tolist(),
                separators=(",", ":"),
                allow_nan=False,
            ),
            "mean_mae": float(mean_mae),
        }],
        columns=RESULT_COLUMNS,
    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        stored = pd.read_csv(csv_path)
        missing_columns = set(RESULT_COLUMNS) - set(stored.columns)
        if missing_columns:
            raise ValueError(
                f"Missing columns in {csv_path}: {', '.join(sorted(missing_columns))}"
            )
        stored_seeds = pd.to_numeric(stored["seed"], errors="coerce")
        if (stored_seeds == int(seed)).any():
            raise ValueError(f"Seed {seed} is already registered in {csv_path}")
        output = pd.concat([stored[RESULT_COLUMNS], row], ignore_index=True)
    else:
        output = row

    temporary_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    output.to_csv(temporary_path, index=False)
    os.replace(temporary_path, csv_path)


def train_and_test_torch_model(
    split_tensors: dict[str, torch.Tensor],
    create_model: Callable[[float], torch.nn.Module],
    best_hyperparameters: pd.Series,
    seed: int,
    horizon: int,
    n_channels: int,
) -> dict[str, object]:
    """Train on train+validation for the selected epoch count, then test."""
    batch_size = integer_hyperparameter(best_hyperparameters, "batch_size")
    selected_epoch = integer_hyperparameter(best_hyperparameters, "selected_epoch")
    learning_rate = float_hyperparameter(best_hyperparameters, "lr")
    dropout = float_hyperparameter(best_hyperparameters, "dropout")

    train_val_loader = create_train_val_loader_from_tensors(
        split_tensors=split_tensors,
        batch_size=batch_size,
        shuffle_train=True,
    )

    reset_seeds(seed)
    model = create_model(dropout)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    loss_fn = nn.MSELoss()

    for epoch in range(selected_epoch):
        train_loss = train_one_epoch(
            model=model,
            loader=train_val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
        )
        if epoch == 0 or epoch + 1 == selected_epoch or (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1:3d}/{selected_epoch} | "
                f"train+val loss: {train_loss:.3e}"
            )

    test_loader = create_tensor_loader(
        split_tensors["x_test"],
        split_tensors["y_test"],
        batch_size=batch_size,
        shuffle=False,
    )
    return test_model(
        model=model,
        test_loader=test_loader,
        loss_fn=loss_fn,
        horizon=horizon,
        n_channels=n_channels,
    )


def create_quantum_reservoir(
    seed: int,
    qubits: int,
    window: int,
    horizon: int,
    washout_steps: int,
    ridge: float = 1.0,
) -> QuantumReservoir:
    """Create the reservoir configuration shared by the search scripts."""
    from quantum_reservoir import (
        HamiltonianConfig,
        QuantumReservoir,
        ReadoutConfig,
    )

    hamiltonian = HamiltonianConfig(
        J_mode="const",
        J_value=0.5,
        h_mode="uniform",
        h_min=0.1,
        h_max=1.0,
        initial_state="plus",
    )
    readout = ReadoutConfig(method="ridge", ridge=ridge)
    return QuantumReservoir(
        n_qubits=qubits,
        t=0.3,
        n_vnodes=2,
        window_size=window,
        horizon=horizon,
        observables="Z",
        hamiltonian=hamiltonian,
        readout=readout,
        washout_mode="discard",
        washout_steps=washout_steps,
        normalize_data=True,
        seed=seed,
    )


def evaluate_qrc_test_seed(
    dataset: np.ndarray,
    seed: int,
    qubits: int,
    ridge: float,
    window: int,
    horizon: int,
    val_end: int,
    target_data: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Fit QRC on train+validation and evaluate one seed on the test split."""
    reset_seeds(seed)
    reservoir = create_quantum_reservoir(
        seed=seed,
        qubits=qubits,
        window=window,
        horizon=horizon,
        washout_steps=150,
        ridge=ridge,
    )
    reservoir.fit(
        dataset[:val_end],
        target_data=target_data[:val_end] if target_data is not None else None,
    )

    if target_data is None:
        target_data = dataset

    origins = range(val_end - 1, len(dataset) - horizon)
    predictions = np.empty(
        (len(origins), horizon, target_data.shape[1]),
        dtype=float,
    )
    targets = np.empty_like(predictions)

    for origin_index, origin in enumerate(origins):
        if origin > val_end - 1:
            reservoir.update_state(dataset[origin:origin + 1])
        predictions[origin_index] = reservoir.forecast()
        targets[origin_index] = target_data[origin + 1:origin + 1 + horizon]

    mean_mae = float(np.mean(np.abs(predictions - targets)))
    return predictions, mean_mae


def run_and_store(
    seeds: Iterable[int],
    csv_path: Path,
    model_name: str,
    evaluate_seed: Callable[[int], tuple[np.ndarray, float]],
) -> None:
    """Evaluate and persist each seed immediately so runs are resumable."""
    for seed in seeds:
        print(f"\nRunning {model_name} test with seed {seed}")
        predictions, mean_mae = evaluate_seed(seed)
        append_test_result(
            csv_path=csv_path,
            seed=seed,
            predictions=predictions,
            mean_mae=mean_mae,
        )
        print(f"Saved seed {seed} | mean MAE: {mean_mae:.6e} | {csv_path}")
