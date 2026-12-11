"""Evaluate forecasters using dataset observations."""

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import (
    LSTM_Model,
    NN_Model,
    QLSTM_Model,
    QNN_Model,
    iQTransformer_Model,
    iTransformer_Model,
)
from utils import (
    append_seed_result,
    boolean_value,
    create_final_split_tensors,
    create_tensor_loader,
    float_value,
    generate_lorenz,
    generate_mackey_glass,
    integer_value,
    python_value,
    read_results_csv,
    read_seed_results,
    reset_seeds,
    select_input_channels,
    summarize_validation_runs,
    test_model,
    train_one_epoch,
    validate_forecast_context,
    validate_seed_arguments,
)


DESCRIPTION = "Evaluate forecasters using dataset observations"
MODELS = {
    "NN": NN_Model,
    "LSTM": LSTM_Model,
    "iTransformer": iTransformer_Model,
    "iTransformerRawJoint": partial(iTransformer_Model, joint_head=True),
    "QNN": QNN_Model,
    "QLSTM": QLSTM_Model,
    "iQTransformer": iQTransformer_Model,
}

TUNED_HYPERPARAMETERS = {"dropout", "batch_size", "lr"}
SEARCH_RESULT_COLUMNS = {
    "seed", "best_epoch", "best_val_loss", "val_mae", "val_rmse",
    "trainable_parameters", "execution_time_seconds", "is_best",
}
REQUIRED_SEARCH_COLUMNS = {
    "seed", "model", "window", "horizon", "dataset", "n_points", "train_end",
    "val_end", "h", "beta", "stride", "in_channels", "repeat_first_channel",
    "out_channels", "scale", "dropout", "batch_size", "lr", "best_epoch",
    "best_val_loss",
}
FINAL_METRIC_COLUMNS = (
    "test_loss", "test_mae", "test_rmse", "trainable_parameters",
    "execution_time_seconds",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument(
        "--hyperparameter_csv", type=Path, required=True,
        help="Raw hyperparameter-search CSV for one model and setup",
    )
    parser.add_argument(
        "--output_path", type=Path, required=True,
        help="Final per-seed result CSV; predictions go in predictions/ next to the CSV",
    )
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument(
        "--n_seeds", type=int, default=20,
        help="Number of new seeds, starting after the last search or final seed",
    )
    seeds.add_argument(
        "--seeds", type=int, nargs="+",
        help="Specific non-negative final-evaluation seeds",
    )
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        validate_seed_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def build_experiment_args(config: dict[str, object]) -> argparse.Namespace:
    """Build the model/dataset namespace used by the search implementation."""
    dataset_name = str(config.get("dataset", "")).strip().replace("-", "_")
    if dataset_name not in {"lorenz", "mackey_glass"}:
        raise ValueError(f"Unsupported dataset in hyperparameter CSV: {dataset_name}")

    model_name = str(config.get("model", "")).strip()
    if model_name not in MODELS:
        raise ValueError(f"Unsupported model in hyperparameter CSV: {model_name}")

    args = argparse.Namespace(
        dataset=dataset_name.replace("_", "-"),
        model=model_name,
        window=integer_value(config, "window"),
        horizon=integer_value(config, "horizon"),
        # Historical direct-input runs used every initial observation.
        washout_steps=integer_value(
            {"washout_steps": 0, **config}, "washout_steps", minimum=0,
        ),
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

    if dataset_name == "lorenz":
        args.sigma = float_value(config, "sigma")
        args.rho = float_value(config, "rho")
    else:
        args.delay = integer_value(config, "delay")
        args.coupling = float_value(config, "coupling")
        args.gamma = float_value(config, "gamma")
        args.power = float_value(config, "power")

    validate_forecast_context(args)
    if args.model == "QNN" and args.window < 2:
        raise ValueError("QNN requires window >= 2")
    if args.model in {"iTransformerRawJoint", "iQTransformer"} and args.in_channels != args.out_channels:
        raise ValueError(f"{args.model} requires model input channels == out_channels")

    args.dropout = float_value(config, "dropout", minimum=0.0)
    args.batch_size = integer_value(config, "batch_size")
    args.lr = float_value(config, "lr", minimum=0.0)
    if args.dropout >= 1 or args.lr <= 0:
        raise ValueError("dropout must be smaller than 1 and lr must be positive")
    return args


def load_best_configuration(csv_path: Path) -> dict[str, object]:
    results = read_results_csv(csv_path, REQUIRED_SEARCH_COLUMNS)
    config_columns = [name for name in results.columns if name not in SEARCH_RESULT_COLUMNS]
    context_columns = [name for name in config_columns if name not in TUNED_HYPERPARAMETERS]
    if len(results[context_columns].drop_duplicates()) != 1:
        raise ValueError("Use a search CSV with exactly one model, dataset and experiment setup")

    summary, search_seeds = summarize_validation_runs(results, config_columns)
    best = summary.sort_values(
        ["mean_best_val_loss", "std_best_val_loss"], kind="stable", na_position="last",
    ).iloc[0]
    config = {name: python_value(best[name]) for name in config_columns}
    return {
        "args": build_experiment_args(config),
        "config": config,
        "search_seeds": search_seeds,
        "search_n_configurations": len(summary),
        "mean_best_val_loss": float(best["mean_best_val_loss"]),
        "std_best_val_loss": python_value(best["std_best_val_loss"]),
        "mean_best_epoch": float(best["mean_best_epoch"]),
        "selected_epoch": max(1, round(float(best["mean_best_epoch"]))),
    }


def generate_dataset(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    if args.dataset == "lorenz":
        return generate_lorenz(
            n_points=args.n_points,
            train_end=args.train_end,
            stride=args.stride,
            h=args.h,
            params=(args.sigma, args.rho, args.beta),
            scale=args.scale,
        )
    return generate_mackey_glass(
        n_points=args.n_points,
        train_end=args.train_end,
        stride=args.stride,
        h=args.h,
        delay=args.delay,
        coupling=args.coupling,
        params=(args.beta, args.gamma, args.power),
        scale=args.scale,
    )


def build_model(args: argparse.Namespace, in_channels: int, dropout: float) -> nn.Module:
    options = {
        "horizon": args.horizon,
        "in_channels": in_channels,
        "out_channels": args.out_channels,
        "dropout": dropout,
    }
    if args.model in {"NN", "iTransformer", "iTransformerRawJoint", "QNN", "iQTransformer"}:
        options["window"] = args.window
    return MODELS[args.model](**options)


def prepare_final_tensors(
    args: argparse.Namespace,
    dataset: np.ndarray,
) -> dict[str, torch.Tensor]:
    input_data = select_input_channels(args, dataset)[args.washout_steps:]
    return create_final_split_tensors(
        x_data=input_data,
        y_data=dataset[:, :args.out_channels],
        window=args.window,
        horizon=args.horizon,
        val_end=args.val_end,
        target_offset=args.washout_steps,
    )


def experiment_metadata(selection: dict[str, object], search_csv: Path) -> dict[str, object]:
    args = selection["args"]
    config = selection["config"].copy()
    for name in (
        "model", "window", "horizon", "n_points", "train_end", "val_end", "h",
        "stride", "in_channels", "repeat_first_channel", "out_channels", "scale",
        "dropout", "batch_size", "lr",
    ):
        config[name] = getattr(args, name)
    config["dataset"] = args.dataset.replace("-", "_")
    if "washout_steps" in config:
        config["washout_steps"] = args.washout_steps

    csv_name = (
        search_csv.relative_to(PROJECT_ROOT).as_posix()
        if search_csv.is_relative_to(PROJECT_ROOT)
        else str(search_csv)
    )
    return {
        **config,
        "search_n_seeds": len(selection["search_seeds"]),
        "search_seeds": json.dumps(selection["search_seeds"]),
        "search_n_configurations": selection["search_n_configurations"],
        "mean_best_val_loss": selection["mean_best_val_loss"],
        "std_best_val_loss": selection["std_best_val_loss"],
        "mean_best_epoch": selection["mean_best_epoch"],
        "selected_epoch": selection["selected_epoch"],
        "final_train_end": args.val_end,
        "hyperparameter_csv": csv_name,
    }


def run_experiment(cli_args: argparse.Namespace) -> pd.DataFrame:
    search_csv = (PROJECT_ROOT / cli_args.hyperparameter_csv).resolve()
    output_path = (PROJECT_ROOT / cli_args.output_path).resolve()
    if search_csv == output_path:
        raise ValueError("Use different files for the search CSV and the final results")

    selection = load_best_configuration(search_csv)
    args = selection["args"]
    epochs = selection["selected_epoch"]
    dataset, _ = generate_dataset(args)
    metadata = experiment_metadata(selection, search_csv)

    stored = read_seed_results(output_path, metadata, FINAL_METRIC_COLUMNS)
    seeds = cli_args.seeds
    if seeds is None:
        first_seed = max(stored["seed"].tolist() or selection["search_seeds"]) + 1
        seeds = range(first_seed, first_seed + cli_args.n_seeds)
    else:
        duplicates = sorted(set(seeds) & set(stored["seed"]))
        if duplicates:
            raise ValueError(f"Final-evaluation seeds already stored: {duplicates}")

    print(f"Starting final evaluation for {args.model} on {args.dataset}:")
    print(f"Search CSV: {search_csv}")
    print(f"Dropout={args.dropout}, batch size={args.batch_size}, lr={args.lr}, epochs={epochs}")
    print(f"Final seeds: {list(seeds)}")
    for seed in seeds:
        print(f"\nSeed {seed}")
        tensors = prepare_final_tensors(args, dataset)
        start_time = time.perf_counter()
        reset_seeds(seed)
        train_loader = create_tensor_loader(
            tensors["x_train_val"], tensors["y_train_val"], args.batch_size, shuffle=True,
        )
        test_loader = create_tensor_loader(
            tensors["x_test"], tensors["y_test"], args.batch_size, shuffle=False,
        )
        model = build_model(args, tensors["x_train_val"].shape[-1], args.dropout)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

        for epoch in range(1, epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
            if epoch == 1 or epoch == epochs or epoch % 10 == 0:
                print(f"Epoch {epoch:3d}/{epochs} | train+val loss: {train_loss:.3e}")

        test_result = test_model(model, test_loader, loss_fn, args.horizon, args.out_channels)
        metrics = {
            "test_loss": float(test_result["loss"]),
            "test_mae": float(test_result["mae"]),
            "test_rmse": float(test_result["rmse"]),
            "trainable_parameters": trainable_parameters,
            "execution_time_seconds": time.perf_counter() - start_time,
        }
        for name, value in metrics.items():
            if not np.isfinite(value) or value < 0:
                raise RuntimeError(f"Final evaluation produced invalid {name}")
        append_seed_result(
            output_path, seed, metadata, metrics,
            y_pred=test_result["y_pred"],
            target_start=tensors["target_start_test"].numpy(),
        )
        print(f"Saved seed {seed} | MAE={metrics['test_mae']:.6e} | RMSE={metrics['test_rmse']:.6e}")

    results = read_seed_results(output_path, metadata, FINAL_METRIC_COLUMNS)
    print(f"Stored final seeds: {len(results)}")
    for metric in ("test_mae", "test_rmse"):
        values = pd.to_numeric(results[metric], errors="raise")
        print(f"{metric}: mean={values.mean():.6e}, std={values.std(ddof=0):.6e}")
    print(f"Results saved to: {output_path}")
    return results


def main(argv: list[str] | None = None) -> None:
    run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()
