"""Run repeated hyperparameter searches for classical and quantum forecasters."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from models import (
    LSTM_Model,
    NN_Model,
    QLSTM_Model,
    QNN_Model,
    iQTransformer_Model,
    iTransformer_Model,
)
from utils import (
    append_hyperparameter_search_to_csv,
    create_split_tensors,
    generate_lorenz,
    generate_mackey_glass,
    get_next_hyperparameter_seed,
    reset_seeds,
    search_best_training_config,
    summarize_hyperparameter_search_csv,
)


DROPOUT_VALUES = (0.0, 0.1, 0.2)
BATCH_SIZE_VALUES = (16, 32, 64)
LR_VALUES = (5e-4, 1e-3, 5e-3)
MODEL_NAMES = ("NN", "LSTM", "iTransformer", "QNN", "QLSTM", "iQTransformer")


def add_common_arguments(
    parser: argparse.ArgumentParser,
    *,
    h: float,
    stride: int,
) -> None:
    """Add options shared by both datasets, using the QRC defaults."""
    general = parser.add_argument_group("general parameters")
    general.add_argument(
        "--output_path",
        type=Path,
        required=True,
        help=(
            "CSV output path. Relative paths are resolved from the project root "
            "and parent directories are created automatically."
        ),
    )
    general.add_argument("--epochs", type=int, default=150)
    general.add_argument("--patience", type=int, default=20)
    general.add_argument("--model", choices=MODEL_NAMES, required=True)

    seeds = general.add_mutually_exclusive_group()
    seeds.add_argument(
        "--n_seeds",
        type=int,
        default=5,
        help="Number of consecutive seeds to append to this experiment setup",
    )
    seeds.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Specific non-negative seeds to execute",
    )

    context = parser.add_argument_group("context parameters")
    context.add_argument("--window", type=int, default=5)
    context.add_argument("--horizon", type=int, default=10)

    dataset = parser.add_argument_group("dataset parameters")
    dataset.add_argument("--n_points", type=int, default=8000)
    dataset.add_argument("--train_end", type=int, default=6000)
    dataset.add_argument("--val_end", type=int, default=7000)
    dataset.add_argument(
        "--scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scale the dataset using training data bounds (default: enabled)",
    )
    dataset.add_argument("--h", type=float, default=h)
    dataset.add_argument("--stride", type=int, default=stride)
    dataset.add_argument("--in_channels", type=int, choices=(1, 2, 3), default=3)
    dataset.add_argument("--out_channels", type=int, choices=(1, 2, 3), default=3)
    dataset.add_argument(
        "--repeat_first_channel",
        action="store_true",
        help="Repeat the first dataset channel across all input channels",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hyperparameter search for forecasting models"
    )
    datasets = parser.add_subparsers(
        dest="dataset",
        title="datasets",
        metavar="{lorenz,mackey-glass}",
        required=True,
    )

    lorenz = datasets.add_parser("lorenz", help="Use the Lorenz system")
    add_common_arguments(lorenz, h=0.01, stride=1)
    lorenz_dataset = lorenz.add_argument_group("Lorenz parameters")
    lorenz_dataset.add_argument("--sigma", type=float, default=10.0)
    lorenz_dataset.add_argument("--rho", type=float, default=28.0)
    lorenz_dataset.add_argument("--beta", type=float, default=8 / 3)

    mackey_glass = datasets.add_parser(
        "mackey-glass",
        help="Use the coupled Mackey-Glass system",
    )
    add_common_arguments(mackey_glass, h=0.1, stride=10)
    mackey_glass_dataset = mackey_glass.add_argument_group(
        "Mackey-Glass parameters"
    )
    mackey_glass_dataset.add_argument("--delay", type=int, default=25)
    mackey_glass_dataset.add_argument("--coupling", type=float, default=0.025)
    mackey_glass_dataset.add_argument("--beta", type=float, default=0.2)
    mackey_glass_dataset.add_argument("--gamma", type=float, default=0.1)
    mackey_glass_dataset.add_argument("--power", type=float, default=10.0)

    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not 0 < args.train_end < args.val_end < args.n_points:
        parser.error("require 0 < train_end < val_end < n_points")
    if min(args.epochs, args.patience, args.window, args.horizon) <= 0:
        parser.error("epochs, patience, window and horizon must be positive")
    if args.seeds is None and args.n_seeds <= 0:
        parser.error("n_seeds must be positive")
    if args.seeds is not None:
        if any(seed < 0 for seed in args.seeds):
            parser.error("all seeds must be non-negative")
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("seeds cannot contain duplicates")
    if args.h <= 0 or args.stride <= 0:
        parser.error("h and stride must be positive")
    if args.horizon > min(
        args.val_end - args.train_end,
        args.n_points - args.val_end,
    ):
        parser.error("horizon must fit inside both validation and test segments")
    if args.train_end < args.window + args.horizon:
        parser.error("train_end must cover window and horizon")

    if args.dataset == "lorenz":
        if args.sigma <= 0 or args.beta <= 0:
            parser.error("sigma and beta must be positive")
    else:
        if args.delay <= 0 or args.delay / args.h < 1:
            parser.error("delay must be positive, with delay / h >= 1")
        if min(args.beta, args.gamma, args.power) <= 0:
            parser.error("beta, gamma and power must be positive")

    if args.model == "QNN" and args.window < 2:
        parser.error("QNN requires window >= 2")
    if args.model == "iQTransformer" and args.in_channels != args.out_channels:
        parser.error("iQTransformer requires in_channels == out_channels")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def build_dataset(args: argparse.Namespace) -> np.ndarray:
    common = {
        "n_points": args.n_points,
        "stride": args.stride,
        "h": args.h,
        "train_end": args.train_end,
        "scale": args.scale,
    }
    if args.dataset == "lorenz":
        dataset, _ = generate_lorenz(
            **common,
            params=(args.sigma, args.rho, args.beta),
        )
    else:
        dataset, _ = generate_mackey_glass(
            **common,
            delay=args.delay,
            coupling=args.coupling,
            params=(args.beta, args.gamma, args.power),
        )
    return dataset


def experiment_metadata(args: argparse.Namespace) -> dict[str, object]:
    """Return a stable CSV schema containing every effective experiment input."""
    is_lorenz = args.dataset == "lorenz"
    return {
        "model": args.model,
        "window": args.window,
        "horizon": args.horizon,
        "dataset": args.dataset.replace("-", "_"),
        "n_points": args.n_points,
        "train_end": args.train_end,
        "val_end": args.val_end,
        "h": args.h,
        "delay": None if is_lorenz else args.delay,
        "coupling": None if is_lorenz else args.coupling,
        "beta": args.beta,
        "gamma": None if is_lorenz else args.gamma,
        "power": None if is_lorenz else args.power,
        "sigma": args.sigma if is_lorenz else None,
        "rho": args.rho if is_lorenz else None,
        "stride": args.stride,
        "in_channels": args.in_channels,
        "repeat_first_channel": args.repeat_first_channel,
        "out_channels": args.out_channels,
        "scale": args.scale,
        "epochs": args.epochs,
        "patience": args.patience,
    }


def build_model(args: argparse.Namespace, dropout: float) -> nn.Module:
    common = {
        "horizon": args.horizon,
        "dropout": dropout,
        "in_channels": args.in_channels,
        "out_channels": args.out_channels,
    }
    if args.model == "NN":
        return NN_Model(window=args.window, **common)
    if args.model == "LSTM":
        return LSTM_Model(**common)
    if args.model == "iTransformer":
        return iTransformer_Model(window=args.window, **common)
    if args.model == "QNN":
        return QNN_Model(window=args.window, **common)
    if args.model == "QLSTM":
        return QLSTM_Model(**common)
    if args.model == "iQTransformer":
        return iQTransformer_Model(
            window=args.window,
            horizon=args.horizon,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported model: {args.model}")


def prepare_split_tensors(
    args: argparse.Namespace,
    dataset: np.ndarray,
) -> dict[str, object]:
    input_data = dataset[:, :args.in_channels]
    if args.repeat_first_channel:
        input_data = np.repeat(dataset[:, :1], args.in_channels, axis=1)
    target_data = dataset[:, :args.out_channels]

    return create_split_tensors(
        x_data=input_data,
        y_data=target_data,
        window=args.window,
        horizon=args.horizon,
        train_end=args.train_end,
        val_end=args.val_end,
    )


def run_seed(
    seed: int,
    args: argparse.Namespace,
    csv_path: Path,
    split_tensors: dict[str, object],
    metadata: dict[str, object],
) -> None:
    reset_seeds(seed)

    def create_model(dropout: float) -> nn.Module:
        return build_model(args, dropout)

    _, search_summary = search_best_training_config(
        split_tensors=split_tensors,
        lr_values=LR_VALUES,
        batch_size_values=BATCH_SIZE_VALUES,
        dropout_values=DROPOUT_VALUES,
        epochs=args.epochs,
        loss_fn=nn.MSELoss(),
        create_model=create_model,
        seed=seed,
        patience=args.patience,
    )

    append_hyperparameter_search_to_csv(
        csv_path=str(csv_path),
        seed=seed,
        search_summary=search_summary,
        metadata=metadata,
    )


def resolve_output_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def select_seeds(
    args: argparse.Namespace,
    csv_path: Path,
    metadata: dict[str, object],
) -> list[int] | range:
    if args.seeds is not None:
        return args.seeds

    first_seed = get_next_hyperparameter_seed(
        str(csv_path),
        **metadata,
    )
    return range(first_seed, first_seed + args.n_seeds)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    csv_path = resolve_output_path(args.output_path)
    metadata = experiment_metadata(args)
    dataset = build_dataset(args)
    split_tensors = prepare_split_tensors(args, dataset)
    seeds = select_seeds(args, csv_path, metadata)

    for seed in seeds:
        print(f"\nRunning {args.model} hyperparameter search for seed {seed}")
        run_seed(seed, args, csv_path, split_tensors, metadata)

    summary = summarize_hyperparameter_search_csv(
        str(csv_path),
        filters=metadata,
    )
    print("\nBest mean validation configurations:")
    print(summary.head(10).to_string(index=False))
    print(f"\nRaw search results saved to: {csv_path}")


if __name__ == "__main__":
    main()
