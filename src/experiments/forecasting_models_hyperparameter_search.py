"""Search forecasters using dataset observations."""

import argparse
import sys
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
from search_grid import BATCH_SIZE_VALUES, DROPOUT_VALUES, LR_VALUES, SEARCH_CONFIGURATIONS
from utils import (
    append_hyperparameter_search_to_csv,
    create_split_tensors,
    generate_lorenz,
    generate_mackey_glass,
    get_next_hyperparameter_seed,
    reset_seeds,
    search_best_training_config,
    select_input_channels,
    summarize_hyperparameter_search_csv,
    validate_forecast_context,
    validate_seed_arguments,
)


DESCRIPTION = "Search forecasters using dataset observations"
MODELS = {
    "NN": NN_Model,
    "LSTM": LSTM_Model,
    "iTransformer": iTransformer_Model,
    "iTransformerRawJoint": partial(iTransformer_Model, joint_head=True),
    "QNN": QNN_Model,
    "QLSTM": QLSTM_Model,
    "iQTransformer": iQTransformer_Model,
}


def add_common_arguments(
    parser: argparse.ArgumentParser,
    h: float,
    stride: int,
) -> None:
    """Add the same forecasting defaults to both dataset subcommands."""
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
    general.add_argument("--model", choices=MODELS, required=True)
    general.add_argument(
        "--config-index",
        type=int,
        choices=range(len(SEARCH_CONFIGURATIONS)),
        help="Evaluate one grid configuration with one explicit seed and its own CSV.",
    )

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
    context.add_argument(
        "--washout_steps",
        type=int,
        default=150,
        help="Initial steps excluded from model windows (QRC warm-up, default: %(default)s)",
    )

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
    dataset.add_argument(
        "--in_channels", type=int, choices=(1, 2, 3), default=3,
    )
    dataset.add_argument(
        "--out_channels", type=int, choices=(1, 2, 3), default=3,
    )
    dataset.add_argument(
        "--repeat_first_channel",
        action="store_true",
        help="Repeat the first dataset channel across all input channels",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    datasets = parser.add_subparsers(
        dest="dataset",
        title="datasets",
        metavar="{lorenz,mackey-glass}",
        required=True,
    )

    lorenz = datasets.add_parser("lorenz", help="Use the Lorenz system")
    add_common_arguments(
        lorenz,
        h=0.01,
        stride=1,
    )
    lorenz_dataset = lorenz.add_argument_group("Lorenz parameters")
    lorenz_dataset.add_argument("--sigma", type=float, default=10.0)
    lorenz_dataset.add_argument("--rho", type=float, default=28.0)
    lorenz_dataset.add_argument("--beta", type=float, default=8 / 3)

    mackey_glass = datasets.add_parser(
        "mackey-glass",
        help="Use the coupled Mackey-Glass system",
    )
    add_common_arguments(
        mackey_glass,
        h=0.1,
        stride=10,
    )
    mackey_glass_dataset = mackey_glass.add_argument_group("Mackey-Glass parameters")
    mackey_glass_dataset.add_argument("--delay", type=int, default=25)
    mackey_glass_dataset.add_argument("--coupling", type=float, default=0.025)
    mackey_glass_dataset.add_argument("--beta", type=float, default=0.2)
    mackey_glass_dataset.add_argument("--gamma", type=float, default=0.1)
    mackey_glass_dataset.add_argument("--power", type=float, default=10.0)

    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if min(args.epochs, args.patience) <= 0:
        parser.error("epochs and patience must be positive")
    if args.config_index is not None and (args.seeds is None or len(args.seeds) != 1):
        parser.error("--config-index requires exactly one explicit seed in --seeds")
    if args.model == "QNN" and args.window < 2:
        parser.error("QNN requires window >= 2")
    if args.model in {"iTransformerRawJoint", "iQTransformer"} and args.in_channels != args.out_channels:
        parser.error(f"{args.model} requires model input channels == out_channels")

    try:
        validate_seed_arguments(args)
        validate_forecast_context(args)
    except ValueError as exc:
        parser.error(str(exc))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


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


def prepare_split_tensors(
    args: argparse.Namespace,
    dataset: np.ndarray,
) -> dict[str, torch.Tensor]:
    input_data = select_input_channels(args, dataset)[args.washout_steps:]
    return create_split_tensors(
        x_data=input_data,
        y_data=dataset[:, :args.out_channels],
        window=args.window,
        horizon=args.horizon,
        train_end=args.train_end,
        val_end=args.val_end,
        target_offset=args.washout_steps,
    )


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
        "washout_steps": args.washout_steps,
    }


def metadata_for_output(
    csv_path: Path,
    metadata: dict[str, object],
) -> dict[str, object]:
    """Keep populated legacy direct-input CSVs resumable at their original offset."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return metadata

    stored = pd.read_csv(csv_path, nrows=1)
    if (
        stored.empty
        or "n_qubits" in stored.columns
        or set(metadata) - set(stored.columns) != {"washout_steps"}
    ):
        return metadata

    if metadata["washout_steps"] != 0:
        raise ValueError(
            f"{csv_path} contains legacy results with washout_steps=0. "
            "Use a new output path or --washout_steps 0 to resume that setup."
        )
    return {name: value for name, value in metadata.items() if name != "washout_steps"}


def run_experiment(args: argparse.Namespace) -> pd.DataFrame:
    output_path = PROJECT_ROOT / args.output_path
    config_index = getattr(args, "config_index", None)
    batch_sizes, dropouts, learning_rates = BATCH_SIZE_VALUES, DROPOUT_VALUES, LR_VALUES
    if config_index is not None:
        if output_path.exists() and output_path.stat().st_size:
            raise FileExistsError(f"Configuration output already exists: {output_path}")
        batch, dropout, lr = SEARCH_CONFIGURATIONS[config_index]
        batch_sizes, dropouts, learning_rates = (batch,), (dropout,), (lr,)

    dataset, _ = generate_dataset(args)
    metadata = experiment_metadata(args)
    metadata = metadata_for_output(output_path, metadata)
    seeds = args.seeds
    if seeds is None:
        first_seed = get_next_hyperparameter_seed(str(output_path), **metadata)
        seeds = range(first_seed, first_seed + args.n_seeds)

    print(f"Starting hyperparameter search for {args.model}:")
    for seed in seeds:
        print(f"\nSeed {seed}")
        reset_seeds(seed)
        tensors = prepare_split_tensors(args, dataset)
        in_channels = tensors["x_train"].shape[-1]

        def create_model(dropout: float) -> nn.Module:
            return build_model(args, in_channels, dropout)

        _, results = search_best_training_config(
            split_tensors=tensors,
            lr_values=learning_rates,
            batch_size_values=batch_sizes,
            dropout_values=dropouts,
            epochs=args.epochs,
            loss_fn=nn.MSELoss(),
            create_model=create_model,
            seed=seed,
            patience=args.patience,
        )
        append_hyperparameter_search_to_csv(
            csv_path=str(output_path),
            seed=seed,
            search_summary=results,
            metadata=metadata,
        )

    summary = summarize_hyperparameter_search_csv(str(output_path), filters=metadata)
    print(f"Raw search results saved to: {output_path}")
    return summary


def main(argv: list[str] | None = None) -> None:
    run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()
