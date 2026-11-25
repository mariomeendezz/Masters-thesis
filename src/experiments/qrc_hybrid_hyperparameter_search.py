"""Search forecasters using standardized QRC features."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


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
from quantum_reservoir import HamiltonianConfig, QuantumReservoir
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


DESCRIPTION = "Search forecasters using standardized QRC features"
DROPOUT_VALUES = (0.0, 0.1, 0.2)
BATCH_SIZE_VALUES = (16, 32, 64)
LR_VALUES = (5e-4, 1e-3, 5e-3)
MODELS = {
    "NN": NN_Model,
    "LSTM": LSTM_Model,
    "iTransformer": iTransformer_Model,
    "QNN": QNN_Model,
    "QLSTM": QLSTM_Model,
    "iQTransformer": iQTransformer_Model,
}

QRC_OBSERVABLES = ("Z", "local_zz", "local_pairs", "full")
QRC_CHANNELS_PER_QUBIT = {"amplitude": 1, "phase": 2, "bloch": 3}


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

    reservoir = parser.add_argument_group("reservoir parameters")
    reservoir.add_argument("--n_qubits", type=int, default=4)
    reservoir.add_argument("--reservoir_t", type=float, default=0.3)
    reservoir.add_argument("--n_vnodes", type=int, default=2)
    reservoir.add_argument("--observables", choices=QRC_OBSERVABLES, default="Z")
    reservoir.add_argument(
        "--inject_mode", choices=tuple(QRC_CHANNELS_PER_QUBIT), default="amplitude"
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


def qrc_feature_dimension(args: argparse.Namespace) -> int:
    """Return the number of measured QRC features at every time step."""
    n_pairs = args.n_qubits * (args.n_qubits - 1) // 2
    observables_per_vnode = {
        "Z": args.n_qubits,
        "full": 3 * args.n_qubits,
        "local_zz": 3 * args.n_qubits + n_pairs,
        "local_pairs": 3 * args.n_qubits + 9 * n_pairs,
    }[args.observables]
    return observables_per_vnode * args.n_vnodes


def validate_qrc_inputs(args: argparse.Namespace) -> None:
    if args.observables not in QRC_OBSERVABLES:
        raise ValueError(f"Unsupported QRC observables: {args.observables}")
    if args.inject_mode not in QRC_CHANNELS_PER_QUBIT:
        raise ValueError(f"Unsupported QRC injection mode: {args.inject_mode}")
    if (
        args.n_qubits <= 0
        or args.n_vnodes <= 0
        or not np.isfinite(args.reservoir_t)
        or args.reservoir_t <= 0
    ):
        raise ValueError("n_qubits, n_vnodes and reservoir_t must be positive and finite")
    channels_per_qubit = QRC_CHANNELS_PER_QUBIT[args.inject_mode]
    input_qubits = (args.in_channels + channels_per_qubit - 1) // channels_per_qubit
    if input_qubits >= args.n_qubits:
        raise ValueError(
            "the QRC requires at least one reservoir qubit in addition to "
            "the input-encoding qubits"
        )
    if args.model == "iQTransformer" and qrc_feature_dimension(args) != args.out_channels:
        raise ValueError("iQTransformer requires model input channels == out_channels")


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if min(args.epochs, args.patience) <= 0:
        parser.error("epochs and patience must be positive")
    if args.model == "QNN" and args.window < 2:
        parser.error("QNN requires window >= 2")

    try:
        validate_seed_arguments(args)
        validate_forecast_context(args)
        validate_qrc_inputs(args)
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
    if args.model in {"NN", "iTransformer", "QNN", "iQTransformer"}:
        options["window"] = args.window
    return MODELS[args.model](**options)


def initialize_qreservoir(
    args: argparse.Namespace,
    *,
    seed: int,
) -> QuantumReservoir:
    hamiltonian = HamiltonianConfig(
        J_mode="const",
        J_value=0.5,
        h_mode="uniform",
        h_min=0.1,
        h_max=1.0,
        initial_state="plus",
    )
    return QuantumReservoir(
        n_qubits=args.n_qubits,
        t=args.reservoir_t,
        n_vnodes=args.n_vnodes,
        window_size=args.window,
        horizon=args.horizon,
        observables=args.observables,
        hamiltonian=hamiltonian,
        inject_mode=args.inject_mode,
        washout_mode="discard",
        washout_steps=args.washout_steps,
        normalize_data=not args.scale,
        seed=seed,
    )


def prepare_qrc_features(
    args: argparse.Namespace,
    dataset: np.ndarray,
    seed: int,
    fit_end: int,
) -> np.ndarray:
    """Fit feature scaling on the fitting prefix and extend the QRC causally."""
    input_data = select_input_channels(args, dataset)
    reservoir = initialize_qreservoir(args, seed=seed)
    training_features = reservoir.prepare_features(input_data[:fit_end])
    scaler = StandardScaler().fit(training_features)

    feature_input_end = len(input_data) - args.horizon
    features = training_features
    if fit_end < feature_input_end:
        features = reservoir.update_state(input_data[fit_end:feature_input_end])

    expected_feature_dim = qrc_feature_dimension(args)
    if features.shape[1] != expected_feature_dim:
        raise RuntimeError(
            "Unexpected QRC feature dimension: "
            f"expected {expected_feature_dim}, got {features.shape[1]}"
        )
    return scaler.transform(features)


def prepare_split_tensors(
    args: argparse.Namespace,
    dataset: np.ndarray,
    seed: int,
) -> dict[str, torch.Tensor]:
    input_data = prepare_qrc_features(args, dataset, seed, fit_end=args.train_end)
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
        "n_qubits": args.n_qubits,
        "t": args.reservoir_t,
        "n_vnodes": args.n_vnodes,
        "observables": args.observables,
        "inject_mode": args.inject_mode,
    }


def run_experiment(args: argparse.Namespace) -> pd.DataFrame:
    dataset, _ = generate_dataset(args)
    output_path = PROJECT_ROOT / args.output_path
    metadata = experiment_metadata(args)
    seeds = args.seeds
    if seeds is None:
        first_seed = get_next_hyperparameter_seed(str(output_path), **metadata)
        seeds = range(first_seed, first_seed + args.n_seeds)

    print(f"Starting hyperparameter search for {args.model}:")
    for seed in seeds:
        print(f"\nSeed {seed}")
        reset_seeds(seed)
        tensors = prepare_split_tensors(args, dataset, seed)
        in_channels = tensors["x_train"].shape[-1]

        def create_model(dropout: float) -> nn.Module:
            return build_model(args, in_channels, dropout)

        _, results = search_best_training_config(
            split_tensors=tensors,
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
