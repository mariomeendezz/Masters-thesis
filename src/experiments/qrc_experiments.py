import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from quantum_reservoir import HamiltonianConfig, QuantumReservoir, ReadoutConfig
from utils import (
    compute_forecast_metrics,
    generate_lorenz,
    generate_mackey_glass,
    reset_seeds,
    select_best_ridge,
)


RIDGE_VALUES = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0)


def add_common_arguments(
    parser: argparse.ArgumentParser,
    h: float,
    stride: int,
) -> None:
    """Add options shared by both datasets, with dataset-specific defaults."""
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
    general.add_argument("--n_seeds", type=int, default=20)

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

    reservoir = parser.add_argument_group("reservoir parameters")
    reservoir.add_argument("--n_qubits", type=int, default=4)
    reservoir.add_argument("--reservoir_t", type=float, default=0.3)
    reservoir.add_argument("--n_vnodes", type=int, default=2)
    reservoir.add_argument("--washout_steps", type=int, default=150)
    reservoir.add_argument(
        "--observables",
        choices=("Z", "local_zz", "local_pairs", "full"),
        default="Z",
    )
    reservoir.add_argument(
        "--inject_mode",
        choices=("amplitude", "phase", "bloch"),
        default="amplitude",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quantum Reservoir Configuration")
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
    # Dataset splits
    if not 0 < args.train_end < args.val_end < args.n_points:
        parser.error("require 0 < train_end < val_end < n_points")
    # General and forecasting parameters
    if min(args.n_seeds, args.window, args.horizon) <= 0:
        parser.error("n_seeds, window and horizon must be positive")
    # Dataset generation parameters
    if args.h <= 0 or args.stride <= 0:
        parser.error("h and stride must be positive")
    # Ensure enough samples for forecasting
    if args.horizon > min(
        args.val_end - args.train_end,
        args.n_points - args.val_end,
    ):
        parser.error("horizon must fit inside both validation and test segments")
    # Reservoir parameters
    if args.n_qubits <= 0 or args.n_vnodes <= 0 or args.reservoir_t <= 0:
        parser.error("n_qubits, n_vnodes and reservoir_t must be positive")
    if args.washout_steps < 0:
        parser.error("washout_steps must be non-negative")
    if args.train_end < args.washout_steps + args.window + args.horizon:
        parser.error(
            "train_end must cover washout, window and horizon"
        )
    # Dataset-specific parameters
    if args.dataset == "lorenz":
        if args.sigma <= 0 or args.beta <= 0:
            parser.error("sigma and beta must be positive")
    elif args.dataset == "mackey-glass":
        if args.delay <= 0 or args.delay / args.h < 1:
            parser.error("delay must be positive, with delay / h >= 1")
        if min(args.beta, args.gamma, args.power) <= 0:
            parser.error("beta, gamma and power must be positive")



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


def initialize_qreservoir(
    args: argparse.Namespace,
    *,
    seed: int,
    ridge: float,
) -> QuantumReservoir:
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
        n_qubits=args.n_qubits,
        t=args.reservoir_t,
        n_vnodes=args.n_vnodes,
        window_size=args.window,
        horizon=args.horizon,
        observables=args.observables,
        hamiltonian=hamiltonian,
        inject_mode=args.inject_mode,
        readout=readout,
        washout_mode="discard",
        washout_steps=args.washout_steps,
        normalize_data=not args.scale,
        seed=seed,
    )


def dataset_metadata(args: argparse.Namespace) -> dict[str, object]:
    common = {
        "dataset": args.dataset.replace("-", "_"),
        "n_points": args.n_points,
        "train_end": args.train_end,
        "val_end": args.val_end,
        "h": args.h,
    }
    if args.dataset == "lorenz":
        return {
            **common,
            "sigma": args.sigma,
            "rho": args.rho,
            "beta": args.beta,
            "stride": args.stride,
        }
    return {
        **common,
        "delay": args.delay,
        "coupling": args.coupling,
        "beta": args.beta,
        "gamma": args.gamma,
        "power": args.power,
        "stride": args.stride,
    }


def append_results(path: Path, results: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    if not write_header:
        existing_columns = pd.read_csv(path, nrows=0).columns.tolist()
        if existing_columns != list(results):
            raise ValueError(
                f"CSV columns in {path} do not match the results schema; "
                "update the existing CSV before appending results"
            )
    pd.DataFrame([results]).to_csv(path, mode="a", header=write_header, index=False)


def run_experiment(args: argparse.Namespace) -> dict[str, object]:
    dataset, _ = generate_dataset(args)
    input_data = dataset[:, : args.in_channels]
    if args.repeat_first_channel:
        input_data = np.repeat(dataset[:, :1], args.in_channels, axis=1)
    target_data = dataset[:, : args.out_channels]
    n_channels = target_data.shape[1]

    validation_origins = range(args.train_end - 1, args.val_end - args.horizon)
    error_shape = (
        len(RIDGE_VALUES),
        args.n_seeds,
        len(validation_origins),
        args.horizon,
        n_channels,
    )
    mae_ridge_all = np.empty(error_shape)
    mse_ridge_all = np.empty(error_shape)

    print("Starting training and validation:")
    for ridge_index, ridge in enumerate(RIDGE_VALUES):
        print(f"Ridge {ridge_index + 1}/{len(RIDGE_VALUES)}: ridge={ridge}")
        for seed_index, seed in enumerate(range(args.n_seeds)):
            reset_seeds(seed)
            qreservoir = initialize_qreservoir(args, seed=seed, ridge=ridge)
            qreservoir.fit(
                input_data[: args.train_end],
                target_data=target_data[: args.train_end],
            )
            for origin_index, origin in enumerate(validation_origins):
                if origin > args.train_end - 1:
                    qreservoir.update_state(input_data[origin : origin + 1])
                prediction = np.asarray(qreservoir.forecast())
                truth = target_data[origin + 1 : origin + 1 + args.horizon]
                error = prediction - truth
                mae_ridge_all[ridge_index, seed_index, origin_index] = np.abs(error)
                mse_ridge_all[ridge_index, seed_index, origin_index] = error**2

    ridge_result = select_best_ridge(
        ridge_values=RIDGE_VALUES,
        mae_ridge_all=mae_ridge_all,
        mse_ridge_all=mse_ridge_all,
    )
    best_ridge = ridge_result["best_ridge"]

    test_origins = range(args.val_end - 1, len(input_data) - args.horizon)
    test_predictions = np.empty(
        (args.n_seeds, len(test_origins), args.horizon, n_channels)
    )
    truth = np.array(
        [
            target_data[origin + 1 : origin + 1 + args.horizon]
            for origin in test_origins
        ]
    )

    print("Starting testing with the best ridge value:")
    for seed_index, seed in enumerate(range(args.n_seeds)):
        print(f"Seed {seed_index + 1}/{args.n_seeds}")
        reset_seeds(seed)
        qreservoir = initialize_qreservoir(args, seed=seed, ridge=best_ridge)
        qreservoir.fit(
            input_data[: args.val_end],
            target_data=target_data[: args.val_end],
        )
        for origin_index, origin in enumerate(test_origins):
            if origin > args.val_end - 1:
                qreservoir.update_state(input_data[origin : origin + 1])
            test_predictions[seed_index, origin_index] = qreservoir.forecast()

    mae_per_seed = np.array(
        [
            compute_forecast_metrics(seed_predictions, truth)["test_mae"]
            for seed_predictions in test_predictions
        ]
    )
    print("MAE per seed:", mae_per_seed)
    print(f"Mean MAE: {mae_per_seed.mean():.6f}")
    print(f"Std MAE: {mae_per_seed.std():.6f}")

    results = {
        "n_seeds": args.n_seeds,
        "window": args.window,
        "horizon": args.horizon,
        **dataset_metadata(args),
        "in_channels": args.in_channels,
        "repeat_first_channel": args.repeat_first_channel,
        "out_channels": args.out_channels,
        "n_qubits": args.n_qubits,
        "t": args.reservoir_t,
        "n_vnodes": args.n_vnodes,
        "observables": args.observables,
        "inject_mode": args.inject_mode,
        "best_ridge": best_ridge,
        "mean_mae": mae_per_seed.mean(),
        "std_mae": mae_per_seed.std(),
        "mae_per_seed": json.dumps(mae_per_seed.tolist()),
    }
    results_csv = args.output_path
    if not results_csv.is_absolute():
        results_csv = PROJECT_ROOT / results_csv
    append_results(results_csv, results)
    print(f"Results saved to: {results_csv}")
    return results


def main(argv: list[str] | None = None) -> None:
    run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()
