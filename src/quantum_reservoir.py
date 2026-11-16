"""Quantum reservoir computing for multivariate time-series forecasting."""

import numpy as np
from scipy.linalg import expm
from dataclasses import dataclass
from itertools import product
from typing import Literal


# Single-qubit Pauli matrices.
_I2 = np.eye(2, dtype=complex)
_X = np.array(
    [[0, 1], 
     [1, 0]], dtype=complex)
_Y = np.array(
    [[0, -1j],
     [1j, 0]], dtype=complex)
_Z = np.array(
    [[1, 0], 
     [0, -1]], dtype=complex)

# Quantum states for one qubit
_ket0 = np.array([1.0, 0.0], dtype=complex)
_ket1 = np.array([0.0, 1.0], dtype=complex)

# |+> = (|0> + |1>) / sqrt(2)
_ket_plus = (_ket0 + _ket1) / np.sqrt(2)
# |-> = (|0> - |1>) / sqrt(2)
_ket_minus = (_ket0 - _ket1) / np.sqrt(2)

@dataclass(frozen=True)
class ReadoutConfig:
    """
    Configuration of the linear readout training method.

    Parameters
    ----------
    method:
        Method used to compute the readout weights.
        Options are "pinv" and "ridge".

    ridge:
        Ridge regularization coefficient used when method="ridge".
        It must be non-negative.

    """
    method: Literal["pinv", "ridge"] = "pinv"
    ridge: float | None = None

    def __post_init__(self) -> None:
        if self.method not in ("pinv", "ridge"):
            raise ValueError("method must be either 'pinv' or 'ridge'")

        # Readout parameters
        if self.method == "ridge":
            if self.ridge is None:
                raise ValueError(
                    "ridge must be specified when method='ridge'"
                )

            if self.ridge < 0:
                raise ValueError("ridge must be non-negative")

@dataclass(frozen=True)
class HamiltonianConfig:
    """
    Configuration of the quantum reservoir Hamiltonian.

    Parameters
    ----------
    J_mode:
        Strategy used to generate the coupling coefficients.
        Options are "const", "uniform", "normal" and "coupling".

    J_value:
        Constant coupling value used when J_mode="const".

    J_min, J_max:
        Lower and upper bounds used when J_mode="uniform".

    J_mean, J_var:
        Mean and variance used when J_mode="normal".

    J_k:
        Scaling exponent used when J_mode="coupling".

    h_mode:
        Strategy used to generate the local field coefficients.
        Options are "const", "uniform", and "normal".

    h_value:
        Constant field value used when h_mode="const".

    h_min, h_max:
        Lower and upper bounds used when h_mode="uniform".

    h_mean, h_var:
        Mean and variance used when h_mode="normal".

    initial_state:
        Initial reservoir state. "plus" uses the pure product state
        |+>^N and "mixed" uses the maximally mixed state I / 2^N.
    """
    J_mode: Literal["const", "uniform", "normal", "coupling"] = "const"
    J_value: float = 0.5
    J_min: float | None = None
    J_max: float | None = None
    J_mean: float | None = None
    J_var: float | None = None
    J_k: float | None = None

    h_mode: Literal["const", "uniform", "normal"] = "uniform"
    h_value: float | None = None
    h_min: float | None = 0.1
    h_max: float | None = 1
    h_mean: float | None = None
    h_var: float | None = None
    initial_state: Literal["plus", "mixed"] = "plus"

    def __post_init__(self) -> None:
        if self.J_mode not in (
            "const",
            "uniform",
            "normal",
            "coupling",
        ):
            raise ValueError(
                "J_mode must be 'const', 'uniform', 'normal', or 'coupling'"
            )

        if self.h_mode not in ("const", "uniform", "normal"):
            raise ValueError(
                "h_mode must be 'const', 'uniform', or 'normal'"
            )

        if self.initial_state not in ("plus", "mixed"):
            raise ValueError(
                "initial_state must be either 'plus' or 'mixed'"
            )

        # Coupling configuration
        if self.J_mode == "const":
            if self.J_value is None:
                raise ValueError(
                    "J_value must be specified when method='const'"
                )

        elif self.J_mode == "uniform":
            if self.J_min is None or self.J_max is None:
                raise ValueError(
                    "J_min and J_max must be specified when method='uniform'"
                )

            if self.J_min > self.J_max:
                raise ValueError(
                    "J_min must be lower than or equal to J_max"
                )

        elif self.J_mode == "normal":
            if self.J_mean is None or self.J_var is None:
                raise ValueError(
                    "J_mean and J_var must be specified when method='normal'"
                )

            if self.J_var < 0:
                raise ValueError("J_var must be non-negative")

        elif self.J_mode == "coupling":
            if self.J_k is None:
                raise ValueError(
                    "J_k must be specified when method='coupling'"
                )

            if self.J_k < 0:
                raise ValueError("J_k must be non-negative")

        # Local-field configuration
        if self.h_mode == "const":
            if self.h_value is None:
                raise ValueError(
                    "h_value must be specified when method='const'"
                )

        elif self.h_mode == "uniform":
            if self.h_min is None or self.h_max is None:
                raise ValueError(
                    "h_min and h_max must be specified when method='uniform'"
                )

            if self.h_min > self.h_max:
                raise ValueError(
                    "h_min must be lower than or equal to h_max"
                )

        elif self.h_mode == "normal":
            if self.h_mean is None or self.h_var is None:
                raise ValueError(
                    "h_mean and h_var must be specified when method='normal'"
                )

            if self.h_var < 0:
                raise ValueError("h_var must be non-negative")

def _local_operator(
    operator: np.ndarray,
    site: int,
    n_qubits: int
) -> np.ndarray:
    """
    Embed a single-qubit operator on `site` into the n-qubit Hilbert space.
    """
    # Tensor-product embedding
    mats = [operator if k == site else _I2 for k in range(n_qubits)]
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out

def _expect(
    rho: np.ndarray,
    observables: np.ndarray,
) -> np.ndarray:
    """
    Compute the expectation values of the observables for a density matrix.
    """
    # Batched observable expectations
    return np.einsum(
        "kij,ji->k",
        observables,
        rho,
        optimize=True,
    ).real

def _partial_trace(
    rho: np.ndarray,
    n_qubits: int,
    n_trace: int,
) -> np.ndarray:
    """
    Compute the partial trace over the first n_trace qubits.
    """
    # Subsystem dimensions
    dim_trace = 2**n_trace
    dim_keep = 2**(n_qubits - n_trace)

    rho = rho.reshape(
        dim_trace,
        dim_keep,
        dim_trace,
        dim_keep,
    )

    # Trace over the selected subsystem
    rho_reduced = np.trace(
        rho,
        axis1=0,
        axis2=2,
    )

    return rho_reduced

def _ridge_solve(
    X: np.ndarray,
    y: np.ndarray,
    ridge: float
) -> np.ndarray:
    """
    Ridge regression W = (X^T X + ridge I)^-1 X^T y.
    """
    # Regularized normal equations
    penalty = np.eye(X.shape[1], dtype=X.dtype)
    G = X.T @ X + ridge * penalty
    return np.linalg.solve(G, X.T @ y)

def _validate_data(
    data: np.ndarray,
    expected_channels: int | None = None,
    require_variation: bool = False,
) -> np.ndarray:
    """
    Convert input data to a validated two-dimensional float array.
    """
    data = np.asarray(data, dtype=float)

    if data.ndim == 1:
        if expected_channels not in (None, 1):
            data = data.reshape(1, -1)
        else:
            data = data.reshape(-1, 1)
    elif data.ndim != 2:
        raise ValueError("data must have one or two dimensions")

    if data.shape[0] == 0:
        raise ValueError("data cannot be empty")

    if data.shape[1] == 0:
        raise ValueError("data must contain at least one channel")

    if not np.all(np.isfinite(data)):
        raise ValueError("data must contain only finite values")

    if (
        expected_channels is not None
        and data.shape[1] != expected_channels
    ):
        raise ValueError(
            "data must have the same number of channels used during fit"
        )

    if require_variation and np.any(np.ptp(data, axis=0) == 0.0):
        raise ValueError("each input channel must vary within the data")

    return data


class QuantumReservoir():
    """
    Quantum reservoir computer for multi-step time-series forecasting.

    Method `fit` receives only the data used to train the model. It normalizes
    each channel to `[0, 1]`, generates the reservoir features, creates the
    supervised feature windows, and fits the configured linear readout.
    Training data can have shape `(n_samples,)` for a univariate series or
    `(n_samples, n_channels)` for a multivariate series. The number of input
    qubits used by the chosen encoding must be smaller than the number of
    reservoir qubits.

    Amplitude encoding uses one input qubit per normalized channel. Phase
    encoding groups up to two channels per input qubit, while Bloch encoding
    groups up to three. These first input qubits are reset at every step.
    The complete system then evolves
    under the configured Ising Hamiltonian, and measurements at the virtual
    nodes form the reservoir features.

    After preparing features, `update_state` advances the reservoir using only
    newly observed samples. The normalization bounds remain fixed, as do any
    readout weights that have already been fitted. Inputs outside the encoding
    range are clipped to `[0, 1]` before encoding. This supports both
    incremental feature extraction and causal rolling forecasts without
    retraining on test targets.

    Method `prepare_features` can be used without fitting the readout when the
    reservoir is only required as a feature extractor. Calling `fit_readout`
    afterwards fits or refits the readout from all currently stored features
    and normalized observations. With `observables="Z"`, the generated feature
    array has `n_qubits * n_vnodes` columns. With `observables="full"`, it has
    `3 * n_qubits * n_vnodes` columns and measures X, Y, and Z on every qubit.
    With `observables="local_zz"`, it also measures ZZ on every distinct qubit
    pair, giving
    `(3 * n_qubits + n_qubits * (n_qubits - 1) // 2) * n_vnodes` columns.
    With `observables="local_pairs"`, it also measures all nine Pauli products
    on every distinct qubit pair, giving
    `(3 * n_qubits + 9 * n_qubits * (n_qubits - 1) // 2) * n_vnodes` columns.
    With `observables="complete"`, it measures every non-identity Pauli string,
    including correlations of all orders, giving
    `(4**n_qubits - 1) * n_vnodes` columns.
    Its first `washout_steps` rows are omitted in `discard` mode, while
    `train_pass` retains one row per input sample after an unmeasured warm-up
    pass over the training series.

    Typical use
    -----------
    `model.fit(train_data)`
    `prediction = model.forecast()`
    `model.update_state(new_observations)`
    `next_prediction = model.forecast()`
    """

    def __init__(
        self,
        n_qubits: int = 6,
        t: float = 0.3,
        n_vnodes: int = 2,
        window_size: int = 4,
        horizon: int = 25,
        observables: Literal["Z", "full", "local_zz", "local_pairs", "complete"] = "Z",
        inject_mode: Literal["amplitude", "phase", "bloch"] = "amplitude",
        hamiltonian: HamiltonianConfig | None = None,
        readout: ReadoutConfig | None = None,
        washout_mode: Literal["discard", "train_pass"] = "discard",
        washout_steps: int = 100,
        normalize_data: bool = True,
        seed: int = 42,
    ) -> None:
        """
        n_qubits     : number of reservoir qubits.
        t            : total evolution time per input step under H.
        n_vnodes     : number of measurements per input step.
        window_size  : number of consecutive feature vectors supplied to the
                       linear readout.
        horizon      : number of future time steps predicted by the readout.
        observables  : "Z" measures Z on every qubit; "full" measures X, Y,
                       and Z on every qubit. For each virtual node, full-mode
                       features are ordered as X, Y, Z for qubit 0, followed
                       by X, Y, Z for each remaining qubit.
                       "local_zz" appends ZZ for each pair (i, j), with
                       i < j, ordered by increasing i, then increasing j.
                       "local_pairs" appends XX, XY, XZ, YX, YY, YZ, ZX,
                       ZY, ZZ for each pair (i, j), with i < j. Pairs are
                       ordered by increasing i, then increasing j.
                       "complete" measures all Pauli strings except the
                       global identity, ordered lexicographically using
                       I, X, Y, Z, with qubit 0 as the leftmost factor.
        inject_mode  : "amplitude" uses one channel per input qubit;
                       "phase" uses up to two, preparing
                       sqrt(1-u1)|+> + exp(-1j*u2)*sqrt(u1)|->.
                       The phase u2 is in radians, without extra scaling;
                       a missing final phase is padded with zero.
                       "bloch" uses up to three, padding missing channels
                       with neutral Bloch coordinates (0.5).
        hamiltonian  : Hamiltonian configuration, including the generation
                       method and parameters for the coupling matrix J and
                       local fields h.
        readout      : configuration of the linear readout training method.
        washout_mode : "discard" discards the first washout_steps;
                       "train_pass" evolves through the complete training
                       series once and then replays it to collect features.
        washout_steps: number of initial steps discarded when
                       washout_mode="discard". It is ignored when
                       washout_mode="train_pass".
        seed         : RNG seed for fixed random couplings and local fields.
        """
        # Parameter validation
        if observables not in ("Z", "full", "local_zz", "local_pairs", "complete"):
            raise ValueError(
                "observables must be 'Z', 'full', 'local_zz', "
                "'local_pairs', or 'complete'"
            )

        if inject_mode not in ("amplitude", "phase", "bloch"):
            raise ValueError(
                "inject_mode must be 'amplitude', 'phase', or 'bloch'"
            )

        if washout_mode not in ("discard", "train_pass"):
            raise ValueError("washout_mode must be either 'discard' or 'train_pass'")

        if washout_mode == "discard" and washout_steps < 0:
            raise ValueError("washout_steps must be non-negative")

        # Default configurations
        if hamiltonian is None:
            hamiltonian = HamiltonianConfig()

        if readout is None:
            readout = ReadoutConfig()

        # Public configuration
        self.n_qubits = n_qubits
        self.t = t
        self.n_vnodes = n_vnodes
        self.window_size = window_size
        self.horizon = horizon
        self.observables = observables
        self.inject_mode = inject_mode
        self.hamiltonian = hamiltonian
        self.readout = readout
        self.washout_mode = washout_mode
        self.washout_steps = washout_steps
        self.seed = seed
        self.normalize_data = normalize_data

        # Cached model state
        self._n_channels: int | None = None
        self._n_input_qubits: int | None = None
        self._output_channels: int | None = None
        self._readout_returns_unit_targets: bool = True
        self._feature_input: np.ndarray | None = None
        self._rho: np.ndarray | None = None
        self._W: np.ndarray | None = None
        self.reservoir_features: np.ndarray | None = None

        # Fixed quantum operators
        self._build()


    @property
    def _feature_offset(self) -> int:
        """
        Original data index represented by reservoir_features[0].
        """
        # Discarded prefix
        if self.washout_mode == "discard":
            return self.washout_steps

        return 0

    def _to_unit(self, x: np.ndarray) -> np.ndarray:
        """
        Min-max scaling.
        """
        # Forward scaling
        return (x - self._u_min) / (self._u_max - self._u_min)

    def _from_unit(self, u: np.ndarray) -> np.ndarray:
        """
        Inverse min-max scaling.
        """
        # Inverse scaling
        return u * (self._u_max - self._u_min) + self._u_min

    def _build(self) -> None:
        """
        Build the Hamiltonian, evolution operator, and observables.
        """
        rng = np.random.default_rng(self.seed)

        n = self.n_qubits
        dim = 2**n
        cfg = self.hamiltonian

        self._dim = dim

        # Local operators
        X_ops = np.stack([
            _local_operator(_X, i, n)
            for i in range(n)
        ])

        Z_ops = np.stack([
            _local_operator(_Z, i, n)
            for i in range(n)
        ])

        # Qubit pairs
        pairs = [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
        ]

        # Coupling coefficients
        n_pairs = len(pairs)

        if cfg.J_mode == "const":
            couplings = np.full(
                n_pairs,
                float(cfg.J_value),
            )

        elif cfg.J_mode == "uniform":
            couplings = rng.uniform(
                float(cfg.J_min),
                float(cfg.J_max),
                size=n_pairs,
            )

        elif cfg.J_mode == "normal":
            couplings = rng.normal(
                float(cfg.J_mean),
                np.sqrt(float(cfg.J_var)),
                size=n_pairs,
            )
            
        elif cfg.J_mode == "coupling":
            k = float(cfg.J_k)

            total = 0.0

            for i in range(1, n + 1):
                for j in range(1, n + 1):
                    total += (i + j) ** k

            c_k = (2.0 / n**2) * total

            couplings = np.asarray([
                ((i + 1) + (j + 1)) ** k / c_k
                for i, j in pairs
            ])

        # Local fields
        if cfg.h_mode == "const":
            local_fields = np.full(
                n,
                float(cfg.h_value),
            )

        elif cfg.h_mode == "uniform":
            local_fields = rng.uniform(
                float(cfg.h_min),
                float(cfg.h_max),
                size=n,
            )

        elif cfg.h_mode == "normal":
            local_fields = rng.normal(
                float(cfg.h_mean),
                np.sqrt(float(cfg.h_var)),
                size=n,
            )

        # Hamiltonian
        H = np.zeros((dim, dim), dtype=complex)

        for (i, j), J_ij in zip(pairs, couplings):
            H += J_ij * (X_ops[i] @ X_ops[j])

        for h_i, Z_i in zip(local_fields, Z_ops):
            H += h_i * Z_i


        # Evolution operator
        virtual_dt = self.t / self.n_vnodes
        self._U = expm(-1j * H * virtual_dt)
        self._U_dag = self._U.conj().T

        # Measurement operators
        if self.observables == "Z":
            self._observables = Z_ops
        elif self.observables == "complete":
            paulis = (_I2, _X, _Y, _Z)
            operators = []

            for indices in product(range(4), repeat=n):
                # The global identity contributes only a constant feature.
                if not any(indices):
                    continue

                operator = paulis[indices[0]]
                for index in indices[1:]:
                    operator = np.kron(operator, paulis[index])
                operators.append(operator)

            self._observables = np.stack(operators)
        else:
            Y_ops = np.stack([
                _local_operator(_Y, i, n)
                for i in range(n)
            ])

            operators = [
                operator
                for qubit_operators in zip(X_ops, Y_ops, Z_ops)
                for operator in qubit_operators
            ]

            if self.observables == "local_zz":
                operators.extend(
                    Z_ops[i] @ Z_ops[j]
                    for i, j in pairs
                )
            elif self.observables == "local_pairs":
                pauli_ops = (X_ops, Y_ops, Z_ops)
                operators.extend(
                    operator_i[i] @ operator_j[j]
                    for i, j in pairs
                    for operator_i in pauli_ops
                    for operator_j in pauli_ops
                )

            self._observables = np.stack(operators)
        
    def _inject(
        self,
        rho: np.ndarray,
        u: np.ndarray,
    ) -> np.ndarray:
        """
        Inject normalized input variables into the quantum reservoir.

        Supported encoding modes:
            - amplitude: 1 variable per qubit.
            - phase: 2 variables per qubit using amplitude and phase in
              the X basis, sqrt(1-u1)|+> + exp(-1j*u2)*sqrt(u1)|->.
              An unpaired final amplitude uses phase zero.
            - bloch: 3 variables per qubit using the Bloch vector.
        """
        u = np.asarray(u, dtype=float).ravel()

        if len(u) != self._n_channels:
            raise ValueError("Invalid number of input channels.")

        if np.any((u < 0) | (u > 1)):
            raise ValueError("Input values must be in [0, 1].")

        # Reduced reservoir state
        rho_rest = _partial_trace(
            rho,
            n_qubits=self.n_qubits,
            n_trace=self._n_input_qubits,
        )

        # Encoded input state
        rho_input = np.ones((1, 1), dtype=complex)

        if self.inject_mode == "amplitude":

            for u_i in u:
                psi = (
                    np.sqrt(1.0 - u_i) * _ket0
                    + np.sqrt(u_i) * _ket1
                )

                rho_qubit = np.outer(psi, psi.conj())
                rho_input = np.kron(rho_input, rho_qubit)

        elif self.inject_mode == "phase":

            # An odd number of channels leaves the final phase at zero.
            u = np.pad(
                u,
                (0, 2 * self._n_input_qubits - len(u)),
                constant_values=0.0,
            )

            for i in range(self._n_input_qubits):
                amplitude, phase = u[2*i:2*i+2]

                # Encode a pair in the Pauli-X eigenbasis.
                psi = (
                    np.sqrt(1.0 - amplitude) * _ket_plus
                    + np.exp(-1j * phase) * np.sqrt(amplitude) * _ket_minus
                )

                rho_qubit = np.outer(psi, psi.conj())
                rho_input = np.kron(rho_input, rho_qubit)


        elif self.inject_mode == "bloch":

            # Number of actual input features (before padding)
            n_features = len(u)

            # Pad with neutral Bloch coordinates if necessary
            u = np.pad(
                u,
                (0, 3 * self._n_input_qubits - n_features),
                constant_values=0.5,
            )

            for i in range(self._n_input_qubits):
                u_group = u[3*i:3*i+3]

                # Number of actual features in this group
                n_active = min(3, max(0, n_features - 3*i))

                # Bloch vector (scaled by actual number of features)
                rx, ry, rz = (2*u_group - 1) / np.sqrt(max(n_active, 1))

                # Single-qubit density matrix
                rho_qubit = 0.5 * np.array([
                    [1 + rz,     rx - 1j*ry],
                    [rx + 1j*ry, 1 - rz]
                ], dtype=complex)

                rho_input = np.kron(rho_input, rho_qubit)


        else:
            raise ValueError(f"Unknown injection mode: {self.inject_mode}")

        # Updated joint state
        return np.kron(rho_input, rho_rest)

    def _step(
        self,
        rho: np.ndarray,
        u: np.ndarray,
        collect: bool = True
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Performs a single time step of the reservoir dynamics,
        including input injection and evolution under the Hamiltonian.
        Returns the updated density matrix and the extracted features.
        """
        # Input injection
        rho = self._inject(rho, u)

        # Virtual-node evolution
        snapshots = []

        for _ in range(self.n_vnodes):
            rho = self._U @ rho @ self._U_dag
            if collect:
                snapshots.append(_expect(rho, self._observables))

        # Feature vector
        features = (
            np.concatenate(snapshots)
            if collect
            else None
        )

        return rho, features

    def _initial_rho(self) -> np.ndarray:
        """
        Return a fresh copy of the configured initial reservoir state.
        """
        # Pure product state
        if self.hamiltonian.initial_state == "plus":
            initial_ket = _ket_plus

            for _ in range(self.n_qubits - 1):
                initial_ket = np.kron(
                    initial_ket,
                    _ket_plus,
                )

            return np.outer(
                initial_ket,
                initial_ket.conj(),
            )

        # Maximally mixed state
        return np.eye(
            self._dim,
            dtype=complex,
        ) / self._dim

    def _evolve(
        self,
        rho: np.ndarray,
        u: np.ndarray,
        collect_from: int | None = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Evolve through normalized inputs and return features and final state.

        If collect_from is None, the complete sequence is processed without
        measuring features. Otherwise, measurements start at that zero-based
        input position.
        """
        feature_rows = []

        for t, u_t in enumerate(u):
            collect = (
                collect_from is not None
                and t >= collect_from
            )

            rho, features = self._step(
                rho,
                u_t,
                collect=collect,
            )

            if features is not None:
                feature_rows.append(features)

        feature_size = len(self._observables) * self.n_vnodes
        features = (
            np.stack(feature_rows)
            if feature_rows
            else np.empty((0, feature_size), dtype=float)
        )

        return features, rho

    def _create_sequences(
        self,
        window_data: np.ndarray,
        horizon_data: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Create supervised feature windows for the linear readout.
        """
        # Sliding feature and target windows
        X_train = []
        y_train = []

        offset = self._feature_offset
        first_window_end = offset + self.window_size - 1

        last_window_end = len(horizon_data) - self.horizon - 1

        for data_end in range(
            first_window_end,
            last_window_end + 1
        ):
            feature_end = data_end - offset

            X_window = window_data[
                feature_end - self.window_size + 1:
                feature_end + 1
            ]

            y_window = horizon_data[
                data_end + 1:
                data_end + self.horizon + 1
            ]

            X_train.append(X_window.reshape(-1))
            y_train.append(y_window.reshape(-1))

        return np.stack(X_train), np.stack(y_train)

    def prepare_features(
        self,
        data: np.ndarray,
    ) -> np.ndarray:
        """
        Build the reservoir features for the training data.

        The complete input array is treated as training data and is used to
        fit the normalization bounds. This method does not fit the linear
        readout. When normalization is disabled, values outside `[0, 1]` are
        clipped before encoding. Pass an already-sliced training
        array when working with a larger time series.

        Parameters
        ----------
        data : np.ndarray
            Univariate or multivariate training series.

        Returns
        -------
        np.ndarray
            Reservoir features after applying the configured washout.
        """
        # Training data
        data = _validate_data(
            data,
            require_variation=self.normalize_data,
        )
        n_channels = data.shape[1]
        channels_per_qubit = {"amplitude": 1, "phase": 2, "bloch": 3}[
            self.inject_mode
        ]
        n_input_qubits = (
            n_channels + channels_per_qubit - 1
        ) // channels_per_qubit

        if n_input_qubits >= self.n_qubits:
            raise ValueError(
                "The number of input qubits required by inject_mode cannot exceed "
                "or be equal to the number of reservoir qubits"
            )

        self._n_channels = n_channels
        self._n_input_qubits = n_input_qubits

        # Input transformation
        if self.normalize_data:
            self._u_min = data.min(axis=0)
            self._u_max = data.max(axis=0)
            u = self._to_unit(data)
        else:
            u = np.clip(
                data,
                0.0,
                1.0,
            )

        # Reuse prepared features
        if (
            self._feature_input is not None
            and self._rho is not None
            and self.reservoir_features is not None
            and np.array_equal(u, self._feature_input)
        ):
            return self.reservoir_features

        # Reservoir features
        if (
            self.washout_mode == "discard"
            and self._feature_input is not None
            and self._rho is not None
            and self.reservoir_features is not None
            and len(u) > len(self._feature_input)
            and np.array_equal(
                u[:len(self._feature_input)],
                self._feature_input,
            )
        ):
            feature_start = len(self._feature_input)
            collect_from = max(
                self._feature_offset - feature_start,
                0,
            )
            new_features, rho = self._evolve(
                self._rho,
                u[feature_start:],
                collect_from=collect_from,
            )
            features = np.vstack([
                self.reservoir_features,
                new_features,
            ])

        else:
            rho = self._initial_rho()

            if self.washout_mode == "train_pass":
                _, rho = self._evolve(
                    rho,
                    u,
                    collect_from=None,
                )
                features, rho = self._evolve(rho, u)
            else:
                features, rho = self._evolve(
                    rho,
                    u,
                    collect_from=self._feature_offset,
                )

        self._feature_input = u.copy()
        self._rho = rho
        self.reservoir_features = features

        # Invalidate the previous readout
        self._W = None

        return features


    def fit_readout(
        self,
        ridge: float | None = None,
        target_data: np.ndarray | None = None,
    ) -> None:
        """
        Fit the linear readout using the stored reservoir features.

        If target_data is provided, the reservoir features are kept from the
        input data already passed to prepare_features, but the readout learns
        to predict target_data directly.

        Parameters
        ----------
        ridge : float, optional
            Override the configured ridge coefficient for this fit. This is
            useful for selecting the coefficient without rebuilding the
            reservoir features. It is only valid for a ridge readout.
        target_data : np.ndarray, optional
            Target series predicted by the readout. When omitted, the readout
            predicts the reservoir input series, preserving the original
            behavior.
        """
        # Feature-state check
        if (
            self._feature_input is None
            or self.reservoir_features is None
        ):
            raise RuntimeError(
                "reservoir features must be prepared before fitting "
                "the readout"
            )

        if target_data is None:
            horizon_data = self._feature_input
            self._output_channels = self._n_channels
            self._readout_returns_unit_targets = True
        else:
            horizon_data = _validate_data(target_data)

            if len(horizon_data) != len(self._feature_input):
                raise ValueError(
                    "target_data must have the same number of observations "
                    "as the input data used to prepare reservoir features"
                )

            self._output_channels = horizon_data.shape[1]
            self._readout_returns_unit_targets = False

        min_samples = (
            self._feature_offset
            + self.window_size
            + self.horizon
        )

        if len(horizon_data) < min_samples:
            raise ValueError(
                f"data must contain at least {min_samples} observations "
                "to create one training sequence"
            )

        # Supervised sequences
        X_train, y_train = self._create_sequences(
            window_data=self.reservoir_features,
            horizon_data=horizon_data,
        )

        # Intercept term
        X_train = np.column_stack([
            np.ones(len(X_train)),
            X_train,
        ])

        # Linear readout
        if self.readout.method == "ridge":
            if ridge is None:
                ridge = self.readout.ridge
            else:
                ridge = float(ridge)

                if ridge < 0:
                    raise ValueError("ridge must be non-negative")

            self._W = _ridge_solve(
                X_train,
                y_train,
                ridge=ridge,
            )

        else:
            if ridge is not None:
                raise ValueError(
                    "ridge can only be overridden when method='ridge'"
                )

            self._W = np.linalg.pinv(X_train) @ y_train


    def fit(
        self,
        data: np.ndarray,
        target_data: np.ndarray | None = None,
    ) -> None:
        """
        Build reservoir features and fit the linear readout.
        """
        self.prepare_features(data)
        self.fit_readout(target_data=target_data)


    def update_state(
        self,
        new_data: np.ndarray,
    ) -> np.ndarray:
        """
        Advance a prepared reservoir with new observations.

        The normalization bounds learned by `prepare_features` are preserved, as
        are any fitted readout weights. Values outside the encoding range are
        clipped to `[0, 1]` before encoding. The method accepts
        either one observation or a block of consecutive observations and
        returns all reservoir features accumulated so far.
        """
        # Prepared feature-state check
        if (
            self._feature_input is None
            or self._rho is None
            or self.reservoir_features is None
        ):
            raise RuntimeError(
                "reservoir features must be prepared before updating its state"
            )

        # New observations
        new_data = _validate_data(
            new_data,
            expected_channels=self._n_channels,
        )

        # Normalize
        if self.normalize_data:
            u = self._to_unit(new_data)
        else:
            u = new_data

        # Saturate observations outside the encoding range
        u = np.clip(
            u,
            0.0,
            1.0,
        )

        # Continue from the current reservoir state
        collect_from = max(
            self._feature_offset - len(self._feature_input),
            0,
        )
        new_features, rho = self._evolve(
            self._rho,
            u,
            collect_from=collect_from,
        )

        self._feature_input = np.vstack([
            self._feature_input,
            u,
        ])
        self.reservoir_features = np.vstack([
            self.reservoir_features,
            new_features,
        ])
        self._rho = rho

        return self.reservoir_features


    def forecast(self) -> np.ndarray:
        """
        Predict the next `horizon` values after the current reservoir state.

        Output shape: `(horizon, n_channels)`.
        """
        # Fitted-state check
        if self._W is None or self.reservoir_features is None:
            raise RuntimeError(
                "the model must be fitted before forecasting"
            )

        # Final feature window
        feature_window = self.reservoir_features[
            -self.window_size:
        ]

        # Readout input
        x = np.concatenate([
            np.ones(1),
            feature_window.reshape(-1),
        ])

        if len(x) != self._W.shape[0]:
            raise RuntimeError(
                "forecast features are incompatible with readout weights"
            )

        if self._output_channels is None:
            raise RuntimeError("the readout output shape is not initialized")

        # Linear prediction
        prediction_unit = (x @ self._W).reshape(
            self.horizon,
            self._output_channels,
        )

        # Original data scale
        if self._readout_returns_unit_targets and self.normalize_data:
            prediction = self._from_unit(prediction_unit)
        else:
            prediction = prediction_unit

        return prediction
