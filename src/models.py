import math
import torch
import torch.nn as nn
import pennylane as qml
from pennylane import numpy as np

# #####################
# Classical models
# #####################

class NN_Model(nn.Module):
    def __init__(
        self,
        window: int,
        horizon: int,
        dropout: float,
        in_channels: int = 3, 
        out_channels: int = 3,
        hidden_size_1: int = 60,
    ):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_channels * window, hidden_size_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size_1, out_channels * horizon),
        )


    def forward(self, x):
        x = x.flatten(start_dim=1)
        return self.mlp(x)


class LSTM_Model(nn.Module):
    def __init__(
        self,
        horizon: int,
        dropout: float,
        in_channels: int = 3, 
        out_channels: int = 3,
        hidden_size: int = 3,
        num_layers: int = 2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(
            hidden_size,
            horizon * out_channels
        )

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output_head(
            self.dropout(sequence[:, -1, :])
        )



class ClassicalSelfAttention(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.dk = embedding_dim 

        self.Wq = nn.Linear(embedding_dim, self.dk)
        self.Wk = nn.Linear(embedding_dim, self.dk)
        self.Wv = nn.Linear(embedding_dim, self.dk)

        self.out_projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        # x: (B, C, D)
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        # (B, C, D) @ (B, D, C) -> (B, C, C)
        attention_scores = Q @ K.transpose(1, 2) / math.sqrt(self.dk)

        # SoftMax in last dim (keys)
        attention_weights = torch.softmax(attention_scores, dim=-1)

        # (B, C, C) @ (B, C, D) -> (B, C, D)
        output = attention_weights @ V

        return self.out_projection(output)


class TransformerBlock(nn.Module):
    def __init__(self,
                embedding_dim: int,
                ff_dim: int,
                dropout: float,
                eps: float = 1e-5
        ):
        super().__init__()


        self.self_att = ClassicalSelfAttention(embedding_dim)

        # Linear layers
        self.linear1 = nn.Linear(embedding_dim, ff_dim)
        self.linear2 = nn.Linear(ff_dim, embedding_dim)

        # Trainable internal normalization layers
        self.norm1 = nn.LayerNorm(embedding_dim, eps=eps)
        self.norm2 = nn.LayerNorm(embedding_dim, eps=eps)

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attention_output = self.self_att(self.norm1(x))
        x = x + self.dropout(attention_output)

        # Feed-forward network
        y = self.linear1(self.norm2(x))
        y = self.relu(y)
        y = self.linear2(y)
        return x + self.dropout(y)


def _normalize_variate_windows(x, eps: float):
    """Normalize each variate over its input window and return its statistics."""
    mean = x.mean(dim=-1, keepdim=True).detach()
    centered = x - mean
    std = (centered.var(dim=-1, keepdim=True, unbiased=False) + eps).sqrt()
    return centered / std, mean, std


class iTransformer_Model(nn.Module):
    def __init__(
        self,
        window: int,
        horizon: int,
        dropout: float,
        in_channels: int = 3, 
        out_channels: int = 3,
        n_trfm_blocks: int = 2,
        embedding_dim: int = 9,
        ff_dim: int = 12,
        eps: float = 1e-5,
        joint_head: bool = False,
    ):
        super().__init__()

        self.eps = eps
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.horizon = horizon
        self.normalize_per_variate = in_channels == out_channels
        self.project_per_channel = self.normalize_per_variate and not joint_head
        self.token_embedding = nn.Linear(window, embedding_dim)

        self.trfm_blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, ff_dim, dropout, eps=eps)
            for _ in range(n_trfm_blocks)
        ])

        self.encoder_norm = nn.LayerNorm(embedding_dim, eps=eps)

        if self.project_per_channel:
            self.output_projection = nn.Linear(embedding_dim, horizon)
        else:
            # Joint readout from all variate tokens.
            self.output_head = nn.Linear(in_channels * embedding_dim, out_channels * horizon)

    def forward(self, x):
        if x.ndim != 3 or x.shape[2] != self.in_channels:
            raise ValueError(f"x must have shape (batch, window, {self.in_channels})")

        x = x.transpose(1, 2)
        if self.normalize_per_variate:
            x, mean, std = _normalize_variate_windows(x, self.eps)
        x = self.token_embedding(x)

        for block in self.trfm_blocks:
            x = block(x)

        x = self.encoder_norm(x)

        if self.project_per_channel:
            forecast = self.output_projection(x) * std + mean
            return forecast.transpose(1, 2).flatten(start_dim=1)

        forecast = self.output_head(x.flatten(start_dim=1))
        if self.normalize_per_variate:
            forecast = forecast.reshape(x.shape[0], self.horizon, self.out_channels)
            forecast = forecast * std.transpose(1, 2) + mean.transpose(1, 2)
            forecast = forecast.flatten(start_dim=1)
        return forecast


# #####################
# Quantum models
# #####################

def angle_encoding(
    nqubits: int, 
    inputs: list[float]
) -> None:
    """
    Encodes classical input data into a quantum circuit using angle encoding 
    by applying Ry rotations with angle pi * input[i]
    """
    # Encode each classical value into one qubit
    for i in range(nqubits):
        qml.RY(np.pi * inputs[..., i], wires=i)

def qnn_variational_layers(
    nqubits: int,
    theta: list[float],
    reps: int
) -> None:
    """Apply trainable RZ–RY–RZ rotations and a CNOT ring in each layer."""
    for rep in range(reps):
        offset = rep * 3 * nqubits
        for wire in range(nqubits):
            qml.RZ(theta[offset + wire], wires=wire)
            qml.RY(theta[offset + nqubits + wire], wires=wire)
            qml.RZ(theta[offset + 2 * nqubits + wire], wires=wire)
        for wire in range(nqubits):
            qml.CNOT(wires=[wire, (wire + 1) % nqubits])


class QNN_Model(nn.Module):
    def __init__(
            self,
            window: int,
            horizon: int,
            dropout: float,
            in_channels: int = 3,
            out_channels: int = 3,
            nreps: int = 24,
        ):
        super().__init__()

        if window < 2:
            raise ValueError("QNN_Model requires window >= 2")
        if min(horizon, in_channels, out_channels, nreps) < 1:
            raise ValueError(
                "horizon, in_channels, out_channels and nreps must be positive"
            )

        dev = qml.device("lightning.qubit", wires=window)

        def indep_chanel_vqc(inputs, theta):
            angle_encoding(window, inputs)
            qnn_variational_layers(window, theta, nreps)
            return qml.expval(qml.Z(0))

        indep_chanel_vqc_node = qml.QNode(
            func=indep_chanel_vqc,
            device=dev,
            interface="torch",
            diff_method="adjoint"
        )

        weights = {"theta": (3 * window * nreps,)}

        self.vqc_layers = nn.ModuleList([
            qml.qnn.TorchLayer(indep_chanel_vqc_node, weights)
            for _ in range(in_channels)
        ])

        input_size = in_channels
        output_size = out_channels * horizon
        hidden_size = 60

        self.mlp = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        # x shape: (batch, window_size, channels)
        if x.ndim != 3 or x.shape[2] != len(self.vqc_layers):
            raise ValueError(
                "x must have shape (batch, window, in_channels) with "
                f"in_channels={len(self.vqc_layers)}"
            )
        q_features = torch.stack([
            layer(x[:, :, channel])
            for channel, layer in enumerate(self.vqc_layers)
        ], dim=1)

        return self.mlp(q_features)


def qlstm_data_encoding(
    nqubits: int,
    inputs,
) -> None:
    """Encode one QLSTM input vector as proposed by Chen et al.

    Every qubit starts in an unbiased state and receives the two rotations
    ``RY(arctan(x))`` and ``RZ(arctan(x**2))`` from the QLSTM paper.
    ``inputs[..., i]`` also supports PennyLane's batched execution.
    """
    if nqubits < 1:
        raise ValueError("nqubits must be at least 1")

    for wire in range(nqubits):
        value = inputs[..., wire]
        qml.Hadamard(wires=wire)
        qml.RY(qml.math.arctan(value), wires=wire)
        qml.RZ(qml.math.arctan(value ** 2), wires=wire)



def qlstm_vqc(
    nqubits: int,
    inputs,
    weights,
    n_measurements: int,
):
    """Build one VQC block used by the six-circuit QLSTM cell.

    Args:
        nqubits: Number of encoded input values and circuit wires.
        inputs: Classical input with final dimension ``nqubits``.
        weights: Trainable tensor with shape ``(depth, nqubits, 3)``.
        n_measurements: Number of leading wires measured in the Pauli-Z basis.
    """
    if not 1 <= n_measurements <= nqubits:
        raise ValueError("n_measurements must be between 1 and nqubits")

    qlstm_data_encoding(nqubits=nqubits, inputs=inputs)
    for layer_weights in weights:
        qlstm_variational_layer(
            nqubits=nqubits,
            weights=layer_weights,
        )

    return [
        qml.expval(qml.PauliZ(wire))
        for wire in range(n_measurements)
    ]

def qlstm_variational_layer(
    nqubits: int,
    weights,
) -> None:
    """Apply one trainable QLSTM layer.

    The entangling block connects each qubit cyclically to qubits at distance
    one and two. It is followed by a general three-angle rotation on every
    qubit, matching the variational layer described in the paper.
    """
    for offset in (1, 2):
        for control in range(nqubits):
            target = (control + offset) % nqubits
            if target != control:
                qml.CNOT(wires=[control, target])

    for wire in range(nqubits):
        qml.Rot(*weights[wire], wires=wire)

class QLSTMVQC(nn.Module):
    """One trainable variational circuit from the QLSTM architecture."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        depth: int = 2,
    ):
        super().__init__()
        if input_size < 1 or output_size < 1:
            raise ValueError("input_size and output_size must be positive")
        if output_size > input_size:
            raise ValueError("output_size cannot exceed the number of circuit qubits")
        if depth < 1:
            raise ValueError("depth must be at least 1")

        self.input_size = input_size
        self.output_size = output_size
        self.depth = depth
        self.device = qml.device("lightning.qubit", wires=input_size)

        def circuit(inputs, weights):
            return qlstm_vqc(
                nqubits=input_size,
                inputs=inputs,
                weights=weights,
                n_measurements=output_size,
            )

        qnode = qml.QNode(
            circuit,
            self.device,
            interface="torch",
            diff_method="adjoint",
        )
        weight_shapes = {"weights": (depth, input_size, 3)}
        self.quantum_layer = qml.qnn.TorchLayer(
            qnode,
            weight_shapes,
            init_method=lambda tensor: nn.init.uniform_(tensor, -0.01, 0.01),
        )

    def forward(self, x):
        if x.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected a final input dimension of {self.input_size}, "
                f"but received {x.shape[-1]}"
            )
        return self.quantum_layer(x)


class QLSTMCell(nn.Module):
    """Six-VQC hybrid QLSTM cell from Chen, Yoo and Fang (2022)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        depth: int = 2,
    ):
        super().__init__()
        if input_size < 1 or hidden_size < 1:
            raise ValueError("input_size and hidden_size must be positive")

        self.input_size = input_size
        self.hidden_size = hidden_size
        gate_input_size = input_size + hidden_size
        vqc_options = {"depth": depth}

        self.forget_vqc = QLSTMVQC(
            gate_input_size, hidden_size, **vqc_options
        )
        self.input_vqc = QLSTMVQC(
            gate_input_size, hidden_size, **vqc_options
        )
        self.candidate_vqc = QLSTMVQC(
            gate_input_size, hidden_size, **vqc_options
        )
        self.output_gate_vqc = QLSTMVQC(
            gate_input_size, hidden_size, **vqc_options
        )
        self.hidden_vqc = QLSTMVQC(
            hidden_size, hidden_size, **vqc_options
        )
        self.output_vqc = QLSTMVQC(
            hidden_size, hidden_size, **vqc_options
        )

    def forward(
        self,
        x,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_previous, cell_previous = state
        combined = torch.cat((hidden_previous, x), dim=-1)

        forget_gate = torch.sigmoid(self.forget_vqc(combined))
        input_gate = torch.sigmoid(self.input_vqc(combined))
        cell_candidate = torch.tanh(self.candidate_vqc(combined))
        output_gate = torch.sigmoid(self.output_gate_vqc(combined))

        cell = forget_gate * cell_previous + input_gate * cell_candidate
        recurrent_output = output_gate * torch.tanh(cell)
        hidden = self.hidden_vqc(recurrent_output)
        output = self.output_vqc(recurrent_output)
        return output, hidden, cell



class QLSTM_Model(nn.Module):
    """QLSTM sequence forecaster with classical multi-horizon post-processing."""

    def __init__(
        self,
        horizon: int,
        dropout: float,
        in_channels: int = 3,
        out_channels: int = 3,
        hidden_size: int = 3,
        depth: int = 2,
    ):
        super().__init__()

        if horizon < 1 or out_channels < 1:
            raise ValueError("horizon and out_channels must be positive")

        self.hidden_size = hidden_size

        self.cell = QLSTMCell(
            input_size=in_channels,
            hidden_size=hidden_size,
            depth=depth,
        )

        self.dropout = nn.Dropout(dropout)

        self.output_head = nn.Linear(
            hidden_size,
            horizon * out_channels
        )

    def forward(
        self,
        x,
        initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        if x.ndim != 3:
            raise ValueError("x must have shape (batch, sequence, features)")

        batch_size = x.shape[0]

        if initial_state is None:
            hidden = x.new_zeros((batch_size, self.hidden_size))
            cell = x.new_zeros((batch_size, self.hidden_size))
        else:
            hidden, cell = initial_state

        quantum_output = None

        for time_step in range(x.shape[1]):
            quantum_output, hidden, cell = self.cell(
                x[:, time_step, :],
                (hidden, cell),
            )

        if quantum_output is None:
            raise ValueError("The input sequence must contain at least one time step")

        return self.output_head(self.dropout(quantum_output))




def QSANN_circuit(
    nqubits: int,
    angles: list[float],
    reps: int
) -> None:
    """
    Builds a variational quantum circuit.

    First applies Rx and Ry rotations to all qubits.

    The applies "reps" repetitions of a block consisting
    of circular entanglement with CNOT gates followed by a Ry.
    """
    expected_parameters = nqubits * (reps + 2)
    received_parameters = qml.math.shape(angles)[-1]

    if received_parameters != expected_parameters:
        raise ValueError(
            f"Expected {expected_parameters} parameters, "
            f"but received {received_parameters}."
        )
    
    for i in range(nqubits):
        qml.RX(angles[..., i], wires=i)
        qml.RY(angles[..., i+nqubits], wires=i)

    for rep in range(reps):
        # Entangling block
        for i in range(nqubits-1):
            qml.CNOT(wires=[i, i+1])
        
        # Circular connection between last and first qubit
        qml.CNOT(wires=[nqubits-1, 0])

        # Rotation
        for i in range(nqubits):
            base = 2 * nqubits + rep * nqubits
            qml.RY(angles[..., base+i], wires=i)

# We use the same variational circuit for the QSANN 
# embedding and Q,K and V projections.

def QSANN_embedding(nqubits, inputs, reps):
    QSANN_circuit(
        nqubits=nqubits,
        angles=inputs,
        reps=reps
    )

def QSANN_VQC(nqubits, theta, reps):
    QSANN_circuit(
        nqubits=nqubits,
        angles=theta,
        reps=reps
    )

class QuantumSelfAttentionLayer(nn.Module):
    def __init__(self,
                eps=1e-5,
                nqubits=3,
                enc_depth=1,
                variational_depth=3
        ):
        super().__init__()
        dev = qml.device("lightning.qubit", wires=nqubits)

        weigths = {"theta": (nqubits * (variational_depth + 2),)}

        def QSA_query_key(inputs, theta):
            for i in range(nqubits):
                qml.H(wires=i)
            QSANN_embedding(nqubits, inputs, enc_depth)
            QSANN_VQC(nqubits, theta, variational_depth)

            return qml.expval(qml.Z(0))

        def QSA_value(inputs, theta):
            for i in range(nqubits):
                qml.H(wires=i)
            QSANN_embedding(nqubits, inputs, enc_depth)
            QSANN_VQC(nqubits, theta, variational_depth)
            value = []
            for i in range(nqubits):
                value.append(qml.expval(qml.X(i)))
                value.append(qml.expval(qml.Y(i)))
                value.append(qml.expval(qml.Z(i)))
            # Returns 3n observables
            return value

        QSA_query_key_node = qml.QNode(
            QSA_query_key,
            device=dev,
            interface="torch",
            diff_method="adjoint"
        )

        QSA_value_node = qml.QNode(
            QSA_value,
            device=dev,
            interface="torch",
            diff_method="adjoint"
        )

        self.eps = eps

        self.q_layer = qml.qnn.TorchLayer(QSA_query_key_node, weigths)
        self.k_layer = qml.qnn.TorchLayer(QSA_query_key_node, weigths)
        self.v_layer = qml.qnn.TorchLayer(QSA_value_node, weigths)


    def forward(self, x):
        # x.shape = (batch, chanels, embedding_dim) 
        Q, K, V = [], [], []
        
        n_channels = x.shape[1]

        for c in range(n_channels):
            token = x [:, c, :]

            Q.append(self.q_layer(token)) # (B,)
            K.append(self.k_layer(token)) # (B,)
            V.append(self.v_layer(token)) # (B, 3 * nqubits)
        
        Q = torch.stack(Q, dim=1)  # (B, C)
        K = torch.stack(K, dim=1)  # (B, C)
        V = torch.stack(V, dim=1)  # (B, C, D)

        # Broadcasting: (B, C) → (B, C, 1) - (B, C) → (B, 1, C) = (B, C, C) 
        differences = torch.exp(-(Q.unsqueeze(2) - K.unsqueeze(1)) ** 2)

        attention_weights = differences / (
            differences.sum(dim=-1, keepdim=True) + self.eps
        )
        update = attention_weights @ V

        return update

class QuantumTransformerBlock(nn.Module):
    def __init__(self,
                embedding_dim,
                ff_dim,
                dropout,
                eps=1e-5
        ):
        super().__init__()

        self.eps = eps

        self.QSA_layer = QuantumSelfAttentionLayer()

        # Linear layers
        self.linear1 = nn.Linear(
            embedding_dim,
            ff_dim
        )
        self.linear2 = nn.Linear(
            ff_dim,
            embedding_dim
        )

        # Trainable internal normalization layers
        self.norm1 = nn.LayerNorm(
            embedding_dim,
            eps=eps
        )
        self.norm2 = nn.LayerNorm(
            embedding_dim,
            eps=eps
        )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attention_output = self.QSA_layer(self.norm1(x))
        x = x + self.dropout(attention_output)

        # Feed-forward network
        y = self.linear1(self.norm2(x))
        y = self.relu(y)
        y = self.linear2(y)
        return x + self.dropout(y)

class iQTransformer_Model(nn.Module):
    def __init__(
        self,
        window: int,
        horizon: int,
        dropout: float,
        in_channels: int = 3,
        out_channels: int = 3,
        n_trfm_blocks: int = 2,
        embedding_dim: int = 9,
        ff_dim: int = 12,
        eps: float = 1e-5,
    ):
        super().__init__()

        if min(window, horizon, in_channels, out_channels) < 1:
            raise ValueError(
                "window, horizon, in_channels and out_channels must be positive"
            )
        if in_channels != out_channels:
            raise ValueError(
                "iQTransformer_Model requires in_channels == out_channels"
            )

        self.eps = eps
        self.horizon = horizon
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.token_embedding = nn.Linear(
            window, 
            embedding_dim
        )

        self.trfm_blocks = nn.ModuleList([
            QuantumTransformerBlock(
                embedding_dim,
                ff_dim,
                dropout,
                eps=eps
            )
            for _ in range(n_trfm_blocks)
        ])

        self.encoder_norm = nn.LayerNorm(
            embedding_dim,
            eps=eps
        )

        self.output_projection = nn.Linear(
            embedding_dim, 
            horizon
        )

    def normalize(self, x):
        return _normalize_variate_windows(x, self.eps)

    def denormalize(self, x, mean, std):
        return x * std + mean
    

    def forward(self, x):
        # x.shape = (batch, window_size, chanels)
        if x.ndim != 3 or x.shape[2] != self.in_channels:
            raise ValueError(
                "x must have shape (batch, window, in_channels) with "
                f"in_channels={self.in_channels}"
            )

        x = x.transpose(1, 2) # (batch, chanels, window_size)

        x, mean, std = self.normalize(x)

        x = self.token_embedding(x) # (batch, chanels, embedding_dim) 

        for block in self.trfm_blocks:
            x = block(x)

        x = self.encoder_norm(x)

        x = self.output_projection(x) # (batch, chanels, horizon) 

        x = self.denormalize(x, mean, std)

        x = x.transpose(1, 2) # (batch, horizon, chanels) 

        return x.reshape(x.shape[0], self.horizon * self.out_channels)
