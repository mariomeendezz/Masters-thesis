import math
import torch
import torch.nn as nn
import pennylane as qml
from pennylane import numpy as np

# #####################
# Classical models
# #####################

class MLPModel(nn.Module):
    def __init__(
        self,
        input_size: int, 
        output_size: int,
        dropout: float
    ):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(32, output_size),
        )

        # self.mlp = nn.Sequential(
        #     nn.Linear(input_size, 32),
        #     nn.GELU(),
        #     nn.Dropout(0.1),
        #     nn.Linear(32, 16),
        #     nn.GELU(),
        #     nn.Dropout(0.1),
        #     nn.Linear(16, output_size)
        # )


    def forward(self, x):
        x = x.flatten(start_dim=1)
        return self.mlp(x)

class MLP_QRC_model(nn.Module):
    def __init__(
        self,
        channels: int = 3,
        window: int = 4,
        horizon: int = 1,
        feature_size: int = 8
    ):
        super().__init__()

        input_size = window * feature_size
        output_size = channels * horizon


        # self.mlp = nn.Sequential(
        #     nn.Linear(input_size, 2 * input_size),
        #     nn.ReLU(),
        #     nn.Linear(2 * input_size, 3 * input_size),
        #     nn.ReLU(),
        #     nn.Linear(3 * input_size, 2 * input_size),
        #     nn.ReLU(),
        #     nn.Linear(16, output_size)
        # )
        self.mlp = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(32, output_size)
        )


    def forward(self, x):
        x = x.flatten(start_dim=1)
        return self.mlp(x)



class ClassicalSelfAttention(nn.Module):
    def __init__(self,
                embedding_dim
        ):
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
                embedding_dim,
                ff_dim,
                dropout,
                eps=1e-5
        ):
        super().__init__()

        self.eps = eps

        self.self_att = ClassicalSelfAttention(embedding_dim)

        # Linear layers
        self.linear1 = nn.Linear(embedding_dim, ff_dim)
        self.linear2 = nn.Linear(ff_dim, embedding_dim)

        # Trainable internal normalization layers
        self.norm1 = nn.LayerNorm(embedding_dim, eps=eps)
        self.norm2 = nn.LayerNorm(embedding_dim, eps=eps)

        # Activation function 
        self.GELU = nn.GELU()

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Attention
        attention_output = self.self_att(x)

        #  Residual connection + LayerNorm
        x = self.norm1(x + self.dropout(attention_output))

        # Feed-forward network
        y = self.linear1(x)
        y = self.GELU(y)
        y = self.linear2(y)

        # Feed-forward residual + second LayerNorm
        x = self.norm2(x + self.dropout(y))

        return x

class iTransformer_Model(nn.Module):
    def __init__(
        self,
        window,
        horizon,
        input_channels,
        output_channels,
        n_trfm_blocks,
        embedding_dim,
        ff_dim,
        dropout,
        eps=1e-5,
    ):
        super().__init__()

        self.token_embedding = nn.Linear(window, embedding_dim)

        self.trfm_blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, ff_dim, dropout, eps=eps)
            for _ in range(n_trfm_blocks)
        ])

        self.encoder_norm = nn.LayerNorm(embedding_dim, eps=eps)

        self.output_head = nn.Linear(
            input_channels * embedding_dim,
            output_channels * horizon
        )

        self.horizon = horizon
        self.output_channels = output_channels

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.token_embedding(x)

        for block in self.trfm_blocks:
            x = block(x)

        x = self.encoder_norm(x)
        x = x.flatten(start_dim=1)
        x = self.output_head(x)

        return x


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

def VQC_strong(
    nqubits: int,
    theta: list[float],
    reps: int
) -> None:
    """
    Builds a variational quantum circuit.

    Each layer applies three parameterized rotations to every qubit:
    Rz -> Ry -> Rz.

    After the rotation block, a circular CNOT entangling layer is applied.
    """
    for rep in range(reps):
        # Rotation block
        for i in range(nqubits):
            base = rep * 3 * nqubits
            qml.RZ(theta[base + i], wires=i)
            qml.RY(theta[base + nqubits + i], wires=i)
            qml.RZ(theta[base + 2 * nqubits + i], wires=i)
        
        # Entangling block
        for i in range(nqubits-1):
            qml.CNOT(wires=[i, i+1])
        
        # Circular connection between last and first qubit
        qml.CNOT(wires=[nqubits-1, 0])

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