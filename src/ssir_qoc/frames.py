"""Common local diagonalizing frames for the eight physical targets."""
import numpy as np
from .metrics import evaluate_interaction_trajectory

from .models.nv.publication import GATES
H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)
R = np.kron(H, np.eye(8, dtype=np.complex128))

def to_analysis_frame(u, gate):
    if gate not in GATES:
        raise ValueError(f"Unsupported publication gate: {gate}")
    u = np.asarray(u, dtype=np.complex128)
    if u.shape[-2:] != (16,16):
        raise ValueError("Expected 16x16 logical propagators")
    return R @ u @ R if gate.startswith("X") else u

def evaluate_gate(trajectory, gate, **kwargs):
    return evaluate_interaction_trajectory(to_analysis_frame(trajectory, gate), target_support=GATES[gate], **kwargs)

def ideal_gate(gate, theta=np.pi/4):
    ops = {"I":np.eye(2), "Z":np.diag([1.,-1.]), "X":np.array([[0.,1.],[1.,0.]])}
    if gate not in GATES: raise ValueError(gate)
    p = np.array([[1.]])
    for c in gate: p = np.kron(p, ops[c])
    return np.cos(theta)*np.eye(16)+1j*np.sin(theta)*p
