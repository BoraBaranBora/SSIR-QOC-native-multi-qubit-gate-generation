"""Logical e + 14N(+1,0) + G + K2 projector.

Logical ordering:
    |A,B,C,D> = |0000>, ..., |1111>

A = NV electron
B = 14N logical qubit: |0> = mI=+1, |1> = mI=0
C = 13C(G)
D = 13C(K2)

The unused 14N mI=-1 level remains in the physical Hilbert space as leakage.
"""

from __future__ import annotations

import torch

from . import hamiltonian as nv


N14_LOGICAL_BLOCKS = (0, 1)  # physical ordering: +1, 0, -1


def logical_basis_indices(pc):
    n_c = int(pc["N_C"])

    if n_c != 2:
        raise ValueError(
            "e + 14N + G + K2 requires exactly two active carbons; "
            f"got N_C={n_c}."
        )

    nconf = 2 ** n_c
    dim_nuc = 3 * nconf
    indices = []

    for a in (0, 1):
        for b in (0, 1):
            n_block = N14_LOGICAL_BLOCKS[b]

            for c in (0, 1):
                for d in (0, 1):

                    # Physical carbon ordering:
                    # bit 0 = G, bit 1 = K2.
                    c_bits = c | (d << 1)

                    idx = (
                        a * dim_nuc
                        + n_block * nconf
                        + c_bits
                    )

                    indices.append(int(idx))

    return indices


def logical_projector(pc):
    indices = logical_basis_indices(pc)
    full_dim = 2 * int(pc["dim_nuc"])

    P = torch.zeros(
        (16, full_dim),
        dtype=nv.dtype,
        device=nv.device,
    )

    for row, idx in enumerate(indices):
        P[row, idx] = 1.0

    return P
