import torch
from . import hamiltonian as nv

def configure_logical_n_g_k2():
    """Physical register: 14N + G + K2 only; H is absent."""
    nv.configure_register(
        B0_T=0.45,
        gamma_MHz_T=[
            3.077,
            10.71,
            10.71,
        ],
        Azz_MHz=[
            -2.14,
            2.281,
            -1.011,
        ],
        A_perp_MHz=[
            0.0,
            0.240,
            0.014,
        ],
        Q_MHz=[
            -5.01,
            0.0,
            0.0,
        ],
        phi_rad=[
            0.0,
            0.0,
            0.0,
        ],
        active_carbons=[1, 2],
    )

def spectrum_center_detuning(n14_mI=None) -> float:
    """Center over both logical 14N manifolds and all G/K2 configurations."""
    pc = nv.get_precomp()

    n_c = int(pc["N_C"])
    if n_c != 2:
        raise ValueError(
            "Logical-14N four-qubit register requires N_C=2; "
            f"got {n_c}."
        )

    nconf = 2 ** n_c

    # Logical 14N blocks are +1 and 0, i.e. blocks 0 and 1.
    lambdas = torch.cat(
        (
            pc["Lambda_nuc"][0:nconf],
            pc["Lambda_nuc"][nconf:2*nconf],
        )
    )

    return float(
        torch.mean(
            lambdas - nv.Lambda_s
        ).real.item()
    )
