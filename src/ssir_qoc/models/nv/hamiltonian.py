# Exact microwave-only secular RWA; full nuclear overlaps and exact bins.
# Historical approximate frequency helpers are retained for compatibility.

import math
import torch

# -----------------------------------------------------------------------------
# Global numerical conventions
# -----------------------------------------------------------------------------
dtype = torch.complex128
device = "cuda" if torch.cuda.is_available() else "cpu"
two_pi = 2.0 * math.pi

# The pulse arrays used by the original optimization are numerical microtesla.
# Keeping gamma_e in rad/(microsecond T) makes gamma_e * B[uT] numerically rad/s.
gamma_e_MHz_per_T = 28.024e3
gamma_e = torch.tensor(gamma_e_MHz_per_T * two_pi, dtype=torch.float64)
# Backwards-compatible unicode alias imported by existing utilities.
γ_e = gamma_e

# SI versions are used only for absolute electronic transition references.
gamma_e_rad_s_T = torch.tensor(28.024e9 * two_pi, dtype=torch.float64)
D_rad_s = torch.tensor(2.87e9 * two_pi, dtype=torch.float64)

Gauss_to_Tesla = 1.0e-4
B_0 = torch.tensor(4500.0 * Gauss_to_Tesla, dtype=torch.float64)

# index 0 = 14N, indices 1.. = 13C spins
# gamma_n in MHz/T; hyperfine and quadrupole parameters in MHz.
gamma_n = torch.tensor([3.077, 10.71, 10.71], dtype=torch.float64)
Azz_n = torch.tensor([-2.14, 2.281, -1.011], dtype=torch.float64)
A_ort_n = torch.tensor([0.0, 0.240, 0.014], dtype=torch.float64)
Q_n = torch.tensor([-5.01, 0.0, 0.0], dtype=torch.float64)
# Keep azimuths aligned with the nuclear-parameter indices.
phi_n = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)

# Backwards-compatible unicode aliases.
γ_n = gamma_n
ϕ_n = phi_n


def omega_n(i):
    """Nuclear splitting omega_i in the m_s=-1 manifold, in MHz.

    omega_i = sqrt[(Azz_i + gamma_i B0)^2 + A_perp_i^2].
    """
    term = Azz_n[i] + gamma_n[i] * B_0
    return torch.sqrt(term**2 + A_ort_n[i]**2)


def omega_na(i):
    """Bare/auxiliary nuclear splitting omega_a,i = gamma_i B0, in MHz."""
    return gamma_n[i] * B_0


def beta(i):
    """Difference frequency beta_i=(omega_i-omega_a,i)/2, in MHz.

    This quantity controls the nuclear-state-dependent electron-transition shift.
    It must not be used for the transverse frame-mismatch modulation.
    """
    return 0.5 * (omega_n(i) - omega_na(i))


def delta(i):
    """Mean frequency delta_i=(omega_i+omega_a,i)/2, in MHz.

    This is the delta_i of Appendix A and is the frequency entering the
    first-order transverse frame-mismatch term.
    """
    return 0.5 * (omega_n(i) + omega_na(i))


# Backwards-compatible unicode helper names.
ω_n = omega_n
ω_na = omega_na
β = beta
δ = delta


def theta(i):
    """Misalignment angle between nuclear axes in the two electron manifolds."""
    return torch.atan2(A_ort_n[i], Azz_n[i] + gamma_n[i] * B_0)


def epsilon(i):
    """Gauge phase associated with the nuclear-axis rotation."""
    th = theta(i)
    phi = phi_n[i]
    num = (1.0 - torch.cos(th)) * torch.tan(phi)
    den = 1.0 + torch.cos(th) * torch.tan(phi) ** 2
    return torch.atan2(num, den)


θ = theta
ϵ = epsilon


def Trafo3(theta_value, phi, epsilon_value):
    return torch.stack([
        torch.stack([
            0.5 * torch.exp(1j * epsilon_value) * (1 + torch.cos(theta_value)),
            1j * torch.exp(1j * (epsilon_value - phi)) * torch.sin(theta_value) / math.sqrt(2),
            0.5 * torch.exp(1j * (epsilon_value - 2 * phi)) * (-1 + torch.cos(theta_value)),
        ]),
        torch.stack([
            1j * torch.exp(1j * phi) * torch.sin(theta_value) / math.sqrt(2),
            torch.cos(theta_value),
            1j * torch.exp(-1j * phi) * torch.sin(theta_value) / math.sqrt(2),
        ]),
        torch.stack([
            0.5 * torch.exp(-1j * (epsilon_value - 2 * phi)) * (-1 + torch.cos(theta_value)),
            1j * torch.exp(-1j * (epsilon_value - phi)) * torch.sin(theta_value) / math.sqrt(2),
            0.5 * torch.exp(-1j * epsilon_value) * (1 + torch.cos(theta_value)),
        ]),
    ]).to(dtype)


def Trafo2(theta_value, phi, epsilon_value):
    return torch.stack([
        torch.stack([
            torch.exp(1j * epsilon_value / 2) * torch.cos(theta_value / 2),
            1j * torch.exp(0.5j * (epsilon_value - 2 * phi)) * torch.sin(theta_value / 2),
        ]),
        torch.stack([
            1j * torch.exp(-0.5j * (epsilon_value - 2 * phi)) * torch.sin(theta_value / 2),
            torch.exp(-1j * epsilon_value / 2) * torch.cos(theta_value / 2),
        ]),
    ]).to(dtype)


def spin_operators():
    qx = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    qy = torch.tensor([[0, -1j], [1j, 0]], dtype=dtype)
    qz = torch.tensor([[1, 0], [0, -1]], dtype=dtype)
    sx = 0.5 * qx
    sy = 0.5 * qy
    sz = 0.5 * qz
    I2 = torch.eye(2, dtype=dtype)
    I3 = torch.eye(3, dtype=dtype)
    sx3 = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=dtype) / math.sqrt(2)
    sy3 = torch.tensor([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=dtype) / math.sqrt(2)
    sz3 = torch.tensor([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=dtype)
    return dict(qx=qx, qy=qy, qz=qz, sx=sx, sy=sy, sz=sz,
                I2=I2, I3=I3, sx3=sx3, sy3=sy3, sz3=sz3)


ops = spin_operators()
qx, qy, qz = ops["qx"], ops["qy"], ops["qz"]
sx, sy, sz = ops["sx"], ops["sy"], ops["sz"]
I2, I3 = ops["I2"], ops["I3"]
sx3, sy3, sz3 = ops["sx3"], ops["sy3"], ops["sz3"]


def kronN(*args):
    out = args[0]
    for a in args[1:]:
        out = torch.einsum("ab,cd->acbd", out, a).reshape(
            out.size(0) * a.size(0), out.size(1) * a.size(1)
        )
    return out


def _kron_all(mats):
    out = mats[0]
    for m in mats[1:]:
        out = torch.einsum("ab,cd->acbd", out, m).reshape(
            out.size(0) * m.size(0), out.size(1) * m.size(1)
        )
    return out


def _embed_carbon_op(op_k, k, N_C, I2_car):
    mats = [op_k if j == k else I2_car for j in range(N_C)]
    return _kron_all(list(reversed(mats)))


# Electron projectors |0><0| and |-1><-1|.
e0 = torch.tensor([[1.0 + 0j, 0], [0, 0]], dtype=dtype)
e1 = torch.tensor([[0, 0], [0, 1.0 + 0j]], dtype=dtype)


def _refresh_static_quantities():
    """Refresh quantities that depend on B0 or the nuclear parameter arrays."""
    global gamma1, γ1, omega_a1, omega1, omega1_rad_s, omega_a1_rad_s
    global ωa1, ω1, Q1, Lambda_s, Λ_s

    gamma1 = gamma_n[0] * two_pi * 1e6
    γ1 = gamma1
    omega_a1 = omega_na(0)
    omega1 = omega_n(0)
    omega_a1_rad_s = omega_a1 * two_pi * 1e6
    omega1_rad_s = omega1 * two_pi * 1e6
    ωa1 = omega_a1_rad_s
    ω1 = omega1_rad_s
    Q1 = Q_n[0] * two_pi * 1e6

    # Absolute electronic reference, consistently in rad/s.
    Lambda_s = gamma_e_rad_s_T * B_0 - D_rad_s
    Λ_s = Lambda_s


_refresh_static_quantities()

# Amplitude scale retained for compatibility with the original pulse code.
factor = 1.0


def build_Lambda_nuc_vec_multi(c_indices=None, dev=device):
    """Build register-resolved electron transition frequencies in rad/s.

    The state-dependent shift uses gamma_i B0 - omega_i, i.e. the difference
    frequency.  This is distinct from delta_i used in the transverse term.
    """
    if c_indices is None:
        c_indices = list(range(1, int(len(gamma_n))))
    N_C = len(c_indices)
    if N_C < 1:
        raise ValueError("Need at least one carbon index.")

    two_pi_MHz = two_pi * 1e6
    Delta_N = -Azz_n[0]
    Delta_Ck = [gamma_n[ck] * B_0 - omega_n(ck) for ck in c_indices]

    Lambda_list = []
    for mI in (+1, 0, -1):
        for bits in range(2**N_C):
            s_sum = 0.0
            for k in range(N_C):
                s_k = +1.0 if ((bits >> k) & 1) == 0 else -1.0
                s_sum = s_sum + 0.5 * s_k * Delta_Ck[k]
            Delta_total_MHz = mI * Delta_N + s_sum
            Lambda_here = Lambda_s - Delta_total_MHz * two_pi_MHz
            Lambda_list.append(Lambda_here)

    return torch.stack(Lambda_list, dim=0).to(dtype=dtype, device=dev)


MODEL_ID = "nv_first_order_mean_corrected_n14_v1"


def build_exact_secular_blocks(c_indices, dev=device):
    """Nuclear eigenenergies (rad/s), overlap matrix; storage N, reversed carbons.

    Nuclear basis is unrotated for N in both electron manifolds. Carbon
    eigenstates are R_i|m_i>, with R_i a minimal rotation of the z axis
    to the conditional hyperfine field. Only MW driving is supported.
    """
    if float(A_ort_n[0]) != 0.0:
        raise ValueError("Exact MW model requires axial nitrogen hyperfine coupling")
    if any(float(Q_n[i]) != 0.0 for i in c_indices):
        raise ValueError("Exact MW model requires spin-1/2 carbons without quadrupole terms")
    if len(set(c_indices)) != len(c_indices):
        raise ValueError("Duplicate active carbon indices")
    # Energies in cyclic MHz before the conversion to angular rad/s.
    e0, e1 = [], []
    nconf = 2 ** len(c_indices)
    for mn in (1, 0, -1):
        q = float(Q_n[0]) * (mn**2 - 2/3)
        for bits in range(nconf):
            a = -float(gamma_n[0]*B_0)*mn + q
            b = -float(gamma_n[0]*B_0 + Azz_n[0])*mn + q
            for k, i in enumerate(c_indices):
                m = .5 if ((bits >> k) & 1) == 0 else -.5
                a -= float(gamma_n[i]*B_0)*m
                b -= float(omega_n(i))*m
            e0.append(a*two_pi*1e6)
            e1.append(b*two_pi*1e6)
    rotations = []
    for i in reversed(c_indices):
        th, ph = float(theta(i)), float(phi_n[i])
        axis = -math.sin(ph)*qx + math.cos(ph)*qy
        rotations.append(math.cos(th/2)*I2 - 1j*math.sin(th/2)*axis)
    R = _kron_all([I3, *rotations]).to(dtype=dtype, device=dev)
    E0 = torch.tensor(e0, dtype=torch.float64, device=dev)
    E1 = torch.tensor(e1, dtype=torch.float64, device=dev)
    return E0, E1, R


def build_multiC_precomp(c_indices=None, use_rot_comp_basis=True, dev=device):
    """Precompute the RWA blocks for the requested carbon subset."""
    if c_indices is None:
        c_indices = list(range(1, int(len(gamma_n))))
    N_C = len(c_indices)
    if N_C < 1:
        raise ValueError("Need at least one carbon index.")

    _dt = dtype
    I_e = torch.eye(2, dtype=_dt, device=dev)
    I_N = I3.to(dtype=_dt, device=dev)
    I2c = torch.eye(2, dtype=_dt, device=dev)
    I_Creg = torch.eye(2**N_C, dtype=_dt, device=dev)
    _sx = sx.to(dtype=_dt, device=dev)
    _sy = sy.to(dtype=_dt, device=dev)
    _sz = sz.to(dtype=_dt, device=dev)

    gammaC_vals, omega_aC_vals, omegaC_vals = [], [], []
    betaC_vals, deltaC_vals, ThetaC_vals, phiC_vals = [], [], [], []
    for ck in c_indices:
        gammaC_vals.append(gamma_n[ck] * two_pi * 1e6)
        omega_aC_vals.append(omega_na(ck) * two_pi * 1e6)
        omegaC_vals.append(omega_n(ck) * two_pi * 1e6)
        betaC_vals.append(beta(ck) * two_pi * 1e6)
        deltaC_vals.append(delta(ck) * two_pi * 1e6)
        ThetaC_vals.append(theta(ck))
        phiC_vals.append(phi_n[ck])

    def _stack_real(values):
        return torch.stack([
            torch.as_tensor(x, dtype=torch.float64, device=dev) for x in values
        ])

    gammaC = _stack_real(gammaC_vals)
    omega_aC = _stack_real(omega_aC_vals)
    omegaC = _stack_real(omegaC_vals)
    betaC = _stack_real(betaC_vals)
    deltaC = _stack_real(deltaC_vals)
    ThetaC = _stack_real(ThetaC_vals)
    phiC = _stack_real(phiC_vals)

    Xaux_list, Yaux_list = [], []
    Xcom_list, Ycom_list, Zcom_list = [], [], []
    for k, ck in enumerate(c_indices):
        sx_k = _embed_carbon_op(_sx, k, N_C, I2c)
        sy_k = _embed_carbon_op(_sy, k, N_C, I2c)
        Xaux_list.append(_kron_all([I_N, sx_k]))
        Yaux_list.append(_kron_all([I_N, sy_k]))

        if use_rot_comp_basis:
            B2k = Trafo2(ThetaC[k], phiC[k], epsilon(ck)).to(dtype=_dt, device=dev)
            sx_comp = B2k.conj().T @ _sx @ B2k
            sy_comp = B2k.conj().T @ _sy @ B2k
            sz_comp = B2k.conj().T @ _sz @ B2k
        else:
            sx_comp, sy_comp, sz_comp = _sx, _sy, _sz

        Xcom_list.append(_kron_all([I_N, _embed_carbon_op(sx_comp, k, N_C, I2c)]))
        Ycom_list.append(_kron_all([I_N, _embed_carbon_op(sy_comp, k, N_C, I2c)]))
        Zcom_list.append(_kron_all([I_N, _embed_carbon_op(sz_comp, k, N_C, I2c)]))

    Q1_Hz = Q1.to(device=dev)
    omega1_Hz = ω1.to(device=dev)
    omega_a1_Hz = ωa1.to(device=dev)

    def _keep_phase(Omega_val, t, omega_RF=None, cutoff=1e3):
        if omega_RF is None:
            return torch.exp(1j * Omega_val * t)
        dloc = Omega_val - omega_RF
        return (torch.exp(1j * dloc * t) if abs(float(dloc)) < cutoff
                else torch.zeros((), dtype=_dt, device=dev))

    def S14C_core(t, omega_RF=None, cutoff=1e3):
        vals = {
            (0, 1): -(-Q1_Hz + omega1_Hz),
            (1, 0): -(Q1_Hz - omega1_Hz),
            (1, 2): -(Q1_Hz + omega1_Hz),
            (2, 1): -(-Q1_Hz - omega1_Hz),
        }
        s = torch.zeros((3, 3), dtype=_dt, device=dev)
        for (i, j), value in vals.items():
            s[i, j] = _keep_phase(value, t, omega_RF, cutoff)
        return s / math.sqrt(2)

    def S14A_core(t, omega_RF=None, cutoff=1e3):
        vals = {
            (0, 1): -Q1_Hz + omega_a1_Hz,
            (1, 0): Q1_Hz - omega_a1_Hz,
            (1, 2): Q1_Hz + omega_a1_Hz,
            (2, 1): -Q1_Hz - omega_a1_Hz,
        }
        s = torch.zeros((3, 3), dtype=_dt, device=dev)
        for (i, j), value in vals.items():
            s[i, j] = _keep_phase(value, t, omega_RF, cutoff)
        return s / math.sqrt(2)

    E0, E1, R_exact = build_exact_secular_blocks(c_indices, dev=dev)
    Lambda_nuc = Lambda_s.to(device=dev, dtype=dtype) + (E0-E1).to(dtype)
    # Cross-check the independent diagonal spectrum helper as well.
    torch.testing.assert_close(Lambda_nuc, build_Lambda_nuc_vec_multi(c_indices=c_indices, dev=dev), rtol=0, atol=1e-4)
    dim_nuc = 3 * 2**N_C
    return dict(
        N_C=N_C,
        c_indices=list(c_indices),
        dim_nuc=dim_nuc,
        I_e=I_e,
        I_N=I_N,
        I_Creg=I_Creg,
        Xaux_list=Xaux_list,
        Yaux_list=Yaux_list,
        Xcom_list=Xcom_list,
        Ycom_list=Ycom_list,
        Zcom_list=Zcom_list,
        gammaC=gammaC,
        γC=gammaC,
        omega_aC=omega_aC,
        ωaC=omega_aC,
        omegaC=omegaC,
        ωC=omegaC,
        betaC=betaC,
        βC=betaC,
        deltaC=deltaC,
        δC=deltaC,
        ThetaC=ThetaC,
        ΘC=ThetaC,
        phiC=phiC,
        ϕC=phiC,
        S14A_core=S14A_core,
        S14C_core=S14C_core,
        E0_exact=E0,
        E1_exact=E1,
        R_exact=R_exact,
        Lambda_nuc=Lambda_nuc,
        Λ_nuc=Lambda_nuc,
    )



def _first_order_mw_hamiltonian(Omega_e0, t, Delta_e, pc,
                                include_eC_mod=True):
    """First-order mean-frequency MW Hamiltonian.

    Correct signed nitrogen energies.
    Correct carbon storage order.
    Same local nuclear gauge as the exact-overlap model.
    """
    # Match carbon parameters to the internal operator ordering.
    # Preserve the physical ordering of the shared register data.
    pc = dict(pc)
    for key in ("ThetaC", "deltaC", "phiC"):
        pc[key] = pc[key].flip(0)

    E0, E1 = pc["E0_exact"], pc["E1_exact"]
    dev = E0.device

    det = torch.as_tensor(
        Delta_e, dtype=torch.float64, device=dev
    )

    a = torch.as_tensor(
        Omega_e0, dtype=torch.float64, device=dev
    ) * (float(gamma_e)*factor/(2*math.sqrt(2)))

    n = len(E0)

    # Configuration-preserving electronic transitions.
    coupling = torch.diag(
        torch.exp(1j*(E0-E1-det)*t)
    )

    H = torch.zeros((2*n, 2*n), dtype=dtype, device=dev)
    H[:n, n:] = a*coupling
    H[n:, :n] = a*coupling.conj().T

    if include_eC_mod:
        # First-order electron-carbon mismatch modulation.
        mod_e = (
            -qx.to(device=dev)*torch.sin(det*t)
            + qy.to(device=dev)*torch.cos(det*t)
        )

        mod_n = torch.zeros(
            (n,n), dtype=dtype, device=dev
        )

        for k in range(pc["N_C"]):
            # Physical tensor storage is reversed relative
            # to the carbon-frequency index order.
            j = pc["N_C"] - 1 - k

            angle = pc["deltaC"][k]*t + pc["phiC"][k]

            mod_n += pc["ThetaC"][k]*(
                -pc["Xaux_list"][j]*torch.sin(angle)
                +pc["Yaux_list"][j]*torch.cos(angle)
            )

        H += a*kronN(mod_e, mod_n)

    return H


def get_U_RWA_multi(
    Omega, dt, t, Delta_e=0.0, omega_RF=None,
    detuning_cutoff=1e3, pc=None,
    include_eC_mod=True, **legacy_kwargs,
):
    """First-order mean-frequency RWA, midpoint propagation."""
    if "\u0394_e" in legacy_kwargs:
        Delta_e = legacy_kwargs.pop("\u0394_e")

    if "\u03c9_RF" in legacy_kwargs:
        omega_RF = legacy_kwargs.pop("\u03c9_RF")

    if legacy_kwargs:
        raise TypeError(
            f"Unexpected keyword arguments: {sorted(legacy_kwargs)}"
        )

    if pc is None:
        raise ValueError("Missing precomputed register.")

    if float(Omega[1]) != 0.0 or omega_RF is not None:
        raise NotImplementedError("Microwave-only test model.")

    H = _first_order_mw_hamiltonian(
        Omega[0], t, Delta_e, pc,
        include_eC_mod=include_eC_mod,
    )

    return torch.linalg.matrix_exp(-1j*H*dt)


def get_U_RWA(Omega, dt, t, Delta_e=0.0, omega_RF=None, detuning_cutoff=1e3, **legacy_kwargs):
    if "Δ_e" in legacy_kwargs:
        Delta_e = legacy_kwargs.pop("Δ_e")
    if "ω_RF" in legacy_kwargs:
        omega_RF = legacy_kwargs.pop("ω_RF")
    if legacy_kwargs:
        raise TypeError(f"Unexpected keyword arguments: {sorted(legacy_kwargs)}")
    return get_U_RWA_multi(
        Omega,
        dt,
        t,
        Delta_e=Delta_e,
        omega_RF=omega_RF,
        detuning_cutoff=detuning_cutoff,
        pc=_PC,
        include_eC_mod=True,
    )


def set_active_carbons(c_indices):
    global _ACTIVE_C_INDICES, _PC
    if not isinstance(c_indices, (list, tuple)) or not c_indices:
        raise ValueError("c_indices must be a non-empty list/tuple.")
    for ck in c_indices:
        if ck < 1 or ck >= int(len(gamma_n)):
            raise ValueError(f"Carbon index {ck} out of range; valid are 1..{int(len(gamma_n))-1}.")
    _ACTIVE_C_INDICES = list(c_indices)
    _PC = build_multiC_precomp(c_indices=_ACTIVE_C_INDICES, use_rot_comp_basis=True, dev=device)


def get_active_carbons():
    return list(_ACTIVE_C_INDICES)


def get_precomp():
    return _PC


def configure_register(B0_T, gamma_MHz_T, Azz_MHz, A_perp_MHz, Q_MHz=None, phi_rad=None,
                       active_carbons=None):
    """Replace the nuclear register parameters and rebuild all derived quantities.

    Arrays must include 14N at index 0 and the 13C spins at indices 1.. .
    This is the entry point for the literature-matched NV-register study.
    """
    global B_0, gamma_n, γ_n, Azz_n, A_ort_n, Q_n, phi_n, ϕ_n
    global _ACTIVE_C_INDICES, _PC

    gamma_values = torch.as_tensor(gamma_MHz_T, dtype=torch.float64)
    Azz_values = torch.as_tensor(Azz_MHz, dtype=torch.float64)
    Aperp_values = torch.as_tensor(A_perp_MHz, dtype=torch.float64)
    if not (len(gamma_values) == len(Azz_values) == len(Aperp_values)):
        raise ValueError("gamma, Azz, and A_perp arrays must have identical lengths.")
    n = len(gamma_values)
    if n < 2:
        raise ValueError("Register must include 14N plus at least one 13C.")

    B_0 = torch.tensor(float(B0_T), dtype=torch.float64)
    gamma_n = gamma_values
    γ_n = gamma_n
    Azz_n = Azz_values
    A_ort_n = Aperp_values
    Q_n = (torch.zeros(n, dtype=torch.float64) if Q_MHz is None
           else torch.as_tensor(Q_MHz, dtype=torch.float64))
    phi_n = (torch.zeros(n, dtype=torch.float64) if phi_rad is None
             else torch.as_tensor(phi_rad, dtype=torch.float64))
    ϕ_n = phi_n
    if len(Q_n) != n or len(phi_n) != n:
        raise ValueError("Q and phi arrays must match the nuclear parameter length.")

    _refresh_static_quantities()
    if active_carbons is None:
        active_carbons = list(range(1, n))
    _ACTIVE_C_INDICES = list(active_carbons)
    _PC = build_multiC_precomp(c_indices=_ACTIVE_C_INDICES, use_rot_comp_basis=True, dev=device)


def detuning_for_target_all_up():
    """Electron detuning for m_I=+1 and all active carbons in +1/2."""
    two_pi_1e6 = two_pi * 1e6
    Delta_N = -Azz_n[0]
    Delta_sum = sum((gamma_n[ck] * B_0 - omega_n(ck)) for ck in _ACTIVE_C_INDICES)
    Delta_total_MHz = Delta_N + 0.5 * Delta_sum
    return -float(Delta_total_MHz) * two_pi_1e6
