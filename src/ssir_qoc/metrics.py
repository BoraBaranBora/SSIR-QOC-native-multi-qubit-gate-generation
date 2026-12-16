"""Interaction-resolved metrics for the four-qubit NV-center register.

Logical ordering:
    |A,B,C,D> = |0000>, |0001>, ..., |1111>

Any nonlocal Pauli-Z support can be selected as the target. The selected
support has target phase pi/4, every other nonlocal support has target phase
zero, and all one-body coordinates remain unconstrained.

The legacy module-level target constants are retained for backwards
compatibility with older exploratory scripts. New code should pass the
target support explicitly.
"""

from __future__ import annotations

from itertools import combinations, product
import math
from typing import Dict, Mapping, Optional

import numpy as np


QUBITS = ("A", "B", "C", "D")
D_LOGICAL = 16

BITS = np.asarray(
    list(product((0, 1), repeat=4)),
    dtype=int,
)
ZSIGNS = 1 - 2 * BITS

SUPPORT_VECTORS: Dict[str, np.ndarray] = {
    "global": np.ones(D_LOGICAL, dtype=float),
}

for order in range(1, 5):
    for subset in combinations(range(4), order):
        name = "".join(QUBITS[i] for i in subset)
        SUPPORT_VECTORS[name] = np.prod(
            ZSIGNS[:, subset],
            axis=1,
        ).astype(float)

ONE_BODY_SUPPORTS = tuple(QUBITS)
PAIRWISE_SUPPORTS = tuple(
    name for name in SUPPORT_VECTORS
    if name != "global" and len(name) == 2
)
TRIPARTITE_SUPPORTS = tuple(
    name for name in SUPPORT_VECTORS
    if name != "global" and len(name) == 3
)
NONLOCAL_SUPPORTS = tuple(
    name for name in SUPPORT_VECTORS
    if name != "global" and len(name) >= 2
)

TARGET_PHASE = math.pi / 4.0

# Legacy default target retained so older ZZZI/exploratory scripts continue
# to work. Publication runners pass the target explicitly.
TARGET_SUPPORT = "ABC"

SUPPRESSED_SUPPORTS = tuple(
    name for name in NONLOCAL_SUPPORTS
    if name != TARGET_SUPPORT
)
COMPETING_TRIPARTITE_SUPPORTS = tuple(
    name for name in TRIPARTITE_SUPPORTS
    if name != TARGET_SUPPORT
)

TARGET_SUPPORTS = {
    name: (
        TARGET_PHASE if name == TARGET_SUPPORT else 0.0
    )
    for name in NONLOCAL_SUPPORTS
}

SUPPRESSION_WEIGHT_TOTAL = 0.5
TARGET_WEIGHT = 0.5
SUPPRESSION_WEIGHT_PER_SUPPORT = (
    SUPPRESSION_WEIGHT_TOTAL / len(SUPPRESSED_SUPPORTS)
)

OBJECTIVE_WEIGHTS = {
    name: (
        TARGET_WEIGHT
        if name == TARGET_SUPPORT
        else SUPPRESSION_WEIGHT_PER_SUPPORT
    )
    for name in NONLOCAL_SUPPORTS
}

TARGET_PHASES = TARGET_PHASE * SUPPORT_VECTORS[TARGET_SUPPORT]
TARGET_DIAG = np.exp(1j * TARGET_PHASES)


def validate_target_support(target_support: str) -> str:
    """Return a validated nonlocal support name."""
    target_support = str(target_support).upper()
    if target_support not in NONLOCAL_SUPPORTS:
        raise ValueError(
            f"target_support must be one of {NONLOCAL_SUPPORTS}; "
            f"got {target_support!r}."
        )
    return target_support


def periodic_distance(
    value: float,
    target: float,
    period: float = math.pi,
) -> float:
    """Signed shortest distance modulo ``period``."""
    return float(
        (value - target + period / 2.0) % period - period / 2.0
    )


def _as_complex_numpy(array) -> np.ndarray:
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    return np.asarray(array, dtype=np.complex128)


def computational_phases(
    logical_trajectory,
    *,
    use_phase_unwrap: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return computational-basis phases and diagonal magnitudes.

    With phase unwrapping enabled (legacy behavior), each diagonal phase
    is followed continuously along the sampled trajectory using np.unwrap.
    With it disabled, principal phases are used directly, so the terminal
    interaction coordinates depend only on the final logical propagator.
    """
    trajectory = _as_complex_numpy(logical_trajectory)

    if trajectory.ndim != 3 or trajectory.shape[1:] != (
        D_LOGICAL,
        D_LOGICAL,
    ):
        raise ValueError(
            "Expected logical trajectory with shape (N_t, 16, 16), "
            f"got {trajectory.shape}."
        )

    diagonal = np.diagonal(
        trajectory,
        axis1=1,
        axis2=2,
    )

    magnitudes = np.abs(diagonal)
    principal_phases = np.angle(diagonal)
    phases = (
        np.unwrap(principal_phases, axis=0)
        if use_phase_unwrap
        else principal_phases
    )
    return phases, magnitudes


def unwrap_computational_phases(
    logical_trajectory,
) -> tuple[np.ndarray, np.ndarray]:
    """Backwards-compatible wrapper for legacy unwrapped phases."""
    return computational_phases(
        logical_trajectory,
        use_phase_unwrap=True,
    )


def support_trajectories(
    unwrapped_phases: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Walsh-transform computational phases into Pauli-Z supports."""
    phases = np.asarray(unwrapped_phases, dtype=float)

    if phases.ndim != 2 or phases.shape[1] != D_LOGICAL:
        raise ValueError(
            f"Expected phase array with shape (N_t, 16), got {phases.shape}."
        )

    return {
        support: phases @ vector / float(D_LOGICAL)
        for support, vector in SUPPORT_VECTORS.items()
    }


def local_z_corrected_process_fidelity(
    logical_final,
    terminal_supports: Mapping[str, float],
    *,
    target_support: Optional[str] = None,
    target_phase: Optional[float] = None,
) -> float:
    """Process fidelity after removing the four free one-body phases."""
    U = _as_complex_numpy(logical_final)

    if U.shape != (D_LOGICAL, D_LOGICAL):
        raise ValueError(
            f"Expected final logical propagator (16, 16), got {U.shape}."
        )

    if target_support is None:
        target_support = TARGET_SUPPORT
    target_support = validate_target_support(target_support)

    if target_phase is None:
        target_phase = TARGET_PHASE
    target_phase = float(target_phase)

    local_phase = np.zeros(D_LOGICAL, dtype=float)
    for support in ONE_BODY_SUPPORTS:
        local_phase += (
            float(terminal_supports[support])
            * SUPPORT_VECTORS[support]
        )

    local_correction = np.diag(np.exp(-1j * local_phase))
    corrected = local_correction @ U

    target_phases = (
        target_phase * SUPPORT_VECTORS[target_support]
    )
    target = np.diag(np.exp(1j * target_phases))
    overlap = np.trace(target.conj().T @ corrected)

    return float(
        np.abs(overlap) ** 2 / (D_LOGICAL * D_LOGICAL)
    )


def evaluate_interaction_trajectory(
    logical_trajectory,
    *,
    target_support: Optional[str] = None,
    target_phase: Optional[float] = None,
    use_periodic_distance: bool = True,
    use_phase_unwrap: bool = True,
) -> Dict[str, object]:
    """Evaluate a support-selective target and physical diagnostics."""
    trajectory = _as_complex_numpy(logical_trajectory)

    if target_support is None:
        target_support = TARGET_SUPPORT
    target_support = validate_target_support(target_support)

    if target_phase is None:
        target_phase = TARGET_PHASE
    target_phase = float(target_phase)

    suppressed_supports = tuple(
        support for support in NONLOCAL_SUPPORTS
        if support != target_support
    )
    competing_tripartite_supports = tuple(
        support for support in TRIPARTITE_SUPPORTS
        if support != target_support
    )

    target_supports = {
        support: (
            target_phase if support == target_support else 0.0
        )
        for support in NONLOCAL_SUPPORTS
    }

    suppression_weight_per_support = (
        SUPPRESSION_WEIGHT_TOTAL / len(suppressed_supports)
    )
    objective_weights = {
        support: (
            TARGET_WEIGHT
            if support == target_support
            else suppression_weight_per_support
        )
        for support in NONLOCAL_SUPPORTS
    }

    phases, diagonal_magnitudes = computational_phases(
        trajectory,
        use_phase_unwrap=use_phase_unwrap,
    )
    supports_t = support_trajectories(phases)

    terminal_supports = {
        support: float(values[-1])
        for support, values in supports_t.items()
    }

    support_distances = {
        support: (
            periodic_distance(
                terminal_supports[support],
                target,
                period=math.pi,
            )
            if use_periodic_distance
            else float(terminal_supports[support] - target)
        )
        for support, target in target_supports.items()
    }

    support_cost_terms = {
        support: 1.0 - math.cos(2.0 * distance)
        for support, distance in support_distances.items()
    }

    interaction_objective = float(
        sum(
            objective_weights[support]
            * support_cost_terms[support]
            for support in NONLOCAL_SUPPORTS
        )
    )

    suppressed_errors = {
        support: abs(support_distances[support])
        for support in suppressed_supports
    }

    pairwise_errors = {
        support: suppressed_errors[support]
        for support in PAIRWISE_SUPPORTS
        if support in suppressed_errors
    }

    competing_tripartite_errors = {
        support: suppressed_errors[support]
        for support in competing_tripartite_supports
        if support in suppressed_errors
    }

    target_error = abs(
        support_distances[target_support]
    )

    U = trajectory[-1]
    gram = U.conj().T @ U

    survival = float(
        np.real(np.trace(gram)) / D_LOGICAL
    )
    leakage = float(max(0.0, 1.0 - survival))

    offdiagonal = U - np.diag(np.diag(U))
    diagonality_error = float(
        np.sum(np.abs(offdiagonal) ** 2) / D_LOGICAL
    )

    unitarity_error = float(
        np.linalg.norm(
            gram - np.eye(D_LOGICAL),
            ord="fro",
        ) ** 2
        / D_LOGICAL
    )

    fidelity = local_z_corrected_process_fidelity(
        U,
        terminal_supports,
        target_support=target_support,
        target_phase=target_phase,
    )

    max_suppressed = max(
        suppressed_errors.values(),
        default=0.0,
    )
    max_pairwise = max(
        pairwise_errors.values(),
        default=0.0,
    )
    max_tripartite = max(
        competing_tripartite_errors.values(),
        default=0.0,
    )

    four_body_error = (
        float(suppressed_errors["ABCD"])
        if "ABCD" in suppressed_errors
        else 0.0
    )

    return {
        "target_support": target_support,
        "target_phase": target_phase,
        "objective": interaction_objective,
        "interaction_objective": interaction_objective,
        "support_cost_terms": support_cost_terms,
        "support_distances": support_distances,
        "use_periodic_distance": bool(use_periodic_distance),
        "use_phase_unwrap": bool(use_phase_unwrap),
        "terminal_supports": terminal_supports,
        "support_trajectories": supports_t,
        "suppressed_support_errors": suppressed_errors,
        "max_suppressed_support_error": float(max_suppressed),
        "pairwise_support_errors": pairwise_errors,
        "max_pairwise_support_error": float(max_pairwise),
        "competing_tripartite_support_errors": competing_tripartite_errors,
        "max_competing_tripartite_support_error": float(max_tripartite),
        "four_body_support_error": four_body_error,
        "target_support_error": float(target_error),
        # Backwards-compatible alias used by older three-body scripts.
        "target_tripartite_phase_error": float(target_error),
        "local_z_corrected_process_fidelity": fidelity,
        "survival": survival,
        "leakage": leakage,
        "diagonality_error": diagonality_error,
        "unitarity_error": unitarity_error,
        "minimum_diagonal_return_amplitude": float(
            np.min(diagonal_magnitudes)
        ),
        "terminal_diagonal_return_amplitudes": (
            diagonal_magnitudes[-1].copy()
        ),
    }
