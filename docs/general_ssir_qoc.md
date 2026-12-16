# General support-selective interaction-resolved quantum optimal control

The general mathematical layer is the default NV publication evaluator. The current physical demonstration uses the corrected first-order NV model and the eight-target campaign. See [NV objective implementation](nv_primary_objective.md).

## Coordinates and conventions

For N qubits, computational-basis indices use big-endian qubit ordering: qubit 0 is the most significant bit. A support is an increasing tuple of unique zero-based qubit indices. For example, `(0, 2, 4)` means a three-body support on five qubits; `()` is the global coordinate. A coefficient array uses integer bit-mask ordering; `as_support_dict` converts it to a support-keyed mapping.

The convention is `U = exp(+i sum_S phi_S P_S)`. In the diagonalizing frame, `P_S` is a product of Z operators and the real computational phases are decomposed using the normalized Walsh-Hadamard transform, `phi_S = sum_x (-1)^(S dot x) phase_x / 2**N`. The inverse has no normalization. Both use a fast transform in O(N 2**N) operations per phase sample, rather than a dense Walsh matrix.

`LocalFrame` selects a common product basis, one X, Y, or Z axis per qubit. Its matrix R has the local eigenvectors as columns; `U_analysis = R.conj().T @ U_physical @ R`. Every constrained Pauli string must have either identity or the chosen axis at each qubit. Commuting Pauli strings are not necessarily locally compatible: XX and ZZ, for instance, are rejected. No entangling diagonalizing transformations are supported.

## Objective and examples

```python
from ssir_qoc.general import Constraint, SupportObjective

objective = SupportObjective.from_pauli_strings({
    "XZIYI": Constraint(0.20, weight=0.5),
    "IIZIZ": Constraint(-0.13, weight=0.7),
    "IIIYI": Constraint(0.0, weight=2.0),
}, diagonality_weight=1.0)

frame = objective.frame
U = frame.ideal({(0, 1, 3): 0.20, (2, 4): -0.13,
                 (0,): 0.12, (1, 2): 0.14})
result = objective.evaluate(U)
print(result["objective"], result["terminal_supports"])
```

Explicit nonzero constraints prescribe an interaction phase. Explicit zero constraints suppress the corresponding phase in the selected phase chart. Omitted supports are unconstrained, including one-body and higher-order coordinates. An explicit `LocalFrame` can also be supplied to `SupportObjective.from_pauli_strings`, or use `SupportObjective(frame, {(0, 1): Constraint(...)})` with support tuples. The global phase is excluded from constraints.

The cost is the sum of `w_S * (1 - cos(2 * (phi_S - phi_S_target)))` over the constrained supports, plus `diagonality_weight * sum(|U_ij|**2, i != j) / 2**N` in the analysis frame. The weights and phases are independently configurable. Principal terminal phases are the default, matching the paper's production convention. Time-unwrapped phases can be requested with `unwrap=True` and a sampled trajectory (at least two samples); a single final matrix cannot determine an unwrapped phase history.

`representative_fidelity(U, target_phases=..., correct_local=...)` compares against an explicitly specified target representative with other target coefficients zero. Only selected, unconstrained one-body phases can be removed by this diagnostic; it does not optimize over arbitrary local unitaries or over free multi-body coordinates. It uses the unrenormalized projected trace overlap, as in the publication. A general equivalence-class distance is not implemented.

`evaluate(U, target_phases=..., correct_local=...)` optionally returns `representative_fidelity` using the same frame and phase decomposition as the objective. Set `periodic_distance=True` to report signed residuals wrapped modulo pi; the cosine objective is pi-periodic in either case. The production NV setting remains `False`.

A minimal hardware-independent interface is `evaluate_controls(propagate, objective, *args, **kwargs)`. The callable `propagate` supplies a physical logical block or a time trajectory; the physical model determines units and control parametrization. See [control interface](general_control.md) for optimizer adapters.

## Caveats

- Phase decomposition is a coordinate chart, not a unique matrix logarithm. Principal phases can wrap and unwrapping requires sufficiently sampled, nonzero diagonal entries. The cosine loss is pi-periodic; zero cost does not prove a unique target gate or arbitrary local equivalence.
- Diagonal phases are undefined for exact zero diagonal entries. The evaluator preserves NumPy's angle convention but reports diagonal return magnitudes and a phase-defined flag. Small magnitudes also make phases unstable. Inspect the diagnostics.
- The original publication objective is reproduced without adding a leakage penalty. It is not by itself a complete gate-quality measure; for a projected block, inspect survival, leakage, unitarity, and representative fidelity separately. An all-zero block can have zero cost for all-zero targets.
- The transform scales as O(N 2**N); this is not a claim of polynomial scaling in N. The full dense logical propagator and product-frame matrix still require O(4**N) storage, and dense frame transformations can be expensive. Tests up to 12 qubits apply to the phase transform, not full 12-qubit control simulations.
- The NV production objective now uses this general evaluator by default. The historical evaluator remains available for explicit numerical regression checks; see the NV objective documentation.

## Current validation

From the repository root in an installed environment:

```bash
python -m pytest -q
python -m ssir_qoc preflight
python -m ssir_qoc replay --all-representatives --objective-backend compare
python examples/nv_public_api.py
```

The current eight-target first-order campaign is documented in [the reproducibility guide](nv_firstorder_dec11_reproducibility.md).
