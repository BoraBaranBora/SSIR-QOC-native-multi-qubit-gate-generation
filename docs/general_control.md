# General SSIR-QOC control interface

For the high-level configured CRAB/CMA-ES API, see [configured optimization](configured_optimization.md). The lower-level interfaces below remain supported.

The general mathematical core and control API have no fixed logical qubit
number or NV dependency. Supply a `SupportObjective` and a model-specific
callable returning the physical logical block or a sampled trajectory.
The objective performs the common local frame transformation itself.

```python
from ssir_qoc.general import Constraint, SupportObjective, ControlProblem
objective = SupportObjective.from_pauli_strings({"XYZ": Constraint(0.3)})
problem = ControlProblem(objective, propagate)  # user-defined callable
J = problem.loss(controls)
```

The model is responsible for control units, bounds, pulse shapes, propagator
conventions and physical feasibility. The optional NumPy dense reference
model `PiecewiseConstantHamiltonian` accepts a Hermitian drift, Hermitian
control generators and optional isometric logical embedding V. Its physical
convention is exp(-i H dt), with angular-frequency H and explicit bin edges.
The SSIR phase convention is exp(+i sum phi_S P_S). If using a trajectory,
choose adequate sampling for unwrapping. The objective preserves the
phase-branch and leakage limitations; it does not add a leakage penalty.

`bounded_pattern_search` is a deterministic bounded coordinate-search reference
optimizer; it counts the initial evaluation in its budget and returns the best
actual evaluated candidate. It is not the publication dCRAB/CMA-ES algorithm.
`make_quocs_fom(problem)` supplies an optional QuOCS AbstractFoM adapter with
keyword inputs `pulses`, `parameters`, `timegrids`; the caller supplies the
QuOCS configuration, parameterization and propagator. QuOCS is not required for
NumPy reference optimization. The generic adapter is tested for its FoM
contract when QuOCS is installed, not for all possible QuOCS configurations.

## NV publication integration

The eight-gate NV CLI uses the corrected first-order Hamiltonian, production pulse parametrization
and dCRAB/CMA-ES machinery. Its default is the general
`SupportObjective`, with NV target/weight policy in `models/nv/publication.py`.
The NV adapter converts general tuple-keyed metrics to the historical named
support schema; it does not compute a second objective or a second Walsh
transform. Corrected fidelity uses the same decomposition as the objective.

- `--objective-backend general` (default): one physical propagation and one
  phase decomposition per FoM call; no legacy objective evaluation.
- `--objective-backend compare`: additionally run the independent historical
  evaluator on that same propagation and compare all old metrics with absolute
  tolerance 2e-12. This cross-check covers all diagnostics.
- `--objective-backend legacy`: historical evaluator only, for regression.

All new runs record the chosen backend in their configuration and metrics.
Replay defaults to general even for historical saved controls; an explicit
backend override is available via CLI and Python. No original data are changed.
See [NV objective implementation](nv_primary_objective.md) for the current validation.

## Current validation

From the repository root in an installed environment:

```bash
python -m pytest -q
python -m ssir_qoc preflight
python -m ssir_qoc replay --all-representatives --objective-backend compare
python examples/nv_public_api.py
```

The current eight-target first-order campaign is documented in [the reproducibility guide](nv_firstorder_dec11_reproducibility.md).
