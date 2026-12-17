# Public SSIR-QOC API

The general API imports NumPy but no NV Hamiltonian, Torch or QuOCS at
import time. The physical case study remains the four-qubit NV register.
The mathematical layer is independent of the register size: a Pauli
string of length N defines an N-qubit objective. Dense propagators and
full Walsh coordinates still have exponential resource requirements.

## 1. Specify the objective

```python
import numpy as np
from ssir_qoc import SupportObjective

objective = SupportObjective.single_target(
    "XZZI", phase=np.pi/4,
    suppress_other_nonlocal=True, free_local=True,
    target_weight=1.0, suppression_weight=1.0,
    diagonality_weight=1.0,
)
```

This targets the selected support in the common product diagonalizing
frame, suppresses the other nonlocal supports **in that frame**, and
leaves all one-body supports free. The global phase is always free.
Setting `suppress_other_nonlocal=False` leaves other nonlocal supports
free; setting `free_local=False` constrains other one-body supports to
zero with `local_weight`. The selected target takes precedence, including
for single-qubit targets. Weights must be finite and positive for active
constraints. These defaults are uniform; they are not the NV publication
order-dependent weights.

For arbitrary individually prescribed, suppressed or free supports:

```python
from ssir_qoc import Constraint, SupportObjective

objective = SupportObjective.from_pauli_strings({
    "XZZI": Constraint(np.pi/4, weight=0.5),
    "IIZZ": Constraint(0.0, weight=0.2),
    "IIIZ": Constraint(0.0, weight=0.1),
})
```

Only those three coordinates are constrained. All omitted supports are
free. All requested strings must be locally compatible (commuting alone
is not sufficient). `LocalFrame` can also be supplied explicitly to
choose the axes of otherwise unspecified qubits. Qubit indices in metric
keys are zero-based, increasing tuples, in MSB-first order; `()` denotes
global phase. The convention is `U = exp(+i sum_S phi_S P_S)`.

## 2. Connect a propagator

```python
from ssir_qoc import ControlProblem

problem = ControlProblem(objective, propagate)  # caller-supplied physical model
metrics = problem.evaluate(controls)
loss = metrics["objective"]
```

`propagate` must return the logical block (or sampled trajectory) in the
physical computational frame, not an already transformed block. The
objective performs the frame transformation. It supports nonunitary
projected logical blocks; survival and leakage are diagnostics and no
independent leakage penalty is added. For phase unwrapping, supply a
sufficiently sampled trajectory and set `unwrap=True` on the objective.
Principal phases are the default, with the original phase-chart limitations.

For an explicit representative fidelity, evaluate an already propagated
block with `objective.evaluate(U, target_phases={...}, correct_local=(...))`.
The target uses tuple-keyed coefficients in the common frame; omitted
representative coefficients are zero, not free in this diagnostic. Only
unconstrained, unspecified one-body coordinates can be corrected. This
is not maximization over arbitrary local unitaries.

## 3. Optimizer interface

For a production CRAB/CMA-ES run, attach an `OptimizationConfig` to `ControlProblem` and call `problem.optimize(seed=11)`. See [configured optimization](configured_optimization.md). The following legacy explicit-vector interface remains supported.

```python
result = problem.optimize(initial_controls, bounds,
                          optimizer="pattern_search", max_evaluations=500)
```

This convenience method delegates to the existing deterministic bounded
reference search. It includes the initial evaluation in the budget and
returns the best evaluated candidate and history. It is not the paper's
optimizer. For an external optimizer, pass a callable accepting
`(problem, initial_controls, bounds, **kwargs)`; that adapter owns its
own result type, physical constraints and budget semantics. For QuOCS,
`make_quocs_fom(problem)` provides the optional FoM adapter; the caller
must supply its pulse parameterization and algorithm configuration. An unconfigured problem does not implicitly infer a CMA-ES parametrization. The configured API and the NV publication CLI share the numerical engine.

## 4. NV publication use case

For the actual publication objective, use the order-weighted factory:

```python
from ssir_qoc import ControlProblem
from ssir_qoc.models.nv.publication import nv_publication_objective
from ssir_qoc.models.nv.register import configure_logical_n_g_k2
from ssir_qoc.models.nv.propagation import NVPropagator

configure_logical_n_g_k2()
model = NVPropagator(include_eC_mod=True)
objective = nv_publication_objective("XZZZ")
problem = ControlProblem(objective, model.propagate)
# supply an actual NV waveform, the original QuOCS grid, and the carrier
metrics = problem.evaluate(pulse_uT, time_grid_s, carrier_delta_e_rad_s)
```

`NVPropagator.propagate` validates real finite inputs and preserves the
original QuOCS grid convention: `time_grid_s = linspace(0,T,bins)`;
physical bin widths are `T/bins` and sampling locations are
`(k+0.5)*T/bins`. These are **not** the points of the QuOCS grid.
Carrier is in rad/s, pulse in microtesla, time in seconds. The method
returns the terminal logical block by default or the full sampled
trajectory with `trajectory=True`. It delegates to the existing physical
propagator; it does not enforce optimization amplitude/bandwidth limits.
The physical model uses global register state; do not reconfigure it
while an instance is in use, and use separate processes for different
registers.

Run the complete saved-control example (requires no raw archive):

```bash
python examples/nv_public_api.py
```

It loads the tracked XZZZ seed-199 control and reproduces the stored
objective, target phase and coordinate-corrected fidelity with the
public API. No new optimization or non-NV physical model is introduced.
The canonical eight-target CLI is the publication workflow.
See [NV objective implementation](nv_primary_objective.md) for backend options and
[control interface](general_control.md) for the lower-level adapters.

## Current validation

From the repository root in an installed environment:

```bash
python -m pytest -q
python -m ssir_qoc preflight
python -m ssir_qoc replay --all-representatives --objective-backend compare
python examples/nv_public_api.py
```

The current eight-target first-order campaign is documented in [the reproducibility guide](nv_firstorder_dec11_reproducibility.md).
