# NV use case on the general SSIR-QOC framework

The scope of the physical study remains exclusively
the four-qubit NV register. Arbitrary-N analytical tests establish software
generality, not a physical demonstration on other hardware.

## Active path

`optimization/runner.py` retains the NV-specific QuOCS dCRAB/CMA-ES workflow.
`PublicationFoM` propagates the NV Hamiltonian once and calls the generalized
`SupportObjective.evaluate` in its common local analysis frame. The evaluator
returns its Walsh coefficients, interaction residuals, support costs,
weighted objective, diagonality, survival, leakage, unitarity and (optionally)
explicit representative fidelity. Fidelity reuses the already computed
terminal coefficients and analysis-frame block. `models/nv/publication.py`
selects the NV gate, phase, order weights and four free local corrections,
and maps the general output into the existing ABCD result schema. Its named
support dictionaries and error summaries are reporting, not another
interaction decomposition. The general modules have no NV-specific policy.

The original `metrics.py` and `objectives.py` retain their numerical reference implementations; `frames.py` supports all eight targets
as historical regression references. New optimization does not call them in
normal general mode. The independent physical-frame trace in replay still
uses the original explicit Pauli vectors and frame as a cross-check.
Figure trajectories use the general Walsh decomposition and preserve the
original convention (principal phase display for Z gates, unwrapped display
for X gates). The optimization uses principal terminal phases for all gates.

## Backend selection

- `general`: default for new optimization, preflight and saved-control replay.
- `compare`: both evaluators on the same propagated block; all original
  diagnostics including representative fidelity and phase trajectories must
  agree to absolute tolerance 2e-12. Returns the general objective.
- `legacy`: explicitly use the frozen historical evaluator.

The mode is recorded in new optimization configurations and final metrics.
A replay's backend is selected independently of the saved run's backend;
by default this evaluates historical controls using the new implementation.

## Current validation

From the repository root in an installed environment:

```bash
python -m pytest -q
python -m ssir_qoc preflight
python -m ssir_qoc replay --all-representatives --objective-backend compare
python examples/nv_public_api.py
```

The current eight-target first-order campaign is documented in [the reproducibility guide](nv_firstorder_dec11_reproducibility.md).
