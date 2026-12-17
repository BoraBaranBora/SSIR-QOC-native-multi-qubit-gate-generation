# Support-Selective Interaction-Resolved Quantum Optimal Control (SSIR-QOC)

SSIR-QOC formulates quantum control objectives in terms of individual multi-qubit interaction phases on arbitrary qubit supports. Selected phases can be prescribed or suppressed, while others are left unconstrained. This defines extended solution spaces of interaction-equivalent gate representatives.

## Installation

Use a fresh Python environment (Python 3.10 or later; Python 3.12 recommended).

Install from PyPI:

```bash
python -m pip install ssir-qoc
```

Alternatively, from a local GitHub repository checkout:

```bash
python -m pip install -e .
```

For development and regression tests:

```bash
python -m pip install -e ".[test]"
```

The direct dependency versions used in the Windows validation environment are listed in `requirements.txt`. For a version-pinned installation, install those requirements first. They are not a complete cross-platform lockfile. Select a Torch build appropriate to your platform (CPU or CUDA). QuOCS 0.0.66 is required for the configured CRAB/CMA-ES optimization backend, not for plotting or replay.

## Quick start — a custom quantum system

Define a physical propagator, an interaction objective and an optimization configuration. SSIR-QOC assembles the CRAB parametrization, Tukey envelope, uniform prescreen and CMA-ES search using its QuOCS backend. The example uses angular frequencies in rad/us, time in us, and signed Rabi amplitudes and carrier detuning in MHz.

```python
import numpy as np
from scipy.linalg import expm
from ssir_qoc import Constraint, SupportObjective, OptimizationConfig, ControlProblem

# Physical model
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
H_drift = 2 * np.pi * (
    0.10 * np.kron(Z, I) + 0.15 * np.kron(I, Z) + 0.05 * np.kron(Z, Z)
)
H_control = np.pi * np.kron(X, I)
H_carrier = np.pi * np.kron(Z, I)

def propagate(pulse_mhz, bin_edges_us, carrier_mhz):
    U = np.eye(4, dtype=complex)
    for amplitude, dt in zip(pulse_mhz, np.diff(bin_edges_us)):
        H = H_drift + amplitude * H_control + carrier_mhz * H_carrier
        U = expm(-1j * H * dt) @ U
    return U

# Interaction objective
objective = SupportObjective.from_pauli_strings({
    "ZZ": Constraint(np.pi / 4, weight=1.0)
})

# Optimization configuration
config = OptimizationConfig(
    duration_us=10.0,
    bins=361,
    parametrization="crab",
    basis_vectors=20,
    bandwidth_mhz=(0.1, 3.0),
    max_rabi_mhz=0.75,
    tukey_alpha=0.15,
    initialization_samples=200,
    optimizer="cmaes",
    max_evaluations=50000
)

# Control problem
problem = ControlProblem(objective=objective, propagate=propagate, config=config)

# Optimization
result = problem.optimize(seed=11)
result.save("runs/custom_system")
```

### Example result

The reference optimization with seed 11 yields the following results:

| Quantity | Reference result |
|---|---:|
| Interaction-resolved objective | 5.964e-10 |
| Representative process fidelity | 0.999999999409698 |
| Target ZZ phase | pi/4 |
| Achieved ZZ phase (rad) | 0.785400636473 |
| Absolute interaction phase error (rad) | 2.473e-6 |
| Peak Rabi frequency (MHz) | 0.75 |

The representative fidelity corrects the unconstrained local phases. The [reference result](examples/reference_results/custom_system/) includes the optimized controls, serialized configuration, objective and metrics. It was generated during development of the configured API and independently replayed successfully.

For a short integration run (not a high-fidelity benchmark):

```bash
python examples/custom_system.py --smoke --out runs/custom_smoke
```

Omitted supports are unconstrained: both local phases are free in the example. The propagator may describe any logical register size, with a common product diagonalizing frame for the requested supports. See [public API](docs/public_api.md), [mathematical conventions](docs/general_ssir_qoc.md) and [configured optimization](docs/configured_optimization.md). The initial configured backend supports one real control waveform and one CRAB superiteration. For other parametrizations or multiple control channels the existing lower-level QuOCS and callable-optimizer interfaces remain available.

The immutable configuration and objective can be saved and loaded independently:

```python
config.save("optimization_config.json")
objective.save("objective.json")
config = OptimizationConfig.load("optimization_config.json")
objective = SupportObjective.load("objective.json")
```

## Application — NV electron–nuclear spin register

Associated manuscript: *Native multi-partite entangling gates via interaction-resolved quantum optimal control*.

Original publication software and numerical data: [Zenodo, 10.5281/zenodo.25202956](https://doi.org/10.5281/zenodo.25202956).

The configured API presented below was introduced after the original publication campaign and exposes the same numerical optimization machinery through a general-purpose interface.

The NV case study uses the same configured control interface with predefined physical model, interaction objective and numerical settings:

```python
from ssir_qoc import ControlProblem
from ssir_qoc.models.nv.publication import publication_propagator, nv_publication_objective
from ssir_qoc.presets import nv_register_publication

# Physical model
propagate = publication_propagator()

# Interaction objective
objective = nv_publication_objective("ZZZZ")

# Optimization configuration
config = nv_register_publication()

# Control problem
problem = ControlProblem(objective=objective, propagate=propagate, config=config)

# Optimization
result = problem.optimize(seed=11)
result.save("runs/nv_register_zzzz")
```

The model adapter preserves the original native control units and midpoint propagation convention. The objective uses order-dependent weights 0.20, 0.50 and 0.70 for two-, three- and four-body supports, respectively, and unit diagonality weight. The [serialized preset](configs/nv_register_publication.json) defines the numerical settings. See [configured optimization](docs/configured_optimization.md) for all settings and the distinction between the new interface and the frozen v1.0.1 historical release.

```bash
python examples/nv_register_publication.py --gate ZZZZ --seed 11 --smoke --out runs/nv_api_smoke
```

## Reproduce the publication

The four-qubit NV-register demonstration uses the corrected first-order mean-frequency Hamiltonian `nv_first_order_mean_corrected_n14_v1`. All eight targets use a 10 us control duration, 361 midpoint bins, 20 Fourier modes (0.1–3 MHz), 0.75 MHz maximum Rabi frequency, 200 prescreen samples and a 50,000-evaluation CMA-ES budget (population 16). All four one-body phases are free; all nonlocal phases are zero except the selected entangling phase +pi/4. The phase convention is `U = exp(+i sum_S phi_S P_S)`. No fidelity-based early stopping is used.

| Physical targets | Analysis frame | Seeds |
|---|---|---|
| ZZZI, ZZIZ, ZIZZ, ZZZZ | Identity | 11–510 each |
| XZZI, XZIZ, XIZZ, XZZZ | Electron Hadamard | 11–510 each |

All 4,000 runs are complete. All eight targets reach corrected infidelities below 1e-6. Of 1,210 runs with corrected fidelity > 0.999 (30.25%), 957 have an electron-local phase magnitude of at least 0.05 rad (79.1%). These statistics quantify the utilization of the phase freedom under the chosen optimization settings, not improvement against a separately optimized fixed-unitary benchmark.

Run the following commands from the repository root. Choose new output paths to avoid overwriting existing results.

### Level 1 — Reproduce the numerical figures

```bash
python scripts/reproduce_figures.py --out runs/level1
```

Produces ten PDFs and companion PNGs from the included endpoint, convergence and trajectory data. No propagation or optimization is required.

### Level 2 — Replay optimized controls

```bash
python scripts/replay_controls.py --all --validate-model --out runs/level2
```

Independently audits the model and propagates the ten included controls, comparing their corrected fidelities, phases and complete trajectories against the bundled references.

### Level 3 — Reconstruct data from the complete archive

Download `raw_campaign_sanitized.tar.gz` from the Zenodo record above.

```bash
python scripts/replot_publication_data.py --archive /path/to/raw_campaign_sanitized.tar.gz --out runs/level3
```

Verifies the raw archive, reconstructs the 4,000 endpoint records and eight convergence arrays, replays selected raw controls and regenerates the figures. This needs additional disk space for the extracted inputs.

### Level 4 — Repeat the optimizations

```bash
python scripts/reproduce_optimizations.py --all
python scripts/reproduce_optimizations.py --gate XZZI --seed 11 --smoke --execute --out runs/level4-smoke
```

The first command only prints the full-campaign plan. The second runs a short integration test, not a publication-budget optimization. For a full-budget single run:

```bash
python scripts/reproduce_optimizations.py --gate XZZI --seed 11 --execute --out runs/level4-single
```

The complete campaign is opt-in via `--all --execute`; it is computationally expensive. See the [reproduction guide](docs/nv_firstorder_dec11_reproducibility.md) for seed ranges, workers and resume behavior.

## Validation

```bash
python -m ssir_qoc preflight
python -m ssir_qoc verify-data
python -m pytest -q
```

The endpoint audit verifies all 4,000 gate/seed pairs and the summary statistics. The replay and model checks use the adopted first-order physical model, not an exact-Hamiltonian or experimental validation. Stochastic optimization and rendered figure bytes need not match across software environments.

## Repository layout

```text
src/ssir_qoc/          General framework, NV model, optimization and replay
configs/               Publication campaign and effective settings
examples/              General and NV usage examples
results/publication/   Endpoint data, compact histories, controls and trajectories
scripts/               Four reproduction interfaces and internal helpers
figures/               Publication numerical figures
docs/                  API, conventions and reproduction guide
tests/                 Regression and integration tests
```

## License

Software is licensed under the [BSD 3-Clause License](LICENSE). Numerical data are governed by the data licensing terms specified in the Zenodo record and its README. Cite the associated manuscript and the version-specific software/data DOI when using this release.
