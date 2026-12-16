# Support-Selective Interaction-Resolved Quantum Optimal Control (SSIR-QOC)

SSIR-QOC formulates quantum control objectives in terms of individual multi-qubit interaction phases on arbitrary qubit supports. Selected phases can be prescribed or suppressed, while others are left unconstrained. This defines extended solution spaces of interaction-equivalent gate representatives.

Associated manuscript: *Native multi-partite entangling gates via interaction-resolved quantum optimal control*.

Software and numerical data: [Zenodo, 10.5281/zenodo.25202956](https://doi.org/10.5281/zenodo.25202956).

## Installation

Use a fresh Python environment (Python 3.10 or later; Python 3.12 recommended).

```bash
python -m pip install -e .
```

For optimization and regression tests:

```bash
python -m pip install -e ".[optimization,test]"
```

The direct dependency versions used in the Windows validation environment are listed in `requirements.txt`. For a version-pinned installation, install those requirements first. They are not a complete cross-platform lockfile. Select a Torch build appropriate to your platform (CPU or CUDA). QuOCS 0.0.66 is required for the publication optimization workflow, not for plotting or replay.

## Use SSIR-QOC with your own system

```python
import numpy as np
from ssir_qoc import SupportObjective

objective = SupportObjective.single_target(
    "XZZI", phase=np.pi/4,
    suppress_other_nonlocal=True, free_local=True,
)
```

The objective can be combined with a user-supplied physical propagator. Individual supports may also be specified independently. The public implementation uses a common local diagonalizing frame; mutually commuting Pauli strings need not admit such a frame. See [public API](docs/public_api.md), [mathematical conventions](docs/general_ssir_qoc.md) and [control interface](docs/general_control.md).

Runnable examples:

```bash
python examples/general_five_qubit.py
python examples/general_control_optimization.py
python examples/nv_public_api.py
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
