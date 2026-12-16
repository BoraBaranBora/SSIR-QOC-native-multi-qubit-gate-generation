# Publication reproduction guide

The canonical NV campaign contains 4,000 completed optimizations (500 per target, seeds 11–510). `configs/campaign.json` records numerical conventions and the Hamiltonian and raw-archive hashes; `configs/publication.json` defines the production settings; `configs/effective_settings.json` records effective settings for all eight targets. Preserve exact Hamiltonian bytes (see `.gitattributes`).

The associated manuscript is maintained separately. The repository includes all inputs needed to reproduce its ten numerical figures. The full sanitized archive is available at [10.5281/zenodo.25202956](https://doi.org/10.5281/zenodo.25202956).

## Data and conventions

`results/publication/` contains the 4,000 endpoint records, summary statistics, eight compact convergence arrays and their checksums, ten selected control waveforms and checkpoints, compressed incumbent histories, and ten frozen phase trajectories. `selected_runs.csv` identifies the eight best-fidelity runs and six manuscript examples (ten unique runs); `exemplar_selection.csv` records the six plotted examples. The two ZZZI examples use the highest fidelity within |phi_A| <= 0.05 and |phi_A| >= 0.5 respectively. The other four examples use the best run for the corresponding target.

Endpoints refer to the best-objective incumbent, not the highest fidelity at any evaluation. The reported fidelity uses the unrenormalized projected trace overlap after removing all four extracted one-body phases in the analysis frame. The endpoint phases are principal phases in the chosen convention; the plotted X-target trajectories use the original unwrapping convention.

The numerical waveform and checkpoint files are unchanged from the captured campaign. Personal paths and internal infrastructure metadata were sanitized in the public raw archive without changing numerical results. The original and sanitized archive identities are recorded in `results/publication/SHA256SUMS` and `configs/campaign.json`. The public archive includes its internal member checksum manifest. Original cluster captures are retained privately.

## Four reproduction levels

Install the package from the repository root as described in the README. Use fresh output directories for each command.

### 1. Plot included data

```bash
python scripts/reproduce_figures.py --out runs/level1
```

The script checks the compact convergence hashes, seed coverage, termination evaluations and endpoint fidelities. It also checks the selected trajectory hashes and exemplar values. Choose `--only phase`, `--only convergence` or `--only examples` for subsets. The ten PDFs and PNGs are data-derived; rendered bytes can differ between plotting environments.

### 2. Independently replay the selected controls

```bash
python scripts/replay_controls.py --all --validate-model --out runs/level2
```

The model audit checks signed frequencies, nuclear storage order, the logical projector, the first-order microwave matrix and zero-drive identity. Replay propagates the stored waveform with its carrier and midpoint grid. It compares terminal metrics, objective, selected phase coordinates, and all 15 interaction-phase trajectories with the frozen records. For one selected control use `--gate XZZZ --seed 199` in place of `--all`. Omitting `--out` performs comparisons without writing new trajectories.

### 3. Reconstruct the publication data from the raw archive

```bash
python scripts/replot_publication_data.py --archive /path/to/raw_campaign_sanitized.tar.gz --out runs/level3
```

The converter checks the entire archive SHA-256, verifies internal hashes for 8,000 log/metrics inputs and 20 selected waveform/checkpoint files, reconstructs all 4,000 endpoints and compact convergence arrays, compares the arrays with the bundled reference, replays selected raw controls, and regenerates all numerical figures. The raw archive is never overwritten. Extracted scan inputs are disposable once the reconstruction checks pass. The archive is external to Git because of its size.

### 4. Repeat the optimization procedure

Optimization requires the optional QuOCS dependency (`python -m pip install -e ".[optimization,test]"`). The paper uses dCRAB/CMA-ES and 50,000 cost evaluations per run; stochastic numerical trajectories need not agree bitwise across environments. Record the dependency versions and compute platform for new runs.

```bash
# Plan only; does not execute
python scripts/reproduce_optimizations.py --all

# Short integration test (8 prescreen samples, 64 evaluations)
python scripts/reproduce_optimizations.py --gate XZZI --seed 11 --smoke --execute --out runs/level4-smoke

# One production-budget run
python scripts/reproduce_optimizations.py --gate XZIZ --seed 11 --execute --out runs/level4-single
```

To select multiple gates, use `--gates ZZZI XZZI`; to select a seed interval, use `--seed-first 11 --seed-last 15`. Use `--workers N` for concurrent isolated processes, with an appropriate compute budget. `--resume` skips existing runs only after checking their completion and configuration; incomplete runs must be preserved or moved before retrying. Smoke mode is limited to eight runs. The full 4,000-run campaign requires explicit `--all --execute`; it is not needed to reproduce the figures.

## Additional checks

```bash
python -m ssir_qoc preflight
python -m ssir_qoc verify-data
python -m pytest -q
python examples/nv_public_api.py
```

The numerical claim is restricted to the adopted first-order NV model. Neither the independent model audit nor replay constitutes exact-Hamiltonian or experimental validation. The generic API is platform-independent, but the publication demonstration concerns the specified four-qubit NV register.
