"""Unified eight-gate publication synthesis.

This is the canonical publication runner. Every target is initialized
independently by a reproducible uniform random prescreen over the allowed
control-parameter region, followed by one frozen QuOCS dCRAB + CMA-ES
configuration. Physical target, diagonalizing frame, duration and bins are selected explicitly.
"""

from __future__ import annotations

import csv
import os
import time
import argparse
import json
import math
from pathlib import Path

import numpy as np

from quocslib.Optimizer import Optimizer
from quocslib.utils.AbstractFoM import AbstractFoM
from ..models.nv.publication import NONLOCAL_SUPPORTS, TARGET_PHASE, GATES
from ..models.nv.register import configure_logical_n_g_k2, spectrum_center_detuning
from .objective import PublicationFoM
from . import pulse as pulse_utils
from ..campaign import campaign_config

class PublicationProgressFoM(PublicationFoM, AbstractFoM):
    """Publication FoM with concise console progress reporting."""

    def __init__(
        self,
        *,
        progress_every: int = 25,
        cma_population: int = 16,
        fidelity_stop: float = 0.995,
        use_fidelity_stop: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.progress_every = max(
            1,
            int(progress_every),
        )
        self.cma_population = max(
            1,
            int(cma_population),
        )

        self.fidelity_stop = float(fidelity_stop)
        self.use_fidelity_stop = bool(use_fidelity_stop)
        if not (0.0 < self.fidelity_stop <= 1.0):
            raise ValueError(
                "fidelity_stop must lie in (0, 1]."
            )

        self._progress_enabled = False
        self._publication_eval = 0
        self._publication_best = float("inf")
        self._best_fidelity_at_best_fom = 0.0

        self._history_start_time = None
        self._history_path = os.environ.get("QOC_HISTORY_CSV")
        self._history_method = os.environ.get(
            "QOC_METHOD",
            "unknown",
        )

    @property
    def fidelity_goal_reached(self) -> bool:
        return (
            self.use_fidelity_stop
            and self._best_fidelity_at_best_fom
            >= self.fidelity_stop
        )

    def start_progress(self) -> None:
        self._progress_enabled = True
        self._publication_eval = 0
        self._publication_best = float("inf")
        self._best_fidelity_at_best_fom = 0.0
        self._history_start_time = time.perf_counter()

        if self._history_path:
            history_dir = os.path.dirname(self._history_path)
            if history_dir:
                os.makedirs(history_dir, exist_ok=True)

            with open(
                self._history_path,
                "w",
                newline="",
                encoding="utf-8",
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "method",
                        "evaluation",
                        "elapsed_seconds",
                        "current_fom",
                        "best_fom",
                        "current_fidelity",
                        "fidelity_type",
                    ]
                )

    def stop_progress(self) -> None:
        self._progress_enabled = False

    def get_FoM(
        self,
        pulses: list = [],
        parameters: list = [],
        timegrids: list = [],
    ) -> dict:
        result = super().get_FoM(
            pulses=pulses,
            parameters=parameters,
            timegrids=timegrids,
        )

        if not self._progress_enabled:
            return result

        self._publication_eval += 1

        value = float(
            result["FoM"]
        )
        metrics = self.last_metrics

        generation = (
            (self._publication_eval - 1)
            // self.cma_population
            + 1
        )

        if value < self._publication_best:

            old = self._publication_best
            self._publication_best = value
            self._best_fidelity_at_best_fom = float(
                metrics[
                    "local_z_corrected_process_fidelity"
                ]
            )

            old_text = (
                f"{old:.9f}"
                if math.isfinite(old)
                else "inf"
            )

            min_return = metrics.get(
                "minimum_diagonal_return_amplitude"
            )
            min_return_text = (
                f"{float(min_return):.5f}"
                if min_return is not None
                else "n/a"
            )

            print(
                f"[record] eval={self._publication_eval:5d} "
                f"CMAgen={generation:5d} "
                f"{old_text} -> {value:.9f} | "
                f"F={metrics['local_z_corrected_process_fidelity']:.9f} | "
                f"phi{self.target_support}="
                f"{metrics['terminal_supports'][self.target_support]:+.6f} | "
                f"minret={min_return_text}"
            )

        elif (
            self._publication_eval
            % self.progress_every
            == 0
        ):
            print(
                f"[eval {self._publication_eval:5d}] "
                f"CMAgen={generation:5d} "
                f"FoM={value:.9f} | "
                f"best={self._publication_best:.9f}"
            )

        if (
            metrics.get("optimization_objective_type")
            == "strict_full_unitary_overlap"
            and "strict_full_unitary_process_fidelity" in metrics
        ):
            current_fidelity = float(
                metrics["strict_full_unitary_process_fidelity"]
            )
            fidelity_type = "strict_full_unitary_process_fidelity"
        else:
            current_fidelity = float(
                metrics["local_z_corrected_process_fidelity"]
            )
            fidelity_type = "local_z_corrected_process_fidelity"

        if self._history_path:
            elapsed_seconds = (
                time.perf_counter()
                - self._history_start_time
            )

            with open(
                self._history_path,
                "a",
                newline="",
                encoding="utf-8",
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        self._history_method,
                        self._publication_eval,
                        f"{elapsed_seconds:.9f}",
                        f"{value:.12e}",
                        f"{self._publication_best:.12e}",
                        f"{current_fidelity:.12e}",
                        fidelity_type,
                    ]
                )
                handle.flush()

        return result



def _atomic_npz(path: Path, **kwargs):
    temporary = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(temporary, **kwargs)
    os.replace(temporary, path)

class HistoryFoM(PublicationProgressFoM):
    """Original best-objective history recorder, explicitly selected per run."""
    def __init__(self, *, history_dir, **kwargs):
        super().__init__(**kwargs)
        self._history_dir = history_dir

    def get_FoM(self, pulses=[], parameters=[], timegrids=[]):
        prior_eval = self._publication_eval
        prior_best = self._publication_best
        result = super().get_FoM(pulses=pulses, parameters=parameters, timegrids=timegrids)
        if not self._progress_enabled or self._publication_eval == prior_eval:
            return result

        evaluation = int(self._publication_eval)
        value = float(result['FoM'])
        is_record = value < prior_best
        if is_record:
            m = self.get_last_metrics()
            self._history_best = {
                'best_fom': value,
                'best_fidelity_corrected': float(m['local_z_corrected_process_fidelity']),
                'local_phases': {k: float(m['terminal_supports'][k]) for k in ('A','B','C','D')},
                'target_phase': float(m['terminal_supports'][self.target_support]),
                'target_phase_error': float(m['target_support_error']),
                'max_suppressed_support_error': float(m['max_suppressed_support_error']),
                'diagonality_error': float(m['diagonality_error']),
                'all_terminal_supports': {k: float(v) for k, v in m['terminal_supports'].items()},
            }
            # Preserve the best waveform DURING optimization, including interrupted jobs.
            _atomic_npz(self._history_dir / 'checkpoint_best_controls.npz',
                        pulse_uT=np.asarray(pulses[0], dtype=float),
                        timegrid_s=np.asarray(timegrids[0], dtype=float),
                        carrier_delta_e_rad_s=np.asarray(parameters[0], dtype=float),
                        eval=evaluation,
                        fom=value)
        if is_record or evaluation % 25 == 0:
            row = {'evaluation': evaluation, 'record': bool(is_record),
                   'fom_current': value, 'target_support': self.target_support,
                   **getattr(self, '_history_best', {})}
            with (self._history_dir / 'best_history.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')
                f.flush()
        return result


def build_settings(
    config: dict,
    *,
    optimization_client_name: str,
) -> tuple[dict, float, float]:

    duration_s = float(config["duration_us"]) * 1.0e-6
    bins = int(config["bins"])

    envelope = pulse_utils.tukey_window(
        bins,
        alpha=float(config["tukey_alpha"]),
    )

    amplitude_limit_ut = pulse_utils.rabi_mhz_to_field_ut(
        float(config["max_rabi_mhz"])
    )

    w_lower = (
        float(config["bandwidth_min_mhz"])
        * 1.0e6
        * duration_s
    )
    w_upper = (
        float(config["bandwidth_max_mhz"])
        * 1.0e6
        * duration_s
    )

    if w_upper <= w_lower:
        raise ValueError("Invalid Fourier bandwidth.")

    n14_mi = int(config["n14_mi"])
    carrier_center = spectrum_center_detuning(n14_mi)

    carrier_span = (
        2.0
        * math.pi
        * float(config["carrier_span_mhz"])
        * 1.0e6
    )

    carrier_variation = (
        2.0
        * math.pi
        * float(config["carrier_variation_mhz"])
        * 1.0e6
    )

    coefficient_variation_fraction = float(
        config["coefficient_variation_fraction"]
    )

    if coefficient_variation_fraction <= 0.0:
        raise ValueError(
            "coefficient_variation_fraction must be positive."
        )

    settings = {
        "optimization_client_name": optimization_client_name,
        "create_logfile": True,
        # Keep QuOCS' complete INFO log on disk, but suppress the very
        # verbose per-evaluation INFO stream in the terminal. The
        # PublicationProgressFoM below prints only records and periodic
        # progress updates.
        "console_info": False,
        "algorithm_settings": {
            "algorithm_name": "dCRAB",
            "optimization_direction": "minimization",
            "super_iteration_number": int(
                config["superiterations"]
            ),
            "max_eval_total": int(
                config["max_eval_total"]
            ),
            "random_number_generator": {
                "seed_number": int(config["seed"]),
            },
            "dsm_settings": {
                "general_settings": {
                    "dsm_algorithm_name": "CMAES",
                    "population": int(
                        config["cma_population"]
                    ),
                },
                "stopping_criteria": {
                    "max_eval": int(
                        config["max_eval_si"]
                    ),
                    "xatol": 1.0e-10,
                    "fatol": 1.0e-8,
                },
            },
        },
        "pulses": [
            {
                "pulse_name": "electron_MW_uT",
                "upper_limit": float(amplitude_limit_ut),
                "lower_limit": -float(amplitude_limit_ut),
                "bins_number": bins,
                "time_name": "gate_time",
                "amplitude_variation": float(
                    coefficient_variation_fraction
                    * amplitude_limit_ut
                ),
                "shrink_ampl_lim": True,
                "scaling_function": {
                    "function_type": "list_function",
                    "list_function": envelope.tolist(),
                },
                "initial_guess": {
                    "function_type": "list_function",
                    "list_function": np.zeros(
                        bins,
                        dtype=float,
                    ).tolist(),
                },
                "basis": {
                    "basis_module": "ssir_qoc.optimization.midpoint_fourier",
                    "basis_class": "MidpointFourier",
                    "basis_vector_number": int(
                        config["basis_vectors"]
                    ),
                    "random_super_parameter_distribution": {
                        "distribution_name": "Uniform",
                        "lower_limit": float(w_lower),
                        "upper_limit": float(w_upper),
                    },
                },
                "shaping_options": [
                    "add_initial_guess",
                    "add_base_pulse",
                    "add_new_update_pulse",
                    "limit_pulse",
                    "scale_pulse",
                ],
            }
        ],
        "times": [
            {
                "time_name": "gate_time",
                "initial_value": float(duration_s),
            }
        ],
        "parameters": [
            {
                "parameter_name": "carrier_delta_e_rad_s",
                "initial_value": float(carrier_center),
                "lower_limit": float(
                    carrier_center - carrier_span
                ),
                "upper_limit": float(
                    carrier_center + carrier_span
                ),
                "amplitude_variation": float(
                    carrier_variation
                ),
            }
        ],
    }

    return settings, carrier_center, amplitude_limit_ut



def uniform_parameter_prescreen(
    optimizer,
    fom: PublicationProgressFoM,
    *,
    samples: int,
    seed: int,
    outdir: Path,
) -> dict:
    """Choose a reproducible CMA mean from uniform parameter samples.

    The dCRAB basis has already been selected when this function is called.
    Fourier coefficients are sampled uniformly over the pulse's hard
    amplitude interval and scalar parameters are sampled uniformly over their
    explicit QuOCS bounds. The resulting physical pulse is still passed
    through the normal QuOCS shaping and amplitude-limiting pipeline.

    These evaluations call the FoM directly, so they are deliberately outside
    QuOCS' max_eval_total / max_eval stopping counters.
    """
    samples = int(samples)
    if samples <= 0:
        raise ValueError(
            "initialization_samples must be a positive integer."
        )

    controls = optimizer.opt_alg_obj.controls
    n_parameters = int(
        controls.get_control_parameters_number()
    )

    # Independent generator: this must not advance either QuOCS' seeded
    # dCRAB-basis generator or NumPy's global RNG used by CMA-ES.
    rng = np.random.default_rng(seed)

    template = controls.get_mean_value().copy()
    candidate_vectors = np.zeros(
        (samples, n_parameters),
        dtype=float,
    )
    fom_values = np.zeros(samples, dtype=float)
    fidelities = np.zeros(samples, dtype=float)
    target_phases = np.zeros(samples, dtype=float)
    min_returns = np.full(samples, np.nan, dtype=float)

    best_index = -1
    best_fom = float("inf")
    best_metrics = None

    print(
        f"[prescreen] sampling {samples} uniform parameter realizations "
        "to find a favorable initialization region before CMA-ES..."
    )

    for sample_index in range(samples):
        x = template.copy()

        for pulse in controls.pulse_objs_list:
            indices = np.asarray(
                pulse.control_parameters_list,
                dtype=int,
            )
            x[indices] = rng.uniform(
                float(pulse.amplitude_lower),
                float(pulse.amplitude_upper),
                size=indices.size,
            )

        for parameter in controls.parameter_objs_list:
            indices = np.asarray(
                parameter.control_parameters_list,
                dtype=int,
            )
            x[indices] = rng.uniform(
                float(parameter.lower_limit),
                float(parameter.upper_limit),
                size=indices.size,
            )

        controls_dict = optimizer.opt_alg_obj._get_controls(x)
        result = fom.get_FoM(**controls_dict)
        value = float(result["FoM"])
        metrics = fom.get_last_metrics()

        candidate_vectors[sample_index] = x
        fom_values[sample_index] = value
        fidelities[sample_index] = float(
            metrics["local_z_corrected_process_fidelity"]
        )
        target_phases[sample_index] = float(
            metrics["terminal_supports"][fom.target_support]
        )
        min_return = metrics.get(
            "minimum_diagonal_return_amplitude"
        )
        if min_return is not None:
            min_returns[sample_index] = float(min_return)

        if value < best_fom:
            best_fom = value
            best_index = sample_index
            best_metrics = pulse_utils.serializable_metrics(
                metrics
            )

    best_vector = candidate_vectors[best_index].copy()

    # QuOCS constructs the CMA mean from pulse offset_coefficients and
    # scalar parameter.value. Set those to the selected sample without
    # turning the sample into a base pulse or warm start.
    for pulse in controls.pulse_objs_list:
        indices = np.asarray(
            pulse.control_parameters_list,
            dtype=int,
        )
        pulse.offset_coefficients = (
            best_vector[indices].copy()
        )

    for parameter in controls.parameter_objs_list:
        indices = np.asarray(
            parameter.control_parameters_list,
            dtype=int,
        )
        parameter.set_parameter(
            best_vector[indices]
        )

    np.savez(
        outdir / "initialization_prescreen.npz",
        candidate_parameters=candidate_vectors,
        fom_values=fom_values,
        local_z_fidelities=fidelities,
        target_phases=target_phases,
        minimum_diagonal_returns=min_returns,
        best_index=int(best_index),
        best_parameter_vector=best_vector,
        seed=int(seed),
        samples=int(samples),
        counted_in_optimizer_budget=False,
    )

    print(
        f"[prescreen] evaluated {samples} uniform parameter "
        "realizations outside the CMA evaluation budget"
    )
    print(
        f"[prescreen] best sample={best_index + 1}/{samples} "
        f"FoM={best_fom:.9f} | "
        f"F={fidelities[best_index]:.9f} | "
        f"phi{fom.target_support}="
        f"{target_phases[best_index]:+.6f} | "
        f"minret="
        + (
            f"{min_returns[best_index]:.5f}"
            if np.isfinite(min_returns[best_index])
            else "n/a"
        )
    )

    return {
        "samples": samples,
        "seed": int(seed),
        "best_index": int(best_index),
        "best_fom": float(best_fom),
        "best_parameter_vector": best_vector,
        "best_metrics": best_metrics,
    }

def parse_args(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--gate", required=True, choices=tuple(GATES))
    parser.add_argument("--objective-backend", choices=("legacy", "general", "compare"), default="general",
                        help="General objective (default); legacy reference or compare both")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--repo", type=Path, default=Path.cwd())

    # Optional command-line overrides of the frozen publication config.
    # Omitting them leaves the values in publication_4q.json unchanged.
    parser.add_argument("--duration-us", type=float, default=None)
    parser.add_argument("--bins", type=int, default=None)
    parser.add_argument("--basis-vectors", type=int, default=None)
    parser.add_argument("--max-rabi-mhz", type=float, default=None)
    parser.add_argument("--bandwidth-min-mhz", type=float, default=None)
    parser.add_argument("--bandwidth-max-mhz", type=float, default=None)
    parser.add_argument("--tukey-alpha", type=float, default=None)
    parser.add_argument("--carrier-span-mhz", type=float, default=None)
    parser.add_argument("--carrier-variation-mhz", type=float, default=None)
    parser.add_argument("--cma-population", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--initialization-samples",
        type=int,
        default=None,
    )
    parser.add_argument("--max-eval-total", type=int, default=None)
    parser.add_argument("--max-eval-si", type=int, default=None)
    parser.add_argument(
        "--no-periodic-distance",
        action="store_true",
        help=(
            "Do not reduce support-target differences modulo pi before "
            "reporting/evaluating the support cosine cost. Walsh support "
            "coordinates themselves are always kept as raw real values."
        ),
    )
    parser.add_argument(
        "--no-phase-unwrap",
        action="store_true",
        help=(
            "Disable trajectory-continuous np.unwrap phase tracking. "
            "Use the principal computational-basis phases instead, so "
            "terminal Walsh coordinates depend only on the final unitary."
        ),
    )
    parser.add_argument(
        "--final-only-propagation",
        action="store_true",
        help=(
            "Propagate all pulse bins but project/store only the final "
            "logical propagator. This disables phase-trajectory unwrapping "
            "and intermediate diagnostics such as min |U_xx(t)|."
        ),
    )
    parser.add_argument(
        "--stop-on-fidelity",
        action="store_true",
        help=(
            "Enable fidelity-based early stopping. The threshold is "
            "taken from --fidelity-stop or, by default, from the "
            "publication config (0.995)."
        ),
    )
    parser.add_argument(
        "--fidelity-stop",
        type=float,
        default=None,
        help=(
            "Local-Z-corrected process-fidelity threshold for early "
            "stopping. Supplying this option also enables fidelity-based "
            "early stopping. Default threshold: 0.995."
        ),
    )

    parser.add_argument(
        "--tag",
        default=None,
        help=(
            "Optional QuOCS optimization client name. "
            "The saved publication result still uses the target folder."
        ),
    )

    parser.add_argument(
        "--results-root",
        default=None,
        help="Optional override of config results_root.",
    )

    return parser.parse_args(argv)


def apply_cli_overrides(config: dict, args) -> dict:
    """Apply explicit CLI settings without changing the config file."""
    config = dict(config)

    mapping = {
        "duration_us": args.duration_us,
        "bins": args.bins,
        "basis_vectors": args.basis_vectors,
        "max_rabi_mhz": args.max_rabi_mhz,
        "bandwidth_min_mhz": args.bandwidth_min_mhz,
        "bandwidth_max_mhz": args.bandwidth_max_mhz,
        "tukey_alpha": args.tukey_alpha,
        "carrier_span_mhz": args.carrier_span_mhz,
        "carrier_variation_mhz": args.carrier_variation_mhz,
        "cma_population": args.cma_population,
        "seed": args.seed,
        "initialization_samples": args.initialization_samples,
        "max_eval_total": args.max_eval_total,
        "max_eval_si": args.max_eval_si,
        "fidelity_stop": args.fidelity_stop,
    }

    for key, value in mapping.items():
        if value is not None:
            config[key] = value

    return config


def main(argv=None):
    args = parse_args(argv)

    config_path, config = campaign_config(args.repo, args.gate, args.config)
    config = apply_cli_overrides(
        config,
        args,
    )

    config["objective_backend"] = args.objective_backend
    config["physical_model_id"] = "nv_first_order_mean_corrected_n14_v1"
    config["propagation_convention"] = "first_order_mean_frequency_midpoint"
    use_fidelity_stop = bool(
        config.get("use_fidelity_stop", True)
    )
    if args.stop_on_fidelity or args.fidelity_stop is not None:
        use_fidelity_stop = True

    fidelity_stop = float(
        config.get("fidelity_stop", 0.995)
    )
    config["fidelity_stop"] = fidelity_stop
    config["use_fidelity_stop"] = use_fidelity_stop

    use_periodic_distance = bool(
        config.get("use_periodic_distance", True)
    )
    if args.no_periodic_distance:
        use_periodic_distance = False
    config["use_periodic_distance"] = use_periodic_distance

    use_phase_unwrap = bool(
        config.get("use_phase_unwrap", True)
    )
    if args.no_phase_unwrap:
        use_phase_unwrap = False

    final_only_propagation = bool(
        config.get("final_only_propagation", False)
    )
    if args.final_only_propagation:
        final_only_propagation = True

    if final_only_propagation:
        use_phase_unwrap = False

    config["use_phase_unwrap"] = use_phase_unwrap
    config["final_only_propagation"] = final_only_propagation

    if not (0.0 < fidelity_stop <= 1.0):
        raise ValueError(
            "fidelity_stop must lie in (0, 1]."
        )

    gate = args.gate
    target_support = GATES[gate]
    seed = int(config["seed"])
    results_root = (Path(args.results_root).expanduser().resolve() if args.results_root
                    else (args.repo / "runs" / gate.lower() / f"seed_{seed:04d}").resolve())
    raw_dir = (args.repo / "data/raw").resolve()
    if results_root == raw_dir or raw_dir in results_root.parents:
        raise ValueError("Refusing to write into recovered raw data")
    outdir = results_root / target_support
    outdir.mkdir(parents=True, exist_ok=False)

    client_prefix = str(
        config.get(
            "optimization_client_prefix",
            "publication_4q",
        )
    )
    client_name = (
        args.tag
        if args.tag is not None
        else f"{client_prefix}_{target_support.lower()}"
    )

    seed = int(config["seed"])
    np.random.seed(seed)

    configure_logical_n_g_k2()

    settings, carrier_center, amplitude_limit_ut = (
        build_settings(
            config,
            optimization_client_name=client_name,
        )
    )

    fom = HistoryFoM(
        history_dir=outdir,
        progress_every=25,
        cma_population=int(config["cma_population"]),
        fidelity_stop=fidelity_stop,
        use_fidelity_stop=use_fidelity_stop,
        target_support=target_support,
        physical_gate=gate,
        target_phase=TARGET_PHASE,
        delta_e_rad_s=carrier_center,
        n14_mI=int(config["n14_mi"]),
        diagonality_weight=float(
            config["diagonality_weight"]
        ),
        optimize_carrier=True,
        include_eC_mod=bool(
            config.get("include_eC_mod", True)
        ),
        use_periodic_distance=use_periodic_distance,
        use_phase_unwrap=use_phase_unwrap,
        final_only_propagation=final_only_propagation,
        objective_backend=args.objective_backend,
    )

    bins = int(config["bins"])
    duration_us = float(config["duration_us"])

    zero_pulse = np.zeros(
        bins,
        dtype=float,
    )
    zero_timegrid = np.linspace(
        0.0,
        duration_us * 1.0e-6,
        bins,
    )

    zero_result = fom.get_FoM(
        pulses=[zero_pulse],
        parameters=[carrier_center],
        timegrids=[zero_timegrid],
    )
    baseline = float(zero_result["FoM"])

    # Progress reporting starts only after the initialization prescreen.
    # Both the zero-pulse baseline and the prescreen are deliberately
    # excluded from the CMA evaluation counter.

    print()
    print(
        "=== FOUR-QUBIT PUBLICATION SYNTHESIS ==="
    )
    print(f"target support        : {target_support}")
    print(f"gate label            : {gate}")
    initialization_samples = int(
        config["initialization_samples"]
    )
    print(
        "initialization        : "
        f"best of {initialization_samples} uniform random "
        "parameter samples"
    )
    print(
        "prescreen budget      : outside the "
        f"{int(config['max_eval_total'])} CMA evaluations"
    )
    print("optimizer             : QuOCS dCRAB + CMA-ES")
    print(f"duration              : {duration_us:.6f} us")
    print(f"pulse bins            : {bins}")
    print(
        f"Fourier basis vectors : "
        f"{int(config['basis_vectors'])}"
    )
    print(
        f"max evaluations       : "
        f"{int(config['max_eval_total'])}"
    )
    if use_fidelity_stop:
        print(
            f"fidelity stop         : "
            f"{fidelity_stop:.6f} "
            f"({100.0 * fidelity_stop:.3f}%)"
        )
    else:
        print(
            f"fidelity stop         : disabled "
            f"(threshold {fidelity_stop:.6f})"
        )
    print(
        "periodic distance     : "
        + ("enabled" if use_periodic_distance else "disabled")
    )
    print(
        "phase trajectory unwrap: "
        + ("enabled" if use_phase_unwrap else "disabled")
    )
    print(
        "final-only propagation : "
        + ("enabled" if final_only_propagation else "disabled")
    )
    print(f"seed                  : {seed}")
    print(
        f"max |Omega|/(2pi)     : "
        f"{float(config['max_rabi_mhz']):.3f} MHz"
    )
    print(
        f"field amplitude bound : "
        f"+/- {amplitude_limit_ut:.3f} uT"
    )
    print(
        f"Fourier bandwidth     : "
        f"{float(config['bandwidth_min_mhz']):.3f} - "
        f"{float(config['bandwidth_max_mhz']):.3f} MHz"
    )
    print(
        f"coefficient variation : "
        f"{100.0 * float(config['coefficient_variation_fraction']):.2f}% "
        "of amplitude ceiling"
    )
    print(
        f"carrier span          : "
        f"+/-{float(config['carrier_span_mhz']):.3f} MHz"
    )
    print(
        f"carrier variation     : "
        f"{float(config['carrier_variation_mhz']):.3f} MHz"
    )
    print(f"zero-pulse FoM        : {baseline:.9f}")
    print()

    optimizer = Optimizer(
        settings,
        fom,
    )

    # dCRAB selects its random Fourier basis immediately before _dsm_build.
    # Wrap that first direct-search build so the prescreen is evaluated on
    # exactly the same basis that CMA-ES will optimize.
    original_dsm_build = optimizer.opt_alg_obj._dsm_build
    prescreen_summary = {}

    def prescreened_dsm_build():
        if not prescreen_summary:
            prescreen_summary.update(
                uniform_parameter_prescreen(
                    optimizer,
                    fom,
                    samples=initialization_samples,
                    seed=seed,
                    outdir=outdir,
                )
            )
            # Count and print only the subsequent CMA evaluations.
            fom.start_progress()

        return original_dsm_build()

    optimizer.opt_alg_obj._dsm_build = (
        prescreened_dsm_build
    )

    # QuOCS' CMA callback is evaluated after a complete population. We use
    # that point to stop cleanly once the current best-FoM candidate has
    # reached the requested local-Z fidelity. This preserves normal QuOCS
    # record bookkeeping and costs at most the remainder of one population.
    original_callback = (
        optimizer.opt_alg_obj.dsm_obj.callback
    )

    def publication_callback():
        if fom.fidelity_goal_reached:
            optimizer.opt_alg_obj.higher_order_terminate_reason = (
                "Local-Z fidelity target reached"
            )
            print(
                "[stop] best-FoM candidate reached "
                f"F_local-Z >= {fidelity_stop:.6f}; "
                "ending after this CMA generation."
            )
            return False

        return original_callback()

    optimizer.opt_alg_obj.dsm_obj.callback = (
        publication_callback
    )

    # QuOCS CMA-ES samples candidates with the global NumPy RNG
    # (np.random.randn), while the dCRAB basis uses QuOCS' seeded
    # RandomNumberGenerator. Reset the global RNG immediately before
    # execution so the CMA trajectory is reproducible for a fixed seed.
    np.random.seed(seed)

    optimizer.execute()

    # The prescreen winner is stored in pulse.offset_coefficients so that it
    # becomes CMA-ES' initial mean. At the end of the dCRAB superiteration,
    # QuOCS has already folded the optimized update into pulse.base_pulse.
    # Leaving the prescreen offsets in place would therefore add them a
    # second time when get_best_controls() reconstructs the final pulse.
    # Restore the normal dCRAB convention (zero update offsets) before
    # extracting/saving the optimized controls.
    for pulse in optimizer.opt_alg_obj.controls.pulse_objs_list:
        pulse.offset_coefficients = np.zeros_like(
            pulse.offset_coefficients
        )

    # Do not count the final best-control re-evaluation as an optimizer call.
    fom.stop_progress()

    higher_order_reason = str(
        getattr(
            optimizer.opt_alg_obj,
            "higher_order_terminate_reason",
            "",
        )
        or ""
    )
    direct_search_reason = str(
        getattr(
            optimizer.opt_alg_obj,
            "terminate_reason",
            "",
        )
        or ""
    )
    fidelity_terminated = (
        "local-z fidelity target reached"
        in higher_order_reason.lower()
    )
    user_interrupted = (
        not fidelity_terminated
        and (
            "user stopped" in higher_order_reason.lower()
            or "user stopped" in direct_search_reason.lower()
        )
    )
    publication_run_status = (
        "interrupted"
        if user_interrupted
        else "complete"
    )

    best_controls = (
        optimizer.opt_alg_obj.get_best_controls()
    )
    best_result = fom.get_FoM(
        **best_controls
    )
    metrics = fom.get_last_metrics()

    best_fom = float(
        best_result["FoM"]
    )
    improvement = (
        baseline - best_fom
    )

    print()
    print("=== BEST PUBLICATION-GRID RESULT ===")
    print(f"target support                  : {target_support}")
    print(f"gate                            : {gate}")
    print(f"baseline FoM                    : {baseline:.9f}")
    print(f"best FoM                        : {best_fom:.9f}")
    print(f"improvement                     : {improvement:+.9f}")
    print(
        f"J_int                           : "
        f"{metrics['interaction_objective']:.9f}"
    )
    print(
        f"J_diag                          : "
        f"{metrics['diagonality_error']:.9e}"
    )
    print(
        f"phi_{target_support:<4}                        : "
        f"{metrics['terminal_supports'][target_support]:+.9f}"
    )
    print(
        f"target phase error              : "
        f"{metrics['target_support_error']:.9e}"
    )
    print(
        f"max suppressed-support error    : "
        f"{metrics['max_suppressed_support_error']:.9e}"
    )
    print(
        f"local-Z fidelity                : "
        f"{metrics['local_z_corrected_process_fidelity']:.9f}"
    )
    min_return = metrics.get(
        "minimum_diagonal_return_amplitude"
    )
    print(
        "min |U_xx(t)|                   : "
        + (
            f"{float(min_return):.9f}"
            if min_return is not None
            else "n/a (final-only propagation)"
        )
    )
    print(
        f"carrier                         : "
        f"{metrics['delta_e_mhz']:+.9f} MHz"
    )

    print()
    print("Terminal nonlocal supports:")
    for support in NONLOCAL_SUPPORTS:
        print(
            f"  {support:4s}  "
            f"{metrics['terminal_supports'][support]:+.9f}"
        )

    pulse = np.asarray(
        best_controls["pulses"][0],
        dtype=float,
    )
    timegrid = np.asarray(
        best_controls["timegrids"][0],
        dtype=float,
    )
    parameter = float(
        np.asarray(
            best_controls["parameters"][0]
        ).reshape(())
    )

    np.savez(
        outdir / "best_controls.npz",
        pulse_uT=pulse,
        time_grid_s=timegrid,
        pulse_sample_times_s=(
            (np.arange(bins, dtype=float) + 0.5)
            * duration_us
            * 1.0e-6
            / bins
        ),
        sampling_convention="midpoint",
        physical_model_id=config["physical_model_id"],
        propagation_convention=config["propagation_convention"],
        carrier_delta_e_rad_s=parameter,
        target_support=target_support,
        target_phase=TARGET_PHASE,
        gate=gate,
        seed=seed,
        duration_us=duration_us,
        bins=bins,
        basis_vectors=int(
            config["basis_vectors"]
        ),
        max_rabi_mhz=float(
            config["max_rabi_mhz"]
        ),
        tukey_alpha=float(
            config["tukey_alpha"]
        ),
        diagonality_weight=float(
            config["diagonality_weight"]
        ),
        fidelity_stop=fidelity_stop,
        use_fidelity_stop=use_fidelity_stop,
        use_periodic_distance=use_periodic_distance,
        use_phase_unwrap=use_phase_unwrap,
        final_only_propagation=final_only_propagation,
        initialization="uniform_random_prescreen",
        initialization_samples=initialization_samples,
        initialization_prescreen_best_index=int(
            prescreen_summary["best_index"]
        ),
        initialization_prescreen_best_fom=float(
            prescreen_summary["best_fom"]
        ),
        optimizer="QuOCS_dCRAB_CMAES",
    )

    metadata = {
        "gate": gate,
        "logical_register": (
            "NV electron + 14N(+1,0) + 13C(G) + 13C(K2)"
        ),
        "target_support": target_support,
        "target_phase": TARGET_PHASE,
        "initialization": "uniform_random_prescreen",
        "initialization_samples": initialization_samples,
        "initialization_prescreen_counted_in_optimizer_budget": False,
        "initialization_prescreen_seed": seed,
        "initialization_prescreen_best_index": int(
            prescreen_summary["best_index"]
        ),
        "initialization_prescreen_best_fom": float(
            prescreen_summary["best_fom"]
        ),
        "initialization_prescreen_best_metrics": (
            prescreen_summary["best_metrics"]
        ),
        "optimizer": "QuOCS dCRAB + CMA-ES",
        "pulse_sampling": "midpoint",
        "publication_run_status": publication_run_status,
        "termination_reason": (
            higher_order_reason
            if higher_order_reason
            else direct_search_reason
        ),
        "total_function_evaluations": int(
            getattr(
                optimizer.opt_alg_obj,
                "iteration_number",
                fom._publication_eval,
            )
        ),
        "fidelity_stop": fidelity_stop,
        "use_fidelity_stop": use_fidelity_stop,
        "use_periodic_distance": use_periodic_distance,
        "use_phase_unwrap": use_phase_unwrap,
        "final_only_propagation": final_only_propagation,
        "fidelity_stop_reached": bool(
            metrics[
                "local_z_corrected_process_fidelity"
            ]
            >= fidelity_stop
        ),
        "baseline_fom": baseline,
        "best_fom": best_fom,
        "improvement": improvement,
        "publication_config": config,
        "config_file": str(config_path),
        "register": {"B0_T":0.45, "n14_logical_mI":[1,0], "n14_unused_leakage_mI":-1,
                     "Azz_MHz":[-2.14,2.281,-1.011], "A_perp_MHz":[0.0,0.240,0.014],
                     "carbon_families":["G","K2"]},
        "n14_mi_config_field_used": False,
        "metrics": pulse_utils.serializable_metrics(
            metrics
        ),
    }

    if gate.startswith("X"):
        metadata.update({"physical_target": gate, "diagonal_frame_target": gate.replace("X","Z"),
                         "analysis_frame":"H_A U_physical H_A", "electron_local_physical_correction":"X",
                         "nuclear_local_physical_corrections":"Z"})

    with (
        outdir / "metrics.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
        )

    print()
    print(
        f"saved controls       : "
        f"{outdir / 'best_controls.npz'}"
    )
    print(
        f"saved metrics        : "
        f"{outdir / 'metrics.json'}"
    )
    print(
        f"run status           : "
        f"{publication_run_status}"
    )

    if best_fom < baseline:
        print(
            "[ok] optimization beat the zero-pulse baseline."
        )
    else:
        print(
            "[warning] optimization did not beat "
            "the zero-pulse baseline."
        )


if __name__ == "__main__":
    main()
