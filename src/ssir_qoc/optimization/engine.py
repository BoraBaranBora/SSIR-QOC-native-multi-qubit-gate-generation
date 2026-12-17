"""Shared QuOCS numerical engine, independent of any physical model.

The settings, prescreen and execution sequence are extracted from the v1.0.1
publication runner. QuOCS is imported only when a run is executed.
"""
from __future__ import annotations
import copy
import math
from pathlib import Path
import numpy as np
from . import pulse as pulse_utils

def build_optimizer_settings(
    config: dict,
    *,
    optimization_client_name: str,
    amplitude_limit: float,
    carrier_center: float | None,
    pulse_names: tuple[str, ...] = ("electron_MW_uT",),
    parameter_name: str = "carrier_delta_e_rad_s",
) -> dict:

    duration_s = float(config["duration_us"]) * 1.0e-6
    bins = int(config["bins"])

    envelope = pulse_utils.tukey_window(
        bins,
        alpha=float(config["tukey_alpha"]),
    )

    amplitude_limit_ut = float(amplitude_limit)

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
                    "xatol": float(config.get("xatol", 1.0e-10)),
                    "fatol": float(config.get("fatol", 1.0e-8)),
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
        "parameters": [] if carrier_center is None else [
            {
                "parameter_name": parameter_name,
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

    template = settings["pulses"][0]
    settings["pulses"] = [dict(copy.deepcopy(template), pulse_name=name) for name in pulse_names]
    return settings



def uniform_parameter_prescreen(
    optimizer,
    fom,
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
    target_phases = np.full(samples, np.nan, dtype=float)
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
        if not math.isfinite(value):
            raise ValueError("Nonfinite prescreen objective")
        metrics = fom.get_last_metrics()

        candidate_vectors[sample_index] = x
        fom_values[sample_index] = value
        fidelities[sample_index] = float(
            metrics.get("local_z_corrected_process_fidelity", metrics.get("representative_fidelity", np.nan))
        )
        target_phases[sample_index] = float(
            metrics["terminal_supports"].get(getattr(fom, "target_support", None), np.nan)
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
        f"phi{getattr(fom, 'target_support', None)}="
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



def execute_dcrab(settings, fom, *, initialization_samples, seed, outdir, fidelity_stop):
    """Run the same seeded prescreen and direct search as the NV publication."""
    from quocslib.Optimizer import Optimizer

    optimizer = Optimizer(
        settings,
        fom,
    )

    # dCRAB selects its random Fourier basis immediately before _dsm_build.
    # Wrap that first direct-search build so the prescreen is evaluated on
    # exactly the same basis that CMA-ES will optimize.
    original_dsm_build = optimizer.opt_alg_obj._dsm_build
    prescreen_summary = {}
    initialized = False

    def prescreened_dsm_build():
        nonlocal initialized
        if not initialized:
            if initialization_samples:
                prescreen_summary.update(
                    uniform_parameter_prescreen(
                        optimizer, fom, samples=initialization_samples,
                        seed=seed, outdir=outdir,
                    )
                )
            initialized = True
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
    if not initialized:
        raise RuntimeError("QuOCS did not initialize a direct search")
    return optimizer, prescreen_summary
