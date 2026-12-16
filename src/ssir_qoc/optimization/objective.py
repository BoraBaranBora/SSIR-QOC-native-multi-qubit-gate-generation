"""Publication objective: support costs, free local phases, order weights.
No QuOCS dependency is required to evaluate a saved pulse.
"""
import math
from typing import Optional
import numpy as np
from ..models.nv.publication import GATES, TARGET_PHASE, evaluate_publication, nv_publication_objective
from ..models.nv import hamiltonian as nv
from ..models.nv.register import spectrum_center_detuning
from ..models.nv.propagation import NVPropagator

class PublicationFoM(NVPropagator):
    def __init__(
        self,
        *,
        target_support: str = "ABCD",
        physical_gate: str,
        target_phase: float = TARGET_PHASE,
        delta_e_rad_s: Optional[float] = None,
        n14_mI: int = +1,  # retained only for runner compatibility
        diagonality_weight: float = 1.0,
        optimize_carrier: bool = False,
        include_eC_mod: bool = True,
        use_periodic_distance: bool = True,
        use_phase_unwrap: bool = True,
        final_only_propagation: bool = False,
        objective_backend: str = "general",
    ):
        if diagonality_weight < 0.0:
            raise ValueError(
                "diagonality_weight must be nonnegative."
            )

        self.physical_gate = physical_gate
        if GATES[physical_gate] != target_support:
            raise ValueError("Gate/support mismatch")
        self.target_support = target_support
        self.target_phase = float(target_phase)

        if not math.isfinite(self.target_phase):
            raise ValueError("target_phase must be finite.")

        # 14N is logical here; there is no fixed mI block.
        self.n14_mI = None
        self.mI_block = None

        pc = nv.get_precomp()

        if int(pc["N_C"]) != 2:
            raise ValueError(
                "Expected active carbons G and K2 only."
            )

        super().__init__(include_eC_mod=include_eC_mod)

        self.delta_e_rad_s = (
            spectrum_center_detuning()
            if delta_e_rad_s is None
            else float(delta_e_rad_s)
        )

        self.diagonality_weight = float(
            diagonality_weight
        )
        self.optimize_carrier = bool(optimize_carrier)
        self.include_eC_mod = bool(include_eC_mod)
        self.use_periodic_distance = bool(
            use_periodic_distance
        )
        self.final_only_propagation = bool(
            final_only_propagation
        )

        self.use_phase_unwrap = (
            False
            if self.final_only_propagation
            else bool(use_phase_unwrap)
        )

        if objective_backend not in ("legacy", "general", "compare"):
            raise ValueError("Unknown objective backend")
        self.objective_backend = objective_backend
        self.general_objective = (
            nv_publication_objective(physical_gate, self.target_phase,
                                     self.diagonality_weight, unwrap=self.use_phase_unwrap,
                                     periodic_distance=self.use_periodic_distance)
            if objective_backend != "legacy" else None
        )
        self.last_metrics = None
        self.last_logical_final = None
        self.last_delta_e_rad_s = (
            self.delta_e_rad_s
        )
        self.evaluation_count = 0

    def _carrier_from_parameters(self, parameters) -> float:
        if self.optimize_carrier:
            if len(parameters) != 1:
                raise ValueError(
                    "optimize_carrier=True expects exactly one scalar "
                    "QuOCS parameter."
                )
            return float(
                np.asarray(parameters[0]).reshape(())
            )

        if len(parameters) != 0:
            raise ValueError(
                "Fixed-carrier FoM expects no scalar parameters."
            )

        return float(self.delta_e_rad_s)

    def get_FoM(
        self,
        pulses: list = [],
        parameters: list = [],
        timegrids: list = [],
    ) -> dict:
        """Return the scalar FoM expected by QuOCS."""
        if len(pulses) != 1:
            raise ValueError(
                "Expected exactly one electron-MW pulse."
            )

        if len(timegrids) != 1:
            raise ValueError(
                "Expected exactly one QuOCS time grid."
            )

        carrier = self._carrier_from_parameters(parameters)

        if self.final_only_propagation:
            logical_final = self._propagate_logical_final(
                pulses[0],
                timegrids[0],
                delta_e_rad_s=carrier,
            )
            physical_input = logical_final[np.newaxis, :, :]
        else:
            physical_input = self._propagate_logical_trajectory(
                pulses[0], timegrids[0], delta_e_rad_s=carrier)
            logical_final = physical_input[-1]

        if self.objective_backend == "legacy":
            metrics = self._legacy_metrics(physical_input)
        else:
            metrics = evaluate_publication(physical_input, self.physical_gate,
                                           self.general_objective)
            if self.objective_backend == "compare":
                legacy = self._legacy_metrics(physical_input)
                self._check_reference(metrics, legacy)
                metrics["legacy_fom_reference"] = legacy["quocs_objective"]
        metrics["objective_backend"] = self.objective_backend
        metrics["intermediate_diagnostics_available"] = not self.final_only_propagation
        if self.final_only_propagation:
            metrics["minimum_diagonal_return_amplitude"] = None

        if self.physical_gate.startswith("X"):
            metrics['analysis_frame'] = 'electron_Hadamard'
            metrics['physical_target'] = self.physical_gate
        metrics["final_only_propagation"] = self.final_only_propagation

        total = metrics["quocs_objective"]
        metrics["diagonality_weight"] = self.diagonality_weight
        metrics["delta_e_rad_s"] = float(carrier)
        metrics["delta_e_mhz"] = float(
            carrier / (2.0 * np.pi * 1.0e6)
        )

        self.last_metrics = metrics
        self.last_logical_final = np.asarray(
            logical_final,
            dtype=np.complex128,
        ).copy()
        self.last_delta_e_rad_s = float(carrier)
        self.evaluation_count += 1

        return {"FoM": float(total)}

    def get_last_metrics(self):
        return self.last_metrics

    def _legacy_metrics(self, physical_input):
        """Only called in explicit legacy or compare mode."""
        from ..frames import evaluate_gate
        from ..objectives import apply_publication_weights
        metrics = evaluate_gate(physical_input, gate=self.physical_gate,
                                target_phase=self.target_phase,
                                use_periodic_distance=self.use_periodic_distance,
                                use_phase_unwrap=self.use_phase_unwrap)
        apply_publication_weights(metrics, self.diagonality_weight)
        return metrics

    @staticmethod
    def _check_reference(general, legacy):
        """Check every original diagnostic, including fidelity and trajectories."""
        def check(a, b, key):
            if isinstance(b, dict):
                if a.keys() != b.keys():
                    raise RuntimeError(f"General/legacy metric keys mismatch: {key}")
                for k, v in b.items():
                    check(a[k], v, f"{key}.{k}")
            elif isinstance(b, (str, bool)):
                if a != b:
                    raise RuntimeError(f"General/legacy metric mismatch: {key}")
            elif not np.allclose(a, b, rtol=0, atol=2e-12):
                raise RuntimeError(f"General/legacy metric mismatch: {key}")
        check(general, legacy, "metrics")
