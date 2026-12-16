"""Original midpoint, piecewise-constant logical-column propagation."""
import numpy as np
import torch
from . import hamiltonian as nv
from .projector import logical_projector

class NVPropagator:
    def __init__(self, *, include_eC_mod=True):
        self.P = logical_projector(nv.get_precomp())
        self.include_eC_mod = bool(include_eC_mod)

    def propagate(self, pulse_uT, time_grid_s, carrier_delta_e_rad_s, *, trajectory=False):
        """Public adapter for the original uniform-midpoint publication model.

        Configure the NV register before construction. time_grid_s contains
        the original QuOCS grid linspace(0,T,bins). Physical bins have
        duration T/bins and amplitudes are evaluated at their midpoints.
        The returned block is in the physical logical frame, before analysis.
        This method does not impose optimizer amplitude/bandwidth constraints.
        """
        if any(np.iscomplexobj(x) for x in (pulse_uT, time_grid_s, carrier_delta_e_rad_s)):
            raise ValueError('Expected real control amplitudes, times and carrier')
        pulse, grid = np.asarray(pulse_uT, dtype=float), np.asarray(time_grid_s, dtype=float)
        carrier = np.asarray(carrier_delta_e_rad_s, dtype=float)
        if pulse.ndim != 1 or grid.shape != pulse.shape or pulse.size < 2 or carrier.ndim != 0:
            raise ValueError('Expected equal-length one-dimensional pulse/grid and scalar carrier')
        if not np.isfinite(pulse).all() or not np.isfinite(grid).all() or not np.isfinite(carrier):
            raise ValueError('Expected finite controls')
        if grid[-1] <= 0 or not np.allclose(grid / grid[-1], np.linspace(0., 1., len(grid)), atol=1e-12, rtol=0):
            raise ValueError('Expected original uniform QuOCS grid from zero to positive T')
        fn = self._propagate_logical_trajectory if trajectory else self._propagate_logical_final
        return fn(pulse, grid, float(carrier))

    def _propagate_logical_trajectory(
        self,
        pulse,
        time_grid,
        delta_e_rad_s: float,
    ) -> np.ndarray:
        """Propagate 16 logical columns using QuOCS bin semantics."""
        pulse = np.asarray(pulse, dtype=float).reshape(-1)
        time_grid = np.asarray(time_grid, dtype=float).reshape(-1)

        if pulse.size < 2:
            raise ValueError("Pulse must contain at least two bins.")

        if pulse.size != time_grid.size:
            raise ValueError(
                "QuOCS pulse/time-grid size mismatch: "
                f"{pulse.size} vs {time_grid.size}."
            )

        final_time = float(time_grid[-1])
        if final_time <= 0.0:
            raise ValueError("Final time must be positive.")

        dt = final_time / pulse.size
        P = self.P
        columns = P.conj().T.clone()

        trajectory = [
            torch.eye(
                16,
                dtype=nv.dtype,
                device=nv.device,
            ).cpu().numpy()
        ]

        zero_rf = torch.zeros(
            (),
            dtype=torch.float64,
            device=nv.device,
        )

        pc = nv.get_precomp()

        with torch.no_grad():
            for k, amplitude_uT in enumerate(pulse):
                t_mid = (k + 0.5) * dt

                mw = torch.as_tensor(
                    float(amplitude_uT),
                    dtype=torch.float64,
                    device=nv.device,
                )

                U_step = nv.get_U_RWA_multi(
                    [mw, zero_rf],
                    dt,
                    t_mid,
                    Delta_e=float(delta_e_rad_s),
                    omega_RF=None,
                    pc=pc,
                    include_eC_mod=self.include_eC_mod,
                )

                columns = U_step @ columns
                trajectory.append(
                    (P @ columns)
                    .detach()
                    .cpu()
                    .numpy()
                )

        return np.asarray(
            trajectory,
            dtype=np.complex128,
        )

    def _propagate_logical_final(
        self,
        pulse,
        time_grid,
        delta_e_rad_s: float,
    ) -> np.ndarray:
        """Propagate to the final logical block without storing a trajectory."""
        pulse = np.asarray(pulse, dtype=float).reshape(-1)
        time_grid = np.asarray(time_grid, dtype=float).reshape(-1)

        if pulse.size < 2:
            raise ValueError("Pulse must contain at least two bins.")

        if pulse.size != time_grid.size:
            raise ValueError(
                "QuOCS pulse/time-grid size mismatch: "
                f"{pulse.size} vs {time_grid.size}."
            )

        final_time = float(time_grid[-1])
        if final_time <= 0.0:
            raise ValueError("Final time must be positive.")

        dt = final_time / pulse.size
        P = self.P
        columns = P.conj().T.clone()

        zero_rf = torch.zeros(
            (),
            dtype=torch.float64,
            device=nv.device,
        )
        pc = nv.get_precomp()

        with torch.no_grad():
            for k, amplitude_uT in enumerate(pulse):
                t_mid = (k + 0.5) * dt

                mw = torch.as_tensor(
                    float(amplitude_uT),
                    dtype=torch.float64,
                    device=nv.device,
                )

                U_step = nv.get_U_RWA_multi(
                    [mw, zero_rf],
                    dt,
                    t_mid,
                    Delta_e=float(delta_e_rad_s),
                    omega_RF=None,
                    pc=pc,
                    include_eC_mod=self.include_eC_mod,
                )
                columns = U_step @ columns

            logical_final = (
                P @ columns
            ).detach().cpu().numpy()

        return np.asarray(
            logical_final,
            dtype=np.complex128,
        )
