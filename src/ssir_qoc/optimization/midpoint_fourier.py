"""QuOCS Fourier basis evaluated at physical propagation-bin midpoints."""

import numpy as np
from quocslib.pulses.basis.Fourier import Fourier


class MidpointFourier(Fourier):
    """Fourier dCRAB basis sampled at (k+1/2)T/N."""

    def _get_shaped_pulse(self) -> np.ndarray:
        pulse = np.zeros(
            self.bins_number,
            dtype=float,
        )

        T = float(self.final_time)

        # These are exactly the times at which the propagator
        # interprets the piecewise-constant amplitudes.
        t = (
            np.arange(
                self.bins_number,
                dtype=float,
            )
            + 0.5
        ) * T / self.bins_number

        x = self.optimized_control_parameters
        w = self.super_parameter_distribution_obj.w

        for k in range(
            self.super_parameter_number
        ):
            pulse += (
                x[2 * k]
                * np.sin(
                    2.0 * np.pi * w[k] * t / T
                )
                + x[2 * k + 1]
                * np.cos(
                    2.0 * np.pi * w[k] * t / T
                )
            )

        return pulse
