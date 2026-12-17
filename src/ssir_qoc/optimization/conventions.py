"""Optional exact native-unit bridge for previously calibrated propagators."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class NativeControlAdapter:
    raw_propagate: object
    amplitude_limit: object
    carrier_center_rad_s: float
    model_id: str
    pulse_name: str = 'electron_MW_uT'
    amplitude_unit: str = 'uT'

    def __call__(self, pulse_mhz, bin_edges_us, carrier_mhz):
        # Public waveform convention. The backend can bypass conversion for
        # the historical calibrated model and retain its native numbers exactly.
        pulse = np.asarray(pulse_mhz, dtype=float)
        grid = np.linspace(0, float(bin_edges_us[-1])*1e-6, len(pulse))
        return self.raw_propagate(pulse*self.amplitude_limit(1.0), grid,
                                  float(carrier_mhz)*2*np.pi*1e6)
