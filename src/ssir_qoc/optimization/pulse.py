import math
import numpy as np

def tukey_window(n: int, alpha: float = 0.15) -> np.ndarray:
    x = (np.arange(n, dtype=float) + 0.5) / n

    if alpha <= 0.0:
        return np.ones(n, dtype=float)

    if alpha >= 1.0:
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * x))

    window = np.ones(n, dtype=float)
    first = x < alpha / 2.0
    last = x > 1.0 - alpha / 2.0

    window[first] = 0.5 * (
        1.0
        + np.cos(
            np.pi * (2.0 * x[first] / alpha - 1.0)
        )
    )

    window[last] = 0.5 * (
        1.0
        + np.cos(
            np.pi
            * (
                2.0 * x[last] / alpha
                - 2.0 / alpha
                + 1.0
            )
        )
    )

    return window

def rabi_mhz_to_field_ut(max_rabi_mhz: float) -> float:
    from ..models.nv import hamiltonian as nv
    value = float(max_rabi_mhz)
    if value <= 0.0:
        raise ValueError("--max-rabi-mhz must be positive.")

    return (
        value
        * math.sqrt(2.0)
        * 1.0e6
        / float(nv.gamma_e_MHz_per_T)
    )

def serializable_metrics(metrics: dict) -> dict:
    out = {}

    for key, value in metrics.items():
        if key == "support_trajectories":
            continue

        if isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif isinstance(value, dict):
            out[key] = {
                str(k): (
                    float(v)
                    if isinstance(v, (float, int, np.floating, np.integer))
                    else v
                )
                for k, v in value.items()
            }
        elif isinstance(value, (float, int, np.floating, np.integer)):
            out[key] = float(value)
        else:
            out[key] = value

    return out

