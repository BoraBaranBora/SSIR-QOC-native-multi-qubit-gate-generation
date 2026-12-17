"""Hardware- and register-size-independent control evaluation and search.

The model maps caller-defined controls to a physical logical block or trajectory.
All control units, bounds and pulse parameterization belong to the caller.
"""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
from .objective import SupportObjective


@dataclass(frozen=True)
class ControlProblem:
    objective: SupportObjective
    propagate: object
    config: object = None

    def __post_init__(self):
        if not isinstance(self.objective, SupportObjective) or not callable(self.propagate):
            raise TypeError('Expected SupportObjective and callable propagator')
        if self.config is not None:
            from ..optimization.config import OptimizationConfig
            if not isinstance(self.config, OptimizationConfig):
                raise TypeError('Expected OptimizationConfig')

    def evaluate(self, *args, **kwargs):
        result = self.objective.evaluate(self.propagate(*args, **kwargs))
        if not np.isfinite(result['objective']):
            raise ValueError('Nonfinite control objective')
        return result

    def loss(self, *args, **kwargs):
        return float(self.evaluate(*args, **kwargs)['objective'])


    def optimize(self, initial_controls=None, bounds=None, *, optimizer=None, **kwargs):
        """Execute a configured CRAB/CMA-ES run or the legacy reference interface.

        Configured propagators receive (pulse_mhz, bin_edges_us, carrier_mhz).
        Old explicit-vector pattern search and callable adapters remain supported.
        """
        if self.config is not None and optimizer in (None, 'cmaes'):
            if initial_controls is not None or bounds is not None:
                raise TypeError('Configured optimization takes its bounds from config')
            from ..optimization.api import optimize_configured
            return optimize_configured(self, **kwargs)
        if optimizer is None:
            optimizer = 'pattern_search'
        if callable(optimizer):
            return optimizer(self, initial_controls, bounds, **kwargs)
        if optimizer == 'pattern_search':
            return bounded_pattern_search(self, initial_controls, bounds, **kwargs)
        raise ValueError('Unknown optimizer; use a configured CMA-ES run, pattern_search, or a callable')


@dataclass(frozen=True)
class SearchResult:
    x: np.ndarray
    objective: float
    metrics: dict
    evaluations: int
    history: tuple
    termination: str


def bounded_pattern_search(problem, x0, bounds, *, max_evaluations=500,
                           initial_step=0.25, step_tolerance=1e-6):
    """Deterministic bounded coordinate search; a small reference optimizer.

    Coordinates are normalized to [0,1] using finite caller-supplied bounds.
    Budget includes the initial evaluation. No extra final evaluation is made.
    History contains (evaluation, current loss, best loss) for every call.
    This is not dCRAB/CMA-ES and makes no global convergence guarantee.
    """
    if not isinstance(problem, ControlProblem):
        raise TypeError('Expected ControlProblem')
    if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, Integral) or max_evaluations < 1:
        raise ValueError('max_evaluations must be a positive integer')
    if not 0 < step_tolerance < initial_step <= 1:
        raise ValueError('Require 0 < step_tolerance < initial_step <= 1')
    x0 = np.asarray(x0, dtype=float)
    b = np.asarray(bounds, dtype=float)
    if x0.ndim != 1 or not x0.size or b.shape != (x0.size, 2):
        raise ValueError('Expected vector x0 and one (lower,upper) pair per parameter')
    low, high = b.T
    span = high - low
    if not np.isfinite(x0).all() or not np.isfinite(b).all() or not np.isfinite(span).all() or np.any(span <= 0) or np.any(x0 < low) or np.any(x0 > high):
        raise ValueError('Require finite nondegenerate bounds and feasible x0')
    y = (x0 - low) / span
    history = []
    best = float('inf')
    best_x = None
    best_metrics = None

    def evaluate(z):
        nonlocal best, best_x, best_metrics
        x = np.clip(low + span*z, low, high)
        m = problem.evaluate(x.copy())
        val = float(m['objective'])
        if val < best:
            best, best_x, best_metrics = val, x.copy(), m
        history.append((len(history)+1, val, best))
        return val

    evaluate(y)
    step = float(initial_step)
    while len(history) < max_evaluations and step > step_tolerance:
        improved = False
        for i in range(y.size):
            for sign in (-1, 1):
                if len(history) >= max_evaluations:
                    break
                z = y.copy()
                z[i] = np.clip(z[i] + sign*step, 0, 1)
                if np.array_equal(z, y):
                    continue
                old = best
                if evaluate(z) < old:
                    y = z
                    improved = True
            if len(history) >= max_evaluations:
                break
        if not improved:
            step *= 0.5
    return SearchResult(best_x, best, best_metrics, len(history), tuple(history),
                        'evaluation_budget' if len(history) >= max_evaluations else 'step_tolerance')


def make_quocs_fom(problem):
    """Optional QuOCS AbstractFoM adapter, imported only when requested.

    The propagator must accept keyword arguments pulses, parameters, timegrids.
    QuOCS configuration, basis functions and physical constraints are external.
    """
    from quocslib.utils.AbstractFoM import AbstractFoM

    class GeneralFoM(AbstractFoM):
        def __init__(self):
            self.last_metrics = None
            self.evaluation_count = 0

        def get_FoM(self, pulses=None, parameters=None, timegrids=None):
            self.last_metrics = problem.evaluate(
                pulses=[] if pulses is None else pulses,
                parameters=[] if parameters is None else parameters,
                timegrids=[] if timegrids is None else timegrids)
            self.evaluation_count += 1
            return {'FoM': float(self.last_metrics['objective'])}

    return GeneralFoM()
