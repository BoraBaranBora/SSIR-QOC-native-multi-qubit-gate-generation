"""Support-selective interaction-resolved quantum optimal control.

The public mathematical/control API imports no NV model or optimizer backend.
"""
from .general import (
    Constraint, SupportObjective, LocalFrame, ControlProblem, SearchResult,
    bounded_pattern_search, make_quocs_fom, evaluate_controls,
    PiecewiseConstantHamiltonian, dimension, supports, support_mask,
    decompose, reconstruct, coefficient_vector, as_support_dict, computational_phases,
)

__all__ = [
    'Constraint', 'SupportObjective', 'LocalFrame', 'ControlProblem', 'SearchResult',
    'bounded_pattern_search', 'make_quocs_fom', 'evaluate_controls',
    'PiecewiseConstantHamiltonian', 'dimension', 'supports', 'support_mask',
    'decompose', 'reconstruct', 'coefficient_vector', 'as_support_dict', 'computational_phases',
]

from .optimization.config import OptimizationConfig
__all__ += ['OptimizationConfig']

from .optimization.api import OptimizationResult
__all__ += ['OptimizationResult']
