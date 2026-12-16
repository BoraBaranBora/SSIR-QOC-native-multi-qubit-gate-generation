"""General SSIR-QOC mathematical layer, independent of the NV use case."""
from .walsh import (dimension, supports, support_mask, decompose, reconstruct,
                    coefficient_vector, as_support_dict, computational_phases)
from .frames import LocalFrame
from .objective import Constraint, SupportObjective, evaluate_controls

__all__ = ['dimension', 'supports', 'support_mask', 'decompose', 'reconstruct',
           'coefficient_vector', 'as_support_dict', 'computational_phases',
           'LocalFrame', 'Constraint', 'SupportObjective', 'evaluate_controls']

from .control import ControlProblem, SearchResult, bounded_pattern_search, make_quocs_fom
from .dynamics import PiecewiseConstantHamiltonian
__all__ += ['ControlProblem', 'SearchResult', 'bounded_pattern_search', 'make_quocs_fom',
            'PiecewiseConstantHamiltonian']
