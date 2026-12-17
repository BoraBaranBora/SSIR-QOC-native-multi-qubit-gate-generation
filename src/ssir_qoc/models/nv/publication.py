"""Physical use-case conventions and result-schema adapter, not SSIR mathematics."""
import math
import numpy as np
from ...general import LocalFrame, Constraint, SupportObjective, supports, as_support_dict

QUBITS = 'ABCD'
GATES = {'ZZZI':'ABC', 'ZZIZ':'ABD', 'ZIZZ':'ACD', 'ZZZZ':'ABCD', 'XZZI':'ABC', 'XZZZ':'ABCD'}
TARGET_PHASE = math.pi / 4
PAIRWISE_WEIGHT, TRIPARTITE_WEIGHT, FOUR_BODY_WEIGHT = .20, .50, .70
WEIGHTS = {2: PAIRWISE_WEIGHT, 3: TRIPARTITE_WEIGHT, 4: FOUR_BODY_WEIGHT}


def name(support):
    return ''.join(QUBITS[i] for i in support) or 'global'


NONLOCAL_SUPPORTS = tuple(name(s) for s in supports(4) if len(s) >= 2)


def named(values):
    return {name(s): v for s, v in values.items()}


def nv_publication_objective(gate, theta=TARGET_PHASE, diagonality_weight=1., *,
                             unwrap=False, periodic_distance=False):
    if gate not in GATES:
        raise ValueError(f'Unsupported NV publication gate {gate}')
    frame = LocalFrame.from_pauli_strings([gate])
    selected = frame.support(gate)
    constraints = {s: Constraint(theta if s == selected else 0., WEIGHTS[len(s)])
                   for s in supports(frame.n) if len(s) >= 2}
    return SupportObjective(frame, constraints, diagonality_weight=diagonality_weight,
                            unwrap=unwrap, periodic_distance=periodic_distance)


def evaluate_publication(propagator, gate, objective):
    """One generic evaluation; translate its results into the historic NV schema.

    This is formatting and use-case policy only. The interaction objective,
    phase coordinates, representative fidelity and physical diagnostics are
    computed by the general mathematical layer, not by the legacy evaluator.
    """
    selected = objective.frame.support(gate)
    target = name(selected)
    theta = objective.constraints[selected].phase
    g = objective.evaluate(propagator, target_phases={selected: theta},
                           correct_local=tuple((i,) for i in range(4)))
    terminal = {k: float(v) for k,v in named(g['terminal_supports']).items()}
    distances = named(g['support_distances'])
    suppressed = {s: abs(v) for s,v in distances.items() if s != target}
    pairs = {s:v for s,v in suppressed.items() if len(s)==2}
    triples = {s:v for s,v in suppressed.items() if len(s)==3}
    coefficients = np.atleast_2d(g['coefficients'])
    return {
        'target_support': target, 'target_phase': theta,
        'objective': g['interaction_objective'],
        'interaction_objective': g['interaction_objective'],
        'quocs_objective': g['objective'],
        'support_cost_terms': named(g['support_cost_terms']),
        'support_distances': distances,
        'use_periodic_distance': objective.periodic_distance,
        'use_phase_unwrap': objective.unwrap,
        'terminal_supports': terminal,
        'support_trajectories': named(as_support_dict(coefficients)),
        'suppressed_support_errors': suppressed,
        'max_suppressed_support_error': max(suppressed.values(), default=0.),
        'pairwise_support_errors': pairs,
        'max_pairwise_support_error': max(pairs.values(), default=0.),
        'competing_tripartite_support_errors': triples,
        'max_competing_tripartite_support_error': max(triples.values(), default=0.),
        'four_body_support_error': suppressed.get('ABCD', 0.),
        'target_support_error': abs(distances[target]),
        'target_tripartite_phase_error': abs(distances[target]),
        'local_z_corrected_process_fidelity': g['representative_fidelity'],
        'survival': g['survival'], 'leakage': g['leakage'],
        'diagonality_error': g['diagonality_error'],
        'unitarity_error': g['unitarity_error'],
        'minimum_diagonal_return_amplitude': g['minimum_diagonal_return_amplitude'],
        'terminal_diagonal_return_amplitudes': g['terminal_diagonal_return_amplitudes'],
        'pairwise_weight_per_support': PAIRWISE_WEIGHT,
        'tripartite_weight_per_support': TRIPARTITE_WEIGHT,
        'four_body_weight': FOUR_BODY_WEIGHT,
    }

# Additional physical targets, identical general objective.
assert GATES['ZZIZ']=='ABD' and GATES['ZIZZ']=='ACD'
assert 'XZIZ' not in GATES and 'XIZZ' not in GATES
GATES.update({'XZIZ':'ABD','XIZZ':'ACD'})


def publication_propagator():
    """Original publication physical model, with the exact native-unit bridge.

    This configures global NV register state; use separate processes for runs
    with different NV registers, just as in v1.0.1.
    """
    from .register import configure_logical_n_g_k2, spectrum_center_detuning
    from .propagation import NVPropagator
    from ...optimization.pulse import rabi_mhz_to_field_ut
    from ...optimization.conventions import NativeControlAdapter
    configure_logical_n_g_k2()
    model = NVPropagator(include_eC_mod=True)
    return NativeControlAdapter(model.propagate, rabi_mhz_to_field_ut,
                                spectrum_center_detuning(1),
                                'nv_first_order_mean_corrected_n14_v1')
