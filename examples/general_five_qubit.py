"""Five-qubit analytical example, with no NV or QuOCS dependencies."""
import numpy as np
from ssir_qoc.general import Constraint, SupportObjective


def main():
    objective = SupportObjective.from_pauli_strings({
        'XZIYI': Constraint(0.20, weight=0.5),  # three-body target
        'IIZIZ': Constraint(-0.13, weight=0.7), # two-body target
        'IIIYI': Constraint(0.0, weight=2.0),  # suppress one local term
    })
    frame = objective.frame
    phases = {support: c.phase for support, c in objective.constraints.items()}
    phases[(0,)] = 0.12    # free single-qubit phase
    phases[(1, 2)] = 0.14  # free two-qubit phase
    u = frame.ideal(phases)
    good = objective.evaluate(u)
    print('Analysis frame:', frame.axes)
    print('Qubits:', frame.n)
    print('Constrained supports:', len(objective.constraints))
    print('Free non-global supports:', 2**frame.n-1-len(objective.constraints))
    print('Satisfied objective:', f"{good['objective']:.12e}")
    print('Survival:', f"{good['survival']:.12f}")
    print('Unconstrained phases:', {s:float(good['terminal_supports'][s]) for s in [(0,), (1,2)]})
    phases[(3,)] = 0.1  # violate a zero-phase constraint
    bad = objective.evaluate(frame.ideal(phases))
    expected = 2*(1-np.cos(.2))
    print('Violated objective:', f"{bad['objective']:.12f}")
    print('Analytical expectation:', f'{expected:.12f}')
    assert good['objective'] < 1e-25
    assert abs(bad['objective']-expected) < 1e-12
    print('ANALYTICAL EXAMPLE PASSED')


if __name__ == '__main__':
    main()
