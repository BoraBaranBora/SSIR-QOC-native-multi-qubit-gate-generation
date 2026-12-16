"""Synthetic optimization; target interactions explicitly present in model."""
import argparse
import numpy as np
from ssir_qoc.general import (Constraint, SupportObjective, ControlProblem,
    PiecewiseConstantHamiltonian, bounded_pattern_search, coefficient_vector, reconstruct)

def run(n):
    if n < 2: raise ValueError('Example requires at least two qubits')
    axes = ('XYZ'*n)[:n]
    local = axes[0]+'I'*(n-1)
    objective = SupportObjective.from_pauli_strings({axes:Constraint(.45),local:Constraint(-.17,.7)})
    frame = objective.frame
    def pauli(s):
        return frame.to_physical(np.diag(reconstruct(coefficient_vector(n,{frame.support(s):1.}))))
    model = PiecewiseConstantHamiltonian(np.zeros((2**n,2**n)),[pauli(axes),pauli(local)])
    problem = ControlProblem(objective,lambda x: model.propagate(x[None,:],[0.,1.]))
    x0 = np.zeros(2)
    initial = problem.loss(x0)
    result = bounded_pattern_search(problem,x0,[(-1,1)]*2,max_evaluations=180)
    replay = problem.loss(result.x)
    print(f'N={n}: initial={initial:.9f}, best={result.objective:.3e}, replay={replay:.3e}, evaluations={result.evaluations}, controls={result.x}')
    assert result.objective < 1e-10 and abs(replay-result.objective)<1e-13
    assert result.evaluations <= 180
    return result

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qubits',nargs='+',type=int,default=[2,3,5])
    for n in p.parse_args().qubits: run(n)
    print('GENERAL CONTROL OPTIMIZATION PASSED')
