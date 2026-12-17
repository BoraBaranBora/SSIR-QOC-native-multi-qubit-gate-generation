"""NV-register publication as an application of the same configured API."""
import argparse
from ssir_qoc import ControlProblem
from ssir_qoc.models.nv.publication import publication_propagator, nv_publication_objective, GATES
from ssir_qoc.presets import nv_register_publication


def run(gate='ZZZZ', seed=11, output_dir='runs/nv_register_publication', smoke=False, budget=None, prescreen=None):
    # Physical model
    propagate = publication_propagator()
    # Interaction objective
    objective = nv_publication_objective(gate)
    # Optimization configuration
    config = nv_register_publication()
    if smoke:
        config = config.with_overrides(initialization_samples=8,max_evaluations=64)
    if budget is not None:
        config = config.with_overrides(max_evaluations=budget)
    if prescreen is not None:
        config = config.with_overrides(initialization_samples=prescreen)
    # Control problem
    problem = ControlProblem(objective=objective,propagate=propagate,config=config)
    # Optimization
    result = problem.optimize(seed=seed,output_dir=output_dir)
    print('Final objective:',result.objective)
    print('Corrected fidelity:',result.metrics['representative_fidelity'])
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate',choices=GATES,default='ZZZZ')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--out',default='runs/nv_register_publication')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--budget',type=int)
    p.add_argument('--prescreen',type=int)
    a=p.parse_args(); run(a.gate,a.seed,a.out,a.smoke,a.budget,a.prescreen)
