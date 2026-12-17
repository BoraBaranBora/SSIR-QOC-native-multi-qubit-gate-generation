"""Complete user-defined system; use --smoke for a short integration run."""
import argparse
import numpy as np
from scipy.linalg import expm
from ssir_qoc import Constraint, SupportObjective, OptimizationConfig, ControlProblem

# Physical model (angular frequencies in rad/us)
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
H_drift = 2*np.pi*(0.10*np.kron(Z,I) + 0.15*np.kron(I,Z) + 0.05*np.kron(Z,Z))
H_control = np.pi*np.kron(X,I)
H_carrier = np.pi*np.kron(Z,I)


def propagate(pulse_mhz, bin_edges_us, carrier_mhz):
    U = np.eye(4,dtype=complex)
    for amplitude, dt in zip(pulse_mhz,np.diff(bin_edges_us)):
        H = H_drift + amplitude*H_control + carrier_mhz*H_carrier
        U = expm(-1j*H*dt) @ U
    return U


def run(seed=11, output_dir='runs/custom_system', smoke=False):
    # Interaction objective
    objective = SupportObjective.from_pauli_strings({'ZZ': Constraint(np.pi/4,weight=1.0)})
    # Optimization configuration
    config = OptimizationConfig(duration_us=10.0,bins=361,parametrization='crab',
        basis_vectors=20,bandwidth_mhz=(0.1,3.0),max_rabi_mhz=0.75,tukey_alpha=0.15,
        initialization_samples=200,optimizer='cmaes',max_evaluations=50000)
    if smoke:
        config = config.with_overrides(bins=41,basis_vectors=4,initialization_samples=8,max_evaluations=64)
    # Control problem
    problem = ControlProblem(objective=objective,propagate=propagate,config=config)
    # Optimization
    result = problem.optimize(seed=seed,output_dir=output_dir,model_id='example_two_qubit_v1')
    print('Final objective:',result.objective)
    print('Interaction phases:',result.metrics['terminal_supports'])
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--out',default='runs/custom_system')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args(); run(a.seed,a.out,a.smoke)
