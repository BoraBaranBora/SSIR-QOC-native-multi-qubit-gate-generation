"""Public SSIR-QOC API on an original NV pulse; no new optimization."""
from pathlib import Path
import json
import numpy as np
from ssir_qoc import ControlProblem
from ssir_qoc.campaign import run_dir
from ssir_qoc.models.nv.publication import nv_publication_objective
from ssir_qoc.models.nv.register import configure_logical_n_g_k2
from ssir_qoc.models.nv.propagation import NVPropagator


def run():
    root = Path(__file__).resolve().parents[1]
    folder = run_dir(root, 'XZZZ', 199)
    saved = json.loads((folder/'metrics.json').read_text(encoding='utf-8-sig'))
    cfg = saved['publication_config']
    configure_logical_n_g_k2()
    model = NVPropagator(include_eC_mod=cfg['include_eC_mod'])
    objective = nv_publication_objective('XZZZ', saved['target_phase'], cfg['diagonality_weight'])
    problem = ControlProblem(objective, model.propagate)
    with np.load(folder/'best_controls.npz', allow_pickle=False) as data:
        u = problem.propagate(data['pulse_uT'], data['time_grid_s'], float(data['carrier_delta_e_rad_s']))
    selected = objective.frame.support('XZZZ')
    metrics = problem.objective.evaluate(u, target_phases={selected: saved['target_phase']},
                                          correct_local=tuple((i,) for i in range(objective.frame.n)))
    phi = metrics['terminal_supports'][selected]
    f = metrics['representative_fidelity']
    j = metrics['objective']
    ref = saved['metrics']
    np.testing.assert_allclose([j, f, phi], [saved['best_fom'], ref['local_z_corrected_process_fidelity'], ref['terminal_supports']['ABCD']], atol=2e-12, rtol=0)
    print(f'XZZZ seed=199 | J={j:.12g} | F_corr={f:.12f} | phi_ABCD={phi:.12f}')
    print('NV PUBLIC API REPLAY PASSED')
    return metrics


if __name__ == '__main__':
    run()
