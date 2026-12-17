"""Stage 3: single primary evaluator; frozen reference remains independent."""
from pathlib import Path
import numpy as np
import pytest
from ssir_qoc.models.nv.publication import GATES, nv_publication_objective, evaluate_publication
from ssir_qoc.optimization.objective import PublicationFoM
from ssir_qoc.frames import evaluate_gate, ideal_gate
from ssir_qoc.objectives import apply_publication_weights
from ssir_qoc.replay import replay
from ssir_qoc.campaign import REPRESENTATIVES

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('gate', list(GATES))
@pytest.mark.parametrize('unwrap,periodic', [(False,False),(False,True),(True,False),(True,True)])
def test_all_legacy_diagnostics(gate, unwrap, periodic):
    # Contracting, nondiagonal logical blocks in the NV analysis frames,
    # with many phase wraps. These are mathematical test inputs, not new models.
    rng = np.random.default_rng(2027)
    t = np.linspace(0, 1, 21)
    phase = t[:, None] * rng.uniform(-12, 12, size=(1,16))
    diag = np.exp(1j*phase) * (1 - .2*t[:,None])
    u = np.asarray([np.diag(d) for d in diag])
    noise = rng.normal(size=(16,16)) + 1j*rng.normal(size=(16,16))
    np.fill_diagonal(noise, 0)
    u += .005*t[:,None,None]*noise
    theta = .73
    obj = nv_publication_objective(gate, theta, .8, unwrap=unwrap, periodic_distance=periodic)
    u = obj.frame.to_physical(u)
    old = evaluate_gate(u, gate, target_phase=theta, use_phase_unwrap=unwrap, use_periodic_distance=periodic)
    apply_publication_weights(old, .8)
    new = evaluate_publication(u, gate, obj)
    PublicationFoM._check_reference(new, old)


@pytest.mark.parametrize('gate,seed', [(g,s) for g,seeds in REPRESENTATIVES.items() for s in seeds])
def test_default_replay_no_legacy(gate,seed,monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Legacy evaluator reached from the general default')
    monkeypatch.setattr(PublicationFoM, '_legacy_metrics', forbidden)
    # The independent physical-frame trace in replay is deliberately retained.
    result = replay(ROOT, gate, seed, trajectory=True)
    assert result['objective_backend'] == 'general'
    # Archived metrics may differ at floating-point or serialization precision.
    assert max(result['F_error'], result['FoM_error'], result['max_phase_error']) < 1e-8

    # Independent mathematical comparison in the same environment.
    assert result['physical_frame_error'] < 2e-12


@pytest.mark.parametrize('final_only',[False,True])
def test_one_propagation_one_decomposition(monkeypatch, final_only):
    import ssir_qoc.general.objective as general
    from ssir_qoc.models.nv.register import configure_logical_n_g_k2
    configure_logical_n_g_k2()
    fom = PublicationFoM(physical_gate='XZZZ', target_support='ABCD',
                         delta_e_rad_s=0, use_phase_unwrap=True,
                         final_only_propagation=final_only)
    assert fom.objective_backend == 'general'
    calls = {'propagate':0,'decompose':0}
    target = ideal_gate('XZZZ')
    def prop(*args,**kwargs):
        calls['propagate'] += 1
        return target if final_only else np.stack((np.eye(16),target))
    actual = general.decompose
    def counted(*args,**kwargs):
        calls['decompose'] += 1
        return actual(*args,**kwargs)
    def forbidden(*args,**kwargs):
        raise AssertionError('Legacy evaluator called')
    monkeypatch.setattr(fom, '_legacy_metrics', forbidden)
    monkeypatch.setattr(fom, '_propagate_logical_final' if final_only else '_propagate_logical_trajectory', prop)
    monkeypatch.setattr(general, 'decompose', counted)
    result=fom.get_FoM([np.zeros(2)], [], [np.array([.5e-6,1e-6])])
    assert calls == {'propagate':1,'decompose':1}
    assert result['FoM'] < 1e-24
    assert fom.last_metrics['local_z_corrected_process_fidelity'] == pytest.approx(1., abs=2e-14)
    assert fom.last_metrics['intermediate_diagnostics_available'] is (not final_only)
    assert (fom.last_metrics['minimum_diagonal_return_amplitude'] is None) is final_only
    assert 'legacy_fom_reference' not in fom.last_metrics


def test_reference_comparison_fails_closed():
    with pytest.raises(RuntimeError, match='fidelity'):
        PublicationFoM._check_reference({'fidelity':.99}, {'fidelity':1.})


def test_default_cli_backend():
    pytest.importorskip('quocslib')
    from ssir_qoc.optimization.runner import parse_args
    assert parse_args(['--gate','ZZZI']).objective_backend == 'general'
    assert parse_args(['--gate','ZZZI','--objective-backend','compare']).objective_backend == 'compare'
