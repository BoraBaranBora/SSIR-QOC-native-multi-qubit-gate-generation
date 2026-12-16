"""General core tests and regression against the frozen NV publication path."""
import json
from pathlib import Path
import numpy as np
import pytest
from ssir_qoc.general import (LocalFrame, Constraint, SupportObjective, supports,
    support_mask, decompose, reconstruct, as_support_dict, coefficient_vector,
    evaluate_controls)
from ssir_qoc.frames import GATES, ideal_gate, evaluate_gate
from ssir_qoc.metrics import SUPPORT_VECTORS
from ssir_qoc.objectives import apply_publication_weights
from ssir_qoc.campaign import REPRESENTATIVES, run_dir

ROOT = Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('n', [1, 2, 3, 4, 5, 8, 12])
def test_walsh_roundtrip(n):
    x = np.random.default_rng(n).normal(size=(3, 2**n))
    np.testing.assert_allclose(reconstruct(decompose(x)), x, atol=3e-14, rtol=0)


def test_msb_support_order():
    p = reconstruct(coefficient_vector(3, {(0,): 1., (1, 2): .2}))
    expected = np.array([(-1)**((i >> 2) & 1) + .2*(-1)**((i & 1)+((i >> 1)&1)) for i in range(8)])
    np.testing.assert_allclose(p, expected, atol=1e-15, rtol=0)
    assert support_mask((0,), 3) == 4
    assert len(supports(5)) == 32


def test_walsh_against_direct_sum():
    p = np.random.default_rng(42).normal(size=(5,16))
    c = as_support_dict(decompose(p))
    for key, vector in SUPPORT_VECTORS.items():
        support = () if key == 'global' else tuple('ABCD'.index(q) for q in key)
        np.testing.assert_allclose(c[support], p @ vector/16, atol=1e-15, rtol=0)

@pytest.mark.parametrize('pauli', ['X','Y','Z','XYZ','YIXZ','ZZZZZ'])
def test_physical_frames(pauli):
    matrices = {'X': [[0,1],[1,0]], 'Y': [[0,-1j],[1j,0]], 'Z': [[1,0],[0,-1]], 'I': np.eye(2)}
    p = np.ones((1,1), dtype=complex)
    for c in pauli:
        p = np.kron(p, matrices[c])
    frame = LocalFrame.from_pauli_strings([pauli])
    theta = .31
    u = np.cos(theta)*np.eye(len(p))+1j*np.sin(theta)*p
    np.testing.assert_allclose(frame.ideal({frame.support(pauli):theta}), u, atol=3e-15, rtol=0)
    np.testing.assert_allclose(frame.to_physical(frame.to_analysis(u)), u, atol=5e-15, rtol=0)


def test_no_common_local_frame():
    with pytest.raises(ValueError): LocalFrame.from_pauli_strings(['XX','ZZ'])
    with pytest.raises(ValueError): LocalFrame.from_pauli_strings(['XI','YI'])
    with pytest.raises(ValueError): LocalFrame('ZX').support('ZY')


def test_multitarget_free_and_suppressed():
    obj = SupportObjective.from_pauli_strings({'XZIYI': Constraint(.2,.5), 'IIIYI':Constraint(0.,2.), 'IIZIZ':Constraint(-.13, .7)})
    frame = obj.frame
    p = {frame.support('XZIYI'):.2, frame.support('IIZIZ'):-.13, (0,):.12, (1,2):.14}
    u = frame.ideal(p)
    assert obj.evaluate(u)['objective'] < 1e-28
    assert (1,2) not in obj.evaluate(u)['support_cost_terms']
    p[(3,)] = .1
    assert obj.evaluate(frame.ideal(p))['objective'] == pytest.approx(2*(1-np.cos(.2)))


def test_local_correction_and_leakage():
    obj = SupportObjective.from_pauli_strings({'XY': Constraint(.4)})
    frame = obj.frame
    target = {(0,1): .4}
    u = frame.ideal({**target, (0,): .21, (1,): -.1, (): .05})
    assert obj.representative_fidelity(u,target_phases=target,correct_local=((0,),(1,))) == pytest.approx(1.)
    assert obj.representative_fidelity(.8*u,target_phases=target,correct_local=((0,),(1,))) == pytest.approx(.64)
    assert obj.evaluate(.8*u)['survival'] == pytest.approx(.64)
    assert obj.evaluate(.8*u)['objective'] < 1e-28
    with pytest.raises(ValueError): obj.representative_fidelity(u,target_phases=target,correct_local=((0,1),))


def test_unwrap_and_phase_branch():
    frame = LocalFrame('ZZ')
    trajectory = np.array([frame.ideal({(0,1): t}) for t in np.linspace(0, 4., 81)])
    obj = SupportObjective(frame,{(0,1):Constraint(4.)},unwrap=True)
    assert obj.evaluate(trajectory)['terminal_supports'][(0,1)] == pytest.approx(4.)
    assert abs(SupportObjective(frame,{}).evaluate(trajectory)['terminal_supports'][(0,1)]-4.) > 1.
    with pytest.raises(ValueError): obj.evaluate(trajectory[-1])
    assert not obj.evaluate(np.zeros_like(trajectory))['all_sampled_diagonal_phases_defined']


@pytest.mark.parametrize('bad', [(1,0),(0,0),(4,),(-1,)])
def test_invalid_support(bad):
    with pytest.raises(ValueError): SupportObjective(LocalFrame('ZZZZ'),{bad:Constraint(.2)})


def test_invalid_constraints():
    with pytest.raises(ValueError): Constraint(0.,0.)
    with pytest.raises(ValueError): Constraint(float('nan'))
    with pytest.raises(ValueError): SupportObjective(LocalFrame('Z'),{():Constraint(0.)})
    with pytest.raises(ValueError): decompose(np.zeros(3))
    with pytest.raises(ValueError): decompose(np.ones(4)*1j)


def publication_objective(gate, theta=np.pi/4, diag=1.):
    frame = LocalFrame.from_pauli_strings([gate])
    selected = frame.support(gate)
    constraints = {s: Constraint(theta if s == selected else 0., {2:.2,3:.5,4:.7}[len(s)]) for s in supports(4) if len(s)>=2}
    return SupportObjective(frame, constraints, diagonality_weight=diag)


def compare_publication(u, gate, theta=np.pi/4, diag=1.):
    obj = publication_objective(gate, theta, diag)
    actual = obj.evaluate(u)
    legacy = evaluate_gate(u[None,...], gate, target_phase=theta, use_phase_unwrap=False,use_periodic_distance=False)
    expected = apply_publication_weights(legacy,diag)['FoM']
    assert actual['objective'] == pytest.approx(expected,abs=2e-13,rel=0)
    for key, old in legacy['terminal_supports'].items():
        s = () if key=='global' else tuple('ABCD'.index(q) for q in key)
        assert actual['terminal_supports'][s] == pytest.approx(old,abs=2e-14,rel=0)
    f = obj.representative_fidelity(u,target_phases={obj.frame.support(gate):theta},correct_local=tuple((i,) for i in range(4)))
    assert f == pytest.approx(legacy['local_z_corrected_process_fidelity'],abs=2e-14,rel=0)
    for key, old in legacy['support_cost_terms'].items():
        s = tuple('ABCD'.index(q) for q in key)
        assert actual['support_cost_terms'][s] == pytest.approx(old,abs=2e-14,rel=0)
    return actual, f


@pytest.mark.parametrize('gate',list(GATES))
def test_publication_ideal_and_nonideal(gate):
    compare_publication(ideal_gate(gate),gate)
    rng = np.random.default_rng(63)
    a = rng.normal(size=(16,16))+1j*rng.normal(size=(16,16))
    h = (a+a.conj().T)/2
    eig, vec = np.linalg.eigh(h)
    u = (vec * np.exp(1j*.1*eig)) @ vec.conj().T
    compare_publication(.95*u,gate)


@pytest.mark.parametrize('gate,seed',[(g,s) for g,seeds in REPRESENTATIVES.items() for s in seeds])
def test_original_nv_controls(gate,seed):
    from ssir_qoc.models.nv.register import configure_logical_n_g_k2
    from ssir_qoc.models.nv.propagation import NVPropagator
    folder = run_dir(ROOT,gate,seed)
    m = json.loads((folder/'metrics.json').read_text(encoding='utf-8-sig'))
    cfg = m['publication_config']
    with np.load(folder/'best_controls.npz',allow_pickle=False) as z:
        pulse, grid, carrier, theta = z['pulse_uT'],z['time_grid_s'],float(z['carrier_delta_e_rad_s']),float(z['target_phase'])
    configure_logical_n_g_k2()
    u = NVPropagator(include_eC_mod=cfg['include_eC_mod'])._propagate_logical_final(pulse,grid,carrier)
    actual, f = compare_publication(u,gate,theta,cfg['diagonality_weight'])
    assert actual['objective'] == pytest.approx(m['best_fom'],abs=2e-7,rel=0)
    assert f == pytest.approx(m['metrics']['local_z_corrected_process_fidelity'],abs=2e-7,rel=0)


def test_propagator_adapter():
    obj = SupportObjective.from_pauli_strings({'XYZ':Constraint(.3)})
    result = evaluate_controls(lambda theta:obj.frame.ideal({(0,1,2):theta}),obj,.3)
    assert result['objective'] < 1e-28
