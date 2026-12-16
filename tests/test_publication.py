from pathlib import Path
import numpy as np
import pytest
from ssir_qoc.frames import GATES, ideal_gate, evaluate_gate
from ssir_qoc.metrics import SUPPORT_VECTORS, support_trajectories
from ssir_qoc.replay import replay
from ssir_qoc.campaign import REPRESENTATIVES, campaign_config

ROOT=Path(__file__).resolve().parents[1]
FIXTURES=ROOT

@pytest.mark.parametrize('gate',list(GATES))
def test_ideal_frame(gate):
    m=evaluate_gate(ideal_gate(gate)[None,...],gate,use_phase_unwrap=False,use_periodic_distance=False)
    assert abs(m['local_z_corrected_process_fidelity']-1)<2e-14
    assert abs(m['terminal_supports'][GATES[gate]]-np.pi/4)<2e-14
    assert m['max_suppressed_support_error']<2e-14
    assert m['diagonality_error']<2e-14

@pytest.mark.parametrize('gate,seed',[(g,s) for g,seeds in REPRESENTATIVES.items() for s in seeds])
def test_saved_pulse(gate,seed):
    result=replay(FIXTURES,gate,seed,trajectory=True)
    _,c=campaign_config(ROOT,gate)
    assert result['bins']==c['bins'] and result['duration_us']==c['duration_us']
    assert result['F_error']<=2e-7 and result['max_phase_error']<=2e-7
    assert result['FoM_error']<=2e-7 and result['physical_frame_error']<=2e-7


def test_walsh_roundtrip():
    rng=np.random.default_rng(42)
    coefficients={k:rng.normal() for k in SUPPORT_VECTORS}
    phases=sum(coefficients[k]*v for k,v in SUPPORT_VECTORS.items())
    result=support_trajectories(phases[None,:])
    for k in coefficients: np.testing.assert_allclose(result[k],coefficients[k],atol=1e-14,rtol=0)
