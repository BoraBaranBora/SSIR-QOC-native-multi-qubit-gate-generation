from pathlib import Path
import hashlib, json
import numpy as np
import pytest
from ssir_qoc.campaign import CAMPAIGNS, REPRESENTATIVES, campaign_config, run_dir
from ssir_qoc.models.nv.publication import GATES, evaluate_publication, nv_publication_objective
from ssir_qoc.frames import ideal_gate
from ssir_qoc.models.nv import hamiltonian as nv
from ssir_qoc.replay import replay
ROOT=Path(__file__).resolve().parents[2]

def test_model_and_config():
    assert hashlib.sha256(Path(nv.__file__).read_bytes()).hexdigest()=='3b6a8ac8d5faeb35836b019e48ef8afbfe156e4fd0cdaba6e800bd61d036f5e2'
    assert set(GATES)==set(CAMPAIGNS)==set(REPRESENTATIVES) and len(GATES)==8
    captured=json.loads((ROOT/'configs/effective_settings.json').read_text())
    for g in GATES:
        _,c=campaign_config(ROOT,g)
        for k,v in captured[g].items():
            if k not in ('results_root','optimization_client_prefix'):assert c[k]==v

@pytest.mark.parametrize('gate',list(GATES))
def test_ideal_and_free_local_phases(gate):
    obj=nv_publication_objective(gate); frame=obj.frame; supp=frame.support(gate)
    u=frame.ideal({supp:np.pi/4}); np.testing.assert_allclose(u,ideal_gate(gate),atol=2e-14,rtol=0)
    phases={supp:np.pi/4,(0,):.31,(1,):-.1,(2,):.12,(3,):.02}
    m=evaluate_publication(frame.ideal(phases),gate,obj)
    assert abs(m['local_z_corrected_process_fidelity']-1)<2e-14
    assert m['quocs_objective']<1e-14

@pytest.mark.parametrize('gate,seed',[(g,s) for g,seeds in REPRESENTATIVES.items() for s in seeds])
def test_selected_control_replay(gate,seed):
    folder=run_dir(ROOT,gate,seed)
    with np.load(folder/"checkpoint_best_controls.npz",allow_pickle=False) as cp,np.load(folder/"best_controls.npz",allow_pickle=False) as best:
        np.testing.assert_array_equal(cp["pulse_uT"],best["pulse_uT"])
        np.testing.assert_array_equal(cp["timegrid_s"],best["time_grid_s"])
        np.testing.assert_equal(cp["carrier_delta_e_rad_s"],best["carrier_delta_e_rad_s"])
    result=replay(ROOT,gate,seed)
    assert max(result['F_error'],result['FoM_error'],result['max_phase_error'],result['physical_frame_error'])<2e-7
