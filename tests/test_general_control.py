import json
from pathlib import Path
import numpy as np
import pytest
from ssir_qoc.general import (Constraint, SupportObjective, ControlProblem,
    PiecewiseConstantHamiltonian, bounded_pattern_search)
from ssir_qoc.campaign import REPRESENTATIVES, run_dir
from ssir_qoc.optimization.nv_bridge import nv_publication_objective
from ssir_qoc.optimization.objective import PublicationFoM
from ssir_qoc.frames import GATES, ideal_gate
ROOT = Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('n',[2,3,5])
def test_generic_optimization(n):
    obj=SupportObjective.from_pauli_strings({'Z'*n:Constraint(.37),'Z'+'I'*(n-1):Constraint(-.2,.7)})
    z=np.diag([1.,-1.]); p=np.ones((1,1)); q=np.ones((1,1))
    for i in range(n):
        p=np.kron(p,z); q=np.kron(q,z if i==0 else np.eye(2))
    model=PiecewiseConstantHamiltonian(np.zeros_like(p),[p,q]); calls=[]
    def propagate(x):
        calls.append(x.copy()); return model.propagate(x[None,:],[0.,1.])
    problem=ControlProblem(obj,propagate)
    result=bounded_pattern_search(problem,[0.,0.],[(-1,1)]*2,max_evaluations=180)
    assert len(calls)==result.evaluations<=180
    assert result.objective<1e-10
    np.testing.assert_allclose(result.x,[-.37,.2],atol=2e-5,rtol=0)
    assert result.objective==min(h[1] for h in result.history)
    assert np.all(np.diff([h[2] for h in result.history])<=0)
    assert problem.loss(result.x)==pytest.approx(result.objective,abs=1e-13)

@pytest.mark.parametrize('budget',[1,2,7])
def test_budget_and_bounds(budget):
    obj=SupportObjective.from_pauli_strings({'Z':Constraint(.3)}); calls=[]
    def propagate(x):
        calls.append(x.copy()); return obj.frame.ideal({(0,):x[0]})
    result=bounded_pattern_search(ControlProblem(obj,propagate),[0.],[(0.,.1)],max_evaluations=budget)
    assert result.evaluations<=budget and len(calls)==result.evaluations
    assert all(0<=x[0]<=.1 for x in calls)
    assert result.objective==min(h[1] for h in result.history)

def test_noncommuting_piecewise_order():
    x=np.array([[0,1],[1,0]]); z=np.diag([1.,-1.])
    m=PiecewiseConstantHamiltonian(np.zeros((2,2)),[x,z]); a,b=.2,.4
    result=m.propagate([[1,0],[0,1]],[0,a,a+b],trajectory=True)
    expected=(np.cos(b)*np.eye(2)-1j*np.sin(b)*z)@(np.cos(a)*np.eye(2)-1j*np.sin(a)*x)
    np.testing.assert_allclose(result[-1],expected,atol=1e-14,rtol=0)
    np.testing.assert_allclose(result[0],np.eye(2),atol=1e-14,rtol=0)
    np.testing.assert_allclose(m.propagate([[1,0],[0,1]],[0,a,a+b]),result[-1],atol=1e-14,rtol=0)

def test_projected_leakage():
    h=np.zeros((3,3)); h[1,2]=h[2,1]=1
    m=PiecewiseConstantHamiltonian(h,[],embedding=np.eye(3)[:,:2])
    u=m.propagate(np.empty((1,0)),[0,np.pi/2])
    obj=SupportObjective.from_pauli_strings({'Z':Constraint(0.)})
    assert obj.evaluate(u)['survival']==pytest.approx(.5)
    assert obj.evaluate(u)['leakage']==pytest.approx(.5)

def test_validation():
    with pytest.raises(ValueError): PiecewiseConstantHamiltonian([[0,1],[0,0]],[])
    with pytest.raises(ValueError): PiecewiseConstantHamiltonian(np.eye(3),[])
    with pytest.raises(ValueError): PiecewiseConstantHamiltonian(np.eye(3),[],embedding=np.ones((3,2)))
    m=PiecewiseConstantHamiltonian(np.eye(2),[])
    with pytest.raises(ValueError): m.propagate(np.empty((1,0)),[0,0])
    with pytest.raises(ValueError): m.propagate([[0]],[0,1])
    obj=SupportObjective.from_pauli_strings({'Z':Constraint(.1)})
    problem=ControlProblem(obj,lambda x:obj.frame.ideal({(0,):x[0]}))
    with pytest.raises(ValueError): bounded_pattern_search(problem,[2.],[(0.,1.)])
    with pytest.raises(ValueError): bounded_pattern_search(problem,[0.],[(0.,1.)],max_evaluations=0)

@pytest.mark.parametrize('gate',list(GATES))
def test_nv_config_adapter(gate):
    obj=nv_publication_objective(gate,np.pi/4,1.)
    assert len(obj.constraints)==11
    assert obj.evaluate(ideal_gate(gate))['objective']<1e-26

@pytest.mark.parametrize('gate,seed',[(g,s) for g,seeds in REPRESENTATIVES.items() for s in seeds])
def test_nv_backend_saved_controls(gate,seed):
    from ssir_qoc.models.nv.register import configure_logical_n_g_k2
    folder=run_dir(ROOT,gate,seed)
    saved=json.loads((folder/'metrics.json').read_text(encoding='utf-8-sig')); cfg=saved['publication_config']
    with np.load(folder/'best_controls.npz',allow_pickle=False) as z:
        pulse,grid,carrier,theta=z['pulse_uT'],z['time_grid_s'],float(z['carrier_delta_e_rad_s']),float(z['target_phase'])
    configure_logical_n_g_k2()
    fom=PublicationFoM(physical_gate=gate,target_support=GATES[gate],target_phase=theta,
          diagonality_weight=cfg['diagonality_weight'],include_eC_mod=cfg['include_eC_mod'],
          use_periodic_distance=False,final_only_propagation=True,optimize_carrier=True,objective_backend='compare')
    value=fom.get_FoM([pulse],[carrier],[grid])['FoM']
    assert fom.evaluation_count==1
    assert fom.last_metrics['objective_backend']=='compare'
    assert value==pytest.approx(fom.last_metrics['legacy_fom_reference'],abs=2e-12,rel=0)
    assert value==pytest.approx(saved['best_fom'],abs=2e-7,rel=0)
    assert fom.last_metrics['local_z_corrected_process_fidelity']==pytest.approx(saved['metrics']['local_z_corrected_process_fidelity'],abs=2e-7,rel=0)

def test_quocs_contract():
    pytest.importorskip('quocslib')
    from ssir_qoc.general import make_quocs_fom
    obj=SupportObjective.from_pauli_strings({'Z':Constraint(.1)})
    problem=ControlProblem(obj,lambda pulses,parameters,timegrids:obj.frame.ideal({(0,):float(pulses[0][0])}))
    fom=make_quocs_fom(problem)
    assert fom.get_FoM(pulses=[np.array([.1])])['FoM']<1e-26
    assert fom.evaluation_count==1


def test_replay_explicit_general_backend():
    from ssir_qoc.replay import replay
    folder=run_dir(ROOT,'XZZZ',199)
    a=replay(ROOT,'XZZZ',199,folder=folder,objective_backend='general')
    b=replay(ROOT,'XZZZ',199,folder=folder,objective_backend='legacy')
    assert a['objective_backend']=='general' and b['objective_backend']=='legacy'
    assert a['FoM']==pytest.approx(b['FoM'],abs=2e-12,rel=0)
    assert a['F_corr']==pytest.approx(b['F_corr'],abs=2e-14,rel=0)
