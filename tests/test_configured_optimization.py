"""Configuration, native-unit fidelity, prescreen contract and optional real QuOCS."""
import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import numpy as np
import pytest
from ssir_qoc import ControlProblem, Constraint, SupportObjective, OptimizationConfig
from ssir_qoc.presets import nv_register_publication
from ssir_qoc.optimization.api import _make_settings, _make_fom
from ssir_qoc.optimization.engine import uniform_parameter_prescreen
from ssir_qoc.models.nv.publication import publication_propagator, nv_publication_objective, evaluate_publication
from ssir_qoc.models.nv.register import spectrum_center_detuning
from ssir_qoc.optimization.pulse import rabi_mhz_to_field_ut, tukey_window

ROOT=Path(__file__).resolve().parents[1]


def test_serialization(tmp_path):
    cfg=nv_register_publication().with_overrides(duration_us=8., bins=289, max_rabi_mhz=5.)
    cfg.save(tmp_path/'config.json')
    assert OptimizationConfig.load(tmp_path/'config.json')==cfg
    assert nv_register_publication().max_rabi_mhz==.75
    assert OptimizationConfig.load(ROOT/'configs/nv_register_publication.json')==nv_register_publication()
    obj=SupportObjective.from_pauli_strings({'XZI':Constraint(np.pi/4,.5),'IZI':Constraint(0.,.2)})
    obj.save(tmp_path/'objective.json')
    restored=SupportObjective.load(tmp_path/'objective.json')
    assert restored==obj
    u=obj.frame.ideal({(0,1):np.pi/4,(2,):.12})
    assert restored.evaluate(u)['objective']==obj.evaluate(u)['objective']
    assert (2,) not in restored.constraints


@pytest.mark.parametrize('bad',[dict(bins=1),dict(bandwidth_mhz=(3,.1)),dict(initialization_samples=-1),dict(superiterations=2),dict(max_rabi_mhz=0),dict(tukey_alpha=2),dict(optimizer='dcrab')])
def test_config_validation(bad):
    with pytest.raises(ValueError): OptimizationConfig(**bad)


def test_publication_settings():
    p=ControlProblem(nv_publication_objective('ZZZZ'),publication_propagator(),nv_register_publication())
    s=_make_settings(p,11,'check')
    c=json.loads((ROOT/'configs/effective_settings.json').read_text())['ZZZZ']
    q=s['pulses'][0]; a=s['algorithm_settings']; d=a['dsm_settings']; b=q['basis']; carrier=s['parameters'][0]
    assert q['bins_number']==c['bins']==361
    assert a['algorithm_name']=='dCRAB' and d['general_settings']['dsm_algorithm_name']=='CMAES'
    assert a['max_eval_total']==c['max_eval_total'] and d['stopping_criteria']['max_eval']==c['max_eval_si']
    assert d['general_settings']['population']==c['cma_population']
    assert q['upper_limit']==rabi_mhz_to_field_ut(c['max_rabi_mhz'])
    assert q['amplitude_variation']==c['coefficient_variation_fraction']*q['upper_limit']
    np.testing.assert_array_equal(q['scaling_function']['list_function'],tukey_window(361,.15))
    assert b['basis_vector_number']==20
    assert b['random_super_parameter_distribution']['lower_limit']==.1*1e6*(10.0*1e-6)
    assert b['random_super_parameter_distribution']['upper_limit']==3*1e6*(10.0*1e-6)
    assert carrier['initial_value']==spectrum_center_detuning(1)
    assert a['super_iteration_number']==1
    assert q['shaping_options']==['add_initial_guess','add_base_pulse','add_new_update_pulse','limit_pulse','scale_pulse']


def fake_abstract_fom(monkeypatch):
    # Only the small interface class is stubbed; no claim of testing QuOCS.
    module=types.ModuleType('quocslib.utils.AbstractFoM');module.AbstractFoM=object
    monkeypatch.setitem(sys.modules,'quocslib.utils.AbstractFoM',module)


@pytest.mark.parametrize('gate',['ZZZZ','XZZZ'])
def test_native_fom_replays_original(tmp_path,monkeypatch,gate):
    fake_abstract_fom(monkeypatch)
    from ssir_qoc.campaign import REPRESENTATIVES,run_dir
    folder=run_dir(ROOT,gate,REPRESENTATIVES[gate][0])
    with np.load(folder/'best_controls.npz',allow_pickle=False) as z:
        pulse,grid,carrier=z['pulse_uT'],z['time_grid_s'],float(z['carrier_delta_e_rad_s'])
    obj=nv_publication_objective(gate);prop=publication_propagator()
    problem=ControlProblem(obj,prop,nv_register_publication())
    fom=_make_fom(problem,tmp_path,25)
    value=fom.get_FoM([pulse],[carrier],[grid])['FoM']
    ref=evaluate_publication(prop.raw_propagate(pulse,grid,carrier)[None,:,:],gate,obj)
    assert value==ref['quocs_objective']
    assert fom.last_metrics['representative_fidelity']==ref['local_z_corrected_process_fidelity']
    assert len(fom.history)==0
    fom.start_progress(); fom.get_FoM([pulse],[carrier],[grid]); fom.stop_progress()
    assert len(fom.history)==1 and (tmp_path/'checkpoint_best_controls.npz').exists()


def test_prescreen_reproducibility_and_mean(tmp_path):
    class Parameter:
        control_parameters_list=[2];lower_limit=-3.;upper_limit=3.
        def set_parameter(self,x):self.value=x.copy()
    pulse=SimpleNamespace(control_parameters_list=[0,1],amplitude_lower=-2.,amplitude_upper=2.)
    parameter=Parameter()
    controls=SimpleNamespace(pulse_objs_list=[pulse],parameter_objs_list=[parameter],
        get_control_parameters_number=lambda:3,get_mean_value=lambda:np.zeros(3))
    optimizer=SimpleNamespace(opt_alg_obj=SimpleNamespace(controls=controls,_get_controls=lambda x:{'x':x}))
    class FoM:
        target_support=(0,1)
        def get_FoM(self,x): self.x=x;return {'FoM':float(np.sum((x-.25)**2))}
        def get_last_metrics(self):return {'terminal_supports':{(0,1):self.x[0]},'representative_fidelity':.5}
    r=uniform_parameter_prescreen(optimizer,FoM(),samples=200,seed=11,outdir=tmp_path)
    rng=np.random.default_rng(11)
    expected=np.array([np.r_[rng.uniform(-2,2,2),rng.uniform(-3,3,1)] for _ in range(200)])
    with np.load(tmp_path/'initialization_prescreen.npz') as z:
        np.testing.assert_array_equal(z['candidate_parameters'],expected)
        assert not bool(z['counted_in_optimizer_budget'])
    winner=expected[np.argmin(np.sum((expected-.25)**2,axis=1))]
    np.testing.assert_array_equal(r['best_parameter_vector'],winner)
    np.testing.assert_array_equal(pulse.offset_coefficients,winner[:2])
    np.testing.assert_array_equal(parameter.value,winner[2:])


@pytest.mark.parametrize('n',[1,2,3])
def test_configured_real_quocs(tmp_path,n):
    pytest.importorskip('quocslib')
    obj=SupportObjective.single_target('Z'*n,phase=.3)
    target=tuple(range(n))
    def propagate(pulse,edges,carrier):
        return obj.frame.ideal({target:float(np.dot(pulse,np.diff(edges)))})
    cfg=OptimizationConfig(duration_us=2,bins=21,basis_vectors=3,initialization_samples=8,max_evaluations=64)
    problem=ControlProblem(obj,propagate,cfg)
    r=problem.optimize(seed=11,output_dir=tmp_path/'run')
    assert 0<r.evaluations<=64
    assert np.max(np.abs(r.pulse_mhz))<=cfg.max_rabi_mhz*(1+1e-12)
    assert problem.loss(r.pulse_mhz,r.bin_edges_us,r.carrier_mhz)==pytest.approx(r.objective,abs=1e-12)
    assert (tmp_path/'run'/'initialization_prescreen.npz').exists()
    assert r.save(tmp_path/'copy').exists()
