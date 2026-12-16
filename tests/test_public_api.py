"""Public API convenience methods; analytical tests, NV-only physical replay."""
import math
import subprocess
import sys
import numpy as np
import pytest
from ssir_qoc import Constraint, ControlProblem, LocalFrame, SupportObjective, bounded_pattern_search
from ssir_qoc.general import SupportObjective as OriginalObjective
from ssir_qoc.models.nv.propagation import NVPropagator
from ssir_qoc.models.nv.register import configure_logical_n_g_k2


def test_root_import_is_general():
    assert SupportObjective is OriginalObjective
    subprocess.run([sys.executable, '-c', 'import sys, ssir_qoc; assert "torch" not in sys.modules; assert "quocslib" not in sys.modules; assert "ssir_qoc.models.nv.hamiltonian" not in sys.modules'], check=True)


@pytest.mark.parametrize('n', [2,3,4,6,9])
def test_single_target_general(n):
    p = 'XY'+'I'*(n-2)
    obj = SupportObjective.single_target(p, target_weight=.7, suppression_weight=.2)
    assert obj.frame.n == n
    assert len(obj.constraints) == 2**n-1-n
    assert obj.constraints[(0,1)] == Constraint(math.pi/4,.7)
    assert all(c == Constraint(0.,.2) for s,c in obj.constraints.items() if s!=(0,1))
    if n <= 6:
        u = obj.frame.ideal({(0,1): math.pi/4, (0,):.12})
        assert obj.evaluate(u)['objective'] < 1e-24


@pytest.mark.parametrize('suppress,free', [(False,False),(False,True),(True,False),(True,True)])
def test_single_target_policies(suppress,free):
    obj=SupportObjective.single_target('YII', phase=.2, suppress_other_nonlocal=suppress, free_local=free, local_weight=.3)
    assert obj.constraints[(0,)] == Constraint(.2)
    assert len(obj.constraints)==1+4*int(suppress)+2*int(not free)
    assert ((1,) in obj.constraints) is (not free)
    if not free:
        assert obj.constraints[(1,)] == Constraint(0.,.3)
    assert ((0,1) in obj.constraints) is suppress


def test_single_target_frame_and_n1():
    obj = SupportObjective.single_target('Y', free_local=True)
    assert obj.constraints == {(0,): Constraint(math.pi/4)}
    obj = SupportObjective.single_target('XII', frame=LocalFrame('XYZ'))
    assert obj.frame.axes == 'XYZ'
    with pytest.raises(ValueError):
        SupportObjective.single_target('XII', frame=LocalFrame('ZZZ'))


@pytest.mark.parametrize('p,kwargs', [('III',{}),('xyz',{}),('X',{'target_weight':0}),('ZZ',{'phase':float('nan')}),('ZZ',{'suppression_weight':0}),('ZZ',{'free_local':False,'local_weight':-1}),('ZZ',{'free_local':1})])
def test_bad_policy(p,kwargs):
    with pytest.raises((ValueError,TypeError)):
        SupportObjective.single_target(p,**kwargs)


def test_optimize_delegates():
    obj=SupportObjective.single_target('Z',phase=.3)
    problem=ControlProblem(obj,lambda x: obj.frame.ideal({(0,): x[0]}))
    kw={'max_evaluations':40}
    a=problem.optimize([0.],[(-1.,1.)],**kw)
    b=bounded_pattern_search(problem,[0.],[(-1.,1.)],**kw)
    assert a.history==b.history and a.objective==b.objective
    assert a.objective < 1e-5 and a.evaluations<=40
    marker=object()
    def adapter(p,x,bounds,**opts):
        assert p is problem and x==[0.] and bounds==[(-1.,1.)] and opts==kw
        return marker
    assert problem.optimize([0.],[(-1.,1.)],optimizer=adapter,**kw) is marker
    with pytest.raises(ValueError,match='Unknown optimizer'):
        problem.optimize([0.],[(-1.,1.)],optimizer='cmaes')


def test_nv_adapter_preserves_existing_propagation(monkeypatch):
    configure_logical_n_g_k2()
    model=NVPropagator()
    calls=[]
    def f(*args):
        calls.append(args)
        return np.eye(16)
    monkeypatch.setattr(model,'_propagate_logical_final',f)
    monkeypatch.setattr(model,'_propagate_logical_trajectory',f)
    p=np.array([.1,.2,.3]); t=np.linspace(0,1e-6,3)
    for trajectory in [False,True]:
        np.testing.assert_array_equal(model.propagate(p,t,1.,trajectory=trajectory),np.eye(16))
    assert len(calls)==2
    for a,b,c in calls:
        np.testing.assert_array_equal(a,p); np.testing.assert_array_equal(b,t); assert c==1.
    for args in [(p,[0,1e-7,1e-6],1.),(p,t,[1.]),(p*1j,t,1.),(p,t,float('nan')),(p,[0,0,0],1.)]:
        with pytest.raises(ValueError): model.propagate(*args)
    assert len(calls)==2
