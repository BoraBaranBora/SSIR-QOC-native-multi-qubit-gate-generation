#!/usr/bin/env python3
"""Read-only physical audit and pulse replay of the corrected first-order NV model.
Run from the repository root.
The exact reference is independently constructed in the conditional eigenbasis.
It evaluates the same free interaction picture, not the full rotating frame.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import argparse
import csv
import hashlib
import json
from datetime import datetime
from itertools import product
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from scipy.linalg import expm
from ssir_qoc.models.nv import hamiltonian as nv
from ssir_qoc.models.nv.register import configure_logical_n_g_k2
from ssir_qoc.models.nv.projector import logical_basis_indices
from ssir_qoc.models.nv.publication import GATES
from ssir_qoc.optimization.objective import PublicationFoM
from ssir_qoc.optimization.pulse import rabi_mhz_to_field_ut
from ssir_qoc.campaign import campaign_config

MODEL='nv_first_order_mean_corrected_n14_v1'
REPO=Path.cwd()
MHZ=2*np.pi*1e6
B=.45
GAMMA=np.array([3.077,10.71,10.71])
AZ=np.array([-2.14,2.281,-1.011])
AP=np.array([0.,.240,.014])
Q=-5.01
I2=np.eye(2); I3=np.eye(3)
X=np.array([[0,1],[1,0]],complex)/2
Y=np.array([[0,-1j],[1j,0]],complex)/2
Z=np.diag([.5,-.5]); ZN=np.diag([1.,0.,-1.])

def arr(x):
    if torch.is_tensor(x): return x.detach().cpu().numpy()
    return np.asarray(x)

def kron(*mats):
    out=np.eye(1)
    for m in mats: out=np.kron(out,m)
    return out

def embed(op,i):
    # Native storage N,K2,G; logical order A,B,C,D = e,N,G,K2.
    return kron(op if i==0 else I3,op if i==2 else I2,op if i==1 else I2)

def independent_reference():
    H0=-sum(GAMMA[i]*B*embed(ZN if i==0 else Z,i) for i in range(3))
    H1=-sum((GAMMA[i]*B+AZ[i])*embed(ZN if i==0 else Z,i) for i in range(3))
    H1=H1-sum(AP[i]*embed(X,i) for i in (1,2))
    quad=Q*embed(ZN@ZN-2*I3/3,0)
    H0+=quad; H1+=quad
    V={}; angles={}; omega={}
    for i in (1,2):
        e,v=np.linalg.eigh(-(GAMMA[i]*B+AZ[i])*Z-AP[i]*X)
        if np.sum(abs(np.diag(v))**2)<np.sum(abs(np.diag(v[:,::-1]))**2):
            e=e[::-1]; v=v[:,::-1]
        v=v.astype(complex)
        for j in range(2): v[:,j]*=np.exp(-1j*np.angle(v[j,j]))
        V[i]=v
        angles[i]=2*np.arctan2(v[1,0].real,v[0,0].real)
        omega[i]=e[1]-e[0]
    R=kron(I3,V[2],V[1])
    D=R.conj().T@H1@R
    np.testing.assert_allclose(D,np.diag(np.diag(D)),atol=1e-12,rtol=0)
    np.testing.assert_allclose(R.conj().T@R,np.eye(12),atol=1e-12,rtol=0)
    return np.diag(H0).real*MHZ,np.diag(D).real*MHZ,R,angles,omega

assert nv.MODEL_ID==MODEL, f'Wrong model: {getattr(nv,"MODEL_ID",None)}'
assert Path(nv.__file__).resolve().is_relative_to((REPO/'src').resolve()),nv.__file__
torch.set_num_threads(1)
configure_logical_n_g_k2()
pc=nv.get_precomp()
E0,E1,R,ANGLES,OMEGA=independent_reference()
FIELD=float(rabi_mhz_to_field_ut(1.0))

def mean_block(t,carrier):
    g=sum(ANGLES[i]*embed(-X*np.sin(MHZ*(GAMMA[i]*B+OMEGA[i])*t/2)+Y*np.cos(MHZ*(GAMMA[i]*B+OMEGA[i])*t/2),i) for i in (1,2))
    return np.diag(np.exp(1j*(E0-E1-carrier)*t))-1j*np.exp(-1j*carrier*t)*g

def audit():
    for actual,expected in [(nv.gamma_n,GAMMA),(nv.Azz_n,AZ),(nv.A_ort_n,AP),(nv.Q_n,[Q,0,0]),(nv.phi_n,[0,0,0])]:
        np.testing.assert_allclose(arr(actual),expected,atol=1e-12,rtol=0)
    assert abs(float(nv.B_0)-B)<1e-12
    assert list(pc['c_indices'])==[1,2] and pc['dim_nuc']==12
    assert list(logical_basis_indices(pc))==[a*12+b*4+c+2*d for a,b,c,d in product(range(2),repeat=4)]
    print('MODEL:',nv.MODEL_ID,'| source:',nv.__file__)
    print('SHA256:',hashlib.sha256(Path(nv.__file__).read_bytes()).hexdigest())
    print(f'N14 signed coefficient: {GAMMA[0]*B+AZ[0]:+.9f} MHz')
    print('Carbon misalignment angles (deg):', {i:float(np.degrees(v)) for i,v in ANGLES.items()})
    shifts=arr(pc['Lambda_nuc']).real-float(nv.Lambda_s)
    np.testing.assert_allclose(shifts,E0-E1,atol=1e-3,rtol=0)
    print('All 12 signed configuration-preserving line frequencies: PASS')
    for k,i in enumerate(pc['c_indices']):
        for name,spin in [('Xaux_list',X),('Yaux_list',Y)]:
            np.testing.assert_allclose(arr(pc[name][k]),embed(spin,i),atol=1e-10,rtol=0)
    print('Carbon operator storage order and logical projector: PASS')
    dt=1e-9
    maxerr=0.
    for carrier in (-1.07*MHZ,.4*MHZ):
        for t in (0.,.0276e-6,.73e-6,2.71e-6,5.2e-6):
            # Capture actual matrix submitted to matrix_exp without modifying code.
            with patch.object(torch.linalg,'matrix_exp',side_effect=lambda a:a/(-1j*dt)) as mock:
                h=arr(nv.get_U_RWA_multi([FIELD,0.],dt,t,Delta_e=carrier,pc=pc,include_eC_mod=True))
                assert mock.call_count==1
            h=h/(MHZ/2)
            b=mean_block(t,carrier)
            expected=np.block([[np.zeros((12,12)),b],[b.conj().T,np.zeros((12,12))]])
            maxerr=max(maxerr,float(np.max(abs(h-expected))))
            np.testing.assert_allclose(h,expected,atol=2e-9,rtol=0,err_msg=f'RWA mismatch at t={t}, carrier={carrier}')
            u=arr(nv.get_U_RWA_multi([FIELD,0.],dt,t,Delta_e=carrier,pc=pc,include_eC_mod=True))
            np.testing.assert_allclose(u,expm(-1j*h*(MHZ/2)*dt),atol=1e-10,rtol=0)
    print('Actual first-order microwave Hamiltonian vs independent reference: PASS',f'(max err {maxerr:.3e})')
    zero=arr(nv.get_U_RWA_multi([0.,0.],dt,.7e-6,Delta_e=.4*MHZ,pc=pc,include_eC_mod=True))
    np.testing.assert_allclose(zero,np.eye(24),atol=1e-10,rtol=0)
    print('Zero-drive interaction-picture identity: PASS')
    print('PHYSICAL AUDIT PASSED')

if __name__ == "__main__":
    audit()
