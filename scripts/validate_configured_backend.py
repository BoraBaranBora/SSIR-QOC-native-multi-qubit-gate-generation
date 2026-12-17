"""Compare a frozen v1.0.1 optimization, current CLI and configured API.

Use a separate checkout of the released tag with pinned dependencies. Runs
all paths in independent processes, compares prescreen and CMA objective
histories plus exact native controls. Does not read or overwrite raw data.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def run_cli(repo, out, gate, seed, budget, prescreen):
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PYTHONPATH=str(repo/'src'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',QOC_HISTORY_CSV=str(out/'history.csv'))
    args=[sys.executable,'-u','-m','ssir_qoc','optimize','--repo',str(repo),'--gate',gate,
          '--seed',str(seed),'--results-root',str(out/'results'),'--initialization-samples',str(prescreen),
          '--max-eval-total',str(budget),'--max-eval-si',str(budget)]
    with (out/'run.log').open('w',encoding='utf-8') as log:
        subprocess.run(args,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    folders=list((out/'results').glob('*/metrics.json'))
    if len(folders)!=1:
        raise RuntimeError(f'Expected one result under {out}')
    return folders[0].parent


def run_api(out,gate,seed,budget,prescreen):
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    args=[sys.executable,'-u',str(ROOT/'examples/nv_register_publication.py'),'--gate',gate,
          '--seed',str(seed),'--budget',str(budget),'--prescreen',str(prescreen),'--out',str(out)]
    with out.with_suffix('.log').open('w',encoding='utf-8') as log:
        subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    return out


def compare_prescreen(old,new):
    with np.load(old/'initialization_prescreen.npz',allow_pickle=False) as a, np.load(new/'initialization_prescreen.npz',allow_pickle=False) as b:
        for k in ('candidate_parameters','best_parameter_vector','best_index'):
            np.testing.assert_array_equal(a[k],b[k],err_msg=k)
        for k in ('fom_values','local_z_fidelities','target_phases'):
            np.testing.assert_allclose(a[k],b[k],atol=2e-12,rtol=0,err_msg=k)


def compare_native(old,new,api=False):
    with np.load(old/'best_controls.npz',allow_pickle=False) as a, np.load(new/'best_controls.npz',allow_pickle=False) as b:
        np.testing.assert_allclose(a['pulse_uT'],b['pulse_native' if api else 'pulse_uT'],atol=1e-10,rtol=0)
        np.testing.assert_array_equal(a['time_grid_s'],b['time_grid_s'])
        np.testing.assert_allclose(a['carrier_delta_e_rad_s'],b['carrier_delta_e_rad_s'],atol=1e-8,rtol=0)
    m=json.loads((old/'metrics.json').read_text()); n=json.loads((new/'metrics.json').read_text())
    np.testing.assert_allclose(m['best_fom'],n['objective'] if api else n['best_fom'],atol=2e-12,rtol=0)
    np.testing.assert_allclose(m['metrics']['local_z_corrected_process_fidelity'],n['representative_fidelity'] if api else n['metrics']['local_z_corrected_process_fidelity'],atol=2e-12,rtol=0)
    oldph=m['metrics']['terminal_supports']; newph=n['terminal_supports'] if api else n['metrics']['terminal_supports']
    if api:
        for k,v in oldph.items():
            support=() if k=='global' else tuple('ABCD'.index(c) for c in k)
            np.testing.assert_allclose(v,newph[str(support)],atol=2e-12,rtol=0)
    else:
        for k,v in oldph.items():np.testing.assert_allclose(v,newph[k],atol=2e-12,rtol=0)


def read_csv(path):
    with path.open(newline='',encoding='utf-8') as f:
        return np.array([[int(r['evaluation']),float(r['current_fom']),float(r['best_fom']),float(r['current_fidelity'])] for r in csv.DictReader(f)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True,type=Path,help='Separate checkout of v1.0.1')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--gates',nargs='+',default=['ZZZZ','XZZZ'])
    p.add_argument('--seeds',nargs='+',type=int,default=[11])
    p.add_argument('--budget',type=int,default=64)
    p.add_argument('--prescreen',type=int,default=8)
    a=p.parse_args(); baseline=a.baseline.resolve(); out=a.out.resolve()
    if baseline==ROOT: raise ValueError('Use a separate frozen checkout')
    sha=subprocess.check_output(['git','-C',str(baseline),'rev-parse','HEAD'],text=True).strip()
    if sha!='e8abccc400dc77cbd81112ed7d16e5841d7177d7':raise ValueError(f'Baseline is not the frozen v1.0.1 commit: {sha}')
    if subprocess.check_output(['git','-C',str(baseline),'status','--porcelain','--untracked-files=no'],text=True).strip():raise ValueError('Baseline has modified tracked files')
    out.mkdir(parents=True,exist_ok=False)
    for gate in a.gates:
        for seed in a.seeds:
            task=out/f'{gate}_{seed}';task.mkdir()
            old=run_cli(baseline,task/'frozen',gate,seed,a.budget,a.prescreen)
            new=run_cli(ROOT,task/'current_cli',gate,seed,a.budget,a.prescreen)
            api=run_api(task/'configured_api',gate,seed,a.budget,a.prescreen)
            for result, is_api in ((new,False),(api,True)):
                compare_prescreen(old,result); compare_native(old,result,is_api)
            expected=read_csv(task/'frozen'/'history.csv')
            current=read_csv(task/'current_cli'/'history.csv')
            with np.load(api/'history.npz',allow_pickle=False) as z: configured=z['values']
            np.testing.assert_allclose(expected,current,rtol=0,atol=2e-12)
            np.testing.assert_allclose(expected,configured,rtol=5e-13,atol=2e-12)
            print('PASS frozen CLI / current CLI / configured API:',gate,seed,flush=True)
    print('CONFIGURED BACKEND REGRESSION PASSED',flush=True)


if __name__=='__main__':main()
