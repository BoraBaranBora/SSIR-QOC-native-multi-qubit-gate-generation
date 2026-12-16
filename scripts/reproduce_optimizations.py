"""Reproduce one or more publication optimizations; execution is explicitly opt-in."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import subprocess
import sys
from pathlib import Path
from _utils.common import ROOT, GATES
from ssir_qoc.campaign import campaign_config
from ssir_qoc.models.nv.publication import GATES as SUPPORTS
from ssir_qoc.analysis.data import validate_termination

SMOKE_ARGS=('--initialization-samples','8','--max-eval-total','64','--max-eval-si','64')

def execute(gate,seed,out,extra=()):
    out=Path(out).resolve()
    if out.exists(): raise FileExistsError(out)
    work=out/'work'; work.mkdir(parents=True)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    cmd=[sys.executable,'-u','-m','ssir_qoc','optimize','--repo',str(ROOT),
         '--gate',gate,'--seed',str(seed),'--results-root',str(out/'result'),*extra]
    print('RUN',gate,seed,'->',out,flush=True)
    with (out/'run.log').open('w',encoding='utf-8') as log:
        subprocess.run(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Optimizer process finished:',out,flush=True)

def verify(gate,seed,out,smoke=False):
    folder=out/'result'/SUPPORTS[gate]
    m=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    if m['gate']!=gate or m['target_support']!=SUPPORTS[gate]: raise ValueError('Run identity mismatch')
    _,cfg=campaign_config(ROOT,gate)
    cfg['seed']=seed
    if smoke: cfg.update(initialization_samples=8,max_eval_total=64,max_eval_si=64)
    for key,value in cfg.items():
        if key not in ('results_root','optimization_client_prefix'):
            if m['publication_config'][key]!=value: raise ValueError(f'Configuration mismatch: {key}')
    validate_termination(m,cfg['max_eval_total'],f'{gate}/{seed}')
    for name in ('best_controls.npz','checkpoint_best_controls.npz'):
        if not (folder/name).is_file(): raise FileNotFoundError(folder/name)

def task(gate,seed,out,smoke):
    execute(gate,seed,out,SMOKE_ARGS if smoke else ())
    verify(gate,seed,out,smoke)
    return gate,seed

def main():
    p=argparse.ArgumentParser(description=__doc__)
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--all',action='store_true',help='Select the complete 4,000-run campaign')
    selection.add_argument('--gate',choices=GATES,help='Select one gate')
    selection.add_argument('--gates',nargs='+',choices=GATES,help='Select a subset of gates')
    p.add_argument('--seed',type=int,help='Select one seed')
    p.add_argument('--seed-first',type=int)
    p.add_argument('--seed-last',type=int)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--out',type=Path)
    p.add_argument('--smoke',action='store_true',help='Use 8 prescreen samples and 64 evaluations; at most 8 runs')
    p.add_argument('--resume',action='store_true',help='Skip existing runs only after validating their completion and configuration')
    p.add_argument('--execute',action='store_true',help='Actually launch the selected optimizations; default is plan only')
    a=p.parse_args()
    if a.seed is not None and (a.seed_first is not None or a.seed_last is not None):
        p.error('Choose --seed or a seed range.')
    if (a.seed_first is None) != (a.seed_last is None):
        p.error('Specify both --seed-first and --seed-last.')
    if a.all and (a.smoke or a.seed is not None or a.seed_first is not None):
        p.error('--all selects the full production campaign; do not combine with seed selection or --smoke.')
    gates=[a.gate] if a.gate else (a.gates or list(GATES))
    if a.seed is not None:
        first=last=a.seed
    elif a.seed_first is not None:
        first,last=a.seed_first,a.seed_last
    else:
        first,last=11,(11 if a.smoke else 510)
    if not 11<=first<=last<=510 or a.workers<1: p.error('Invalid seed range or worker count.')
    if len(set(gates))!=len(gates): p.error('Duplicate gates.')
    out=(a.out or ROOT/('runs/campaign_smoke' if a.smoke else 'runs/publication_campaign')).resolve()
    tasks=[(g,s,out/g.lower()/f'seed_{s:04d}') for g in gates for s in range(first,last+1)]
    if a.smoke and len(tasks)>8: p.error('Smoke mode is limited to 8 runs; select a small gate/seed subset.')
    print(f'PLAN: {len(tasks)} runs; {a.workers} workers; {"SMOKE" if a.smoke else "PUBLICATION BUDGET"}; output {out}',flush=True)
    if not a.execute:
        print('Plan only. Add --execute to launch optimizations.'); return
    if len(tasks)==4000 and not a.all: p.error('Use --all --execute to launch the complete campaign.')
    if out.exists() and not a.resume: p.error('Output exists; use a new directory or --resume.')
    pending=[]
    for g,s,path in tasks:
        if path.exists():
            if not a.resume: p.error(f'Run exists: {path}')
            try: verify(g,s,path,a.smoke)
            except Exception as exc: raise SystemExit(f'Existing incomplete or invalid run {path}: {exc}. Preserve or move it before retrying.') from exc
            print('SKIP verified run',g,s,flush=True)
        else: pending.append((g,s,path))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(task,*t,a.smoke) for t in pending]
        try:
            for f in as_completed(futures):
                print('PASS completed',*f.result(),flush=True)
        except BaseException:
            for f in futures: f.cancel()
            raise
    print('CAMPAIGN PASSED:',len(tasks),'validated runs')

if __name__=='__main__': main()
