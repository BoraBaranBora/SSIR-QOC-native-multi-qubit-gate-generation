#!/usr/bin/env python3
"""Recalculate endpoint statistics; no optimization, model imports or external dependencies."""
import argparse, csv, json, math, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results/publication'
GATES = ('ZZZI','ZZIZ','ZIZZ','ZZZZ','XZZI','XZIZ','XIZZ','XZZZ')

def check(ok,msg):
    if not ok: raise ValueError(msg)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoints',type=Path,default=DATA/'all_4000_fidelities_and_phases.csv')
    a=p.parse_args()
    with a.endpoints.open() as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k in ('F_corr','phi_A','objective'): r[k]=float(r[k])
        for k in ('seed','record_eval','stop_eval'): r[k]=int(r[k])
    check(len(rows)==4000 and {(r['gate'],r['seed']) for r in rows}=={(g,s) for g in GATES for s in range(11,511)},'Invalid coverage')
    check(all(r['state']=='complete' and 0<=r['F_corr']<=1 and math.isfinite(r['phi_A']) and math.isfinite(r['objective']) and 0<=r['record_eval']<=r['stop_eval']<=50000 for r in rows),'Invalid endpoint')
    with (DATA/'summary.csv').open() as f: summary={r['gate']:r for r in csv.DictReader(f)}
    def stats(rr):
        f=[r['F_corr'] for r in rr]; hi=[r for r in rr if r['F_corr']>.999]
        return dict(N=len(rr),mean_F=statistics.mean(f),median_F=statistics.median(f),best_F=max(f),best_seed=max(rr,key=lambda r:r['F_corr'])['seed'],N_gt_0999=len(hi),N_ge_099999=sum(x>=.99999 for x in f),N_ge_0999999=sum(x>=.999999 for x in f),joint=sum(abs(r['phi_A'])>=.05 for r in hi),negative=sum(r['phi_A']<-.05 for r in hi),positive=sum(r['phi_A']>.05 for r in hi),near_zero=sum(abs(r['phi_A'])<.05 for r in hi),near_zero_at_5n=sum(r['F_corr']>=.99999 and abs(r['phi_A'])<.05 for r in rr))
    result={}
    for g in GATES:
        rr=[r for r in rows if r['gate']==g]; s=stats(rr); ref=summary[g]
        for k in ('N','best_seed','N_ge_099999'): check(s[k]==int(ref[k]),f'{g}: {k}')
        for k in ('mean_F','median_F','best_F'): check(abs(s[k]-float(ref[k]))<1e-12,f'{g}: {k}')
        check(sum(r['F_corr']>=.999 for r in rr)==int(ref['N_ge_0999']),f'{g}: original inclusive fidelity count')
        result[g]=s
    for name,prefix in [('diagonal','Z'),('non_diagonal','X')]: result[name]=stats([r for r in rows if r['gate'].startswith(prefix)])
    result['all']=stats(rows)
    with (DATA/'exemplar_selection.csv').open() as f: exemplars=list(csv.DictReader(f))
    check(len(exemplars)==6,'Exemplar count')
    for e in exemplars:
        rr=[r for r in rows if r['gate']==e['gate']]
        if e['pdf']=='exemplary_abc_zero.pdf': rr=[r for r in rr if abs(r['phi_A'])<=.05]
        elif e['pdf']=='exemplary_abc_shifted.pdf': rr=[r for r in rr if abs(r['phi_A'])>=.5]
        r=max(rr,key=lambda r:r['F_corr']); check(r['seed']==int(e['seed']) and abs(r['F_corr']-float(e['F_corr']))<2e-7 and abs(r['phi_A']-float(e['phi_A']))<1e-8,f'Exemplar mismatch {e}')
    print(json.dumps(result,indent=2)); print('PASS: 4000 unique endpoints; summary and six exemplar selections verified.')
    print('This audit does not reproduce physical propagators or convergence histories.')
if __name__=='__main__': main()
