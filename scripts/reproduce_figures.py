#!/usr/bin/env python3
"""Reproduce final phase, convergence and example figures from canonical data."""
import argparse, csv, json
from pathlib import Path
from _utils.common import ROOT,DATA,GATES,generator,endpoints,sha
import numpy as np
from _utils.trajectories import TRAJECTORIES, load_record

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'figures/reproduced');p.add_argument('--only',choices=('all','phase','convergence','examples'),default='all');p.add_argument('--convergence',type=Path,default=DATA/'convergence')
    p.add_argument('--trajectories',type=Path,default=TRAJECTORIES)
    p.add_argument('--endpoints',type=Path,default=DATA/'all_4000_fidelities_and_phases.csv')
    a=p.parse_args()
    if a.out.exists():raise SystemExit('Output directory already exists; choose a fresh --out.')
    gen=generator();rows=endpoints(a.endpoints);hist={}
    if a.only in ('all','convergence'):
        meta=json.loads((a.convergence/'provenance.json').read_text())
        for g in GATES:
            pth=a.convergence/(g.lower()+'.npz');assert sha(pth)==meta['files'][pth.name]
            with np.load(pth,allow_pickle=False) as z:
                assert str(z['physical_gate'])==g
                s,o,x,f=(z[k] for k in ('seeds','offset','evaluation','fidelity'))
                assert list(s)==list(range(11,511)) and len(o)==501 and o[0]==0 and o[-1]==len(x)==len(f) and np.all(np.diff(o)>0)
                ref={r['seed']:r for r in rows[g]};hist[g]={}
                for i,seed in enumerate(s):
                    e,v=x[o[i]:o[i+1]],f[o[i]:o[i+1]];r=ref[int(seed)]
                    assert np.all(np.diff(e)>0) and e[0]>=0 and e[-1]==r['stop_eval'] and np.isfinite(v).all() and np.all((v>=0)&(v<=1)) and abs(v[-1]-r['F_corr'])<2e-8
                    hist[g][int(seed)]=(e,v)
    a.out.mkdir(parents=True)
    if a.only in ('all','phase'):
        xmax=max(1.58,float(np.ceil(max(abs(r['phi_A']) for rr in rows.values() for r in rr)*10)/10))
        ymin=min(1e-6,10.**np.floor(np.log10(min(max(1e-9,1-r['F_corr']) for rr in rows.values() for r in rr))))
        gen.plot_phase(rows,a.out/'phase_vs_infidelity_4panels_zzzi.pdf',gen.DIAGONALS,xmax,ymin);gen.plot_phase(rows,a.out/'phase_vs_infidelity_nondiagonal.pdf',gen.NOND,xmax,ymin)
    if hist:
        ymin=min(1e-6,10.**np.floor(np.log10(min(float(np.min(np.maximum(1e-9,1-f))) for d in hist.values() for _,f in d.values()))))
        gen.plot_convergence(hist,a.out/'optimization_histories_4panels_zzzi.pdf',gen.DIAGONALS,ymin);gen.plot_convergence(hist,a.out/'optimization_histories_nondiagonal.pdf',gen.NOND,ymin)
    if a.only in ('all','examples'):
        with (DATA/'exemplar_selection.csv').open(newline='') as f: examples=list(csv.DictReader(f))
        for r in examples:
            g,s=r['gate'],int(r['seed'])
            rec=load_record(a.trajectories,g,s)
            np.testing.assert_allclose([rec['F_corr'],rec['terminal_supports']['A'],rec['phases']['A'][-1]],[float(r['F_corr']),float(r['phi_A']),float(r['plotted_phi_A'])],atol=2e-7,rtol=0)
            gen.plot_square_example(rec,g,a.out/r['pdf'],preview=True)
            print('PASS exemplar',g,s,flush=True)
    n=len(list(a.out.glob('*.pdf')));assert n=={'all':10,'phase':2,'examples':6,'convergence':2}[a.only]
    print(f'PASS: {n} PDFs regenerated in {a.out}')
if __name__=='__main__':main()
