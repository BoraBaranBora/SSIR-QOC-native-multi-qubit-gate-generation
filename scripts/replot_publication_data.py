"""Verify the complete archive, reconstruct publication data and regenerate all figures."""
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np
from _utils.common import ROOT, DATA, GATES

def run(script,*args):
    cmd = [sys.executable]
    if script.startswith('_utils.'):
        cmd += ['-m', 'scripts.'+script]
    else:
        cmd += [str(ROOT/'scripts'/script)]
    subprocess.run([*cmd,*map(str,args)],cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT/'runs/replot_publication')
    a=p.parse_args()
    archive=a.archive.resolve(); out=a.out.resolve()
    if not archive.is_file(): p.error('Archive not found.')
    if out.exists(): p.error('Choose a new --out directory.')
    run('_utils.publication_data','--archive',archive,'--workdir',out/'scan',
        '--out',out/'convergence','--extract-controls')
    for gate in GATES:
        name=gate.lower()+'.npz'
        with np.load(DATA/'convergence'/name,allow_pickle=False) as ref, \
                np.load(out/'convergence'/name,allow_pickle=False) as got:
            assert set(ref.files)==set(got.files)
            for key in ref.files:
                np.testing.assert_array_equal(got[key],ref[key],err_msg=f'{gate}: {key}')
        print('PASS reconstructed convergence:',gate,flush=True)
    rows=out/'convergence/endpoints.csv'
    run('_utils.validation','--endpoints',rows)
    run('replay_controls.py','--all','--raw-workdir',out/'scan','--out',out/'trajectories')
    run('reproduce_figures.py','--endpoints',rows,'--convergence',out/'convergence',
        '--trajectories',out/'trajectories','--out',out/'figures')
    print('RAW PUBLICATION REPLOT PASSED:',out/'figures')

if __name__=='__main__': main()
