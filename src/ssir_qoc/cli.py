"""One entry point for the publication workflow."""
import argparse
import json
from pathlib import Path
import sys
import subprocess
from .models.nv.publication import GATES
from .campaign import REPRESENTATIVES


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    # Keep optimization argument parsing in the original production runner.
    if argv and argv[0]=='optimize':
        try:
            from .optimization.runner import main as optimize
        except ModuleNotFoundError as e:
            if e.name and e.name.startswith('quocslib'):
                raise SystemExit('Optimization requires quocs-lib in the original Python environment; replay and analysis do not.') from e
            raise
        return optimize(argv[1:])
    p=argparse.ArgumentParser(prog='ssir-qoc',description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('optimize',help='Run the original dCRAB/CMA-ES machinery: optimize --help')
    s=sub.add_parser('replay',help='Re-evaluate saved physical pulse(s)')
    s.add_argument('--repo',type=Path,default=Path.cwd()); s.add_argument('--gate',choices=tuple(GATES)); s.add_argument('--seed',type=int); s.add_argument('--all-representatives',action='store_true'); s.add_argument('--atol',type=float,default=2e-7); s.add_argument('--objective-backend',choices=('general','legacy','compare'),default='general')
    s=sub.add_parser('verify-data',help='Audit all 4000 canonical endpoint records and exemplar selection')
    s.add_argument('--repo',type=Path,default=Path.cwd())
    s=sub.add_parser('figures',help='Regenerate data-derived manuscript plots outside manuscript/media')
    s.add_argument('--repo',type=Path,default=Path.cwd()); s.add_argument('--out',type=Path,default=Path('figures/reproduced')); s.add_argument('--only',choices=('all','phase','convergence','examples'),default='all'); s.add_argument('--convergence',type=Path)
    s=sub.add_parser('preflight',help='Verify all eight ideal gate frames without optimization')
    a=p.parse_args(argv)
    if a.command=='preflight':
        import numpy as np
        from .models.nv.publication import evaluate_publication, nv_publication_objective
        for gate in GATES:
            obj=nv_publication_objective(gate)
            m=evaluate_publication(obj.frame.ideal({obj.frame.support(gate):np.pi/4}),gate,obj)
            np.testing.assert_allclose(m['local_z_corrected_process_fidelity'],1,atol=2e-14,rtol=0)
            np.testing.assert_allclose(m['terminal_supports'][GATES[gate]],np.pi/4,atol=2e-14,rtol=0)
            np.testing.assert_allclose(m['max_suppressed_support_error'],0,atol=2e-14,rtol=0)
            print(f'{gate}: ideal frame PASS')
    elif a.command=='replay':
        from .replay import replay
        if a.atol<=0: p.error('--atol must be positive')
        if a.all_representatives and (a.gate or a.seed is not None): p.error('Choose --all-representatives or --gate and --seed')
        if not a.all_representatives and (a.gate is None or a.seed is None): p.error('Supply --all-representatives or --gate and --seed')
        tasks=[(g,s) for g,seeds in REPRESENTATIVES.items() for s in seeds] if a.all_representatives else [(a.gate,a.seed)]
        for g,s in tasks:
            r=replay(a.repo,g,s,atol=a.atol,objective_backend=a.objective_backend)
            print(f"{g} seed={s}: F={r['F_corr']:.12f}, |dF|={r['F_error']:.3g}, |dJ|={r['FoM_error']:.3g}, max |dphi|={r['max_phase_error']:.3g}, physical-frame error={r['physical_frame_error']:.3g}",flush=True)
        print(f'REPLAY PASSED: {len(tasks)} pulse(s)')
    elif a.command=='verify-data':
        subprocess.run([sys.executable,str(a.repo.resolve()/'scripts/_utils/validation.py')],check=True)
    elif a.command=='figures':
        cmd=[sys.executable,str(a.repo.resolve()/'scripts/reproduce_figures.py'),'--out',str(a.out.resolve()),'--only',a.only]
        if a.convergence is not None: cmd += ['--convergence',str(a.convergence.resolve())]
        subprocess.run(cmd,check=True)
