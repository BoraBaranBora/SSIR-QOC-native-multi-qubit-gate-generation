"""Replay the selected optimized controls and verify their complete trajectories."""
import argparse
import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from _utils.common import ROOT, DATA, GATES, sha
from _utils.trajectories import (TRAJECTORIES, filename, save_record,
                                       load_record, compare_records)
from ssir_qoc.campaign import REPRESENTATIVES, run_dir
from ssir_qoc.replay import replay

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all',action='store_true',help='Replay all ten selected controls (default)')
    p.add_argument('--gate',choices=GATES)
    p.add_argument('--seed',type=int)
    p.add_argument('--out',type=Path,help='Save freshly propagated trajectories to a new directory')
    p.add_argument('--raw-workdir',type=Path,help='Use selected controls extracted from the verified raw archive')
    p.add_argument('--validate-model',action='store_true',help='Run independent Hamiltonian audit; combine with --all to replay as well')
    a = p.parse_args()
    if a.validate_model:
        subprocess.run([sys.executable,str(ROOT/'scripts/_utils/physical_model.py')],cwd=ROOT,check=True)
        if not (a.all or a.gate is not None or a.seed is not None or a.out is not None or a.raw_workdir is not None):
            return
    if (a.gate is None) != (a.seed is None) or (a.all and a.gate is not None):
        p.error('Choose --all or both --gate and --seed.')
    tasks = [(g,s) for g,seeds in REPRESENTATIVES.items() for s in seeds]
    if a.gate is not None:
        tasks = [(a.gate,a.seed)]
        if a.seed not in REPRESENTATIVES[a.gate]:
            p.error('Seed must be one of the selected publication controls.')
    if a.out is not None and a.out.exists():
        p.error('Choose a new --out directory; no overwrites.')
    have_reference = TRAJECTORIES.is_dir()
    if not have_reference and a.out is None:
        p.error('Reference trajectories absent; use --out to save replay results.')
    with (DATA/'exemplar_selection.csv').open(newline='') as f:
        examples = {(r['gate'],int(r['seed'])):r for r in csv.DictReader(f)}
    with (DATA/'selected_runs.csv').open(newline='') as f:
        index = {(r['gate'],int(r['seed'])):r for r in csv.DictReader(f)}
    records = []
    for gate,seed in tasks:
        bundled = run_dir(ROOT,gate,seed)
        folder = bundled
        if a.raw_workdir is not None:
            folder = a.raw_workdir / Path(index[gate,seed]['original_checkpoint']).parent
            for name in ('best_controls.npz','checkpoint_best_controls.npz'):
                if sha(folder/name) != sha(bundled/name):
                    raise ValueError(f'Raw and bundled waveform mismatch: {folder/name}')
        with np.load(folder/'checkpoint_best_controls.npz',allow_pickle=False) as cp, \
                np.load(folder/'best_controls.npz',allow_pickle=False) as best:
            np.testing.assert_array_equal(cp['pulse_uT'],best['pulse_uT'])
            np.testing.assert_array_equal(cp['timegrid_s'],best['time_grid_s'])
            np.testing.assert_equal(cp['carrier_delta_e_rad_s'],best['carrier_delta_e_rad_s'])
            evaluation = int(cp['eval'])
            objective = float(cp['fom'])
        rec = replay(ROOT,gate,seed,folder=folder,trajectory=True)
        if (gate,seed) in examples:
            r = examples[gate,seed]
            if evaluation != int(r['evaluation']):
                raise ValueError('Exemplar evaluation mismatch')
            if a.raw_workdir is None:
                with gzip.open(folder/'best_history.jsonl.gz','rt') as f:
                    matches = [h for h in map(json.loads,f) if h.get('evaluation')==evaluation
                        and h.get('record') and abs(h['best_fom']-objective)<1e-10]
                if len(matches) != 1:
                    raise ValueError('Exemplar checkpoint history mismatch')
            np.testing.assert_allclose(
                [rec['F_corr'],rec['terminal_supports']['A'],rec['phases']['A'][-1],rec['FoM']],
                [float(r['F_corr']),float(r['phi_A']),float(r['plotted_phi_A']),objective],
                atol=2e-7,rtol=0)
        if have_reference:
            compare_records(rec,load_record(TRAJECTORIES,gate,seed))
        records.append(rec)
        print(f"PASS {gate} seed={seed}: F={rec['F_corr']:.12f}; full trajectory",flush=True)
    if a.out is not None:
        a.out.mkdir(parents=True)
        hashes = {}
        for rec in records:
            name = filename(rec['gate'],rec['seed'])
            save_record(a.out/name,rec)
            hashes[name] = sha(a.out/name)
        (a.out/'SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
    print(f'REPLAY PASSED: {len(records)} controls; '+
          ('reference trajectories verified' if have_reference else 'new reference trajectories generated'))

if __name__ == '__main__':
    main()
