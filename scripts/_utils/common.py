"""Helpers for the canonical, data-derived December 11 reproduction workflow."""
import csv, hashlib, importlib.util, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'results/publication'
CONFIG = ROOT/'configs'
GATES = ('ZZZI','ZZIZ','ZIZZ','ZZZZ','XZZI','XZIZ','XIZZ','XZZZ')
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k,'1')
sys.path.insert(0,str(ROOT/'src'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def generator():
    expected=json.loads((CONFIG/'campaign.json').read_text())['hamiltonian_sha256']
    if sha(ROOT/'src/ssir_qoc/models/nv/hamiltonian.py')!=expected: raise ValueError('Hamiltonian hash differs from captured model')
    spec=importlib.util.spec_from_file_location('publication_plotting',ROOT/'scripts/_utils/plotting.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def endpoints(path=None):
    path = DATA/'all_4000_fidelities_and_phases.csv' if path is None else Path(path)
    with path.open(newline='') as f: rows=list(csv.DictReader(f))
    out={g:[] for g in GATES}
    for r in rows:
        for k in ('seed','record_eval','stop_eval'):r[k]=int(r[k])
        for k in ('F_corr','phi_A','objective'):r[k]=float(r[k])
        out[r['gate']].append(r)
    assert len(rows)==4000 and {(r['gate'],r['seed']) for r in rows}=={(g,s) for g in GATES for s in range(11,511)}
    assert all(r['state']=='complete' for r in rows)
    return out
