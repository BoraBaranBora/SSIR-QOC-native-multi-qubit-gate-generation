"""Numeric plotting inputs for the selected controls; no propagation."""
import json
from pathlib import Path
import numpy as np
from .common import DATA, sha

TRAJECTORIES = DATA / 'trajectories'
SUPPORTS = ('A','B','C','D','AB','AC','AD','BC','BD','CD','ABC','ABD','ACD','BCD','ABCD')
SCALARS = ('duration_us','target_phase','F_corr','FoM')

def filename(gate, seed):
    return f'{gate.lower()}_seed_{seed:04d}.npz'

def save_record(path, rec):
    np.savez_compressed(path, gate=rec['gate'], seed=rec['seed'],
        support=rec['support'], terminal_A=rec['terminal_supports']['A'],
        time_phases_us=rec['time_phases_us'], rabi_mhz=rec['rabi_mhz'],
        **{k: rec[k] for k in SCALARS},
        **{'phase_'+k: rec['phases'][k] for k in SUPPORTS})

def load_record(directory, gate, seed):
    directory = Path(directory)
    path = directory / filename(gate, seed)
    manifest = json.loads((directory/'SHA256.json').read_text(encoding='utf-8'))
    if sha(path) != manifest[path.name]:
        raise ValueError(f'Trajectory checksum mismatch: {path}')
    with np.load(path, allow_pickle=False) as z:
        if str(z['gate']) != gate or int(z['seed']) != seed:
            raise ValueError(f'Trajectory identity mismatch: {path}')
        rec = {k: float(z[k]) for k in SCALARS}
        rec.update(gate=gate, seed=seed, support=str(z['support']),
            terminal_supports={'A': float(z['terminal_A'])},
            time_phases_us=z['time_phases_us'], rabi_mhz=z['rabi_mhz'],
            phases={k: z['phase_'+k] for k in SUPPORTS})
    n = len(rec['rabi_mhz'])
    arrays = [rec['rabi_mhz'],rec['time_phases_us'],*rec['phases'].values()]
    if n != 361 or rec['time_phases_us'].shape != (n+1,) or any(
            v.shape != (n+1,) for v in rec['phases'].values()):
        raise ValueError(f'Invalid trajectory shape: {path}')
    if not all(np.isfinite(v).all() for v in arrays):
        raise ValueError(f'Nonfinite trajectory: {path}')
    np.testing.assert_allclose(rec['time_phases_us'],
        np.linspace(0, rec['duration_us'], n+1), atol=1e-12, rtol=0)
    return rec

def compare_records(rec, ref, atol=2e-7):
    if (rec['gate'],rec['seed'],rec['support']) != (ref['gate'],ref['seed'],ref['support']):
        raise ValueError('Trajectory identity mismatch')
    for k in SCALARS + ('time_phases_us','rabi_mhz'):
        np.testing.assert_allclose(rec[k],ref[k],atol=atol,rtol=0,err_msg=k)
    np.testing.assert_allclose(rec['terminal_supports']['A'],
        ref['terminal_supports']['A'],atol=atol,rtol=0)
    for k in SUPPORTS:
        np.testing.assert_allclose(rec['phases'][k],ref['phases'][k],
            atol=atol,rtol=0,err_msg=f'phase {k}')
