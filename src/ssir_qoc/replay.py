"""Re-evaluate saved physical waveforms without optimization or resampling."""
from pathlib import Path
import json
import numpy as np
from .frames import ideal_gate, R
from .models.nv.publication import GATES, name
from .general import LocalFrame, computational_phases, decompose, as_support_dict
from .metrics import SUPPORT_VECTORS
from .models.nv.register import configure_logical_n_g_k2
from .optimization.objective import PublicationFoM
from .optimization.pulse import rabi_mhz_to_field_ut
from .campaign import run_dir, REPRESENTATIVES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay(repo, gate, seed, *, trajectory=False, atol=2e-7, folder=None, objective_backend=None):
    folder = run_dir(repo, gate, seed) if folder is None else Path(folder)
    m = json.loads((folder / 'metrics.json').read_text(encoding='utf-8-sig'))
    cfg = m['publication_config']
    require(m['gate'] == gate and m['target_support'] == GATES[gate] and int(cfg['seed']) == seed, f'{folder}: metadata identity mismatch')
    require(m.get('physical_target', gate) == gate, f'{folder}: wrong physical target')
    with np.load(folder/'best_controls.npz', allow_pickle=False) as z:
        pulse = np.asarray(z['pulse_uT'], dtype=float)
        grid = np.asarray(z['time_grid_s'], dtype=float)
        carrier = float(z['carrier_delta_e_rad_s'])
        bins = int(z['bins'])
        duration = float(z['duration_us'])
        theta = float(z['target_phase'])
        require(str(z['gate']) == gate and str(z['target_support']) == GATES[gate] and int(z['seed']) == seed, f'{folder}: control identity mismatch')
        require(str(z['sampling_convention']) == 'midpoint', 'Incorrect sampling convention')
        require(pulse.shape == grid.shape == (bins,) and bins == int(cfg['bins']), 'Incorrect pulse/grid shape')
        require(np.isfinite(pulse).all() and np.isfinite(grid).all() and np.isfinite(carrier), 'Nonfinite control')
        require(abs(duration-float(cfg['duration_us'])) < 1e-10 and abs(grid[-1]-duration*1e-6) < 1e-13, 'Duration mismatch')
        require(abs(theta-float(m['target_phase'])) < 1e-12, 'Target phase mismatch')
        require(np.allclose(z['pulse_sample_times_s'], (np.arange(bins)+.5)*duration*1e-6/bins, atol=1e-15, rtol=0), 'Midpoint grid mismatch')
        require(not bool(z['use_phase_unwrap']) and not bool(z['use_periodic_distance']) and bool(z['final_only_propagation']), 'Unexpected production phase conventions')
    configure_logical_n_g_k2()
    fom = PublicationFoM(physical_gate=gate, target_support=GATES[gate], target_phase=theta,
        delta_e_rad_s=carrier, optimize_carrier=True, include_eC_mod=cfg['include_eC_mod'],
        diagonality_weight=cfg['diagonality_weight'], use_periodic_distance=False,
        use_phase_unwrap=False, final_only_propagation=True,
        objective_backend="general" if objective_backend is None else objective_backend)
    value = fom.get_FoM([pulse], [carrier], [grid])['FoM']
    metrics = fom.last_metrics
    reference = m['metrics']
    f = float(metrics['local_z_corrected_process_fidelity'])
    # Independent trace calculation in the PHYSICAL frame. For X targets the
    # electron correction is an X rotation, not a physical Z rotation.
    diag_local = sum(metrics['terminal_supports'][q]*SUPPORT_VECTORS[q] for q in 'ABCD')
    correction = np.diag(np.exp(-1j*diag_local))
    if gate.startswith('X'):
        correction = R @ correction @ R
    physical_f = float(abs(np.trace(ideal_gate(gate, theta).conj().T @ correction @ fom.last_logical_final))**2/256)
    ferr = abs(f-float(reference['local_z_corrected_process_fidelity']))
    jerr = abs(value-float(m['best_fom']))
    perr = max(abs(float(metrics['terminal_supports'][s])-float(reference['terminal_supports'][s])) for s in SUPPORT_VECTORS)
    frame_error = abs(physical_f-f)
    require(max(ferr,jerr,perr,frame_error) <= atol, f'{gate} seed {seed}: replay mismatch F={ferr:g}, J={jerr:g}, phase={perr:g}, frame={frame_error:g}')
    out = {'gate':gate,'seed':seed,'duration_us':duration,'bins':bins,'F_corr':f,'F_saved':reference['local_z_corrected_process_fidelity'],
           'FoM':value,'F_error':ferr,'FoM_error':jerr,'max_phase_error':perr,'physical_frame_error':frame_error,
           'physical_frame_fidelity':physical_f,'terminal_supports':metrics['terminal_supports'],
           'objective_backend':fom.objective_backend}
    if trajectory:
        u = fom._propagate_logical_trajectory(pulse, grid, carrier)
        require(np.allclose(u[-1], fom.last_logical_final, atol=atol, rtol=0), 'Trajectory and terminal propagation disagree')
        # Original publication used principal phases for Z targets, unwrapped
        # display phases for X trajectories, but principal terminal metrics for all.
        frame = LocalFrame.from_pauli_strings([gate])
        phases = {name(s): v for s, v in as_support_dict(decompose(
            computational_phases(frame.to_analysis(u), unwrap=gate.startswith('X'))[0])).items()}
        out.update(support=GATES[gate], target_phase=theta, time_phases_us=np.linspace(0,duration,bins+1),
                   rabi_mhz=pulse/rabi_mhz_to_field_ut(1.0), phases=phases)
    return out


def replay_representatives(repo, atol=2e-7):
    return [replay(repo, g, seed, atol=atol) for g, seeds in REPRESENTATIVES.items() for seed in seeds]
