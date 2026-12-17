"""General configured CRAB/CMA-ES application interface."""
from dataclasses import dataclass, field
from pathlib import Path
from numbers import Integral
from importlib.metadata import version, PackageNotFoundError
import json
import math
import os
import shutil
import tempfile
import uuid
import numpy as np
from .conventions import NativeControlAdapter
from .engine import build_optimizer_settings, execute_dcrab

_SCALE = 2*np.pi*1e6


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k,v in x.items()}
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return _jsonable(x.item())
    if isinstance(x, (list,tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):
        return None
    return x


def _write_json(path, data):
    path.write_text(json.dumps(_jsonable(data), indent=2, allow_nan=False)+'\n', encoding='utf-8')


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return 'uninstalled source tree'


def _atomic_npz(path, **data):
    temp = path.with_name(path.stem+'.tmp.npz')
    np.savez_compressed(temp, **data)
    os.replace(temp,path)


@dataclass(frozen=True)
class OptimizationResult:
    objective: float
    metrics: dict
    pulse_mhz: np.ndarray
    bin_edges_us: np.ndarray
    carrier_mhz: float
    evaluations: int
    history: tuple
    termination: str
    output_dir: Path
    _temporary: object = field(default=None, repr=False, compare=False)

    def save(self, path):
        """Copy the complete saved run to a new directory; never overwrite."""
        dest = Path(path).expanduser().resolve()
        if dest == self.output_dir:
            return dest
        if self.output_dir in dest.parents:
            raise ValueError('Destination must be outside the run directory')
        shutil.copytree(self.output_dir, dest)
        return dest


def _control_context(problem):
    config = problem.config
    native = problem.propagate if isinstance(problem.propagate, NativeControlAdapter) else None
    center = (native.carrier_center_rad_s if native else 0.0) if config.carrier_center_mhz is None else float(config.carrier_center_mhz)*_SCALE
    limit = native.amplitude_limit(config.max_rabi_mhz) if native else config.max_rabi_mhz
    return native, float(center), float(limit)


def _make_settings(problem, seed, name):
    cfg = problem.config
    native, center, limit = _control_context(problem)
    return build_optimizer_settings(cfg.engine_config(seed), optimization_client_name=name,
        amplitude_limit=limit, carrier_center=center if cfg.optimize_carrier else None,
        pulse_names=(native.pulse_name if native else 'control_MHz',))


def _make_fom(problem, outdir, progress_every):
    from quocslib.utils.AbstractFoM import AbstractFoM
    cfg = problem.config
    objective = problem.objective
    native, center, limit = _control_context(problem)
    target = {s:c.phase for s,c in objective.constraints.items()}
    # This diagnostic is for a specific representative: unconstrained nonlocal
    # phases are set to zero, not maximized over. Objective remains unchanged.
    corrections = tuple((i,) for i in range(objective.frame.n) if (i,) not in target)
    selected = max(target, key=lambda s: abs(target[s]), default=None)
    amp_scale = native.amplitude_limit(1.0) if native else 1.0

    class ConfiguredFoM(AbstractFoM):
        def __init__(self):
            self.target_support = selected
            self.last_metrics = None
            self.last_controls = None
            self.history = []
            self.active = False
            self.best = float('inf')
            self.best_fidelity = 0.0
            self.best_controls = None
            self.best_metrics = None
            self.fidelity_goal_reached = False

        def start_progress(self):
            self.active = True

        def stop_progress(self):
            self.active = False

        def get_last_metrics(self):
            return self.last_metrics

        def get_FoM(self, pulses=None, parameters=None, timegrids=None):
            if pulses is None or timegrids is None or len(pulses)!=1 or len(timegrids)!=1:
                raise ValueError('Expected one real pulse and its timegrid')
            p = np.asarray(pulses[0], dtype=float)
            t = np.asarray(timegrids[0], dtype=float)
            if p.shape!=(cfg.bins,) or t.shape!=p.shape or not np.isfinite(p).all() or not np.isfinite(t).all():
                raise ValueError('Invalid pulse or grid')
            if not np.allclose(t, np.linspace(0,cfg.duration_us*1e-6,cfg.bins), rtol=0, atol=1e-14):
                raise ValueError('Unexpected QuOCS timegrid')
            if np.max(np.abs(p)) > limit*(1+1e-12):
                raise ValueError('Amplitude bound violated')
            params = [] if parameters is None else parameters
            if len(params) != int(cfg.optimize_carrier):
                raise ValueError('Unexpected carrier parameter count')
            carrier = float(np.asarray(params[0]).reshape(())) if cfg.optimize_carrier else center
            if not math.isfinite(carrier):
                raise ValueError('Nonfinite carrier')
            if cfg.optimize_carrier and abs(carrier-center)>_SCALE*cfg.carrier_span_mhz*(1+1e-12):
                raise ValueError('Carrier bound violated')
            edges = np.linspace(0,cfg.duration_us,cfg.bins+1)
            # Native-unit replay is required for seed-for-seed equivalence,
            # not a second optimization path. Other models use the public units.
            if native:
                u = native.raw_propagate(p,t,carrier)[np.newaxis, :, :]
            else:
                u = problem.propagate(p.copy(),edges,carrier/_SCALE)
            m = objective.evaluate(u, target_phases=target, correct_local=corrections)
            value = float(m['objective'])
            if not math.isfinite(value):
                raise ValueError('Nonfinite objective')
            if native and not objective.unwrap:
                # Match original final-only prescreen diagnostic schema.
                m['minimum_diagonal_return_amplitude'] = None
            self.last_metrics = m
            self.last_controls = dict(pulse_mhz=p.copy()/amp_scale, bin_edges_us=edges,
                carrier_mhz=carrier/_SCALE, pulse_native=p.copy(), time_grid_s=t.copy(),
                carrier_delta_e_rad_s=carrier,
                native_amplitude_unit=native.amplitude_unit if native else 'MHz')
            if self.active:
                k = len(self.history)+1
                record = value < self.best
                if record:
                    self.best = value
                    self.best_fidelity = float(m['representative_fidelity'])
                    self.best_controls = self.last_controls.copy()
                    self.best_metrics = m
                    _atomic_npz(outdir/'checkpoint_best_controls.npz', **self.best_controls, evaluation=k, objective=value)
                self.history.append((k,value,self.best,float(m['representative_fidelity'])))
                with (outdir/'history.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(dict(evaluation=k,objective=value,best_objective=self.best,
                        representative_fidelity=m['representative_fidelity']),allow_nan=False)+'\n')
                if record or k%progress_every==0:
                    print(f'[eval {k:5d}] FoM={value:.9f} | best={self.best:.9f}',flush=True)
                self.fidelity_goal_reached = cfg.use_fidelity_stop and self.best_fidelity>=cfg.fidelity_stop
            return {'FoM':value}
    return ConfiguredFoM()


def optimize_configured(problem, *, seed=11, output_dir=None, progress_every=25, model_id=None):
    """One independent optimization, with prescreen outside the CMA budget.

    QuOCS uses global RNG and writes in its working directory. Use independent
    processes (e.g. Slurm arrays), not threads, for independent runs.
    """
    from .config import OptimizationConfig
    cfg = problem.config
    if not isinstance(cfg,OptimizationConfig):
        raise TypeError('Expected a configured ControlProblem')
    if isinstance(seed,bool) or not isinstance(seed,Integral) or not 0<=seed<2**32:
        raise ValueError('Seed must be an integer in [0,2**32)')
    seed = int(seed)
    if progress_every<1:
        raise ValueError('progress_every must be positive')
    if problem.objective.unwrap and isinstance(problem.propagate,NativeControlAdapter):
        raise ValueError('Publication adapter is final-only; use a trajectory-returning custom propagator for unwrap')
    # Fail before creating output if optional optimizer not installed.
    try:
        from quocslib.Optimizer import Optimizer  # noqa: F401
    except ImportError as exc:
        raise ImportError('Install ssir-qoc[optimization] to run CRAB/CMA-ES') from exc
    temp = None
    if output_dir is None:
        temp = tempfile.TemporaryDirectory(prefix='ssir-qoc-')
        out = Path(temp.name).resolve()
    else:
        out = Path(output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=False)
    native, center, limit = _control_context(problem)
    cfg.save(out/'optimization_config.json')
    problem.objective.save(out/'objective.json')
    metadata = dict(schema_version=1,seed=seed, status='running',
        package_version=_version('ssir-qoc'),quocs_version=_version('quocs-lib'),numpy_version=np.__version__,
        model_id=model_id or (native.model_id if native else getattr(problem.propagate,'__qualname__','custom')),
        carrier_center_rad_s=center, amplitude_limit_native=limit,
        native_amplitude_unit=native.amplitude_unit if native else 'MHz',
        representative_fidelity_convention='unspecified coefficients zero; free one-body phases corrected',
        prescreen_samples=cfg.initialization_samples,prescreen_counted_in_optimizer_budget=False)
    _write_json(out/'metadata.json',metadata)
    settings = _make_settings(problem,seed,f'ssir_qoc_seed{seed}_{uuid.uuid4().hex[:8]}')
    _write_json(out/'quocs_settings.json',settings)
    fom = _make_fom(problem,out,progress_every)
    np.random.seed(seed)
    original_cwd = Path.cwd()
    try:
        os.chdir(out)
        fom.get_FoM([np.zeros(cfg.bins)], [center] if cfg.optimize_carrier else [],
                    [np.linspace(0,cfg.duration_us*1e-6,cfg.bins)])
        baseline = float(fom.last_metrics['objective'])
        optimizer,prescreen = execute_dcrab(settings,fom,initialization_samples=cfg.initialization_samples,
            seed=seed,outdir=out,fidelity_stop=cfg.fidelity_stop)
        algo = optimizer.opt_alg_obj
        # Re-evaluate the exact waveform returned by QuOCS, not a resynthesis.
        fom.get_FoM(**algo.get_best_controls())
        final = fom.last_metrics
        controls = fom.last_controls
        reason = str(getattr(algo,'higher_order_terminate_reason','') or getattr(algo,'terminate_reason','') or '')
        evaluations = len(fom.history)
        if not evaluations or evaluations>cfg.max_evaluations:
            raise RuntimeError(f'Unexpected CMA evaluation count {evaluations}')
        if not np.isclose(final['objective'],fom.best,atol=2e-10,rtol=0):
            raise RuntimeError('Returned control does not replay the best observed CMA objective; checkpoint retained')
        if 'user stopped' in reason.lower():
            raise RuntimeError('Optimization interrupted; checkpoint retained')
        _atomic_npz(out/'best_controls.npz', **controls)
        history = tuple(fom.history)
        _atomic_npz(out/'history.npz', values=np.asarray(history),
                    columns=np.asarray(['evaluation','objective','best_objective','representative_fidelity']))
        _write_json(out/'metrics.json', final)
        metadata.update(status='complete',termination=reason,evaluations=evaluations,
                        baseline_objective=baseline,objective=float(final['objective']),
                        prescreen_best_index=prescreen.get('best_index'),prescreen_best_objective=prescreen.get('best_fom'))
        _write_json(out/'metadata.json',metadata)
        return OptimizationResult(float(final['objective']),final,controls['pulse_mhz'],controls['bin_edges_us'],
            float(controls['carrier_mhz']),evaluations,history,reason,out,temp)
    except BaseException as exc:
        metadata.update(status='failed',error=repr(exc))
        _write_json(out/'metadata.json',metadata)
        if temp is not None:
            # A temporary run is removed on failure; persistent output is recommended
            # for cluster jobs so the checkpoint survives.
            os.chdir(original_cwd)
            temp.cleanup()
        raise
    finally:
        os.chdir(original_cwd)
