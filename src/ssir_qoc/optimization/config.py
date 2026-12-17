"""Serializable settings for the shared CRAB/CMA-ES workflow."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from numbers import Integral
import json
import math


@dataclass(frozen=True)
class OptimizationConfig:
    duration_us: float = 10.0
    bins: int = 361
    parametrization: str = 'crab'
    basis_vectors: int = 20
    bandwidth_mhz: tuple[float, float] = (0.1, 3.0)
    max_rabi_mhz: float = 0.75
    tukey_alpha: float = 0.15
    coefficient_variation_fraction: float = 0.075
    initialization_samples: int = 200
    optimizer: str = 'cmaes'
    max_evaluations: int = 50000
    cma_population: int = 16
    superiterations: int = 1
    max_evaluations_per_superiteration: int | None = None
    xatol: float = 1e-10
    fatol: float = 1e-8
    optimize_carrier: bool = False
    carrier_center_mhz: float | None = None
    carrier_span_mhz: float = 1.0
    carrier_variation_mhz: float = 0.1
    use_fidelity_stop: bool = False
    fidelity_stop: float = 0.995

    def __post_init__(self):
        if self.parametrization != 'crab' or self.optimizer != 'cmaes':
            raise ValueError('This backend supports CRAB with CMA-ES')
        for name, lower in [('bins',2), ('basis_vectors',1), ('initialization_samples',0),
                            ('max_evaluations',1), ('cma_population',2), ('superiterations',1)]:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < lower:
                raise ValueError(f'Invalid {name}')
            object.__setattr__(self,name,int(v))
        # The publication uses one superiteration; multi-superiteration offset
        # handling must be validated independently before it is exposed.
        if self.superiterations != 1:
            raise ValueError('Only one CRAB superiteration is currently validated')
        if self.max_evaluations_per_superiteration is not None:
            v = self.max_evaluations_per_superiteration
            if isinstance(v,bool) or not isinstance(v,Integral) or not 1 <= v <= self.max_evaluations:
                raise ValueError('Invalid per-superiteration budget')
            object.__setattr__(self,'max_evaluations_per_superiteration',int(v))
        band = tuple(float(v) for v in self.bandwidth_mhz)
        if len(band) != 2 or not all(map(math.isfinite,band)) or not 0 <= band[0] < band[1]:
            raise ValueError('Invalid bandwidth_mhz')
        object.__setattr__(self,'bandwidth_mhz',band)
        for name in ('duration_us','max_rabi_mhz','coefficient_variation_fraction','carrier_span_mhz','carrier_variation_mhz','xatol','fatol'):
            v = getattr(self,name)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f'Invalid {name}')
            object.__setattr__(self,name,float(v))
        if not 0 <= self.tukey_alpha <= 1 or not 0 < self.fidelity_stop <= 1:
            raise ValueError('Invalid Tukey alpha or fidelity threshold')
        if self.carrier_center_mhz is not None and not math.isfinite(self.carrier_center_mhz):
            raise ValueError('Invalid carrier center')
        object.__setattr__(self,'tukey_alpha',float(self.tukey_alpha))
        object.__setattr__(self,'fidelity_stop',float(self.fidelity_stop))
        if self.carrier_center_mhz is not None:
            object.__setattr__(self,'carrier_center_mhz',float(self.carrier_center_mhz))
        if not isinstance(self.optimize_carrier,bool) or not isinstance(self.use_fidelity_stop,bool):
            raise ValueError('Expected boolean optimization flags')

    def with_overrides(self, **kwargs):
        return replace(self, **kwargs)

    def to_dict(self):
        return {'schema_version':1, **asdict(self)}

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if data.pop('schema_version',None) != 1:
            raise ValueError('Unsupported optimization configuration schema')
        return cls(**data)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False)+'\n', encoding='utf-8')

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))

    def engine_config(self, seed):
        """Translate public settings to the frozen QuOCS builder vocabulary."""
        return dict(duration_us=self.duration_us, bins=self.bins, basis_vectors=self.basis_vectors,
            superiterations=self.superiterations, max_eval_total=self.max_evaluations,
            max_eval_si=self.max_evaluations_per_superiteration or self.max_evaluations,
            cma_population=self.cma_population, seed=seed, max_rabi_mhz=self.max_rabi_mhz,
            bandwidth_min_mhz=self.bandwidth_mhz[0], bandwidth_max_mhz=self.bandwidth_mhz[1],
            tukey_alpha=self.tukey_alpha, coefficient_variation_fraction=self.coefficient_variation_fraction,
            carrier_span_mhz=self.carrier_span_mhz, carrier_variation_mhz=self.carrier_variation_mhz,
            xatol=self.xatol, fatol=self.fatol)
