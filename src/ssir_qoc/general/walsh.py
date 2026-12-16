"""N-qubit Walsh coordinates of diagonal phases (MSB-first qubit ordering).

Supports are tuples of zero-based qubit indices. The empty tuple is global.
Coefficients use U = exp(+i sum_S phi_S Z_S), not a Hamiltonian log.
"""
from itertools import combinations
from numbers import Integral
import numpy as np


def dimension(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError('n must be a positive integer')
    return 1 << int(n)


def support_mask(support, n):
    dimension(n)
    if not isinstance(support, tuple):
        raise TypeError('Support must be a tuple of zero-based indices')
    if any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < n for i in support):
        raise ValueError(f'Invalid support {support} for n={n}')
    if tuple(sorted(set(support))) != support:
        raise ValueError('Support indices must be unique and increasing')
    return sum(1 << (n - 1 - int(i)) for i in support)


def supports(n):
    dimension(n)
    return tuple(s for k in range(n + 1) for s in combinations(range(n), k))


def _n_from_dimension(d):
    if d < 2 or d & (d - 1):
        raise ValueError('Last dimension must be 2**n, n>=1')
    return d.bit_length() - 1


def _fwht(values):
    if np.iscomplexobj(values):
        raise ValueError('Phases must be real-valued')
    out = np.array(values, dtype=float, copy=True)
    if not out.ndim or not np.isfinite(out).all():
        raise ValueError('Expected finite real-valued phase array')
    d = out.shape[-1]
    _n_from_dimension(d)
    h = 1
    while h < d:
        blocks = out.reshape(*out.shape[:-1], d // (2*h), 2*h)
        a, b = blocks[..., :h].copy(), blocks[..., h:].copy()
        blocks[..., :h] = a + b
        blocks[..., h:] = a - b
        h *= 2
    return out


def decompose(phases):
    """Return Walsh coefficients in integer bit-mask order on the last axis."""
    out = _fwht(phases)
    return out / out.shape[-1]


def reconstruct(coefficients):
    """Inverse Walsh transform in O(N 2**N) operations per sample."""
    return _fwht(coefficients)


def coefficient_vector(n, phases):
    out = np.zeros(dimension(n))
    for support, value in phases.items():
        if not np.isfinite(value):
            raise ValueError('Nonfinite interaction phase')
        out[support_mask(support, n)] = value
    return out


def as_support_dict(coefficients):
    c = np.asarray(coefficients)
    if not c.ndim:
        raise ValueError('Expected coefficient array')
    n = _n_from_dimension(c.shape[-1])
    return {s: c[..., support_mask(s, n)] for s in supports(n)}


def computational_phases(propagator, *, unwrap=False):
    """Principal diagonal phases or time-unwrapped phases; no matrix logarithm.

    Input is (d,d) or (time,d,d). Exact zero diagonal entries have undefined
    phases: NumPy's angle convention is returned, along with magnitudes so
    callers can detect this. Unwrapping requires at least two time samples.
    """
    u = np.asarray(propagator, dtype=np.complex128)
    if u.ndim not in (2, 3) or u.shape[-1] != u.shape[-2]:
        raise ValueError('Expected (d,d) or (time,d,d) propagator')
    _n_from_dimension(u.shape[-1])
    if not u.size or not np.isfinite(u).all():
        raise ValueError('Expected nonempty finite propagator')
    diag = np.diagonal(u, axis1=-2, axis2=-1)
    p = np.angle(diag)
    if unwrap:
        if u.ndim != 3 or len(u) < 2:
            raise ValueError('Unwrapping requires a sampled trajectory')
        p = np.unwrap(p, axis=0)
    return p, np.abs(diag)
