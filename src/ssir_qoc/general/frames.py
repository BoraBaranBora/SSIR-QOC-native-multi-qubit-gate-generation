"""Common product frames for locally compatible Pauli-string families."""
from dataclasses import dataclass
import numpy as np
from .walsh import dimension, coefficient_vector, reconstruct

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_BASES = {'Z': np.eye(2, dtype=complex), 'X': _H,
          'Y': np.diag([1, 1j]) @ _H}


def _validate_strings(strings):
    strings = tuple(strings)
    if not strings or not all(isinstance(s, str) and s and set(s) <= set('IXYZ') for s in strings):
        raise ValueError('Expected nonempty uppercase I/X/Y/Z Pauli strings')
    if len({len(s) for s in strings}) != 1:
        raise ValueError('Pauli strings must have equal length')
    return strings


@dataclass(frozen=True)
class LocalFrame:
    """Columns of R are eigenvectors, so U_analysis = R^dagger U R."""
    axes: str

    def __post_init__(self):
        if not isinstance(self.axes, str) or not self.axes or set(self.axes) - set('XYZ'):
            raise ValueError('axes must be a nonempty string of X/Y/Z')

    @classmethod
    def from_pauli_strings(cls, strings):
        strings = _validate_strings(strings)
        axes = []
        for column in zip(*strings):
            nonidentity = set(column) - {'I'}
            if len(nonidentity) > 1:
                raise ValueError('No common product diagonalizing frame: conflicting local axes')
            axes.append(next(iter(nonidentity), 'Z'))
        return cls(''.join(axes))

    @property
    def n(self):
        return len(self.axes)

    def support(self, pauli):
        if not isinstance(pauli, str) or len(pauli) != self.n:
            raise ValueError('Pauli string length differs from frame')
        if any(c not in ('I', a) for c, a in zip(pauli, self.axes)):
            raise ValueError(f'{pauli} not diagonal in frame {self.axes}')
        return tuple(i for i, c in enumerate(pauli) if c != 'I')

    def matrix(self):
        r = np.ones((1, 1), dtype=complex)
        for axis in self.axes:
            r = np.kron(r, _BASES[axis])
        return r

    def _checked(self, u):
        u = np.asarray(u, dtype=complex)
        d = dimension(self.n)
        if u.ndim not in (2, 3) or u.shape[-2:] != (d, d) or not u.size or not np.isfinite(u).all():
            raise ValueError(f'Expected finite ({d},{d}) or trajectory in this frame')
        return u

    def to_analysis(self, u):
        u = self._checked(u)
        if set(self.axes) == {'Z'}:
            return u
        r = self.matrix()
        return r.conj().T @ u @ r

    def to_physical(self, u):
        u = self._checked(u)
        if set(self.axes) == {'Z'}:
            return u
        r = self.matrix()
        return r @ u @ r.conj().T

    def ideal(self, phases):
        """Physical representative exp(+i sum_S phi_S P_S)."""
        diagonal = np.exp(1j * reconstruct(coefficient_vector(self.n, phases)))
        return self.to_physical(np.diag(diagonal))
