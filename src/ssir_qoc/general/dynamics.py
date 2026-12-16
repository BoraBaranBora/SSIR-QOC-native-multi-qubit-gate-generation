"""Optional dense reference propagator for piecewise-constant Hamiltonians.

H is in angular frequency, times in compatible units, hbar=1. Controls
are real channel amplitudes. An optional isometric logical embedding V
allows projected dynamics V^dagger U V in a larger physical space.
"""
import numpy as np
from .walsh import dimension


class PiecewiseConstantHamiltonian:
    def __init__(self, drift, generators, *, embedding=None):
        h = np.array(drift, dtype=complex, copy=True)
        if h.ndim != 2 or h.shape[0] != h.shape[1] or not h.size:
            raise ValueError('Expected square drift')
        d = len(h)
        g = np.array(generators, dtype=complex, copy=True)
        if not g.size:
            g = np.empty((0,d,d), dtype=complex)
        if g.ndim != 3 or g.shape[1:] != h.shape:
            raise ValueError('Expected generators with shape (channels,d,d)')
        for a in (h, *g):
            if not np.isfinite(a).all() or not np.allclose(a, a.conj().T, atol=1e-12, rtol=0):
                raise ValueError('Hamiltonians must be finite and Hermitian')
        v = np.eye(d,dtype=complex) if embedding is None else np.array(embedding,dtype=complex,copy=True)
        if v.ndim != 2 or v.shape[0] != d or v.shape[1] < 2 or v.shape[1] & (v.shape[1]-1):
            raise ValueError('Logical embedding must have 2**N columns, N>=1')
        if not np.isfinite(v).all() or not np.allclose(v.conj().T @ v, np.eye(v.shape[1]), atol=1e-12, rtol=0):
            raise ValueError('Embedding must be isometric')
        self.n = v.shape[1].bit_length()-1
        self.drift, self.generators, self.embedding = h, g, v
        for a in (h,g,v):
            a.setflags(write=False)

    def propagate(self, amplitudes, edges, *, trajectory=False):
        """amplitudes: (bins, channels); edges: explicit bin boundaries from zero."""
        if np.iscomplexobj(amplitudes) or np.iscomplexobj(edges):
            raise ValueError('Expected real amplitudes and times')
        a, t = np.asarray(amplitudes,dtype=float), np.asarray(edges,dtype=float)
        if t.ndim != 1 or len(t)<2 or t[0]!=0 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
            raise ValueError('Edges must start at zero and strictly increase')
        if a.shape != (len(t)-1,len(self.generators)) or not np.isfinite(a).all():
            raise ValueError('Expected finite amplitudes of shape (bins,channels)')
        v = self.embedding
        columns = v.copy()
        states = [v.conj().T @ columns] if trajectory else None
        for amplitudes, dt in zip(a,np.diff(t)):
            h = self.drift + np.einsum('k,kij->ij',amplitudes,self.generators)
            eig, vec = np.linalg.eigh(h)
            columns = vec @ (np.exp(-1j*dt*eig)[:,None]*(vec.conj().T @ columns))
            if trajectory:
                states.append(v.conj().T @ columns)
        return np.asarray(states) if trajectory else v.conj().T @ columns
