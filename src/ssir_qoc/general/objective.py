"""Explicit support constraints and platform-independent terminal diagnostics."""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping
import math
import numpy as np
from .walsh import (dimension, support_mask, decompose, reconstruct,
                    computational_phases, coefficient_vector, as_support_dict)
from .frames import LocalFrame


@dataclass(frozen=True)
class Constraint:
    phase: float
    weight: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.phase) or not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError('Constraint requires finite phase and strictly positive weight; omit free supports')


@dataclass(frozen=True)
class SupportObjective:
    """Constrained supports only. Omitted coordinates are genuinely free.

    Angular loss 1-cos(2 delta) is pi-periodic, even when principal phases
    are used; it does not resolve the general branch ambiguity of phases.
    Global phase is not included in the objective.
    """
    frame: LocalFrame
    constraints: Mapping[tuple, Constraint]
    diagonality_weight: float = 1.0
    unwrap: bool = False
    periodic_distance: bool = False

    def __post_init__(self):
        if not isinstance(self.frame, LocalFrame):
            raise TypeError('frame must be a LocalFrame')
        if not math.isfinite(self.diagonality_weight) or self.diagonality_weight < 0:
            raise ValueError('Invalid diagonality weight')
        c = dict(self.constraints)
        for s, constraint in c.items():
            support_mask(s, self.frame.n)
            if not s:
                raise ValueError('Global phase cannot be constrained')
            if not isinstance(constraint, Constraint):
                raise TypeError('Expected Constraint objects')
        object.__setattr__(self, 'constraints', MappingProxyType(c))

    @classmethod
    def from_pauli_strings(cls, constraints, *, frame=None, **kwargs):
        if frame is None:
            frame = LocalFrame.from_pauli_strings(constraints)
        return cls(frame, {frame.support(p): c for p, c in constraints.items()}, **kwargs)

    @classmethod
    def single_target(cls, pauli_string, phase=math.pi/4, *,
                      suppress_other_nonlocal=True, free_local=True,
                      target_weight=1.0, suppression_weight=1.0,
                      local_weight=1.0, frame=None, **kwargs):
        """Construct an explicit one-target policy in a common product frame.

        The selected support always takes precedence, including one-body
        targets. Other nonlocal supports are suppressed only when requested;
        other local supports are free unless free_local=False. The global
        phase is always free. Default weights are uniform, not the NV weights.
        For individually weighted/multiple targets use from_pauli_strings.
        """
        if not isinstance(pauli_string, str):
            raise TypeError('Expected one Pauli string')
        if not isinstance(suppress_other_nonlocal, bool) or not isinstance(free_local, bool):
            raise TypeError('Policy flags must be bool')
        if frame is None:
            frame = LocalFrame.from_pauli_strings([pauli_string])
        if not isinstance(frame, LocalFrame):
            raise TypeError('frame must be a LocalFrame')
        selected = frame.support(pauli_string)
        if not selected:
            raise ValueError('Global phase cannot be constrained')
        from .walsh import supports
        target = Constraint(phase, target_weight)
        suppression = Constraint(0., suppression_weight) if suppress_other_nonlocal else None
        local = None if free_local else Constraint(0., local_weight)
        constraints = {selected: target}
        if suppression is not None or local is not None:
            for s in supports(frame.n):
                if not s or s == selected:
                    continue
                constraint = local if len(s) == 1 else suppression
                if constraint is not None:
                    constraints[s] = constraint
        return cls(frame, constraints, **kwargs)

    def to_dict(self):
        return {
            'schema_version': 1, 'frame_axes': self.frame.axes,
            'constraints': [dict(support=[int(i) for i in s], phase=float(c.phase), weight=float(c.weight))
                            for s, c in self.constraints.items()],
            'diagonality_weight': float(self.diagonality_weight),
            'unwrap': bool(self.unwrap), 'periodic_distance': bool(self.periodic_distance),
        }

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if data.pop('schema_version', None) != 1:
            raise ValueError('Unsupported objective schema')
        frame = LocalFrame(data.pop('frame_axes'))
        rows = data.pop('constraints')
        constraints = {tuple(r['support']): Constraint(r['phase'], r['weight']) for r in rows}
        if len(constraints) != len(rows):
            raise ValueError('Duplicate constrained support')
        return cls(frame, constraints, **data)

    def save(self, path):
        import json
        from pathlib import Path
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False)+'\n', encoding='utf-8')

    @classmethod
    def load(cls, path):
        import json
        from pathlib import Path
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))

    def evaluate(self, propagator, *, target_phases=None, correct_local=()):
        """Evaluate once; optionally include an explicit representative fidelity.

        Fidelity uses the same frame and phase decomposition as the objective.
        """
        u = self.frame.to_analysis(propagator)
        phases, magnitudes = computational_phases(u, unwrap=self.unwrap)
        c = decompose(phases)
        terminal = c[-1] if u.ndim == 3 else c
        final = u[-1] if u.ndim == 3 else u
        d = dimension(self.frame.n)
        distances = {s: float(terminal[support_mask(s, self.frame.n)]) - constraint.phase
                     for s, constraint in self.constraints.items()}
        if self.periodic_distance:
            distances = {s: (v + math.pi/2) % math.pi - math.pi/2 for s, v in distances.items()}
        costs = {s: 1.0 - math.cos(2.0 * v) for s, v in distances.items()}
        interaction = float(sum(self.constraints[s].weight * loss for s, loss in costs.items()))
        offdiag = final - np.diag(np.diag(final))
        diagonality = float(np.sum(np.abs(offdiag)**2) / d)
        gram = final.conj().T @ final
        survival = float(np.trace(gram).real / d)
        result = {'objective': interaction + self.diagonality_weight * diagonality,
                'interaction_objective': interaction, 'diagonality_error': diagonality,
                'support_cost_terms': costs, 'support_distances': distances,
                'terminal_supports': as_support_dict(terminal),
                'terminal_diagonal_return_amplitudes': np.abs(np.diag(final)).copy(),
                'coefficients': c, 'survival': survival, 'leakage': max(0., 1. - survival),
                'unitarity_error': float(np.linalg.norm(gram - np.eye(d), ord='fro')**2/d),
                'minimum_diagonal_return_amplitude': float(np.min(magnitudes)),
                'minimum_terminal_diagonal_return_amplitude': float(np.min(np.abs(np.diag(final)))),
                'all_sampled_diagonal_phases_defined': bool(np.all(magnitudes > 0))}

        if target_phases is not None:
            result['representative_fidelity'] = self._representative_fidelity(
                final, terminal, target_phases, correct_local)
        elif correct_local:
            raise ValueError('Local correction requires explicit target_phases')
        return result

    def representative_fidelity(self, propagator, *, target_phases, correct_local=()):
        """Trace overlap with an explicit target, after selected one-body corrections.

        Unspecified target coefficients are zero, NOT free in this diagnostic.
        This is not a maximization over general local unitaries or unconstrained
        multi-body phases. The coordinate-derived correction uses the selected
        principal/unwrapped phase convention. Leakage is not renormalized.
        """
        u = self.frame.to_analysis(propagator)
        p, _ = computational_phases(u, unwrap=self.unwrap)
        final = u[-1] if u.ndim == 3 else u
        terminal = decompose(p[-1] if u.ndim == 3 else p)
        return self._representative_fidelity(final, terminal, target_phases, correct_local)

    def _representative_fidelity(self, final, terminal, target_phases, correct_local):
        n = self.frame.n
        target = coefficient_vector(n, target_phases)
        correction = np.zeros_like(target)
        seen = set()
        for s in correct_local:
            mask = support_mask(s, n)
            if len(s) != 1 or s in seen or s in target_phases or s in self.constraints:
                raise ValueError('Only unique, unconstrained, unspecified one-body supports may be corrected')
            seen.add(s)
            correction[mask] = terminal[mask]
        phase = reconstruct(target + correction)
        return float(abs(np.sum(np.exp(-1j*phase)*np.diag(final)))**2 / len(target)**2)


def evaluate_controls(propagate, objective, *args, **kwargs):
    """A minimal hardware-independent callable adapter; no optimizer dependency.

    The caller supplies a propagator returning a physical logical block or
    trajectory. Controls and units belong to the physical model.
    """
    return objective.evaluate(propagate(*args, **kwargs))
