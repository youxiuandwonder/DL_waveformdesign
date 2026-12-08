"""Constrained local direct search and finite-grid conditional QPSK SER."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from time import perf_counter
from typing import Callable, Iterable

import numpy as np
from scipy.special import ndtr


Params = np.ndarray


@dataclass
class SearchResult:
    """Best feasible point encountered and a JSON-ready history of the run."""

    params: Params | None
    objective: float | None
    source: str | None
    trace: list[dict]
    termination: str
    iterations: int
    evaluations: int
    elapsed_seconds: float

    @property
    def warm_evaluations(self) -> list[tuple[Params, float]]:
        """Export exact assessed points for reuse with the same objective context."""
        return [(np.asarray(row['params']), row['objective']) for row in self.trace
                if row['objective_origin'] in ('evaluated', 'warm')]

    def to_dict(self) -> dict:
        return {**vars(self), 'params': None if self.params is None else self.params.tolist()}


@dataclass
class _Start:
    source: str
    params: Params
    row: dict
    step: float
    rng: np.random.Generator
    coordinates: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    cursor: int = 0
    coordinate_sign: int = 1
    coordinate_polls_without_progress: int = 0

    def next_coordinate(self, free: np.ndarray) -> tuple[int, int]:
        if not self.coordinates.size:
            self.coordinates = self.rng.permutation(free)
        index, sign = int(self.coordinates[self.cursor]), self.coordinate_sign
        self.coordinate_sign = -sign
        if self.coordinate_sign == 1:
            self.cursor = (self.cursor + 1) % self.coordinates.size
        return index, sign


def _real_array(value, name: str) -> Params:
    if np.iscomplexobj(value):
        raise ValueError(f'{name} must be real; pack complex coordinates before searching')
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must contain only finite values')
    return array


def _scalar(value, name: str) -> float:
    array = _real_array(value, name)
    if array.ndim != 0:
        raise ValueError(f'{name} must be a finite scalar')
    return float(array)


def _key(params: Params) -> bytes:
    # Exact numeric identity includes equality of the two IEEE representations of zero.
    return np.where(params == 0.0, 0.0, params).tobytes()


def _finite_span(bounds, shape: tuple[int, ...]) -> tuple[Params, Params]:
    if bounds is None:
        return np.full(shape, -np.inf), np.full(shape, np.inf)
    lower, upper = bounds
    if np.iscomplexobj(lower) or np.iscomplexobj(upper):
        raise ValueError('bounds must be real')
    lower = np.broadcast_to(np.asarray(lower, dtype=float), shape)
    upper = np.broadcast_to(np.asarray(upper, dtype=float), shape)
    if (np.any(np.isnan(lower) | np.isnan(upper) | (lower > upper))
            or np.any(np.isposinf(lower) | np.isneginf(upper))):
        raise ValueError('bounds must be ordered and admit finite points')
    return lower, upper


def constrained_direct_search(
    initial: Iterable[tuple[str, Params]],
    evaluate: Callable[[Params], float],
    constraints: Callable[[Params], Params],
    *,
    bounds: tuple[Params | float, Params | float] | None = None,
    project: Callable[[Params], Params] | None = None,
    seed: int = 0,
    max_iterations: int = 100,
    max_evaluations: int = 2000,
    probes_per_iteration: int = 12,
    initial_step: float = 0.15,
    min_step: float = 1e-4,
    shrink: float = 0.5,
    improvement_tol: float = 0.0,
    warm_evaluations: Iterable[tuple[Params, float]] = (),
) -> SearchResult:
    """Minimize a finite scalar on the box and residual inequalities ``r <= 0``.

    Each iteration polls from a single start in round-robin order. Coordinates
    are scaled to box width where finite, with shuffled coordinate and seeded
    unit directions. Points are clipped, optionally retracted, then checked
    against the box and the caller's residuals before objective evaluation.
    Both callbacks should be deterministic functions of the supplied vector.
    """
    started = perf_counter()
    initial = [(label, _real_array(params, 'initial parameters')) for label, params in initial]
    if not initial or len({label for label, _ in initial}) != len(initial):
        raise ValueError('initial must contain at least one uniquely labeled vector')
    if any(not isinstance(label, str) or not label for label, _ in initial):
        raise ValueError('initial labels must be nonempty strings')
    shape = initial[0][1].shape
    if not initial[0][1].size or any(params.shape != shape for _, params in initial):
        raise ValueError('initial vectors must be nonempty and share the same shape')
    for name, value, minimum in [('max_iterations', max_iterations, 0),
                                  ('max_evaluations', max_evaluations, len(initial)),
                                  ('probes_per_iteration', probes_per_iteration, 1)]:
        if not isinstance(value, Integral) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    initial_step = _scalar(initial_step, 'initial_step')
    min_step = _scalar(min_step, 'min_step')
    shrink = _scalar(shrink, 'shrink')
    improvement_tol = _scalar(improvement_tol, 'improvement_tol')
    if not (0 < min_step <= initial_step and 0 < shrink < 1 and improvement_tol >= 0):
        raise ValueError('require 0 < min_step <= initial_step, 0 < shrink < 1, and improvement_tol >= 0')

    lower, upper = _finite_span(bounds, shape)
    with np.errstate(over='ignore'):
        width = upper - lower
    scale = np.maximum.reduce([np.ones(shape), *(np.abs(params) for _, params in initial)])
    scale = np.where(np.isfinite(width) & (width > 0), width, scale).ravel()
    free = np.flatnonzero((lower < upper).ravel())
    warm = {}
    for params, score in warm_evaluations:
        params = _real_array(params, 'warm parameters')
        if params.shape != shape:
            raise ValueError('warm parameters must match initial shape')
        key = _key(params)
        score = _scalar(score, 'warm objective')
        if key in warm and warm[key] != score:
            raise ValueError('conflicting warm objectives for one exact point')
        warm[key] = score

    trace = []
    memo = {}
    evaluations = 0
    residual_shape = None
    best = None

    def residuals(params):
        nonlocal residual_shape
        result = _real_array(constraints(params.copy()), 'constraints result')
        if result.ndim != 1 or (residual_shape is not None and result.shape != residual_shape):
            raise ValueError('constraints must return a finite vector of fixed length')
        residual_shape = result.shape
        return result

    def assess(raw, source, iteration, kind, incumbent=None, direction=None):
        nonlocal evaluations, best
        clipped = np.clip(raw, lower, upper)
        params = clipped if project is None else _real_array(project(clipped.copy()), 'project result')
        params = _real_array(params, 'proposal parameters')
        if params.shape != shape:
            raise ValueError('project must preserve the parameter shape')
        key = _key(params)
        with np.errstate(over='ignore'):
            bound_residual = float(np.max(np.maximum(lower - params, params - upper)))
        feasible_box = bound_residual <= 0
        if key in memo:
            residual, score, status = memo[key]
            origin = 'memo'
        else:
            residual, score, origin = None, None, None
            status = 'outside_bounds'
            if feasible_box:
                residual = residuals(params).tolist()
                status = 'infeasible'
                if all(value <= 0 for value in residual):
                    status = 'feasible'
                    if key in warm:
                        score, origin = warm[key], 'warm'
                    else:
                        score = _scalar(evaluate(params.copy()), 'objective result')
                        evaluations += 1
                        origin = 'evaluated'
            memo[key] = residual, score, status
        scope = None
        slopes = None
        if incumbent is not None:
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                displacement = (params.ravel() - incumbent.params.ravel()) / scale
                magnitude = float(np.hypot.reduce(displacement))
                scope = magnitude if np.isfinite(magnitude) else None
                if scope and residual is not None and incumbent.row['residuals'] is not None:
                    secants = (np.asarray(residual) - incumbent.row['residuals']) / scope
                    slopes = [float(value) if np.isfinite(value) else None for value in secants]
        violation = (max([0.0, *residual]) if residual is not None else bound_residual)
        row = {
            'kind': kind, 'source': source, 'iteration': iteration, 'params': params.tolist(),
            'objective': score, 'objective_origin': origin, 'status': status, 'residuals': residual,
            'bound_violation': (None if np.isposinf(bound_residual) else max(0.0, bound_residual)),
            'direction': direction, 'scope': scope, 'directional_residuals': slopes,
            'accepted': kind == 'initial' and status == 'feasible', 'restoration': False,
            'selected': False, 'elapsed_seconds': perf_counter() - started,
        }
        if kind == 'initial':
            row['input_params'] = raw.tolist()
        trace.append(row)
        if score is not None and (best is None or score < best[0]['objective']):
            best = row, params.copy()
        return params.copy(), row, violation

    rng = np.random.SeedSequence(seed)
    starts = []
    violations = []
    for (label, params), child_seed in zip(initial, rng.spawn(len(initial))):
        anchor, row, violation = assess(params, label, 0, 'initial')
        starts.append(_Start(label, anchor, row, initial_step, np.random.default_rng(child_seed)))
        violations.append(violation)

    iterations = 0
    termination = 'fixed_bounds' if not free.size else 'iteration_budget'
    while free.size and iterations < max_iterations:
        if evaluations >= max_evaluations:
            termination = 'evaluation_budget'
            break
        active = False
        for index, start in enumerate(starts):
            if start.step < min_step:
                continue
            if iterations >= max_iterations or evaluations >= max_evaluations:
                break
            active = True
            iterations += 1
            candidate, candidate_row = start.params, start.row
            candidate_violation = violations[index]
            coordinate_polls = 0
            for probe in range(probes_per_iteration):
                if evaluations >= max_evaluations:
                    break
                raw = start.params.ravel().copy()
                direction = {'step': start.step}
                if probe % 3 == 2 and free.size > 1:
                    unit = start.rng.standard_normal(free.size)
                    unit /= np.linalg.norm(unit)
                    raw[free] += start.step * unit * scale[free]
                    direction['kind'] = 'random'
                else:
                    coordinate, sign = start.next_coordinate(free)
                    raw[coordinate] += sign * start.step * scale[coordinate]
                    direction.update(kind='coordinate', index=coordinate, sign=sign)
                    coordinate_polls += 1
                point, row, violation = assess(raw.reshape(shape), start.source, iterations,
                                               'probe', start, direction)
                score, candidate_score = row['objective'], candidate_row['objective']
                incumbent_score = start.row['objective']
                if score is not None:
                    if ((incumbent_score is None or score < incumbent_score - improvement_tol)
                            and (candidate_score is None or score < candidate_score)):
                        candidate, candidate_row, candidate_violation = point, row, violation
                elif candidate_score is None and violation < candidate_violation:
                    candidate, candidate_row, candidate_violation = point, row, violation
            if candidate_row is not start.row:
                start.params, start.row = candidate, candidate_row
                violations[index] = candidate_violation
                candidate_row['accepted'] = candidate_row['status'] == 'feasible'
                candidate_row['restoration'] = candidate_row['status'] != 'feasible'
                start.coordinate_polls_without_progress = 0
            else:
                start.coordinate_polls_without_progress += coordinate_polls
                if start.coordinate_polls_without_progress >= 2 * free.size:
                    start.step *= shrink
                    start.coordinate_polls_without_progress = 0
                    # At the new radius, count one complete signed coordinate cycle.
                    start.coordinates = np.empty(0, dtype=int)
                    start.cursor = 0
                    start.coordinate_sign = 1
        if not active or all(start.step < min_step for start in starts):
            termination = 'step_tolerance'
            break
    if free.size and evaluations >= max_evaluations:
        termination = 'evaluation_budget'

    selected_params, selected_objective, selected_source = None, None, None
    if best is not None:
        selected_row, selected_params = best
        # The final resource check is independent of exact memo and warm reuse.
        checked = residuals(selected_params)
        if np.any(checked > 0):
            raise ValueError('selected point failed the final constraint check')
        selected_row['selected'] = True
        selected_row['final_residuals'] = checked.tolist()
        selected_objective, selected_source = selected_row['objective'], selected_row['source']
    return SearchResult(selected_params, selected_objective, selected_source, trace, termination,
                        iterations, evaluations, perf_counter() - started)


def conditional_qpsk_ser(
    transfer: Params,
    noise_cov_or_variance: Params | float,
    symbols: Params,
    *,
    decision_phase: Params | float = 0.0,
    chunk_size: int = 8192,
) -> float:
    """Mean marginal SER for square effective transfer and known proper noise.

    The four equiprobable QPSK symbols are independently drawn for each input.
    Every output uses the nearest QPSK quadrant after its declared phase
    correction (radians). Noise is complex variance E[|n|²], a per-output
    vector of variances, or a Hermitian proper-complex output covariance.
    """
    transfer = np.asarray(transfer, dtype=complex)
    if (transfer.ndim != 2 or transfer.shape[0] == 0 or transfer.shape[0] != transfer.shape[1]
            or not np.all(np.isfinite(transfer))):
        raise ValueError('transfer must be a finite nonempty square matrix')
    count = transfer.shape[0]
    symbols = np.asarray(symbols, dtype=complex)
    if symbols.shape != (4,) or not np.all(np.isfinite(symbols)) or symbols[0] == 0:
        raise ValueError('symbols must be the four finite points of a QPSK constellation')
    radius = abs(symbols[0])
    base_phase = np.angle(symbols[0]) - np.pi / 4
    canonical = symbols / radius * np.exp(-1j * base_phase)
    quadrants = [(bool(value.real >= 0), bool(value.imag >= 0)) for value in canonical]
    if (len(set(quadrants)) != 4
            or not np.allclose(np.abs(canonical.real), np.sqrt(0.5), rtol=1e-7, atol=1e-12)
            or not np.allclose(np.abs(canonical.imag), np.sqrt(0.5), rtol=1e-7, atol=1e-12)):
        raise ValueError('symbols must be the four equal-radius QPSK points spaced by pi/2')
    if not isinstance(chunk_size, Integral) or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer')
    phases = np.broadcast_to(_real_array(decision_phase, 'decision_phase'), (count,))

    noise = np.asarray(noise_cov_or_variance)
    if not np.all(np.isfinite(noise)):
        raise ValueError('noise must be finite')
    if noise.shape == (count, count):
        scale = float(np.max(np.abs(noise)))
        normalized = noise if scale == 0 else noise / scale
        if not np.allclose(normalized, normalized.conj().T, rtol=1e-8, atol=1e-12):
            raise ValueError('noise covariance must be Hermitian')
        hermitian = (normalized + normalized.conj().T) / 2
        if np.linalg.eigvalsh(hermitian)[0] < -1e-10:
            raise ValueError('noise covariance must be positive semidefinite')
        variances = np.maximum(0.0, np.diag(noise).real)
    elif noise.ndim == 0 or noise.shape == (count,):
        variances = np.broadcast_to(_real_array(noise, 'noise variance'), (count,))
        if np.any(variances < 0):
            raise ValueError('noise variances must be nonnegative')
    else:
        raise ValueError('noise must be scalar, per-output variances, or output covariance')

    output_ser = []
    for row in range(count):
        corrected = transfer[row] * np.exp(-1j * (base_phase + phases[row]))
        desired = corrected[row] * symbols
        nuisance = np.delete(corrected, row)
        nuisance = nuisance[nuisance != 0]
        nuisance_count = 4 ** nuisance.size
        std = np.sqrt(variances[row]) / np.sqrt(2.0)
        total_error = 0.0
        for offset in range(0, nuisance_count, chunk_size):
            batch = min(chunk_size, nuisance_count - offset)
            indices = np.arange(batch, dtype=np.int64)
            interference = np.zeros(batch, dtype=complex)
            # Keep enumeration memory bounded even when the global index is large.
            digits = offset
            for coupling in nuisance:
                local_digits = (indices % 4) + digits % 4
                interference += coupling * symbols[local_digits % 4]
                indices = indices // 4 + local_digits // 4
                digits //= 4
            means = interference[:, None] + desired
            for index, (positive_real, positive_imag) in enumerate(quadrants):
                real, imag = means[:, index].real, means[:, index].imag
                if std == 0:
                    error = ((real >= 0) != positive_real) | ((imag >= 0) != positive_imag)
                else:
                    real_error = ndtr(real / std * (-1 if positive_real else 1))
                    imag_error = ndtr(imag / std * (-1 if positive_imag else 1))
                    error = real_error + (1 - real_error) * imag_error
                total_error += float(np.sum(error))
        output_ser.append(total_error / (4 * nuisance_count))
    return float(np.mean(output_ser))
