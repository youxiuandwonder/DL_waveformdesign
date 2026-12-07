"""Best feasible local MSE benchmark for a fixed CP-OFDM link and analyzer."""

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


@dataclass(frozen=True)
class OperatorResult:
    """Selected TX coefficients, grid operators, and JSON-ready candidate trace."""

    theta: np.ndarray
    window: np.ndarray
    effective: np.ndarray
    noise: np.ndarray
    rx: np.ndarray
    mse: float
    trace: list[dict]


class NoFeasibleCandidate(ValueError):
    """Every evaluated candidate failed the supplied physical feasibility hook."""

    def __init__(self, trace):
        super().__init__("no feasible TX candidate")
        self.trace = trace


def _array(values, name, ndim, *, real=False):
    array = np.asarray(values)
    kinds = "buif" if real else "buifc"
    if array.ndim != ndim or array.dtype.kind not in kinds:
        raise ValueError(f"{name} must be a {ndim}-D {'real' if real else 'numeric'} array")
    array = array.astype(np.float64 if real else np.complex128, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


class _Receiver:
    def __init__(self, noise, atoms, d):
        self.identity = np.eye(d)
        noise = _array(noise, "noise", 2)
        if noise.shape != (d, d):
            raise ValueError(f"noise must have shape ({d}, {d})")
        scale = np.max(np.abs(noise))
        tolerance = 16 * d * np.finfo(float).eps * scale
        if np.max(np.abs(noise - noise.conj().T)) > tolerance:
            raise ValueError("noise must be Hermitian")
        self.noise = (noise + noise.conj().T) / 2
        eigenvalues, vectors = np.linalg.eigh(self.noise)
        if eigenvalues[0] < -tolerance:
            raise ValueError("noise must be positive semidefinite")
        positive = eigenvalues > 0
        self.noise_factor = vectors[:, positive] * np.sqrt(eigenvalues[positive])
        self.atoms = None
        if atoms is not None:
            atoms = _array(atoms, "atoms", 3)
            if atoms.shape[1:] != (d, d) or len(atoms) == 0:
                raise ValueError(f"atoms must have shape (J, {d}, {d}) with J > 0")
            atom_rows = atoms.swapaxes(0, 1)
            # Build a fixed orthonormal row basis for each output. Normalizing
            # the original directions first makes rank detection scale-invariant.
            norms = np.linalg.norm(atom_rows, axis=-1, keepdims=True)
            _, singular, vh = np.linalg.svd(atom_rows / np.where(norms > 0, norms, 1),
                                            full_matrices=False)
            cutoff = max(atom_rows.shape[-2:]) * np.finfo(float).eps * singular[:, :1]
            self.atoms = np.where((singular > cutoff)[..., None], vh, 0)

    def solve(self, effective):
        adjoint = effective.conj().T
        covariance = effective @ adjoint + self.noise
        if self.atoms is None:
            rx = self._solve_full(effective, covariance)
        else:
            rx = self._solve_atoms(effective)
        error = rx @ effective - self.identity
        noise_error = rx @ self.noise_factor
        mse = (np.vdot(error, error).real + np.vdot(noise_error, noise_error).real) / len(rx)
        return rx, float(mse), error, covariance

    def _solve_full(self, effective, covariance):
        # Normal-equation solve for well-conditioned observation covariances.
        # Fall back to the observation factor when covariance squares the condition number.
        try:
            factor = cho_factor(covariance, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            factor = None
        if factor is not None:
            pivots = factor[0].diagonal().real
            if pivots.min() > 1e-4 * pivots.max():
                return cho_solve(factor, effective, check_finite=False).conj().T
        observation = np.concatenate((effective, self.noise_factor), axis=1)
        return np.linalg.pinv(observation)[:len(effective), :]

    def _solve_atoms(self, effective):
        # For output i, approximate [e_i^T, 0] with a linear combination of
        # atom rows after mapping them into the joint signal/noise coordinates.
        observation = np.concatenate((effective, self.noise_factor), axis=1)
        features = self.atoms @ observation
        u, singular, vh = np.linalg.svd(features, full_matrices=False)
        # Refer the rank threshold to the unprojected factor so roundoff in an
        # atom lying in the observation null space does not create a mode.
        scale = np.max(np.linalg.norm(observation, axis=0))
        cutoff = max(observation.shape) * np.finfo(float).eps * np.maximum(singular[:, :1], scale)
        row = np.arange(len(effective))
        weights = np.zeros_like(singular, dtype=np.complex128)
        np.divide(vh[row, :, row].conj(), singular, out=weights, where=singular > cutoff)
        coefficients = weights[:, None, :] @ u.conj().swapaxes(-1, -2)
        return (coefficients @ self.atoms)[:, 0, :]

    def residual(self, rx, effective, covariance):
        rhs = effective.conj().T
        residual = rx @ covariance - rhs
        if self.atoms is not None:
            residual = np.einsum("id,ijd->ij", residual, self.atoms.conj())
            rhs = np.einsum("id,ijd->ij", rhs, self.atoms.conj())
        return float(np.linalg.norm(residual) / max(1.0, np.linalg.norm(rhs)))


def fit_receiver(H, noise, atoms=None):
    """Return ``(B, mean_mse)`` for unit-variance independent grid symbols.

    The observation is ``y = H @ x + n`` with independent additive noise
    of covariance ``noise``. The estimate is ``B @ y``. If supplied,
    ``atoms[j, i]`` is the j-th allowable row direction for output i.
    The solve permits singular observation covariance and dependent atom rows.
    """
    effective = _array(H, "H", 2)
    d = len(effective)
    if d == 0 or effective.shape != (d, d):
        raise ValueError("H must be a nonempty square matrix")
    rx, mse, _, _ = _Receiver(noise, atoms, d).solve(effective)
    return rx, mse


class _WindowProblem:
    def __init__(self, left, synthesis, noise, basis, blocks, atoms):
        self.left = _array(left, "left", 2)
        self.synthesis = _array(synthesis, "synthesis", 2)
        basis = _array(basis, "basis", 2, real=True)
        self.block_length = len(basis)
        scale = np.max(np.abs(basis), initial=0.0)
        if self.block_length == 0 or not np.allclose(basis, basis[::-1], rtol=0, atol=1e-12 * scale):
            raise ValueError("basis must have a nonempty sample axis and even columns")
        self.basis = (basis + basis[::-1]) / 2
        self.blocks = index(blocks)
        d = len(self.left)
        n = self.blocks * self.block_length
        if d == 0 or self.blocks <= 0 or self.left.shape != (d, n) or self.synthesis.shape != (n, d):
            raise ValueError("left and synthesis must have shapes (d, blocks*L) and (blocks*L, d)")
        self.receiver = _Receiver(noise, atoms, d)

    def window(self, theta):
        log_window = self.basis @ theta
        window = np.exp(log_window - log_window.max())
        if np.any(window == 0) or not np.isfinite(window).all():
            raise ValueError("TX log window exceeds floating-point range")
        return window * np.sqrt(self.block_length / np.dot(window, window))

    def evaluate(self, theta, window=None):
        if window is None:
            window = self.window(theta)
        effective = self.left @ (np.tile(window, self.blocks)[:, None] * self.synthesis)
        rx, mse, error, covariance = self.receiver.solve(effective)

        # Envelope gradient. An optimal RX makes the loss stationary along its
        # allowable row directions, so differentiate the MSE with the RX held fixed.
        signal_gradient = rx.conj().T @ error
        weighted_left = (self.left.conj().T @ signal_gradient).conj()
        sample_gradient = np.sum((weighted_left * self.synthesis).real, axis=1)
        window_gradient = sample_gradient.reshape(self.blocks, self.block_length).sum(axis=0)
        window_jacobian = window[:, None] * (self.basis - (window**2 @ self.basis) / self.block_length)
        gradient = (2 / len(rx)) * (window_gradient @ window_jacobian)
        return mse, gradient, effective, rx, covariance

    def objective(self, theta):
        mse, gradient, _, _, _ = self.evaluate(theta)
        return mse, gradient


def _shrink_to_flat(problem, theta, hook, flat_feasible, steps):
    """Probe a ray toward flat and retain an evaluated feasible point."""
    upper = 1.0
    lower = 0.0 if flat_feasible else None
    for step in range(1, steps + 1):
        fraction = 2.0**-step if lower is None else (upper + lower) / 2
        if hook(fraction * theta, problem.window(fraction * theta)):
            lower = fraction
        else:
            upper = fraction
    return lower


def optimize(
    left, synthesis, noise, basis, blocks, atoms=None, *, feasible=None, starts=None,
    n_random=4, seed=0, bounds=(-1.0, 1.0), maxiter=100, shrink_steps=24,
):
    """Fit a positive even TX window and an exact per-window linear RX.

    For L samples per block, ``basis`` has shape (L, k). Each window is
    proportional to ``exp(basis @ theta)`` and has squared norm L. The same
    window multiplies every block of the original flat synthesis operator.
    ``left`` already includes the fixed channel and CP analysis. The analyzer
    noise stays fixed while fitting the TX and RX.

    Run box-constrained L-BFGS-B from flat and caller-supplied ``starts``. When
    ``starts`` is omitted, add ``n_random`` uniform starts using ``seed``. The
    optional deterministic ``feasible(theta, window)`` hook is checked at all
    starts and endpoints. Infeasible endpoints can be repaired on their flat
    ray within ``shrink_steps`` hook probes. Selection compares evaluated MSEs
    across feasible starts, endpoints, and repairs. Trace residuals include the
    box-projected TX gradient and relative RX normal-equation residual.
    """
    problem = _WindowProblem(left, synthesis, noise, basis, blocks, atoms)
    k = problem.basis.shape[1]
    box = np.asarray(bounds, dtype=float)
    if box.shape == (2,):
        box = np.broadcast_to(box, (k, 2))
    if box.shape != (k, 2) or not np.isfinite(box).all() or np.any(box[:, 0] > 0) or np.any(box[:, 1] < 0):
        raise ValueError("bounds must give one finite interval or k finite intervals containing zero")
    lower, upper = box.T
    flat = np.zeros(k)
    maxiter, shrink_steps = index(maxiter), index(shrink_steps)
    if maxiter < 1 or shrink_steps < 0:
        raise ValueError("maxiter must be positive and shrink_steps nonnegative")
    if starts is None:
        n_random = index(n_random)
        if n_random < 0:
            raise ValueError("n_random must be nonnegative")
        rng = np.random.default_rng(seed)
        starts = rng.uniform(lower, upper, size=(n_random, k)) if k else []
    all_starts = [flat]
    for start in starts:
        start = _array(start, "start", 1, real=True)
        if start.shape != (k,) or np.any(start < lower) or np.any(start > upper):
            raise ValueError("each start must be a length-k vector inside bounds")
        all_starts.append(start.copy())

    trace = []
    best = None
    selected = None

    def hook(theta, window):
        return feasible is None or bool(feasible(theta.copy(), window.copy()))

    def record(theta, start_index, stage, *, nit=0, nfev=0, success=None, status=None, fraction=None):
        nonlocal best, selected
        window = problem.window(theta)
        mse, gradient, effective, rx, covariance = problem.evaluate(theta, window)
        box_violation = float(np.max(np.abs(theta - np.clip(theta, lower, upper)), initial=0.0))
        in_bounds = box_violation == 0.0
        physical = hook(theta, window)
        allowed = in_bounds and physical
        projected = theta - np.clip(theta - gradient, lower, upper)
        candidate = {
            "start_index": start_index, "stage": stage, "theta": theta.tolist(),
            "objective": mse, "iterations": nit, "function_evaluations": nfev,
            "success": success, "status": status, "shrink_fraction": fraction,
            "box_feasible": in_bounds, "physical_feasible": physical, "feasible": allowed,
            "box_violation_inf": box_violation,
            "window_energy_residual": float(abs(np.mean(window**2) - 1)),
            "tx_projected_gradient_inf": float(np.max(np.abs(projected), initial=0.0)),
            "rx_normal_residual": problem.receiver.residual(rx, effective, covariance),
            "selected": False,
        }
        trace.append(candidate)
        if allowed and (best is None or mse < best.mse):
            if selected is not None:
                selected["selected"] = False
            best = OperatorResult(theta.copy(), window, effective, problem.receiver.noise, rx, mse, trace)
            candidate["selected"] = True
            selected = candidate
        return physical

    flat_feasible = False
    for start_index, start in enumerate(all_starts):
        initial_feasible = record(start, start_index, "initial")
        if start_index == 0:
            flat_feasible = initial_feasible
        if np.any(lower < upper):
            fitted = minimize(
                problem.objective, start, jac=True, bounds=box, method="L-BFGS-B",
                options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8},
            )
            endpoint = fitted.x
            nit, nfev = int(fitted.nit), int(fitted.nfev)
            success, status = bool(fitted.success), str(fitted.message)
        else:
            endpoint, nit, nfev, success, status = start, 0, 0, True, "TX fixed by bounds"
        endpoint_feasible = record(endpoint, start_index, "converged", nit=nit, nfev=nfev,
                                   success=success, status=status)
        if not endpoint_feasible and shrink_steps:
            fraction = _shrink_to_flat(problem, endpoint, hook, flat_feasible, shrink_steps)
            if fraction is not None:
                record(fraction * endpoint, start_index, "shrunk", fraction=fraction)

    if best is None:
        raise NoFeasibleCandidate(trace)
    return best
