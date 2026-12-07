"""Synthetic P1 checks. Run with ``pixi run python -B -m ntn.check_operator_opt``."""

import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises

from .operator_opt import NoFeasibleCandidate, _WindowProblem, fit_receiver, optimize
from .operators import rx_shift_basis, tx_cosine_basis, tx_window


def complex_normal(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def check_fixed_flat_classic():
    noise = np.diag([0.25, 0.4, 1.3, 0.62])
    gains = np.array([1 + 2j, 0.7 - 0.2j, 0, -1.2j])
    for diagonal in (np.ones(len(gains)), gains):
        h = np.diag(diagonal)
        den = abs(diagonal)**2 + noise.diagonal()
        expected_rx = np.diag(diagonal.conj() / den)
        expected_mse = np.mean(noise.diagonal() / den)
        for atoms in (None, [np.eye(len(gains))]):
            result = optimize(h, np.eye(len(gains)), noise, np.empty((len(gains), 0)), 1, atoms)
            assert_array_equal(result.window, np.ones(len(gains)))
            assert_array_equal(result.effective, h)
            assert_array_equal(result.noise, noise)
            assert_allclose(result.rx, expected_rx, rtol=2e-14, atol=2e-14)
            assert_allclose(result.mse, expected_mse, rtol=2e-14)
            assert len(result.trace) == 2
            assert result.trace[0]["rx_normal_residual"] < 2e-14


def check_colored_and_complete_span():
    rng = np.random.default_rng(107)
    d = 6
    h = complex_normal(rng, (d, d))
    # A deficient H with full-rank noise also checks the zero singular values.
    h[:, -1] = h[:, -2]
    factor = complex_normal(rng, (d, d))
    noise = factor @ factor.conj().T + 0.15 * np.eye(d)
    values, vectors = np.linalg.eigh(noise)
    whitening = (vectors / np.sqrt(values)) @ vectors.conj().T
    u, singular, vh = np.linalg.svd(whitening @ h)
    expected_rx = (vh.conj().T * (singular / (1 + singular**2))) @ u.conj().T @ whitening
    expected_mse = np.mean(1 / (1 + singular**2))
    for atoms in (None, rx_shift_basis(2, [-3, -1, 2]), complex_normal(rng, (d + 2, d, d))):
        receiver, mse = fit_receiver(h, noise, atoms)
        assert_allclose(receiver, expected_rx, rtol=2e-12, atol=2e-12)
        assert_allclose(mse, expected_mse, rtol=2e-13)

    # Independently solve a restricted complex dictionary by row-wise normal
    # equations in measurement coordinates. A nonsingular dictionary Gram is
    # used here so it can serve as a reference for the observation-factor SVD.
    atoms = complex_normal(rng, (3, d, d))
    covariance = h @ h.conj().T + noise
    expected_rx = np.empty_like(h)
    for j in range(d):
        rows = atoms[:, j, :]
        atom_covariance = rows @ covariance @ rows.conj().T
        weights = np.linalg.solve(atom_covariance, rows @ h[:, j]).conj()
        expected_rx[j] = weights @ rows
    reduced, mse = fit_receiver(h, noise, atoms)
    assert_allclose(reduced, expected_rx, rtol=2e-12, atol=2e-12)
    assert mse > expected_mse


def check_singular_receiver():
    h = np.array([[1, -1j, 0], [2j, 2, 0], [0, 0, 0]], dtype=complex)
    zeros = np.zeros_like(h)
    expected_projection = np.outer(h[0].conj(), h[0]) / np.vdot(h[0], h[0])
    atoms = rx_shift_basis(1, [-3, 0, 1])
    redundant = np.concatenate((atoms, (1 - 2j) * atoms, np.zeros_like(atoms)))
    for directions in (None, redundant):
        receiver, mse = fit_receiver(h, zeros, directions)
        assert_allclose(receiver @ h, expected_projection, atol=2e-14)
        assert_allclose(mse, 2 / 3, rtol=2e-14)
        receiver, mse = fit_receiver(zeros, zeros, directions)
        assert_array_equal(receiver, zeros)
        assert mse == 1.0

    zero_noise_channel = np.diag([1, 0, 1e-6])
    noise = np.diag([0.0, 0.2, 0.0])
    expected_rx = np.diag([1.0, 0, 1e6])
    for directions in (None, redundant):
        receiver, mse = fit_receiver(zero_noise_channel, noise, directions)
        assert_allclose(receiver, expected_rx, atol=2e-14, rtol=2e-14)
        assert_allclose(mse, 1 / 3, rtol=2e-14)
    # Construct a direction orthogonal to the sole observed mode to roundoff.
    # Its tiny product with H must not fit a spurious signal by huge weights.
    observed = np.array([0.12, 0.34, 0.56])
    null_row = np.array([observed[1], -observed[0], 0.0])
    receiver, mse = fit_receiver(np.outer(observed, [0.43, 0.23, 0.36]), zeros,
                                 [np.tile(null_row, (3, 1))])
    assert_array_equal(receiver, zeros)
    assert mse == 1.0
    assert_raises(ValueError, fit_receiver, h, np.diag([0, -1e-3, 0]))
    assert_raises(ValueError, fit_receiver, h, np.triu(np.ones_like(h)))


def check_gradient_and_effective_operator():
    rng = np.random.default_rng(3718)
    block_length, blocks, d = 20, 3, 6
    basis = tx_cosine_basis(block_length)
    assert basis.shape == (20, 9)
    assert np.linalg.matrix_rank(basis) == 9
    left = complex_normal(rng, (d, blocks * block_length)) / np.sqrt(blocks * block_length)
    synthesis = complex_normal(rng, (blocks * block_length, d))
    factor = complex_normal(rng, (d, d))
    noise = factor @ factor.conj().T + 0.2 * np.eye(d)
    theta = rng.uniform(-0.55, 0.55, size=basis.shape[1])
    worst_gradient_error = 0.0
    for atoms in (None, rx_shift_basis(2, [-3, -1, 2])[:4]):
        problem = _WindowProblem(left, synthesis, noise, basis, blocks, atoms)
        _, gradient, _, _, _ = problem.evaluate(theta)
        step = 1e-5
        fd = np.array([
            (problem.objective(theta + direction)[0] - problem.objective(theta - direction)[0]) / (2 * step)
            for direction in step * np.eye(len(theta))
        ])
        worst_gradient_error = max(worst_gradient_error, np.max(abs(gradient - fd)))
        assert_allclose(gradient, fd, rtol=2e-6, atol=1e-9)
        constrained = optimize(left, synthesis, noise, basis, blocks, atoms, starts=[theta], maxiter=12)
        assert_allclose(constrained.window, tx_window(block_length, constrained.theta), rtol=1e-14)
        assert_allclose(constrained.effective, left @ np.diag(np.tile(constrained.window, blocks)) @ synthesis,
                        rtol=1e-13, atol=1e-13)
        assert constrained.mse <= min(row["objective"] for row in constrained.trace if row["stage"] == "initial")
        assert all(row["rx_normal_residual"] < 2e-13 for row in constrained.trace)
    return worst_gradient_error


def check_feasibility_and_trace():
    length = 20
    basis = tx_cosine_basis(length)[:, :1]
    left = np.eye(length)[0:1]
    synthesis = left.T
    noise = [[1.0]]
    cap = 0.15

    def feasible(theta, window):
        assert_array_equal(window, window[::-1])
        assert_allclose(np.vdot(window, window), length, rtol=1e-14)
        assert np.all(window > 0)
        return abs(theta[0]) <= cap

    result = optimize(left, synthesis, noise, basis, 1, feasible=feasible, starts=[[0.08], [0.65]])
    repeated = optimize(left, synthesis, noise, basis, 1, feasible=feasible, starts=[[0.08], [0.65]])
    assert repeated.trace == result.trace
    trace = result.trace
    assert len([row for row in trace if row["stage"] == "initial"]) == 3
    assert len([row for row in trace if row["stage"] == "converged"]) == 3
    assert [row["theta"] for row in trace if row["stage"] == "initial"] == [[0.0], [0.08], [0.65]]
    assert any(not row["feasible"] for row in trace)
    selected, = [row for row in trace if row["selected"]]
    assert selected["stage"] == "shrunk" and 0 < selected["shrink_fraction"] < 1
    assert cap - 2e-7 < result.theta[0] <= cap
    assert result.mse == min(row["objective"] for row in trace if row["feasible"])
    assert min(row["objective"] for row in trace if not row["feasible"]) < result.mse
    assert_allclose(result.mse, 1 / (1 + result.window[0]**2), rtol=1e-14)
    json.dumps(trace, allow_nan=False)

    # Flat is infeasible but the ray crosses a feasible interval at 1/4.
    def interval(theta, _window):
        return 0.24 <= theta[0] <= 0.26

    interior = optimize(left, synthesis, noise, basis, 1, feasible=interval, n_random=0)
    assert 0.25999 < interior.theta[0] <= 0.26
    try:
        optimize(left, synthesis, noise, basis, 1, feasible=lambda *_: False, n_random=0)
    except NoFeasibleCandidate as exc:
        assert len(exc.trace) == 2
        assert all(not row["selected"] and not row["physical_feasible"] for row in exc.trace)
    else:
        raise AssertionError("Expected an infeasible problem to raise NoFeasibleCandidate")

    rng = np.random.default_rng(61)
    expected = rng.uniform(-0.5, 0.8, size=(2, 1))
    seeded = optimize(left, synthesis, noise, basis, 1, bounds=(-0.5, 0.8), seed=61, n_random=2)
    starts = [row["theta"] for row in seeded.trace if row["stage"] == "initial"]
    assert_array_equal(starts, np.vstack(([0.0], expected)))


def main():
    check_fixed_flat_classic()
    check_colored_and_complete_span()
    check_singular_receiver()
    error = check_gradient_and_effective_operator()
    check_feasibility_and_trace()
    print(f"NTN operator optimizer checks passed. Maximum TX gradient error {error:.3g}.")


if __name__ == "__main__":
    main()
