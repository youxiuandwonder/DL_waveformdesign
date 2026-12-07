"""Check classical solutions for a proper complex baseband channel.

The receive checks use y = H x + n with independent x and n, E[x x^H] = I,
and E[n n^H] = noise_variance * I. The transmit checks allow an optimized
input covariance under a total power budget and use perfect channel knowledge.
"""

import argparse
import json
import math

import numpy as np


def proper_complex_normal(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def channel_with_singular_values(rng, shape, singular_values):
    rank = len(singular_values)
    left, _ = np.linalg.qr(proper_complex_normal(rng, (shape[0], rank)))
    right, _ = np.linalg.qr(proper_complex_normal(rng, (shape[1], rank)))
    return (left * singular_values) @ right.conj().T


def relative_residual(actual, reference):
    return float(np.linalg.norm(actual - reference) / max(1.0, np.linalg.norm(reference)))


def check_lmmse(channel, noise_variance):
    n_rx, n_tx = channel.shape
    adjoint = channel.conj().T
    receive_covariance = channel @ adjoint + noise_variance * np.eye(n_rx)
    # Solve R_yy W^H = H for the estimator x_hat = W y.
    dense_filter = np.linalg.solve(receive_covariance, channel).conj().T
    error_map = np.eye(n_tx) - dense_filter @ channel
    dense_covariance = (
        error_map @ error_map.conj().T + noise_variance * dense_filter @ dense_filter.conj().T
    )

    # Each observed mode is scalar. Unobserved input dimensions retain unit error.
    left, singular_values, right_h = np.linalg.svd(channel, full_matrices=True)
    right = right_h.conj().T
    n_modes = singular_values.size
    denominators = singular_values**2 + noise_variance
    svd_filter = (right[:, :n_modes] * (singular_values / denominators)) @ left[:, :n_modes].conj().T
    mode_errors = np.ones(n_tx)
    mode_errors[:n_modes] = noise_variance / denominators
    svd_covariance = (right * mode_errors) @ right_h
    dense_trace = float(np.trace(dense_covariance).real)
    reference_trace = float(mode_errors.sum())

    return {
        "shape": list(channel.shape),
        "noise_variance": noise_variance,
        "mse": dense_trace,
        "reference_mse": reference_trace,
        "residuals": {
            "filter": relative_residual(dense_filter, svd_filter),
            "error_covariance": relative_residual(dense_covariance, svd_covariance),
            "error_trace": abs(dense_trace - reference_trace) / max(1.0, reference_trace),
        },
    }


def water_fill(gains, noise_variance, power_budget):
    """Allocate modal power to maximize sum(log(1 + gains * power / noise))."""
    power = np.zeros_like(gains)
    usable = np.flatnonzero(gains > 0)
    if usable.size == 0 or power_budget == 0:
        return power

    order = usable[np.argsort(gains[usable])[::-1]]
    floors = noise_variance / gains[order]
    # Shift the sorted noise floors to preserve resolution for small budgets.
    offsets = floors - floors[0]
    counts = np.arange(1, offsets.size + 1)
    candidate_levels = (power_budget + np.cumsum(offsets)) / counts
    active_count = np.count_nonzero(candidate_levels > offsets)
    power[order[:active_count]] = candidate_levels[active_count - 1] - offsets[:active_count]
    return power


def check_water_filling(gains, noise_variance, power_budget, expected=None):
    power = water_fill(gains, noise_variance, power_budget)
    # For a concave objective these KKT conditions certify global optimality.
    marginal_rates = gains / (noise_variance + gains * power)
    active = power > 0
    inactive = ~active
    multiplier = float(marginal_rates[active].mean() if np.any(active) else marginal_rates.max())
    rate_scale = max(1.0, multiplier)
    power_scale = max(1.0, power_budget)
    slack = power_budget - float(power.sum())
    residuals = {
        "nonnegative_power": max(0.0, -float(power.min())) / power_scale,
        "power_budget": max(0.0, -slack) / power_scale,
        "budget_complementarity": abs(slack / power_scale * (multiplier / rate_scale)),
        "active_stationarity": float(np.max(np.abs(marginal_rates[active] - multiplier), initial=0.0)) / rate_scale,
        "inactive_stationarity": float(np.max(marginal_rates[inactive] - multiplier, initial=0.0)) / rate_scale,
    }
    result = {
        "gains": gains.tolist(),
        "noise_variance": noise_variance,
        "power_budget": power_budget,
        "power": power.tolist(),
        "capacity_nats_per_use": float(np.log1p(gains * power / noise_variance).sum()),
        "residuals": residuals,
    }
    if expected is not None:
        reference = np.array(expected)
        result["reference_power"] = reference.tolist()
        residuals["analytic_power"] = relative_residual(power, reference)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance must be finite and nonnegative")

    rng = np.random.default_rng(args.seed)
    tall = proper_complex_normal(rng, (6, 3))
    wide = proper_complex_normal(rng, (3, 6))
    lmmse = {
        "tall": check_lmmse(tall, 0.25),
        "wide": check_lmmse(wide, 0.8),
        "rank_deficient_tall": check_lmmse(channel_with_singular_values(rng, (7, 4), [2.0, 0.5]), 0.05),
        "rank_deficient_wide": check_lmmse(channel_with_singular_values(rng, (3, 7), [2.0, 0.5]), 0.05),
        "ill_conditioned": check_lmmse(
            channel_with_singular_values(rng, (5, 4), [3.0, 1e-2, 1e-5, 1e-8]), 1e-3
        ),
        "zero_channel": check_lmmse(np.zeros((2, 4), dtype=complex), 1.0),
    }
    water_filling = {
        "rectangular_complex_channel": check_water_filling(np.linalg.svd(wide, compute_uv=False)**2, 0.8, 1.4),
        "unequal_active_modes": check_water_filling(np.array([1.0, 4.0]), 1.0, 2.0, [0.625, 1.375]),
        "activation_boundary": check_water_filling(np.array([4.0, 1.0, 0.0]), 1.0, 0.75, [0.75, 0.0, 0.0]),
        "equal_modes": check_water_filling(np.array([2.0, 0.0, 2.0]), 0.5, 3.0, [1.5, 0.0, 1.5]),
        "zero_budget": check_water_filling(np.array([4.0, 1.0, 0.0]), 1.0, 0.0, [0.0, 0.0, 0.0]),
        "zero_channel": check_water_filling(np.zeros(3), 1.0, 2.0, [0.0, 0.0, 0.0]),
    }
    max_residual = max(
        residual for case in (*lmmse.values(), *water_filling.values()) for residual in case["residuals"].values()
    )
    passed = max_residual <= args.tolerance
    print(json.dumps({
        "passed": passed,
        "seed": args.seed,
        "tolerance": args.tolerance,
        "max_residual": max_residual,
        "lmmse": lmmse,
        "water_filling": water_filling,
    }, indent=2, sort_keys=True, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
