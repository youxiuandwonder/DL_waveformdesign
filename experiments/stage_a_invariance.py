"""Check LMMSE invariance under independent unitary transmit and receive bases."""

import argparse
import json
import math

import numpy as np


def proper_normal(rng, shape):
    """Draw standard proper complex Gaussian entries with unit variance."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def relative_residual(actual, expected):
    """Return a relative Euclidean or Frobenius residual."""
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def lmmse(channel, observation, noise_variance):
    """Compute the LMMSE estimate and error covariance for Q = I."""
    channel_h = channel.conj().T
    receive_identity = np.eye(channel.shape[0])
    transmit_identity = np.eye(channel.shape[1])
    observation_covariance = channel @ channel_h + noise_variance * receive_identity
    gain = np.linalg.solve(observation_covariance, channel).conj().T
    error_operator = transmit_identity - gain @ channel
    error_covariance = (
        error_operator @ error_operator.conj().T
        + noise_variance * (gain @ gain.conj().T)
    )
    return gain @ observation, error_covariance


def run(seed, tolerance):
    rng = np.random.default_rng(seed)
    n_tx, n_rx = 6, 4
    sample_count = 8
    noise_variance = 0.35
    tx_identity = np.eye(n_tx)
    rx_identity = np.eye(n_rx)
    channel = proper_normal(rng, (n_rx, n_tx)) / np.sqrt(n_tx)
    signal = proper_normal(rng, (n_tx, sample_count))
    noise = np.sqrt(noise_variance) * proper_normal(rng, (n_rx, sample_count))
    observation = channel @ signal + noise

    # Each coordinate change is generated from a separate complex QR draw.
    tx_basis, _ = np.linalg.qr(proper_normal(rng, (n_tx, n_tx)))
    rx_basis, _ = np.linalg.qr(proper_normal(rng, (n_rx, n_rx)))
    tx_basis_h = tx_basis.conj().T
    rx_basis_h = rx_basis.conj().T
    transformed_channel = rx_basis @ channel @ tx_basis_h
    transformed_signal = tx_basis @ signal
    transformed_noise = rx_basis @ noise
    transformed_observation = rx_basis @ observation

    estimate, covariance = lmmse(channel, observation, noise_variance)
    transformed_estimate, transformed_covariance = lmmse(
        transformed_channel, transformed_observation, noise_variance
    )
    # Check the error-propagation covariance against the transmit-space formula.
    posterior_covariance = np.linalg.solve(
        tx_identity + channel.conj().T @ channel / noise_variance, tx_identity
    )
    noise_covariance = noise_variance * rx_identity
    trace = float(np.trace(covariance).real)
    transformed_trace = float(np.trace(transformed_covariance).real)
    residuals = {
        "tx_unitarity": relative_residual(tx_basis_h @ tx_basis, tx_identity),
        "rx_unitarity": relative_residual(rx_basis_h @ rx_basis, rx_identity),
        "transformed_observation_model": relative_residual(
            transformed_channel @ transformed_signal + transformed_noise,
            transformed_observation,
        ),
        "lmmse_covariance_formula": relative_residual(covariance, posterior_covariance),
        "lmmse_error_covariance": relative_residual(
            transformed_covariance, tx_basis @ covariance @ tx_basis_h
        ),
        "lmmse_estimate_equivariance": relative_residual(transformed_estimate, tx_basis @ estimate),
        "white_noise_covariance": relative_residual(
            rx_basis @ noise_covariance @ rx_basis_h, noise_covariance
        ),
        "lmmse_error_trace": abs(transformed_trace - trace) / abs(trace),
    }

    # Omit the receive basis in H while keeping the observation in that basis.
    wrong_estimate, _ = lmmse(channel @ tx_basis_h, transformed_observation, noise_variance)
    negative_control = relative_residual(wrong_estimate, tx_basis @ estimate)
    passed = (
        all(math.isfinite(residual) and residual <= tolerance for residual in residuals.values())
        and math.isfinite(negative_control)
        and negative_control > tolerance
    )
    return {
        "passed": passed,
        "seed": seed,
        "tolerance": tolerance,
        "channel_shape": [n_rx, n_tx],
        "sample_count": sample_count,
        "noise_variance": noise_variance,
        "lmmse_error_trace": {"original": trace, "transformed": transformed_trace},
        "residuals": {**residuals, "negative_control_estimate": negative_control},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--tolerance must be finite and positive")
    result = run(args.seed, args.tolerance)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
