"""Run the standalone synthetic checks with ``pixi run python -B -m ntn.check_matrix``."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises

from .matrix import noise_covariance, partition, probe


# The short FFTs and dense products use complex128. Absolute tolerance protects
# theoretical zeros, while relative tolerance covers roundoff in nonzero entries.
ROUND_OFF = 2e-14


def check_time_frequency_operator() -> None:
    input_symbols = 2
    input_bins = 4
    output_symbols = 3
    output_bins = 2
    taps = np.array([1.0 + 0.5j, -0.25 + 0.75j, 0.5 - 0.25j])

    def observe(samples):
        frames = samples.reshape(output_symbols, input_bins)
        return np.fft.fft(frames, axis=1, norm="ortho")[:, :output_bins].ravel()

    def link(grid_vector):
        frames = grid_vector.reshape(input_symbols, input_bins)
        samples = np.fft.ifft(frames, axis=1, norm="ortho").ravel()
        received = np.convolve(samples, taps)
        received = np.pad(received, (0, output_symbols * input_bins - received.size))
        return observe(received)

    input_size = input_symbols * input_bins
    matrix = probe(link, input_size)
    assert matrix.shape == (output_symbols * output_bins, input_size)
    assert matrix.dtype == np.complex128

    # Reference coefficients follow directly from the two Fourier phases for
    # each channel path. This calculation uses neither FFTs nor matrix probes.
    expected = np.zeros_like(matrix)
    desired = np.zeros_like(matrix)
    ici = np.zeros_like(matrix)
    isi = np.zeros_like(matrix)
    for source_symbol in range(input_symbols):
        for source_bin in range(input_bins):
            col = source_symbol * input_bins + source_bin
            for source_sample in range(input_bins):
                for delay, tap in enumerate(taps):
                    time = source_symbol * input_bins + source_sample + delay
                    target_symbol, target_sample = divmod(time, input_bins)
                    for target_bin in range(output_bins):
                        row = target_symbol * output_bins + target_bin
                        phase = source_bin * source_sample - target_bin * target_sample
                        coefficient = tap * np.exp(2j * np.pi * phase / input_bins) / input_bins
                        expected[row, col] += coefficient
                        if target_symbol != source_symbol:
                            isi[row, col] += coefficient
                        elif target_bin != source_bin:
                            ici[row, col] += coefficient
                        else:
                            desired[row, col] += coefficient

    assert_allclose(matrix, expected, atol=ROUND_OFF, rtol=ROUND_OFF)
    parts = partition(matrix, input_symbols, input_bins, output_symbols, output_bins)
    assert_allclose(parts.desired, desired, atol=ROUND_OFF, rtol=ROUND_OFF)
    assert_allclose(parts.ici, ici, atol=ROUND_OFF, rtol=ROUND_OFF)
    assert_allclose(parts.isi, isi, atol=ROUND_OFF, rtol=ROUND_OFF)
    occupied = sum((part != 0).astype(int) for part in (parts.desired, parts.ici, parts.isi))
    assert_array_equal(occupied, matrix != 0)
    assert_array_equal(parts.desired + parts.ici + parts.isi, matrix)
    assert np.all(parts.signal_energy_per_output[-output_bins:] == 0)
    assert np.all(parts.isi_energy_per_output[-output_bins:] > 0)
    assert np.any(parts.ici_energy_per_output > 0)

    for part, energy in (
        (desired, parts.signal_energy_per_output),
        (ici, parts.ici_energy_per_output),
        (isi, parts.isi_energy_per_output),
    ):
        expected_energy = np.sum(np.abs(part) ** 2, axis=1)
        assert energy.dtype == np.float64
        assert_allclose(energy, expected_energy, atol=ROUND_OFF, rtol=ROUND_OFF)
    assert_allclose(parts.signal_energy, np.linalg.norm(desired) ** 2, rtol=ROUND_OFF)
    assert_allclose(parts.ici_energy, np.linalg.norm(ici) ** 2, rtol=ROUND_OFF)
    assert_allclose(parts.isi_energy, np.linalg.norm(isi) ** 2, rtol=ROUND_OFF)
    assert_allclose(
        parts.interference_energy_per_output,
        np.sum(np.abs(ici + isi) ** 2, axis=1),
        atol=ROUND_OFF,
        rtol=ROUND_OFF,
    )
    assert_allclose(parts.interference_energy, np.linalg.norm(ici + isi) ** 2, rtol=ROUND_OFF)

    rng = np.random.default_rng(72)
    vector = rng.standard_normal(input_size) + 1j * rng.standard_normal(input_size)
    assert_allclose(matrix @ vector, link(vector), atol=ROUND_OFF, rtol=ROUND_OFF)

    # One time sample at the end of symbol 0 produces a response in symbol 1.
    impulse = np.zeros((input_symbols, input_bins))
    impulse[0, -1] = 1
    impulse_grid = np.fft.fft(impulse, axis=1, norm="ortho").ravel()
    impulse_response = np.zeros(output_symbols * input_bins, dtype=np.complex128)
    impulse_response[input_bins - 1 : input_bins - 1 + taps.size] = taps
    expected_response = observe(impulse_response).reshape(output_symbols, output_bins)
    contributions = {
        "same_symbol": ((parts.desired + parts.ici) @ impulse_grid).reshape(
            output_symbols, output_bins
        ),
        "different_symbol": (parts.isi @ impulse_grid).reshape(output_symbols, output_bins),
    }
    assert_allclose(contributions["same_symbol"][0], expected_response[0], atol=ROUND_OFF)
    assert_allclose(contributions["same_symbol"][1:], 0, atol=ROUND_OFF)
    assert_allclose(contributions["different_symbol"][0], 0, atol=ROUND_OFF)
    assert_allclose(contributions["different_symbol"][1:], expected_response[1:], atol=ROUND_OFF)
    assert np.linalg.norm(expected_response[1]) > 0


def check_noise_covariance() -> None:
    receiver = np.array([[1 + 2j, 0, 1], [1, -2j, 2j]])
    noise_var = 0.65
    reference_norm = 2.0
    result = noise_covariance(receiver, noise_var, reference_norm=reference_norm)
    expected = noise_var * np.array([[6, 1], [1, 9]], dtype=np.complex128)
    assert_allclose(result.covariance, expected, atol=ROUND_OFF, rtol=ROUND_OFF)
    assert result.covariance.dtype == np.complex128
    assert result.output_variance.dtype == np.float64
    assert_allclose(result.output_variance, [3.9, 5.85], rtol=ROUND_OFF)
    assert_allclose(result.reference_variance, 2.6, rtol=ROUND_OFF)
    assert_allclose(result.noise_enhancement, [1.5, 2.25], rtol=ROUND_OFF)
    assert_allclose(result.mean_noise_enhancement, 1.875, rtol=ROUND_OFF)
    assert_array_equal(noise_covariance(receiver, 0).output_variance, [0, 0])
    assert_array_equal(noise_covariance(receiver, 0).noise_enhancement, [6, 9])

    # Rotate one receive row so conjugation has a visible effect off-diagonal.
    rotated_receiver = receiver.copy()
    rotated_receiver[1] *= 1j
    colored = noise_covariance(rotated_receiver, noise_var)
    assert_allclose(colored.covariance[0, 1], -1j * noise_var, atol=ROUND_OFF)
    assert_allclose(colored.covariance[1, 0], 1j * noise_var, atol=ROUND_OFF)

    rng = np.random.default_rng(2718)
    experiments = 160_000
    sample_shape = (receiver.shape[1], experiments)
    time_noise = np.sqrt(noise_var / 2) * (
        rng.standard_normal(sample_shape) + 1j * rng.standard_normal(sample_shape)
    )
    first = time_noise[0]
    second = first - 2j * time_noise[1] + 2j * time_noise[2]
    output_noise = np.stack(((1 + 2j) * first + time_noise[2], 1j * second))
    centered = output_noise - output_noise.mean(axis=1, keepdims=True)
    empirical = centered @ centered.conj().T / (experiments - 1)
    # For proper Gaussian draws the RMSE of each unbiased covariance entry is
    # sqrt(var_i * var_j / (experiments - 1)). Allow six times the largest RMSE.
    tolerance = 6 * colored.output_variance.max() / np.sqrt(experiments - 1)
    assert_allclose(empirical, colored.covariance, atol=tolerance, rtol=0)


def check_validation() -> None:
    assert_array_equal(probe(lambda vector: vector, np.int64(2)), np.eye(2))
    zero_operator = probe(lambda vector: np.zeros(3, dtype=np.float64), 2)
    assert zero_operator.dtype == np.complex128
    assert_array_equal(zero_operator, np.zeros((3, 2)))
    assert_raises(ValueError, probe, lambda vector: vector, True)
    assert_raises(ValueError, probe, lambda vector: vector, 0)
    assert_raises(ValueError, probe, lambda vector: vector[:, None], 2)
    assert_raises(ValueError, probe, lambda vector: np.array([np.inf]), 2)
    assert_raises(ValueError, probe, lambda vector: vector[: 1 + np.argmax(vector)], 2)
    assert_array_equal(partition(np.eye(6), 2, 3).desired, np.eye(6))
    assert_array_equal(partition(np.eye(6)[:3], 2, 3, output_symbols=1).desired, np.eye(6)[:3])
    assert_raises(ValueError, partition, np.eye(6), 3, 3)
    assert_raises(ValueError, partition, np.full((1, 1), np.nan), 1, 1)
    assert_raises(ValueError, noise_covariance, np.ones(2))
    assert_raises(ValueError, noise_covariance, [[np.inf]])
    assert_raises(ValueError, noise_covariance, np.eye(2), -1)
    assert_raises(ValueError, noise_covariance, np.eye(2), 1j)
    assert_raises(ValueError, noise_covariance, np.eye(2), reference_norm=0)
    assert_raises(ValueError, noise_covariance, np.eye(2), reference_norm=np.nan)


def main() -> None:
    check_time_frequency_operator()
    check_noise_covariance()
    check_validation()
    print("Matrix checks passed (time-frequency impulse, partition, and noise covariance).")


if __name__ == "__main__":
    main()
