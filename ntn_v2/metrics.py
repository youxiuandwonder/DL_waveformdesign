"""Common NTN V2 resource and paired finite-constellation metrics."""

import numpy as np
from scipy.signal import resample
from scipy.special import ndtr

from ntn.matrix import partition


def qpsk(seed, count, dimension):
    signs = 2 * np.random.default_rng(seed).integers(0, 2, (2, count, dimension)) - 1
    return (signs[0] + 1j * signs[1]) / np.sqrt(2)


def proper_noise(seed, count, dimension, variance=1.0):
    values = np.random.default_rng(seed).standard_normal((2, count, dimension))
    return np.sqrt(variance / 2) * (values[0] + 1j * values[1])


def normalized_frobenius_difference(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), np.finfo(float).tiny))


class ResourceGate:
    """Screen a finite waveform ensemble using one identical interpolation convention."""

    def __init__(self, g0, structure, blocks, config):
        self.g0 = g0
        self.structure = structure
        self.blocks = blocks
        self.config = config
        self.expected_energy = float(np.linalg.norm(g0) ** 2)
        self.rates = {
            split: qpsk(config[f"{split}_seed"], config["qpsk_frames"], g0.shape[1])
            for split in ("calibration", "validation")
        }
        self.factor = config["oversampling"]
        frequency = np.fft.fftfreq(len(g0) * self.factor, d=1 / self.factor)
        self.out_of_band = np.abs(frequency) > (max(map(abs, structure.active)) + .5) / structure.n
        self.reference = {split: self.measure(g0, split) for split in self.rates}

    def measure(self, g, split):
        samples = self.rates[split] @ g.T
        energy = np.sum(np.abs(samples) ** 2, axis=1)
        upsampled = resample(samples, samples.shape[1] * self.factor, axis=1)
        blocks = np.abs(upsampled.reshape(len(samples), self.blocks, -1)) ** 2
        peak_ratio = blocks.max(axis=2) / np.maximum(blocks.mean(axis=2), np.finfo(float).tiny)
        spectrum = np.abs(np.fft.fft(upsampled, axis=1)) ** 2
        leakage_ratio = spectrum[:, self.out_of_band].sum() / spectrum.sum()
        return {
            "expected_frame_energy": float(np.linalg.norm(g) ** 2),
            "frame_energy_quantiles_01_50_99": np.quantile(energy, [.01, .5, .99]).tolist(),
            "papr_db_quantiles_50_95_99": (10 * np.log10(np.quantile(peak_ratio, [.5, .95, .99]))).tolist(),
            "oob_db": float(10 * np.log10(max(leakage_ratio, np.finfo(float).tiny))),
        }

    def check(self, g, split="calibration"):
        measured = self.measure(g, split)
        reference = self.reference[split]
        residuals = {
            "expected_energy": abs(measured["expected_frame_energy"] / self.expected_energy - 1)
            - self.config["relative_expected_energy_error"],
            "p99_papr_db": measured["papr_db_quantiles_50_95_99"][-1] - reference["papr_db_quantiles_50_95_99"][-1]
            - self.config["p99_papr_increase_db"],
            "oob_db": measured["oob_db"] - reference["oob_db"] - self.config["oob_increase_db"],
        }
        return {**measured, "constraint_residuals": residuals,
                "passed": all(np.isfinite(value) and value <= 0 for value in residuals.values())}


def conditioned_ser(transfer, covariance, symbols):
    """Integrate independent real/imaginary AWGN axes conditional on every test word."""
    predicted = symbols @ transfer.T
    variance = np.maximum(np.asarray(covariance).diagonal().real, np.finfo(float).tiny)
    deviation = np.sqrt(variance / 2)
    re = predicted.real * np.sign(symbols.real) / deviation
    im = predicted.imag * np.sign(symbols.imag) / deviation
    return float(np.mean(1 - ndtr(re) * ndtr(im)))


def hard_metrics(estimated, symbols):
    re = (estimated.real >= 0) != (symbols.real >= 0)
    im = (estimated.imag >= 0) != (symbols.imag >= 0)
    return {"ser": float(np.mean(re | im)), "ber": float((np.mean(re) + np.mean(im)) / 2),
            "mse": float(np.mean(np.abs(estimated - symbols) ** 2)),
            "symbol_errors": int(np.count_nonzero(re | im)), "symbols": int(symbols.size)}


def operator_metrics(g, left, equalizer, analysis, covariance, blocks, bins):
    effective = equalizer @ left @ g
    components = partition(effective, blocks, bins)
    gram = g.conj().T @ g
    received = left @ g
    received_gram = received.conj().T @ received
    noise = equalizer @ covariance @ equalizer.conj().T
    raw_noise = np.trace(covariance).real / max(np.linalg.norm(analysis) ** 2, np.finfo(float).tiny)

    def offdiagonal_energy(matrix):
        return float(np.linalg.norm(matrix - np.diag(matrix.diagonal())) ** 2)

    return {"desired_energy": components.signal_energy, "ici_energy": components.ici_energy,
            "isi_energy": components.isi_energy, "diagonal_mismatch": float(np.mean(np.abs(effective.diagonal() - 1) ** 2)),
            "tx_gram_offdiagonal_energy": offdiagonal_energy(gram),
            "post_channel_gram_offdiagonal_energy": offdiagonal_energy(received_gram),
            "noise_enhancement_vs_time_variance": float(noise.diagonal().real.mean() / raw_noise)}


def paired_interval(differences, seed, draws):
    sample = np.asarray(differences, dtype=float)
    rows = np.random.default_rng(seed).integers(0, len(sample), (draws, len(sample)))
    return {"mean": float(sample.mean()), "ci95": np.quantile(sample[rows].mean(axis=1), [.025, .975]).tolist(),
            "by_channel": sample.tolist()}