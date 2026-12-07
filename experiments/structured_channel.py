"""Structured fading and noisy pilot observations for the follow-up experiment."""

import numpy as np


FAMILIES = ("two_mode", "shifted", "variable")
SPECTRA = {
    "two_mode": (1.92, 1.92, 0.08, 0.08),
    "shifted": (1.68, 1.52, 0.48, 0.32),
    "variable": (1.78, 1.62, 0.36, 0.24),
    "iid": (1.0, 1.0, 1.0, 1.0),
}
ANTENNAS = 4
OBSERVATION_VARIANCE = 0.25


def dft_basis() -> np.ndarray:
    """Return the four orthonormal complex transmit beams as columns."""
    return np.fft.fft(np.eye(ANTENNAS), axis=0, norm="ortho")


def proper_normal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def draw_channels(seed: int, family: str, count: int) -> np.ndarray:
    """Draw physical channel matrices, indexed by sample, receive, transmit."""
    spectrum = SPECTRA[family]
    family_index = tuple(SPECTRA).index(family)
    rng = np.random.default_rng(np.random.SeedSequence([seed, family_index]))
    modal = proper_normal(rng, (count, ANTENNAS, ANTENNAS)) * np.sqrt(spectrum)
    physical = modal @ dft_basis().conj().T
    if family == "shifted":
        physical *= np.exp(-0.10j * np.arange(ANTENNAS))
    if family == "variable":
        slopes = rng.uniform(-0.12, 0.12, (count, 1, 1))
        physical *= np.exp(-1j * slopes * np.arange(ANTENNAS))
    return physical


def observe_channels(h: np.ndarray, seed: int | np.random.SeedSequence) -> np.ndarray:
    """Model noisy per-coefficient complex pilot estimates of the channel."""
    rng = np.random.default_rng(seed)
    return h + np.sqrt(OBSERVATION_VARIANCE) * proper_normal(rng, h.shape)
