"""V4 geometry and independent draws on the V3 time-domain substrate."""

from dataclasses import dataclass

import numpy as np

from ntn_v2.metrics import proper_noise, qpsk
from ntn_v3.channel_study import synthetic


@dataclass(frozen=True)
class Geometry:
    g: np.ndarray
    a0: np.ndarray
    fft: int
    cp: int
    active: tuple[int, ...]
    blocks: int
    fs: float

    @property
    def sample_count(self):
        return self.g.shape[0]

    @property
    def dimension(self):
        return self.g.shape[1]

    @property
    def sample_power(self):
        return float(np.linalg.norm(self.g) ** 2 / self.sample_count)


@dataclass(frozen=True)
class PhysicalDraw:
    h: np.ndarray
    a: np.ndarray
    taps: np.ndarray
    lags: np.ndarray
    metadata: dict

    @property
    def left(self):
        return self.a @ self.h


def geometry(config):
    """Build the CP synthesis and matching active-bin DFT analysis."""
    fft, cp, blocks = config["n_fft"], config["n_cp"], config["symbols"]
    active = np.array(config["active_bins"])
    synthesis = np.exp(2j * np.pi * np.arange(-cp, fft)[:, None] * active / fft)
    synthesis /= np.sqrt(fft + cp)
    analysis = np.exp(-2j * np.pi * active[:, None] * np.arange(fft) / fft)
    analysis /= np.sqrt(fft)
    analysis = np.pad(analysis, ((0, 0), (cp, 0)))
    return Geometry(
        np.kron(np.eye(blocks), synthesis),
        np.kron(np.eye(blocks), analysis),
        int(fft), int(cp), tuple(config["active_bins"]), int(blocks), float(config["sample_rate_hz"]),
    )


def seed_for(config, cell_id, split, draw_index):
    """Reserve a block of 1000 integer seeds for each delay/Doppler cell."""
    if split not in ("development", "evaluation"):
        raise ValueError(f"Unknown split {split}")
    if not (0 <= draw_index < config["draws"][split] <= 1000):
        raise ValueError("Draw index outside the preregistered split")
    if not (0 <= cell_id < len(config["delay"]) * len(config["doppler"])):
        raise ValueError("Cell outside the preregistered grid")
    return int(config["seeds"][f"{split}_base"] + 1000 * cell_id + draw_index)


def lag_matrix(taps, lags):
    """Map signed integer tap support to a zero-extended payload matrix."""
    size = len(taps)
    output_time = np.arange(size)[:, None]
    input_time = output_time - lags
    valid = (input_time >= 0) & (input_time < size)
    rows = np.broadcast_to(output_time, input_time.shape)
    channel = np.zeros((size, size), dtype=np.complex128)
    channel[rows[valid], input_time[valid]] = taps[valid]
    return channel


def physical_metadata(geom, baseband_rows, lags, origin, delay, doppler):
    delays = np.asarray(origin["path_delays_s"])
    powers = np.asarray(origin["path_powers"])
    frequencies = np.asarray(origin["path_doppler_hz"])
    delay99 = delays[np.searchsorted(np.cumsum(powers), .99, side="left")]
    mean_delay = float(powers @ delays)
    delay_rms = np.sqrt(powers @ (delays - mean_delay) ** 2)
    mean_frequency = float(powers @ frequencies)
    frequency_rms = np.sqrt(powers @ (frequencies - mean_frequency) ** 2)

    lag_powers = np.mean(abs(baseband_rows) ** 2, axis=0)
    lag_powers /= lag_powers.sum()
    sampled99 = lags[np.searchsorted(np.cumsum(lag_powers), .99, side="left")]
    midpoint = (baseband_rows[1:] + baseband_rows[:-1]) / 2
    derivative = (baseband_rows[1:] - baseband_rows[:-1]) * geom.fs / (2j * np.pi)
    measured_mean = np.vdot(midpoint, derivative).real / np.vdot(midpoint, midpoint).real
    measured_rms = np.linalg.norm(derivative - measured_mean * midpoint) / np.linalg.norm(midpoint)
    return {
        **origin,
        "rho_tau_target": float(delay),
        "rho_nu_target": float(doppler),
        "rho_tau_path_p99": float(delay99 * geom.fs / geom.cp),
        "rho_tau_discrete_p99": float(sampled99 / geom.cp),
        "rho_nu_path_rms": float(frequency_rms / (geom.fs / geom.fft)),
        "rho_nu_discrete_estimate": float(measured_rms / (geom.fs / geom.fft)),
        "max_path_delay_s": float(delays.max()),
        "rms_path_delay_s": float(delay_rms),
        "max_abs_path_doppler_hz": float(abs(frequencies).max()),
        "rms_path_doppler_hz": float(frequency_rms),
        "out_of_cp_tap_power_fraction": float(lag_powers[(lags < 0) | (lags > geom.cp)].sum()),
        "frame_tap_pdp": lag_powers.tolist(),
        "first_lag": int(lags[0]),
        "last_lag": int(lags[-1]),
        "subcarrier_spacing_hz": float(geom.fs / geom.fft),
    }


def draw(geom, delay, doppler, seed):
    """Draw one independently phased physical channel with ideal common correction.

    The V3 path generator fixes the furthest configured delay. The path-energy
    p99, finite-record tap p99, and Doppler measurements are reported separately.
    """
    count = geom.sample_count
    # Condition V3 draws on the furthest path carrying enough energy to set p99.
    for attempt in range(32):
        physical_seed = seed + 10_000_000 * attempt
        taps, lags, metadata = synthetic(
            count, geom.fs, physical_seed, delay * geom.cp, doppler, geom.fs / geom.fft,
        )
        if metadata["path_powers"][-1] > .01:
            break
    else:
        raise RuntimeError(f"Could not draw a channel at the configured p99 for seed {seed}")
    metadata.update(experiment_seed=seed, sampling_rejections=attempt)
    local = taps[np.arange(count) - lags[0]]
    time = np.arange(count) / geom.fs
    compensation = np.exp(
        -2j * np.pi * (metadata["common_hz"] * time + .5 * metadata["drift_hz_per_s"] * time ** 2)
    )
    physical = physical_metadata(geom, local * compensation[:, None], lags, metadata, delay, doppler)
    return PhysicalDraw(lag_matrix(local, lags), geom.a0 * compensation, local, lags, physical)


def trial(geom, seed, snr_db, words):
    """Create paired words and time-domain noise, with noise amplitude set by SNR."""
    x = qpsk(seed + 100_000_000, words, geom.dimension)
    sigma2 = geom.sample_power * 10.0 ** (-snr_db / 10.0)
    noise = proper_noise(seed + 200_000_000, words, geom.sample_count, sigma2)
    return x, noise, sigma2


def apply_signed_taps(taps, lags, words):
    """Direct zero-extended time propagation independent of lag_matrix's assignment."""
    count = taps.shape[0]
    propagated = np.zeros_like(words, dtype=np.complex128)
    for index, lag in enumerate(lags):
        if lag >= 0:
            if lag < count:
                propagated[:, lag:] += words[:, :count - lag] * taps[lag:, index]
        elif -lag < count:
            propagated[:, :count + lag] += words[:, -lag:] * taps[:count + lag, index]
    return propagated
