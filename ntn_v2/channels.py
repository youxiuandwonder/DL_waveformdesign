"""V2 physical and synthetic channels with full signed-lag output support."""

from dataclasses import dataclass
from numbers import Integral
import os
from pathlib import Path

import numpy as np

from ntn.link import load_upstream

CARRIER_HZ = 2e9
LIGHT_SPEED_MPS = 299_792_458.0
SAMPLE_RATE_HZ = 480_000.0
NOMINAL_CFO_HZ = 12_000.0
TERMINAL_SPEED_MPS = 50.0
RESIDUAL_CFO_HZ = 180.0
EARTH_RADIUS_M = 6_371_000.0
ORBIT_HEIGHT_M = 600_000.0
EARTH_MU_M3_S2 = 3.986004418e14
ORBIT_RADIUS_M = EARTH_RADIUS_M + ORBIT_HEIGHT_M
# Nonrotating spherical Earth, circular orbit, time origin at an overhead pass.
RANGE_ACCELERATION_MPS2 = (
    EARTH_RADIUS_M * EARTH_MU_M3_S2 / (ORBIT_RADIUS_M**2 * ORBIT_HEIGHT_M)
)
CHIRP_HZ_PER_S = -CARRIER_HZ * RANGE_ACCELERATION_MPS2 / LIGHT_SPEED_MPS
KINDS = tuple(f"CH{i}" for i in range(8))


@dataclass(frozen=True)
class SyntheticChannel:
    taps: np.ndarray
    first_lag: int
    path_delays_s: np.ndarray
    parameters: dict
    source: dict

    def apply(self, samples):
        values = np.asarray(samples, dtype=np.complex128)
        width = self.taps.shape[1]
        if (values.ndim != 1 or values.size != self.taps.shape[0] - width + 1
                or not np.all(np.isfinite(values))):
            raise ValueError("Expected a finite transmit vector of the generated channel's input length")
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(values, width - 1), width)
        return np.einsum("ij,ij->i", self.taps, windows[:, ::-1])


def _openntn_channel(kind, sample_count, sample_rate_hz, seed, upstream, worker,
                     *, terminal_speed_mps=TERMINAL_SPEED_MPS, satellite_doppler_hz=NOMINAL_CFO_HZ):
    if upstream is None:
        upstream = load_upstream()
    generate = worker if callable(worker) else upstream.generate_openntn_channel
    executable = None if callable(worker) else worker or os.environ.get("OPENNTN_PYTHON")
    channel = generate(
        sample_count, sample_rate_hz=sample_rate_hz, seed=seed, model="A",
        carrier_hz=CARRIER_HZ, delay_spread_s=0.1e-6 if kind == "CH5" else 10e-6,
        height_m=ORBIT_HEIGHT_M, elevation_deg=50.0, terminal_speed_mps=terminal_speed_mps,
        satellite_doppler_hz=satellite_doppler_hz, backend="openntn21", python=executable,
    )
    # Return the upstream type and preserve the unchanged native taps and support.
    return type(channel)(
        channel.taps, channel.first_lag, channel.path_delays_s,
        {**channel.parameters, "kind": kind, "nominal_doppler_hz": satellite_doppler_hz},
        {**channel.source, "waveform_design_revision": upstream.revision},
    )


def _synthetic_channel(kind, sample_count, sample_rate_hz, seed):
    if kind == "CH0":
        path_lags, gains = [0], [1]
    elif kind in ("CH2", "CH7"):
        path_lags, gains = [0, 2, 8], [1, 0.35j, -0.55]
    else:
        path_lags, gains = [0, 2], [1, 0.35j]
    path_lags = np.asarray(path_lags)
    gains = np.asarray(gains, dtype=np.complex128)
    gains /= np.linalg.norm(gains)
    path_delays = path_lags / sample_rate_hz
    nominal_cfo = NOMINAL_CFO_HZ if kind in ("CH3", "CH4", "CH7") else 0.0
    residual_cfo = RESIDUAL_CFO_HZ if kind == "CH4" else 0.0
    chirp = CHIRP_HZ_PER_S if kind == "CH7" else 0.0
    first_lag = -6 if chirp else 0
    last_lag = int(path_lags[-1])
    if chirp:
        # Include the complete signed sinc support under the largest delay in the output.
        # The geometric expansion is intended only for short arcs around the overhead pass.
        max_lag = last_lag
        drift_per_s2 = RANGE_ACCELERATION_MPS2 / (2 * LIGHT_SPEED_MPS)
        end_time_s = (sample_count + max_lag + 6) / sample_rate_hz
        if end_time_s > 1.0:
            raise ValueError("CH7's local overhead-pass approximation supports windows up to one second")
        last_lag = max_lag + 6 + int(np.ceil(sample_rate_hz * drift_per_s2 * end_time_s**2))
    lags = np.arange(first_lag, last_lag + 1)
    times = np.arange(first_lag, sample_count + last_lag) / sample_rate_hz
    phase = 2 * np.pi * ((nominal_cfo + residual_cfo) * times + 0.5 * chirp * times**2)
    if chirp:
        delay_offset = -0.5 * chirp * times**2 / CARRIER_HZ
        offsets = lags[None, :, None] - path_lags[None, None, :] - sample_rate_hz * delay_offset[:, None, None]
        taps = np.sinc(offsets) @ gains
    else:
        gain_lags = np.zeros(lags.size, dtype=np.complex128)
        gain_lags[path_lags] = gains
        taps = np.broadcast_to(gain_lags, (times.size, lags.size))
    taps = taps * np.exp(1j * phase[:, None])
    taps.flags.writeable = False
    path_delays.flags.writeable = False
    parameters = {
        "kind": kind, "num_samples": sample_count, "seed": seed, "sample_rate_hz": sample_rate_hz,
        "carrier_hz": CARRIER_HZ, "nominal_doppler_hz": nominal_cfo,
        "residual_cfo_hz": residual_cfo, "doppler_rate_hz_per_s": chirp,
        "path_delays_reference_time_s": 0.0,
        "path_gains_at_reference_time": [[g.real, g.imag] for g in gains],
    }
    if chirp:
        parameters["range_acceleration_mps2"] = RANGE_ACCELERATION_MPS2
        parameters["orbit_height_m"] = ORBIT_HEIGHT_M
    return SyntheticChannel(taps, first_lag, path_delays, parameters,
                            {"backend": "synthetic", "implementation": str(Path(__file__).name)})


def model_channel(kind, sample_count, sample_rate_hz, seed=0, *, upstream=None, worker=None):
    """Generate one CH0–CH7 realization for ``sample_count`` transmit samples.

    The tap shape is ``(sample_count + L - 1, L)`` and the first output is at
    signed sample ``first_lag``. ``nominal_doppler_hz`` is the signed common
    frequency passed to nominal compensation. ``upstream`` is a loaded
    ``ntn.link`` adapter, and ``worker`` is a Python executable or compatible
    ``generate_openntn_channel`` callable for CH5 and CH6.
    """
    if isinstance(kind, Integral):
        kind = f"CH{kind}"
    elif isinstance(kind, str):
        kind = kind.upper()
    if kind not in KINDS:
        raise ValueError(f"Unknown channel kind {kind!r}")
    if not isinstance(sample_count, Integral) or sample_count <= 0:
        raise ValueError("sample_count must be a positive integer")
    if not isinstance(seed, Integral) or not 0 <= seed <= 2**31 - 1:
        raise ValueError("seed must be an integer in [0, 2**31-1]")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive and finite")
    if kind in ("CH5", "CH6"):
        return _openntn_channel(kind, int(sample_count), float(sample_rate_hz), int(seed), upstream, worker)
    return _synthetic_channel(kind, int(sample_count), float(sample_rate_hz), int(seed))
