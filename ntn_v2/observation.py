"""One guarded pilot/payload frame and its common receiver observation."""

from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from ntn.link import TimeDomainLink
from ntn_v2.channels import model_channel

DEFAULT_ACTIVE = (-4, -3, -2, -1, 1, 2, 3, 4)
DEFAULT_LAG_BOUNDS = (-6, 20)
PHASE_MODES = ("pilot", "nominal", "ideal", "raw", "residual")


def _phase(times, frequency_hz, sample_rate_hz, rate_hz_per_s=0.0):
    seconds = np.asarray(times) / sample_rate_hz
    return np.exp(-2j * np.pi * (frequency_hz * seconds + 0.5 * rate_hz_per_s * seconds**2))


def _signed_matrix(sample_count, lags, coefficients):
    rows = np.arange(sample_count)
    columns = rows[:, None] - lags
    valid = (columns >= 0) & (columns < sample_count)
    channel = np.zeros((sample_count, sample_count), dtype=np.complex128)
    channel[np.broadcast_to(rows[:, None], valid.shape)[valid], columns[valid]] = (
        np.broadcast_to(coefficients, valid.shape)[valid]
    )
    return channel


@dataclass(frozen=True)
class _Frame:
    link: TimeDomainLink
    channel: object
    pilot: np.ndarray
    pilot_rx: np.ndarray
    pilot_indices: np.ndarray
    lag_search: np.ndarray
    qr: tuple
    payload_start: int
    guard: int
    sample_rate_hz: float
    noise_variance: float
    nominal_hz: float
    estimated_hz: float
    ideal_hz: float
    ideal_rate_hz_per_s: float
    residual_control_hz: float
    ambiguity_hz: float
    pair_coherence: float
    seed: int


@dataclass(frozen=True)
class FrameObservation:
    """The true/estimated payload operators and compensated analysis for one frame.

    For a payload synthesis matrix G and raw aligned time noise w, the physical
    readout is ``left_true @ G @ x + analysis @ w``. ``left_est`` and
    ``tap_error_cov`` can be used without reading scoring provenance in metadata.
    """

    left_true: np.ndarray
    left_est: np.ndarray
    analysis: np.ndarray
    noise_cov: np.ndarray
    nominal_cfo_hz: float
    estimated_cfo_hz: float
    metadata: dict
    phase_mode: str
    tap_error_cov: np.ndarray
    _frame: _Frame
    _rx_pulse: object

    @property
    def channel(self):
        """The underlying channel draw, including its complete frame support."""
        return self._frame.channel

    def tx_matrix(self, pulse=None):
        """Use upstream CP-extended and energy-normalized payload synthesis."""
        link = self._frame.link
        return replace(link, tx_pulse=pulse or link.tx_pulse).tx_matrix()

    def with_rx_pulse(self, pulse):
        """Reanalyze the same pilot and payload channel with an upstream pulse."""
        return _make_observation(self._frame, self.phase_mode, pulse)

    def with_phase_mode(self, phase_mode):
        """Use the same pilot, guards, payload channel and timing in another mode."""
        return _make_observation(self._frame, phase_mode, self._rx_pulse)

    def direct_receive(self, payload, noise=None):
        """Propagate time-domain payload with its physical pilot and guards."""
        frame = self._frame
        payload = np.asarray(payload, dtype=np.complex128)
        if payload.shape != (frame.link.sample_count,) or not np.all(np.isfinite(payload)):
            raise ValueError("Expected one finite transmit sample per payload sample")
        full_tx = np.concatenate((frame.pilot, np.zeros(frame.guard), payload, np.zeros(frame.guard)))
        aligned = frame.link.upstream.sample_window(
            frame.channel.apply(full_tx), frame.channel.first_lag,
            frame.payload_start, frame.link.sample_count,
        )
        if noise is not None:
            noise = np.asarray(noise, dtype=np.complex128)
            if noise.shape != payload.shape or not np.all(np.isfinite(noise)):
                raise ValueError("Expected one finite raw noise sample per aligned payload sample")
            aligned = aligned + noise
        return self.analysis @ aligned

    def model_error_cov(self, tx):
        """Propagate a static, pilot-derived tap error approximation to observations.

        Under independent unit-variance input symbols, sum the response Gram
        matrices from the LS tap covariance factor. Time variation beyond the
        scalar pilot-residual inflation is outside this approximation.
        """
        tx = np.asarray(tx, dtype=np.complex128)
        if tx.ndim != 2 or tx.shape[0] != self.analysis.shape[1] or not np.all(np.isfinite(tx)):
            raise ValueError("Expected a finite payload time-by-symbol synthesis matrix")
        frame = self._frame
        receiver = replace(frame.link, rx_pulse=self._rx_pulse).rx_matrix()
        times = np.arange(tx.shape[0])
        responses = np.zeros((len(frame.lag_search), receiver.shape[0], tx.shape[1]), dtype=complex)
        for index, lag in enumerate(frame.lag_search):
            sources = times - lag
            valid = (sources >= 0) & (sources < len(times))
            responses[index] = receiver[:, valid] @ tx[sources[valid]]
        factor = np.linalg.cholesky(self.tap_error_cov)
        response_factor = np.einsum("la,ldk->dak", factor, responses).reshape(receiver.shape[0], -1)
        return response_factor @ response_factor.conj().T


def _make_observation(frame, phase_mode, rx_pulse):
    if phase_mode not in PHASE_MODES:
        raise ValueError(f"Unknown phase mode {phase_mode!r}")
    frequency = {
        "nominal": frame.nominal_hz,
        "pilot": frame.estimated_hz,
        "ideal": frame.ideal_hz,
        "raw": 0.0,
        "residual": frame.estimated_hz - frame.residual_control_hz,
    }[phase_mode]
    rate = frame.ideal_rate_hz_per_s if phase_mode == "ideal" else 0.0
    # The residual control freezes the refined pilot estimate while intentionally
    # misapplying its phase on payload. The nominal branch fits its own pilot.
    fit_frequency = frame.estimated_hz if phase_mode == "residual" else frequency
    pilot_y = frame.pilot_rx[frame.pilot_indices] * _phase(
        frame.pilot_indices, fit_frequency, frame.sample_rate_hz, rate,
    )
    q, r = frame.qr
    projection = q.conj().T @ pilot_y
    taps_est = np.linalg.solve(r, projection)
    fit_error = pilot_y - q @ projection
    fit_dof = len(pilot_y) - len(taps_est) - (0.5 if phase_mode in ("pilot", "residual") else 0)
    variance_est = float(np.vdot(fit_error, fit_error).real / fit_dof)
    inverse_r = np.linalg.solve(r, np.eye(len(r)))
    tap_error_cov = max(variance_est, frame.noise_variance) * (inverse_r @ inverse_r.conj().T)

    link = replace(frame.link, rx_pulse=rx_pulse)
    receive = link.rx_matrix()
    payload_indices = frame.payload_start + np.arange(link.sample_count)
    analysis = receive * _phase(payload_indices, frequency, frame.sample_rate_hz, rate)
    left_true = analysis @ link.channel_matrix()
    left_est = receive @ _signed_matrix(link.sample_count, frame.lag_search, taps_est)
    noise_cov = frame.noise_variance * (analysis @ analysis.conj().T)
    frame_samples = len(frame.pilot) + 2 * frame.guard + link.sample_count
    metadata = {
        "kind": frame.channel.parameters["kind"], "seed": frame.seed,
        "pilot_samples": len(frame.pilot), "guard_samples": 2 * frame.guard,
        "pilot_to_payload_guard_samples": frame.guard, "trailing_guard_samples": frame.guard,
        "payload_samples": link.sample_count, "payload_start_sample": frame.payload_start,
        "frame_samples": frame_samples, "payload_fraction": link.sample_count / frame_samples,
        "sample_rate_hz": frame.sample_rate_hz, "tx_sample_power": len(link.structure.active) / link.structure.length,
        "noise_sample_variance": frame.noise_variance, "pilot_fit_variance": variance_est,
        "pilot_pair_coherence": frame.pair_coherence,
        "pilot_reference_sample": float(np.mean(frame.pilot_indices)),
        "pilot_fit_samples": len(pilot_y), "pilot_lag_bounds": [int(frame.lag_search[0]), int(frame.lag_search[-1])],
        "pilot_cfo_ambiguity_hz": frame.ambiguity_hz,
        "pilot_cfo_capture_interval_hz": [frame.nominal_hz - frame.ambiguity_hz / 2,
                                          frame.nominal_hz + frame.ambiguity_hz / 2],
        "applied_cfo_hz": frequency, "applied_cfo_rate_hz_per_s": rate,
        "timing": "common first-path frame origin supplied to all modes",
        "csi": "receiver pilot-only static signed-lag LS; common transmitter availability is an upper bound",
        "true": {
            "common_cfo_hz_at_frame_origin": frame.ideal_hz,
            "common_cfo_rate_hz_per_s": frame.ideal_rate_hz_per_s,
            "common_residual_hz_at_payload_start": frame.ideal_hz - frequency
            + (frame.ideal_rate_hz_per_s - rate) * frame.payload_start / frame.sample_rate_hz,
            "lag_bounds": [frame.channel.first_lag,
                           frame.channel.first_lag + frame.channel.taps.shape[1] - 1],
            "source": frame.channel.source,
        },
    }
    return FrameObservation(left_true, left_est, analysis, noise_cov, frame.nominal_hz,
                            frame.estimated_hz, metadata, phase_mode, tap_error_cov, frame, rx_pulse)


def observe_frame(upstream, structure, kind, seed, *, blocks=4, sample_rate_hz=480_000,
                  snr_db=10, worker=None, phase_mode="pilot", rx_pulse=None, channel=None,
                  pilot_period=64, pilot_repetitions=4, lag_bounds=DEFAULT_LAG_BOUNDS,
                  guard_samples=None, residual_control_hz=750.0):
    """Derive a payload observation from one physically repeated probe and frame.

    The probe reuses the upstream known QPSK sequence. After nominal derotation,
    its repeat correlation refines CFO within half the ambiguity period. The
    default capture interval is nominal ±3750 Hz at 480 kHz. The same noisy
    probe supplies the signed-lag LS fit with no payload observation or tap truth.
    Pass ``structure=None`` for the registered small grid and ``channel=obs.channel``
    to reuse the physical realization across SNRs.
    """
    from waveform_design.channel import probe_waveform

    if structure is None:
        structure = upstream.Structure(n=16, cp=4, active=DEFAULT_ACTIVE)
    if not isinstance(blocks, Integral) or isinstance(blocks, bool) or blocks < 1:
        raise ValueError("blocks must be a positive integer")
    if (not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0 or not np.isfinite(snr_db)
            or not np.isfinite(residual_control_hz)):
        raise ValueError("Expected finite SNR, finite residual and positive sampling frequency")
    first_lag, last_lag = lag_bounds
    if (not isinstance(first_lag, Integral) or not isinstance(last_lag, Integral)
            or not first_lag <= 0 <= last_lag):
        raise ValueError("Signed integer lag search must include zero")
    required_guard = max(-first_lag, last_lag)
    guard = required_guard if guard_samples is None else guard_samples
    if not isinstance(guard, Integral) or guard < required_guard:
        raise ValueError("Guard does not isolate the registered signed search support")
    probe = probe_waveform()
    if (not isinstance(pilot_period, Integral) or not 1 <= pilot_period <= len(probe)
            or not isinstance(pilot_repetitions, Integral) or pilot_repetitions < 2):
        raise ValueError("Invalid probe repeat period or repetition count")
    payload_count = int(blocks) * structure.length
    power = len(structure.active) / structure.length
    variance = power * 10.0 ** (-snr_db / 10.0)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("SNR must produce a positive, finite noise variance")
    pilot = np.tile(probe[:pilot_period] * np.sqrt(power), pilot_repetitions)
    indices = np.arange(last_lag, len(pilot) + first_lag)
    lags = np.arange(first_lag, last_lag + 1)
    if len(indices) <= max(len(lags), pilot_period):
        raise ValueError("Probe has insufficient uncontaminated rows for CFO and LS")
    design = pilot[indices[:, None] - lags]
    q, r = np.linalg.qr(design, mode="reduced")
    if np.linalg.matrix_rank(r) < len(lags):
        raise ValueError("Signed pilot design is rank deficient")

    payload_start = len(pilot) + guard
    frame_count = payload_start + payload_count + guard
    if channel is None:
        channel = model_channel(kind, frame_count, sample_rate_hz, seed, upstream=upstream, worker=worker)
    kind_name = f"CH{kind}" if isinstance(kind, Integral) else kind.upper()
    width = channel.taps.shape[1]
    if (channel.taps.shape[0] != frame_count + width - 1 or channel.parameters["kind"] != kind_name
            or channel.parameters["sample_rate_hz"] != sample_rate_hz):
        raise ValueError("Reused draw must match the kind, sample rate and frame size")
    if channel.first_lag < first_lag or channel.first_lag + width - 1 > last_lag:
        raise ValueError("Physical support extends beyond the configured pilot lag search/guard")

    pilot_tx = np.pad(pilot, (0, frame_count - len(pilot)))
    pilot_rx = upstream.sample_window(channel.apply(pilot_tx), channel.first_lag, 0, len(pilot))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 219]))
    noise = (rng.standard_normal(len(pilot)) + 1j * rng.standard_normal(len(pilot))) * np.sqrt(variance / 2)
    pilot_rx = pilot_rx + noise
    nominal = float(channel.parameters["nominal_doppler_hz"])
    corrected = pilot_rx[indices] * _phase(indices, nominal, sample_rate_hz)
    first, second = corrected[:-pilot_period], corrected[pilot_period:]
    correlation = np.vdot(first, second)
    coherence = float(abs(correlation) / (np.linalg.norm(first) * np.linalg.norm(second)))
    ambiguity_hz = sample_rate_hz / pilot_period
    estimate = nominal + float(np.angle(correlation)) * ambiguity_hz / (2 * np.pi)
    ideal_hz = nominal + float(channel.parameters.get("residual_cfo_hz", 0.0))
    ideal_rate = float(channel.parameters.get("doppler_rate_hz_per_s", 0.0))

    flat = upstream.Pulse()
    # Full support for a payload-only input on the absolute frame time axis.
    payload_taps = channel.taps[payload_start:payload_start + payload_count + width - 1]
    payload_channel = upstream.OpenNTNChannel(payload_taps, channel.first_lag,
                                              channel.path_delays_s, channel.parameters, channel.source)
    link = TimeDomainLink(upstream, structure, flat, flat, int(blocks), payload_channel)
    frame = _Frame(link, channel, pilot, pilot_rx, indices, lags, (q, r), payload_start, guard,
                   sample_rate_hz, variance, nominal, estimate, ideal_hz, ideal_rate,
                   residual_control_hz, ambiguity_hz, coherence, seed)
    return _make_observation(frame, phase_mode, flat if rx_pulse is None else rx_pulse)
