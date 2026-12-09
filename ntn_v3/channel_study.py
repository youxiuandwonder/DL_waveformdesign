"""Paired pilot/CFO development sweep on native and randomized synthetic channels."""

import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path

import numpy as np

from audit.evidence import write_case
from ntn.link import load_upstream

CONFIG = Path("configs/ntn_v3/channel.json")
OUTPUT = Path("results/ntn_v3/channels")


def phase(times, hz, fs):
    return np.exp(2j * np.pi * hz * np.asarray(times) / fs)


def synthetic(count, fs, seed, max_delay, spread, scs):
    rng = np.random.default_rng(seed)
    paths = rng.integers(3, 8)
    delays = np.r_[0.0, np.sort(rng.uniform(0.05, 0.99, paths - 2)), 1.0] * max_delay
    powers = rng.dirichlet(np.full(paths, 1.8))
    gains = np.sqrt(powers) * np.exp(2j * np.pi * rng.random(paths))
    frequencies = rng.normal(size=paths)
    frequencies -= powers @ frequencies
    frequencies *= spread * scs / np.sqrt(powers @ frequencies**2)
    drift = float(rng.uniform(-400, 400))
    lags = np.arange(-6, int(np.ceil(max_delay)) + 7)
    time = np.arange(lags[0], count + lags[-1]) / fs
    paths_time = np.exp(2j * np.pi * time[:, None] * frequencies) * gains
    taps = paths_time @ np.sinc(lags[:, None] - delays).T
    common_hz = float(rng.choice([-12000, 12000]))
    taps *= np.exp(2j * np.pi * (common_hz * time + 0.5 * drift * time**2))[:, None]
    metadata = dict(kind="synthetic_stress", seed=seed, sample_rate_hz=fs,
                    path_delays_s=(delays / fs).tolist(), path_powers=powers.tolist(),
                    path_doppler_hz=frequencies.tolist(), common_hz=common_hz,
                    drift_hz_per_s=drift, target_doppler_rms_scs=spread)
    return taps, lags, metadata


def native(upstream, count, fs, seed, settings):
    model, fc, speed, delay, height, elevation, common = settings
    ch = upstream.generate_openntn_channel(
        count, sample_rate_hz=fs, seed=seed, model=model, carrier_hz=fc,
        terminal_speed_mps=speed, delay_spread_s=delay, height_m=height,
        elevation_deg=elevation, satellite_doppler_hz=common, backend="openntn21",
    )
    lags = ch.first_lag + np.arange(ch.taps.shape[1])
    return ch.taps, lags, dict(ch.parameters, source=ch.source, kind="native",
                              common_hz=common, drift_hz_per_s=0.0,
                              path_delays_s=ch.path_delays_s.tolist())


def measure(taps, lags, meta, scs, cp):
    fs = meta["sample_rate_hz"]
    time = np.arange(lags[0], lags[0] + len(taps)) / fs
    base = taps * np.exp(-2j * np.pi * (meta["common_hz"] * time
                                         + 0.5 * meta["drift_hz_per_s"] * time**2))[:, None]
    pdp = np.mean(abs(base) ** 2, axis=0)
    weights = pdp / pdp.sum()
    lag_mean = weights @ lags
    derivative = (base[1:] - base[:-1]) * fs / (2j * np.pi)
    midpoint = (base[1:] + base[:-1]) / 2
    freq_mean = np.vdot(midpoint, derivative).real / np.vdot(midpoint, midpoint).real
    spread = np.linalg.norm(derivative - freq_mean * midpoint) / np.linalg.norm(midpoint)
    delay95 = lags[min(np.searchsorted(np.cumsum(weights), 0.95), len(lags) - 1)]
    # Normalized finite-record tap autocorrelation, evaluated on a geometric lag grid.
    # Right-censor observations whose magnitude never crosses 0.5 on this grid.
    candidates = np.unique(np.geomspace(1, len(base) // 2, 48).astype(int))
    coherence_s = None
    for lag in candidates:
        a, b = base[:-lag], base[lag:]
        correlation = abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
        if correlation < 0.5:
            coherence_s = float(lag / fs)
            break
    return dict(rho_tau_sampled_p95=max(float(delay95), 0.0) / cp,
                delay_rms_s=float(np.sqrt(weights @ (lags - lag_mean)**2) / fs),
                path_max_over_cp=max(meta["path_delays_s"]) * fs / cp,
                tap_power_outside_cp=float(weights[(lags < 0) | (lags > cp)].sum()),
                rho_nu_measured=float(spread / scs), doppler_rms_hz=float(spread),
                coherence_threshold_crossing_s=coherence_s,
                coherence_max_tested_s=float(candidates[-1] / fs))


def evaluate(k, b, a, variance, symbols, noise, blocks):
    effective = b @ k
    recovered = symbols @ effective.T + noise @ (b @ a).T
    error = (np.signbit(recovered.real) != np.signbit(symbols.real)) | (
        np.signbit(recovered.imag) != np.signbit(symbols.imag))
    diagonal = np.diag(effective)
    same_block = blocks[:, None] == blocks
    ici = np.linalg.norm(np.where(same_block, effective, 0) - np.diag(diagonal))**2
    isi = np.linalg.norm(np.where(same_block, 0, effective))**2
    gain = np.linalg.norm(diagonal - 1)**2
    noise_term = variance * np.linalg.norm(b @ a)**2
    return dict(ser=float(error.mean()), empirical_mse=float(np.mean(abs(recovered-symbols)**2)), mse=float((gain + ici + isi + noise_term) / len(diagonal)),
                gain_error=float(gain / len(diagonal)), ici=float(ici / len(diagonal)),
                isi=float(isi / len(diagonal)), noise=float(noise_term / len(diagonal)))


def run_draw(cfg, upstream, seed, *, stress=None, native_settings=None):
    fs, fft, cp = (cfg[k] for k in ("sample_rate_hz", "fft", "cp"))
    scs = fs / fft
    active = np.array(cfg["active"])
    blocks = cfg["blocks"]
    length = fft + cp
    dimension = blocks * len(active)
    payload_count = blocks * length
    period = cfg["pilot_period"]
    pilot_count = period * cfg["pilot_repetitions"]
    start = pilot_count + cfg["guard"]
    count = max(start + payload_count + cfg["guard"], cfg["frames"] * (pilot_count + payload_count))
    if stress is not None:
        taps, lags, metadata = synthetic(count, fs, seed, stress[0] * cp, stress[1], scs)
        metadata["target_delay_extent_cp"] = stress[0]
    else:
        taps, lags, metadata = native(upstream, count, fs, seed, native_settings)
    digest = sha256(np.ascontiguousarray(taps).view(np.uint8)).hexdigest()
    physical = measure(taps, lags, metadata, scs, cp)
    fit_lags = np.arange(cfg["configured_lag_bounds"][0], cfg["configured_lag_bounds"][1] + 1)
    if lags[0] < fit_lags[0] or lags[-1] > fit_lags[-1]:
        raise ValueError(f"Channel delay support {lags[[0,-1]]} exceeds preregistered pilot model")
    time = np.arange(start, start + payload_count)
    rows = np.arange(payload_count)[:, None]
    src = rows - lags
    h = np.zeros((payload_count, payload_count), dtype=complex)
    valid = (src >= 0) & (src < payload_count)
    h[np.broadcast_to(rows, valid.shape)[valid], src[valid]] = taps[time - lags[0]][valid]
    tx = np.exp(2j * np.pi * np.arange(-cp, fft)[:, None] * active / fft) / np.sqrt(length)
    rx = np.pad(np.exp(-2j * np.pi * active[:, None] * np.arange(fft) / fft) /
                np.sqrt(fft), ((0, 0), (cp, 0)))
    g = np.kron(np.eye(blocks), tx)
    a0 = np.kron(np.eye(blocks), rx)
    input_block = np.repeat(np.arange(blocks), len(active))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 791]))
    def complex_noise(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)
    def qpsk(shape):
        return ((2 * rng.integers(2, size=shape) - 1) +
                1j * (2 * rng.integers(2, size=shape) - 1)) / np.sqrt(2)
    pilot = np.tile(qpsk(period), cfg["pilot_repetitions"]) * np.sqrt(len(active) / length)
    pidx = np.arange(fit_lags[-1], pilot_count + fit_lags[0])
    design = pilot[pidx[:, None] - fit_lags]
    actual_design = pilot[pidx[:, None] - lags]
    clean = np.sum(actual_design * taps[pidx - lags[0]], axis=1)
    pilot_noise = complex_noise(len(pidx))
    data = qpsk((cfg["frames"], dimension))
    data_noise = complex_noise((cfg["frames"], payload_count))
    htx = h @ g
    payload = data @ g.T
    # Direct signed-lag propagation of the actual transmit samples.
    delayed = np.where(valid[None, :, :], payload[:, src.clip(0, payload_count-1)], 0)
    direct_signal = np.sum(delayed * taps[time-lags[0]][None, :, :], axis=-1)
    if not np.allclose(direct_signal, data @ htx.T, rtol=0, atol=1e-12):
        raise ValueError('Explicit channel disagrees with time-domain propagation')
    sources = rows - fit_lags
    valid_est = (sources >= 0) & (sources < payload_count)
    valid_rows, valid_cols = np.nonzero(valid_est)
    models = {}
    center = pidx.mean()
    t_scale = period * cfg["pilot_repetitions"]
    normalized_idx = (pidx - center) / t_scale
    normalized_time = (time - center) / t_scale
    whole = np.linalg.pinv(design)
    recent = np.linalg.pinv(design[-period:])
    early = np.linalg.pinv(design[:period])
    linear_design = np.column_stack((design, design * normalized_idx[:, None]))
    # Penalize extrapolated slopes. The penalty is fixed across all channels.
    penalty = np.diag(np.r_[np.zeros(len(fit_lags)), np.full(len(fit_lags), 5.0)])
    linear = np.linalg.solve(linear_design.conj().T @ linear_design + penalty,
                             linear_design.conj().T)
    early_t = normalized_idx[:period].mean()
    recent_t = normalized_idx[-period:].mean()
    common = metadata["common_hz"]
    def repeat_hz(raw, nominal):
        derotated = raw * phase(pidx, -nominal, fs)
        return nominal + np.angle(np.vdot(derotated[:-period], derotated[period:])) * fs / (2*np.pi*period)
    for snr in cfg["snr_db"]:
        variance = len(active) / length * 10.0 ** (-snr / 10.0)
        raw = clean + np.sqrt(variance) * pilot_noise
        noise = np.sqrt(variance) * data_noise
        for offset in cfg["residual_hz"]:
            nominal = common - offset
            clean_est = repeat_hz(clean, nominal)
            pilot_est = repeat_hz(raw, nominal)
            entries = {}
            methods = [
                ("nominal_long_ls", nominal, "long"),
                ("repeat_long_ls", pilot_est, "long"),
                ("repeat_short_ls", pilot_est, "short"),
                ("repeat_segmented_extrapolation", pilot_est, "segmented"),
                ("repeat_linear_bem", pilot_est, "bem"),
                ("oracle_common_long_ls", common, "long"),
                ("oracle_current_lmmse", common, "oracle"),
            ]
            for name, f, fit in methods:
                y = raw * phase(pidx, -f, fs)
                ph = phase(time, -f, fs)
                if name.startswith("oracle_"):
                    drift_coeff = -1j * np.pi * metadata["drift_hz_per_s"]
                    y *= np.exp(drift_coeff * (pidx / fs)**2)
                    ph *= np.exp(drift_coeff * (time / fs)**2)
                a = a0 * ph
                k = a @ htx
                if fit == "oracle":
                    k_est = k
                    left_est = a @ h
                else:
                    if fit == "long":
                        coef = np.broadcast_to(whole @ y, (payload_count, len(fit_lags)))
                    elif fit == "short":
                        coef = np.broadcast_to(recent @ y[-period:], (payload_count, len(fit_lags)))
                    elif fit == "segmented":
                        u, v = early @ y[:period], recent @ y[-period:]
                        coef = v + ((normalized_time - recent_t) / (recent_t - early_t))[:, None] * (v - u)
                    else:
                        u, v = (linear @ y).reshape(2, -1)
                        coef = u + normalized_time[:, None] * v
                    h_est = np.zeros_like(h)
                    h_est[valid_rows, sources[valid_est]] = coef[valid_rows, valid_cols]
                    left_est = a0 @ h_est
                    k_est = left_est @ g
                covariance = k_est @ k_est.conj().T + variance * (a @ a.conj().T)
                b = np.linalg.solve(covariance, k_est).conj().T
                entries[name] = evaluate(k, b, a, variance, data, noise, input_block)
                if snr == 10 and offset == 180 and name in ("nominal_long_ls", "repeat_long_ls", "oracle_current_lmmse"):
                    case_id = f"channel-{seed}-{name}"
                    raw_payload = direct_signal + noise
                    recovered = (raw_payload @ a.T) @ b.T
                    real_errors = np.signbit(recovered.real) != np.signbit(data.real)
                    imag_errors = np.signbit(recovered.imag) != np.signbit(data.imag)
                    write_case(OUTPUT.parent / "cases" / f"{case_id}.npz", {
                        "case_id": case_id,
                        "generation_command": "python -m ntn_v3.channel_study --family " +
                            ("native" if upstream is not None else "synthetic"),
                        "code_version": "4b231a121c24a067447f376256f418644acd9219",
                        "config_sha256": sha256(CONFIG.read_bytes()).hexdigest(),
                        "producer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                        "seeds": dict(channel=seed, pilot_symbols_payload_noise=[seed, 791]),
                        "channel_state": metadata,
                        "csi": dict(method=name, known_frequency_hz=float(f),
                                    pilot_samples=[int(pidx[0]), int(pidx[-1])+1], payload_sample=start),
                        "resources": dict(pilot=pilot_count, guard=cfg["guard"], cp=cp,
                                          tx_expected_energy=float(np.linalg.norm(g)**2)),
                        "original_metrics": dict(ser=float((real_errors | imag_errors).mean()),
                                                 ber=float((real_errors.mean() + imag_errors.mean())/2),
                                                 mse=float(np.mean(abs(recovered - data)**2))),
                    }, H_true=h, left_est=left_est, G=g, A=a, B=b, Cn=variance,
                        x=data, n=noise, y=raw_payload, x_hat=recovered, K_eff=b @ k,
                        symbol_index=input_block, frequency_index=np.tile(active, blocks),
                        time_index=time, pilot_tx=pilot, pilot_rx_raw_scored_rows=raw,
                        pilot_time_index=pidx)
                entries[name]["relative_effective_csi_error"] = float(
                    np.linalg.norm(k_est - k) / max(np.linalg.norm(k), np.finfo(float).tiny))
            models[f"{snr}:{offset}"] = dict(methods=entries, rho_cfo=offset / scs,
                    nominal_truth_difference_hz=offset, noiseless_repeat_bias_hz=clean_est - common,
                    additive_noise_increment_hz=pilot_est - clean_est)
    return dict(**metadata, **physical, subcarrier_spacing_hz=scs, cp_duration_s=cp/fs,
                trace_sha256_complex128=digest, configuration_sha256=sha256(CONFIG.read_bytes()).hexdigest(),
                draws=models)


def read_cached(target, seed, signature):
    try:
        summary = json.loads(target.read_text())
        if summary["input_sha256"] != signature:
            return False
        product_hashes = json.loads(target.with_suffix(".ledger").read_text())
        filenames = [
            OUTPUT.parent / "cases" / f"channel-{seed}-{name}.{suffix}"
            for name in ("nominal_long_ls", "repeat_long_ls", "oracle_current_lmmse")
            for suffix in ("npz", "json")
        ]
        for path in [target, *filenames]:
            if product_hashes[str(path)] != sha256(path.read_bytes()).hexdigest():
                return False
        return True
    except (OSError, ValueError, KeyError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("native", "synthetic"), required=True)
    parser.add_argument("--force", action="store_true", help="rebuild summaries and case archives")
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.family == "native":
        upstream = load_upstream()
        settings = cfg["native_scenarios"]
        count = cfg["native_seeds_per_cell"]
        begin = cfg["native_seed_begin"]
    else:
        upstream = None
        settings = list(itertools.product(cfg["delay_extent_cp_ratios"],
                                          cfg["synthetic_normalized_doppler_rms"]))
        count = cfg["synthetic_seeds_per_cell"]
        begin = cfg["synthetic_seed_begin"]
    for group, params in enumerate(settings):
        for draw in range(count):
            seed = begin + group * count + draw
            target = OUTPUT / f"{args.family}-{seed}.json"
            signature = sha256(CONFIG.read_bytes() + Path(__file__).read_bytes()).hexdigest()
            if (not args.force and target.is_file() and read_cached(target, seed, signature)):
                continue

            kwargs = {"stress" if upstream is None else "native_settings": params}
            row = run_draw(cfg, upstream, seed, **kwargs)
            row["input_sha256"] = signature
            partial = target.with_suffix(".partial")
            partial.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            partial.replace(target)
            archives = [
                OUTPUT.parent / "cases" / f"channel-{seed}-{name}.{suffix}"
                for name in ("nominal_long_ls", "repeat_long_ls", "oracle_current_lmmse")
                for suffix in ("npz", "json")
            ]
            hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in [target, *archives]}
            staging_ledger = target.with_suffix(".ledger-stage")
            staging_ledger.write_text(json.dumps(hashes) + "\n")
            staging_ledger.replace(target.with_suffix(".ledger"))
            print(target, flush=True)


if __name__ == "__main__":
    main()
