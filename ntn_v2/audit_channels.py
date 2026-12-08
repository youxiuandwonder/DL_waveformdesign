"""Measure signed-lag, Doppler and temporal evidence for the frozen V2-A channels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from ntn.link import load_upstream
    from ntn_v2.channels import (
        CHIRP_HZ_PER_S, KINDS, LIGHT_SPEED_MPS, _openntn_channel, model_channel,
    )


def _sha256(content):
    return hashlib.sha256(content).hexdigest()


def _doppler(taps, fs):
    n = len(taps)
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    frequency = np.fft.fftfreq(n, 1 / fs)
    power = np.sum(np.abs(np.fft.fft(taps * hann[:, None], axis=0))**2, axis=1)
    power /= power.sum()
    centroid = np.sum(power * frequency)
    return {
        "centroid_hz": float(centroid),
        "rms_centered_hz": float(np.sqrt(np.sum(power * (frequency - centroid)**2))),
        "peak_bin_hz": float(frequency[np.argmax(power)]),
        "bin_spacing_hz": fs / n,
        "hann_enbw_hz": 1.5 * fs / n,
    }


def _temporal(taps, fs, lag_samples):
    n = len(taps)
    last_lag = n // 2
    transform_size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.fft(taps, n=transform_size, axis=0)
    raw_corr = np.fft.ifft(np.sum(np.abs(spectrum)**2, axis=1))[: last_lag + 1]
    cumulative = np.r_[0, np.cumsum(np.sum(np.abs(taps)**2, axis=1))]
    lags = np.arange(last_lag + 1)
    before = cumulative[n - lags]
    after = cumulative[n] - cumulative[lags]
    corr = raw_corr / np.sqrt(before * after)
    crossings = np.flatnonzero(np.abs(corr) < 0.5)
    return {
        "coherence_0p5_s": float(crossings[0] / fs) if crossings.size else None,
        "coherence_search_max_s": last_lag / fs,
        "at_lags": {
            str(k): {
                "lag_s": k / fs,
                "correlation_real": float(corr[k].real),
                "correlation_imag": float(corr[k].imag),
                "correlation_magnitude": float(abs(corr[k])),
                "relative_vector_rms_change": float(np.sqrt(max(
                    0.0, (before[k] + after[k] - 2 * raw_corr[k].real) / ((before[k] + after[k]) / 2)
                ))),
            }
            for k in lag_samples if k <= last_lag
        },
    }


def _delay_moments(power, delay_s):
    total = np.sum(power, axis=-1)
    average = power @ delay_s / total
    variance = power @ (delay_s**2) / total - average**2
    return total, average, np.sqrt(np.maximum(variance, 0))


def _pdp(taps, delay_s, fs, pilot_cp, settings):
    power = np.abs(taps)**2
    pdp = power.mean(axis=0)
    total, average, rms = _delay_moments(pdp, delay_s)
    tail = (1 - settings["pdp_effective_power_fraction"]) / 2
    interval = delay_s[np.searchsorted(np.cumsum(pdp) / total, [tail, 1 - tail])]
    outside_cp = (delay_s < 0) | (delay_s > pilot_cp / fs)
    stats = {}
    for window in settings["pdp_window_samples"]:
        count = len(power) // window
        window_power = power[: count * window].reshape(count, window, -1).mean(axis=1)
        energy, center, spread = _delay_moments(window_power, delay_s)
        normalized = window_power / energy[:, None]
        stats[str(window)] = {
            "window_count": count,
            "window_duration_s": window / fs,
            "power_coefficient_of_variation": float(energy.std() / energy.mean()),
            "mean_delay_std_s": float(center.std()),
            "rms_delay_std_s": float(spread.std()),
            "adjacent_power_relative_rms_change": float(np.sqrt(np.mean(np.diff(energy)**2)) / energy.mean()),
            "adjacent_mean_delay_rms_change_s": float(np.sqrt(np.mean(np.diff(center)**2))),
            "adjacent_rms_delay_rms_change_s": float(np.sqrt(np.mean(np.diff(spread)**2))),
            "adjacent_pdp_total_variation_mean": float(0.5 * np.abs(np.diff(normalized, axis=0)).sum(axis=1).mean()),
        }
    return {
        "delay_coordinates_s": delay_s.tolist(), "mean_power_by_column": pdp.tolist(),
        "power_fraction_by_column": (pdp / total).tolist(),
        "mean_total_power": float(total), "mean_delay_s": float(average), "rms_delay_s": float(rms),
        "effective_delay_lower_s": float(interval[0]), "effective_delay_upper_s": float(interval[1]),
        "effective_delay_span_s": float(interval[1] - interval[0]),
        "power_fraction_outside_causal_cp": float(pdp[outside_cp].sum() / total),
        "window_variation": stats,
    }


def _aligned(taps, first_lag, n):
    return taps[-first_lag : -first_lag + n]


def _characterize(taps, delay_s, fs, nominal, cp, settings):
    times = np.arange(len(taps)) / fs
    compensated = taps * np.exp(-2j * np.pi * nominal * times[:, None])
    n_quarters = settings["doppler_segments"]
    return {
        "doppler": {"uncompensated": _doppler(taps, fs), "nominal_compensated": _doppler(compensated, fs)},
        "quarter_doppler_nominal_compensated": [
            {"center_time_s": float(np.mean(t)), **_doppler(h, fs)}
            for t, h in zip(np.array_split(times, n_quarters), np.array_split(compensated, n_quarters))
        ],
        "temporal": {
            "uncompensated": _temporal(taps, fs, settings["temporal_lag_samples"]),
            "nominal_compensated": _temporal(compensated, fs, settings["temporal_lag_samples"]),
        },
        "pdp": _pdp(taps, delay_s, fs, cp, settings),
    }


def _relative_error(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def _worker_cir(output_file):
    """Re-evaluate the native TDL at the same seed and record its pre-sinc coefficients."""
    from importlib.metadata import version
    from inspect import getfile
    import sys

    from openntn import TDL
    import torch
    from sionna.phy import config
    from sionna.phy.channel import utils

    request = json.load(sys.stdin)
    p = request["parameters"]
    torch.set_num_threads(1)
    torch.manual_seed(p["seed"])
    config.seed = p["seed"]
    tdl = TDL(
        p["model"], p["delay_spread_s"], p["carrier_hz"],
        elevation_angle=p["elevation_deg"], satellite_height=p["height_m"],
        min_speed=p["terminal_speed_mps"], doppler_shift=p["satellite_doppler_hz"],
        precision="double", device="cpu",
    )
    paths, delays = tdl(1, request["row_count"], p["sample_rate_hz"])
    source = {
        "python": sys.version.split()[0],
        "openntn": version("openntn"),
        "sionna": version("sionna"),
        "torch": version("torch"),
        "sionna_channel_utils_sha256": _sha256(Path(getfile(utils)).read_bytes()),
    }
    np.savez(output_file, paths=paths.numpy()[0, 0, 0, 0, 0].T,
             delays_s=delays.numpy()[0, 0, 0], source=json.dumps(source))


def _replay_cir(channel, upstream, worker):
    executable = Path(worker or os.environ.get("OPENNTN_PYTHON")
                      or upstream.root / ".pixi/envs/openntn21/bin/python").expanduser().absolute()
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    inherited = environment.get("LD_LIBRARY_PATH")
    lib = str(executable.parent.parent / "lib")
    environment["LD_LIBRARY_PATH"] = f"{lib}{os.pathsep}{inherited}" if inherited else lib
    request = {"parameters": channel.parameters, "row_count": len(channel.taps)}
    with TemporaryDirectory(prefix="v2a-native-cir-") as directory:
        output = Path(directory) / "paths.npz"
        command = [str(executable), "-I", "-B", str(Path(__file__).resolve()), "--replay-cir", str(output)]
        completed = subprocess.run(command, input=json.dumps(request), capture_output=True,
                                   env=environment, text=True, timeout=120, check=False)
        if completed.returncode:
            raise RuntimeError(f"Native CIR replay failed: {completed.stderr.strip()}")
        with np.load(output, allow_pickle=False) as data:
            return data["paths"], data["delays_s"], json.loads(str(data["source"]))


def _native_paths(channel, upstream, worker, fs, cp, settings):
    raw_paths, delays, source = _replay_cir(channel, upstream, worker)
    if not np.array_equal(delays, channel.path_delays_s):
        raise AssertionError("Native CIR replay returned different profile delays")
    nominal = channel.parameters["nominal_doppler_hz"]
    paths = raw_paths * np.exp(2j * np.pi * nominal * channel.first_lag / fs)
    lags = np.arange(channel.first_lag, channel.first_lag + channel.taps.shape[1])
    sinc = np.sinc(lags[:, None] - fs * delays[None, :])
    n = channel.parameters["num_samples"]
    aligned = _aligned(paths, channel.first_lag, n)
    time = np.arange(n) / fs
    compensated = aligned * np.exp(-2j * np.pi * nominal * time[:, None])
    # The worker is audited via independent source-level replay and forward interpolation.
    metrics = {
        "method": "direct TDL CIR replay, matched to upstream taps via signed sinc projection",
        "source": source,
        "signed_sinc_projection_relative_error": _relative_error(paths @ sinc.T, channel.taps),
        "sinc_matrix_condition_number": float(np.linalg.cond(sinc)),
        "pdp": _pdp(aligned, delays, fs, cp, settings),
        "individual_path_temporal": [
            {"delay_s": float(delay), "doppler_nominal_compensated": _doppler(h[:, None], fs),
             "temporal_nominal_compensated": _temporal(h[:, None], fs, settings["temporal_lag_samples"])}
            for delay, h in zip(delays, compensated.T)
        ],
    }
    return paths, metrics


def _archive_entry(archive, key, channel, stride):
    taps = channel.taps[::stride]
    archive[f"{key}_taps"] = taps if stride == 1 else taps.copy()
    archive[f"{key}_path_delays_s"] = channel.path_delays_s
    return {
        "taps_array": f"{key}_taps", "path_delays_array": f"{key}_path_delays_s",
        "stored_shape": list(taps.shape), "row_zero_sample": channel.first_lag,
        "row_stride_samples": stride, "physical_sample_rate_hz": channel.parameters["sample_rate_hz"],
        "first_lag": channel.first_lag, "last_lag": channel.first_lag + taps.shape[1] - 1,
        "full_tap_sha256_c_contiguous": _sha256(np.ascontiguousarray(channel.taps).tobytes()),
    }


def _checks(output, settings):
    primary = output["primary"]
    sweep = output["native_speed_sweep"]
    acceptance = {}
    checks = output["protocol"]["acceptance"]
    expected = {"CH0": 0, "CH1": 0, "CH2": 0, "CH3": 12000, "CH4": 12180}
    acceptance["synthetic_known_centroids"] = all(
        abs(primary[key]["doppler"]["uncompensated"]["centroid_hz"] - target)
        < checks["known_static_or_tone_centroid_tolerance_hz"] for key, target in expected.items()
    )
    acceptance["static_short_cp_covered_and_long_cp_exceeded"] = (
        primary["CH1"]["pdp"]["power_fraction_outside_causal_cp"] == 0
        and primary["CH2"]["pdp"]["power_fraction_outside_causal_cp"] > 0.1
    )
    acceptance["signed_sinc_replay"] = all(
        primary[k]["native_paths"]["signed_sinc_projection_relative_error"]
        < checks["native_replay_max_relative_error"] for k in settings["replay_native_paths"]
    )
    acceptance["signed_shift_is_common_and_phase_only"] = all(
        v["phase_correction_relative_error"] < checks["native_signed_shift_max_relative_error"]
        for family in output["signed_shift_check"].values() for v in family.values()
    )
    floor = primary["CH0"]["doppler"]["nominal_compensated"]["rms_centered_hz"]
    acceptance["native_zero_speed_at_window_floor"] = all(
        abs(v["0"]["nominal_compensated"]["rms_centered_hz"] - floor)
        < checks["zero_speed_compensated_rms_tolerance_from_window_floor_hz"] for v in sweep.values()
    )
    acceptance["native_50mps_has_residual_spread"] = all(
        v["50"]["nominal_compensated"]["rms_centered_hz"] - floor
        > checks["positive_speed_must_increase_residual_rms_over_floor_hz"] for v in sweep.values()
    )
    quarters = primary["CH7"]["quarter_doppler_nominal_compensated"]
    slope = np.polyfit([q["center_time_s"] for q in quarters], [q["centroid_hz"] for q in quarters], 1)[0]
    output["chirp_centroid_slope_hz_per_s"] = float(slope)
    acceptance["synthetic_chirp_has_expected_rate"] = (
        abs(float(slope) - CHIRP_HZ_PER_S) < checks["chirp_quarter_centroid_rate_tolerance_hz_per_s"]
    )
    return acceptance


def run(config, output, raw_taps, upstream_root=None, worker=None):
    if output.resolve() == raw_taps.resolve():
        raise ValueError("The metrics and taps must have distinct output paths")
    config_bytes = config.read_bytes()
    protocol = json.loads(config_bytes)
    settings = protocol["audit"]
    pilot = protocol["pilot"]
    fs, cp = pilot["sample_rate_hz"], pilot["cp_samples"]
    n = settings["sample_count"]
    upstream = load_upstream(upstream_root)
    archive = {}
    upstream_package = upstream.root / "src/waveform_design"
    code = Path(__file__).resolve().parent
    result = {
        "protocol": protocol,
        "code_sha256": {str(file.name): _sha256(file.read_bytes()) for file in (
            code / "channels.py", code / "audit_channels.py", upstream_package / "openntn_channel.py",
            upstream_package / "channel.py", config,
        )},
        "waveform_design_revision": upstream.revision,
        "representative": {"aligned_sample_count": n, "sample_rate_hz": fs, "duration_s": n / fs},
        "primary": {}, "native_speed_sweep": {}, "signed_shift_check": {},
        "archive": {"file": raw_taps.name, "traces": {}},
    }
    for kind, seed in zip(KINDS, settings["primary_seeds_by_channel"], strict=True):
        channel = model_channel(kind, n, fs, seed, upstream=upstream, worker=worker)
        primary = _aligned(channel.taps, channel.first_lag, n)
        nominal = channel.parameters["nominal_doppler_hz"]
        lags = channel.first_lag + np.arange(primary.shape[1])
        metrics = _characterize(primary, lags / fs, fs, nominal, cp, settings)
        result["primary"][kind] = {
            "parameters": channel.parameters, "source": channel.source, "path_delays_s": channel.path_delays_s.tolist(),
            "first_lag": channel.first_lag, "last_lag": int(lags[-1]), **metrics,
        }
        stride = 1 if kind in settings["full_rate_archive_channels"] else settings["extra_archive_stride_samples"]
        manifest = result["archive"]["traces"]
        manifest[kind] = _archive_entry(archive, kind, channel, stride)
        manifest[kind]["parameters"] = channel.parameters
        manifest[kind]["source"] = channel.source
        if kind in settings["replay_native_paths"]:
            paths, replay = _native_paths(channel, upstream, worker, fs, cp, settings)
            result["primary"][kind]["native_paths"] = replay
            path_key = f"{kind}_cir"
            archive[path_key] = paths[::settings["extra_archive_stride_samples"]]
            manifest[kind]["cir_array"] = path_key
            manifest[kind]["cir_row_stride_samples"] = settings["extra_archive_stride_samples"]
            manifest[kind]["cir_source"] = replay["source"]
        if kind in ("CH5", "CH6"):
            speed_metrics = result["native_speed_sweep"][kind] = {}
            for speed in settings["native_speed_sweep_mps"]:
                extra = channel if speed == channel.parameters["terminal_speed_mps"] else _openntn_channel(
                    kind, n, fs, seed, upstream, worker, terminal_speed_mps=speed, satellite_doppler_hz=nominal,
                )
                aligned = _aligned(extra.taps, extra.first_lag, n)
                compensated = aligned * np.exp(-2j * np.pi * nominal * np.arange(n)[:, None] / fs)
                speed_metrics[str(speed)] = {
                    "physical_speed_limit_hz": speed * channel.parameters["carrier_hz"] / LIGHT_SPEED_MPS,
                    "seed": seed, "uncompensated": _doppler(aligned, fs), "nominal_compensated": _doppler(compensated, fs),
                    "temporal_nominal_compensated": _temporal(compensated, fs, settings["temporal_lag_samples"]),
                }
                if extra is not channel:
                    key = f"{kind}_speed_{speed}"
                    manifest[key] = _archive_entry(archive, key, extra, settings["extra_archive_stride_samples"])
                    manifest[key]["parameters"] = extra.parameters
                    manifest[key]["same_source_as"] = kind
            signed_metrics = result["signed_shift_check"][kind] = {}
            timeline = np.arange(channel.first_lag, n + int(lags[-1])) / fs
            for signed in settings["native_signed_shift_check_hz"]:
                extra = channel if signed == nominal else _openntn_channel(
                    kind, n, fs, seed, upstream, worker, satellite_doppler_hz=signed,
                )
                expected = channel.taps * np.exp(2j * np.pi * (signed - nominal) * timeline[:, None])
                signed_metrics[str(signed)] = {
                    "phase_correction_relative_error": _relative_error(extra.taps, expected), "seed": seed,
                    "uncompensated": _doppler(_aligned(extra.taps, extra.first_lag, n), fs),
                }
                if extra is not channel:
                    key = f"{kind}_signed_{signed}"
                    manifest[key] = _archive_entry(archive, key, extra, settings["extra_archive_stride_samples"])
                    manifest[key]["parameters"] = extra.parameters
                    manifest[key]["same_source_as"] = kind
        print(f"{kind} seed={seed} support=[{channel.first_lag},{lags[-1]}]", flush=True)
    result["acceptance"] = _checks(result, settings)
    archive["metadata_json"] = np.asarray(json.dumps(result["archive"], sort_keys=True))
    raw_taps.parent.mkdir(parents=True, exist_ok=True)
    with raw_taps.open("wb") as trace_file:
        np.savez_compressed(trace_file, **archive)
    with raw_taps.open("rb") as trace_file:
        result["archive"]["sha256"] = hashlib.file_digest(trace_file, "sha256").hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{output}\n{raw_taps}", flush=True)
    if not all(result["acceptance"].values()):
        failed = [name for name, passed in result["acceptance"].items() if not passed]
        raise ArithmeticError(f"Registered acceptance checks failed: {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ntn_v2/a_channels.json"))
    parser.add_argument("--output", type=Path, default=Path("results/ntn_v2/a-channel-audit.json"))
    parser.add_argument("--raw-taps", type=Path, default=Path("results/ntn_v2/a-channel-taps.npz"))
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--openntn-python", type=Path)
    parser.add_argument("--replay-cir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.replay_cir:
        _worker_cir(args.replay_cir)
    else:
        run(args.config, args.output, args.raw_taps, args.upstream_root, args.openntn_python)


if __name__ == "__main__":
    # Isolated OpenNTN Python is used only for a CIR replay and has no repo on sys.path.
    main()
