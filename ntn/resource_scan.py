"""Run the preregistered P0 transmit-resource and receive-capability scan."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .link import TimeDomainLink, load_upstream, make_openntn

N = 16
CP = 4
ACTIVE = (-4, -3, -2, -1, 1, 2, 3, 4)
BLOCKS = 4
SAMPLE_COUNT = BLOCKS * (N + CP)
SYMBOL_COUNT = BLOCKS * len(ACTIVE)
SAMPLE_RATE_HZ = 480_000
OCCUPIED_EDGE = 4.5 / N
NOISE_VARIANCE = 0.04
RESOURCE_SEED = 320_100
RESOURCE_FRAMES = 64
OVERSAMPLING = (8, 16)
NUMERIC_TOLERANCE = 1e-10
OVERSAMPLED_ENERGY_RTOL = 1e-9
PAPR_LIMIT_DB = 0.75
OOB_LIMIT_DB = 0.25
SPECTRAL_CONVERGENCE_DB = 0.15
DEV_CHANNELS = 4
TEST_CHANNELS = 8
FRAMES_PER_CHANNEL = 96
BOOTSTRAP_DRAWS = 10_000
CAPS = ("diagonal", "within_block", "full")
SCENARIOS = {
    "zero_doppler_short_delay": (0, 0.1e-6),
    "stress_doppler_short_delay": (12_000, 0.1e-6),
    "zero_doppler_long_delay": (0, 10e-6),
    "stress_doppler_long_delay": (12_000, 10e-6),
}
WINDOWS = {
    "cp": (0.0, 0.0, 0.0, 0.0),
    "cos1_neg_005": (-0.05, 0.0, 0.0, 0.0),
    "cos1_neg_010": (-0.10, 0.0, 0.0, 0.0),
    "cos1_pos_005": (0.05, 0.0, 0.0, 0.0),
    "cos2_neg_005": (0.0, -0.05, 0.0, 0.0),
    "cos12_neg_005": (-0.05, -0.05, 0.0, 0.0),
    "cos12_mixed": (-0.10, 0.05, 0.0, 0.0),
}


def resource_screen(upstream, structure, pulses, identity):
    """Measure actual upstream synthesis and spectrum on paired resource frames."""
    rng = np.random.default_rng(RESOURCE_SEED)
    frames = [upstream.qpsk(rng, BLOCKS, structure) for _ in range(RESOURCE_FRAMES)]
    single_carrier = np.zeros((BLOCKS, len(ACTIVE)), dtype=complex)
    single_carrier[:, 0] = 1
    records = {}
    for name, pulse in pulses.items():
        link = TimeDomainLink(upstream, structure, pulse, pulses["cp"], BLOCKS, identity)
        expected_energy = float(np.linalg.norm(link.tx_matrix(), "fro") ** 2)
        base = [upstream.transmit(frame, structure, pulse) for frame in frames]
        levels, block_papr = [], []
        for factor in OVERSAMPLING:
            paprs, oob, energy, parseval, decimation = [], [], [], [], []
            for frame, base_samples in zip(frames, base):
                samples = upstream.transmit_oversampled(frame, structure, pulse, factor)
                _, _, papr, oob_ratio, parseval_error = upstream.spectral_metrics(
                    samples, factor, structure.length, OCCUPIED_EDGE
                )
                paprs.extend(papr)
                oob.append(oob_ratio)
                energy.append(np.vdot(samples, samples).real / factor)
                parseval.append(parseval_error)
                decimation.append(np.max(abs(samples[::factor] - base_samples)))
            probe = upstream.transmit_oversampled(single_carrier, structure, pulse, factor)
            # All carriers share a common envelope. Symbol independence removes cross terms.
            oversampled_energy = len(ACTIVE) * np.vdot(probe, probe).real / factor
            levels.append({
                "factor": factor,
                "oob_db": float(10 * np.log10(np.average(oob, weights=energy))),
                "worst_block_papr_db": float(max(paprs)),
                "expected_frame_energy": float(oversampled_energy),
                "max_parseval_relative_error": float(max(parseval)),
                "max_decimation_absolute_error": float(max(decimation)),
            })
            block_papr.append(np.array(paprs))
        oob_convergence = abs(levels[1]["oob_db"] - levels[0]["oob_db"])
        papr_convergence = float(np.max(abs(block_papr[1] - block_papr[0])))
        baseline = records["cp"]["oversampling"][-1] if records else levels[-1]
        oob_increase = levels[-1]["oob_db"] - baseline["oob_db"]
        papr_increase = levels[-1]["worst_block_papr_db"] - baseline["worst_block_papr_db"]
        checks = {
            "sampled_energy": abs(expected_energy - SYMBOL_COUNT) <= NUMERIC_TOLERANCE,
            "oversampled_energy": all(
                abs(level["expected_frame_energy"] / SYMBOL_COUNT - 1) <= OVERSAMPLED_ENERGY_RTOL
                for level in levels
            ),
            "parseval": all(level["max_parseval_relative_error"] <= NUMERIC_TOLERANCE for level in levels),
            "decimation": all(level["max_decimation_absolute_error"] <= NUMERIC_TOLERANCE for level in levels),
            "oob_convergence": oob_convergence <= SPECTRAL_CONVERGENCE_DB,
            "papr_convergence": papr_convergence <= SPECTRAL_CONVERGENCE_DB,
            "oob_limit": oob_increase <= OOB_LIMIT_DB,
            "papr_limit": papr_increase <= PAPR_LIMIT_DB,
        }
        records[name] = {
            "coefficients": pulse.coefficients,
            "sampled_expected_frame_energy": expected_energy,
            "oversampling": levels,
            "oob_convergence_db": oob_convergence,
            "max_block_papr_convergence_db": papr_convergence,
            "oob_increase_vs_cp_db": oob_increase,
            "papr_increase_vs_cp_db": papr_increase,
            "checks": checks,
            "eligible": all(checks.values()),
        }
    if not records["cp"]["eligible"]:
        raise RuntimeError(f"CP resource checks failed: {records['cp']}")
    return records


def lmmse_weights(effective, analysis):
    """Use the true output covariance for each declared observation subset."""
    covariance = effective @ effective.conj().T + NOISE_VARIANCE * (analysis @ analysis.conj().T)
    weights = {
        "diagonal": np.diag(effective.diagonal().conj() / covariance.diagonal().real),
        "within_block": np.zeros_like(effective),
        "full": np.linalg.solve(covariance, effective).conj().T,
    }
    for start in range(0, SYMBOL_COUNT, len(ACTIVE)):
        group = slice(start, start + len(ACTIVE))
        weights["within_block"][group, group] = np.linalg.solve(
            covariance[group, group], effective[group, group]
        ).conj().T
    return weights


def paired_frames(upstream, structure, symbol_seed, noise_seed):
    symbols = upstream.qpsk(
        np.random.default_rng(symbol_seed), BLOCKS * FRAMES_PER_CHANNEL, structure
    ).reshape(FRAMES_PER_CHANNEL, SYMBOL_COUNT)
    noise_rng = np.random.default_rng(noise_seed)
    shape = (FRAMES_PER_CHANNEL, SAMPLE_COUNT)
    noise = np.sqrt(NOISE_VARIANCE / 2) * (
        noise_rng.standard_normal(shape) + 1j * noise_rng.standard_normal(shape)
    )
    return symbols, noise


def error_count(estimated, symbols):
    real_error = (estimated.real < 0) != (symbols.real < 0)
    imag_error = (estimated.imag < 0) != (symbols.imag < 0)
    return int(np.count_nonzero(real_error | imag_error))


def observe(link, symbols, noise):
    """Cross-check the explicit symbol-domain batch against direct propagation."""
    effective = link.effective_matrix()
    analysis = link.rx_matrix()
    observed = symbols @ effective.T + noise @ analysis.T
    direct = link.forward(symbols[0], noise=noise[0])
    residual = float(np.max(abs(observed[0] - direct)))
    if not np.isfinite(residual) or residual > NUMERIC_TOLERANCE:
        raise RuntimeError(f"Direct transmission disagrees with effective matrix: {residual}")
    return effective, analysis, observed, residual


def classical_control(upstream, structure, cp_pulse):
    taps = np.array([1, 0.29 + 0.17j, -0.11 + 0.19j])
    channel = upstream.OpenNTNChannel(
        np.tile(taps, (SAMPLE_COUNT + len(taps) - 1, 1)),
        0, np.arange(len(taps)) / SAMPLE_RATE_HZ, {}, {},
    )
    link = TimeDomainLink(upstream, structure, cp_pulse, cp_pulse, BLOCKS, channel)
    symbols, noise = paired_frames(upstream, structure, 350_000, 350_001)
    effective, analysis, observed, direct_residual = observe(link, symbols, noise)
    response = np.tile(np.fft.fft(taps, n=N)[np.array(ACTIVE) % N], BLOCKS)
    expected = observed * (response.conj() / (abs(response) ** 2 + NOISE_VARIANCE * (N + CP) / N))
    matrix_error = float(np.max(abs(effective - np.diag(response))))
    estimates = {cap: observed @ weights.T for cap, weights in lmmse_weights(effective, analysis).items()}
    output_errors = {cap: float(np.max(abs(estimate - expected))) for cap, estimate in estimates.items()}
    if max(matrix_error, *output_errors.values()) > NUMERIC_TOLERANCE:
        raise RuntimeError(f"Static CP-OFDM disagrees with classical diagonal solution: {matrix_error}, {output_errors}")
    errors = {cap: error_count(estimate, symbols) for cap, estimate in estimates.items()}
    return {
        "taps_real_imag": [[float(tap.real), float(tap.imag)] for tap in taps],
        "matrix_max_absolute_error": matrix_error,
        "lmmse_max_absolute_error": output_errors,
        "direct_forward_max_absolute_error": direct_residual,
        "symbol_count": symbols.size,
        "symbol_errors": errors,
        "ser": {cap: count / symbols.size for cap, count in errors.items()},
    }


def evaluate_channel(upstream, structure, pulses, names, scenario, seed, openntn_python):
    doppler, delay = SCENARIOS[scenario]
    channel = make_openntn(
        upstream, SAMPLE_COUNT, seed=seed, sample_rate_hz=SAMPLE_RATE_HZ, model="A",
        satellite_doppler_hz=doppler, delay_spread_s=delay, terminal_speed_mps=0,
        openntn_python=openntn_python,
    )
    symbol_seed, noise_seed = seed + 10_000, seed + 20_000
    symbols, noise = paired_frames(upstream, structure, symbol_seed, noise_seed)
    errors, residuals = {}, {}
    for name in names:
        link = TimeDomainLink(upstream, structure, pulses[name], pulses["cp"], BLOCKS, channel)
        effective, analysis, observed, residuals[name] = observe(link, symbols, noise)
        errors[name] = {
            cap: error_count(observed @ weights.T, symbols)
            for cap, weights in lmmse_weights(effective, analysis).items()
        }
    taps = np.asarray(channel.taps, dtype="<c16", order="C")
    return {
        "scenario": scenario,
        "channel_seed": seed,
        "symbol_seed": symbol_seed,
        "noise_seed": noise_seed,
        "channel_parameters": channel.parameters,
        "channel_source": channel.source,
        "first_lag": channel.first_lag,
        "last_lag": channel.first_lag + taps.shape[1] - 1,
        "tap_shape": taps.shape,
        "tap_sha256_complex128_le_c_order": hashlib.sha256(taps.tobytes()).hexdigest(),
        "path_delays_s": channel.path_delays_s.tolist(),
        "symbols_per_method": symbols.size,
        "symbol_errors": errors,
        "direct_forward_max_absolute_error": residuals,
    }


def evaluate_stage(upstream, structure, pulses, names, stage, count, openntn_python, workers):
    tasks = [
        (scenario, 330_000 + 1000 * index + 100 * stage + draw)
        for index, scenario in enumerate(SCENARIOS)
        for draw in range(count)
    ]

    def run_one(task):
        scenario, seed = task
        return evaluate_channel(upstream, structure, pulses, names, scenario, seed, openntn_python)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_one, tasks))


def select_windows(resource, dev):
    feasible = [name for name in WINDOWS if resource[name]["eligible"]]
    symbol_total = sum(channel["symbols_per_method"] for channel in dev)
    dev_ser = {
        name: {cap: sum(channel["symbol_errors"][name][cap] for channel in dev) / symbol_total for cap in CAPS}
        for name in feasible
    }
    choices = {}
    for constraint, windows in (("cp_only", ["cp"]), ("registered_windows", feasible)):
        staged = min(windows, key=lambda name: resource[name]["oversampling"][-1]["oob_db"])
        choices[constraint] = {
            cap: {"staged": staged, "joint": min(windows, key=lambda name: dev_ser[name][cap]), "cp": "cp"}
            for cap in CAPS
        }
    return choices, dev_ser


def summarize(test, choices):
    summaries = {}
    for index, scenario in enumerate(SCENARIOS):
        channels = [channel for channel in test if channel["scenario"] == scenario]
        rng = np.random.default_rng(360_000 + index)
        bootstrap = rng.integers(0, len(channels), (BOOTSTRAP_DRAWS, len(channels)))
        per_channel_symbols = np.array([channel["symbols_per_method"] for channel in channels])
        summaries[scenario] = {}
        for constraint, receivers in choices.items():
            summaries[scenario][constraint] = {}
            for cap, methods in receivers.items():
                counts = {
                    method: np.array([channel["symbol_errors"][name][cap] for channel in channels])
                    for method, name in methods.items()
                }
                ser_by_method = {method: count / per_channel_symbols for method, count in counts.items()}
                differences = {}
                for baseline in ("staged", "cp"):
                    delta = ser_by_method[baseline] - ser_by_method["joint"]
                    ci = np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975])
                    differences[f"{baseline}_minus_joint"] = {
                        "mean": float(delta.mean()), "by_channel": delta.tolist(),
                        "bootstrap_95_percent_interval": ci.tolist(),
                    }
                summaries[scenario][constraint][cap] = {
                    "symbol_errors": {method: int(count.sum()) for method, count in counts.items()},
                    "symbols_per_method": int(per_channel_symbols.sum()),
                    "ser": {method: float(values.mean()) for method, values in ser_by_method.items()},
                    "paired_ser_difference": differences,
                    "positive_primary_gain": differences["staged_minus_joint"]["bootstrap_95_percent_interval"][0] > 0,
                }
    return summaries


def run(upstream, openntn_python=None, workers=1):
    structure = upstream.Structure(n=N, cp=CP, active=ACTIVE)
    pulses = {name: upstream.Pulse(coefficients=coefficients) for name, coefficients in WINDOWS.items()}
    identity = upstream.OpenNTNChannel(
        np.ones((SAMPLE_COUNT, 1), dtype=complex), 0, np.array([0.0]), {}, {}
    )
    resource = resource_screen(upstream, structure, pulses, identity)
    classical = classical_control(upstream, structure, pulses["cp"])
    eligible = [name for name in WINDOWS if resource[name]["eligible"]]
    print(f"Eligible windows: {', '.join(eligible)}. Running development channels.", flush=True)
    dev = evaluate_stage(upstream, structure, pulses, eligible, 0, DEV_CHANNELS, openntn_python, workers)
    choices, dev_ser = select_windows(resource, dev)
    frozen = {name for receivers in choices.values() for methods in receivers.values() for name in methods.values()}
    print(f"Frozen test windows: {', '.join(name for name in WINDOWS if name in frozen)}.", flush=True)
    test = evaluate_stage(
        upstream, structure, pulses, [name for name in WINDOWS if name in frozen],
        1, TEST_CHANNELS, openntn_python, workers,
    )
    return {
        "protocol": "docs/ntn-p0-scan.md",
        "provenance": {
            "waveform_design_revision": upstream.revision,
            "numpy_version": np.__version__,
            "resource_scan_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "link_sha256": hashlib.sha256(Path(__file__).with_name("link.py").read_bytes()).hexdigest(),
        },
        "configuration": {
            "fft_size": N, "cp_samples": CP, "active_subcarriers": ACTIVE, "blocks": BLOCKS,
            "frame_samples": SAMPLE_COUNT, "frame_symbols": SYMBOL_COUNT, "sample_rate_hz": SAMPLE_RATE_HZ,
            "occupied_edge_hz": OCCUPIED_EDGE * SAMPLE_RATE_HZ, "time_noise_variance": NOISE_VARIANCE,
            "resource_seed": RESOURCE_SEED, "resource_frames": RESOURCE_FRAMES,
            "resource_limits_db": {"oob_increase": OOB_LIMIT_DB, "papr_increase": PAPR_LIMIT_DB,
                                   "oversampling_convergence": SPECTRAL_CONVERGENCE_DB},
            "numerical_tolerance": NUMERIC_TOLERANCE,
            "oversampled_energy_relative_tolerance": OVERSAMPLED_ENERGY_RTOL,
            "development_channels_per_scenario": DEV_CHANNELS, "test_channels_per_scenario": TEST_CHANNELS,
            "frames_per_channel": FRAMES_PER_CHANNEL, "bootstrap_draws": BOOTSTRAP_DRAWS,
            "scenarios": {name: {"satellite_doppler_hz": doppler, "delay_spread_s": delay}
                          for name, (doppler, delay) in SCENARIOS.items()},
        },
        "resource_screen": resource,
        "classical_static_control": classical,
        "development": {"pooled_ser": dev_ser, "channels": dev},
        "frozen_choices": choices,
        "test": {"summaries": summarize(test, choices), "channels": test},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--openntn-python", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, default=Path("results/ntn-resource-scan.json"))
    args = parser.parse_args()
    result = run(load_upstream(args.upstream_root), args.openntn_python, args.workers)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
