"""Evaluate frozen Stage E decisions with feedback and serial CPU budgets."""

import hashlib
import json
import math
import os
import platform
from functools import partial
from pathlib import Path
from time import perf_counter_ns

# Limit native numerical libraries before their first import.
THREAD_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)
for variable in THREAD_ENV:
    os.environ[variable] = "1"

import numpy as np
import scipy
import torch
from scipy.special import ndtr

from experiments.stage_b import qpsk_ser
from experiments.structured_channel import (
    FAMILIES, OBSERVATION_VARIANCE, SPECTRA, dft_basis, draw_channels, observe_channels,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
CHECKPOINT = RESULTS / "stage-e-model.pt"
SEEDS = (8201, 8202, 8203, 8204)
NOISE_SEED_OFFSET = 100000
CHANNEL_COUNT = 1024
SNR_DB = (-4, 0)
BLOCK_LENGTHS = (1024, 64)
PILOT_SYMBOLS = 16
SYMBOL_TIME_US = 50
FEEDBACK_BITS_PER_SYMBOL = 1
ANGLE_BITS = 5
PHASE_BITS = 5
MIN_NET_GAIN = 0.005
MAX_E_P95_MS = 10.0
NORMAL_95 = 1.959963984540054
TIMING_SEED = 8401
TIMED_PER_PRIMARY_CELL = 96
WARMUP_PER_PRIMARY_CELL = 4
E = "stage_e_quantized"
BASELINES = ("dft_sequential", "dft_joint")
FEEDBACK_BITS = dict.fromkeys(BASELINES, 2) | {E: ANGLE_BITS + PHASE_BITS}


def dft_selection(observed, snr_db, basis, joint):
    power = np.abs(observed @ basis) ** 2
    if joint:
        receive, transmit = np.divmod(power.reshape(len(power), -1).argmax(axis=1), basis.shape[1])
    else:
        transmit = power.sum(axis=1).argmax(axis=1)
        receive = power[np.arange(len(power)), :, transmit].argmax(axis=1)
    return basis.T[transmit], receive, None


def quantize_coefficients(coefficients):
    """Encode the amplitude angle on an endpoint-inclusive grid and phase on a circle."""
    alpha = np.arctan2(np.abs(coefficients[:, 1]), np.abs(coefficients[:, 0]))
    phase = np.angle(coefficients[:, 1] * coefficients[:, 0].conj())
    alpha_step = (np.pi / 2) / ((1 << ANGLE_BITS) - 1)
    phase_step = (2 * np.pi) / (1 << PHASE_BITS)
    alpha_index = np.rint(alpha / alpha_step).astype(np.int64)
    phase_index = np.rint(phase / phase_step).astype(np.int64) % (1 << PHASE_BITS)
    decoded_alpha = alpha_index * alpha_step
    decoded_phase = phase_index * phase_step
    return np.stack((np.cos(decoded_alpha), np.sin(decoded_alpha) * np.exp(1j * decoded_phase)), axis=1)


def e_selection(observed, snr_db, predict, basis):
    coefficients, receive = predict(observed, snr_db=snr_db)
    return quantize_coefficients(coefficients) @ basis.T, receive, coefficients


def benchmark(methods, channel_sets):
    """Measure warm single-instance elapsed wall time on structured inputs."""
    rng = np.random.default_rng(TIMING_SEED)
    warmup = []
    inputs = []
    for family, _, _, observed in channel_sets:
        if family not in FAMILIES:
            continue
        for snr_db in SNR_DB:
            indices = rng.choice(len(observed), size=TIMED_PER_PRIMARY_CELL + WARMUP_PER_PRIMARY_CELL, replace=False)
            warmup.extend((observed[index:index + 1], snr_db) for index in indices[:WARMUP_PER_PRIMARY_CELL])
            inputs.extend((observed[index:index + 1], snr_db) for index in indices[WARMUP_PER_PRIMARY_CELL:])
    for observed, snr_db in warmup:
        for choose in methods.values():
            choose(observed, snr_db)

    rng.shuffle(inputs)
    names = tuple(methods)
    timings = {method: [] for method in names}
    for observed, snr_db in inputs:
        for index in rng.permutation(len(names)):
            name = names[index]
            choose = methods[name]
            started = perf_counter_ns()
            choose(observed, snr_db)
            timings[name].append(perf_counter_ns() - started)

    report = {}
    for name, durations_ns in timings.items():
        median, p95, p99 = np.percentile(durations_ns, (50, 95, 99), method="linear") / 1000
        report[name] = {
            "single_channel_samples": len(durations_ns),
            "min_us": min(durations_ns) / 1000,
            "median_us": float(median),
            "p95_us": float(p95),
            "p99_us": float(p99),
            "max_us": max(durations_ns) / 1000,
            "charged_symbols": math.ceil(p95 / SYMBOL_TIME_US),
        }
    return report


def selected_response(channels, beams, receive):
    rows = channels[np.arange(len(channels)), receive]
    return np.einsum("nt,nt->n", rows, beams)


def estimated_phase_detection(response, observed_response, snr_db):
    """Return conditional QPSK SER and residual phase using pilot-based detection."""
    observed_magnitude = np.abs(observed_response)
    correction = np.divide(
        observed_response.conj(), observed_magnitude,
        out=np.ones_like(observed_response), where=observed_magnitude > 0,
    )
    rotated = response * correction
    scale = np.sqrt(10 ** (snr_db / 10))
    margin_a = scale * (rotated.real + rotated.imag)
    margin_b = scale * (rotated.real - rotated.imag)
    ser = 1 - ndtr(margin_a) * ndtr(margin_b)
    return ser, np.angle(rotated)


def paired_statistics(difference):
    mean = float(difference.mean())
    sd = float(difference.std(ddof=1))
    half_width = NORMAL_95 * sd / math.sqrt(len(difference))
    return {"mean": mean, "sample_sd": sd, "ci95": [mean - half_width, mean + half_width]}


def budget(block_symbols, timings):
    result = {}
    for method, feedback_bits in FEEDBACK_BITS.items():
        feedback_symbols = math.ceil(feedback_bits / FEEDBACK_BITS_PER_SYMBOL)
        cpu_symbols = timings[method]["charged_symbols"]
        result[method] = {
            "pilot_symbols": PILOT_SYMBOLS,
            "feedback_bits": feedback_bits,
            "feedback_symbols": feedback_symbols,
            "serial_cpu_symbols": cpu_symbols,
            "available_payload_symbols": max(0, block_symbols - PILOT_SYMBOLS - feedback_symbols - cpu_symbols),
        }
    return result


def net_comparison(block_symbols, ser, method_budget):
    net = {
        name: 2 * (1 - errors) * method_budget[name]["available_payload_symbols"] / block_symbols
        for name, errors in ser.items()
    }
    feasible = [name for name in BASELINES if method_budget[name]["available_payload_symbols"] > 0]
    stronger = max(feasible, key=lambda name: net[name].mean(), default=None)
    comparisons = {}
    for name in BASELINES:
        statistics = paired_statistics(net[E] - net[name])
        comparisons[name] = {
            **statistics,
            "mean_margin_from_threshold": statistics["mean"] - MIN_NET_GAIN,
            "meets_gain_thresholds": statistics["mean"] >= MIN_NET_GAIN and statistics["ci95"][0] > 0,
        }
    e_feasible = method_budget[E]["available_payload_symbols"] > 0
    return {
        "mean_net_bits_per_use": {name: float(values.mean()) for name, values in net.items()},
        "paired_gain_vs_baselines": comparisons,
        "stronger_feasible_baseline": stronger,
        "pass_vs_stronger_feasible_baseline": bool(
            e_feasible and stronger is not None and comparisons[stronger]["meets_gain_thresholds"]
        ),
        "pass_vs_every_feasible_baseline": bool(
            e_feasible and feasible and all(comparisons[name]["meets_gain_thresholds"] for name in feasible)
        ),
    }


def evaluate(channel_sets, methods, basis, budgets):
    cases = []
    for family, seed, true, observed in channel_sets:
        for snr_db in SNR_DB:
            physical_gain = {}
            ser = {}
            mean_abs_phase_error = {}
            beam_norm_error = {}
            for name, select in methods.items():
                beams, receive, raw_coefficients = select(observed, snr_db)
                response = selected_response(true, beams, receive)
                observed_response = selected_response(observed, beams, receive)
                physical_gain[name] = np.abs(response) ** 2
                ser[name], residual_phase = estimated_phase_detection(response, observed_response, snr_db)
                mean_abs_phase_error[name] = float(np.abs(residual_phase).mean())
                beam_norm_error[name] = float(np.max(np.abs(np.linalg.norm(beams, axis=1) - 1)))
                if raw_coefficients is not None:
                    raw_beams = raw_coefficients @ basis.T
                    raw_response = selected_response(true, raw_beams, receive)
                    raw_observed_response = selected_response(observed, raw_beams, receive)
                    raw_ser, _ = estimated_phase_detection(raw_response, raw_observed_response, snr_db)
                    raw_gain = np.abs(raw_response) ** 2
            coherent_ser = {name: qpsk_ser(gain, snr_db) for name, gain in physical_gain.items()}
            cases.append({
                "family": family,
                "seed": seed,
                "noise_seed": seed + NOISE_SEED_OFFSET,
                "noise_family_index": tuple(SPECTRA).index(family),
                "snr_db": snr_db,
                "primary_family": family in FAMILIES,
                "channels": len(true),
                "mean_true_physical_gain": {name: float(gain.mean()) for name, gain in physical_gain.items()},
                "mean_conditional_ser": {name: float(errors.mean()) for name, errors in ser.items()},
                "mean_abs_residual_phase_radians": mean_abs_phase_error,
                "mean_exact_phase_conditional_ser": {name: float(errors.mean()) for name, errors in coherent_ser.items()},
                "max_physical_beam_unit_norm_error": beam_norm_error,
                "stage_e_quantization": {
                    "mean_unquantized_true_physical_gain": float(raw_gain.mean()),
                    "mean_unquantized_conditional_ser": float(raw_ser.mean()),
                    "mean_quantized_minus_unquantized_gain": float((physical_gain[E] - raw_gain).mean()),
                    "mean_quantized_minus_unquantized_ser": float((ser[E] - raw_ser).mean()),
                },
                "block_metrics": {
                    str(length): net_comparison(length, ser, budgets[length]) for length in BLOCK_LENGTHS
                },
                "exact_phase_diagnostic_block_metrics": {
                    str(length): net_comparison(length, coherent_ser, budgets[length]) for length in BLOCK_LENGTHS
                },
            })
    return cases


def summarize(cases, block_length):
    rows = [case["block_metrics"][str(block_length)] for case in cases]
    summaries = {}
    for method in (*BASELINES, "stronger_feasible_baseline"):
        comparisons = [
            row["paired_gain_vs_baselines"][row[method] if method == "stronger_feasible_baseline" else method]
            for row in rows if method != "stronger_feasible_baseline" or row[method] is not None
        ]
        if comparisons:
            means = [item["mean"] for item in comparisons]
            summaries[method] = {
                "cells_compared": len(comparisons),
                "cells_meeting_gain_thresholds": sum(item["meets_gain_thresholds"] for item in comparisons),
                "minimum_mean_gain_bits_per_use": min(means),
                "average_cell_mean_gain_bits_per_use": sum(means) / len(means),
                "maximum_mean_gain_bits_per_use": max(means),
                "minimum_ci95_lower_bits_per_use": min(item["ci95"][0] for item in comparisons),
            }
    return summaries


def system_info():
    cpu_info = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    cpu_model = next((line.partition(":")[2].strip() for line in cpu_info.splitlines()
                      if line.startswith("model name")), platform.processor())
    return {
        "cpu_model": cpu_model,
        "logical_cpus_available": len(os.sched_getaffinity(0)),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "torch_version": str(torch.__version__),
        "torch_intraop_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "native_thread_environment": {name: os.environ[name] for name in THREAD_ENV},
    }


def main():
    from experiments.stage_e import load_model, predict_numpy

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_model(CHECKPOINT)
    basis = dft_basis()
    k2_basis = basis[:, :2]
    methods = {
        BASELINES[0]: partial(dft_selection, basis=basis, joint=False),
        BASELINES[1]: partial(dft_selection, basis=basis, joint=True),
        E: partial(e_selection, predict=partial(predict_numpy, model), basis=k2_basis),
    }
    channel_sets = []
    for family in (*FAMILIES, "iid"):
        for seed in SEEDS:
            true = draw_channels(seed, family, CHANNEL_COUNT)
            noise_seed = np.random.SeedSequence([seed + NOISE_SEED_OFFSET, tuple(SPECTRA).index(family)])
            channel_sets.append((family, seed, true, observe_channels(true, noise_seed)))

    timings = benchmark(methods, channel_sets)
    budgets = {length: budget(length, timings) for length in BLOCK_LENGTHS}
    cases = evaluate(channel_sets, methods, k2_basis, budgets)
    primary = [case for case in cases if case["primary_family"]]
    iid = [case for case in cases if not case["primary_family"]]
    normal_block = str(BLOCK_LENGTHS[0])
    e_latency_passed = timings[E]["p95_us"] <= MAX_E_P95_MS * 1000
    failures = [
        {key: case[key] for key in ("family", "seed", "snr_db")}
        for case in primary if not case["block_metrics"][normal_block]["pass_vs_every_feasible_baseline"]
    ]
    result = {
        "stage": "F",
        "passed": e_latency_passed and not failures,
        "acceptance": {
            "primary_cells": len(primary),
            "required_mean_paired_gain_bits_per_use": MIN_NET_GAIN,
            "required_paired_ci95_lower_strictly_greater_than": 0,
            "maximum_stage_e_p95_ms": MAX_E_P95_MS,
            "stage_e_latency_passed": e_latency_passed,
            "stronger_baseline_rule": "Highest mean net bits/use in the same cell among DFT methods with positive payload.",
            "failing_primary_cells": failures,
            "all_primary_cells_pass_vs_every_feasible_baseline": all(
                case["block_metrics"][normal_block]["pass_vs_every_feasible_baseline"] for case in primary
            ),
        },
        "config": {
            "primary_families": FAMILIES,
            "iid_counterfactual": "iid",
            "transmit_mode_spectra": SPECTRA,
            "channel_seeds": SEEDS,
            "noise_seed_offset": NOISE_SEED_OFFSET,
            "seed_sequence_components": "[seed, family_index] for channels; [seed + noise_seed_offset, family_index] for CSI",
            "channels_per_family_and_seed": CHANNEL_COUNT,
            "snr_db": SNR_DB,
            "pilot_symbols": PILOT_SYMBOLS,
            "observed_csi_noise_complex_variance_per_coefficient": OBSERVATION_VARIANCE,
            "feedback_bits_per_symbol": FEEDBACK_BITS_PER_SYMBOL,
            "symbol_time_us": SYMBOL_TIME_US,
            "normal_block_symbols": BLOCK_LENGTHS[0],
            "stress_block_symbols": BLOCK_LENGTHS[1],
            "budget_by_block_and_method": budgets,
            "quantization": {
                "amplitude_angle_bits": ANGLE_BITS,
                "relative_phase_bits": PHASE_BITS,
                "transmit_dft_columns_zero_indexed": (0, 1),
                "rule": "Reconstruct [cos(alpha), exp(j*phase)*sin(alpha)] after dropping common phase. Round alpha to the nearest of 32 evenly spaced levels including 0 and pi/2; phase to the nearest of 32 periodic levels.",
            },
            "model_checkpoint": str(CHECKPOINT.relative_to(RESULTS.parent)),
            "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
            "parameter_count_by_method": dict.fromkeys(BASELINES, 0) | {
                E: sum(parameter.numel() for parameter in model.parameters()),
            },
        },
        "runtime": {
            "system": system_info(),
            "clock": "perf_counter_ns elapsed wall time",
            "timing_sample_seed": TIMING_SEED,
            "single_channel_samples_per_primary_cell": TIMED_PER_PRIMARY_CELL,
            "warmup_calls_excluded_per_primary_cell_and_method": WARMUP_PER_PRIMARY_CELL,
            "p95_estimator": "Pooled linear-interpolated percentile over all primary cells; shared with stress cases.",
            "timed": "Single-instance estimated-CSI processing, receiver selection, feedback index selection and physical beam lookup or reconstruction, including Stage E coefficient quantization and decoding.",
            "excluded": "Channel drawing, pilot transmission and CSI estimation, checkpoint loading, feedback transport, payload processing and SER evaluation. Pilots and feedback are charged as separate symbol costs. CSI estimation has no separate CPU charge.",
            "methods": timings,
        },
        "observations": {
            "structured_normal": summarize(primary, BLOCK_LENGTHS[0]),
            "structured_short": summarize(primary, BLOCK_LENGTHS[1]),
            "iid_normal": summarize(iid, BLOCK_LENGTHS[0]),
            "iid_short": summarize(iid, BLOCK_LENGTHS[1]),
        },
        "limitations": [
            "Net bits/use measures expected correctly detected payload symbol bits (2*(1-SER)*payload fraction). It is not a net information rate or a bitwise error metric.",
            "Conditional QPSK SER integrates AWGN on both decision axes using the true effective response derotated by the estimated phase of the final physical beam and chosen antenna. A zero estimated response uses phase zero. Exact-phase SER and net comparisons are companion diagnostics. No channel-tracking errors or coding effects are modeled.",
            "Each channel stays constant for one block. The fixed CSI noise variance abstracts 16 pilot symbols and is shared across methods and SNRs. This model does not simulate pilot processing latency.",
            "Assumes reliable one-bit-per-symbol feedback and serial CPU cost charged at the measured p95, with no packet headers, switching delays or hardware transfer costs. Receiver selection is local, including for the quantized beam.",
            "Latency reflects warm, single-channel calls on this WSL CPU. The measured wall time includes Python dispatch and can vary with host scheduling, software versions and processor.",
            "Confidence intervals are paired normal intervals over draws within cells, with no multiplicity adjustment. The stronger baseline is chosen by same-cell mean net performance; both comparisons are reported.",
            "The 64-symbol block and iid counterfactual use the same overhead model and do not enter the primary pass decision.",
        ],
        "cases": cases,
    }
    output = RESULTS / "stage-f.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "acceptance": result["acceptance"],
                      "timings": timings, "observations": result["observations"]}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
