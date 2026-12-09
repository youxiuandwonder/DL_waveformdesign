"""Native V2 aging replay, paired mechanism controls, and a fixed-payload CSI experiment."""

import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import correlate

from audit.evidence import write_case
from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.metrics import ResourceGate, conditioned_ser, hard_metrics, proper_noise, qpsk
from ntn_v2.observation import observe_frame
from ntn_v2.run_aging import waiting_times
from ntn_v2.run_search import case_noise, grid
from ntn_v2.transmitters import build_candidate
from .aging_native import trajectory


def digest(values):
    return sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def signed_matrix(taps, first_lag, length, start=0):
    """Rows of a global signed-lag trajectory for an isolated input window."""
    result = np.zeros((length, length), dtype=np.complex128)
    for row in range(length):
        tap_row = taps[start + row - first_lag]
        for column, tap in enumerate(tap_row):
            source = row - (first_lag + column)
            if 0 <= source < length:
                result[row, source] = tap
    return result


def phase_statistics(values):
    mean = np.sum(values)
    scale = np.sum(np.abs(values))
    return {"angle_deg": float(np.rad2deg(np.angle(mean))),
            "concentration": float(np.abs(mean) / scale) if scale else 0.0}


def gram_offdiag(matrix):
    gram = matrix.conj().T @ matrix
    gram -= np.diag(gram.diagonal())
    return float(np.vdot(gram, gram).real / matrix.shape[1])


def interventions(x, n, H, G, A, B, variance, symbols, left_est):
    """Counterfactuals use measured diagonal phases and preserve all untouched terms."""
    R = B @ A
    K = R @ H @ G
    diagonal = K.diagonal()
    D = np.diag(diagonal)
    same_block = symbols[:, None] == symbols[None, :]
    ici = np.where(same_block, K - D, 0)
    isi = np.where(same_block, 0, K)
    error = n @ R.T
    public = np.angle(diagonal.sum())
    phases = np.empty_like(diagonal.real)
    block_stats = []
    for block in np.unique(symbols):
        mask = symbols == block
        phases[mask] = np.angle(diagonal[mask].sum())
        block_stats.append(phase_statistics(diagonal[mask]))
    rotations = {"none": np.ones_like(phases), "common": np.exp(-1j * public),
                 "per_symbol": np.exp(-1j * phases)}
    factorial = {}
    outputs = {}
    for phase, keep_ici, keep_isi, keep_noise in itertools.product(rotations, (True, False), (True, False), (True, False)):
        output = (x @ (D + ici * keep_ici + isi * keep_isi).T + error * keep_noise) * rotations[phase]
        key = (phase, keep_ici, keep_isi, keep_noise)
        outputs[key] = output
        factorial[f"{phase}:ici{int(keep_ici)}:isi{int(keep_isi)}:noise{int(keep_noise)}"] = hard_metrics(output, x)
    controls = {
        "A0": ("none", True, True, True),
        "A1_common_phase": ("common", True, True, True),
        "A2_symbol_phase": ("per_symbol", True, True, True),
        "A3_remove_ici": ("none", False, True, True),
        "A4_remove_isi": ("none", True, False, True),
        "A5_remove_noise": ("none", True, True, False),
        "A6_remove_ici_isi": ("none", False, False, True),
        "A7_symbol_phase_remove_ici_isi": ("per_symbol", False, False, True),
    }
    mixing = np.zeros((4, 4), dtype=int)

    def quadrant(values):
        return 2 * (values.real >= 0).astype(int) + (values.imag >= 0)

    np.add.at(mixing, (quadrant(x), quadrant(outputs[controls["A0"]])), 1)
    left_true = A @ H
    den = np.vdot(left_est, left_est)
    scalar = np.vdot(left_est, left_true) / den if den.real else 0j
    covariance = variance * R @ R.conj().T
    dimension = len(diagonal)
    diagonal_mismatch = float(np.mean(np.abs(diagonal - 1) ** 2))
    ici_power = float(np.vdot(ici, ici).real / dimension)
    isi_power = float(np.vdot(isi, isi).real / dimension)
    noise_power = float(np.trace(covariance).real / dimension)
    return {
        "controls": {name: hard_metrics(outputs[key], x) for name, key in controls.items()},
        "factorial": factorial,
        "phi_common": phase_statistics(diagonal),
        "phi_by_symbol": block_stats,
        "diagonal_abs": np.abs(diagonal).tolist(),
        "diagonal_phase_deg": np.rad2deg(np.angle(diagonal)).tolist(),
        "diagonal_signal_power": float(np.mean(np.abs(diagonal)**2)),
        "diagonal_mismatch_power": diagonal_mismatch,
        "ici_power": ici_power, "isi_power": isi_power, "output_noise_power": noise_power,
        "expected_mse": diagonal_mismatch + ici_power + isi_power + noise_power,
        "noise_enhancement": float(noise_power / variance),
        "gram_offdiag": {"G": gram_offdiag(G), "HG": gram_offdiag(H @ G),
                         "AHG": gram_offdiag(left_true @ G), "BAHG": ici_power + isi_power},
        "confusion_matrix_rows_truth": mixing.tolist(),
        "best_estimate_scalar": [float(scalar.real), float(scalar.imag)],
        "best_estimate_scalar_relative_error": float(
            np.linalg.norm(left_true - scalar * left_est) / np.linalg.norm(left_true)),
    }


def candidates(left, matrices, allowed, covariance, supports, words):
    evaluated = {}
    for index in allowed:
        design_channel = left @ matrices[index]
        equalizer = fit_lmmse(design_channel, covariance, supports)
        ser = conditioned_ser(equalizer @ design_channel,
                              equalizer @ covariance @ equalizer.conj().T, words)
        evaluated[index] = (ser, equalizer)
    return evaluated


def archive(path, metadata, context, H, G, A, B, left_est, x, n, variance, actual, time_start):
    raw = x @ (H @ G).T + n
    used = (raw @ A.T) @ B.T
    tolerance = (1e-11, 1e-11)
    if not np.allclose(used, actual, rtol=tolerance[0], atol=tolerance[1]):
        raise AssertionError(f"Original time-domain chain disagrees with archival factorization for {path.stem}")
    summary = hard_metrics(actual, x)
    case_metadata = {"case_id": path.stem, **context, **metadata, "original_metrics": summary,
                     "array_domains": {"H_true": "aligned raw receive samples by transmit payload samples",
                                       "left_est": "pilot-estimated effective left operator AH",
                                       "x": "QPSK words by OFDM grid symbols",
                                       "n": "words by raw aligned receive samples",
                                       "y": "noisy raw aligned receive samples",
                                       "x_hat": "words by recovered symbols",
                                       "Cn": "variance per proper complex raw receive sample",
                                       "time_index": "raw aligned receive sample indices within trajectory"}}
    signature = write_case(path, case_metadata, H_true=H, left_est=left_est, G=G, A=A, B=B,
                           Cn=np.asarray(variance), x=x, n=n, y=raw, x_hat=actual,
                           K_eff=B @ A @ H @ G, symbol_index=context["symbol_index"],
                           frequency_index=context["frequency_index"],
                           time_index=np.arange(time_start, time_start + len(H)))
    return {"file": str(path), "sha256": signature, "metrics": summary}


def legacy(upstream, config, protocol, out, cache, structure, matrices, allowed, audits, supports, context):
    """Replay original case generation and candidate choice, independently factorizing its actual matrices."""
    dims = config["grid"]
    rate = dims["sample_rate_hz"]
    _, waits = waiting_times(config, rate)
    historical = json.loads(Path("results/ntn_v2/aging.json").read_text())["cases"]
    stored = {(row["scenario"], row["seed"], row["schedule"]): row for row in historical}
    rows = []
    for kind_index, kind in enumerate(("CH5", "CH6")):
        for base in config["independent_seeds"]:
            seed = base + 1000 * kind_index
            x = qpsk(seed + 1000, config["payload_words"], matrices[0].shape[1])
            design = qpsk(seed + 2000, config["design_words"], matrices[0].shape[1])
            prefix_channels = []
            for label, wait in waits.items():
                guard = config["minimum_guard_samples"] + wait
                count = 256 + len(matrices[0]) + 2 * guard
                channel = trajectory(upstream, cache, kind, seed, count, rate)
                prefix_channels.append(channel)
                obs = observe_frame(upstream, structure, kind, seed, blocks=dims["blocks"],
                                    sample_rate_hz=rate, snr_db=config["snr_db"], guard_samples=guard,
                                    channel=channel)
                start = obs.metadata["payload_start_sample"]
                A = obs.analysis
                H = obs._frame.link.channel_matrix()
                explicit = signed_matrix(channel.taps, channel.first_lag, len(H), start)
                if not np.array_equal(H, explicit):
                    raise AssertionError("Signed-lag reference changed historical payload operator")
                variance, covariance = case_noise(matrices[0], A, config["snr_db"])
                n = proper_noise(seed + 3000, len(x), len(H), variance)
                check = obs.direct_receive(matrices[0] @ x[0], n[0])
                if not np.allclose(check, A @ (H @ matrices[0] @ x[0] + n[0]), atol=1e-11, rtol=1e-11):
                    raise AssertionError("Direct full-frame propagation disagrees with payload matrix")
                noise = n @ A.T
                lefts = {"oracle": obs.left_true, "aged_estimate": obs.left_est}
                fits = {name: candidates(left, matrices, allowed, covariance, supports, design)
                        for name, left in lefts.items()}
                records = {}
                for source, options in fits.items():
                    for policy, index in (("fixed_cp", 0), ("selected_window", min(options, key=lambda j: options[j][0]))):
                        _, B = options[index]
                        G = matrices[index]
                        actual = (x @ (obs.left_true @ G).T + noise) @ B.T
                        method = f"{source}_{policy}"
                        cid = f"legacy_{kind}_{seed}_{label}_{method}"
                        expected = stored[kind, seed, label]["results"][method]
                        result = hard_metrics(actual, x)
                        if (index != expected["window_index"] or any(
                            abs(result[key] - expected[key]) > protocol["tolerances"]["stored_ser"]
                            for key in ("ser", "ber", "mse")
                        )):
                            raise AssertionError(f"Stored V2 metrics did not reproduce for {cid}: {result}")
                        acquired = obs.metadata["pilot_reference_sample"] if source == "aged_estimate" else start
                        artifacts = archive(out / "cases" / f"{cid}.npz", {
                            "seeds": {"physical": seed, "pilots": [seed, 219], "data": seed + 1000,
                                      "noise": seed + 3000, "design": seed + 2000},
                            "csi": {"tx_rx_acquisition_sample": acquired, "use_sample": start,
                                    "policy": source, "orbit": "V2 historical schedule, pilot-only estimate when aged"},
                            "resources": {"window_index": index, **audits[index],
                                          "rx_lookahead_blocks": dims["blocks"] - 1,
                                          "minimum_guard_samples": guard},
                            "channel": obs.metadata,
                        }, context, H, G, A, B, obs.left_est, x, n, variance, actual, start)
                        if source == "aged_estimate":
                            analysis = interventions(x, n, H, G, A, B, variance,
                                                     np.asarray(context["symbol_index"]), obs.left_est)
                            fresh_options = fits["oracle"]
                            fresh_idx = min(fresh_options, key=lambda j: fresh_options[j][0]) if policy == "selected_window" else 0
                            B_fresh = fresh_options[fresh_idx][1]
                            B_same = fresh_options[index][1]
                            analysis["controls"]["A8_fresh_joint_oracle"] = hard_metrics(
                                (x @ (obs.left_true @ matrices[fresh_idx]).T + noise) @ B_fresh.T, x)
                            analysis["controls"]["A9_same_tx_fresh_rx_oracle"] = hard_metrics(
                                (x @ (obs.left_true @ G).T + noise) @ B_same.T, x)
                        else:
                            analysis = interventions(x, n, H, G, A, B, variance,
                                                     np.asarray(context["symbol_index"]), obs.left_est)
                        records[method] = {**artifacts, "window_index": index, "diagnostic": analysis}
                rows.append({"kind": kind, "seed": seed, "schedule": label, "payload_start_sample": start,
                             "waiting_samples": wait, "records": records})
            smallest = prefix_channels[0]
            prefix_n = len(smallest.taps)
            comparisons = {}
            for label, other in zip(tuple(waits)[1:], prefix_channels[1:]):
                delta = np.linalg.norm(other.taps[:prefix_n] - smallest.taps)
                relative = float(delta / np.linalg.norm(smallest.taps))
                comparisons[label] = {"relative_frobenius": relative,
                                      "consistent": relative <= protocol["tolerances"]["matrix"]}
            for row in rows[-len(waits):]:
                row["generated_length_prefix_check"] = comparisons
            print(f"V2 replay {kind} {seed}", flush=True)
    return rows


def pilot_observation(upstream, channel, rate, start, payload_length, rx, pilot_rng, power):
    """Same pilot support at all ages, independently viewed on the common nominal-CFO axis."""
    from waveform_design.channel import probe_waveform

    period = 64
    pilot = np.tile(probe_waveform()[:period] * np.sqrt(power), 4)
    length = len(pilot)
    times = start + np.arange(length)
    pilot_h = signed_matrix(channel.taps, channel.first_lag, length, start)
    received = (pilot_h @ pilot + pilot_rng) * np.exp(
        -2j * np.pi * channel.parameters["nominal_doppler_hz"] * times / rate)
    lags = np.arange(-6, 21)
    rows = np.arange(lags[-1], length + lags[0])
    design = pilot[rows[:, None] - lags]
    weights, _, _, _ = np.linalg.lstsq(design, received[rows], rcond=None)
    residual = received[rows] - design @ weights
    variance_fit = float(np.vdot(residual, residual).real / (len(rows) - len(lags)))

    sample_grid = np.arange(payload_length)
    responses = []
    for lag in lags:
        source = sample_grid - lag
        valid = (source >= 0) & (source < payload_length)
        response = np.zeros_like(rx)
        response[:, source[valid]] = rx[:, valid]
        responses.append(response)
    responses = np.asarray(responses)

    def signed_left(taps):
        return np.einsum("a,aij->ij", taps, responses)

    cov = variance_fit * np.linalg.inv(design.conj().T @ design)

    early, late = np.array_split(np.arange(len(rows)), 2)
    estimates = [np.linalg.lstsq(design[section], received[rows[section]], rcond=None)[0]
                 for section in (early, late)]
    centers = [float(np.mean(times[rows[section]])) for section in (early, late)]
    phase_rate = float(np.angle(np.vdot(*estimates)) / (centers[1] - centers[0]))
    return {"left_static": signed_left(weights),
            "left_recent": signed_left(estimates[-1]), "tap_error_cov": cov,
            "tap_responses": responses,
            "pilot_variance": variance_fit,
            "pilot_start_sample": int(start), "pilot_end_sample": int(times[-1]),
            "pilot_reference_sample": float(np.mean(times[rows])),
            "latest_fit_reference_sample": centers[-1], "phase_rate_rad_per_sample": phase_rate}


def observation_uncertainty(pilot, G):
    """Effective design covariance from the fitted static LS tap uncertainty."""
    response = pilot["tap_responses"] @ G
    lower = np.linalg.cholesky(pilot["tap_error_cov"])
    transformed = np.einsum("aq,aij->qij", lower, response)
    return np.einsum("qij,qkj->ik", transformed, transformed.conj())


def coherence(channel, rate):
    """Finite-trajectory estimate of 1/e tap autocorrelation crossing after nominal derotation."""
    taps = channel.taps
    times = channel.first_lag + np.arange(len(taps))
    phase = np.exp(-2j * np.pi * channel.parameters["nominal_doppler_hz"] * times / rate)
    taps = taps * phase[:, None]
    covariance = sum(correlate(tap, tap, mode="full", method="fft")[len(tap) - 1:]
                     for tap in taps.T)
    maximum = len(covariance) // 2
    adjusted = np.abs(covariance[:maximum]) / (len(taps) - np.arange(maximum))
    threshold_crossings = np.flatnonzero(adjusted < adjusted[0] / np.e)
    return int(threshold_crossings[0]) if threshold_crossings.size else None


def interval(values, protocol, seed_offset=0):
    values = np.asarray(values, dtype=float)
    resampling = np.random.default_rng(protocol["bootstrap_seed"] + seed_offset).integers(
        0, len(values), (protocol["bootstrap_draws"], len(values)))
    return {"n_physical_channels": len(values), "mean": float(values.mean()),
            "ci95": np.quantile(values[resampling].mean(axis=1), [.025, .975]).tolist(),
            "by_seed": values.tolist()}


def fixed(upstream, config, protocol, out, cache, structure, matrices, allowed, audits, supports, context, development_rows):
    dims = config["grid"]
    rate = dims["sample_rate_hz"]
    length = len(matrices[0])
    guard = config["minimum_guard_samples"]
    distance, waits = waiting_times(config, rate)
    short_wait = waits["one_way_reference"]
    fixed_waits = {**waits, "quarter_one_way": round(short_wait / 4), "half_one_way": round(short_wait / 2),
                   "three_quarter_one_way": round(3 * short_wait / 4)}
    payload_start = 256 + guard + max(waits.values())
    count = payload_start + length + guard
    rx = np.kron(np.eye(dims["blocks"]), upstream.receiver_matrix(structure, upstream.Pulse()))
    times = payload_start + np.arange(length)
    records = []
    for kind_idx, kind in enumerate(("CH5", "CH6")):
        # Fit a single statistical window on a disjoint historical development sample.
        development_kind = [row for row in development_rows
                            if row["kind"] == kind and row["schedule"] == "adjacent_payload"]
        chosen = [row["records"]["oracle_selected_window"]["window_index"] for row in development_kind]
        statistical_window = min(allowed, key=lambda idx: (-chosen.count(idx), idx))
        for base in protocol["fixed_native_seeds"]:
            seed = base + 1000 * kind_idx
            channel = trajectory(upstream, cache, kind, seed, count, rate)
            H = signed_matrix(channel.taps, channel.first_lag, length, payload_start)
            A = rx * np.exp(-2j * np.pi * channel.parameters["nominal_doppler_hz"] * times / rate)
            variance, covariance = case_noise(matrices[0], A, config["snr_db"])
            left_true = A @ H
            coh = coherence(channel, rate)
            dimensions = matrices[0].shape[1]
            x = qpsk(seed + 1000, config["payload_words"], dimensions)
            design = qpsk(seed + 2000, config["design_words"], dimensions)
            n = proper_noise(seed + 3000, len(x), length, variance)
            pilot_rng = proper_noise(seed + 4000, 1, 256, len(structure.active) / structure.length
                                     * 10 ** (-config["snr_db"] / 10))[0]
            pilots = {name: pilot_observation(upstream, channel, rate, max(waits.values()) - wait,
                                             length, rx, pilot_rng,
                                             len(structure.active) / structure.length)
                      for name, wait in fixed_waits.items()}
            fresh = pilots["adjacent_payload"]
            oracle_fits = candidates(left_true, matrices, allowed, covariance, supports, design)
            oracle_index = min(oracle_fits, key=lambda j: oracle_fits[j][0])
            invariant = {"H_true_sha256": digest(H), "A_sha256": digest(A),
                         "x_sha256": digest(x), "n_sha256": digest(n), "pilot_noise_sha256": digest(pilot_rng)}
            for name, wait in fixed_waits.items():
                old = pilots[name]
                old_fits = candidates(old["left_static"], matrices, allowed, covariance, supports, design)
                old_index = min(old_fits, key=lambda j: old_fits[j][0])
                # A two-snapshot prediction, with pilot noise included and no payload oracle.
                dt = payload_start + len(H) / 2 - old["latest_fit_reference_sample"]
                predicted = old["left_recent"] * np.exp(1j * old["phase_rate_rad_per_sample"] * dt)
                rx_modes = {"oracle": (left_true, "current_perfect", payload_start),
                            "fresh_static": (fresh["left_static"], "fresh_pilot", fresh["pilot_end_sample"]),
                            "stale_static": (old["left_static"], "old_pilot", old["pilot_end_sample"]),
                            "stale_phase_prediction": (predicted, "old_pilot_prediction", old["pilot_end_sample"]),
                            "fresh_robust_ls": (fresh["left_static"], "fresh_pilot", fresh["pilot_end_sample"]),
                            "stale_robust_ls": (old["left_static"], "old_pilot", old["pilot_end_sample"])}
                tx_modes = {"fixed_cp": (0, "CP_without_csi", None),
                            "oracle": (oracle_index, "current_perfect", payload_start),
                            "stale": (old_index, "old_pilot_feedback", old["pilot_end_sample"]),
                            "statistical": (statistical_window, "development_mode", None)}
                policy_rows = {}
                for tx_name, rx_name in itertools.product(tx_modes, rx_modes):
                    index, source_tx, acquisition_tx = tx_modes[tx_name]
                    left_rx, source_rx, acquisition_rx = rx_modes[rx_name]
                    G = matrices[index]
                    uncertainty = None
                    if rx_name.endswith("_robust_ls"):
                        uncertainty = observation_uncertainty(fresh if rx_name.startswith("fresh") else old, G)
                    B = fit_lmmse(left_rx @ G, covariance, supports, model_error_cov=uncertainty)
                    raw = x @ (H @ G).T + n
                    actual = (raw @ A.T) @ B.T
                    cid = f"fixed_{kind}_{seed}_{name}_{tx_name}_{rx_name}"
                    metrics = hard_metrics(actual, x)
                    # Export all cases for four prespecified development-independent draws per kind.
                    primary_schedule = name in waits
                    prespecified = base in protocol["fixed_native_seeds"][:4] and primary_schedule
                    abnormal = (tx_name == "fixed_cp" and primary_schedule and rx_name == "stale_static"
                                and metrics["ser"] > .75)
                    if prespecified or abnormal:
                        acq_delay = wait >= waits["serialized_round_trip_feedback"]
                        case = archive(out / "cases" / f"{cid}.npz", {
                            "seeds": {"physical": seed, "data": seed + 1000, "design": seed + 2000,
                                      "raw_noise": seed + 3000, "pilot_noise": seed + 4000},
                            "csi": {"tx_source": source_tx, "tx_requires_noncausal_control":
                                    tx_name == "oracle" or (tx_name == "stale" and not acq_delay),
                                    "tx_acquisition_sample": acquisition_tx, "rx_source": source_rx,
                                    "rx_acquisition_sample": acquisition_rx, "use_sample": payload_start},
                            "resources": {"window_index": index, **audits[index],
                                          "rx_lookahead_blocks": dims["blocks"] - 1,
                                          "shared_pilot_samples": 256 if name == "adjacent_payload" else 512,
                                          "tx_feedback_samples_after_minimum_guard":
                                              waits["serialized_round_trip_feedback"]},
                            "channel": {"kind": kind, "source": channel.source, "sample_rate_hz": rate},
                        }, context, H, G, A, B, left_rx if rx_name != "oracle" else fresh["left_static"],
                            x, n, variance, actual, payload_start)
                    else:
                        case = None
                    K = B @ left_true @ G
                    diagonal = np.diag(K.diagonal())
                    indices = np.asarray(context["symbol_index"])
                    same_block = indices[:, None] == indices[None, :]
                    ici = np.where(same_block, K - diagonal, 0)
                    isi = np.where(same_block, 0, K)
                    mse_decomposition = {
                        "diagonal": float(np.mean(np.abs(K.diagonal() - 1) ** 2)),
                        "ici": float(np.vdot(ici, ici).real / len(K)),
                        "isi": float(np.vdot(isi, isi).real / len(K)),
                        "noise": float(np.trace(B @ covariance @ B.conj().T).real / len(K)),
                    }
                    mse_decomposition["sum"] = sum(mse_decomposition.values())
                    policy_rows[f"{tx_name}__{rx_name}"] = {
                        "metrics": metrics, "window_index": index,
                        "tx_acquisition_sample": acquisition_tx, "rx_acquisition_sample": acquisition_rx,
                        "tx_causal": tx_name in ("fixed_cp", "statistical")
                        or (tx_name == "stale" and wait >= waits["serialized_round_trip_feedback"]),
                        "artifact": case,
                        "mse_decomposition": mse_decomposition,
                        "diag_phase": phase_statistics(K.diagonal()),
                        "ser_exceeds_uniform_guess_reference": metrics["ser"] > .75,
                    }
                age = payload_start - old["pilot_end_sample"]
                records.append({"kind": kind, "seed": seed, "pilot_schedule": name, "waiting_samples": wait,
                                "slant_range_m": distance, "sample_rate_hz": rate,
                                "coherence_time_samples_1e": coh,
                                "pilot_start_sample": old["pilot_start_sample"],
                                "pilot_end_sample": old["pilot_end_sample"],
                                "pilot_reference_sample": old["pilot_reference_sample"],
                                "reference_to_payload_samples": payload_start - old["pilot_reference_sample"],
                                "csi_age_samples_after_pilot_end": age,
                                "normalized_rx_age": age / coh if coh else None,
                                "payload_start_sample": payload_start, "invariant_hashes": invariant,
                                "pilot_fit_variance": old["pilot_variance"], "results": policy_rows})
            print(f"Fixed-payload {kind} {seed}", flush=True)
    return records


def summaries(old, new, protocol):
    report = {"legacy": {}, "fixed": {}}
    for kind_index, kind in enumerate(("CH5", "CH6")):
        report["legacy"][kind] = {}
        report["fixed"][kind] = {}
        for label in ("adjacent_payload", "one_way_reference", "serialized_round_trip_feedback",
                      "quarter_one_way", "half_one_way", "three_quarter_one_way"):
            selected = [r for r in old if r["kind"] == kind and r["schedule"] == label]
            controls = [r["records"]["aged_estimate_selected_window"]["diagnostic"]["controls"] for r in selected]
            if controls:
                report["legacy"][kind][label] = {
                    key: float(np.mean([record[key]["ser"] for record in controls])) for key in controls[0]
                }
            relevant = [r["results"] for r in new if r["kind"] == kind and r["pilot_schedule"] == label]
            if not relevant:
                continue
            score = lambda row, tx, rx: row[f"{tx}__{rx}"]["metrics"]["ser"]

            def measures(row):
                cp_fresh = score(row, "fixed_cp", "fresh_static")
                cp_old = score(row, "fixed_cp", "stale_static")
                tx_fresh = score(row, "stale", "fresh_static")
                tx_old = score(row, "stale", "stale_static")
                oracle_tx_fresh = score(row, "oracle", "fresh_static")
                return {"stale_rx_vs_fresh_fixed_cp": cp_old - cp_fresh,
                        "stale_tx_vs_oracle_at_fresh_rx": tx_fresh - oracle_tx_fresh,
                        "stale_tx_vs_fixed_cp_at_fresh_rx": tx_fresh - cp_fresh,
                        "stale_tx_rx_interaction": (tx_old - tx_fresh) - (cp_old - cp_fresh),
                        "rx_phase_prediction_recovery": cp_old - score(row, "fixed_cp", "stale_phase_prediction"),
                        "fresh_rx_vs_current_oracle_fixed_cp": cp_fresh - score(row, "fixed_cp", "oracle"),
                        "rx_robust_static_gain": cp_old - score(row, "fixed_cp", "stale_robust_ls"),
                        "fresh_robust_static_gain": cp_fresh - score(row, "fixed_cp", "fresh_robust_ls")}
            results = [measures(row) for row in relevant]
            report["fixed"][kind][label] = {key: interval([row[key] for row in results], protocol, kind_index)
                                            for key in results[0]}
    return report


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/ntn_v3/aging"))
    parser.add_argument("--legacy-only", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    upstream = load_upstream()
    config_path = Path("configs/ntn_v2/aging.json")
    protocol_path = Path("research/aging_protocol.json")
    resources_path = Path("configs/ntn_v2/cd_search.json")
    config = json.loads(config_path.read_text())
    protocol = json.loads(protocol_path.read_text())
    resources = json.loads(resources_path.read_text())["resources"]
    dims = config["grid"]
    structure, g0 = grid(upstream, dims)
    matrices = [build_candidate("T1", g0, structure, dims["blocks"], {"coefficients": values})
                for values in config["windows"]]
    gate = ResourceGate(g0, structure, dims["blocks"], resources)
    audits = [{split: gate.check(g, split) for split in ("calibration", "validation")} for g in matrices]
    allowed = [i for i, checks in enumerate(audits) if all(record["passed"] for record in checks.values())]
    if 0 not in allowed:
        raise RuntimeError("CP did not satisfy the resource constraints")
    supports = receiver_support(dims["blocks"], structure.active, config["receiver"])
    command = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run python -B -m ntn_v3.aging"
    command += f" --out {out}"
    if args.legacy_only:
        command += " --legacy-only"
    context = {"generation_command": command,
               "code_version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "source_sha256": {str(path): sha256(path.read_bytes()).hexdigest()
                                 for path in (Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__),
                                               Path("ntn_v3/aging_native.py"), Path("audit/evidence.py"))},
               "config_sha256": sha256(config_path.read_bytes() + protocol_path.read_bytes() +
                                       resources_path.read_bytes()).hexdigest(),
               "symbol_index": np.repeat(np.arange(dims["blocks"]), len(structure.active)).tolist(),
               "frequency_index": np.tile(structure.active, dims["blocks"]).tolist()}
    old = legacy(upstream, config, protocol, out, cache, structure, matrices, allowed, audits, supports, context)
    write_json(out / "legacy.json", {"metadata": context, "rows": old})
    new = []
    if not args.legacy_only:
        new = fixed(upstream, config, protocol, out, cache, structure, matrices, allowed,
                    audits, supports, context, old)
        write_json(out / "fixed.json", {"metadata": context, "rows": new})
    write_json(out / "summary.json", {"metadata": context, **summaries(old, new, protocol)})


if __name__ == "__main__":
    main()

