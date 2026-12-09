"""Confirm causal two-window TX and empirical conditional LMMSE with held-out native channels."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import argparse
import json
from pathlib import Path
import subprocess
from time import process_time_ns

import numpy as np
from scipy.linalg import solve

from audit.counterfactuals import diagnose
from audit.evidence import write_case
from audit.independent_reference import load_case, verify_case
from ntn.link import load_upstream
from ntn_v2.metrics import ResourceGate, conditioned_ser, hard_metrics, proper_noise, qpsk
from ntn_v2.run_aging import waiting_times
from ntn_v2.run_search import case_noise, grid
from ntn_v2.transmitters import build_candidate
from .aging import digest, pilot_observation, signed_matrix, write_json
from .aging_native import trajectory

PROTOCOL = Path("research/aging_extension_protocol.json")
CONFIG = Path("configs/ntn_v2/aging.json")
RESOURCES = Path("configs/ntn_v2/cd_search.json")
DEFAULT_OUT = Path("results/ntn_v3/aging_extension")
FRESH = "adjacent_payload"
TIMELY = "serialized_round_trip_feedback"


@dataclass(frozen=True)
class Pilot:
    static: np.ndarray
    phase: np.ndarray
    features: np.ndarray
    start: int
    end_exclusive: int


@dataclass(frozen=True)
class FixedFrame:
    kind: str
    seed: int
    start: int
    H: np.ndarray
    A: np.ndarray
    time_variance: float
    analysis_cov: np.ndarray
    pilots: dict
    x: np.ndarray
    n: np.ndarray
    design_words: np.ndarray
    source: dict

    @property
    def left_true(self):
        return self.A @ self.H


@dataclass(frozen=True)
class Conditional:
    mean: np.ndarray
    covariance: np.ndarray
    weights: np.ndarray
    residuals: np.ndarray
    alpha: complex


def window_gate(upstream, config):
    dims = config["grid"]
    structure, cp = grid(upstream, dims)
    resources = json.loads(RESOURCES.read_bytes())["resources"]
    gate = ResourceGate(cp, structure, dims["blocks"], resources)
    passed = {}
    for index, coefficient in enumerate(config["windows"]):
        G = build_candidate("T1", cp, structure, dims["blocks"], {"coefficients": coefficient})
        reports = {key: gate.check(G, key) for key in ("calibration", "validation")}
        if all(record["passed"] for record in reports.values()):
            passed[index] = (G, reports)
    if 0 not in passed or len(passed) < 2:
        raise RuntimeError("The prespecified CP and window must pass both resource gates")
    return structure, passed


def frames(upstream, cache, protocol, config, structure, windows, kind, split, workers):
    """Create one full continuous trajectory per independent split seed."""
    dims = config["grid"]
    rate = dims["sample_rate_hz"]
    _, waits = waiting_times(config, rate)
    guard = config["minimum_guard_samples"]
    cp = windows[0][0]
    length, symbols = cp.shape
    start = 256 + guard + waits[TIMELY]
    count = start + length + guard
    rx = np.kron(np.eye(dims["blocks"]), upstream.receiver_matrix(structure, upstream.Pulse()))
    time_power = len(structure.active) / structure.length
    snr = protocol["snr_db"]
    pilot_variance = time_power * 10 ** (-snr / 10)
    seeds = [base + protocol["scenario_seed_offset"][kind] for base in protocol[f"{split}_seeds"]]
    times = start + np.arange(length)

    def open_channel(seed):
        channel = trajectory(upstream, cache, kind, seed, count, rate)
        H = signed_matrix(channel.taps, channel.first_lag, length, start)
        A = rx * np.exp(-2j * np.pi * channel.parameters["nominal_doppler_hz"] * times / rate)
        variance, covariance = case_noise(cp, A, snr)
        seed_value = lambda stream: np.random.SeedSequence([seed, stream])
        received_pilots = {}
        for label, wait in waits.items():
            first = waits[TIMELY] - wait
            stream = np.random.SeedSequence([seed, 1, first])
            pilot_noise = proper_noise(stream, 1, 256, pilot_variance)[0]
            estimate = pilot_observation(upstream, channel, rate, first, length, rx, pilot_noise, time_power)
            static = estimate["left_static"]
            recent = estimate["left_recent"]
            alignment = abs(np.vdot(static, recent)) / max(
                np.linalg.norm(static) * np.linalg.norm(recent), np.finfo(float).tiny)
            forecast_time = start + (length - 1) / 2
            dt = forecast_time - estimate["latest_fit_reference_sample"]
            phase = recent * np.exp(1j * estimate["phase_rate_rad_per_sample"] * dt)
            received_pilots[label] = Pilot(
                static, phase,
                np.array([np.log(estimate["pilot_variance"] / pilot_variance), min(float(alignment), 1.0)]),
                first, first + 256,
            )
        return FixedFrame(
            kind, seed, start, H, A, variance, covariance, received_pilots,
            qpsk(seed_value(2), protocol["payload_words"], symbols),
            proper_noise(seed_value(3), protocol["payload_words"], length, variance),
            qpsk(seed_value(4), protocol["design_words"], symbols), channel.source,
        )

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(open_channel, seeds))


def stack(rows, age, G, model):
    priors = np.array([getattr(frame.pilots[age], model) @ G for frame in rows])
    truth = np.array([frame.left_true @ G for frame in rows])
    features = np.array([frame.pilots[age].features for frame in rows])
    return priors, truth, features


def moments(training, pil, G, model, controls, local=True):
    """Fit the conditional transition at query time from the already frozen training stack."""
    estimates, truth, features = training
    size = len(features)
    weights = np.full(size, 1 / size)
    if local:
        scale = np.maximum(np.std(features, axis=0), controls["minimum_feature_scale"])
        distance_sq = np.sum(((features - pil.features) / scale) ** 2, axis=1)
        log_kernel = -distance_sq / (2 * controls["feature_bandwidth"] ** 2)
        mass = np.exp(log_kernel - log_kernel.max())
        floor = controls["weight_floor_fraction"]
        weights = (1 - floor) * mass / mass.sum() + floor * weights
    cross = np.einsum("kij,kij->k", estimates.conj(), truth)
    power = np.einsum("kij,kij->k", estimates.conj(), estimates).real
    alpha = (weights @ cross) / (weights @ power)
    mean = alpha * (getattr(pil, model) @ G)
    residuals = truth - alpha * estimates
    covariance = np.einsum("k,kij,klj->il", weights, residuals, residuals.conj())
    return Conditional(mean, covariance, weights, residuals, alpha)


def receiver(mean, uncertainty, observation_cov):
    """Solve the conditional LMMSE normal equations for whole-frame buffering."""
    c = mean @ mean.conj().T + observation_cov
    if uncertainty is not None:
        c += uncertainty
    return np.linalg.solve(c, mean).conj().T


def mixed_ser(candidate, B, observed_noise, design):
    """Analytic QPSK scoring under the finite conditional residual prior."""
    result = 0.0
    noise_out = B @ observed_noise @ B.conj().T
    for state, weight in zip(candidate.residuals, candidate.weights):
        for rotation in (1, 1j, -1, -1j):
            result += weight / 4 * conditioned_ser(
                B @ (candidate.mean + rotation * state), noise_out, design)
    return result


def ser_result(frame, G, B):
    y = frame.x @ (frame.H @ G).T + frame.n
    x_hat = y @ (B @ frame.A).T
    return hard_metrics(x_hat, frame.x), y, x_hat


def leave_one_out(frames_dev, windows, protocol):
    """Select a fixed TX by average held-out development SER with the same receiver."""
    scores = {}
    for index, (G, _) in windows.items():
        full = stack(frames_dev, FRESH, G, "static")
        window_scores = []
        for withheld, frame in enumerate(frames_dev):
            eligible = np.arange(len(frames_dev)) != withheld
            fold = tuple(array[eligible] for array in full)
            prior = moments(fold, frame.pilots[FRESH], G, "static", protocol["estimator"])
            B = receiver(prior.mean, prior.covariance, frame.analysis_cov)
            window_scores.append(ser_result(frame, G, B)[0]["ser"])
        scores[index] = {"mean_ser": float(np.mean(window_scores)), "scores_by_development_seed": window_scores}
    winner = min(scores, key=lambda index: (scores[index]["mean_ser"], index))
    return winner, scores


def priors_for(frames_dev, kind, windows, age_labels):
    return {(kind, index, age, model): stack(frames_dev, age, G, model)
            for index, (G, _) in windows.items()
            for age in age_labels for model in ("static", "phase")}


def development_artifact(out, priors, development_scores, development_seeds):
    arrays = {"__".join(map(str, key)) + suffix: array
              for key, triplet in priors.items()
              for suffix, array in zip(("__observed", "__truth", "__features"), triplet)}
    path = out / "conditional_development.npz"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    signature = sha256(path.read_bytes()).hexdigest()
    write_json(out / "development.json", {"artifact": path.name, "sha256": signature,
                                          "sources": development_seeds, "waveform_selection": development_scores})
    return signature


def timeline(frame, waits, config):
    oldest = frame.pilots[TIMELY]
    one_way = waits["one_way_reference"]
    # Ceiling in the registered combined budget already includes feedback
    # serialization and processing. Keep the conservative integer one-way
    # windows for the individual event audit.
    rate = config["grid"]["sample_rate_hz"]
    processing_samples = int(np.ceil(rate * config["processing_allowance_us"] * 1e-6))
    serialized_feedback_samples = int(np.ceil(rate * config["feedback_bits"] / config["feedback_rate_bps"]))
    if config["feedback_bits"] != 1:
        raise AssertionError("The registered two-option experiment sends exactly a single window index bit")
    # Compute the bit at the pilot-observing receiver, not at the transmitter.
    # Applying independent ceiling at each event can add a sample relative to
    # the combined wait used in the historical configuration.
    pilot_receipt = oldest.end_exclusive + one_way
    bit_ready = pilot_receipt + processing_samples
    earliest_tx = bit_ready + serialized_feedback_samples + one_way
    if earliest_tx > frame.start:
        raise AssertionError("Feedback-selected TX would access unavailable CSI")
    fresh = frame.pilots[FRESH]
    return {
        "frame_axis": "emission-clock samples relative to old downlink pilot start",
        "tx_pilot_end_exclusive": oldest.end_exclusive,
        "rx_pilot_complete_on_emission_clock": pilot_receipt,
        "selector": "RX computes and serializes one waveform-index bit; TX never receives a tap estimate",
        "feedback_bits": config["feedback_bits"],
        "rx_processing_budget_samples": processing_samples,
        "rx_waveform_index_ready_at_sample": bit_ready,
        "feedback_serialization_samples": serialized_feedback_samples,
        "feedback_index_available_at_tx": earliest_tx,
        "old_pilot_end_to_feedback_completion_samples": earliest_tx - oldest.end_exclusive,
        "tx_waveform_frozen_by_sample": frame.start,
        "feedback_margin_samples": frame.start - earliest_tx,
        "maximum_selector_budget_microseconds_including_margin":
            1e6 * (processing_samples + frame.start - earliest_tx) / rate,
        "rx_fresh_pilot_end_on_emission_clock": fresh.end_exclusive + one_way,
        "payload_arrival_at_rx_on_emission_clock": frame.start + one_way,
        "same_frame_pilot_processing_margin_samples": frame.start - fresh.end_exclusive,
        "fresh_rx_margin_until_full_payload_buffer_microseconds":
            1e6 * (frame.start - fresh.end_exclusive + len(frame.H)) / rate,
        "rx_model_buffered_lookahead_ofdm_blocks": 3,
    }


def measured_case(out, context, frame, age, index, G, resource, mode, B, prior, used_pil, metrics, y, x_hat, timing,
                  tx_source="fixed_cp"):
    cid = f"{frame.kind}_{frame.seed}_{age}_{tx_source}_{mode}"
    path = out / "cases" / f"{cid}.npz"
    extra = {}
    if prior is not None:
        extra = {"conditional_mean_S": prior.mean, "conditional_residual_states": prior.residuals,
                 "conditional_weights": prior.weights, "conditional_error_cov": prior.covariance}
    x = frame.x
    checksum = write_case(
        path,
        {**context, "case_id": cid,
         "csi": {"timing": timing, "rx_mode": mode, "rx_acquisition_start": used_pil.start,
                 "rx_acquisition_end_exclusive": used_pil.end_exclusive, "use_sample": frame.start,
                 "tx_source": tx_source, "tx_age_if_feedback": TIMELY,
                 "shared_nominal_orbit_prior": "native fixed nominal CFO; no ephemeris uncertainty observed"},
         "channel_backend": frame.source,
         "resources": {"waveform_index": index, **resource, "payload_words": len(x),
                       "pilot_samples_per_probe": 256,
                       "charged_probes": 2 if tx_source == "adaptive_tx" else 1},
         "seeds": {"native": frame.seed, "rx_pilot": [frame.seed, 1, used_pil.start],
                   "tx_feedback_pilot": [frame.seed, 1, frame.pilots[TIMELY].start] if tx_source == "adaptive_tx" else None,
                   "words": [frame.seed, 2],
                   "noise": [frame.seed, 3], "design": [frame.seed, 4]}, "original_metrics": metrics,
         "array_domains": {"conditional_mean_S": "analyzed observation-by-symbol transfer, including G",
                           "conditional_residual_states": "independent development transfer residuals"}},
        H_true=frame.H, left_est=used_pil.phase if mode == "phase" or mode == "conditional_phase" else used_pil.static,
        G=G, A=frame.A, B=B, Cn=np.asarray(frame.time_variance), x=x, n=frame.n, y=y, x_hat=x_hat,
        K_eff=B @ frame.left_true @ G,
        symbol_index=np.asarray(context["symbol_index"]), frequency_index=np.asarray(context["frequency_index"]),
        time_index=frame.start + np.arange(len(frame.H)), **extra,
    )
    return {"file": str(path), "sha256": checksum}


def decomposition(frame, G, B, context):
    K = B @ frame.left_true @ G
    index = np.array(context["symbol_index"])
    same = index[:, None] == index[None, :]
    diagonal = K.diagonal()
    leakage = np.abs(K - np.diag(diagonal))**2
    expected = {"diagonal_bias": float(np.mean(np.abs(diagonal - 1) ** 2)),
                "ici": float(np.sum(leakage[same]) / len(K)),
                "isi": float(np.sum(leakage[~same]) / len(K)),
                "output_noise": float(np.trace(B @ frame.analysis_cov @ B.conj().T).real / len(K))}
    expected["mse"] = sum(expected.values())
    return expected


def policy_row(out, context, frame, age, index, mode, evaluation, G, resource, timing,
               save, tx_source="fixed_cp"):
    B, prior, measured = evaluation
    metrics, y, x_hat = measured
    path = measured_case(out, context, frame, age, index, G, resource, mode, B, prior,
                         frame.pilots[age], metrics, y, x_hat, timing, tx_source) if save else None
    result = {"metrics": metrics, "expected": decomposition(frame, G, B, context), "archive": path}
    if prior is not None:
        result["conditional_training_weight_effective_n"] = float(1 / np.sum(prior.weights**2))
        result["mean_scalar_real_imag"] = [float(prior.alpha.real), float(prior.alpha.imag)]
    return result


def score_mode(frame, G, pilot, mode, stack_selection, protocol):
    prior = None
    mean = pilot.phase @ G if mode == "phase" else pilot.static @ G
    if mode.startswith("conditional") or mode == "uniform_static":
        model = "phase" if mode == "conditional_phase" else "static"
        prior = moments(stack_selection[model], pilot, G, model, protocol["estimator"], local=mode != "uniform_static")
        mean = prior.mean
    B = receiver(mean, prior.covariance if prior is not None else None, frame.analysis_cov)
    return B, prior, ser_result(frame, G, B)


def confirmation(out, rows, windows, priors, protocol, config, context, fixed_index, waits, shortlist):
    all_output = []
    modes = ("static", "phase", "uniform_static", "conditional_static", "conditional_phase")
    for frame in rows:
        timing = timeline(frame, waits, config)
        per_age = {}
        cp, resource = windows[0]
        preset = frame.seed in shortlist
        for age, pilot in frame.pilots.items():
            knowledge = {model: priors[frame.kind, 0, age, model] for model in ("static", "phase")}
            estimates = {}
            cpu_cost = {}
            for mode in modes:
                began = process_time_ns()
                estimates[mode] = score_mode(frame, cp, pilot, mode, knowledge, protocol)
                cpu_cost[mode] = (process_time_ns() - began) / 1000
            plain = estimates["static"][2][0]
            robust = estimates["conditional_static"][2][0]
            anomaly = robust["mse"] < plain["mse"] and robust["ser"] > plain["ser"] + protocol["minimum_meaningful_ser_change"]
            per_age[age] = {"rx_pilot_start": pilot.start, "rx_pilot_end_exclusive": pilot.end_exclusive,
                            "rx_feature_values": pilot.features.tolist(), "outcomes": {},
                            "rx_solve_score_cpu_us": cpu_cost}
            for mode, outcome in estimates.items():
                archive = preset or (anomaly and mode in ("static", "conditional_static"))
                per_age[age]["outcomes"][mode] = policy_row(
                    out, context, frame, age, 0, mode, outcome, cp, resource, timing, archive)
            per_age[age]["conditional_empirical_mse_improves_but_ser_worsens"] = bool(anomaly)
        old = frame.pilots[TIMELY]
        design_losses = {}
        began = process_time_ns()
        for index, (G, _) in windows.items():
            prior = moments(priors[frame.kind, index, TIMELY, "static"], old, G, "static", protocol["estimator"])
            B = receiver(prior.mean, prior.covariance, frame.analysis_cov)
            design_losses[index] = mixed_ser(prior, B, frame.analysis_cov, frame.design_words)
        feedback_index = min(design_losses, key=lambda index: (design_losses[index], index))
        selector_cpu_us = (process_time_ns() - began) / 1000
        tx_output = {}
        for policy, index in {"fixed_cp": 0, "development_fixed_tx": fixed_index, "adaptive_tx": feedback_index}.items():
            G, resource = windows[index]
            knowledge = {model: priors[frame.kind, index, FRESH, model] for model in ("static", "phase")}
            evaluation = score_mode(frame, G, frame.pilots[FRESH], "conditional_static", knowledge, protocol)
            old_probe = policy == "adaptive_tx"
            pilot_samples = 512 if old_probe else 256
            frame_samples = (frame.start + len(frame.H) + config["minimum_guard_samples"]
                             - (old.start if old_probe else frame.pilots[FRESH].start))
            correctly_recovered_bits = 2 * len(frame.x[0]) * (1 - evaluation[2][0]["ber"])
            tx_output[policy] = {"waveform_index": index,
                                 "charged_pilot_samples": pilot_samples, "elapsed_tx_samples": frame_samples,
                                 "correct_bits_per_elapsed_tx_sample": correctly_recovered_bits / frame_samples,
                                 **policy_row(
                out, context, frame, FRESH, index, "conditional_static", evaluation, G, resource, timing,
                preset and policy != "fixed_cp", policy)}
        all_output.append({"kind": frame.kind, "seed": frame.seed,
                           "invariance": {"H": digest(frame.H), "A": digest(frame.A),
                                          "x": digest(frame.x), "n": digest(frame.n)},
                           "timing": timing, "rx_policies_by_age": per_age,
                           "tx_selector_cpu_us": selector_cpu_us,
                           "tx_design_conditional_expected_ser": design_losses, "tx_policies": tx_output})
    return all_output


def intervals(rows, protocol):
    result = {}
    for index, kind in enumerate(protocol["kinds"]):
        relevant = [row for row in rows if row["kind"] == kind]
        contrasts = {"primary_fresh_conditional_static_minus_static": [],
                     "roundtrip_conditional_static_minus_static": [],
                     "roundtrip_conditional_phase_minus_static": [],
                     "roundtrip_conditional_static_minus_fresh_conditional_static": [],
                     "fresh_conditional_static_minus_uniform_static": [],
                     "timely_adaptive_tx_minus_development_fixed_tx": [],
                     "development_fixed_tx_minus_cp": []}
        for row in relevant:
            age = row["rx_policies_by_age"]
            fresh = age[FRESH]["outcomes"]
            stale = age[TIMELY]["outcomes"]
            tx = row["tx_policies"]
            def diff(a, b):
                return a["metrics"]["ser"] - b["metrics"]["ser"]
            contrasts["primary_fresh_conditional_static_minus_static"].append(
                diff(fresh["conditional_static"], fresh["static"]))
            contrasts["roundtrip_conditional_static_minus_static"].append(
                diff(stale["conditional_static"], stale["static"]))
            contrasts["roundtrip_conditional_phase_minus_static"].append(
                diff(stale["conditional_phase"], stale["static"]))
            contrasts["roundtrip_conditional_static_minus_fresh_conditional_static"].append(
                diff(stale["conditional_static"], fresh["conditional_static"]))
            contrasts["fresh_conditional_static_minus_uniform_static"].append(
                diff(fresh["conditional_static"], fresh["uniform_static"]))
            contrasts["timely_adaptive_tx_minus_development_fixed_tx"].append(
                diff(tx["adaptive_tx"], tx["development_fixed_tx"]))
            contrasts["development_fixed_tx_minus_cp"].append(
                diff(tx["development_fixed_tx"], tx["fixed_cp"]))
        count = len(relevant)
        rng = np.random.default_rng(protocol["bootstrap_seed"] + index)
        resample = rng.integers(0, count, size=(protocol["bootstrap_draws"], count))
        result[kind] = {}
        for contrast, deltas in contrasts.items():
            samples = np.asarray(deltas)
            tail = .0125 if contrast.startswith("primary_") else .025
            result[kind][contrast] = {
                "mean_paired_ser_change": float(samples.mean()),
                "paired_ci": np.quantile(samples[resample].mean(axis=1), [tail, 1 - tail]).tolist(),
                "confidence_level": 1 - 2 * tail, "n_physical_seeds": count,
                "deltas_per_seed": {str(row["seed"]): val for row, val in zip(relevant, deltas)},
            }
    return result


def counterfactual_case(path):
    """Rebuild the mixture without using the producer's conditional moment calculations."""
    original = verify_case(path)
    arrays, meta = load_case(path)
    targets = arrays.get("conditional_mean_S")
    if targets is None:
        return {"file": str(path), "raw_chain": original["verified"]}
    residuals = arrays["conditional_residual_states"]
    probs = arrays["conditional_weights"]
    if (np.any(probs < 0) or not np.isclose(probs.sum(), 1)):
        raise AssertionError(f"Invalid model mass in {path}")
    weighted_mean = np.zeros_like(targets)
    yy = np.zeros_like(arrays["conditional_error_cov"])
    for residual, prob in zip(residuals, probs):
        for phase in (1, 1j, -1, -1j):
            state = targets + phase * residual
            weighted_mean += prob * state / 4
            yy += prob * state @ state.conj().T / 4
    analysis = arrays["A"]
    noise = float(arrays["Cn"]) * (analysis @ analysis.conj().T)
    B = solve(yy + noise, weighted_mean, assume_a="pos").conj().T
    epsilon = 1e-10
    if not np.allclose(B, arrays["B"], atol=epsilon, rtol=epsilon):
        raise AssertionError(f"Independent conditional normal equations disagree with archived B in {path}")
    archived_cov = arrays["conditional_error_cov"]
    if not np.allclose(yy - targets @ targets.conj().T, archived_cov, atol=epsilon, rtol=epsilon):
        raise AssertionError(f"Independent mixture covariance disagrees in {path}")
    # Paired refutation: dropping residual uncertainty could appear to be an
    # equivalent reformulation when judged only by the conditional mean.
    omitted = solve(targets @ targets.conj().T + noise, targets, assume_a="pos").conj().T

    def risk(equalizer):
        squared = 0.0
        identity = np.eye(B.shape[0])
        for residual, prob in zip(residuals, probs):
            for phase in (1, 1j, -1, -1j):
                error = equalizer @ (targets + phase * residual) - identity
                squared += prob * np.vdot(error, error).real / 4
        return float((squared + np.trace(equalizer @ noise @ equalizer.conj().T).real) / len(B))

    conditional_risk, unmodeled_risk = risk(B), risk(omitted)
    if conditional_risk > unmodeled_risk + epsilon:
        raise AssertionError(f"Conditional LMMSE failed its stated risk objective in {path}")
    return {"file": str(path), "case_id": meta["case_id"], "raw_chain": original["verified"],
            "finite_mixture_normal_equation": True, "conditional_risk": conditional_risk,
            "risk_with_residual_covariance_removed": unmodeled_risk,
            "competing_mean_only_equalizer_distance": float(np.linalg.norm(B - omitted))}


def anomaly_diagnostics(out, rows):
    results = []
    for row in rows:
        for age, info in row["rx_policies_by_age"].items():
            if not info["conditional_empirical_mse_improves_but_ser_worsens"]:
                continue
            scores = {
                mode: diagnose(Path(info["outcomes"][mode]["archive"]["file"]))
                for mode in ("static", "conditional_static")
            }
            selected = {}
            for method, report in scores.items():
                selected[method] = {"phase": report["phase"], "energy": report["energy_per_symbol"],
                                    "ablation_ser": {key: item["ser"] for key, item in report["ablations"].items()}}
            results.append({"kind": row["kind"], "seed": row["seed"], "age": age,
                            "observation": "conditional estimator reduced sampled MSE but raised SER > 1 pp",
                            "competing_explanations": [
                                "phase rotation can cross QPSK decision boundaries",
                                "reduced LMMSE amplitude can lower squared error without correcting quadrant",
                                "off-diagonal or noisy components can change decisions near boundaries",
                            ],
                            "counterfactuals": selected, "oracle_diagnostics": True})
    return {"n_confirmed_anomalies": len(results), "cases": results}


def timing_summary(rows, protocol):
    timing = {}
    for kind in protocol["kinds"]:
        samples = [row for row in rows if row["kind"] == kind]
        cpu = np.array([row["tx_selector_cpu_us"] for row in samples])
        rx = np.array([row["rx_policies_by_age"][FRESH]["rx_solve_score_cpu_us"]["conditional_static"]
                       for row in samples])
        timing[kind] = {
            "tx_selector_median_cpu_us": float(np.median(cpu)),
            "tx_selector_p95_cpu_us": float(np.quantile(cpu, .95)),
            "allowed_tx_selector_us": samples[0]["timing"]["maximum_selector_budget_microseconds_including_margin"],
            "n_tx_selector_in_budget": int(sum(
                row["tx_selector_cpu_us"] <= row["timing"]["maximum_selector_budget_microseconds_including_margin"]
                for row in samples)),
            "fresh_rx_solve_and_score_median_cpu_us": float(np.median(rx)),
            "fresh_rx_solve_and_score_p95_cpu_us": float(np.quantile(rx, .95)),
            "fresh_rx_benchmark_includes_hard_metrics": True,
            "native_cpu_protocol_only": True,
            "performance_benchmark_scope": (
                "Python process CPU time after pilot estimation; TX includes two candidate comparisons, "
                "RX includes evaluation on 256 preloaded words and is not a per-frame deployment latency"
            ),
        }
    return timing


def run(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    protocol = json.loads(PROTOCOL.read_bytes())
    config = json.loads(CONFIG.read_bytes())
    upstream = load_upstream()
    structure, windows = window_gate(upstream, config)
    dims = config["grid"]
    _, waits = waiting_times(config, dims["sample_rate_hz"])
    priors = {}
    selection = {}
    development_seeds = {}
    # Freeze development moments and waveform choices before evaluating any confirmation data.
    for kind in protocol["kinds"]:
        rows = frames(upstream, cache, protocol, config, structure, windows, kind, "development", workers)
        fixed_index, scores = leave_one_out(rows, windows, protocol)
        selection[kind] = {"winner": fixed_index, "scores": scores}
        development_seeds[kind] = [row.seed for row in rows]
        priors.update(priors_for(rows, kind, windows, waits))
        print(f"fitted {kind} from {len(rows)} development draws", flush=True)
    signature = development_artifact(out, priors, selection, development_seeds)
    context = {
        "generation_command": f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run python -B -m ntn_v3.aging_extension --out {out}",
        "code_version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {"ntn_v3/aging_extension.py": sha256(Path(__file__).read_bytes()).hexdigest(),
                          "ntn_v3/aging.py": sha256(Path("ntn_v3/aging.py").read_bytes()).hexdigest()},
        "config_sha256": sha256(PROTOCOL.read_bytes() + CONFIG.read_bytes() + RESOURCES.read_bytes()).hexdigest(),
        "frozen_development_model_sha256": signature,
        "symbol_index": np.repeat(np.arange(dims["blocks"]), len(structure.active)).tolist(),
        "frequency_index": np.tile(structure.active, dims["blocks"]).tolist(),
    }
    all_rows = []
    for kind in protocol["kinds"]:
        rows = frames(upstream, cache, protocol, config, structure, windows, kind, "confirmation", workers)
        if set(development_seeds[kind]).intersection(frame.seed for frame in rows):
            raise AssertionError("Development and confirmation physical channel seeds overlap")
        shortlist = {r.seed for r in rows[:protocol["evidence_seed_count_per_kind"]]}
        all_rows.extend(confirmation(out, rows, windows, priors, protocol, config, context,
                                     selection[kind]["winner"], waits, shortlist))
        print(f"confirmed {kind} with {len(rows)} held-out native channels", flush=True)
    write_json(out / "confirmation.json", {"metadata": context, "statistics": intervals(all_rows, protocol),
                                          "cpu_timing": timing_summary(all_rows, protocol), "rows": all_rows})
    write_json(out / "anomalies.json", anomaly_diagnostics(out, all_rows))
    # The archive is read back by the independent NumPy/SciPy replay and by a
    # separate solver that sums finite states directly.
    records = (
        policy
        for row in all_rows
        for policy_group in (
            *(group["outcomes"] for group in row["rx_policies_by_age"].values()),
            row["tx_policies"],
        )
        for policy in policy_group.values()
    )
    current_archives = {Path(record["archive"]["file"]) for record in records if record["archive"]}
    reports = [counterfactual_case(path) for path in sorted(current_archives)]
    if not reports:
        raise AssertionError("No independent evidence archived")
    write_json(out / "verification.json", {"verified": True, "n_cases": len(reports),
                                           "cases": reports})
    print(f"independently audited {len(reports)} paired chain/model cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.out, args.workers)


if __name__ == "__main__":
    main()

