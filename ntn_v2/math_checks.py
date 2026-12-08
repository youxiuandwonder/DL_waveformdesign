"""Fixed-channel right-unitary and classical receiver checks on the original NTN link."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from ntn.link import TimeDomainLink, load_upstream, make_openntn
from ntn.matrix import probe


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/ntn_v2/b_math.json"
OUTPUT = ROOT / "results/ntn_v2/b-math.json"


def adjoint(matrix):
    return matrix.conj().T


def max_abs(value):
    return float(np.max(np.abs(value)))


def complex_normal(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def qr_unitary(rng, size):
    basis, triangular = np.linalg.qr(complex_normal(rng, (size, size)))
    phase = np.diag(triangular)
    return basis * (phase / np.abs(phase))


def unitary_choices(config, size):
    index = np.arange(size)
    choices = {
        "identity": np.eye(size, dtype=complex),
        "dft": np.exp(-2j * np.pi * np.outer(index, index) / size) / np.sqrt(size),
        "seeded_qr": qr_unitary(np.random.default_rng(config["unitary_seed"]), size),
    }
    return {name: choices[name] for name in config["unitaries"]}


def physical_matrices(link):
    """Construct synthesis, signed-lag propagation and analysis without probing any of them."""
    structure = link.structure
    n, cp, length = structure.n, structure.cp, structure.length
    active = np.asarray(structure.active)
    rectangular_scale = np.sqrt(n / length)
    useful = np.exp(2j * np.pi * np.outer(np.arange(n), active) / n) / np.sqrt(n)
    extended = rectangular_scale * np.vstack((useful[-cp:], useful))
    analysis = np.hstack((np.zeros((active.size, cp)), adjoint(useful))) / rectangular_scale
    blocks = np.eye(link.blocks)
    time = np.arange(link.sample_count)
    lags = time[:, None] - time[None, :] - link.channel.first_lag
    taps = link.channel.taps
    valid = (lags >= 0) & (lags < taps.shape[1])
    rows, columns = np.nonzero(valid)
    h = np.zeros((time.size, time.size), dtype=complex)
    h[rows, columns] = taps[rows - link.channel.first_lag, lags[rows, columns]]
    return np.kron(blocks, extended), h, np.kron(blocks, analysis)


def lmmse(a, noise, prior=None, mask=None):
    """Return the minimum-MSE linear estimator with optional row-wise observation support."""
    if prior is None:
        prior = np.eye(a.shape[1])
    cross = prior @ adjoint(a)
    observation = a @ cross + noise
    if mask is None:
        return adjoint(np.linalg.solve(observation, adjoint(cross)))

    weights = np.zeros_like(cross)
    for row, allowed in enumerate(mask):
        retained = np.flatnonzero(allowed)
        weights[row, retained] = np.linalg.solve(
            observation[np.ix_(retained, retained)], cross[row, retained].conj()
        ).conj()
    return weights


def error_covariance(a, noise, weights, prior=None):
    if prior is None:
        prior = np.eye(a.shape[1])
    residual = np.eye(a.shape[1]) - weights @ a
    return residual @ prior @ adjoint(residual) + weights @ noise @ adjoint(weights)


def mean_mse(covariance):
    return float(covariance.trace().real / covariance.shape[0])


def gaussian_info(a, noise, prior=None):
    """Proper-complex Gaussian mutual information in bits per frame."""
    if prior is None:
        prior = np.eye(a.shape[1])
    whitened = np.linalg.solve(np.linalg.cholesky(noise), a)
    gram = whitened @ prior @ adjoint(whitened)
    return float(np.log2(1 + np.linalg.eigvalsh(gram)).sum())


def noise_covariances(config, size):
    difference = np.arange(size)[:, None] - np.arange(size)[None, :]
    variance = config["noise_variance"]
    colored = variance * config["colored_noise_rho"] ** np.abs(difference)
    colored = colored * np.exp(1j * config["colored_noise_phase_rad_per_sample"] * difference)
    return {"white": variance * np.eye(size), "colored": colored}


def decision_errors(estimated, symbols):
    return ((estimated.real < 0) != (symbols.real < 0)) | ((estimated.imag < 0) != (symbols.imag < 0))


def paired_ser(baseline, candidate):
    baseline_only = int(np.sum(baseline & ~candidate))
    candidate_only = int(np.sum(candidate & ~baseline))
    frame_delta = candidate.mean(axis=1) - baseline.mean(axis=1)
    return {
        "candidate_minus_identity": float(frame_delta.mean()),
        "frame_paired_standard_error": float(frame_delta.std(ddof=1) / np.sqrt(frame_delta.size)),
        "only_identity_wrong": baseline_only,
        "only_candidate_wrong": candidate_only,
    }


def receiver_masks(structure, blocks, distance):
    bins = np.tile(structure.active, blocks)
    block = np.repeat(np.arange(blocks), len(structure.active))
    same_block = block[:, None] == block[None, :]
    neighbors = np.abs(bins[:, None] - bins[None, :]) <= distance
    return {"diagonal": np.eye(bins.size, dtype=bool), "local": same_block & neighbors}


def invariance(config, g0, h, r, covariances, unitaries, masks, samples=None):
    size = g0.shape[1]
    base_gram = g0 @ adjoint(g0)
    selector = np.asarray(config["retained_observation_indices"])
    power = np.geomspace(*config["nonwhite_input_power_bounds"], size)
    prior = np.diag(power / power.mean())
    precoders = {name: g0 @ u for name, u in unitaries.items()}
    effective = {name: r @ h @ g for name, g in precoders.items()}
    physical_gram_errors = {
        name: max_abs(g @ adjoint(g) - base_gram) for name, g in precoders.items()
    }
    records = {}
    for noise_name, sample_covariance in covariances.items():
        noise = r @ sample_covariance @ adjoint(r)
        noise_record = {
            "observation_noise_offdiagonal_max": max_abs(noise - np.diag(np.diag(noise)))
        }
        for view, rows in (("full", np.arange(r.shape[0])), ("fixed_reduced", selector)):
            observed_noise = noise[np.ix_(rows, rows)]
            metrics, errors = {}, {}
            for name, u in unitaries.items():
                a = effective[name][rows]
                weights = lmmse(a, observed_noise)
                covariance = error_covariance(a, observed_noise, weights)
                expected = np.linalg.solve(
                    np.eye(size) + adjoint(a) @ np.linalg.solve(observed_noise, a), np.eye(size)
                )
                if name == "identity":
                    base_covariance = covariance
                    base_observation_gram = a @ adjoint(a)
                entry = {
                    "mean_lmmse": mean_mse(covariance),
                    "lmmse_eigenvalues": np.linalg.eigvalsh(covariance).tolist(),
                    "gaussian_information_bits": gaussian_info(a, observed_noise),
                    "posterior_identity_max_error": max_abs(covariance - expected),
                    "posterior_unitary_similarity_max_error": max_abs(
                        covariance - adjoint(u) @ base_covariance @ u
                    ),
                    "observation_signal_gram_max_error": max_abs(a @ adjoint(a) - base_observation_gram),
                }
                if view == "full":
                    anisotropic = error_covariance(a, observed_noise, lmmse(a, observed_noise, prior), prior)
                    entry["negative_controls"] = {
                        "nonwhite_input": {
                            "mean_lmmse": mean_mse(anisotropic),
                            "lmmse_eigenvalues": np.linalg.eigvalsh(anisotropic).tolist(),
                            "gaussian_information_bits": gaussian_info(a, observed_noise, prior),
                            "physical_signal_covariance_max_change": max_abs(
                                precoders[name] @ prior @ adjoint(precoders[name]) - g0 @ prior @ adjoint(g0)
                            ),
                        },
                        **{
                            label: {"mean_lmmse": mean_mse(error_covariance(
                                a, observed_noise, lmmse(a, observed_noise, mask=mask)
                            ))}
                            for label, mask in masks.items()
                        },
                    }
                if samples is not None:
                    symbols, time_noise = samples[0], samples[1][noise_name]
                    observed = symbols @ a.T + time_noise @ r[rows].T
                    estimates = observed @ weights.T
                    errors[name] = decision_errors(estimates, symbols)
                    entry["qpsk"] = {
                        "ser": float(errors[name].mean()),
                        "symbol_errors": int(errors[name].sum()),
                        "symbol_count": int(symbols.size),
                        "empirical_mean_mse": float(np.mean(np.abs(estimates - symbols)**2)),
                    }
                metrics[name] = entry
            baseline = metrics["identity"]
            for name, entry in metrics.items():
                entry["mean_lmmse_abs_delta"] = abs(entry["mean_lmmse"] - baseline["mean_lmmse"])
                entry["lmmse_eigenvalues_max_abs_delta"] = max_abs(
                    np.asarray(entry["lmmse_eigenvalues"]) - baseline["lmmse_eigenvalues"]
                )
                entry["gaussian_information_abs_delta"] = abs(
                    entry["gaussian_information_bits"] - baseline["gaussian_information_bits"]
                )
                if errors:
                    entry["qpsk"].update(paired_ser(errors["identity"], errors[name]))
            noise_record[view] = metrics
        records[noise_name] = noise_record
    return {"physical_gg_star_max_errors": physical_gram_errors, "noise": records}


def waterfill(gains, total_energy):
    """Allocate physical energy across nonnegative squared whitened singular values."""
    active = gains > 0
    if not np.any(active):
        return np.full(gains.size, total_energy / gains.size), None
    inverse = np.zeros_like(gains)
    inverse[active] = 1.0 / gains[active]
    while True:
        level = (total_energy + inverse[active].sum()) / int(active.sum())
        retained = active & (level > inverse)
        if np.array_equal(retained, active):
            return np.where(active, level - inverse, 0.0), float(level)
        active = retained


def classical(g0, h, r, sample_covariance, total_energy):
    """Optimize Gaussian input covariance inside the physical CP-OFDM subspace."""
    noise = r @ sample_covariance @ adjoint(r)
    cp_effective = r @ h @ g0
    weights = lmmse(cp_effective, noise)
    cp_covariance = error_covariance(cp_effective, noise, weights)
    whiten = np.linalg.cholesky(noise)
    whitened_a = np.linalg.solve(whiten, cp_effective)
    whitened_weights = np.linalg.solve(
        whiten.T, lmmse(whitened_a, np.eye(noise.shape[0])).T
    ).T

    # Reduced QR uses orthonormal columns in the actual sample-domain energy metric.
    subspace, _ = np.linalg.qr(g0, mode="reduced")
    whitened_subspace = np.linalg.solve(whiten, r @ h @ subspace)
    left, singular, vh = np.linalg.svd(whitened_subspace, full_matrices=False)
    gains = singular**2
    power, level = waterfill(gains, total_energy)
    axes = subspace @ adjoint(vh)
    tx = axes * np.sqrt(power)
    equivalent = r @ h @ tx
    mode_info = float(np.log2(1 + gains * power).sum())
    mode_mse = float(np.mean(1 / (1 + gains * power)))
    marginal = gains / (1 + gains * power)
    active = power > 0
    active_error = max_abs(marginal[active] - 1 / level) if level is not None else 0.0
    inactive_error = float(np.max(np.maximum(marginal[~active] - 1 / level, 0))) if (
        level is not None and np.any(~active)
    ) else 0.0
    same_energy_cp = g0 * np.sqrt(total_energy / np.linalg.norm(g0, "fro")**2)
    equal_modes = axes * np.sqrt(total_energy / axes.shape[1])
    whitened_observation = whitened_a @ adjoint(whitened_a) + np.eye(noise.shape[0])
    cp_white_covariance = error_covariance(cp_effective, noise, lmmse(
        cp_effective, np.eye(noise.shape[0]) * np.mean(noise.diagonal().real)
    ))
    return {
        "full_colored_mean_lmmse": mean_mse(cp_covariance),
        "scalar_white_assumption_actual_mean_mse": mean_mse(cp_white_covariance),
        "full_whitened_normal_equation_error": max_abs(
            (weights @ whiten) @ whitened_observation - adjoint(whitened_a)
        ),
        "whitening_weights_error": max_abs(weights - whitened_weights),
        "whitened_singular_values": singular.tolist(),
        "mode_powers": power.tolist(),
        "water_level": level,
        "physical_energy": float(np.linalg.norm(tx, "fro")**2),
        "physical_energy_error": abs(float(np.linalg.norm(tx, "fro")**2) - total_energy),
        "svd_diagonalization_error": max_abs(adjoint(left) @ whitened_subspace @ adjoint(vh) - np.diag(singular)),
        "kkt_active_error": active_error,
        "kkt_inactive_violation": inactive_error,
        "waterfilled_information_bits": mode_info,
        "waterfilled_vs_dense_information_error": abs(mode_info - gaussian_info(equivalent, noise)),
        "equal_mode_information_bits": gaussian_info(r @ h @ equal_modes, noise),
        "isotropic_cp_information_bits": gaussian_info(r @ h @ same_energy_cp, noise),
        "waterfilled_mean_lmmse": mode_mse,
        "waterfilled_vs_dense_lmmse_error": abs(mode_mse - mean_mse(error_covariance(
            equivalent, noise, lmmse(equivalent, noise)
        ))),
    }


def uncertainty(g0, h, r, sample_covariance, strength):
    """Average exact conditional risks over two independent sign-valued channel errors."""
    a = r @ h @ g0
    noise = r @ sample_covariance @ adjoint(r)
    ramp = np.linspace(-1.0, 1.0, h.shape[0])
    one_sample_delay = np.eye(h.shape[0], k=-1)
    modes = [r @ (ramp[:, None] * h) @ g0, r @ h @ one_sample_delay @ g0]
    modes = [mode * (strength * np.linalg.norm(a, "fro") / np.linalg.norm(mode, "fro")) for mode in modes]
    inflation = sum(mode @ adjoint(mode) for mode in modes)
    possible = [a + signs[0] * modes[0] + signs[1] * modes[1] for signs in product((-1, 1), repeat=2)]
    enumerated_observation = np.mean([item @ adjoint(item) for item in possible], axis=0) + noise
    average_channel = np.mean(possible, axis=0)
    robust_weights = lmmse(a, noise + inflation)
    robust_covariance = error_covariance(a, noise + inflation, robust_weights)
    risks = {}
    for name, weights in (("nominal", lmmse(a, noise)), ("second_moment", robust_weights)):
        conditional = [mean_mse(error_covariance(item, noise, weights)) for item in possible]
        risks[name] = {"conditional_mean_mse": conditional, "expected_mean_mse": float(np.mean(conditional))}
    return {
        "risks": risks,
        "expected_mse_gain": risks["nominal"]["expected_mean_mse"] - risks["second_moment"]["expected_mean_mse"],
        "analytic_vs_enumerated_mse_error": abs(mean_mse(robust_covariance) - risks["second_moment"]["expected_mean_mse"]),
        "mean_channel_error": max_abs(average_channel - a),
        "observation_second_moment_error": max_abs(a @ adjoint(a) + noise + inflation - enumerated_observation),
        "robust_normal_equation_error": max_abs(robust_weights @ enumerated_observation - adjoint(average_channel)),
    }


def validate_direct(link, explicit, unitaries, samples, frame_count):
    g0, h, r = explicit
    upstream_matrices = {
        "rectangular_synthesis_error": max_abs(g0 - link.tx_matrix()),
        "fixed_analysis_error": max_abs(r - link.rx_matrix()),
        "signed_lag_channel_error": max_abs(h - link.channel_matrix()),
        "original_effective_error": max_abs(r @ h @ g0 - link.effective_matrix()),
    }
    records = {}
    symbols, noise = samples
    for name, u in unitaries.items():
        changed_g = g0 @ u
        effective = r @ h @ changed_g
        measured = probe(lambda basis: link.forward(u @ basis), link.symbol_count)
        direct_error, largest_tx_error = 0.0, 0.0
        for data in symbols[:frame_count]:
            upstream_tx = link.upstream.transmit(
                (u @ data).reshape(link.blocks, -1), link.structure, link.tx_pulse
            )
            largest_tx_error = max(largest_tx_error, max_abs(upstream_tx - changed_g @ data))
        for time_noise in noise.values():
            for data, error in zip(symbols[:frame_count], time_noise[:frame_count], strict=True):
                direct = link.forward(u @ data, error)
                direct_error = max(direct_error, max_abs(direct - (effective @ data + r @ error)))
        records[name] = {
            "changed_g_transmit_error": largest_tx_error,
            "changed_g_impulse_probe_error": max_abs(measured - effective),
            "changed_g_noisy_direct_path_error": direct_error,
        }
    return {"upstream_matrices": upstream_matrices, "changed_g": records}


def generate_samples(config, link, covariances):
    frames = config["qpsk_frames_per_channel"]
    rng = np.random.default_rng(config["qpsk_seed"])
    symbols = link.upstream.qpsk(rng, frames * link.blocks, link.structure).reshape(frames, -1)
    rng = np.random.default_rng(config["noise_seed"])
    standardized_noise = complex_normal(rng, (frames, link.sample_count))
    noise = {name: standardized_noise @ np.linalg.cholesky(covariance).T
             for name, covariance in covariances.items()}
    return symbols, noise


def run_case(config, case, upstream, worker, structure, blocks, unitaries, masks):
    channel_config = {key: value for key, value in case.items() if key != "id"}
    channel = make_openntn(upstream, structure.length * blocks, **channel_config,
                           sample_rate_hz=config["ofdm"]["sample_rate_hz"], openntn_python=worker)
    pulse = upstream.Pulse()
    link = TimeDomainLink(upstream, structure, pulse, pulse, blocks, channel)
    matrices = physical_matrices(link)
    g0, h, r = matrices
    covariances = noise_covariances(config, link.sample_count)
    samples = generate_samples(config, link, covariances)
    return {
        "id": case["id"],
        "openntn_source": channel.source,
        "openntn_parameters": channel.parameters,
        "tap_sha256": sha256(np.ascontiguousarray(channel.taps, dtype="<c16").tobytes()).hexdigest(),
        "discrete_lags_inclusive": [channel.first_lag, channel.first_lag + channel.taps.shape[1] - 1],
        "continuous_path_delays_s": channel.path_delays_s.tolist(),
        "physical_windowed_channel_condition_number": float(np.linalg.cond(h)),
        "effective_channel_condition_number": float(np.linalg.cond(r @ h @ g0)),
        "direct_path": validate_direct(link, matrices, unitaries, samples, config["direct_path_validation_frames"]),
        "invariance": invariance(config, *matrices, covariances, unitaries, masks, samples),
        "classical": {name: classical(*matrices, covariance, config["classical_total_physical_energy"])
                      for name, covariance in covariances.items()},
        "uncertainty_colored": uncertainty(*matrices, covariances["colored"],
                                          config["uncertainty_relative_frobenius_per_direction"]),
    }


def square_control(config, unitaries, masks):
    size = unitaries["identity"].shape[0]
    rng = np.random.default_rng(config["arbitrary_square_seed"])
    left, right = qr_unitary(rng, size), qr_unitary(rng, size)
    gains = np.geomspace(*config["arbitrary_square_gain_bounds"], size)
    h = (left * gains) @ adjoint(right)
    identity = np.eye(size)
    return {
        "effective_channel_condition_number": float(np.linalg.cond(h)),
        "commutator_max_abs": max_abs(h @ adjoint(h) - adjoint(h) @ h),
        "invariance": invariance(config, identity, h, identity, noise_covariances(config, size), unitaries, masks),
    }


def assess(config, cases, square, unitaries):
    gates = config["gates"]
    tol = gates["numeric_absolute_tolerance"]
    sides = [case["invariance"] for case in cases] + [square["invariance"]]
    comparisons = [entry for side in sides for noise in side["noise"].values()
                   for view in ("full", "fixed_reduced") for entry in noise[view].values()]
    invariance_keys = ("mean_lmmse_abs_delta", "lmmse_eigenvalues_max_abs_delta", "gaussian_information_abs_delta",
                       "posterior_identity_max_error", "posterior_unitary_similarity_max_error",
                       "observation_signal_gram_max_error")
    max_invariance = {key: max(entry[key] for entry in comparisons) for key in invariance_keys}
    direct_errors = [value for case in cases for value in case["direct_path"]["upstream_matrices"].values()]
    direct_errors.extend(value for case in cases for item in case["direct_path"]["changed_g"].values()
                         for value in item.values())
    gg_star_error = max(value for side in sides for value in side["physical_gg_star_max_errors"].values())
    condition_numbers = [case["effective_channel_condition_number"] for case in cases]
    ratio = max(condition_numbers) / min(condition_numbers)
    negative_spreads = {}
    ser_witnesses = []
    for case in cases:
        for noise_name, noise in case["invariance"]["noise"].items():
            group = f"{case['id']}/{noise_name}"
            controls = {name: [entry["negative_controls"][name]["mean_lmmse"] for entry in noise["full"].values()]
                        for name in noise["full"]["identity"]["negative_controls"]}
            negative_spreads[group] = {name: max(values) - min(values) for name, values in controls.items()}
            for view in ("full", "fixed_reduced"):
                for name, result in noise[view].items():
                    qpsk = result["qpsk"]
                    delta = abs(qpsk["candidate_minus_identity"])
                    if (delta >= gates["paired_ser_abs_delta_min"] and
                            delta >= gates["paired_ser_standard_errors_min"] * qpsk["frame_paired_standard_error"]):
                        ser_witnesses.append({"case_noise": group, "view": view, "unitary": name, **qpsk})
    classical_records = [entry for case in cases for entry in case["classical"].values()]
    classical_error = max(value for entry in classical_records for key, value in entry.items()
                          if key.endswith("_error") or key == "kkt_inactive_violation")
    uncertainty_records = [case["uncertainty_colored"] for case in cases]
    robust_error = max(value for entry in uncertainty_records for key, value in entry.items() if key.endswith("_error"))
    unitarity_error = max(max_abs(adjoint(u) @ u - np.eye(u.shape[0])) for u in unitaries.values())
    sources = config["source"]
    checks = {
        "source_versions": all(
            case["openntn_source"]["openntn"] == sources["openntn"]
            and case["openntn_source"]["sionna"] == sources["sionna"]
            and case["openntn_source"]["torch"] == f"{sources['torch']}+cpu"
            for case in cases
        ),
        "nonzero_speed_cases": all(case["openntn_parameters"]["terminal_speed_mps"] > 0 for case in cases),
        "different_real_channel_condition_numbers": ratio >= gates["effective_condition_number_ratio_min"],
        "arbitrary_square_is_nonnormal": square["commutator_max_abs"] > tol,
        "white_and_colored_observation_covariances": all(
            side["noise"]["white"]["observation_noise_offdiagonal_max"] <= tol <
            side["noise"]["colored"]["observation_noise_offdiagonal_max"] for side in sides
        ),
        "fixed_link_direct_and_independent_matrices_agree": max(direct_errors) <= tol,
        "unitaries_and_physical_gg_star": max(gg_star_error, unitarity_error) <= tol,
        "full_and_fixed_reduced_invariance": max(max_invariance.values()) <= tol,
        "restricted_and_nonwhite_negative_controls": all(
            max(spreads[name] for spreads in negative_spreads.values()) >= gates["negative_control_mse_spread_min"]
            for name in next(iter(negative_spreads.values()))
        ),
        "paired_qpsk_ser_variation": any(witness["view"] == "full" for witness in ser_witnesses),
        "classical_svd_waterfill_and_full_lmmse": classical_error <= tol and all(
            entry["waterfilled_information_bits"] + tol >= max(entry["equal_mode_information_bits"],
                                                              entry["isotropic_cp_information_bits"])
            and entry["full_colored_mean_lmmse"] <= entry["scalar_white_assumption_actual_mean_mse"] + tol
            for entry in classical_records
        ),
        "second_moment_robust_lmmse": robust_error <= tol and all(
            item["expected_mse_gain"] >= gates["robust_expected_mse_gain_min"] for item in uncertainty_records
        ),
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "maximum_direct_path_error": max(direct_errors),
        "maximum_unitarity_error": unitarity_error, "maximum_physical_gg_star_error": gg_star_error,
        "maximum_invariance_differences": max_invariance, "effective_condition_number_ratio": ratio,
        "negative_control_mse_spreads": negative_spreads, "paired_ser_witnesses": ser_witnesses,
        "maximum_classical_identity_error": classical_error, "maximum_uncertainty_identity_error": robust_error,
    }


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(config_path, upstream_root, worker):
    config = json.loads(config_path.read_bytes())
    upstream = load_upstream(upstream_root)
    if upstream.revision != config["source"]["waveform_design_commit"]:
        raise ValueError("The configured and loaded waveformDesign pins disagree")
    ofdm = config["ofdm"]
    structure = upstream.Structure(n=ofdm["n"], cp=ofdm["cp"], active=tuple(ofdm["active"]))
    blocks = ofdm["blocks"]
    size = blocks * len(structure.active)
    unitaries = unitary_choices(config, size)
    masks = receiver_masks(structure, blocks, config["local_bin_distance"])
    cases = [run_case(config, case, upstream, worker, structure, blocks, unitaries, masks) for case in config["channels"]]
    square = square_control(config, unitaries, masks)
    return {
        "config_sha256": digest(config_path),
        "config": config,
        "environment": {
            "waveform_design_revision": upstream.revision,
            "waveform_design_source_kind": "git" if (upstream.root / ".git").exists() else "revision-marked snapshot",
            "project_pixi_lock_sha256": digest(ROOT / "pixi.lock"),
            "upstream_pixi_lock_sha256": digest(upstream.root / "pixi.lock"),
            "upstream_module_sha256": {
                name: digest(upstream.root / "src/waveform_design" / f"{name}.py")
                for name in ("waveform", "transmitter", "receiver", "channel", "openntn_channel")
            },
            "python": sys.version.split()[0], "numpy": np.__version__,
        },
        "cases": cases,
        "arbitrary_square_control": square,
        "gates": assess(config, cases, square, unitaries),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--openntn-python", type=Path)
    args = parser.parse_args()
    result = run(args.config, args.upstream_root, args.openntn_python)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["gates"], indent=2))
    if not result["gates"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
