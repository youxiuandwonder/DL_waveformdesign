"""Run the registered V2-B1 paired classical baselines."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support, support_latency
from ntn_v2.observation import observe_frame

DEFAULT_CONFIG = Path("configs/ntn_v2/b_baselines.json")
DEFAULT_OUTPUT = Path("results/ntn_v2/b-baselines")


def _mse(readout, H, noise_cov):
    dimension = H.shape[1]
    return float((np.sum(abs(readout @ H - np.eye(dimension)) ** 2)
                  + np.trace(readout @ noise_cov @ readout.conj().T).real) / dimension)


def _conditions(upstream, structure, config, seeds, worker):
    grid = config["grid"]
    observation = config["observation"]
    for kind in config["channels"]:
        for seed in seeds:
            channel = None
            for snr in config["snr_db"]:
                obs = observe_frame(
                    upstream, structure, kind, seed, blocks=grid["blocks"], snr_db=snr,
                    sample_rate_hz=grid["sample_rate_hz"], worker=worker, channel=channel,
                    **observation,
                )
                channel = obs.channel
                yield kind, seed, snr, obs


def _train(upstream, structure, config, pulses, support, worker):
    scores = dict.fromkeys(pulses, 0.0)
    number = 0
    for _, _, _, common in _conditions(upstream, structure, config, config["training_seeds"], worker):
        number += 1
        for name, pulse in pulses.items():
            obs = common.with_rx_pulse(pulse)
            tx = obs.tx_matrix(pulse)
            readout = fit_lmmse(obs.left_est @ tx, obs.noise_cov, support)
            scores[name] += _mse(readout, obs.left_true @ tx, obs.noise_cov)
    return {name: score / number for name, score in scores.items()}


def _families(config):
    for family in config["baseline_families"]:
        for cap in family["caps"]:
            yield family, cap, family.get("causal", False)
        for cap in family.get("also_causal_caps", ()):
            yield family, cap, True


def _evaluate(upstream, structure, config, pulses, supports, selected, worker):
    blocks = config["grid"]["blocks"]
    trials = config["payload_trials_per_draw"]
    active = structure.active
    entries = []
    sources = {}
    for kind, seed, snr, common in _conditions(upstream, structure, config, config["evaluation_seeds"], worker):
        sources[kind] = common.channel.source
        rng = np.random.default_rng(np.random.SeedSequence([seed, 440]))
        x = upstream.qpsk(rng, trials * blocks, structure).reshape(trials, -1).T
        time_shape = (common.analysis.shape[1], trials)
        w = (rng.standard_normal(time_shape) + 1j * rng.standard_normal(time_shape))
        w *= np.sqrt(common.metadata["noise_sample_variance"] / 2)

        candidates = {name: common.with_rx_pulse(pulse) for name, pulse in pulses.items()}
        txs = {name: obs.tx_matrix(pulses[name]) for name, obs in candidates.items()}
        estimated = {name: obs.left_est @ txs[name] for name, obs in candidates.items()}
        online = min(candidates, key=lambda name: _mse(
            fit_lmmse(estimated[name], candidates[name].noise_cov, supports["R0", False]),
            estimated[name], candidates[name].noise_cov,
        ))
        pulse_aliases = {"fixed": config["fixed_window"], "trained": selected, "online": online}
        observations = {("pilot", name): obs for name, obs in candidates.items()}
        checked = {}
        robust_covariance = {}
        for family, cap, causal in _families(config):
            name = family["name"]
            pulse_name = pulse_aliases.get(family["pulse"], family["pulse"])
            phase = family["phase"]
            key = (phase, pulse_name)
            if key not in observations:
                observations[key] = candidates[pulse_name].with_phase_mode(phase)
            obs = observations[key]
            tx = txs[pulse_name]
            if key not in checked:
                payload = tx @ x[:, 0]
                direct_error = np.max(abs(obs.direct_receive(payload, w[:, 0])
                                          - (obs.left_true @ payload + obs.analysis @ w[:, 0])))
                if direct_error > 1e-10:
                    raise RuntimeError(f"Physical/matrix mismatch at {kind}, {seed}, {snr}, {key}: {direct_error}")
                checked[key] = float(direct_error)
            error_cov = None
            robust = family.get("robust", False)
            if robust:
                if key not in robust_covariance:
                    robust_covariance[key] = obs.model_error_cov(tx)
                error_cov = robust_covariance[key]
            support = supports[cap, causal]
            physical = obs.left_true @ tx
            readout = fit_lmmse(obs.left_est @ tx, obs.noise_cov, support, error_cov)
            received = readout @ (physical @ x + obs.analysis @ w)
            i_error = (received.real < 0) != (x.real < 0)
            q_error = (received.imag < 0) != (x.imag < 0)
            latency = support_latency(support, active)
            entries.append({
                "kind": kind, "seed": seed, "snr_db": snr, "family": name,
                "cap": cap, "causal": causal, "lookahead_blocks": latency,
                "lookahead_samples": latency * structure.length,
                "lookahead_us": latency * structure.length * 1e6 / config["grid"]["sample_rate_hz"],
                "diagnostic": family.get("diagnostic", False),
                "phase": phase, "pulse": pulse_name, "robust": robust,
                "mean_observations_per_symbol": float(np.mean([len(row) for row in support])),
                "mse": _mse(readout, physical, obs.noise_cov),
                "symbol_errors": int(np.count_nonzero(i_error | q_error)),
                "bit_errors": int(np.count_nonzero(i_error) + np.count_nonzero(q_error)),
                "symbols": x.size, "direct_max_error": checked[key],
                "nominal_cfo_hz": obs.nominal_cfo_hz,
                "pilot_cfo_hz": obs.estimated_cfo_hz,
                "applied_cfo_hz": obs.metadata["applied_cfo_hz"],
                "common_residual_hz": obs.metadata["true"]["common_residual_hz_at_payload_start"],
                "pilot_fit_variance": obs.metadata["pilot_fit_variance"],
                "pilot_pair_coherence": obs.metadata["pilot_pair_coherence"],
                "true_lag_bounds": obs.metadata["true"]["lag_bounds"],
            })
    return entries, sources, common.metadata


def _aggregate(entries):
    groups = {}
    references = {}
    for row in entries:
        reference_key = row["kind"], row["snr_db"], row["seed"]
        if row["family"] == "pilot-cp":
            references[reference_key] = row
        key = row["kind"], row["snr_db"], row["family"], row["cap"], row["causal"]
        groups.setdefault(key, []).append(row)
    results = []
    for key, rows in groups.items():
        first = rows[0]
        symbols = sum(row["symbols"] for row in rows)
        delta = np.array([row["mse"] - references[row["kind"], row["snr_db"], row["seed"]]["mse"]
                          for row in rows])
        results.append({
            "kind": key[0], "snr_db": key[1], "family": key[2], "cap": key[3], "causal": key[4],
            "lookahead_blocks": first["lookahead_blocks"], "lookahead_samples": first["lookahead_samples"],
            "lookahead_us": first["lookahead_us"], "diagnostic": first["diagnostic"],
            "mean_observations_per_symbol": first["mean_observations_per_symbol"],
            "mse": float(np.mean([row["mse"] for row in rows])),
            "mse_delta_vs_pilot_cp_r0": float(np.mean(delta)),
            "mse_delta_se_across_draws": float(np.std(delta, ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else None,
            "ser": sum(row["symbol_errors"] for row in rows) / symbols,
            "ber": sum(row["bit_errors"] for row in rows) / (2 * symbols),
            "symbols": symbols, "draws": len(rows),
            "mean_abs_common_residual_hz": float(np.mean([abs(row["common_residual_hz"]) for row in rows])),
            "max_direct_error": max(row["direct_max_error"] for row in rows),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output path prefix")
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--openntn-python", type=Path)
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    upstream = load_upstream(args.upstream_root)
    grid = config["grid"]
    structure = upstream.Structure(grid["n"], grid["cp"], tuple(grid["active"]))
    pulses = {
        name: upstream.Pulse(tuple(values["coefficients"]), values["alpha"])
        for name, values in config["pulses"].items()
    }
    supports = {(cap, causal): receiver_support(grid["blocks"], structure.active, cap, causal)
                for _, cap, causal in _families(config)}
    scores = _train(upstream, structure, config, pulses, supports["R0", False], args.openntn_python)
    trained = min(scores, key=scores.get)
    print(f"Selected fixed trained window: {trained}", flush=True)
    draws, sources, last_metadata = _evaluate(upstream, structure, config, pulses, supports,
                                              trained, args.openntn_python)
    summary = _aggregate(draws)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output.with_suffix(".json")
    csv_path = args.output.with_suffix(".csv")
    metadata_fields = (
        "pilot_samples", "guard_samples", "pilot_to_payload_guard_samples", "trailing_guard_samples",
        "payload_samples", "payload_fraction", "payload_start_sample", "frame_samples", "tx_sample_power",
        "pilot_fit_samples", "pilot_lag_bounds", "pilot_cfo_ambiguity_hz", "timing", "csi",
    )
    result = {
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(), "upstream_revision": upstream.revision,
        "channel_sources": sources, "configuration": config,
        "frame": {name: last_metadata[name] for name in metadata_fields},
        "trained_window": trained, "training_mse": scores,
        "summary_rows": len(summary), "draw_count": len(draws), "draws": draws,
    }
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    print(f"Wrote {len(summary)} summary rows from {len(draws)} paired readouts to {args.output}")


if __name__ == "__main__":
    main()
