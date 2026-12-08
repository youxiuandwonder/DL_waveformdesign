"""Run the frozen V2-C paired transmit/receive candidate scan."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from ntn.link import load_upstream
from .baselines import fit_lmmse, receiver_support
from .metrics import ResourceGate, conditioned_ser, hard_metrics, operator_metrics, paired_interval, proper_noise, qpsk
from .observation import observe_frame
from .transmitters import candidate_bank


CONFIG = Path("configs/ntn_v2/cd_search.json")
MATH_REPORT = Path("results/ntn_v2/b-math.json")
A_REPORT = Path("results/ntn_v2/a-channel-audit.json")
FAMILIES = tuple(f"T{k}" for k in range(9))


def check_prerequisites():
    for path in (A_REPORT, MATH_REPORT):
        with path.open(encoding="utf-8") as stream:
            report = json.load(stream)
        accepted = report.get("gates", {}).get("passed") is True
        if path == A_REPORT:
            criteria = report.get("acceptance", {})
            accepted = bool(criteria) and all(value is True for value in criteria.values())
        if not accepted:
            raise RuntimeError(f"Prerequisite did not pass: {path}")


def grid(upstream, config):
    structure = upstream.Structure(n=config["fft"], cp=config["cp"], active=tuple(config["active"]))
    bins = len(structure.active)
    raw = upstream.transmit(np.eye(bins), structure, upstream.Pulse())
    g0 = np.kron(np.eye(config["blocks"]), raw.reshape(bins, structure.length).T)
    return structure, g0


def case_noise(g0, analysis, snr):
    variance = float(np.linalg.norm(g0) ** 2 / len(g0) / (10 ** (snr / 10)))
    return variance, variance * analysis @ analysis.conj().T


def left_for(observation, csi):
    return observation.left_true if csi == "oracle" else observation.left_est


def fit_candidates(allowed, left, covariance, supports, words):
    results = {}
    for item in allowed:
        h = left @ item.matrix
        equalizer = fit_lmmse(h, covariance, supports)
        noise = equalizer @ covariance @ equalizer.conj().T
        results[item.id] = conditioned_ser(equalizer @ h, noise, words), equalizer
    return results


def frame(upstream, structure, config, kind, seed, worker):
    return observe_frame(upstream, structure, kind, seed, blocks=config["blocks"],
                         sample_rate_hz=config["sample_rate_hz"],
                         snr_db=config.get("pilot_reference_snr_db", config.get("snr_db", 10)), worker=worker,
                         pilot_period=config.get("pilot_period", 64),
                         lag_bounds=tuple(config.get("pilot_lag_bounds", (-6, 20))),
                         guard_samples=config.get("pilot_guard_samples"))


def resource_bank(g0, structure, config, resources):
    screen = ResourceGate(g0, structure, config["blocks"], resources)
    candidates = candidate_bank(g0, structure, config["blocks"], entropy=config["bank_seed"],
                                per_family=config["candidates_per_family"])
    status = {item.id: {"family": item.family, "name": item.name,
                       **{split: screen.check(item.matrix, split) for split in ("calibration", "validation")}}
              for item in candidates}
    selected = config.get("families", FAMILIES)
    allowed = tuple(item for item in candidates if item.family in selected and status[item.id]["calibration"]["passed"])
    if not any(item.family == "T0" for item in allowed):
        raise RuntimeError("The CP resource control failed")
    return allowed, status


def selections(allowed, scores, fixed_scores, r0_scores):
    selected = {}
    for family in FAMILIES:
        members = [item.id for item in allowed if item.family == family]
        if members:
            selected[family] = {
                "statistical_fixed": min(members, key=fixed_scores.__getitem__),
                "sequential": min(members, key=lambda member: r0_scores[member]),
                "adaptive_joint": min(members, key=scores.__getitem__),
            }
    return selected


def run(upstream, cfg, worker):
    config = cfg["c"]
    structure, g0 = grid(upstream, config)
    caps = config["rx"]
    supports = {cap: receiver_support(config["blocks"], structure.active, cap) for cap in caps}
    allowed, resources = resource_bank(g0, structure, config, cfg["resources"])
    lookup = {item.id: item for item in allowed}
    dimension = g0.shape[1]
    cp_id = next(item.id for item in allowed if item.family == "T0")
    outputs, summaries, development, metadata = [], [], [], []
    for index, kind in enumerate(config["channels"]):
        dev = [(seed, frame(upstream, structure, config, kind, seed, worker)) for seed in
               (base + index * config["channel_seed_offset"] for base in config["development_seeds"])]
        test = [(seed, frame(upstream, structure, config, kind, seed, worker)) for seed in
                (base + index * config["channel_seed_offset"] for base in config["test_seeds"])]
        metadata.extend({"scenario": kind, "seed": seed, "stage": phase, "observation": obs.metadata}
                        for phase, entries in (("development", dev), ("test", test)) for seed, obs in entries)
        for snr in config["snr_db"]:
            for csi in config["csi"]:
                fixed_by_cap = {}
                for cap in caps:
                    scores_by_seed = []
                    for seed, obs in dev:
                        design = qpsk(seed + 110000, config["design_qpsk_frames"], dimension)
                        _, cov = case_noise(g0, obs.analysis, snr)
                        fits = fit_candidates(allowed, left_for(obs, csi), cov, supports[cap], design)
                        scores_by_seed.append({key: value[0] for key, value in fits.items()})
                    fixed_by_cap[cap] = {key: float(np.mean([scores[key] for scores in scores_by_seed])) for key in lookup}
                development.append({"scenario": kind, "snr_db": snr, "csi": csi, "design_scores": fixed_by_cap})
                cells = {cap: [] for cap in caps}
                for seed, obs in test:
                    design = qpsk(seed + 120000, config["design_qpsk_frames"], dimension)
                    words = qpsk(seed + 130000, config["test_qpsk_frames"], dimension)
                    variance, cov = case_noise(g0, obs.analysis, snr)
                    noise = proper_noise(seed + 140000, len(words), len(g0), variance) @ obs.analysis.T
                    left = left_for(obs, csi)
                    initial = fit_candidates(allowed, left, cov, supports["R0"], design)
                    r0 = {key: item[0] for key, item in initial.items()}
                    cp_observed = words @ (obs.left_true @ g0).T + noise
                    cp_r0 = hard_metrics(cp_observed @ initial[cp_id][1].T, words)["ser"]
                    for cap in caps:
                        fits = initial if cap == "R0" else fit_candidates(allowed, left, cov, supports[cap], design)
                        chosen = selections(allowed, {key: item[0] for key, item in fits.items()}, fixed_by_cap[cap], r0)
                        evaluation = {}
                        needed = {cp_id, *(identifier for selection in chosen.values() for identifier in selection.values())}
                        for identifier in sorted(needed):
                            g = lookup[identifier].matrix
                            score, b = fits[identifier]
                            received = words @ (obs.left_true @ g).T + noise
                            evaluation[identifier] = {
                                "design_conditional_ser": score,
                                "validated_resources": resources[identifier]["validation"]["passed"],
                                **operator_metrics(g, obs.left_true, b, obs.analysis, cov, config["blocks"], len(structure.active)),
                                **hard_metrics(received @ b.T, words),
                            }
                        deltas = {}
                        cp_ser = evaluation[cp_id]["ser"]
                        for family, methods in chosen.items():
                            fixed, sequential, joint = (evaluation[methods[key]] for key in
                                                        ("statistical_fixed", "sequential", "adaptive_joint"))
                            deltas[family] = {"tx_fixed_policy": cp_ser - fixed["ser"],
                                             "tx_joint_vs_cp": cp_ser - joint["ser"],
                                             "adaptive_vs_fixed": fixed["ser"] - joint["ser"],
                                             "joint_vs_sequential": sequential["ser"] - joint["ser"],
                                             "all_validated_resources": all(row["validated_resources"] for row in (fixed,sequential,joint))}
                        item = {"scenario": kind, "seed": seed, "snr_db": snr, "csi": csi, "receiver": cap,
                                "rx_only_cp_r0_minus_cap": cp_r0 - cp_ser, "cp_control": cp_id,
                                "selections": chosen, "candidate_test_metrics": evaluation, "gains": deltas}
                        outputs.append(item)
                        cells[cap].append(item)
                for cap, rows in cells.items():
                    summary = {"scenario": kind, "snr_db": snr, "csi": csi, "receiver": cap, "families": {},
                               "replication_unit": "independent OpenNTN seed" if kind in ("CH5", "CH6")
                               else "independent QPSK and noise at fixed synthetic channel law"}
                    interval_seed = config["bank_seed"] + 32 * index + 2 * snr + (csi == "observed")
                    summary["rx_only_cp_r0_minus_cap"] = paired_interval([r["rx_only_cp_r0_minus_cap"] for r in rows], interval_seed, config["bootstrap_draws"])
                    for family in rows[0]["gains"]:
                        gains = [r["gains"][family] for r in rows]
                        stats = {key: paired_interval([row[key] for row in gains], interval_seed, config["bootstrap_draws"])
                                 for key in ("tx_fixed_policy", "tx_joint_vs_cp", "adaptive_vs_fixed", "joint_vs_sequential")}
                        validated = all(row["all_validated_resources"] for row in gains)
                        stats["all_validated_resources"] = validated
                        stats["stable_tx_gain"] = validated and stats["tx_joint_vs_cp"]["ci95"][0] > config["minimum_absolute_ser_gain"]
                        stats["stable_adaptation_gain"] = validated and stats["adaptive_vs_fixed"]["ci95"][0] > config["minimum_absolute_ser_gain"]
                        summary["families"][family] = stats
                    summaries.append(summary)
        print(f"V2-C {kind}: {len(dev)} development and {len(test)} held draws", file=sys.stderr, flush=True)
    return {"upstream_commit": upstream.revision, "config": cfg, "resources": resources, "observation_records": metadata,
            "development_scores": development, "paired_cases": outputs, "summaries": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/ntn_v2/c-scan.json"))
    args = parser.parse_args()
    check_prerequisites()
    text = args.config.read_bytes()
    report = run(load_upstream(args.upstream_root), json.loads(text), args.worker)
    report["config_sha256"] = hashlib.sha256(text).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(report['paired_cases'])} paired cases; {len(report['summaries'])} cells; {args.output}")


if __name__ == "__main__":
    main()
