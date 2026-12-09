"""Confirm native T4 signals at frozen C-grid cells with CP-closed candidate sets."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.metrics import hard_metrics, proper_noise, qpsk
from ntn_v2.run_search import FAMILIES, case_noise, fit_candidates, frame, grid, left_for, resource_bank
from ntn_v2.transmitters import build_candidate

PROTOCOL = Path("research/optimization_protocol.json")
RESULTS = Path("results/ntn_v3/optimization")
WORKER = Path.home() / "waveformDesign-ntn-source/.pixi/envs/openntn21/bin/python"


def closed_bank(g0, structure, config, resources):
    allowed, checks = resource_bank(g0, structure, config, resources)
    cp = next(member for member in allowed if member.family == "T0")
    closure = {}
    for family in FAMILIES:
        member = f"{family}-CP"
        matrix = build_candidate(family, g0, structure, config["blocks"])
        closure[family] = float(np.linalg.norm(matrix - cp.matrix) / np.linalg.norm(cp.matrix))
        if closure[family] > 1e-13:
            raise RuntimeError(f"The CP control is absent from {family}")
        checks[member] = checks[cp.id]
        if family != "T0":
            allowed += (replace(cp, id=member, family=family, matrix=matrix),)
    # Screening both frozen resource ensembles is conservative and independent
    # of communication design and held-out test words.
    return tuple(m for m in allowed if checks[m.id]["validation"]["passed"]), checks, closure


def fit_frame(obs, g0, bank, config, protocol, structure, seed, snr_db, cap, design_offset):
    words = qpsk(seed + design_offset, protocol["design_words"], g0.shape[1])
    variance, covariance = case_noise(g0, obs.analysis, snr_db)
    supports = receiver_support(config["blocks"], structure.active, cap)
    fitted = fit_candidates(bank, left_for(obs, protocol["csi"]), covariance, supports, words)
    return fitted, variance, covariance


def paired_statistics(values, indices, familywise_alpha, hypotheses, threshold):
    mean_samples = np.asarray(values)[indices].mean(axis=1)
    tail = familywise_alpha / (2 * hypotheses)
    lower, upper = np.quantile(mean_samples, (tail, 1 - tail))
    verdict = "supported" if lower > threshold else "below_minimum" if upper < threshold else "inconclusive"
    return {"mean": float(np.mean(values)), "simultaneous_interval": [float(lower), float(upper)],
            "classification": verdict, "by_channel": list(values)}


def run(protocol_path, output, worker):
    raw = protocol_path.read_bytes()
    spec = json.loads(raw)
    protocol = spec["confirmation"]
    original = Path(spec["reference_config"]).read_bytes()
    config_all = json.loads(original)
    config = config_all["c"]
    upstream = load_upstream()
    structure, g0 = grid(upstream, config)
    bank, resource_checks, closure = closed_bank(g0, structure, config, config_all["resources"])
    by_id = {member.id: member for member in bank}
    cp = next(member.id for member in bank if member.family == "T0")
    kind = protocol["scenario"]
    held = range(protocol["confirmation_seed_start"],
                 protocol["confirmation_seed_start"] + protocol["confirmation_count"])
    development = range(protocol["development_seed_start"],
                        protocol["development_seed_start"] + protocol["development_count"])
    cells = [tuple(cell) for cell in protocol["cells"]]
    development_scores = {cell: [] for cell in cells}
    for seed in development:
        obs = frame(upstream, structure, config, kind, seed, worker)
        for snr, cap in cells:
            fits, _, _ = fit_frame(obs, g0, bank, config, protocol, structure, seed, snr, cap, 100000)
            development_scores[snr, cap].append({key: value[0] for key, value in fits.items()})
    fixed = {}
    for cell, rows in development_scores.items():
        means = {key: float(np.mean([row[key] for row in rows])) for key in by_id}
        fixed[cell] = {family: min(
            (member.id for member in bank if member.family == family), key=means.__getitem__
        ) for family in FAMILIES}
        fixed[cell]["global"] = min(means, key=means.__getitem__)
    all_rows = {cell: [] for cell in cells}
    representative = {}
    for seed in held:
        obs = frame(upstream, structure, config, kind, seed, worker)
        for snr, cap in cells:
            fitted, variance, covariance = fit_frame(obs, g0, bank, config, protocol, structure, seed, snr, cap, 200000)
            staged, _, _ = fit_frame(obs, g0, bank, config, protocol, structure, seed, snr, "R0", 200000)
            words = qpsk(seed + 300000, protocol["test_words"], g0.shape[1])
            raw_noise = proper_noise(seed + 400000, len(words), len(g0), variance)
            noise = raw_noise @ obs.analysis.T
            selected = {"CP": cp, "fixed_global": fixed[snr, cap]["global"]}
            for family in ("T4", "T5"):
                members = [member.id for member in bank if member.family == family]
                selected[f"{family}_fixed"] = fixed[snr, cap][family]
                selected[f"{family}_adapt"] = min(members, key=lambda k: fitted[k][0])
                selected[f"{family}_sequential"] = min(members, key=lambda k: staged[k][0])
            metrics = {}
            for label, identifier in selected.items():
                g = by_id[identifier].matrix
                b = fitted[identifier][1]
                received = words @ (obs.left_true @ g).T + noise
                metrics[label] = hard_metrics(received @ b.T, words)
            cp_r0 = hard_metrics((words @ (obs.left_true @ g0).T + noise) @ staged[cp][1].T, words)
            errors = {label: row["ser"] for label, row in metrics.items()}
            gains = {"rx_only_R0_minus_matched_CP": cp_r0["ser"] - errors["CP"]}
            for family in ("T4", "T5"):
                gains.update({
                    f"{family}_adapt_vs_CP": errors["CP"] - errors[f"{family}_adapt"],
                    f"{family}_fixed_vs_CP": errors["CP"] - errors[f"{family}_fixed"],
                    f"{family}_adapt_vs_family_fixed": errors[f"{family}_fixed"] - errors[f"{family}_adapt"],
                    f"{family}_adapt_vs_global_fixed": errors["fixed_global"] - errors[f"{family}_adapt"],
                    f"{family}_joint_vs_sequential": errors[f"{family}_sequential"] - errors[f"{family}_adapt"],
                })
            all_rows[snr, cap].append({"seed": seed, "selected": selected, "metrics": metrics, "gains": gains})
            gain = gains["T4_adapt_vs_CP"]
            for case, better in (("largest", lambda current, best: current > best),
                                 ("smallest", lambda current, best: current < best)):
                key = snr, cap, case
                if key not in representative or better(gain, representative[key][0]):
                    representative[key] = gain, seed, obs, words, raw_noise, variance, {
                        name: (by_id[selected[name]], fitted[selected[name]][1], metrics[name])
                        for name in ("CP", "T4_adapt", "T5_adapt")
                    }
        print(f"Native confirmation: {kind} seed {seed} complete", flush=True)

    rng = np.random.default_rng(protocol["bootstrap_seed"])
    indices = rng.integers(0, len(held), (protocol["bootstrap_draws"], len(held)))
    stats = []
    for (snr, cap), rows in all_rows.items():
        comparisons = {}
        for key in rows[0]["gains"]:
            confirmatory = key == f"{protocol['confirmatory_family']}_adapt_vs_CP"
            comparisons[key] = {**paired_statistics(
                [row["gains"][key] for row in rows], indices, protocol["familywise_alpha"],
                len(cells) if confirmatory else 1, protocol["minimum_gain"],
            ), "confirmatory": confirmatory}
        stats.append({"snr_db": snr, "receiver": cap, "fixed": fixed[snr, cap],
                      "comparisons": comparisons, "channels": rows})
    result = {
        "protocol_sha256": hashlib.sha256(raw).hexdigest(),
        "reference_config_sha256": hashlib.sha256(original).hexdigest(), "protocol": protocol,
        "upstream_commit": upstream.revision, "cp_relative_residual": closure,
        "allowed_ids": list(by_id), "resource_checks": resource_checks,
        "replication_unit": "independent native channel seed",
        "primary_interval": "paired percentile bootstrap with Bonferroni adjustment for the three registered T4 cells",
        "statistics": stats,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_representatives(output.parent, representative, config, structure, result)


def write_representatives(output, representative, config, structure, result):
    from audit.evidence import write_case

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for (snr, cap, case), (_, seed, obs, words, noise, variance, selected) in representative.items():
        h = obs._frame.link.channel_matrix()
        a = obs.analysis
        for label, (member, b, metrics) in selected.items():
            g = member.matrix
            received = words @ (h @ g).T + noise
            estimated = (received @ a.T) @ b.T
            name = f"optimization-confirmation-CH6-{snr}-{cap}-{case}-{label}"
            metadata = {
                "case_id": name, "generation_command": "python -m ntn_v3.optimization_confirmation",
                "code_version": commit + "+ntn_v3",
                "config_sha256": result["protocol_sha256"],
                "seeds": {"channel": seed, "words": seed + 300000, "noise": seed + 400000},
                "csi": {"condition": result["protocol"]["csi"], "channel": obs.metadata},
                "resources": result["resource_checks"][member.id], "original_metrics": metrics,
            }
            write_case(
                output / "cases" / f"{name}.npz", metadata,
                H_true=h, left_est=obs.left_est, G=g, A=a, B=b, Cn=np.float64(variance),
                x=words, n=noise, y=received, x_hat=estimated, K_eff=b @ a @ h @ g,
                symbol_index=np.repeat(np.arange(config["blocks"]), len(structure.active)),
                frequency_index=np.tile(structure.active, config["blocks"]), time_index=np.arange(len(h)),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, default=RESULTS / "native-confirmation.json")
    parser.add_argument("--worker", type=Path, default=WORKER)
    args = parser.parse_args()
    run(args.protocol, args.output, args.worker)


if __name__ == "__main__":
    main()
