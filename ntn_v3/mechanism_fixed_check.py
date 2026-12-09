"""Fresh comparison against a fixed waveform trained on labelled channel outcomes."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np

from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.metrics import ResourceGate, conditioned_ser, hard_metrics, proper_noise, qpsk
from .mechanism_boundary import draw, estimate_bank, estimated_left, grid
from .optimization_confirmation import closed_bank
from .optimization_continuous import operator_metrics, write_evidence

CONFIG = Path("configs/ntn_v3/mechanism_fixed_check.json")
OUTPUT = Path("results/ntn_v3/mechanism_fixed_check")


def run(spec, output, digest):
    boundary_raw = Path(spec["boundary_config"]).read_bytes()
    boundary = json.loads(boundary_raw)
    raw_grid = Path(boundary["grid"]).read_bytes()
    config = json.loads(raw_grid)
    cfg = {**config["c"], **boundary}
    structure, g0, a0 = grid(cfg)
    resource_config = config["resources"]
    base_bank, checks, closure = closed_bank(g0, structure, cfg, resource_config)
    gate = ResourceGate(g0, structure, cfg["blocks"], dict(
        resource_config, validation_seed=spec["resource_seed"], qpsk_frames=cfg["resource_words"]))
    bank = [member for member in base_bank if gate.check(member.matrix, "validation")["passed"]]
    matrices = [item.matrix for item in bank]
    cp = next(i for i, item in enumerate(bank) if item.family == "T0")
    options = {group: [i for i, member in enumerate(bank) if member.family in families]
               for group, families in (("T4", ("T4",)), ("joint", ("T4", "T5", "T6")))}
    physical = list(itertools.product(cfg["delay_extent_cp"], cfg["rms_path_doppler_over_scs"]))
    support = {cap: receiver_support(cfg["blocks"], structure.active, cap.rstrip("c"), causal=cap.endswith("c"))
               for cap in spec["caps"]}
    variance = float(np.linalg.norm(g0)**2 / (len(g0) * 10**(spec["snr_db"]/10)))
    covariance = variance * a0 @ a0.conj().T
    fit_samples = {cap: [] for cap in support}
    for i, target in enumerate(physical):
        for j in range(spec["development_count_per_cell"]):
            seed = spec["development_start"] + i*100 + j
            state = draw(cfg, g0, a0, target, seed)
            observed = estimated_left(state, variance)
            words = qpsk(seed + 100000, spec["design_words"], g0.shape[1])
            for cap, supports in support.items():
                fitted = estimate_bank(matrices, observed, words, covariance, supports)
                estimates = []
                for index, (plugin, b) in enumerate(fitted):
                    actual = conditioned_ser(b @ state["left_true"] @ matrices[index],
                                             b @ covariance @ b.conj().T, words)
                    estimates.append([plugin, actual])
                fit_samples[cap].append(estimates)
    fixed = {}
    for cap, rows in fit_samples.items():
        means = np.mean(rows, axis=0)
        fixed[cap] = {"fixed_global_plugin": int(np.argmin(means[:, 0])),
                      "fixed_global_labelled": int(np.argmin(means[:, 1])),
                      "fixed_T4_labelled": min(options["T4"], key=lambda i: means[i, 1])}
    print("Frozen fixed candidates", {cap: {k: bank[i].id for k, i in row.items()} for cap, row in fixed.items()}, flush=True)
    rows, noteworthy = [], {}
    for i, target in enumerate(physical):
        for j in range(spec["assessment_count_per_cell"]):
            seed = spec["assessment_start"] + i*100 + j
            state = draw(cfg, g0, a0, target, seed)
            observed = estimated_left(state, variance)
            words = qpsk(seed + 200000, spec["design_words"], g0.shape[1])
            score_words = qpsk(seed + 300000, spec["score_words"], g0.shape[1])
            noise = proper_noise(seed + 400000, len(score_words), len(g0), variance)
            h, a = state["h"], state["a"]
            for cap, supports in support.items():
                outdated = estimate_bank(matrices, state["old_left"], words, covariance, supports)
                selected = {"cp": cp, **fixed[cap],
                            "T4_lagged": min(options["T4"], key=lambda idx: outdated[idx][0]),
                            "union_lagged": min(options["joint"], key=lambda idx: outdated[idx][0])}
                metrics, methods = {}, {}
                for key, index in selected.items():
                    g = matrices[index]
                    b = fit_lmmse(observed @ g, covariance, supports)
                    y = score_words @ (h @ g).T + noise
                    metrics[key] = {**hard_metrics(y @ a.T @ b.T, score_words), "id": bank[index].id,
                                    **operator_metrics(h, a, g, b, variance, cfg["blocks"], len(structure.active))}
                    methods[key] = g, b
                differences = {
                    "T4_lagged_minus_global_labelled": metrics["fixed_global_labelled"]["ser"] - metrics["T4_lagged"]["ser"],
                    "T4_lagged_minus_global_plugin": metrics["fixed_global_plugin"]["ser"] - metrics["T4_lagged"]["ser"],
                    "T4_lagged_minus_family_fixed": metrics["fixed_T4_labelled"]["ser"] - metrics["T4_lagged"]["ser"],
                    "union_lagged_minus_global_labelled": metrics["fixed_global_labelled"]["ser"] - metrics["union_lagged"]["ser"],
                    "global_labelled_minus_plugin": metrics["fixed_global_plugin"]["ser"] - metrics["fixed_global_labelled"]["ser"],
                }
                row = {"seed": seed, "cell": i, "cap": cap, "target": target,
                       "measured": state["measured"], "metrics": metrics, "differences": differences}
                rows.append(row)
                value = differences["T4_lagged_minus_global_labelled"]
                if cap not in noteworthy or value < noteworthy[cap][0]:
                    noteworthy[cap] = value, row, state, observed, methods, score_words[:256], noise[:256]
        print("Fixed-baseline challenge", target, "complete", flush=True)
    rng = np.random.default_rng(spec["bootstrap_seed"])
    n = spec["assessment_count_per_cell"]
    boot = rng.integers(0, n, (len(physical), spec["bootstrap_draws"], n))
    summary = {}
    for cap in support:
        summary[cap] = {}
        for contrast in rows[0]["differences"]:
            estimates = np.array([[r["differences"][contrast] for r in rows if r["cap"] == cap and r["cell"] == i]
                                  for i in range(len(physical))])
            simultaneous = contrast == "T4_lagged_minus_global_labelled"
            tail = .0125 if simultaneous else .025
            draws = estimates[np.arange(len(physical))[:, None, None], boot].mean(axis=(0, 2))
            summary[cap][contrast] = {"mean": float(estimates.mean()), "ci95": np.quantile(draws, [tail, 1-tail]).tolist(),
                                     "registered": simultaneous, "means_by_cell": estimates.mean(axis=1).tolist()}
    output.mkdir(exist_ok=True, parents=True)
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() + "+ntn_v3"
    report = {"protocol": spec, "sha256": digest, "boundary_sha256": hashlib.sha256(boundary_raw).hexdigest(),
              "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "code_version": code, "cp_closure": closure,
              "fixed": {cap: {label: bank[index].id for label, index in methods.items()} for cap, methods in fixed.items()},
              "summary": summary, "data": rows}
    (output / "results.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    for cap, (_, row, state, observed, methods, x, n) in noteworthy.items():
        h, a = state["h"], state["a"]
        for label in ("fixed_global_labelled", "T4_lagged"):
            g, b = methods[label]
            y = x @ (h @ g).T + n
            case_id = f"mechanism-fixed-check-{cap}-{label}"
            write_evidence(output, case_id, x, n, variance, g, a, b, h, observed, structure, cfg, {
                "case_id": case_id, "generation_command": "python -m ntn_v3.mechanism_fixed_check",
                "code_version": code, "config_sha256": digest, "seeds": {"channel": row["seed"]},
                "csi": {**state["timeline"], "candidate_policy": label},
                "resources": checks[row["metrics"][label]["id"]],
                "original_metrics": hard_metrics(y @ a.T @ b.T, x),
            })
    print("Registered", {cap: s["T4_lagged_minus_global_labelled"] for cap, s in summary.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = args.config.read_bytes()
    run(json.loads(data), args.output, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
