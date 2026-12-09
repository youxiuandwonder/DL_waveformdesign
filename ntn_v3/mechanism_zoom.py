"""Fresh paired delay intervention at low Doppler, with stronger fixed controls."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from ntn_v2.baselines import receiver_support
from ntn_v2.metrics import ResourceGate, hard_metrics, proper_noise, qpsk
from .mechanism_boundary import draw, estimate_bank, estimated_left, grid
from .optimization_confirmation import closed_bank, paired_statistics
from .optimization_continuous import operator_metrics, write_evidence

CONFIG = Path("configs/ntn_v3/mechanism_zoom.json")
OUTPUT = Path("results/ntn_v3/mechanism_zoom")


def run(cfg, output, digest):
    origin_raw = Path(cfg["grid"]).read_bytes()
    origin = json.loads(origin_raw)
    resources = origin["resources"]
    cfg = {**origin["c"], **cfg}
    extents = cfg["delay_extent_cp"]
    scs_fraction = cfg["rms_path_doppler_over_scs"][0]
    train_seeds = range(cfg["training_seed_start"], cfg["training_seed_start"] + cfg["training_count"])
    test_seeds = range(cfg["new_paired_seed_start"], cfg["new_paired_seed_start"] + cfg["new_paired_count"])
    s, g0, a0 = grid(cfg)
    support = receiver_support(cfg["blocks"], s.active, "R4", causal=True)
    variance = float(np.linalg.norm(g0)**2 / (len(g0) * 10**(cfg["snr_db"][0]/10)))
    covariance = variance * a0 @ a0.conj().T
    raw_bank, _, _ = closed_bank(g0, s, cfg, resources)
    resource_gate = ResourceGate(g0, s, cfg["blocks"], dict(
        resources, validation_seed=cfg["resource_seed"], qpsk_frames=cfg["resource_words"]))
    bank = [m for m in raw_bank if resource_gate.check(m.matrix, "validation")["passed"]]
    matrices = [m.matrix for m in bank]
    adaptive = [i for i, m in enumerate(bank) if m.family in ("T4", "T5", "T6")]
    cp = next(i for i, m in enumerate(bank) if m.family == "T0")
    scores = []
    for extent in extents:
        scores_by_seed = []
        for seed in train_seeds:
            state = draw(cfg, g0, a0, (extent, scs_fraction), seed)
            design = qpsk(seed + 400000, cfg["design_words"], g0.shape[1])
            fit = [estimate_bank(matrices, left, design, covariance, support)
                   for left in (state["left_true"], estimated_left(state, variance))]
            scores_by_seed.append([[score for score, _ in model] for model in fit])
        scores.append(np.mean(scores_by_seed, axis=0))
    global_fixed = np.argmin(np.mean(scores, axis=0), axis=-1)
    same_fixed = np.argmin(scores, axis=-1)
    rows, extreme = [], None
    for seed in test_seeds:
        design = qpsk(seed + 100000, cfg["design_words"], g0.shape[1])
        words = qpsk(seed + 200000, cfg["score_words"], g0.shape[1])
        noise = proper_noise(seed + 300000, len(words), len(g0), variance)
        common_draw = None
        sweep = []
        for col, extent in enumerate(extents):
            state = draw(cfg, g0, a0, (extent, scs_fraction), seed)
            invariants = [state["taps"][field] for field in ("path_powers", "path_doppler_hz", "common_hz", "drift_hz_per_s")]
            if common_draw is not None and invariants != common_draw:
                raise RuntimeError("Delay intervention changed other physical controls")
            common_draw = invariants
            local_est = estimated_left(state, variance)
            models = [estimate_bank(matrices, left, design, covariance, support)
                      for left in (state["left_true"], local_est, state["old_left"])]
            optimum = [min(adaptive, key=lambda i: book[i][0]) for book in models]
            selected = {
                "cp_oracle": (cp, 0), "cp_pilot": (cp, 1),
                "fixed_same_oracle": (same_fixed[col, 0], 0), "fixed_same_pilot": (same_fixed[col, 1], 1),
                "fixed_global_oracle": (global_fixed[0], 0), "fixed_global_pilot": (global_fixed[1], 1),
                "joint_oracle": (optimum[0], 0), "pilot_shared": (optimum[1], 1), "old_tx_pilot_rx": (optimum[2], 1),
            }
            measured, operators = {}, {}
            h, a = state["h"], state["a"]
            for method, (index, csi) in selected.items():
                g, b = matrices[index], models[csi][index][1]
                recovered = ((words @ (h @ g).T + noise) @ a.T) @ b.T
                measured[method] = {**hard_metrics(recovered, words), "id": bank[index].id,
                                    **operator_metrics(h, a, g, b, variance, cfg["blocks"], len(s.active))}
                operators[method] = g, b
            contrasts = {
                "oracle_minus_global": measured["fixed_global_oracle"]["ser"] - measured["joint_oracle"]["ser"],
                "oracle_minus_same": measured["fixed_same_oracle"]["ser"] - measured["joint_oracle"]["ser"],
                "old_minus_same": measured["fixed_same_pilot"]["ser"] - measured["old_tx_pilot_rx"]["ser"],
                "old_minus_global": measured["fixed_global_pilot"]["ser"] - measured["old_tx_pilot_rx"]["ser"],
            }
            sweep.append({"extent": extent, "measured_physical": state["measured"], "metrics": measured, "contrasts": contrasts})
            if col == len(extents)-1 and (extreme is None or contrasts["oracle_minus_same"] > extreme[0]):
                extreme = contrasts["oracle_minus_same"], state, operators, local_est, words[:256], noise[:256]
        rows.append({"seed": seed, "sweep": sweep})
        if len(rows) % 6 == 0:
            print("Paired delay seeds done:", len(rows), flush=True)
    summary = {}
    differences = {}
    plan_fields = ("oracle_minus_same", "oracle_minus_global")
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = rng.integers(0, len(rows), (cfg["bootstrap_draws"], len(rows)))
    for code in rows[0]["sweep"][0]["contrasts"]:
        paired = np.array([[cell["contrasts"][code] for cell in row["sweep"]] for row in rows])
        endpoints = paired[:, -1] - paired[:, 0]
        summary[code] = []
        differences[code] = {**paired_statistics(endpoints, indices, cfg["familywise_alpha"],
                                                4 if code in plan_fields else 1, cfg["threshold"]),
                             "registered": code in plan_fields}
        for col, extent in enumerate(extents):
            confirm = col == len(extents)-1 and code in plan_fields
            summary[code].append({"extent": extent, "registered": confirm, **paired_statistics(
                paired[:, col], indices, cfg["familywise_alpha"], 4 if confirm else 1, cfg["threshold"])})
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() + "+ntn_v3"
    output.mkdir(exist_ok=True, parents=True)
    result = {"protocol": cfg, "config_sha256": digest, "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "c_grid_sha256": hashlib.sha256(origin_raw).hexdigest(), "code_version": code,
              "global_fixed": [bank[i].id for i in global_fixed],
              "same_fixed": [[bank[i].id for i in both] for both in same_fixed],
              "by_extent": summary, "paired_endpoint_effect": differences, "data": rows}
    (output / "results.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    _, state, operators, left_est, x, n = extreme
    h, a = state["h"], state["a"]
    for method in ("cp_oracle", "fixed_same_oracle", "fixed_global_oracle", "joint_oracle"):
        g, b = operators[method]
        label = f"mechanism-zoom-extreme-{method}"
        y = x @ (h @ g).T + n
        write_evidence(output, label, x, n, variance, g, a, b, h, left_est, s, cfg, {
            "case_id": label, "code_version": code, "config_sha256": digest, "seeds": {"channel": state["seed"]},
            "csi": {"condition": "oracle", **state["timeline"]},
            "resources": resource_gate.check(g, "validation"),
            "original_metrics": hard_metrics(y @ a.T @ b.T, x),
            "generation_command": "python -m ntn_v3.mechanism_zoom",
        })
    print("Registered long extent", {name: summary[name][-1]["simultaneous_interval"] for name in plan_fields}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = args.config.read_bytes()
    run(json.loads(data), args.output, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
