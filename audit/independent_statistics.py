"""Recompute CP and fixed-waveform comparisons from integer decision counts."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def verify_native_confirmation(payload):
    protocol = payload["protocol"]
    count = protocol["confirmation_count"]
    candidates = payload["statistics"]
    lower_seed = protocol["confirmation_seed_start"]
    expected_seeds = set(range(lower_seed, lower_seed + count))
    draws = protocol["bootstrap_draws"]
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    sampled_channels = rng.integers(count, size=(draws, count))
    bootstrap_axis = np.arange(draws)
    threshold = protocol["minimum_gain"]
    target = protocol["confirmatory_family"]
    labels = {"CP": f"{target}_adapt_vs_CP",
              f"{target}_fixed": f"{target}_adapt_vs_family_fixed",
              "fixed_global": f"{target}_adapt_vs_global_fixed"}
    results = []
    for cell in candidates:
        rows = cell["channels"]
        if len(rows) != count or {row["seed"] for row in rows} != expected_seeds:
            raise ValueError("held-out channel seeds differ from the frozen protocol")
        for baseline, key in labels.items():
            gains = []
            for row in rows:
                ref = row["metrics"][baseline]
                alt = row["metrics"][f"{target}_adapt"]
                if ref["symbols"] != alt["symbols"]:
                    raise ValueError("paired methods were scored over different symbol counts")
                gains.append((ref["symbol_errors"] - alt["symbol_errors"]) / ref["symbols"])
            differences = np.array(gains)
            means = np.sort(differences[sampled_channels].mean(axis=1))
            confirmatory = baseline == "CP"
            correction = len(candidates) if confirmatory else 1
            tail = protocol["familywise_alpha"] / (2 * correction)
            bounds = np.interp(np.array([tail, 1 - tail]) * (draws - 1), bootstrap_axis, means)
            recorded = cell["comparisons"][key]
            if (np.max(abs(np.array(recorded["simultaneous_interval"]) - bounds)) > 1e-12
                    or abs(recorded["mean"] - differences.mean()) > 1e-12):
                raise ValueError(f"reported statistics disagree with archived counts for {key}")
            leave_one_out = (differences.sum() - differences) / (count - 1)
            positives = int(np.count_nonzero(differences > threshold))
            results.append({
                "snr_db": cell["snr_db"], "receiver": cell["receiver"], "comparison": key,
                "confirmatory": confirmatory, "independent_channel_count": count,
                "paired_mean": float(differences.mean()), "interval": bounds.tolist(),
                "sensitivity": {
                    "leave_one_channel_out_mean_range": [float(leave_one_out.min()), float(leave_one_out.max())],
                    "channels_above_minimum": positives,
                    "exploratory_sign_test_pvalue": binomtest(positives, count, alternative="greater").pvalue,
                },
            })
    return {"verified": True, "comparisons": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    independently_verified = verify_native_confirmation(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(independently_verified, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

