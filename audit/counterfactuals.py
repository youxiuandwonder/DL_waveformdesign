"""Run paired oracle ablations on the exact archived QPSK words and noise."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from .independent_reference import decisions, load_case, reconstruct


def _correction(value):
    return np.exp(-1j * np.angle(value))


def diagnose(path):
    arrays, metadata = load_case(path)
    report, terms = reconstruct(arrays)
    words = arrays["x"]
    k = terms["K_eff"]
    diagonal = k.diagonal()
    block = arrays["symbol_index"]
    desired = words * diagonal
    ici = words @ terms["ici"].T
    isi = words @ terms["isi"].T
    noise = terms["noise_out"]
    common_rotation = _correction(diagonal.sum())
    symbol_rotation = np.empty_like(diagonal)
    for index in np.unique(block):
        current = block == index
        symbol_rotation[current] = _correction(diagonal[current].sum())
    full = desired + ici + isi + noise
    named = {
        "A0_original": full,
        "A1_common_phase": full * common_rotation,
        "A2_symbol_phase": full * symbol_rotation,
        "A3_remove_ici": desired + isi + noise,
        "A4_remove_isi": desired + ici + noise,
        "A5_remove_noise": desired + ici + isi,
        "A6_remove_interference": desired + noise,
        "A7_symbol_phase_remove_interference": (desired + noise) * symbol_rotation,
    }
    factorial = []
    for correct_phase, remove_ici, remove_isi, remove_noise in product((False, True), repeat=4):
        estimate = desired.copy()
        if not remove_ici:
            estimate += ici
        if not remove_isi:
            estimate += isi
        if not remove_noise:
            estimate += noise
        if correct_phase:
            estimate *= symbol_rotation
        factorial.append({
            "correct_symbol_phase": correct_phase, "remove_ici": remove_ici,
            "remove_isi": remove_isi, "remove_noise": remove_noise,
            **decisions(estimate, words),
        })
    true_left = arrays["A"] @ arrays["H_true"]
    estimate_left = arrays.get("left_est")
    if estimate_left is None:
        estimate_left = arrays["A"] @ arrays["H_est"]
    denominator = np.vdot(estimate_left, estimate_left).real
    target = np.linalg.norm(true_left)
    fit = np.vdot(estimate_left, true_left) / denominator if denominator else None
    relative_error = float(np.linalg.norm(true_left - fit * estimate_left) / target) if fit is not None and target else None
    baseline = report["decisions"]["ser"]
    # At a conditional hard-decision tie, different contraction orders may
    # assign different classes. Archive A0 from the independently rebuilt link.
    named["A0_original"] = terms["x_hat"]
    bars = {name: decisions(estimate, words) for name, estimate in named.items()}
    return {
        "case_id": metadata["case_id"], "oracle_counterfactual": True,
        "empirical_above_random_guessing": baseline > .75,
        "best_complex_scalar_fit": {"scalar_real_imag": [float(fit.real), float(fit.imag)] if fit is not None else None,
                                    "relative_residual": relative_error},
        "ser_recovery_delta_vs_original": {name: baseline - row["ser"] for name, row in bars.items()},
        "ablations": bars,
        "paired_factorial": factorial,
        "phase": report["phase"],
        "energy_per_symbol": report["energy_per_symbol"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [diagnose(path) for path in args.cases]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

