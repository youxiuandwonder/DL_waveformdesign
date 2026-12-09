"""Test fixed-covariance invariance and QPSK coordinate effects on paired cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from .independent_reference import decisions, load_case, reconstruct


def compare(cp_path, alternative_path):
    cp, cp_meta = load_case(cp_path)
    alt, alt_meta = load_case(alternative_path)
    for name in ("H_true", "A", "Cn", "x", "n", "symbol_index", "frequency_index"):
        if not np.array_equal(cp[name], alt[name]):
            raise ValueError(f"paired physical control differs in {name}")
    baseline_report, baseline = reconstruct(cp)
    alternative_report, alternative = reconstruct(alt)
    g0, g1 = cp["G"], alt["G"]
    u, _, rank, _ = np.linalg.lstsq(g0, g1, rcond=None)
    if rank != g0.shape[1]:
        raise ValueError("reference transmitter columns are linearly dependent")
    eye = np.eye(len(u))
    covariance0, covariance1 = g0 @ g0.conj().T, g1 @ g1.conj().T
    same_block = cp["symbol_index"][:, None] == cp["symbol_index"][None, :]
    relevant = {
        "right_transform_residual": float(np.linalg.norm(g1 - g0 @ u) / np.linalg.norm(g1)),
        "unitarity_residual": float(np.linalg.norm(u.conj().T @ u - eye) / np.linalg.norm(eye)),
        "cross_block_right_transform_residual": float(np.linalg.norm(u[~same_block]) / np.linalg.norm(u)),
        "tx_covariance_relative_residual": float(np.linalg.norm(covariance1 - covariance0) / np.linalg.norm(covariance0)),
        "receiver_equivariance_residual": float(np.linalg.norm(alt["B"] - u.conj().T @ cp["B"]) / np.linalg.norm(alt["B"])),
    }
    # Change coordinates on the alternative's inputs and outputs, including
    # noise in its actual observation domain. This is not a QPSK reshaping
    # proposal because the intervened coordinates need not be in the alphabet.
    x, n, a, h = (cp[name] for name in ("x", "n", "A", "H_true"))
    rotated_words = x @ u.conj()
    same_physical_signal = rotated_words @ (h @ g1).T
    decoded = ((same_physical_signal + n) @ a.T @ alt["B"].T) @ u.T
    return {
        "cp": cp_meta["case_id"], "alternative": alt_meta["case_id"],
        "invariance_residuals": relevant,
        "unit_covariance_mse": {"cp": baseline_report["unit_covariance_mse"],
                                "alternative": alternative_report["unit_covariance_mse"]},
        "archived_fixed_alphabet_ser": {"cp": baseline_report["decisions"]["ser"],
                                        "alternative": alternative_report["decisions"]["ser"]},
        "rotated_coordinate_negative_control": {
            "tx_signal_max_abs_difference": float(np.max(abs(rotated_words @ g1.T - x @ g0.T))),
            "soft_decision_max_abs_difference_from_cp": float(np.max(abs(decoded - baseline["x_hat"]))),
            "ser_in_original_cp_coordinates": decisions(decoded, x)["ser"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True, metavar=("CP", "ALTERNATIVE"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    comparisons = [compare(*row) for row in args.pair]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(comparisons, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

