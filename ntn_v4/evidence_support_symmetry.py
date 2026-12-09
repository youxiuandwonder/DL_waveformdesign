"""Independent algebraic and finite-QPSK controls for receiver support."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit.evidence import write_case
from audit.independent_reference import decisions, load_case, verify_case
from ntn_v4.evidence_replay import full_lmmse, require


DEFAULT = Path("results/ntn_v4")
RADII = {"R0": (0, 0), "R1": (0, 1), "R2": (0, np.inf),
         "R3": (1, 1), "R4": (1, np.inf), "R5": (np.inf, np.inf)}


def support_table(blocks, frequency, radii):
    frequency = np.searchsorted(np.unique(frequency), frequency)
    time_radius, freq_radius = radii
    return ((np.abs(blocks[:, None] - blocks) <= time_radius)
            & (np.abs(frequency[:, None] - frequency) <= freq_radius))


def compatibility(u, supports):
    # A column j of U^H contributing to row i can carry every coefficient in S_j.
    # It is admissible exactly when S_j is a subset of S_i.
    inclusion = ~np.any(supports[None, :, :] & ~supports[:, None, :], axis=-1)
    return float(np.linalg.norm(u.conj().T[~inclusion]))


def dft(size):
    indices = np.arange(size)
    return np.exp(2j * np.pi * np.outer(indices, indices) / size) / np.sqrt(size)


def score(arrays, u, support):
    a, h, x, n, cn = (arrays[k] for k in ("A", "H_true", "x", "n", "Cn"))
    g = arrays["G"] @ u
    left = a @ h
    observed = left @ g
    covariance = cn * a @ a.conj().T
    columns = [np.flatnonzero(row) for row in support]
    b = full_lmmse(observed, covariance, columns)
    k = b @ observed
    d = np.eye(len(k))
    model_mse = (np.linalg.norm(k - d) ** 2 + np.trace(b @ covariance @ b.conj().T).real) / len(k)
    y = (x @ g.T) @ h.T + n
    estimate = (y @ a.T) @ b.T
    metrics = decisions(estimate, x)
    outputs = {"G": g, "y": y, "x_hat": estimate, "K_eff": k, "B": b, "left_est": left}
    return {"unit_mse": float(model_mse), "ser": metrics["ser"],
            "symbol_errors": metrics["symbol_errors"], "symbols": metrics["symbols"]}, outputs


def case_controls(root, path):
    arrays, sidecar = load_case(path)
    blocks, bins = arrays["symbol_index"], arrays["frequency_index"]
    n = len(blocks)
    ident = np.eye(n, dtype=complex)
    block_dft = np.zeros((n, n), dtype=complex)
    for block in np.unique(blocks):
        ids = np.flatnonzero(blocks == block)
        block_dft[np.ix_(ids, ids)] = dft(len(ids))
    transforms = {"CP": ident, "block_DFT": block_dft, "frame_DFT": dft(n)}
    table = []
    source_bytes = Path(__file__).read_bytes()
    for receiver, radii in RADII.items():
        support = support_table(blocks, bins, radii)
        group_sizes = np.unique(support, axis=0, return_counts=True)[1]
        baseline, _ = score(arrays, ident, support)
        for label, u in transforms.items():
            metric, outputs = score(arrays, u, support)
            covariance_err = np.linalg.norm(outputs["G"] @ outputs["G"].conj().T
                                             - arrays["G"] @ arrays["G"].conj().T)
            group_error = compatibility(u, support)
            if group_error < 1e-12:
                require(abs(metric["unit_mse"] - baseline["unit_mse"]) < 1e-12,
                        "Compatible unitary changed the trace MSE")
            require(covariance_err < 1e-12, "Right unitary changed the transmit covariance")
            case_id = f"support-{path.stem}-{receiver}-{label}"
            outfile = root/"evidence_support_cases"/f"{case_id}.npz"
            meta = {"case_id": case_id, "code_version": sidecar["code_version"],
                    "config_sha256": sidecar["config_sha256"], "source_sha256": sha256(source_bytes).hexdigest(),
                    "seeds": sidecar["seeds"], "generation_command": "python -m ntn_v4.evidence_support_symmetry",
                    "resources": {"receiver_support": receiver, "support_sizes": support.sum(axis=1).tolist(),
                                  "resource_role": "algebraic matched-covariance intervention"},
                    "csi": {"rx": "oracle", "source_case": sidecar["case_id"]},
                    "original_metrics": decisions(outputs["x_hat"], arrays["x"])}
            write_case(outfile, meta, **outputs, **{key: arrays[key] for key in
                       ("H_true", "x", "n", "Cn", "symbol_index", "frequency_index", "A")})
            verified = verify_case(outfile)
            table.append({"source_case": sidecar["case_id"], "new_case": str(outfile), "receiver": receiver,
                          "waveform": label, "compatible_right_unitary": group_error < 1e-12,
                          "group_symmetry_dimensions_real": int(group_sizes @ group_sizes),
                          "support_closure_residual": group_error, "tx_covariance_residual": float(covariance_err),
                          **metric, "delta_mse": metric["unit_mse"] - baseline["unit_mse"],
                          "delta_ser": metric["ser"] - baseline["ser"],
                          "software_reference_verified": verified["verified"]})
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    root = args.root
    sources = ["grid00-snr20-coverage-R5", "grid17-snr10-coverage-R5", "grid29-snr10-coverage-R5"]
    outcomes = [row for name in sources for row in case_controls(root, root/"receiver_map_cases"/f"{name}.npz")]
    result = {"scope": "Three prespecified map corners, paired channel/noise/words. Algebraic waveform controls.",
              "rows": outcomes}
    (root/"evidence_support_symmetry.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(outcomes)} support-symmetry and finite-QPSK interventions", flush=True)


if __name__ == "__main__":
    main()
