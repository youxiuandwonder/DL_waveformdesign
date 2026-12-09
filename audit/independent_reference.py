"""Reconstruct saved QPSK links using only Python, NumPy, and SciPy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr


REQUIRED = ("H_true", "G", "A", "B", "Cn", "x", "n", "y", "x_hat", "K_eff",
            "symbol_index", "frequency_index")
PROVENANCE = ("case_id", "generation_command", "code_version", "config_sha256",
              "seeds", "csi", "resources", "original_metrics")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _mean_energy(value):
    return float(np.mean(np.abs(value) ** 2))


def decisions(estimate, words):
    """Decide normalized Gray QPSK, using a positive sign on an axis tie."""
    ref_real, ref_imag = words.real >= 0, words.imag >= 0
    got_real, got_imag = estimate.real >= 0, estimate.imag >= 0
    real_errors, imag_errors = ref_real != got_real, ref_imag != got_imag
    ref_labels = 2 * ref_real + ref_imag
    got_labels = 2 * got_real + got_imag
    confusion = np.bincount((4 * ref_labels + got_labels).ravel(), minlength=16).reshape(4, 4)
    count = int(np.count_nonzero(real_errors | imag_errors))
    return {
        "ser": count / words.size,
        "ber": (np.count_nonzero(real_errors) + np.count_nonzero(imag_errors)) / (2 * words.size),
        "mse": _mean_energy(estimate - words),
        "symbols": int(words.size),
        "symbol_errors": count,
        "confusion_matrix": confusion.tolist(),
    }


def _phase(diagonal):
    resultant = diagonal.sum()
    weight = np.abs(diagonal).sum()
    return {"radians": float(np.angle(resultant)) if abs(resultant) else None,
            "concentration": float(abs(resultant) / weight) if weight else None}


def _gram_report(operator):
    gram = operator.conj().T @ operator
    offdiag = gram - np.diag(np.diag(gram))
    offdiag_energy = float(np.vdot(offdiag, offdiag).real)
    total = float(np.vdot(gram, gram).real)
    return {"offdiagonal_energy": offdiag_energy, "offdiagonal_fraction": offdiag_energy / total if total else None}


def _covariance(receiver, time_covariance, eps):
    """Independently propagate a scalar, diagonal, or full raw covariance."""
    if time_covariance.ndim < 2:
        _require(np.all(time_covariance.imag == 0) and np.all(time_covariance.real >= 0),
                 "raw scalar or diagonal Cn is not real and nonnegative")
        return (receiver * time_covariance.real) @ receiver.conj().T
    scale = float(np.max(np.abs(time_covariance)))
    tolerance = 16 * len(time_covariance) * eps * scale
    _require(np.max(np.abs(time_covariance - time_covariance.conj().T)) <= tolerance,
             "raw Cn is not Hermitian")
    _require(np.linalg.eigvalsh(time_covariance).min() >= -tolerance, "raw Cn is not positive semidefinite")
    return receiver @ time_covariance @ receiver.conj().T


def _precision(arrays):
    """Use the lowest precision present in the archived numerical arrays."""
    return max(np.finfo(value.real.dtype).eps for value in arrays.values() if value.dtype.kind in "fc")


def _compare(name, computed, archived, abs_budget, eps):
    # A forward bound scaled by the magnitudes and inner dimensions of the
    # contractions. The same bound works for cancellation and ill-conditioned
    # products, where an output-relative threshold alone would be too small.
    error = np.abs(computed - archived)
    allowed = 32 * eps * (abs_budget + np.abs(archived))
    _require(np.all(error <= allowed), f"{name} differs from independent reconstruction (max abs error {error.max():.3g})")
    return {"max_abs": float(error.max()), "max_abs_allowed": float(np.max(allowed))}


def reconstruct(arrays):
    """Compute raw time-domain and symbol-domain outputs without production imports."""
    missing = set(REQUIRED).difference(arrays)
    _require(not missing, f"missing required fields: {sorted(missing)}")
    _require("H_est" in arrays or "left_est" in arrays, "H_est or left_est is required")
    for name, array in arrays.items():
        _require(array.dtype.kind in "biufc" and np.isfinite(array).all(), f"{name} is not finite numeric data")
    h, g, a, b = (arrays[name] for name in ("H_true", "G", "A", "B"))
    x, n, y, xhat, saved_k = (arrays[name] for name in ("x", "n", "y", "x_hat", "K_eff"))
    _require(all(array.ndim == 2 and array.size for array in (h, g, a, b, x)), "invalid operator or x dimensions")
    tx, symbols = g.shape
    rx, analysis = h.shape[0], a.shape[0]
    words = x.shape[0]
    _require(h.shape == (rx, tx) and a.shape == (analysis, rx) and b.shape == (symbols, analysis),
             "H_true, G, A, B dimensions disagree")
    _require(x.shape == xhat.shape == (words, symbols), "x or x_hat dimensions disagree")
    _require(y.shape == n.shape == (words, rx), "n and y must use the raw receiver time domain")
    _require(saved_k.shape == (symbols, symbols), "K_eff dimensions disagree")
    if "H_est" in arrays:
        _require(arrays["H_est"].shape == h.shape, "H_est dimensions disagree")
    if "left_est" in arrays:
        _require(arrays["left_est"].shape == (analysis, tx), "left_est dimensions disagree")
    for name in ("symbol_index", "frequency_index"):
        _require(arrays[name].shape == (symbols,) and arrays[name].dtype.kind in "iu", f"invalid {name}")
    if "time_index" in arrays:
        time = arrays["time_index"]
        _require(time.shape == (rx,) and np.all(time[1:] > time[:-1]), "invalid raw reception time index")
    block = arrays["symbol_index"]
    pairs = np.column_stack((block, arrays["frequency_index"]))
    _require(len(np.unique(pairs, axis=0)) == symbols, "duplicated time-frequency symbol index")
    cn = arrays["Cn"]
    _require(cn.shape in ((), (rx,), (rx, rx)), "invalid raw covariance dimensions")
    eps = _precision(arrays)
    axis = np.sqrt(.5)
    _require(np.all(np.abs(np.abs(x.real) - axis) <= 8 * eps)
             and np.all(np.abs(np.abs(x.imag) - axis) <= 8 * eps), "x is not normalized QPSK")
    # Accumulate with at least double precision and a different contraction
    # order from the original matrix-chain link used by the experiments.
    h, g, a, b, x, n = map(lambda array: array.astype(np.complex128, copy=False), (h, g, a, b, x, n))
    sent = x @ g.T
    y_rebuilt = sent @ h.T + n
    x_rebuilt = (y_rebuilt @ a.T) @ b.T
    propagated = h @ g
    observed = a @ propagated
    k = b @ observed
    receiver = b @ a
    noise_out = (n @ a.T) @ b.T
    covariance = _covariance(receiver, cn, eps)
    dimensions = tx + rx + analysis + symbols
    y_budget = (np.abs(x) @ np.abs(g).T) @ np.abs(h).T + np.abs(n)
    x_budget = (y_budget @ np.abs(a).T) @ np.abs(b).T
    k_budget = (np.abs(b) @ np.abs(a)) @ (np.abs(h) @ np.abs(g))
    checks = {
        "y": _compare("y", y_rebuilt, y, dimensions * y_budget, eps),
        "x_hat": _compare("x_hat", x_rebuilt, xhat, dimensions * x_budget, eps),
        "K_eff": _compare("K_eff", k, saved_k, dimensions * k_budget, eps),
    }
    same_block = block[:, None] == block[None, :]
    diagonal = np.diag(k).copy()
    ici = k * same_block - np.diag(diagonal)
    isi = k * ~same_block
    components = {
        "desired_energy": _mean_energy(diagonal),
        "diagonal_mismatch": _mean_energy(diagonal - 1),
        "ici_energy": float(np.vdot(ici, ici).real / symbols),
        "isi_energy": float(np.vdot(isi, isi).real / symbols),
        "noise_energy": float(np.trace(covariance).real / symbols),
    }
    mse = sum(components[name] for name in ("diagonal_mismatch", "ici_energy", "isi_energy", "noise_energy"))
    full = float(np.linalg.norm(k - np.eye(symbols)) ** 2 / symbols + components["noise_energy"])
    _require(abs(mse - full) <= 32 * eps * symbols * max(mse, full, eps), "MSE energy identity failed")
    predicted = x @ k.T
    standard_deviation = np.sqrt(np.maximum(np.diag(covariance).real, 0) / 2)
    success_real = (predicted.real >= 0) == (x.real >= 0)
    success_imag = (predicted.imag >= 0) == (x.imag >= 0)
    nonzero = standard_deviation > 0
    p_real, p_imag = success_real.astype(float), success_imag.astype(float)
    p_real[:, nonzero] = ndtr(predicted.real[:, nonzero] * np.sign(x.real[:, nonzero]) / standard_deviation[nonzero])
    p_imag[:, nonzero] = ndtr(predicted.imag[:, nonzero] * np.sign(x.imag[:, nonzero]) / standard_deviation[nonzero])
    phase = {
        "common": _phase(diagonal),
        "by_block": {str(index): _phase(diagonal[block == index]) for index in np.unique(block)},
        "diagonal_radians": np.angle(diagonal).tolist(),
        "diagonal_magnitudes": np.abs(diagonal).tolist(),
    }
    report = {
        "reconstruction_errors": checks,
        "decisions": decisions(x_rebuilt, x),
        "symbol_decision_margins": {
            "real_axis_minimum": float(np.min(np.abs(x_rebuilt.real))),
            "imag_axis_minimum": float(np.min(np.abs(x_rebuilt.imag))),
        },
        "energy_per_symbol": components,
        "unit_covariance_mse": mse,
        "conditioned_awgn_ser": float(np.mean(1 - p_real * p_imag)),
        "output_noise_trace": float(np.trace(covariance).real),
        "output_noise_variance": np.diag(covariance).real.tolist(),
        "observed_noise_energy": _mean_energy(noise_out),
        "orthogonality": {
            "tx": _gram_report(g), "post_channel": _gram_report(propagated),
            "post_analysis": _gram_report(observed), "effective": {
                "offdiagonal_energy": float(np.vdot(ici, ici).real + np.vdot(isi, isi).real),
            },
        },
        "phase": phase,
    }
    return report, {"K_eff": k, "output_covariance": covariance, "x_hat": x_rebuilt,
                    "noise_out": noise_out, "ici": ici, "isi": isi}


def load_case(path, require_digest=True):
    """Load a verified case. Copier workflows can supply an equivalent manifest."""
    path = Path(path)
    manifest_path = path.with_suffix(".json")
    _require(manifest_path.is_file() or not require_digest, "missing case SHA-256 manifest")
    manifest = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _require(digest == manifest.get("sha256") and manifest.get("file") == path.name,
                 "SHA-256 manifest mismatch")
    with np.load(path, allow_pickle=False) as package:
        _require("metadata_json" in package, "missing metadata_json")
        archived_metadata = package["metadata_json"]
        _require(archived_metadata.shape == () and archived_metadata.dtype.kind == "U", "invalid metadata_json")
        metadata = json.loads(archived_metadata.item())
        arrays = {key: package[key] for key in package.files if key != "metadata_json"}
    _require(metadata.get("schema_version") == 1, "unsupported case schema version")
    _require(not set(PROVENANCE).difference(metadata), "incomplete case provenance")
    index = {key: {"shape": list(value.shape), "dtype": value.dtype.name} for key, value in arrays.items()}
    _require(metadata.get("arrays") == index, "array dimensions or precision contradict metadata")
    if manifest is not None:
        _require(metadata == {key: val for key, val in manifest.items() if key not in {"file", "sha256"}},
                 "internal metadata contradicts case manifest")
    return arrays, metadata


def verify_case(path, require_digest=True):
    arrays, metadata = load_case(path, require_digest=require_digest)
    report, _ = reconstruct(arrays)
    original = metadata["original_metrics"]
    _require(isinstance(original, dict) and {"ser", "ber", "mse"}.issubset(original),
             "original SER, BER and MSE are required for cross-check")
    for name in ("ser", "ber", "symbols", "symbol_errors"):
        if name in original:
            _require(original[name] == report["decisions"][name], f"original {name} differs from reconstruction")
    eps = _precision(arrays)
    _compare("original mse", np.asarray(report["decisions"]["mse"]), np.asarray(original["mse"]), 1, eps)
    return {"case_id": metadata["case_id"], "file": str(path), **report, "verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path, help="case .npz files with sibling SHA-256 manifests")
    parser.add_argument("--output", type=Path, help="write results to JSON")
    args = parser.parse_args()
    results = []
    for path in args.cases:
        try:
            results.append(verify_case(path))
        except (ValueError, OSError, TypeError, KeyError, np.linalg.LinAlgError) as error:
            results.append({"file": str(path), "verified": False, "error": str(error)})
    verification = {"cases": results, "verified": all(case["verified"] for case in results)}
    result = json.dumps(verification, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
    return 0 if verification["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

