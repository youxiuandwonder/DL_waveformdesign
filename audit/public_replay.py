"""Replay the compact audit bundle with only Python, NumPy, and SciPy."""

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import runpy
import sys


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def listed_paths(root, listed):
    if not isinstance(listed, dict) or not listed:
        raise ValueError("the bundle manifest has no indexed files")
    for name, checksum in listed.items():
        rel = PurePosixPath(name)
        if (rel.is_absolute() or ".." in rel.parts or not rel.parts or
                rel.as_posix() != name or not re.fullmatch(r"[0-9a-f]{64}", checksum)):
            raise ValueError(f"invalid path or checksum in bundle manifest: {name}")
        path = root / rel
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"bundle path escapes its root: {name}")
        if not path.is_file() or digest(path) != checksum:
            raise ValueError(f"bundle SHA-256 mismatch: {name}")


def compare_recorded(observed, recorded):
    for marker in ("case_id", "verified"):
        if observed[marker] != recorded[marker]:
            raise ValueError(f"{observed['case_id']} disagrees with recorded {marker}")
    for metric in ("ser", "ber", "symbols", "symbol_errors", "confusion_matrix"):
        if observed["decisions"][metric] != recorded["decisions"][metric]:
            raise ValueError(f"{observed['case_id']} disagrees with recorded {metric}")
    for metric, actual in observed["energy_per_symbol"].items():
        if not math.isclose(actual, recorded["energy_per_symbol"][metric], rel_tol=1e-11, abs_tol=1e-13):
            raise ValueError(f"{observed['case_id']} disagrees with recorded {metric}")
    for metric in ("unit_covariance_mse", "conditioned_awgn_ser", "output_noise_trace"):
        if not math.isclose(observed[metric], recorded[metric], rel_tol=1e-11, abs_tol=1e-13):
            raise ValueError(f"{observed['case_id']} disagrees with recorded {metric}")


def replay(root):
    root = root.resolve(strict=True)
    manifest = read_json(root / "manifest.json")
    files = manifest["bundled"]
    listed_paths(root, files)
    expected_files = {"independent_reference.py", "key_cases.json", "verification_report.json"}
    if not expected_files.issubset(files):
        raise ValueError("required replay files are missing from the bundle manifest")
    reported = read_json(root / "verification_report.json")
    if not reported["verified"] or reported["failures"]:
        raise ValueError("original run had experimental audit failures")
    key_cases = read_json(root / "key_cases.json")
    if not key_cases or reported["bundled"] != len(key_cases):
        raise ValueError("case count does not match the recorded audit report")
    recorded_cases = {Path(case["file"]).name: case for case in key_cases}
    if len(recorded_cases) != len(key_cases):
        raise ValueError("duplicate case filenames in the recorded case index")
    on_disk = {path.name for path in (root / "cases").glob("*.npz")}
    if on_disk != set(recorded_cases):
        raise ValueError("the bundle contains unindexed cases or is missing recorded cases")
    for name in on_disk:
        if not {f"cases/{name}", f"cases/{Path(name).stem}.json"}.issubset(files):
            raise ValueError(f"case or sidecar absent from the bundle manifest: {name}")
    module = runpy.run_path(str(root / "independent_reference.py"))
    verify_case = module["verify_case"]
    maxima = {key: 0.0 for key in ("y", "x_hat", "K_eff")}
    for name, record in sorted(recorded_cases.items()):
        observed = verify_case(root / "cases" / name)
        compare_recorded(observed, record)
        for key in maxima:
            maxima[key] = max(maxima[key], observed["reconstruction_errors"][key]["max_abs"])
    return {
        "verified": True, "bundle_files_hashed": len(files), "cases_replayed": len(recorded_cases),
        "max_absolute_reconstruction_residual": maxima,
        "scope": "bundle integrity and raw-object replay of the compact cases",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = replay(args.bundle)
    except (ValueError, OSError, TypeError, KeyError) as error:
        report = {"verified": False, "error": str(error)}
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
