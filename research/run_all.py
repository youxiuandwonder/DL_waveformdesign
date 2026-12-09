"""Run the V3 experiments and build an independently readable audit package."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy

from audit.anomalies import analyze
from audit.energy_only_bound import analyze as energy_bound
from audit.tracking_reference import reconstruct as reconstruct_tracking
from audit.independent_reference import load_case, verify_case
from audit.public_replay import replay
from audit.phase4_statistics import verify as verify_phase4
from audit.independent_statistics import verify_native_confirmation

ROOT = Path("results/ntn_v3")
BUNDLE = Path("audit_bundle")
STATUS = ROOT / "run_state"
TESTS = ["-m", "unittest", "discover", "-s", "tests"]
def case_patterns(prefix):
    return [f"{prefix}.{suffix}" for suffix in ("npz", "json")]


STUDIES = {
    "legacy_math": (TESTS, []),
    "channels_synthetic": (["-m", "ntn_v3.channel_study", "--family", "synthetic"],
                           ["channels/synthetic-*.json", "channels/synthetic-*.ledger",
                            *case_patterns("cases/channel-710*")]),
    "channels_native": (["-m", "ntn_v3.channel_study", "--family", "native"],
                        ["channels/native-*.json", "channels/native-*.ledger",
                         *case_patterns("cases/channel-720*")]),
    "causal_tracking": (["-m", "ntn_v3.channel_tracking"], ["tracking.json", *case_patterns("cases/tracking-*")]),
    "aging": (["-m", "ntn_v3.aging"], ["aging/summary.json", *case_patterns("aging/cases/*")]),
    "v1_replay": (["-m", "ntn_v3.replay_v1"], ["v1-*.json", *case_patterns("cases/v1-*")]),
    "transmit_optimization": (["-m", "ntn_v3.optimization_continuous"],
                              ["optimization/continuous.json",
                               *case_patterns("optimization/cases/optimization-CH*")]),
    "native_confirmation": (["-m", "ntn_v3.optimization_confirmation"],
                            ["optimization/native-confirmation.json",
                             *case_patterns("optimization/cases/optimization-confirmation-*")]),
    "ser_optimization": (["-m", "ntn_v3.optimization_ser"],
                         ["optimization/ser-objective.json", *case_patterns("optimization/cases/optimization-SER-*")]),
}
EXTENSION_STUDIES = {
    "aging_extension": (["-m", "ntn_v3.aging_extension"],
                        ["aging_extension/confirmation.json", "aging_extension/development.json",
                         "aging_extension/verification.json", *case_patterns("aging_extension/cases/*")]),
    "mechanism_boundary": (["-m", "ntn_v3.mechanism_boundary"],
                           ["mechanism_boundary/results.json", *case_patterns("mechanism_boundary/cases/*")]),
    "mechanism_zoom": (["-m", "ntn_v3.mechanism_zoom"],
                       ["mechanism_zoom/results.json", *case_patterns("mechanism_zoom/cases/*")]),
    "mechanism_fixed_check": (["-m", "ntn_v3.mechanism_fixed_check"],
                              ["mechanism_fixed_check/results.json", *case_patterns("mechanism_fixed_check/cases/*")]),
    "mechanism_native": (["-m", "ntn_v3.mechanism_native"],
                         ["mechanism_native/results.json", *case_patterns("mechanism_native/cases/*")]),
    "public_native": (["-m", "ntn_v3.public_native_checks", "--compare-legacy"], ["optimization/public-native.json"]),
    "public_link": (["-m", "ntn_v3.public_link"], ["public_link/summary.json", *case_patterns("public_link/cases/*")]),
    "orbit_geometry": (["-m", "ntn_v3.orbit_geometry"], ["orbit_geometry.json"]),
}
FOLLOWUP_STUDIES = {
    "aging_controls": (["-m", "ntn_v3.aging_checks"],
                       ["aging/verification_controls.json", "aging/constellations.png"]),
    "optimization_adversarial": (["-m", "ntn_v3.optimization_adversarial"], ["optimization/adversarial-resource.json"]),
    "payload_phase": (["-m", "ntn_v3.payload_phase"],
                      ["payload_phase/results.json", *case_patterns("payload_phase/cases/*")]),
    "orthogonality": (["-m", "ntn_v3.orthogonality_controls"],
                      ["orthogonality/results.json", *case_patterns("orthogonality/cases/*")]),
    "optimization_repair": (["-m", "ntn_v3.optimization_repair"],
                            ["optimization/population-oob-repair.json",
                             *case_patterns("optimization/cases/optimization-repaired-*")]),
}


def hash_file(path):
    with path.open("rb") as stream:
        import hashlib
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def study_sources(command):
    paths = [Path("audit/evidence.py")]
    if command == TESTS:
        paths += sorted(Path("tests").glob("*.py"))
        paths += sorted(Path("audit").glob("*.py"))
        for package in ("ntn", "ntn_v2", "ntn_v3"):
            paths += sorted(Path(package).glob("*.py"))
    else:
        module = command[1].split(".")[1]
        paths.append(Path("ntn_v3") / f"{module}.py")
        if module in ("channel_study", "channel_tracking"):
            paths.append(Path("configs/ntn_v3/channel.json"))
        if module == "channel_tracking":
            paths.extend((Path("configs/ntn_v3/tracking.json"), Path("ntn_v3/channel_study.py")))
        if module == "aging_extension":
            paths.append(Path("research/aging_extension_protocol.json"))
        if module.startswith("mechanism"):
            paths += sorted(Path("configs/ntn_v3").glob("mechanism_*.json"))
            paths += sorted(Path("ntn_v3").glob("mechanism_*.py"))
            paths += sorted(Path("ntn_v3").glob("optimization_*.py"))
        if module.startswith("public_"):
            paths.extend((Path("configs/ntn_v3/public_native.json"), Path("ntn_v3/openntn_public.py"),
                          Path("ntn_v3/public_native_checks.py"), Path("ntn_v3/channel_study.py"),
                          Path("ntn_v3/channel_tracking.py")))
        if module == "payload_phase":
            paths.append(Path("audit/independent_reference.py"))
        if module == "orthogonality_controls":
            paths.extend((Path("configs/ntn_v3/orthogonality.json"), Path("audit/independent_reference.py")))
        if module == "orbit_geometry":
            paths.append(Path("configs/ntn_v3/orbit_geometry.json"))
        if module == "aging_checks":
            paths.extend((Path("audit/independent_reference.py"), Path("audit/counterfactuals.py")))
        if module.startswith("aging"):
            paths.extend((Path("ntn_v3/aging.py"), Path("ntn_v3/aging_native.py"), Path("research/aging_protocol.json"),
                          Path("results/ntn_v2/aging.json")))
        if module.startswith("optimization"):
            paths += sorted(Path("ntn_v3").glob("optimization_*.py"))
            paths += sorted(Path("research").glob("optimization*_protocol.json"))
        if module == "replay_v1":
            paths.extend((Path("results/ntn-hypernetwork.json"), Path("results/ntn-hypernetwork.pt")))
        for package in ("ntn", "ntn_v2"):
            paths += sorted(Path(package).glob("*.py"))
        paths += sorted(Path("configs/ntn_v2").glob("*.json"))
    paths.append(Path("pixi.lock"))
    return sorted(set(paths))


def run_study(name, command, patterns):
    state = STATUS / f"{name}.json"
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inputs = {str(p): hash_file(p) for p in study_sources(command)}
    dependencies = {
        "aging_controls": ["aging/summary.json"],
        "optimization_adversarial": ["optimization/native-confirmation.json", "optimization/continuous.json",
                                     "optimization/ser-objective.json"],
        "optimization_repair": ["optimization/continuous.json", "optimization/adversarial-resource.json"],
    }
    inputs.update({str(ROOT/p): hash_file(ROOT/p) for p in dependencies.get(name, ())})
    if name == "payload_phase":
        for p in sorted((ROOT/"cases").glob("tracking-*-joint_frequency_wiener_robust.npz")):
            inputs[str(p)] = hash_file(p)
    if name == "orthogonality":
        for p in sorted((ROOT/"optimization/cases").glob("optimization-confirmation-*.npz")):
            inputs[str(p)] = hash_file(p)
    public = name in ("public_native", "public_link")
    executable = os.environ.get("OPENNTN_PYTHON", str(
        Path.home()/"waveformDesign-ntn-source/.pixi/envs/openntn21/bin/python")) if public else sys.executable
    signature = sha256(json.dumps([command, patterns, executable, code, inputs, np.__version__, scipy.__version__],
                                  sort_keys=True).encode()).hexdigest()
    try:
        prior = read_json(state)
    except (OSError, ValueError):
        prior = {}
    existing = {str(p) for pattern in patterns for p in ROOT.glob(pattern)}
    if prior.get("status") == "passed" and prior.get("input_signature") == signature:
        expected = prior.get("output_hashes", {})
        if existing == set(expected) and all(hash_file(Path(p)) == d for p, d in expected.items()):
            print(f"{name}: verified cached outputs", flush=True)
            return prior
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    started = time.time()
    logfile = STATUS / f"{name}.log"
    with logfile.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run([executable, "-B", *command], env=env, stdout=log, stderr=log)
            rc = result.returncode
        except OSError as error:
            log.write(str(error) + "\n")
            rc = 127
    outputs = {str(p): hash_file(p) for pattern in patterns for p in sorted(ROOT.glob(pattern))}
    missing = [pattern for pattern in patterns if not any(ROOT.glob(pattern))]
    snapshot = dict(status="passed" if rc == 0 and not missing else "failed", command=command,
                    input_signature=signature, inputs=inputs, output_hashes=outputs,
                    code_version=code, started_utc_epoch=started, elapsed_s=time.time()-started,
                    log=str(logfile), returncode=rc, missing_outputs=missing)
    write_json(state, snapshot)
    print(f"{name}: {snapshot['status']}", flush=True)
    return snapshot


def describe_channels():
    report = {}
    for family in ("native", "synthetic"):
        cases = [read_json(p) for p in sorted((ROOT / "channels").glob(f"{family}-*.json"))]
        if not cases:
            continue
        ambiguity = cases[0]["sample_rate_hz"] / read_json(Path("configs/ntn_v3/channel.json"))["pilot_period"]
        def wrap(v):
            return (v + ambiguity / 2) % ambiguity - ambiguity / 2
        focus = [c["draws"]["10:180"] for c in cases]
        bias = [abs(wrap(item["noiseless_repeat_bias_hz"])) for item in focus]
        noise = [abs(wrap(item["additive_noise_increment_hz"])) for item in focus]
        alias = [dict(seed=c["seed"], snr_residual=key, raw_increment_hz=row["additive_noise_increment_hz"],
                      wrapped_increment_hz=wrap(row["additive_noise_increment_hz"]),
                      ambiguity_branch_jump=int(round((row["additive_noise_increment_hz"] -
                                        wrap(row["additive_noise_increment_hz"])) / ambiguity)))
                 for c in cases for key, row in c["draws"].items()
                 if abs(row["additive_noise_increment_hz"]) > ambiguity / 2]
        report[family] = dict(independent_channels=len(cases),
            focus="exploratory, SNR 10 dB and nominal offset +180 Hz",
            mean_ser={k: float(np.mean([item["methods"][k]["ser"] for item in focus]))
                      for k in focus[0]["methods"]},
            measured_doppler_scs=[min(c["rho_nu_measured"] for c in cases),
                                  max(c["rho_nu_measured"] for c in cases)],
            delay_extent_cp=[min(c["path_max_over_cp"] for c in cases),
                             max(c["path_max_over_cp"] for c in cases)],
            median_absolute_wrapped_clean_repeat_bias_hz=float(np.median(bias)),
            median_absolute_wrapped_noise_increment_hz=float(np.median(noise)),
            ambiguity_interval_hz=ambiguity, ambiguity_branch_jumps=alias,
            distinct_tap_hashes=len(set(c["trace_sha256_complex128"] for c in cases)))
    return report


def verify_and_copy_phase4(bundle):
    native = read_json(ROOT/"mechanism_native/results.json")
    lagged = read_json(ROOT/"mechanism_fixed_check/results.json")
    confirmed = verify_phase4(native, lagged)

    def only_counts(record, methods):
        keys = ("symbols", "symbol_errors")
        return {**{k:v for k,v in record.items() if k in ("seed","csi","cell","cap")},
                "metrics": {method: {k:record["metrics"][method][k] for k in keys} for method in methods}}

    native_counts = {"config": native["config"], "stats": native["stats"],
        "results": [only_counts(row, ("T5_sequential", "T5_joint")) for row in native["results"]
                    if (row["csi"],row["cap"]) == ("oracle","R4")]}
    lagged_counts = {"protocol": lagged["protocol"], "summary": lagged["summary"],
        "data": [only_counts(row, ("fixed_global_labelled","T4_lagged")) for row in lagged["data"]]}
    write_json(bundle/"phase4_native_counts.json", native_counts)
    write_json(bundle/"phase4_synthetic_counts.json", lagged_counts)
    write_json(bundle/"phase4_statistical_replay.json", confirmed)
    shutil.copyfile("audit/phase4_statistics.py", bundle/"phase4_statistics.py")


def assemble_bundle(bundle):
    from collections import Counter

    bundle.mkdir(exist_ok=True)
    reports = []
    for path in sorted(ROOT.rglob("cases/*.npz")):
        try:
            reports.append(verify_case(path))
        except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
            reports.append(dict(file=str(path), verified=False, error=str(error)))
    if not reports:
        raise RuntimeError("No numerical cases to audit")
    selected = []
    groups = Counter()
    for report in reports:
        if not report["verified"]:
            continue
        archive = Path(report["file"])
        stem = archive.stem
        relative = archive.relative_to(ROOT)
        if relative.parts[0] == "payload_phase":
            group, limit = "payload-phase", 3
        elif stem.startswith("tracking-"):
            group, limit = "tracking", 6
        elif stem.startswith("v1-"):
            group, limit = "v1", 12
        elif stem.startswith("channel-"):
            group, limit = "channel", 6
        elif relative.parts[0] == "aging":
            group = "aging-extreme" if report["decisions"]["ser"] > .76 else "aging-control"
            limit = 7
        elif relative.parts[0] == "orthogonality":
            group, limit = "orthogonality", 3
        elif relative.parts[0] == "public_link":
            group, limit = "public-link", 8
        elif relative.parts[0] == "aging_extension":
            group, limit = "aging-extension", 2
        elif relative.parts[0].startswith("mechanism_"):
            group, limit = relative.parts[0], 3
        elif "-repaired-" in stem:
            group, limit = "resource-repair", 3
        elif "-confirmation-" in stem:
            group, limit = "native-confirmation", 8
        else:
            group, limit = "optimization", 6
        if groups[group] < limit:
            selected.append(archive)
            groups[group] += 1
    examples = bundle / "cases"
    examples.mkdir(exist_ok=True)
    for path in selected:
        shutil.copyfile(path, examples / path.name)
        shutil.copyfile(path.with_suffix(".json"), examples / path.with_suffix(".json").name)
    exported = [examples / path.name for path in selected]
    pairs = [( "network_vs_teacher", path, path.with_name(path.name.replace("-mlp.", "-online.")))
             for path in exported if path.name.startswith("v1-") and path.name.endswith("-mlp.npz")]
    for path in exported:
        if path.name.startswith("public-ntn-") and path.name.endswith("-full_oracle.npz"):
            other = path.with_name(path.name.replace("-full_oracle.", "-one_tap_oracle."))
            if other in exported:
                pairs.append(("full_vs_local_receiver", path, other))
    anomalies = analyze(exported, pairs)
    # Store portable paths for the copied compact cases.
    for anomaly in anomalies["records"]:
        for label in ("case", "reference"):
            if anomaly[label] is not None:
                anomaly[label] = f"cases/{Path(anomaly[label]).name}"
    write_json(bundle / "anomaly_registry.json", anomalies)
    key_cases = [{**verify_case(path), "file": f"cases/{path.name}"} for path in exported]
    write_json(bundle / "key_cases.json", key_cases)
    maxima = {name: max(case["reconstruction_errors"][name]["max_abs"]
                       for case in reports if case["verified"]) for name in ("y","x_hat","K_eff")}
    report = dict(verified=all(case["verified"] for case in reports), checked=len(reports),
                  bundled=len(key_cases), max_absolute_residual=maxima,
                  failures=[case for case in reports if not case["verified"]],
                  examples_by_family=dict(groups), numpy=np.__version__, scipy=scipy.__version__)
    write_json(bundle / "verification_report.json", report)
    stats = dict(channel_sweep=describe_channels())
    for name, path, extract in [
        ("aging", ROOT/"aging/summary.json", lambda d:d),
        ("native_confirmation", ROOT/"optimization/native-confirmation.json", lambda d:d["statistics"]),
        ("independent_confirmation", ROOT/"optimization/independent-statistics.json", lambda d:d),
        ("right_unitary_control", ROOT/"optimization/right-unitary-control.json", lambda d:d),
        ("resource_repair", ROOT/"optimization/population-oob-repair.json", lambda d:d),
        ("causal_tracking", ROOT/"tracking.json", lambda d:d["summary"]),
        ("payload_phase", ROOT/"payload_phase/results.json", lambda d:d),
        ("public_native", ROOT/"optimization/public-native.json", lambda d:d),
        ("public_link", ROOT/"public_link/summary.json", lambda d:d),
        ("orbit_geometry", ROOT/"orbit_geometry.json", lambda d:d["summary"]),
        ("aging_extension", ROOT/"aging_extension/confirmation.json", lambda d:d["statistics"]),
        ("mechanism_boundary", ROOT/"mechanism_boundary/results.json", lambda d:d["primary"]),
        ("mechanism_zoom", ROOT/"mechanism_zoom/results.json", lambda d:d["paired_endpoint_effect"]),
        ("mechanism_fixed_check", ROOT/"mechanism_fixed_check/results.json", lambda d:d["summary"]),
        ("mechanism_native", ROOT/"mechanism_native/results.json", lambda d:d["stats"]),
        ("orthogonality", ROOT/"orthogonality/results.json", lambda d:d),
    ]:
        if path.is_file():
            stats[name] = extract(read_json(path))
    prior_audits = sorted((ROOT/"cases").glob("tracking-*-joint_frequency_wiener_robust.npz"))
    if prior_audits:
        stats["independent_tracking"] = [reconstruct_tracking(path,load_case) for path in prior_audits]
    e4_cases = sorted((ROOT/"optimization/cases").glob("optimization-repaired-*.npz"))
    stats["e4_energy_only_lower_bound"] = [energy_bound(path) for path in e4_cases]
    write_json(bundle / "statistical_results.json", stats)
    fixed_test = stats.get("mechanism_fixed_check", {})
    confirm = [row["T4_lagged_minus_global_labelled"]["ci95"][0] for row in fixed_test.values()]
    gate = {"deployable_gap_verified": False,
            "registered_synthetic_minimum_ser_gain_met": bool(confirm and min(confirm) > .002),
            "native_causal_adaptation_vs_fixed_verified": False,
            "orthogonality_mechanism_controls": "complete for archived diagnostic scope",
            "formal_low_rank_learning": "held for lack of an independently confirmed deployable transmit gain",
            "scope": "Right-unitary mechanism and historical learning replay are still included."}
    write_json(bundle / "stage_gate.json", gate)
    for src in ("audit/independent_reference.py", "research/issue_registry.json", "research/final_review.md", "audit/adversarial_review.md", "research/current_findings.md"):
        path = Path(src)
        if path.is_file():
            shutil.copyfile(path, bundle / path.name)
    for src in ("results/ntn_v3/optimization/independent-anomalies.json", "results/ntn_v3/aging/verification_controls.json"):
        path = Path(src)
        if path.is_file():
            shutil.copyfile(path, bundle / path.name)
    for src, dest in (
        ("audit/README.md", "array_format.md"),
        ("audit/bundle_readme.md", "README.md"),
        ("audit/reproduction_commands.txt", "reproduction_commands.txt"),
        ("audit/public_replay.py", "public_replay.py"),
        ("audit/repro_review.md", "repro_review.md"),
        ("audit/tracking_reference.py", "tracking_reference.py"),
        ("ntn_v3/openntn_public.py", "openntn_public.py"),
        ("research/extension_findings.md", "extension_findings.md"),
        ("research/optimization_findings.md", "optimization_findings.md"),
        ("research/mechanism_findings.md", "mechanism_findings.md"),
        ("audit/independent_statistics.py", "independent_statistics.py"),
        (ROOT/"optimization/native-confirmation.json", "native_confirmation_counts.json"),
    ):
        shutil.copyfile(src, bundle / dest)
    public = read_json(Path("configs/ntn_v3/public_native.json"))
    write_json(bundle/"openntn_example.json", {k:public[k] for k in ("sample_count","sample_rate_hz","carrier_hz",
                "speed","delay_s","height","elevation","common_hz")} |
               {"seed":public["seeds"][0], "model_name":"A"})
    for rel in ("baseline_effects.png", "orthogonality_controls.png", "aging/constellations.png"):
        image = ROOT/rel
        if image.is_file():
            shutil.copyfile(image, bundle/image.name)
    if "mechanism_native" in stats and "mechanism_fixed_check" in stats:
        verify_and_copy_phase4(bundle)
    native_summary = verify_native_confirmation(read_json(bundle/"native_confirmation_counts.json"))
    write_json(bundle/"native_confirmation_replay.json", native_summary)
    manifest = {
        "base_revision": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "platform": platform.platform(), "python": platform.python_version(),
        "bundled": {str(p.relative_to(bundle)): hash_file(p) for p in sorted(bundle.rglob("*"))
                    if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts},
        "full_local_case_index": {case["file"]: hash_file(Path(case["file"])) for case in reports if case["verified"]},
    }
    write_json(bundle / "manifest.json", manifest)
    print(f"Audit: {len(reports)} checked, {len(key_cases)} examples, {len(report['failures'])} failed")
    return report["verified"] and replay(bundle)["verified"]


def audit_package():
    # Build a fresh bundle so prior selections cannot survive with a stale index.
    with tempfile.TemporaryDirectory(prefix=".audit-stage-", dir=BUNDLE.parent) as tmp:
        parent = Path(tmp)
        stage = parent/"bundle"
        if not assemble_bundle(stage):
            shutil.copyfile(stage/"verification_report.json", ROOT/"failed-verification.json")
            return False
        previous = parent/"previous"
        if BUNDLE.exists():
            BUNDLE.rename(previous)
        try:
            stage.rename(BUNDLE)
        except OSError:
            if previous.exists():
                previous.rename(BUNDLE)
            raise
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble-only", action="store_true", help="audit existing results without rerunning experiments")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--stage", choices=("core", "extensions", "all"), default="all",
                        help="limit production runs while still independently checking the archive")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    STATUS.mkdir(exist_ok=True, parents=True)
    with (STATUS/"run.lock").open("w") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another V3 runner is active")
        check = True
        if not args.assemble_only:
            result = run_study("legacy_math", *STUDIES["legacy_math"])
            if result["status"] != "passed":
                return 1
            if args.stage in ("core", "all"):
                with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                    tasks = [pool.submit(run_study, name, *cmd) for name, cmd in STUDIES.items()
                             if name != "legacy_math"]
                    check = all([job.result()["status"] == "passed" for job in tasks])
                if check:
                    for name, study in FOLLOWUP_STUDIES.items():
                        result = run_study(name, *study)
                        check = check and result["status"] == "passed"
            if args.stage in ("extensions", "all") and check:
                with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                    tasks = [pool.submit(run_study, name, *cmd) for name, cmd in EXTENSION_STUDIES.items()]
                    check = all([job.result()["status"] == "passed" for job in tasks])
        audit = audit_package()
        return int(not (audit and check))


if __name__ == "__main__":
    sys.exit(main())
