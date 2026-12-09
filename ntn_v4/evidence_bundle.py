"""Build the claim-indexed evidence supplement from the V3 working tree."""

import argparse
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from ntn_v4.evidence_cases import BASE, recover_fixed_cp, recover_haar
from ntn_v4.evidence_replay import read, replay, sha


SOURCE = Path("results/ntn_v3")
DEFAULT_OUTPUT = Path("results/ntn_v4/evidence_v3")
SHARED = ["H_true", "A", "Cn", "x", "n", "symbol_index", "frequency_index"]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def integer_counts(row):
    return {key: row[key] for key in ("symbol_errors", "symbols")}


def counts(name, records, reference, candidate, protocol, section, expected, offset, tail):
    return {"comparison": name, "bootstrap_seed": protocol["bootstrap_seed"] + offset,
            "bootstrap_draws": protocol["bootstrap_draws"], "expected_seeds": expected, "ci_tail": tail,
            "rows": [{"seed": row["seed"], "reference": integer_counts(reference(row)),
                      "candidate": integer_counts(candidate(row))} for row in records],
            "stored_mean": section.get("mean_paired_ser_change", section.get("mean")),
            "stored_ci": section.get("paired_ci", section.get("ci95"))}


class Bundle:
    def __init__(self, root):
        self.root = root
        self.cases = {}
        self.pairs = {}
        self.experiments = {}
        self.claims = []

    def copy(self, source, relative):
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return relative

    def add_case(self, path, experiment_id):
        sidecar = path.with_suffix(".json")
        case_id = read(sidecar)["case_id"]
        if case_id not in self.cases:
            case_path = self.copy(path, f"cases/{experiment_id}/{path.name}")
            case_sidecar = self.copy(sidecar, f"cases/{experiment_id}/{sidecar.name}")
            self.cases[case_id] = {"case_id": case_id, "raw_arrays": case_path,
                                   "sha256_sidecar": case_sidecar}
        return case_id

    def add_pair(self, experiment_id, label, paths, *, fixed_tx=False, **details):
        ids = [self.add_case(path, experiment_id) for path in paths]
        pair_id = f"{experiment_id}/{label}"
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate member in pair {pair_id}")
        self.pairs[pair_id] = {"pair_id": pair_id, "cases": ids,
                               "shared_arrays": SHARED + (["G"] if fixed_tx else []), **details}
        return pair_id

    def register(self, claim_id, text, experiment_id, pair_ids, details, data_paths=()):
        self.claims.append({"claim_id": claim_id, "claim": text, "experiment_ids": [experiment_id]})
        self.experiments[experiment_id] = {"paired_case_ids": pair_ids, "scope": details,
                                           "data": list(data_paths), "independent_verification": "verification.json"}

    def write_index(self):
        write(self.root / "claim_index.json", {"historical_code": BASE, "claims": self.claims,
                                              "experiments": self.experiments, "paired_cases": self.pairs,
                                              "cases": self.cases})


def historical(bundle, source):
    experiment = "v3-legacy-aging"
    legacy = read(source / "aging" / "legacy.json")
    groups = []
    for row in legacy["rows"]:
        kind, seed, schedule = (row[key] for key in ("kind", "seed", "schedule"))
        name = f"{kind}-{seed}-{schedule}"
        aged = row["records"]["aged_estimate_selected_window"]
        oracle = row["records"]["oracle_selected_window"]
        relay = f"interventions/{name}.json"
        write(bundle.root / relay, aged["diagnostic"])
        groups.append(bundle.add_pair(experiment, name, [source / "aging" / "cases" / Path(r["file"]).name
                                     for r in (aged, oracle)], historical_ablation=relay,
                                     integer_rows=[integer_counts(r["metrics"]) for r in (aged, oracle)]))
    bundle.register("V3-AGING-MECHANISM", "CH5 common phase and CH6 residual distortion under legacy aging",
                    experiment, groups, "All 24 archived CH5 and CH6 selected-window schedule/seed pairs and their 24 factorial interventions per pair.")


def fixed(bundle, source, scratch):
    experiment = "v3-fixed-cp-rx-aging"
    fixed = read(source / "aging" / "fixed.json")
    summary = read(source / "aging" / "summary.json")
    protocol = read(Path("research/aging_protocol.json"))
    paths = recover_fixed_cp(source, scratch, fixed["rows"])
    data_rel = "counts/aging_fixed.json"
    groups = []
    comparisons = []
    candidate_name, reference_name = "fixed_cp__stale_static", "fixed_cp__fresh_static"

    def method(row, name):
        return row["results"][name]["metrics"]

    for idx, kind in enumerate(("CH5", "CH6")):
        schedule = "serialized_round_trip_feedback"
        relevant = [row for row in fixed["rows"] if row["kind"] == kind and row["pilot_schedule"] == schedule]
        expected = [seed + idx * 1000 for seed in protocol["fixed_native_seeds"]]
        comparisons.append(counts(kind, relevant, lambda r: method(r, reference_name),
                                lambda r: method(r, candidate_name), protocol,
                                summary["fixed"][kind][schedule]["stale_rx_vs_fresh_fixed_cp"], expected, idx, .025))
        for row in relevant:
            seed = row["seed"]
            groups.append(bundle.add_pair(experiment, f"{kind}-{seed}", paths[kind, seed], fixed_tx=True,
                          integer_rows=[integer_counts(method(row, mode)) for mode in (reference_name, candidate_name)]))
    write(bundle.root / data_rel, {"comparisons": comparisons})
    bundle.register("V3-FIXED-CP-OLD-RX", "Round-trip old versus fresh RX with identical CP payload",
                    experiment, groups, "All paired physical seeds from both scenarios. Missing original exports were reconstructed from retained trajectories and checked against original integer counts and raw input hashes.",
                    [data_rel])


def aging_extension(bundle, source):
    experiment = "v3-conditional-rx"
    results = read(source / "aging_extension" / "confirmation.json")
    protocol = read(Path("research/aging_extension_protocol.json"))
    comparisons = []
    groups = []
    methods = {
        "primary_fresh_conditional_static_minus_static": [("adjacent_payload", "static"),
                                                          ("adjacent_payload", "conditional_static")],
        "roundtrip_conditional_static_minus_fresh_conditional_static": [
            ("adjacent_payload", "conditional_static"), ("serialized_round_trip_feedback", "conditional_static")],
    }

    def outcome(row, locator):
        age, name = locator
        return row["rx_policies_by_age"][age]["outcomes"][name]

    for idx, kind in enumerate(protocol["kinds"]):
        relevant = [row for row in results["rows"] if row["kind"] == kind]
        expected = [seed + protocol["scenario_seed_offset"][kind] for seed in protocol["confirmation_seeds"]]
        for name, (ref, candidate) in methods.items():
            comparison = f"{kind}/{name}"
            comparisons.append(counts(comparison, relevant, lambda r: outcome(r, ref)["metrics"],
                                    lambda r: outcome(r, candidate)["metrics"], protocol,
                                    results["statistics"][kind][name], expected, idx, .0125 if name.startswith("primary") else .025))
            for row in relevant:
                records = [outcome(row, loc) for loc in (ref, candidate)]
                if not all(record["archive"] for record in records):
                    continue
                paths = [source / "aging_extension" / "cases" / Path(r["archive"]["file"]).name for r in records]
                groups.append(bundle.add_pair(experiment, f"{name}/{kind}-{row['seed']}", paths, fixed_tx=True,
                              integer_rows=[integer_counts(r["metrics"]) for r in records]))
    data_rel = "counts/aging_extension.json"
    write(bundle.root / data_rel, {"comparisons": comparisons})
    bundle.register("V3-CONDITIONAL-RX", "Fresh conditional RX and the old versus fresh RX contrast",
                    experiment, groups, "All confirmation counts. Raw cases cover preselected and anomalous cases with both arms archived.",
                    [data_rel])


def waveform_controls(bundle, source, scratch):
    experiment = "v3-ch6-dense-repair"
    optimization = source / "optimization" / "cases"
    chosen = []
    for scenario in ("CH4-950100-R0-oracle", "CH6-951100-R5-oracle", "CH6-951101-R1-observed"):
        pair = [optimization / f"optimization-{scenario}-T0.npz",
                optimization / f"optimization-repaired-{scenario}-T8.npz"]
        chosen.append(bundle.add_pair(experiment, scenario, pair))
    data = [bundle.copy(source / "optimization" / file, f"diagnostics/{file}")
            for file in ("energy-relaxation.json", "population-oob-repair.json")]
    bundle.register("V3-T8-LOCAL-GAIN", "Paired CP and repaired T8 native-local and synthetic cases", experiment,
                    chosen, "Three archived individual channels. The CH6/R5 pair reproduces the reported 9.7397% versus 0.7645% SER. Cross-channel effect is open.", data)

    experiment = "v3-orthogonality"
    chosen = []
    for case in ("CH6-20-R1-largest-CP", "CH6-20-R1-smallest-CP"):
        pair = [optimization / f"optimization-confirmation-{case}.npz",
                source / "orthogonality" / "cases" / f"orthogonality-{case}.npz"]
        chosen.append(bundle.add_pair(experiment, case, pair, orthogonality_check=True))
    data = [bundle.copy(source / "orthogonality" / "results.json", "diagnostics/orthogonality.json")]
    bundle.register("V3-ORTHOGONALITY-COUNTEREXAMPLE", "Stricter transmit Gram orthogonality can increase SER",
                    experiment, chosen, "Native R1 counterexamples hold transmit covariance, channel, words and noise fixed.", data)

    experiment = "v3-haar"
    native = read(source / "mechanism_native" / "results.json")
    groups = [bundle.add_pair(experiment, name, pair) for name, pair in recover_haar(source, scratch, native)]
    rows = [{"seed": row["seed"], "receiver": row["cap"], "cp": integer_counts(row["metrics"]["cp"]),
             "random_haar": integer_counts(row["metrics"]["random_haar"]),
             "passed_resource": row["metrics"]["random_haar"]["passed_resource"]}
            for row in native["results"] if row["cap"] in ("R4", "R5") and row["csi"] == "oracle"]
    data_rel = "counts/haar.json"
    write(bundle.root / data_rel, {"policy": "Per-realization Haar, seed = physical seed + 500000", "rows": rows})
    bundle.register("V3-HAAR-RECEIVER", "Per-realization Haar outcome depends on receiver support",
                    experiment, groups, "Per-seed oracle counts for all 24 channels at R4/R5. Raw CP/Haar matrices recover original archived word subsets for two channels, under both receivers.", [data_rel])
    return native


def adaptation(bundle, source, native):
    experiment = "v3-native-t4"
    raw = source / "optimization" / "cases"
    chosen = []
    for angle in ("10-R5", "20-R1", "20-R2"):
        for extremum in ("largest", "smallest"):
            name = f"CH6-{angle}-{extremum}"
            paths = [raw / f"optimization-confirmation-{name}-{mode}.npz" for mode in ("CP", "T4_adapt")]
            chosen.append(bundle.add_pair(experiment, name, paths))
    t4 = bundle.copy(source / "optimization" / "native-confirmation.json", "counts/native_t4.json")
    bundle.register("V3-NATIVE-ORACLE-T4", "Native T4 versus CP and strongest fixed bank",
                    experiment, chosen, "All confirmation integer rows, raw matched extremes in each receiver/SNR cell.", [t4])

    experiment = "v3-native-t5"
    chosen = []
    for extrema in ("max", "min"):
        paths = [source / "mechanism_native" / "cases" / f"mechanism-native-R4-oracle-{extrema}-{mode}.npz"
                 for mode in ("T5_sequential", "T5_joint", "cp", "fixed_global")]
        chosen.append(bundle.add_pair(experiment, extrema, paths))
    counts_t5 = "counts/native_t5.json"
    selected = ("T5_sequential", "T5_joint", "cp", "fixed_global")
    write(bundle.root / counts_t5, {"config": native["config"], "stats": native["stats"], "results": [
          {"seed": r["seed"], "csi": r["csi"], "cap": r["cap"], "metrics": {m: integer_counts(r["metrics"][m]) for m in selected}}
          for r in native["results"]]})
    bundle.register("V3-NATIVE-ORACLE-T5", "Joint versus sequential and fixed native CH6 T5",
                    experiment, chosen, "All 24 integer test rows per configuration. Raw examples use the recorded 256-word subset.", [counts_t5])

    experiment = "v3-synthetic-lagged"
    chosen = []
    for rx in ("R4c", "R5"):
        paths = [source / "mechanism_fixed_check" / "cases" / f"mechanism-fixed-check-{rx}-{mode}.npz"
                 for mode in ("fixed_global_labelled", "T4_lagged")]
        chosen.append(bundle.add_pair(experiment, rx, paths))
    original = read(source / "mechanism_fixed_check" / "results.json")
    rel = "counts/synthetic_fixed.json"
    write(bundle.root / rel, {"protocol": original["protocol"], "summary": original["summary"], "data": [
        {"seed": row["seed"], "cap": row["cap"], "cell": row["cell"], "metrics": {
            name: integer_counts(value) for name, value in row["metrics"].items()}
        } for row in original["data"]]})
    bundle.register("V3-SYNTHETIC-LAGGED-T4", "Lagged T4 compared with the development-selected global fixed waveform",
                    experiment, chosen, "All 108 held-out physical seeds for each receiver. Raw pairs are diagnostic; V3 did not measure V4 H1 versus H0.", [rel])


def historical_learning(bundle, source):
    experiment = "v3-v1-learning-replay"
    pairs = []
    files = []
    for seed in (620202, 621205, 621206, 622203):
        past = next((source / "cases").glob(f"v1-{seed}-*-mlp.npz"))
        stem = past.stem.removesuffix("-mlp")
        names = ("online", "mlp", "same_window_teacher")
        pairs.append(bundle.add_pair(experiment, str(seed), [past.with_name(f"{stem}-{name}.npz") for name in names]))
        files.append(bundle.copy(source / f"v1-{seed}.json", f"counts/v1-{seed}.json"))
    files.append(bundle.copy(Path("audit_bundle/stage_gate.json"), "diagnostics/v3_stage_gate.json"))
    bundle.register("V3-LEARNING-SCOPE", "V1 neural replay failure and the V3 evidence gate",
                    experiment, pairs, "Historical frame-to-frame comparisons and replayed counts; V3 did not run the new V4 exploratory dimension and learning stages.", files)


def build(output, source, archive=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        report = replay(output)
        print(f"Verified existing evidence set with {report['cases_replayed']} cases", flush=True)
    else:
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".evidence-") as tmp:
            work = Path(tmp)
            scratch = work / "generated"
            scratch.mkdir()
            bundle = Bundle(work / "bundle")
            historical(bundle, source)
            fixed(bundle, source, scratch)
            aging_extension(bundle, source)
            native = waveform_controls(bundle, source, scratch)
            adaptation(bundle, source, native)
            historical_learning(bundle, source)
            bundle.write_index()
            for script in ("independent_reference.py", "independent_statistics.py", "phase4_statistics.py"):
                bundle.copy(Path("audit") / script, f"reference/{script}")
            bundle.copy(Path(__file__).with_name("evidence_replay.py"), "evidence_replay.py")
            bundle.copy(Path("research/v4/evidence_readme.md"), "README.md")
            files = {p.relative_to(bundle.root).as_posix(): sha(p) for p in sorted(bundle.root.rglob("*")) if p.is_file()}
            write(bundle.root / "manifest.json", {"schema": 1, "historical_code": BASE, "files": files})
            report = replay(bundle.root)
            write(bundle.root / "verification.json", report)
            files["verification.json"] = sha(bundle.root / "verification.json")
            write(bundle.root / "manifest.json", {"schema": 1, "historical_code": BASE, "files": files})
            bundle.root.rename(output)
            print(f"Archived {report['cases_replayed']} raw cases and {report['pairs_verified']} matched groups", flush=True)
    if archive and not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".partial")
        with tarfile.open(partial, "w:gz", compresslevel=1) as package:
            package.add(output, arcname="evidence_v3")
        partial.replace(archive)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    build(args.output, args.source, args.archive)


if __name__ == "__main__":
    main()
