"""Build a standalone supplement for new V4 checkpoint claims."""

import argparse
from pathlib import Path
import tarfile
import tempfile

from ntn_v4.evidence_bundle import Bundle, integer_counts, write
from ntn_v4.evidence_replay import read, sha
from ntn_v4.evidence_supplement_replay import replay


ROOT = Path("results/ntn_v4")
WAVEFORMS = ("CP", "T8", "T8_fixed_covariance_rotated", "CP_subspace_T8_energy", "T8_subspace_CP_energy")


def waveform_structure(bundle, source):
    phase = "v4-structural-counterfactuals"
    data = read(source/"operator_structure.json")
    compression = read(source/"map_effective_dimension.json")
    focused = {}
    pairs = []
    for record in data["interventions"]:
        seed = record["seed"]
        paths = [source/"structure_cases"/f"struct-{seed}-{method}.npz" for method in WAVEFORMS]
        if not all(path.is_file() for path in paths):
            continue
        pair = bundle.add_pair(phase, str(seed), paths,
                               integer_rows=[integer_counts(record["methods"][method]) for method in WAVEFORMS])
        pairs.append(pair)
        ids = bundle.pairs[pair]["cases"]
        focused[str(seed)] = {method:bundle.cases[case]["raw_arrays"]
                              for method, case in zip(WAVEFORMS, ids, strict=True)}
    report = "diagnostics/operator_structure.json"
    write(bundle.root/report, {**data, "focused_cases":focused, "compression":compression})
    bundle.register("V4-T8-SUBSPACE", "Native oracle intervention compares transmit subspace, spectrum and right basis",
                    phase, pairs, "Exploratory on V4 native CH6, with two prespecified raw intervention sets.",
                    [report])
    phase = "v4-operator-compression"
    bundle.register("V4-T8-ORACLE-PROJECTION", "Cross-fold dictionary tests with access to the held-out dense oracle",
                    phase, [], "Exploratory projection. Directly inspect held-out symbol counts and resource flags. Uses test-target coefficients and oracle RX aggregation.",
                    [report])


def windows(bundle, source):
    phase = "v4-held-q-window-mapping"
    data = read(source/"window_mapping.json")
    rows = {row["seed"]:row for row in data["seed_rows"]}
    matched = []
    for cell, evidence in data["raw_evidence"].items():
        methods = list(evidence)
        paths = [source/"window_mapping_cases"/Path(v["path"]).name for v in evidence.values()]
        meta = read(paths[0].with_suffix(".json"))
        seed = meta["seeds"]["channel"]
        paired_counts = [integer_counts(rows[seed]["scores"][key]) for key in methods]
        matched.append(bundle.add_pair(phase, f"cell-{cell}-seed-{seed}", paths, integer_rows=paired_counts))
    count_path = "counts/window_mapping.json"
    counts = [
        {**{k:v for k,v in r.items() if k!="scores"},
         "scores":{name:integer_counts(m) for name,m in r["scores"].items()}}
        for r in data["seed_rows"]]
    write(bundle.root/count_path, {
        "grid":read(Path("configs/ntn_v4/grid.json")),
        "protocol":read(Path("research/v4/window_mapping_protocol.json")),
        "fit_geometry":data["fit_geometry"], "summary":data["summary"], "seed_rows":counts})
    diagnostics = "diagnostics/window_mapping_resource_and_fit.json"
    write(bundle.root/diagnostics, {k:v for k,v in data.items() if k!="seed_rows"})
    bundle.register("V4-SCALAR-WINDOW-MAPPING", "Held-out q interpolation gains depend on which fixed window is used",
                    phase, matched, "Exploratory window-family comparisons with all 720 evaluation realization counts.",
                    [count_path,diagnostics])


def continuity(bundle, source):
    data = read(source/"optimization_native_continuity.json")
    original = read(source/"optimization_row_reports"/"CH6-R5.json")
    audit = read(source/"optimization_native_independent_audit.json")
    rows = {r["seed"]:r for r in original["rows"]}
    phase = "v4-resource-continuity-repair"
    paired = []
    packaged = []
    methods = {"cp":"CP", "fixed":"Fixed_ser_control", "original":"T8_screened_policy"}
    for repaired in data["rows"]:
        seed = repaired["seed"]
        old = rows[seed]
        paths = [source/"optimization_evidence"/"cases"/Path(old["paired_cases"][name]["raw"]).name
                 for name in methods.values()]
        paths.append(source/"optimization_continuity_cases"/Path(repaired["controlled_raw"]).name)
        integers = [integer_counts(old["metrics"][name]) for name in methods.values()]
        integers.append(integer_counts(repaired["scores"]))
        pair = bundle.add_pair(phase, str(seed), paths, integer_rows=integers)
        paired.append(pair)
        cases = bundle.pairs[pair]["cases"]
        sidecar = read(paths[-1].with_suffix(".json"))["resources"]
        packaged.append({"seed":seed, "validation_passed":repaired["independent_resource_passed"],
                         "stored_repaired_slack":[sidecar["held_out_papr_delta"],sidecar["held_out_oob_delta"]],
                         "methods": {label:{"raw":bundle.cases[case]["raw_arrays"], "counts":count}
                                     for label,case,count in zip([*methods,"repaired"], cases, integers, strict=True)}})
    path = "counts/resource_continuity.json"
    write(bundle.root/path, {"grid":read(Path(original["metadata"]["protocol"]["grid"])),
                             "protocol":original["metadata"]["protocol"],
                             "training_seed":data["training_seed"], "validation_seed":data["validation_seed"],
                             "validation_count":data["validation_count"], "reported":data["comparisons"],
                             "original_independent_audit":audit, "rows":packaged})
    bundle.register("V4-T8-ORIGINAL-CONTINUITY", "Original single-frame T8 policy rechecked under adjacent-frame constraints",
                    "v4-resource-continuity-original", paired,
                    "Original frozen cohort. Seed-level raw reference, fixed control and original policy are preserved.", [path])
    bundle.register("V4-T8-REPAIRED-EXPLORATORY", "Resource-aware waveform backoff retested on the original CH6 physical cohort",
                    phase, paired,
                    "Post-audit exploration on previously evaluated physical seeds with disjoint resource training and validation words.", [path])


def build(source, output):
    if output.exists():
        return replay(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".evidence-supplement-") as name:
        bundle = Bundle(Path(name)/"bundle")
        waveform_structure(bundle, source)
        windows(bundle, source)
        continuity(bundle, source)
        bundle.write_index()
        for source_path, relative in (
            (Path("audit/independent_reference.py"),"reference/independent_reference.py"),
            (Path(__file__).with_name("evidence_replay.py"),"evidence_replay.py"),
            (Path(__file__).with_name("evidence_supplement_replay.py"),"evidence_supplement_replay.py"),
            (Path("research/v4/evidence_supplement_readme.md"),"README.md"),
        ):
            bundle.copy(source_path,relative)
        hashes = {p.relative_to(bundle.root).as_posix():sha(p) for p in bundle.root.rglob("*") if p.is_file()}
        manifest = {"schema":1,"scope":"V4 staged window, structure and resource-continuity supplement",
                    "files":hashes}
        write(bundle.root/"manifest.json",manifest)
        result = replay(bundle.root)
        write(bundle.root/"verification.json",result)
        hashes["verification.json"] = sha(bundle.root/"verification.json")
        write(bundle.root/"manifest.json",manifest)
        bundle.root.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT/"evidence_v4_stage2")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    result = build(args.source,args.output)
    if args.archive and not args.archive.is_file():
        partial = args.archive.with_suffix(".partial")
        with tarfile.open(partial,"w:gz",compresslevel=1) as package:
            package.add(args.output,arcname="evidence_v4_stage2")
        partial.rename(args.archive)
    print(result["archive"]["cases_replayed"], "raw cases and", result["archive"]["pairs_verified"], "matched groups verified")


if __name__ == "__main__":
    main()
