"""Build a portable V4 claim catalogue and matched evidence handoff."""

import argparse
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from ntn_v4.evidence_bundle import Bundle, integer_counts, write
from ntn_v4.evidence_replay import read, replay, sha


BASE = Path("results/ntn_v4")


def receiver_cases(bundle, source):
    data = read(source / "receiver_map_raw_index.json")
    phase = "v4-receiver-grid"
    groups = {}
    for row in data["cases"]:
        path = Path(row["path"])
        name = path.stem.rsplit("-", maxsplit=1)[0]
        groups.setdefault(name, []).append(source/"receiver_map_cases"/path.name)
    paired = [bundle.add_pair(phase, name, paths, fixed_tx=True) for name, paths in sorted(groups.items())
              if "reversal" in name or name in ("grid00-snr10-coverage", "grid04-snr10-coverage",
                                               "grid24-snr10-coverage", "grid29-snr10-coverage")]
    raw = read(source/"receiver_map_seed_data.json")
    counts = [{"cell": cell["cell"], "q": cell["q"] if "q" in cell else cell.get("target"),
               "seeds": [{"seed": row["seed"], "split": row["split"],
                          "scores": {snr: {receiver: integer_counts(score) for receiver, score in methods.items()}
                                     for snr, methods in row["scores"].items()}} for row in cell["seed_rows"]]}
              for cell in raw["cells"]]
    countfile = "counts/v4_receiver_grid.json"
    write(bundle.root/countfile, {"grid": raw["grid"], "cells": counts})
    summary = bundle.copy(source/"receiver_map_independent_audit.json", "diagnostics/receiver_map_independent_audit.json")
    bundle.register("V4-RX-SER-REVERSALS", "Full linear receiver lowers model MSE and can raise empirical SER",
                    phase, paired, "Four grid corners and all preregistered SER reversals with raw pairs. The count table covers every grid cell and both splits.",
                    [countfile, summary])


def symmetry_cases(bundle, source):
    phase = "v4-receiver-support-symmetry"
    path = source/"evidence_support_symmetry.json"
    data = read(path)
    grouped = {}
    for row in data["rows"]:
        indexed = (row["source_case"], row["receiver"])
        grouped.setdefault(indexed, []).append(Path(row["new_case"]))
    matched = [bundle.add_pair(phase, "-".join(key), group) for key, group in sorted(grouped.items())]
    report = bundle.copy(path, "diagnostics/evidence_support_symmetry.json")
    bundle.register("V4-RX-SUPPORT-SYMMETRY", "Trace MSE is invariant under compatible unitary changes of basis",
                    phase, matched, "Three grid controls with CP, block DFT and frame DFT. The algebraic experiments keep covariance fixed.",
                    [report])


def classical_cases(bundle, source):
    phase = "v4-classical-standard-reference"
    data = read(source/"classical_benchmark.json")
    systems = {row["profile"] for row in data["rows"]}
    paths = source/"classical_cases"
    matched = []
    for profile in sorted(systems):
        for mode in ("equal_observation", "native_analysis"):
            candidates = sorted(paths.glob(f"{profile}-*-{mode}-*.npz"))
            if not candidates:
                continue
            if mode=="equal_observation":
                matched.append(bundle.add_pair(phase, f"{profile}-{mode}", candidates))
            else:
                # The native receive front-end and raw time padding are waveform-specific.
                members = [bundle.add_case(p, phase) for p in candidates]
                pid = f"{phase}/{profile}-{mode}"
                bundle.pairs[pid] = {"pair_id":pid, "cases":members,
                                     "shared_arrays":["Cn", "x", "symbol_index", "frequency_index"]}
                matched.append(pid)
    file = "counts/classical_standard.json"
    rows = [{k:v for k,v in r.items() if k!="rows"} |
            {"rows":{name:integer_counts(m) for name,m in r["rows"].items() if "symbols" in m}}
            for r in data["rows"]]
    write(bundle.root/file, {"config":data["config"], "rows":rows, "summary":data["summary"]})
    bundle.register("V4-STANDARD-FIXED", "Fixed waveform controls on the standard references",
                    phase, matched, "All independent count rows, with exact paired matrices for archived cases under their own observation convention.", [file])


def optimization_cases(bundle, source):
    phase = "v4-registered-native-t8"
    report = source/"optimization_row_reports"/"CH6-R5.json"
    data = read(report)
    pairs = []
    methods = ("CP", "Fixed_ser_control", "T8_screened_policy")
    output = []
    for row in data["rows"]:
        metrics = {method:integer_counts(row["metrics"][method]) for method in methods}
        raw = [Path(row["paired_cases"][method]["raw"]) for method in methods]
        pairs.append(bundle.add_pair(phase, str(row["seed"]), raw,
                                     integer_rows=[metrics[method] for method in methods]))
        output.append({"seed":row["seed"], "methods":metrics})
    countfile = "counts/native_t8.json"
    write(bundle.root/countfile, {"statistical_cell":data["statistical_cell"],
                                  "protocol":data["metadata"]["protocol"], "rows":output})
    sources = [countfile]
    for name in ("optimization_native_independent_audit.json",):
        if (source/name).is_file():
            sources.append(bundle.copy(source/name, f"diagnostics/{name}"))
    bundle.register("V4-NATIVE-T8", "Registered matched fixed versus screened T8 policy on native long-delay CH6",
                    phase, pairs, "All registered physical seeds, exact raw cases and integer counts for each arm.", sources)

    phase = "v4-h0-h1-h2-grid"
    tables = {}
    h_pairs = []
    for path in sorted((source/"optimization_row_reports").glob("*.json")):
        row_report = read(path)
        tables[path.stem] = {"cell":row_report["statistical_cell"], "rows":[
            {"seed":r["seed"], "metrics":{k:integer_counts(v) for k,v in r["metrics"].items() if "symbols" in v}}
            for r in row_report["rows"]]}
        for row in row_report["rows"]:
            archives = row.get("paired_cases", {})
            methods = [name for name in ("H0", "H1", "H2") if name in archives]
            if len(methods)!=3:
                continue
            h_pairs.append(bundle.add_pair(phase, f"{path.stem}-{row['seed']}",
                           [Path(archives[name]["raw"]) for name in methods],
                           integer_rows=[integer_counts(row["metrics"][name]) for name in methods]))
    h_counts = "counts/h0_h1_h2.json"
    write(bundle.root/h_counts, tables)
    summary = bundle.copy(source/"optimization_headroom.json", "diagnostics/optimization_headroom.json")
    bundle.register("V4-H0-H1-H2", "Finite-budget paired fixed, statistical and instantaneous waveform effects",
                    phase, h_pairs, "All computed region count rows and all exported H0/H1/H2 triplets.", [h_counts, summary])


def build(source, output):
    if output.exists():
        return replay(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".evidence-v4-") as directory:
        stage = Path(directory)
        bundle = Bundle(stage/"bundle")
        receiver_cases(bundle, source)
        symmetry_cases(bundle, source)
        classical_cases(bundle, source)
        optimization_cases(bundle, source)
        bundle.write_index()
        bundle.copy(Path("audit/independent_reference.py"), "reference/independent_reference.py")
        bundle.copy(Path("ntn_v4/evidence_replay.py"), "evidence_replay.py")
        bundle.copy(Path("research/v4/evidence_v4_readme.md"), "README.md")
        files = {p.relative_to(bundle.root).as_posix():sha(p) for p in bundle.root.rglob("*") if p.is_file()}
        manifest = {"schema":1, "scope":"V4 claim-indexed evidence", "files":files}
        write(bundle.root/"manifest.json", manifest)
        verification = replay(bundle.root)
        write(bundle.root/"verification.json", verification)
        files["verification.json"] = sha(bundle.root/"verification.json")
        write(bundle.root/"manifest.json", manifest)
        bundle.root.rename(output)
        return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=BASE/"evidence_v4")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    result = build(args.source, args.output)
    if args.archive and not args.archive.is_file():
        temporary = args.archive.with_suffix(".partial")
        with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
            archive.add(args.output, arcname="evidence_v4")
        temporary.rename(args.archive)
    print(result["cases_replayed"], "independent raw cases across", result["pairs_verified"], "matched groups", flush=True)


if __name__=="__main__":
    main()
