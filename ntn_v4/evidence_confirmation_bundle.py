"""Stage the frozen resource-continuity confirmation for portable replay."""

import argparse
from pathlib import Path
import tarfile
import tempfile

from ntn_v4.evidence_bundle import Bundle, write
from ntn_v4.evidence_replay import read, replay, sha


ROOT = Path("results/ntn_v4")
EXPERIMENT = "v4-new-native-resource-continuity"


def build(source, output):
    if output.is_dir():
        return replay(output)
    data = read(source/"confirmation.json")
    protocol = read(Path("configs/ntn_v4/optimization_continuity_confirm.json"))
    start = protocol["channel_first_seed"]
    seeds = list(range(start, start + protocol["channel_count"]))
    if seeds != data["seeds"]:
        raise ValueError("The reported seeds differ from the frozen confirmation")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".stage3-") as name:
        bundle = Bundle(Path(name)/"bundle")
        n = data["symbols_per_seed"]
        counts = {label:[{"symbols":n, "symbol_errors":value} for value in raw]
                  for label,raw in data["all_symbol_error_counts"].items()}
        methods = ("CP","fixed","continuity")
        paired = [bundle.add_pair(EXPERIMENT, str(seed), [source/"cases"/f"{seed}-{m}.npz" for m in methods],
                                 integer_rows=[counts[m][i] for m in methods]) for i,seed in enumerate(seeds)]
        number = protocol["bootstrap"]
        comparison_rows = []
        for ref in ("fixed","CP"):
            result = data["contrasts"][ref]
            comparison_rows.append({"comparison":f"{ref}_minus_continuity", "expected_seeds":seeds,
                "bootstrap_seed":number["seed"],"bootstrap_draws":number["draws"],"ci_tail":number["alpha"]/2,
                "stored_mean":result["gain_absolute_ser"],"stored_ci":result["ci95"],"rows":[
                    {"seed":seed,"reference":counts["continuity"][i],"candidate":counts[ref][i]}
                    for i,seed in enumerate(seeds)]})
        count_path = "counts/native_continuity_confirmation.json"
        write(bundle.root/count_path,{"comparisons":comparison_rows})
        diagnostic = bundle.copy(source/"independent_resource_audit.json","diagnostics/independent_resource_audit.json")
        statistics = bundle.copy(source/"confirmation.json","diagnostics/confirmation.json")
        frozen = bundle.copy(Path("configs/ntn_v4/optimization_continuity_confirm.json"),"diagnostics/frozen_protocol.json")
        bundle.register("V4-T8-INDEPENDENT-RESOURCE-CONFIRMATION",
                        "Frozen new-native CH6 comparison against the strongest fixed candidate", EXPERIMENT, paired,
                        "The enrolled 24 independent native seeds differ from the exploratory repair cohort. Perfect instantaneous TX/RX CSI.",
                        [count_path,diagnostic,statistics,frozen])
        bundle.write_index()
        bundle.copy(Path("audit/independent_reference.py"),"reference/independent_reference.py")
        bundle.copy(Path("ntn_v4/evidence_replay.py"),"evidence_replay.py")
        bundle.copy(Path("research/v4/evidence_confirmation_readme.md"),"README.md")
        files = {p.relative_to(bundle.root).as_posix():sha(p) for p in bundle.root.rglob("*") if p.is_file()}
        manifest = {"schema":1,"scope":"V4 native independent confirmation","files":files}
        write(bundle.root/"manifest.json",manifest)
        result = replay(bundle.root)
        write(bundle.root/"verification.json",result)
        files["verification.json"] = sha(bundle.root/"verification.json")
        write(bundle.root/"manifest.json",manifest)
        bundle.root.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"optimization_continuity_confirm")
    parser.add_argument("--output", type=Path, default=ROOT/"evidence_v4_confirmation")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    result = build(args.source,args.output)
    if args.archive and not args.archive.is_file():
        partial = args.archive.with_suffix(".partial")
        with tarfile.open(partial,"w:gz",compresslevel=1) as package:
            package.add(args.output,arcname="evidence_v4_confirmation")
        partial.rename(args.archive)
    print(result["cases_replayed"], "raw cases verified")
    print(result["statistics"]["native_continuity_confirmation"])


if __name__ == "__main__":
    main()
