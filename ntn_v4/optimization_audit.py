"""Independent native T8 count, feasibility and energy-bound audit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample

from audit.energy_only_bound import analyze as analyze_energy_bound
from audit.independent_reference import load_case, verify_case

BASE = Path("results/ntn_v4")
CELL = "CH6-R5"


def integer_effect(rows, alt, base):
    values=[]
    for row in rows:
        a, b = [row["metrics"][m] for m in (alt,base)]
        if a["symbols"]!=b["symbols"] or a["symbols"]<=0:
            raise ValueError("Different symbol counts")
        values.append((b["symbol_errors"]-a["symbol_errors"])/a["symbols"])
    return np.asarray(values)


def exact_interval(values, settings):
    n=len(values)
    rng=np.random.default_rng(settings["seed"])
    bootstrap=np.sort(values[rng.integers(n,size=(settings["draws"],n))].mean(axis=1))
    return np.interp([settings["alpha"]/2,1-settings["alpha"]/2],np.linspace(0,1,len(bootstrap)),bootstrap)


def continuous(matrix, all_words, points_per_block, number_blocks, largest_active, fft):
    """Measure two adjacent independently drawn frames with one FFT interpolation."""
    waveforms=all_words@matrix.T
    sequence=waveforms.reshape(len(all_words)//2,2*matrix.shape[0])
    rate=4
    interp=resample(sequence,sequence.shape[1]*rate,axis=1)
    power=abs(interp.reshape(len(sequence),2*number_blocks,points_per_block*rate))**2
    papr=np.quantile(power.max(axis=2)/power.mean(axis=2),.99)
    spectrum=abs(np.fft.fft(interp,axis=1))**2
    freq=np.fft.fftfreq(interp.shape[1],d=1/rate)
    constraint=abs(freq)>(largest_active+.5)/fft
    oob=spectrum[:,constraint].sum()/spectrum.sum()
    seam=np.mean(abs(sequence[:,matrix.shape[0]]-sequence[:,matrix.shape[0]-1])**2)
    return float(10*np.log10(papr)),float(10*np.log10(oob)),float(seam)


def audit(root):
    rowpath=root/"optimization_row_reports"/f"{CELL}.json"
    record=json.loads(rowpath.read_text())
    result_path=root/"optimization_headroom.json"
    if not result_path.is_file():
        result_path=root/"optimization_native_t8.json"
    expected=json.loads(result_path.read_text())["summary"]["CH6"]["R5"]
    spec=record["metadata"]["protocol"]
    study=record["statistical_cell"]["evaluation_seeds"]
    seedset=list(range(study["start"],study["start"]+study["count"]))
    rows=record["rows"]
    seeds=[r["seed"] for r in rows]
    if seeds!=seedset:
        raise ValueError("Missing or out-of-order native confirmation seeds")
    paired={}
    for baseline in ("Fixed_ser_control","CP"):
        values=integer_effect(rows,"T8_screened_policy",baseline)
        observed=expected[f"{baseline}_minus_T8_screened_policy"]["ser"]
        interval=exact_interval(values,spec["independent_bootstrap"])
        np.testing.assert_allclose(observed["by_seed"],values,atol=1e-14)
        np.testing.assert_allclose(observed["interval"],interval,atol=1e-14)
        paired[baseline]={"mean_ser_gain":float(values.mean()),"interval":interval.tolist(),
                          "by_seed":values.tolist(),"positive":int((values>0).sum())}
    resource, bounds, verification=[],[],[]
    if not Path(spec["grid"]).is_file():
        raise FileNotFoundError("Run the audit from the repository root")
    grid=json.loads(Path(spec["grid"]).read_text())
    n,blocks,fft,cp = len(grid["active_bins"])*grid["symbols"],grid["symbols"],grid["n_fft"],grid["n_cp"]
    rng=np.random.default_rng(spec["resource"]["audit_seed"]+200000)
    words=((2*rng.integers(0,2,(8192,n))-1)+1j*(2*rng.integers(0,2,(8192,n))-1))/np.sqrt(2)
    def gate(g):
        return continuous(g,words,fft+cp,blocks,max(map(abs,grid["active_bins"])),fft)
    reference=None
    for row in rows:
        casefiles={k:Path(v["raw"]) for k,v in row["paired_cases"].items()}
        measurements={}
        for method,path in casefiles.items():
            arrays,_=load_case(path)
            stat=verify_case(path)
            verification.append(path.name)
            count=stat["decisions"]["symbol_errors"]
            original=row["metrics"][method]
            if count != original["symbol_errors"] or stat["decisions"]["symbols"]!=original["symbols"]:
                raise RuntimeError("Replayed case disagrees with native count table")
            if method in ("CP","T8_screened_policy","Fixed_ser_control"):
                measurements[method]=(arrays,path)
        if reference is None:
            reference=gate(measurements["CP"][0]["G"])
        chosen, path=measurements["T8_screened_policy"]
        matrix=chosen["G"]
        papr,oob,seam=gate(matrix)
        slack=[papr-reference[0]-spec["resource"]["audit_papr_margin_db"],
               oob-reference[1]-spec["resource"]["audit_oob_margin_db"]]
        resource.append({"seed":row["seed"],"candidate":row["metrics"]["T8_screened_policy"]["candidate"],
                         "joined_frames_p99_papr_db_increase":papr-reference[0],
                         "joined_frames_oob_db_increase":oob-reference[1],"frame_seam_power":seam,
                         "relative_to_cp_seam_power":seam/reference[2],"passed":max(slack)<=0})
        bound=analyze_energy_bound(path)
        bounds.append(bound)
    # Treat an independently failing boundary candidate as a resource failure.
    # Keep all channels under a frozen fallback to the strongest fixed control.
    fair=np.asarray(paired["Fixed_ser_control"]["by_seed"])*np.asarray([r["passed"] for r in resource])
    return {"verified_case_count":len(verification),"native_seed_ids":seeds,"case_ids":verification,
            "main_one_frame_policy":paired,"two_frame_policy_vs_fixed":{"mean_ser_gain":float(fair.mean()),
            "interval":exact_interval(fair,spec["independent_bootstrap"]).tolist(),"failed_uses_fixed":True},
            "independent_joined_frame_resource_checks":resource,"energy_only_relaxation":bounds,
            "raw_inputs_sha256":sha256(rowpath.read_bytes()).hexdigest()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=BASE)
    args=p.parse_args()
    report=audit(args.root)
    path=args.root/"optimization_native_independent_audit.json"
    path.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print(report["verified_case_count"],"native raw case replays")
    print(report["two_frame_policy_vs_fixed"])


if __name__=="__main__":
    main()
