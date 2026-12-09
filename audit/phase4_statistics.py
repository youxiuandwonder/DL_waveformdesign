"""Recompute primary Phase 4 effects from archived paired integer counts."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contrast(rows, baseline, experiment, expected_seeds):
    seeds = [row["seed"] for row in rows]
    if seeds != list(expected_seeds):
        raise ValueError("Confirmation seed IDs or their order differ from the locked protocol")
    effects = []
    for row in rows:
        m = row["metrics"]
        ref, alt = m[baseline], m[experiment]
        if ref["symbols"] != alt["symbols"] or ref["symbols"] <= 0:
            raise ValueError("Compared methods did not share the number of decisions")
        effects.append((int(ref["symbol_errors"]) - int(alt["symbol_errors"]))/ref["symbols"])
    return np.asarray(effects)


def compare(mean, draws, tail, recorded_mean, recorded_interval):
    ordered = np.sort(draws)
    bounds = np.interp([tail, 1-tail], np.linspace(0,1,len(ordered)), ordered)
    if abs(recorded_mean-mean)>1e-12 or np.max(abs(bounds-recorded_interval))>1e-12:
        raise ValueError("Recorded interval does not match independent count reconstruction")
    return {"mean_ser_gain":float(mean), "interval":bounds.tolist()}


def verify(native, synthetic):
    cfg = native["config"]
    native_rows = [r for r in native["results"] if (r["cap"],r["csi"]) == ("R4","oracle")]
    sample = contrast(native_rows,"T5_sequential","T5_joint",range(cfg["confirmation_start"],
                      cfg["confirmation_start"]+cfg["confirmation_draws"]))
    boot_rng = np.random.default_rng(cfg["bootstrap_seed"])
    lookup = boot_rng.integers(0,len(sample),(cfg["bootstrap_draws"],len(sample)))
    stored = next(row["estimates"]["T5_minus_sequential"] for row in native["stats"]
                  if (row["cap"],row["csi"])==("R4","oracle"))
    result = {
        "native_R4_T5_joint_vs_R0_first": compare(sample.mean(),sample[lookup].mean(axis=1),.025,
                                                  stored["mean"],stored["simultaneous_interval"]),
    }
    cfg = synthetic["protocol"]
    groups = sorted({r["cell"] for r in synthetic["data"]})
    n = cfg["assessment_count_per_cell"]
    boot_rng = np.random.default_rng(cfg["bootstrap_seed"])
    lookup = boot_rng.integers(0,n,(len(groups),cfg["bootstrap_draws"],n))
    for cap in cfg["caps"]:
        draws = np.zeros(cfg["bootstrap_draws"])
        means = []
        for i,group in enumerate(groups):
            starts = cfg["assessment_start"]+100*group
            rows = [r for r in synthetic["data"] if r["cap"]==cap and r["cell"]==group]
            val = contrast(rows,"fixed_global_labelled","T4_lagged",range(starts,starts+n))
            means.append(val.mean())
            draws += val[lookup[i]].mean(axis=1)
        recorded = synthetic["summary"][cap]["T4_lagged_minus_global_labelled"]
        result[f"synthetic_{cap}_lagged_T4_vs_fixed"] = compare(np.mean(means),draws/len(groups),.0125,
                                                               recorded["mean"],recorded["ci95"])
    return {"verified":True,"comparisons":result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native",type=Path)
    parser.add_argument("synthetic",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    data = verify(read(args.native),read(args.synthetic))
    rendered = json.dumps(data,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(rendered,encoding="utf-8")
    print(rendered,end="")


if __name__=="__main__":
    main()
