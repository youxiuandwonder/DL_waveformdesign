"""Matched covariance, subspace and orthogonality controls for native V4 T8."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audit.independent_reference import load_case
from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.metrics import hard_metrics, qpsk
from ntn_v3.optimization_continuous import operator_metrics
from .optimization_audit import continuous
from .optimization_fit import save_json


def polar(matrix):
    u, _, vh = np.linalg.svd(matrix,full_matrices=False)
    return u@vh


def interventions(cp,dense):
    uc,sc,vc=np.linalg.svd(cp,full_matrices=False)
    ud,sd,vd=np.linalg.svd(dense,full_matrices=False)
    aligned=uc@polar(uc.conj().T@ud)
    expected=np.linalg.norm(cp)**2
    changed_basis=(ud*sd)@vc
    cp_subspace=(aligned*sd)@vd
    cp_spectrum=(ud*sc)@vd
    energy=lambda g:float(np.linalg.norm(g)**2)
    if np.linalg.norm(changed_basis@changed_basis.conj().T-dense@dense.conj().T)>1e-10:
        raise ValueError("Right-coordinate manipulation changed transmit covariance")
    if np.linalg.norm(cp_subspace-uc@(uc.conj().T@cp_subspace))>1e-10:
        raise ValueError("Subspace intervention left the CP column space")
    if abs(energy(cp_spectrum)-expected)>1e-9:
        raise ValueError("The spectrum intervention did not preserve energy")
    result={"CP":cp,"T8":dense,"T8_covariance_changed_right_basis":changed_basis,
            "T8_spectrum_cp_subspace":cp_subspace,"T8_subspace_cp_spectrum":cp_spectrum}
    for tilt in (.25,.50,.75,1.0):
        val=np.sqrt((1-tilt)*sd**2+tilt*expected/len(sd))
        result[f"T8_equal_power_{tilt:g}"]=(ud*val)@vd
    return result


def evaluate(root):
    path=root/"optimization_row_reports"/"CH6-R5.json"
    report=json.loads(path.read_text())
    conf=json.loads(Path(report["metadata"]["protocol"]["grid"]).read_text())
    cfg=SimpleNamespace(active=tuple(conf["active_bins"]), blocks=conf["symbols"],fft=conf["n_fft"],cp=conf["n_cp"])
    words=qpsk(334061,4096,cfg.blocks*len(cfg.active))
    caps=("R1","R5")
    supports={cap:receiver_support(cfg.blocks,cfg.active,cap) for cap in caps}
    rows=[]
    for item in report["rows"]:
        names=item["paired_cases"]
        reference,_=load_case(Path(names["CP"]["raw"]))
        perturbed,_=load_case(Path(names["T8_screened_policy"]["raw"]))
        if item["metrics"]["T8_screened_policy"]["candidate"]!="H2-T8":
            continue
        for key in ("H_true","A","x","n","Cn"):
            if not np.array_equal(reference[key],perturbed[key]):
                raise ValueError(f"The comparison does not preserve {key}")
        h,a,x,n,c=(reference[k] for k in ("H_true","A","x","n","Cn"))
        cp,dense=reference["G"],perturbed["G"]
        covariance=c.item()*a@a.conj().T
        resource=lambda g:continuous(g,words,cfg.fft+cfg.cp,cfg.blocks,max(map(abs,cfg.active)),cfg.fft)
        base=resource(cp)
        for mode,matrix in interventions(cp,dense).items():
            papr,oob,seam=resource(matrix)
            gate={"papr_increase_db":papr-base[0],"oob_increase_db":oob-base[1],
                  "seam_power_increase":seam-base[2],"passed":papr<=base[0]+.75 and oob<=base[1]+.25}
            coeff=a@h@matrix
            s=np.linalg.svd(coeff,compute_uv=False)
            error_stats={}
            for cap in caps:
                b=fit_lmmse(coeff,covariance,supports[cap])
                estimate=(x@(h@matrix).T+n)@a.T@b.T
                metrics=hard_metrics(estimate,x)
                inner=(b@coeff-np.eye(coeff.shape[1]))
                error_cov=inner@inner.conj().T+b@covariance@b.conj().T
                ops=operator_metrics(h,a,matrix,b,c.item(),cfg.blocks,len(cfg.active))
                error_stats[cap]=metrics|ops|{"error_covariance_diagonal":error_cov.diagonal().real.tolist()}
            rows.append({"seed":item["seed"],"mode":mode,"resources":gate,
                         "effective_singular_values":s.tolist(),"by_rx":error_stats})
    if not rows:
        raise ValueError("No native T8 candidates passed the primary challenge")
    summary={}
    for mode in dict.fromkeys(row["mode"] for row in rows):
        values=[r for r in rows if r["mode"]==mode]
        summary[mode]={"seeds":len(values),"joined_frame_resource_passes":sum(r["resources"]["passed"] for r in values),
                       "mean_ser":{cap:float(np.mean([r["by_rx"][cap]["ser"] for r in values])) for cap in caps},
                       "mean_theory_mse":{cap:float(np.mean([r["by_rx"][cap]["decomposition"]["total_mse"]
                                                         for r in values])) for cap in caps}}
    report={"scope":"Matched diagnostic conditional on the one-frame T8 gate. Dense-factor manipulations are not new optimized waveforms.",
            "summary":summary,"paired_cases":rows}
    save_json(root/"optimization_native_structure.json",report)
    print({k:(v["mean_ser"]["R5"],v["joined_frame_resource_passes"]) for k,v in summary.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results/ntn_v4"))
    args=parser.parse_args()
    evaluate(args.root)


if __name__=="__main__":
    main()
