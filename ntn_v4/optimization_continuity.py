"""Native V4 resource-first continuation of the audited T8 proposals."""

import json
from pathlib import Path

import numpy as np

from audit.evidence import write_case
from audit.independent_reference import load_case, verify_case
from ntn_v2.metrics import qpsk
from .optimization_audit import continuous, exact_interval
from .optimization_fit import save_json

ROOT=Path("results/ntn_v4")
TRAIN_SEED=1469910
CHECK_SEED=1469920
RATIOS=(0.,.125,.25,.4,.55,.7,.85,1.)


def compare():
    source=ROOT/"optimization_row_reports"/"CH6-R5.json"
    config=json.loads(source.read_text())
    spec=config["metadata"]["protocol"]
    geom=json.loads(Path(spec["grid"]).read_text())
    blocks,fft,cp,active=(geom[key] for key in ("symbols","n_fft","n_cp","active_bins"))
    dimension=blocks*len(active)
    resource=spec["resource"]
    training=qpsk(TRAIN_SEED,2048,dimension)
    validation=qpsk(CHECK_SEED,8192,dimension)
    measure=lambda g,x:continuous(g,x,fft+cp,blocks,max(map(abs,active)),fft)
    output=[]
    for r in config["rows"]:
        cases=r["paired_cases"]
        get=lambda key:load_case(Path(cases[key]["raw"]))
        ref,meta=get("CP")
        endpoint,_=get("T8_screened_policy")
        control,_=get("Fixed_ser_control")
        h,a,x,n,variance=(ref[k] for k in ("H_true","A","x","n","Cn"))
        left=a@h
        noise=variance.item()*a@a.conj().T
        cp_g=ref["G"]
        energy=np.linalg.norm(cp_g)
        reference_train,reference_check=measure(cp_g,training),measure(cp_g,validation)

        def design(g):
            s=left@g
            b=np.linalg.solve(s@s.conj().T+noise,s).conj().T
            f=float((np.linalg.norm(b@s-np.eye(len(s)))**2+np.trace(b@noise@b.conj().T).real)/len(s))
            return f,b

        def viable(v,base,margin=0.):
            return (v[0]-base[0]<=resource["audit_papr_margin_db"]-margin and
                    v[1]-base[1]<=resource["audit_oob_margin_db"]-margin)

        best,g,b=design(cp_g)[0],cp_g,design(cp_g)[1]
        label="CP"
        proposals=[]
        for kind,anchor in (("CP",cp_g),("strongest_fixed",control["G"])):
            for amount in RATIOS:
                mix=(1-amount)*anchor+amount*endpoint["G"]
                mix*=energy/np.linalg.norm(mix)
                m=measure(mix,training)
                obj,beta=design(mix)
                passed=viable(m,reference_train,.075)
                proposals.append({"anchor":kind,"amount":amount,"training_mse":obj,
                                  "training_papr_delta":m[0]-reference_train[0],"training_oob_delta":m[1]-reference_train[1],
                                  "passed":passed})
                if passed and obj<best:
                    best,g,b,label=obj,mix,beta,f"{kind}/{amount:g}"
        check=measure(g,validation)
        valid=viable(check,reference_check)
        pre=g
        if not valid:
            g,b=cp_g,ref["B"]
        y=x@(h@g).T+n
        recovered=y@a.T@b.T
        re=(recovered.real>=0)!=(x.real>=0)
        im=(recovered.imag>=0)!=(x.imag>=0)
        errors=int((re|im).sum())
        bits=int(re.sum()+im.sum())
        metrics={"ser":errors/x.size,"ber":bits/(2*x.size),"mse":float(np.mean(abs(recovered-x)**2)),
                 "symbol_errors":errors,"symbols":x.size}
        caseid=f"CH6-R5-resource-first-{r['seed']}"
        archive=ROOT/"optimization_continuity_cases"/f"{caseid}.npz"
        write_case(archive,{**meta,"case_id":caseid,"generation_command":"python -m ntn_v4.optimization_continuity",
                            "resources":{"candidate":label,"held_out_passed":valid,
                                         "held_out_papr_delta":check[0]-reference_check[0],
                                         "held_out_oob_delta":check[1]-reference_check[1]},
                            "original_metrics":metrics},G=g,A=a,B=b,H_true=h,left_est=left,Cn=variance,
                   x=x,n=n,y=y,x_hat=recovered,K_eff=b@left@g,symbol_index=ref["symbol_index"],
                   frequency_index=ref["frequency_index"])
        verify_case(archive)
        output.append({"seed":r["seed"],"selection":label,"independent_resource_passed":valid,
                       "scores":metrics,"controlled_raw":str(archive),"training_scan":proposals,
                       "dense_distance_from_cp":float(np.linalg.norm(pre-cp_g)),
                       "baseline_ser":{k:r["metrics"][k]["ser"] for k in ("CP","Fixed_ser_control")}})
    intervals={}
    stats=spec["independent_bootstrap"]
    for control in ("CP","Fixed_ser_control"):
        difference=np.array([r["baseline_ser"][control]-r["scores"]["ser"] for r in output])
        intervals[control]={"mean":float(difference.mean()),"interval":exact_interval(difference,stats).tolist()}
    report={"scope":"Post-audit exploration reuses the frozen V4 channel evaluation seeds. Waveform backoff selected by current-H MSE and independent training resource words.",
            "training_seed":TRAIN_SEED,"validation_seed":CHECK_SEED,"validation_count":len(validation),
            "comparisons":intervals,"rows":output}
    save_json(ROOT/"optimization_native_continuity.json",report)
    print(f"Passed {sum(r['independent_resource_passed'] for r in output)}/{len(output)}", intervals, flush=True)


if __name__=="__main__":
    compare()
