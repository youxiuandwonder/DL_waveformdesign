"""Frozen old-TX/fresh-RX diagnostic reusing the V3 pilot and age pipeline."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audit.energy_only_bound import bound
from audit.evidence import write_case
from audit.independent_reference import verify_case
from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.metrics import hard_metrics, proper_noise, qpsk
from ntn_v2.run_aging import waiting_times
from ntn_v3.aging import pilot_observation, signed_matrix
from ntn_v3.aging_native import trajectory
from ntn_v3.optimization_confirmation import closed_bank
from .operator_structure import normalize
from .physical_grid import geometry
from .waveforms import two_frame_resources

ROOT=Path("results/ntn_v4/h3_controls")
CFG=Path("configs/ntn_v4/h3.json")
GRID=Path("configs/ntn_v4/grid.json")
REFERENCE=Path("configs/ntn_v2/cd_search.json")


def settings():
    cfg=json.loads(CFG.read_text())
    g=geometry(json.loads(GRID.read_text()))
    c=json.loads(Path(cfg["geometry"]).read_text())
    _,wait=waiting_times({**c,"feedback_bits":cfg["feedback_index_reserved_bits"]},g.fs)
    cgrid=json.loads(REFERENCE.read_text())
    c["cgrid"]=cgrid
    start=256+c["minimum_guard_samples"]+wait["serialized_round_trip_feedback"]
    return cfg,g,c,wait,start


def resource(geom,cfg,offset):
    w=qpsk(cfg["resource_seed"]+offset,cfg["resource_words"],geom.dimension)
    v=qpsk(cfg["resource_seed"]+1+offset,len(w),geom.dimension)
    f=(max(map(abs,geom.active))+.5)/geom.fft
    ref=two_frame_resources(geom.g,w,v,f)
    def check(g,margin=0.):
        a=two_frame_resources(g,w,v,f)
        oob=a["total_oob_db"]-ref["total_oob_db"]
        papr=a["p99_frame_papr_db"]-ref["p99_frame_papr_db"]
        return dict(pass_two_frame=bool(oob<=.25-margin and papr<=.75-margin),
                    delta_oob_db=oob,delta_papr_db=papr)
    return check


def risk(left,g,cov,support):
    k=left@g
    b=fit_lmmse(k,cov,support)
    d=len(k)
    return float((np.linalg.norm(b@k-np.eye(d))**2+np.trace(b@cov@b.conj().T).real)/d)


def main():
    cfg,geom,c,wait,start=settings()
    cache=ROOT/"channel_cache"
    cache.mkdir(exist_ok=True,parents=True)
    root=load_upstream()
    s=root.Structure(n=geom.fft,cp=geom.cp,active=geom.active)
    bank,_,_=closed_bank(geom.g,s,c["cgrid"]["c"],c["cgrid"]["resources"])
    received_power=geom.sample_power
    variance=received_power*10**(-cfg["snr_db"]/10)
    support=receiver_support(geom.blocks,geom.active,cfg["receiver_cap"])
    train=resource(geom,cfg,0)
    holdout=resource(geom,cfg,100)
    candidates={family:[(entry.id, entry.matrix) for entry in bank
                          if entry.family==family and train(entry.matrix,cfg["spectrum_margin_db"])["pass_two_frame"]]
                for family in ("T4","T5")}
    for forms in candidates.values():
        forms.insert(0,("CP",geom.g))
    seeds=list(range(cfg["seeds"]["begin"],cfg["seeds"]["begin"]+cfg["seeds"]["count"]))
    frame_count=start+geom.sample_count+c["minimum_guard_samples"]
    def load_seed(seed):
        return trajectory(root,cache,"CH6",seed,frame_count,geom.fs)
    rows=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed,ch in zip(seeds,pool.map(load_seed,seeds)):
            t=start+np.arange(geom.sample_count)
            comp=geom.a0*np.exp(-2j*np.pi*ch.parameters["nominal_doppler_hz"]*t/geom.fs)
            h=signed_matrix(ch.taps,ch.first_lag,geom.sample_count,start)
            cov=variance*comp@comp.conj().T
            pilots={}
            for index,age in enumerate(("adjacent_payload","one_way_reference","serialized_round_trip_feedback")):
                v=proper_noise(seed+21000+index,1,256,variance)[0]
                pilots[age]=pilot_observation(root,ch,geom.fs,max(wait.values())-wait[age],
                                             geom.sample_count,geom.a0,v,received_power)
            x=qpsk(seed+24000,cfg["score_words"],geom.dimension)
            n=proper_noise(seed+28000,len(x),geom.sample_count,variance)
            current=comp@h
            fresh=pilots["adjacent_payload"]["left_static"]
            designs={"current_oracle":current,**{k:v["left_static"] for k,v in pilots.items()}}
            out=[]
            for condition,left in designs.items():
                for family in cfg["tx_families"]:
                    if family=="T8-relaxed":
                        _,proposal,_=bound(left,cov,float(np.linalg.norm(geom.g)**2),geom.dimension)
                        trial=[(f"T8-relaxed:{v}",normalize((1-v)*geom.g+v*proposal,geom.g)) for v in cfg["shrink"]]
                        available=[pair for pair in trial if train(pair[1],cfg["spectrum_margin_db"])["pass_two_frame"]]
                    else:
                        available=candidates[family]
                    label,tx=min(available,key=lambda pair:risk(left,pair[1],cov,support))
                    eligibility=holdout(tx)
                    fallback=not eligibility["pass_two_frame"]
                    if fallback:
                        tx=geom.g
                    for state,estimate in (("fresh_pilot",fresh),("current_oracle",current)):
                        b=fit_lmmse(estimate@tx,cov,support)
                        y=x@(h@tx).T+n
                        pred=y@comp.T@b.T
                        row=hard_metrics(pred,x)
                        bit=int(np.count_nonzero((pred.real>=0)!=(x.real>=0))
                                +np.count_nonzero((pred.imag>=0)!=(x.imag>=0)))
                        row["ber"]=bit/(2*x.size)
                        reference=fit_lmmse(estimate@geom.g,cov,support)
                        cp=hard_metrics((x@(h@geom.g).T+n)@comp.T@reference.T,x)
                        date=pilots[condition]["pilot_end_sample"] if condition in pilots else start
                        out.append(dict(family=family,selector=condition,receiver=state,candidate=label,
                                        tx_pilot_end=int(date),payload_start=int(start),fallback=fallback,
                                        resource=eligibility,metrics=row,paired_cp=cp))
                        if seed==seeds[0] and condition=="serialized_round_trip_feedback" and state=="fresh_pilot":
                            key=f"h3-{seed}-{family}-{condition}"
                            path=ROOT/"cases"/f"{key}.npz"
                            write_case(path,{"case_id":key,"generation_command":"python -m ntn_v4.h3_controls",
                                "code_version":"995be76+ntn_v4","config_sha256":sha256(CFG.read_bytes()).hexdigest(),
                                "seeds":{"channel":seed,"data":seed+24000,"noise":seed+28000},
                                "csi":{"tx_end":date,"rx_end":pilots["adjacent_payload"]["pilot_end_sample"],"payload":start},
                                "resources":eligibility,"original_metrics":{k:row[k] for k in ("ser","ber","mse")}},
                                H_true=h,left_est=fresh,G=tx,A=comp,B=b,Cn=variance,x=x,n=n,y=y,x_hat=pred,
                                K_eff=b@comp@h@tx,symbol_index=np.repeat(np.arange(geom.blocks),len(geom.active)),
                                frequency_index=np.tile(geom.active,geom.blocks))
                            verify_case(path)
            rows.append(dict(seed=seed,rows=out))
            print(seed,flush=True)
    stats={}
    ids=np.random.default_rng(cfg["bootstrap_seed"]).integers(0,len(rows),(cfg["bootstrap_count"],len(rows)))
    for idx,item in enumerate(rows[0]["rows"]):
        delta=np.array([o["rows"][idx]["paired_cp"]["ser"]-o["rows"][idx]["metrics"]["ser"] for o in rows])
        stats[":".join(item[k] for k in ("family","selector","receiver"))]=dict(
            mean=float(delta.mean()),ci=np.quantile(delta[ids].mean(axis=1),[.025,.975]).tolist())
    result={"scope":"all timing arms share physical payload and noise; old TX assumption grants past fitted matrix without full signaling",
            "protocol":cfg,"waiting_samples":wait,"rows":rows,"summary":stats}
    (ROOT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
