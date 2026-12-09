"""Matched dense-waveform counterfactuals and exploratory Tx/Rx compression."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import block_diag, orth, polar, subspace_angles

from audit.evidence import write_case
from audit.independent_reference import load_case, verify_case
from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.metrics import ResourceGate, hard_metrics, qpsk
from .waveforms import two_frame_resources

ROOT=Path("results/ntn_v4")
CONF=Path("configs/ntn_v4/structure.json")
OLD=Path("results/ntn_v3/optimization/cases")


def normalize(g,g0):
    return g*np.linalg.norm(g0)/np.linalg.norm(g)


def global_align(g,g0):
    return g*np.exp(-1j*np.angle(np.vdot(g0,g)))


def resource_factory(g0,cfg):
    s=SimpleNamespace(n=16,active=(-4,-3,-2,-1,1,2,3,4))
    r=ResourceGate(g0,s,4,dict(calibration_seed=cfg["resource_seed"], validation_seed=cfg["resource_seed"]+1,
                              qpsk_frames=cfg["resource_words"],oversampling=4,
                              p99_papr_increase_db=cfg["papr_margin_db"],oob_increase_db=cfg["oob_margin_db"],
                              relative_expected_energy_error=1e-10))
    x=qpsk(cfg["resource_seed"]+2,cfg["resource_words"],g0.shape[1])
    y=qpsk(cfg["resource_seed"]+3,len(x),x.shape[1])
    cutoff=4.5/16
    ref=two_frame_resources(g0,x,y,cutoff)
    def check(g):
        result=r.check(g,"validation")
        pair=two_frame_resources(g,x,y,cutoff)
        oob=pair["total_oob_db"]-ref["total_oob_db"]
        papr=pair["p99_frame_papr_db"]-ref["p99_frame_papr_db"]
        return dict(feasible=bool(result["passed"] and oob<=cfg["oob_margin_db"] and papr<=cfg["papr_margin_db"]),
                    validated_single=result,continuous_pair_oob_increase_db=oob,continuous_pair_papr_increase_db=papr)
    return check


def score(g,data,r,rx_rank=None,gain_scale=1.0):
    h,a,x,n,cn=(data[k] for k in ("H_true","A","x","n","Cn"))
    k=a@h@g
    cov=cn.item()*a@a.conj().T
    supports=receiver_support(4,(-4,-3,-2,-1,1,2,3,4),r)
    if rx_rank is not None:
        e,u=np.linalg.eigh(cov)
        w=(u/np.sqrt(e))@u.conj().T
        v,_,_=np.linalg.svd(w@k,full_matrices=False)
        q=v[:,:rx_rank].conj().T@w
        core=q@k
        b=np.linalg.solve(core@core.conj().T+np.eye(rx_rank),core).conj().T@q
    else:
        b=fit_lmmse(k,cov,supports)
    b*=gain_scale
    raw=x@(h@g).T+n
    est=raw@a.T@b.T
    result=hard_metrics(est,x)
    bit_errors = np.count_nonzero((est.real>=0)!=(x.real>=0)) + np.count_nonzero((est.imag>=0)!=(x.imag>=0))
    result["ber"] = int(bit_errors)/(2*x.size)
    eq=b@k
    d=np.diag(eq)
    same=data["symbol_index"][:,None]==data["symbol_index"]
    ici=eq*same-np.diag(d)
    isi=eq*~same
    p=h@g
    l=a@p
    grams=[m.conj().T@m for m in (g,p,l)]
    result.update(unit_mse=float((np.linalg.norm(eq-np.eye(len(eq)))**2+cn.item()*np.linalg.norm(b@a)**2)/len(eq)),
                  diagonal=float(np.mean(abs(d-1)**2)),ici=float(np.linalg.norm(ici)**2/len(eq)),
                  isi=float(np.linalg.norm(isi)**2/len(eq)),noise=float(cn.item()*np.linalg.norm(b@a)**2/len(eq)),
                  gram_offdiag_squared=[float(np.linalg.norm(m-np.diag(np.diag(m)))**2) for m in grams],
                  effective_singular=np.linalg.svd(k,compute_uv=False).tolist(),
                  transmit_singular=np.linalg.svd(g,compute_uv=False).tolist(),
                  receive_error_variance=((eq-np.eye(len(eq)))@(eq-np.eye(len(eq))).conj().T+b@cov@b.conj().T).diagonal().real.tolist())
    return result,(b,raw,est,eq)


def interventions(cp,dense):
    q0,p0=polar(cp)
    q1,p1=polar(dense)
    u,_,v=np.linalg.svd(dense.conj().T@cp)
    inblock=np.repeat(np.arange(4),20)[:,None]==np.repeat(np.arange(4),8)
    diagonal_energy = np.diag(np.diag(p1))
    orth_path={}
    for t in (0,.25,.5,.75,1):
        orth_path[f"orthogonalize_{t}"]=normalize(q1@((1-t)*p1+t*diagonal_energy),cp)
    return {
        "CP":cp,"T8":dense,"T8_fixed_covariance_rotated":dense@u@v,
        "CP_subspace_T8_energy":q0@p1,
        "T8_subspace_CP_energy":q1@p0,
        "retain_within_block_delta":normalize(cp+(dense-cp)*inblock,cp),
        "retain_cross_block_delta":normalize(cp+(dense-cp)*~inblock,cp),
        **{f"restore_dense_{t}":normalize((1-t)*cp+t*dense,cp) for t in (.25,.5,.75)},
        **orth_path,
    }


def collect_pairs(history):
    if history:
        detected=sorted(OLD.glob("optimization-repaired-*.npz"))
        return [(f,p) for p in detected
                for f in OLD.glob(p.name.replace("-repaired","").replace("-T8.npz","-T0.npz"))]
    detected=sorted((ROOT/"optimization_evidence/cases").glob("v4-opt-CH6-*-R5-T8_screened_policy.npz"))
    return [(p.with_name(p.name.replace("-T8_screened_policy","-CP")),p) for p in detected]


def matched(base,dense):
    refreshed,meta=load_case(dense)
    reference,_=load_case(base)
    if any(not np.array_equal(refreshed[k],reference[k]) for k in ("H_true","A","x","n","Cn")):
        raise ValueError(f"Cases do not share the same physical inputs: {base.name}, {dense.name}")
    return reference,refreshed,meta


def flat(g):
    return np.r_[g.real.ravel(),g.imag.ravel()]


def matrix(v,shape):
    n=int(np.prod(shape))
    return (v[:n]+1j*v[n:]).reshape(shape)


def dictionaries(g0,train):
    differences=np.array([flat(g-g0) for g in train])
    _,s,v=np.linalg.svd(differences,full_matrices=False)
    local=np.arange(len(g0))%20
    atoms=[flat(g0*np.cos(2*np.pi*j*(local+.5)/20)[:,None]) for j in range(1,5)]
    atoms.extend([flat(1j*g0*np.cos(2*np.pi*j*(local+.5)/20)[:,None]) for j in range(1,5)])
    # Skew-Hermitian Givens tangent directions give separate real phases.
    tangents=[]
    for neighbor in range(7):
        skew=np.zeros((8,8),complex)
        skew[neighbor,neighbor+1]=1
        skew[neighbor+1,neighbor]=-1
        tangents.append(flat(g0@block_diag(skew,skew,skew,skew)))
    return {"oracle_pca":v.T,"time_window_prior":orth(np.array(atoms).T),
            "givens_tangent":orth(np.array(tangents).T)},s


def analyze(pairs,cfg,history):
    out=[]
    eligible=[]
    archive=ROOT/"structure_cases"
    for cp,chosen in pairs:
        base,dense,meta=matched(cp,chosen)
        g0=base["G"]
        g=dense["G"]
        if history:
            rx=chosen.name.split("-")[-3]
        else:
            rx="R5"
        perturbations=interventions(g0,g)
        resource=resource_factory(g0,cfg)
        modes={}
        for name,candidate in perturbations.items():
            if "fixed_covariance" in name and np.linalg.norm(candidate@candidate.conj().T-g@g.conj().T)>1e-10:
                raise ValueError("Right-unitary intervention changed covariance")
            result,raw=score(candidate,base,rx)
            resource_result=resource(candidate)
            modes[name]={**result,**resource_result}
            if (not history and len(out)<2 and name in ("CP","T8","T8_fixed_covariance_rotated",
                  "CP_subspace_T8_energy","T8_subspace_CP_energy")):
                b,y,xhat,k=raw
                key=f"struct-{meta['seeds']['channel']}-{name}"
                case=archive/f"{key}.npz"
                write_case(case,{"case_id":key,"generation_command":"python -m ntn_v4.operator_structure",
                    "code_version":meta["code_version"],"config_sha256":sha256(CONF.read_bytes()).hexdigest(),
                    "seeds":meta["seeds"],"csi":{"rx":"oracle","tx":"oracle diagnostic"},
                    "resources":resource_result,"original_metrics":{k:result[k] for k in ("ser","ber","mse")}},
                    H_true=base["H_true"],left_est=base["A"]@base["H_true"],G=candidate,A=base["A"],B=b,
                    Cn=base["Cn"],x=base["x"],n=base["n"],y=y,x_hat=xhat,K_eff=k,
                    symbol_index=base["symbol_index"],frequency_index=base["frequency_index"])
                verify_case(case)
        ident=meta["seeds"]["channel"]
        out.append(dict(case=chosen.name,seed=ident,principal_angles_rad=subspace_angles(g0,g).tolist(),
                        covariance_distance=float(np.linalg.norm(g@g.conj().T-g0@g0.conj().T)),methods=modes))
        if meta["resources"].get("candidate_id")=="H2-T8":
            eligible.append((ident,base,g0,global_align(g,g0)))
    return out,eligible


def compress(cases,cfg):
    records=[]
    if len(cases)<cfg["min_t8_sources"]:
        return {"scope":"oracle target compression","status":"INSUFFICIENT_EVIDENCE","eligible_cases":len(cases),"records":[]}
    for held_parity in (0,1):
        train=[g for seed,_,_,g in cases if seed%2!=held_parity]
        test=[(seed,p,g0,g) for seed,p,g0,g in cases if seed%2==held_parity]
        if len(train)<2 or not test:
            continue
        for seed,data,g0,target in test:
            designs,singular=dictionaries(g0,train)
            check=resource_factory(g0,cfg)
            true,_=score(target,data,"R5")
            original=flat(target-g0)
            for name,atoms in designs.items():
                for kt in cfg["tx_dims"]:
                    use=atoms[:,:min(kt,atoms.shape[1],len(train) if name=="oracle_pca" else kt)]
                    g=normalize(g0+matrix(use@(use.T@original),g0.shape),g0)
                    valid=check(g)
                    ranks={}
                    for kr in cfg["rx_dims"]:
                        fit,_=score(g,data,"R5",rx_rank=kr)
                        ranks[str(kr)]={k:fit[k] for k in ("ser","unit_mse","symbol_errors","symbols")}
                    records.append(dict(seed=seed,basis=name,requested_kt=kt,actual_kt=use.shape[1],
                        dense_teacher_ser=true["ser"],dense_teacher_mse=true["unit_mse"],
                        relative_waveform_error=float(np.linalg.norm(g-target)/np.linalg.norm(target)),
                        transmit_real_payload_coefficients=use.shape[1],
                        dictionary_real_values=int(use.size),rank_receivers=ranks,feasible=valid["feasible"],
                        singular_values=singular.tolist()))
    return {"scope":"oracle waveform projection, coefficients know the test target; separate parity folds",
            "eligible_cases":len(cases),"status":"EXPLORATORY_EXECUTED" if records else "INSUFFICIENT_EVIDENCE","records":records}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical",action="store_true")
    args=parser.parse_args()
    cfg=json.loads(CONF.read_text())
    pairs=collect_pairs(args.historical)
    if not pairs:
        raise ValueError("No paired dense transmitter data")
    rows,chosen=analyze(pairs,cfg,args.historical)
    filename="structure_historical_controls.json" if args.historical else "operator_structure.json"
    (ROOT/filename).write_text(json.dumps(dict(config=cfg,paired=len(pairs),interventions=rows),indent=2,allow_nan=False)+"\n")
    if not args.historical:
        summary=compress(chosen,cfg)
        (ROOT/"map_effective_dimension.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(len(pairs),"matched operator cases",flush=True)


if __name__=="__main__":
    main()
