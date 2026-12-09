"""Classical waveform controls on tabulated standard profiles."""

from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize

from audit.evidence import write_case
from ntn_v2.baselines import fit_lmmse, receiver_support, support_latency
from ntn_v2.metrics import qpsk, proper_noise, hard_metrics
from ntn_v3.public_native_checks import explicit, direct
from .standard_profiles import generate
from .waveforms import Waveform, afdm_block, afdm_parameters, classic_bank, haar, two_frame_resources

CONF=Path("configs/ntn_v4/classical.json")
OUT=Path("results/ntn_v4/classical_benchmark.json")
BASE=Path("results/ntn_v4/classical_cases")


def frame(cfg,profile,seed):
    samples=cfg["blocks"]*(cfg["fft"]+cfg["cp"])
    guard=12
    taps,lags,meta=generate(profile,seed,samples+2*guard,cfg["sample_rate_hz"],cfg["max_doppler_hz"])
    matrix=explicit(taps,lags,samples+2*guard)
    if guard<max(abs(lags)):
        raise ValueError("Guard shorter than the standard profile signed support")
    return dict(matrix=matrix,taps=taps,lags=lags,guard=guard,meta=meta,samples=samples)


def operator(channel,size):
    g=channel["guard"]
    start=g-channel["lags"][0]
    return channel["matrix"][start:start+size,g:g+size]


def fit_wave(cfg,channels,cp_wave):
    """Fixed AFDM parameters fitted on mixed development profiles at matching OFDM A."""
    count=cp_wave.G.shape[1]
    power=count/cp_wave.G.shape[0]
    variance=power*10**(-cfg["fit_snr_db"]/10)
    left=[cp_wave.A@operator(draw,cp_wave.G.shape[0]) for draw in channels]
    def obj(p):
        g=np.kron(np.eye(cfg["blocks"]),afdm_block(cfg["fft"],cfg["cp"],cfg["active"],*p))
        objective=[]
        for l in left:
            k=l@g
            u=np.linalg.solve(k@k.conj().T+variance*np.eye(len(k)),k)
            objective.append(1-np.vdot(k,u).real/count)
        return float(np.mean(objective))
    classical=afdm_parameters(cfg["fft"],cfg["max_doppler_hz"]/(cfg["sample_rate_hz"]/cfg["fft"]))[:2]
    bounds=[(-.125,.125),(-.125,.125)]
    attempts=[]
    for p in ((0.,0.),classical,(-.03,.02)):
        solved=minimize(obj,p,method="L-BFGS-B",bounds=bounds,options={"maxiter":cfg["fit_iters"]})
        attempts.append(dict(start=list(p),value=float(solved.fun),result=solved.x.tolist(),
                             iterations=int(solved.nit),termination=str(solved.message)))
    best=min(attempts,key=lambda r:r["value"])
    c1,c2=best["result"]
    local=afdm_block(cfg["fft"],cfg["cp"],cfg["active"],c1,c2)
    g=np.kron(np.eye(cfg["blocks"]),local)
    scale=np.sqrt((cfg["fft"]+cfg["cp"])/cfg["fft"])
    a=np.kron(np.eye(cfg["blocks"]),np.pad(local[cfg["cp"]:].conj().T*scale,((0,0),(cfg["cp"],0))))
    return Waveform(g,a,cp_wave.guard_samples,"DAFT","native DAFT","equal-duration"),attempts


def evaluate(wave, common, draw, mode, cap, variance, x, n, groups, cfg):
    g=wave.G
    h=operator(draw,len(g))
    a=common.A if mode=="equal_observation" else wave.A
    left=a@h
    cov=variance*a@a.conj().T
    ss=receiver_support(cfg["blocks"],cfg["active"],cap)
    b=fit_lmmse(left@g,cov,ss)
    y=x@(h@g).T+n
    estimated=y@a.T@b.T
    k=b@left@g
    row=hard_metrics(estimated,x)
    diagonal=np.diag(k)
    same=groups[:,None]==groups
    disturbed=k*same-np.diag(diagonal)
    cross=k*~same
    waveform_coordinates=wave.coordinates
    row.update(mse_unit_covariance=float((np.linalg.norm(k-np.eye(len(k)))**2+
                 variance*np.linalg.norm(b@a)**2)/len(k)),dot_mismatch=float(np.mean(abs(diagonal-1)**2)),
               within_label_group_energy=float(np.linalg.norm(disturbed)**2/len(k)),
               across_label_group_energy=float(np.linalg.norm(cross)**2/len(k)),
               noise_energy=float(variance*np.linalg.norm(b@a)**2/len(k)),
               complex_macs=sum(len(s) for s in ss),samples=len(g),guard_samples=wave.guard_samples,
               max_group_forward=support_latency(ss,cfg["active"]) if mode=="equal_observation" else None,
               receiver_analysis=mode,waveform_coordinates=waveform_coordinates)
    return row,(h,a,b,g,y,estimated,k,left)


def report_summary(rows,cfg):
    result=[]
    for profile,snr in itertools.product(cfg["profiles"],cfg["snr_db"]):
        group=[r for r in rows if r["profile"]==profile and r["snr_db"]==snr]
        rng=np.random.default_rng(cfg["bootstrap_seed"])
        match=cfg["evaluation"]["count"]
        draw=rng.integers(0,match,(cfg["bootstrap_draws"],match))
        keys=sorted(group[0]["rows"])
        for key in keys:
            mode,cap,name=key.split(":")
            refs=np.array([r["rows"][f"equal_observation:{cap}:CP"]["ser"] for r in group])
            actual=np.array([r["rows"][key]["ser"] for r in group])
            difference=refs-actual
            result.append(dict(profile=profile,snr_db=snr,rx=cap,waveform=name,analysis=mode,
                               count=len(actual),ser=float(actual.mean()),cp_absolute_gain=float(difference.mean()),
                               paired_95pct_endpoint=np.quantile(difference[draw].mean(axis=1),[.025,.975]).tolist()))
    return result


def main():
    cfg=json.loads(CONF.read_text())
    scs=cfg["sample_rate_hz"]/cfg["fft"]
    waves=classic_bank(cfg["fft"],cfg["cp"],cfg["active"],cfg["blocks"],
                       max_doppler_index=cfg["max_doppler_hz"]/scs,seed=cfg["haar_seed"])
    cp=waves["CP"]
    channels=[frame(cfg,p,s) for p,start in zip(cfg["profiles"],cfg["development"]["seeds"])
              for s in range(start,start+cfg["development"]["count"])]
    waves["AFDM-continuous"],fit=fit_wave(cfg,channels,cp)
    r0=qpsk(cfg["resource_seed"],cfg["resource_words"],cp.G.shape[1])
    r1=qpsk(cfg["resource_seed"]+1,len(r0),r0.shape[1])
    cutoff=(max(abs(np.asarray(cfg["active"])))+.5)/cfg["fft"]
    resources={name:two_frame_resources(w.G,r0,r1,cutoff) for name,w in waves.items()}
    ref=resources["CP"]
    for name,item in resources.items():
        item["classification"]=waves[name].configuration
        item["matched_resource_pass"]=bool(item["classification"]=="equal-duration"
            and item["total_oob_db"]-ref["total_oob_db"]<=cfg["resources"]["oob_increment_db"]
            and item["p99_frame_papr_db"]-ref["p99_frame_papr_db"]<=cfg["resources"]["papr_increment_db"])
    group_ids=np.repeat(np.arange(cfg["blocks"]),len(cfg["active"]))
    bins=np.tile(cfg["active"],cfg["blocks"])
    cfg_hash=sha256(CONF.read_bytes()).hexdigest()
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    rows=[]
    for profile,start in zip(cfg["profiles"],cfg["evaluation"]["seeds"]):
        saved=[]
        for draw_index in range(cfg["evaluation"]["count"]):
            seed=start+draw_index
            channel=frame(cfg,profile,seed)
            x=qpsk(seed+100000,cfg["words"],cp.G.shape[1])
            raw=proper_noise(seed+200000,len(x),cp.G.shape[0])
            rng=np.random.default_rng(np.random.SeedSequence([cfg["haar_seed"],start-cfg["evaluation"]["seeds"][0],draw_index]))
            u=haar(cp.G.shape[1],rng)
            randomized=Waveform(cp.G@u,u.conj().T@cp.A,cp.guard_samples,
                                "Haar coordinates","full FFT projection","equal-duration")
            randomized_resource=two_frame_resources(randomized.G,r0[:256],r1[:256],cutoff)
            random_ref=two_frame_resources(cp.G,r0[:256],r1[:256],cutoff)
            randomized_resource["independent_bank_pass"]=(
                randomized_resource["total_oob_db"]-random_ref["total_oob_db"]<=cfg["resources"]["oob_increment_db"]
                and randomized_resource["p99_frame_papr_db"]-random_ref["p99_frame_papr_db"]<=cfg["resources"]["papr_increment_db"])
            all_waves={**waves,"Haar-frame-random":randomized}
            for snr in cfg["snr_db"]:
                outcomes={}
                variance=cp.G.shape[1]/cp.G.shape[0]*10**(-snr/10)
                for name,w in all_waves.items():
                    modes=[("equal_observation",cap) for cap in cfg["receiver_cap"]] if w.configuration=="equal-duration" else []
                    if name in ("OTFS-frame-CP","OTFS-full-CP","AFDM-fixed","AFDM-profile","AFDM-continuous"):
                        modes.append(("native_analysis","R5"))
                    n=raw[:,:len(w.G)]*np.sqrt(variance)
                    for mode,cap in modes:
                        score,arrays=evaluate(w,cp,channel,mode,cap,variance,x,n,group_ids,cfg)
                        outcomes[f"{mode}:{cap}:{name}"]=score
                        if draw_index or snr!=20 or cap!="R5" or name not in ("CP","OTFS-frame-CP","AFDM-profile","Haar-frame-fixed"):
                            continue
                        h,a,b,g,y,xhat,k,left=arrays
                        guard=channel["guard"]
                        propagated=direct(channel["taps"],channel["lags"],np.pad(g@x[0],
                                          (guard,guard+channel["samples"]-len(g))))
                        origin=guard-channel["lags"][0]
                        if not np.allclose(propagated[origin:origin+len(g)]+n[0],y[0],rtol=0,atol=1e-12):
                            raise ValueError("Direct trace disagrees with fitted operator")
                        ident=f"{profile}-{seed}-{mode}-{name}"
                        write_case(BASE/f"{ident}.npz",{
                            "case_id":ident,"generation_command":"python -m ntn_v4.classical_benchmark",
                            "code_version":commit,"config_sha256":cfg_hash,"seeds":{"channel":seed,"word":seed+100000,"noise":seed+200000},
                            "csi":{"rx":"oracle","tx":"fixed", "capture":mode,"profile":channel["meta"]},
                            "resources":resources[name],"original_metrics":{k:score[k] for k in ("mse","ser","ber")},
                        },H_true=h,left_est=left,G=g,A=a,B=b,Cn=variance,x=x,n=n,y=y,x_hat=xhat,K_eff=k,
                            symbol_index=group_ids,frequency_index=bins)
                rows.append(dict(profile=profile,seed=seed,snr_db=snr,rows=outcomes,
                                 random_resources=randomized_resource,physical=channel["meta"]))
        print(profile,cfg["evaluation"]["count"],flush=True)
    out=dict(classification="standard reference CP-OFDM geometry using tabulated SISO paths, paired evaluation",
             config=cfg,config_sha256=cfg_hash,code_version=commit,afdm_continuous_search=fit,
             resources=resources,summary=report_summary(rows,cfg),rows=rows)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    tmp=OUT.with_suffix(".partial")
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    tmp.replace(OUT)


if __name__=="__main__":
    main()
