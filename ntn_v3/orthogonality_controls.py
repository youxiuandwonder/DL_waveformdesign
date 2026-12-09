"""Controlled covariance-preserving orthogonality paths on native cases."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, schur
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample

from audit.evidence import write_case
from audit.independent_reference import load_case

ROOT = Path("results/ntn_v3")
CONFIG = Path("configs/ntn_v3/orthogonality.json")
SOURCE = ROOT/"optimization"/"cases"


def diagonal_basis(g, groups):
    blocks = []
    for group in np.unique(groups):
        local = g[:,groups==group]
        _, v = np.linalg.eigh(local.conj().T@local)
        row, idx = linear_sum_assignment(-abs(v))
        v = v[:,idx[np.argsort(row)]]
        v = v*np.exp(-1j*np.angle(np.diag(v)))
        blocks.append(v)
    return block_diag(*blocks)


def unitary_path(target, amount):
    normal, basis = schur(target, output="complex")
    off_diagonal = normal-np.diag(np.diag(normal))
    if np.linalg.norm(off_diagonal)>1e-10 or not np.allclose(
            abs(np.diag(normal)),1,rtol=0,atol=1e-10):
        raise ValueError("Path endpoint is not unitary")
    angle = np.angle(np.diag(normal))
    return (basis*np.exp(1j*amount*angle))@basis.conj().T


def resource(g, data, spec, groups, frequencies):
    mapped = resample(data@g.T, g.shape[0]*4, axis=1)
    per_sample = abs(mapped.reshape((len(data),len(np.unique(groups)),-1)))**2
    papr = 10*np.log10(np.quantile(per_sample.max(axis=-1)/per_sample.mean(axis=-1),.99))
    f = np.fft.fftfreq(mapped.shape[1],d=.25)
    # The native confirmation uses the reference C grid's 16-point DFT.
    outside = abs(f)>(abs(frequencies).max()+.5)/16
    energy = abs(np.fft.fft(mapped,axis=1))**2
    leakage = 10*np.log10(energy[:,outside].sum()/energy.sum())
    return float(papr),float(leakage),float(np.linalg.norm(g)**2)


def offdiag(matrix):
    return float(np.linalg.norm(matrix-np.diag(np.diag(matrix)))**2)


def orthogonality(g,h,a,k):
    p = h@g
    q = a@p
    return dict(tx=offdiag(g.conj().T@g),post_channel=offdiag(p.conj().T@p),
                post_analysis=offdiag(q.conj().T@q),effective=offdiag(k))


def fit(k, cov, supports, diagonal_bound):
    """Local or full LMMSE with matching row support and optional ZF."""
    if diagonal_bound:
        if k.shape[0]!=k.shape[1] or np.linalg.matrix_rank(k)!=len(k):
            raise ValueError("Strict symbol decoupling requires invertible square K")
        return np.linalg.solve(k,np.eye(len(k)))
    v = k@k.conj().T+cov
    rows = np.zeros((k.shape[1],k.shape[0]),complex)
    for i, idx in enumerate(supports):
        rows[i,idx] = np.linalg.solve(v[np.ix_(idx,idx)],k[idx,i]).conj()
    return rows


def process(case, cfg, resource_data):
    cp, meta = load_case(case)
    comparison = case.with_name(case.name.replace("-CP","-T4_adapt"))
    ref,_ = load_case(comparison)
    for key in ("H_true","A","Cn","x","n"):
        if not np.array_equal(cp[key],ref[key]):
            raise ValueError(f"Native CP and T4 cases differ in {key}")
    g0,h,a,x,noise,cn,groups,freq = (cp[k] for k in ("G","H_true","A","x","n","Cn","symbol_index","frequency_index"))
    if cn.ndim != 0:
        raise ValueError("Expected scalar independent raw noise in chosen controls")
    support = [np.flatnonzero(row) for row in cp["B"]]
    if any(len(idx)==0 for idx in support):
        raise ValueError("The saved receiver has empty rows")
    rng = np.random.default_rng(cfg["resource_screen_seed"])
    if resource_data is None:
        shape = (cfg["resource_frames"],g0.shape[1])
        resource_data = (2*rng.integers(0,2,shape)-1+1j*(2*rng.integers(0,2,shape)-1))/np.sqrt(2)
    resource_ref = np.array(resource(g0,resource_data,cfg,groups,freq))
    target = np.linalg.lstsq(g0,ref["G"],rcond=None)[0]
    if np.linalg.norm(g0@target-ref["G"])>1e-10:
        raise ValueError("T4 is not in the CP transmit subspace")
    if np.linalg.norm(target.conj().T@target-np.eye(len(target)))>1e-10:
        raise ValueError("T4 does not have the required right-unitary structure")
    paths = {"gram_diagonal_basis":diagonal_basis(g0,groups), "historical_t4_basis":target}
    premat = a@h
    cn_obs = cn.item()*a@a.conj().T
    methods = {"matched_support_lmmse": (support,False),
               "full_lmmse": ([np.arange(len(support)) for _ in support],False),
               "full_symbol_decoupling": (support,True)}
    scores = []
    for name, endpoint in paths.items():
        for fraction in cfg["fractions"]:
            u = unitary_path(endpoint,fraction)
            g = g0@u
            cov_residual = np.linalg.norm(g@g.conj().T-g0@g0.conj().T)
            if cov_residual>1e-10:
                raise ValueError("Changing the basis changed the transmit covariance")
            k0 = premat@g
            res = np.array(resource(g,resource_data,cfg,groups,freq))-resource_ref
            guard = dict(papr_db=float(res[0]-cfg["c_papr_increase_db"]),
                         oob_db=float(res[1]-cfg["c_oob_increase_db"]),
                         relative_energy=float(abs(res[2])/resource_ref[2]-cfg["tx_expected_energy_rtol"]))
            y = x@(h@g).T+noise
            for rx,(availability,zero_force) in methods.items():
                b = fit(k0,cn_obs,availability,zero_force)
                k = b@k0
                recovered = y@a.T@b.T
                re = np.signbit(recovered.real)!=np.signbit(x.real)
                im = np.signbit(recovered.imag)!=np.signbit(x.imag)
                metrics = dict(ser=float((re|im).mean()),ber=float((re.mean()+im.mean())/2),
                               mse=float(np.mean(abs(recovered-x)**2)))
                state = dict(path=name,amount=fraction,rx=rx,resource_residuals=guard,
                             feasible=all(v<=0 for v in guard.values()),tx_covariance_residual=float(cov_residual),
                             gram_off_diagonal_squared=orthogonality(g,h,a,k),
                             **metrics,trace_mse=float((np.linalg.norm(k-np.eye(len(k)))**2
                                    + cn.item()*np.linalg.norm(b@a)**2)/len(k)))
                scores.append(state)
                if name=="gram_diagonal_basis" and fraction==1 and rx=="matched_support_lmmse":
                    identifier = "orthogonality-"+case.stem.removeprefix("optimization-confirmation-")
                    write_case(ROOT/"orthogonality"/"cases"/f"{identifier}.npz",{
                        "case_id":identifier,"generation_command":"python -m ntn_v3.orthogonality_controls",
                        "code_version":"4b231a121c24a067447f376256f418644acd9219",
                        "config_sha256":sha256(CONFIG.read_bytes()).hexdigest(),
                        "csi":{"oracle_h":True,"parent_case":meta["case_id"]},
                        "seeds":meta["seeds"],"resources":{"constraint_residuals":guard},
                        "original_metrics":metrics,
                    },G=g,H_true=h,H_est=h,A=a,B=b,Cn=cn,x=x,n=noise,y=y,x_hat=recovered,K_eff=k,
                        symbol_index=groups,frequency_index=freq)
    full_obj = [s["trace_mse"] for s in scores if s["rx"]=="full_lmmse"]
    if np.ptp(full_obj)>cfg["trace_invariance_atol"]:
        raise RuntimeError("Complete LMMSE trace is not invariant under the right-unitary paths")
    return dict(original_case=meta["case_id"],full_trace_range=float(np.ptp(full_obj)),rows=scores)


def main():
    cfg = json.loads(CONFIG.read_text())
    out = ROOT/"orthogonality"/"results.json"
    cases = sorted(SOURCE.glob("optimization-confirmation-*-CP.npz"))
    if len(cases)!=6:
        raise ValueError("Expected six native CP/T4 case pairs")
    data = [process(path,cfg,None) for path in cases]
    out.parent.mkdir(parents=True,exist_ok=True)
    partial = out.with_suffix(".partial")
    partial.write_text(json.dumps({"scope":"six selected extremes, diagnostic covariance-preserving paths",
                                   "source_config":cfg,"cases":data},indent=2,allow_nan=False)+"\n")
    partial.replace(out)
    print(f"{len(cases)} case pairs, {sum(len(r['rows']) for r in data)} interventions",flush=True)


if __name__=="__main__":
    main()
