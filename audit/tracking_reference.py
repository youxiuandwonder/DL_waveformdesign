"""Independently replay a causal pilot posterior and robust equalizer."""

import argparse
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from scipy.linalg import solve


def reconstruct(case, loader):
    stored, meta = loader(case)
    t = stored["pilot_observation_indices"]
    future = stored["time_index"]
    if t.max() >= future.min() or not np.all(np.diff(t)>0):
        raise ValueError("A predictor accessed a non-causal sample")
    design = stored["pilot_design"]
    hz = stored["processing_domain_cfo_hz"].item()
    fs = float(meta["csi"]["sample_rate_hz"])
    applied = np.exp(-2j*np.pi*hz*t/fs)
    prior = np.diag(stored["tap_prior_variance"])
    rho = stored["tap_ar1"].item()
    nvar = stored["Cn"].item()
    lags = stored["tap_lags"]
    shape = len(lags)
    identity = np.eye(shape)
    state = np.zeros(shape,complex)
    p = prior.astype(complex)
    last = t[0]
    for at, d, y in zip(t,design,stored["pilot_observed"]*applied):
        transition = rho**(at-last)
        p = (p-prior)*transition**2+prior
        state = transition*state
        k = p@d.conj()/(d@p@d.conj()+nvar)
        state += k*(y-d@state)
        gain = identity-np.outer(k,d)
        p = gain@p@gain.conj().T+nvar*np.outer(k,k.conj())
        last = at
    ages = future-last
    forecast = state[None,:]*rho**ages[:,None]
    base_analysis = stored["A"]*np.exp(2j*np.pi*hz*future/fs)
    tx = stored["G"]
    sample_size, n_symbol = tx.shape
    fitted = np.zeros((sample_size,sample_size),complex)
    tensor = np.zeros((sample_size,n_symbol,len(lags)),complex)
    for i in range(sample_size):
        for j, lag in enumerate(lags):
            k = int(i-lag)
            if 0<=k<sample_size:
                fitted[i,k] = forecast[i,j]
                tensor[i,:,j] = tx[k,:]
    fitted = base_analysis@fitted
    raw_cov = np.zeros((sample_size,sample_size),complex)
    for i, age in enumerate(ages):
        for j in range(i+1):
            back = ages[j]
            across_taps = ((p-prior)*rho**(age+back)
                           + prior*rho**abs(age-back))
            raw_cov[i,j] = np.trace(tensor[i]@across_taps@tensor[j].conj().T)
            raw_cov[j,i] = raw_cov[i,j].conj()
    effective = fitted@tx
    v = (effective@effective.conj().T + nvar*(base_analysis@base_analysis.conj().T)
         + base_analysis@raw_cov@base_analysis.conj().T)
    robust = solve((v+v.conj().T)/2,effective,assume_a="pos").conj().T
    checks = {
        "tap_posterior":float(np.max(abs(p - stored["tap_posterior_latest"]))),
        "effective_observation":float(np.max(abs(fitted-stored["left_est"]))),
        "robust_equalizer":float(np.max(abs(robust-stored["B"]))),
    }
    if max(checks.values())>5e-10:
        raise ValueError(f"{meta['case_id']} diverges from archived pilot computation: {checks}")
    return {"case_id":meta["case_id"],"max_absolute_residual":checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",nargs="+",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    locally = Path(__file__).with_name("independent_reference.py")
    ref = runpy.run_path(str(locally))["load_case"]
    checks = [reconstruct(path,ref) for path in args.cases]
    args.output.write_text(json.dumps({"verified":True,"cases":checks},indent=2,allow_nan=False)+"\n")
    print(len(checks),"independent pilot and equalizer replays",flush=True)
    return 0


if __name__=="__main__":
    sys.exit(main())
