"""Certified energy-only sum-MSE relaxation for archived C-grid channels."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq

from .independent_reference import load_case


def bound(h, observation_noise, budget, streams):
    """Minimize trace of linear MMSE over energy-limited precoders and full RX.

    Whiten observations. At the energy-only optimum, transmit in the
    strongest right singular directions and allocate nonnegative energy using
    scalar KKT conditions. Inactive streams each contribute one unit MSE.
    """
    whitener = np.linalg.cholesky(observation_noise)
    whitened = solve_triangular(whitener, h, lower=True, check_finite=False)
    _, s, vh = np.linalg.svd(whitened,full_matrices=False)
    eigenvalues = s[:streams]**2
    active = eigenvalues > np.finfo(float).tiny
    lambdas = eigenvalues[active]
    if len(lambdas)==0:
        return 1., np.zeros((h.shape[1],streams),complex), dict(energy=0., kkt=0.)
    gmax = lambdas.max()
    def distribution(mu):
        return np.maximum((np.sqrt(lambdas/mu)-1)/lambdas,0)
    vmax = float((np.sqrt(1+gmax*budget))**2)
    lower = gmax/(vmax**2)
    mu = brentq(lambda x:(distribution(gmax*x).sum()-budget)/budget,lower/gmax,1,xtol=1e-15)
    power = distribution(gmax*mu)
    mapping = np.zeros((h.shape[1],streams),complex)
    mapping[:, :len(lambdas)] = vh[:len(lambdas)].conj().T * np.sqrt(power)
    losses = 1/(1+lambdas*power)
    dual = gmax*mu
    lagrange = lambdas*losses**2
    kkt = np.max(abs(lagrange[power>0]-dual))
    if np.any(power==0):
        kkt = max(kkt,float(np.maximum(lagrange[power==0]-dual,0).max()))
    theoretical = float((losses.sum()+streams-len(power))/streams)
    hprecoded = h@mapping
    b = np.linalg.solve(hprecoded@hprecoded.conj().T+observation_noise,hprecoded).conj().T
    direct_mse = float((np.linalg.norm(b@hprecoded-np.eye(streams))**2 +
                       np.trace(b@observation_noise@b.conj().T).real)/streams)
    if abs(theoretical-direct_mse)>1e-10 or abs(power.sum()-budget)>1e-8 or kkt>1e-8*gmax:
        raise ValueError("Energy-only KKT or direct full-receiver check failed")
    return theoretical,mapping,dict(energy=float(power.sum()),kkt=float(kkt),
                                   direct_mse=direct_mse,active_modes=int((power>0).sum()))


def analyze(case):
    data,meta = load_case(case)
    a,g,h,b,cn = (data[k] for k in ("A","G","H_true","B","Cn"))
    if cn.ndim:
        raise ValueError("Expected scalar proper raw noise for these controls")
    covariance = cn.item()*a@a.conj().T
    effective = a@h
    count = g.shape[1]
    energy = np.linalg.norm(g)**2
    true = b@effective@g
    attained = float((np.linalg.norm(true-np.eye(count))**2 +
                      np.trace(b@covariance@b.conj().T).real)/count)
    floor,_, checks = bound(effective,covariance,energy,count)
    if attained+1e-10<floor:
        raise ValueError("A feasible candidate beat the energy-only relaxation")
    return dict(case_id=meta["case_id"],lower_bound=floor,achieved=attained,remaining_bracket=attained-floor,
                verification=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",nargs="+",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    data = [analyze(p) for p in args.cases]
    args.output.write_text(json.dumps({"scope":"Full receiver and total expected energy only. This is a lower bound on constrained MSE, not an attainable resource-constrained target.",
                                      "controls":data},indent=2,allow_nan=False)+"\n")
    for row in data:
        print(row["case_id"],row["lower_bound"],row["achieved"],row["remaining_bracket"])


if __name__=="__main__":
    main()
