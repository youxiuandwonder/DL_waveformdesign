"""Small paired R6 (SIC) and R7 (exact finite-alphabet ML) controls."""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from ntn_v2.metrics import hard_metrics, proper_noise, qpsk
from .standard_profiles import generate
from .waveforms import classic_bank
from ntn_v3.public_native_checks import explicit


def detect(z):
    return ((2*(z.real>=0)-1)+1j*(2*(z.imag>=0)-1))/np.sqrt(2)


def qr_sic(y,k,cov):
    l=np.linalg.cholesky(cov)
    whitened=solve_triangular(l,k,lower=True)
    z=solve_triangular(l,y.T,lower=True).T
    # Norm-sorted ordering fixed before seeing data, strongest decoded last.
    order=np.argsort(np.linalg.norm(whitened,axis=0))
    q,r=np.linalg.qr(whitened[:,order],mode="reduced")
    projected=z@q.conj()
    local=np.zeros((len(y),len(order)),complex)
    for i in range(len(order)-1,-1,-1):
        value=(projected[:,i]-local[:,i+1:]@r[i,i+1:])/r[i,i]
        local[:,i]=detect(value)
    return local[:,np.argsort(order)]


def exact_ml(y,k,cov):
    d=k.shape[1]
    if d>4:
        raise ValueError("Exhaustive ML supports at most four QPSK symbols")
    alphabet=(np.asarray([1+1j,1-1j,-1+1j,-1-1j]))/np.sqrt(2)
    words=np.array(list(itertools.product(alphabet,repeat=d)))
    l=np.linalg.cholesky(cov)
    lhs=solve_triangular(l,y.T,lower=True).T
    centers=solve_triangular(l,k@words.T,lower=True).T
    distances=(abs(lhs[:,None,:]-centers)**2).sum(axis=-1)
    return words[distances.argmin(axis=1)]


def main():
    fft,cp,active,blocks=8,2,[-2,-1,1,2],1
    waves=classic_bank(fft,cp,active,blocks)
    fs=240000
    packet=fft+cp
    guard=8
    records=[]
    for profile in ("NTN-TDLA100-200","NTN-TDLC5-200"):
        for seed in range(1491000,1491012):
            h,lags,_=generate(profile,seed,packet+2*guard,fs)
            full=explicit(h,lags,packet+2*guard)
            begin=guard-lags[0]
            chan=full[begin:begin+packet,guard:guard+packet]
            x=qpsk(seed+211000,512,len(active))
            n=proper_noise(seed+310000,len(x),packet)
            for snr in (0,10,20):
                c=len(active)/packet*10**(-snr/10)
                for name in ("CP","DFT-s-OFDM","AFDM-fixed"):
                    wave=waves[name]
                    k=wave.A@chan@wave.G
                    cov=c*(wave.A@wave.A.conj().T)
                    obs=(x@(chan@wave.G).T+np.sqrt(c)*n)@wave.A.T
                    b=np.linalg.solve(k@k.conj().T+cov,k).conj().T
                    estimates={"R5":obs@b.T,"R6_SIC":qr_sic(obs,k,cov),"R7_ML":exact_ml(obs,k,cov)}
                    records.append(dict(profile=profile,seed=seed,waveform=name,snr_db=snr,
                                   metrics={r:hard_metrics(dec,x) for r,dec in estimates.items()}))
    target=Path("results/ntn_v4/nonlinear_controls.json")
    target.parent.mkdir(exist_ok=True,parents=True)
    target.write_text(json.dumps(dict(scope="four-symbol small problem, separate 8-point grid",
                        ml_vectors=256,sic_steps=4,rows=records),indent=2,allow_nan=False)+"\n")
    print(len(records),"waveform/SNR/physical draws",flush=True)


if __name__=="__main__":
    main()
