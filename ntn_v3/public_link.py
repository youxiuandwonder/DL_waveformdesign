"""Public OpenNTN TDL-A/B/C/D and standalone CP-OFDM link controls."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit.evidence import write_case
from .openntn_public import generate
from .public_native_checks import explicit, direct
from .channel_study import measure, phase
from .channel_tracking import qpsk, noise

CONFIG = Path("configs/ntn_v3/public_native.json")
ROOT = Path("results/ntn_v3/public_link")


def main():
    cfg = json.loads(CONFIG.read_text())
    grid = cfg["scoring"]
    params = {k:cfg[k] for k in ("sample_rate_hz","carrier_hz","speed","delay_s","height",
                                 "elevation","common_hz")}
    fft, cp, blocks = (grid[k] for k in ("fft","cp","blocks"))
    active = np.asarray(grid["active"])
    n = blocks*(fft+cp)
    guard = grid["guard_samples"]
    t = guard+np.arange(n)
    fs = cfg["sample_rate_hz"]
    tx = np.exp(2j*np.pi*np.arange(-cp,fft)[:,None]*active/fft)/np.sqrt(fft+cp)
    g = np.kron(np.eye(blocks),tx)
    rx = np.exp(-2j*np.pi*active[:,None]*np.arange(fft)/fft)/np.sqrt(fft)
    a0 = np.kron(np.eye(blocks),np.pad(rx,((0,0),(cp,0))))
    a = a0*phase(t,-cfg["common_hz"],fs)
    symbols = np.repeat(np.arange(blocks),len(active))
    frequency = np.tile(active,blocks)
    report = {"code_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"scenarios":[]}
    cfg_hash = sha256(CONFIG.read_bytes()).hexdigest()
    for model in cfg["models"]:
        for seed in cfg["seeds"]:
            taps,lags,meta = generate(n+2*guard,seed=seed,model_name=model,**params)
            entire = explicit(taps,lags,n+2*guard)
            h = entire[t-lags[0],guard:guard+n]
            rng = np.random.default_rng(seed+670000)
            x = qpsk(rng,(grid["words"],g.shape[1]))
            unit_noise = noise(rng,(len(x),n))
            score = a@h@g
            waveform = np.pad(x@g.T,((0,0),(guard,guard)))
            via_taps = np.stack([direct(taps,lags,item)[t-lags[0]] for item in waveform])
            forward = float(np.max(abs(via_taps-(x@g.T)@h.T)))
            if forward>1e-12:
                raise RuntimeError("Public OFDM direct output and matrix disagree")
            variants = {}
            for snr in grid["snr_db"]:
                variance = (len(active)/(fft+cp))*10**(-snr/10)
                w = np.sqrt(variance)*unit_noise
                y = via_taps + w
                out_cov = variance*a@a.conj().T
                covariance = score@score.conj().T + out_cov
                diag = np.diag(np.diag(score).conj()/covariance.diagonal().real)
                full = np.linalg.solve(covariance,score).conj().T
                for receiver,b in (("one_tap_oracle",diag),("full_oracle",full)):
                    estimate = (y@a.T)@b.T
                    k = b@score
                    re = np.signbit(x.real)!=np.signbit(estimate.real)
                    im = np.signbit(x.imag)!=np.signbit(estimate.imag)
                    metrics = dict(ser=float((re|im).mean()),ber=float((re.mean()+im.mean())/2),
                                   mse=float(np.mean(abs(estimate-x)**2)))
                    variants[f"{snr}:{receiver}"] = metrics
                    if snr==10 and seed==cfg["seeds"][0]:
                        case = f"public-ntn-tdl-{model}-{seed}-{receiver}"
                        write_case(ROOT/"cases"/f"{case}.npz",{
                            "case_id":case,"generation_command":"python -m ntn_v3.public_link",
                            "code_version":"4b231a121c24a067447f376256f418644acd9219",
                            "config_sha256":cfg_hash,"producer_sha256":report["code_sha256"],
                            "seeds":{"channel":seed,"data":seed+670000},
                            "csi":{"tx":"fixed CP","rx":"ideal current channel and carrier"},
                            "resources":{"guards":guard,"snr_db":snr,"symbol_count":g.shape[1]},
                            "original_metrics":metrics,
                        },H_true=h,H_est=h,G=g,A=a,B=b,Cn=variance,x=x,n=w,y=y,x_hat=estimate,
                            K_eff=k,symbol_index=symbols,frequency_index=frequency,time_index=t)
            physical = measure(taps,lags,meta,fs/fft,cp)
            report["scenarios"].append(dict(model=model,seed=seed,physical=physical,
                                            forward_residual=forward,results=variants))
        print(model,len(cfg["seeds"]),flush=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    partial = ROOT/"summary.partial"
    partial.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    partial.replace(ROOT/"summary.json")


if __name__ == "__main__":
    main()
