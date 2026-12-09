"""Causal repeated-pilot synchronization and conditional tap tracking."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import itertools
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve

from audit.evidence import write_case
from ntn.link import load_upstream
from .channel_study import native, phase, synthetic

ROOT = Path("results/ntn_v3")
PATH = Path("configs/ntn_v3/tracking.json")
PHYSICAL = Path("configs/ntn_v3/channel.json")
REPORT = ROOT / "tracking.json"


def covariance_action(design, measured, indices, future, prior, rho, variance):
    """Wiener prediction for a proper complex AR(1) tap prior and arbitrary pilots.

    All predictions are after the last pilot observation. P is the full
    posterior tap covariance at the last pilot. Process innovations in the
    future are correlated across timestamps and independent across taps.
    """
    d = np.diff(indices)
    if np.any(d <= 0) or np.any(future <= indices[-1]):
        raise ValueError("Predictions must follow ordered and distinct observations")
    base = design * prior
    lag = abs(indices[:, None] - indices[None, :])
    cov = (base @ design.conj().T) * rho ** lag
    cov.flat[::len(cov)+1] += variance
    factor = cho_factor(cov, lower=True, check_finite=False)
    alpha = cho_solve(factor, measured, check_finite=False)
    cross = base.conj().T * rho ** (indices[-1] - indices)
    mean = cross @ alpha
    cov_post = np.diag(prior) - cross @ cho_solve(factor, cross.conj().T, check_finite=False)
    deterministic = rho ** (future - indices[-1])
    negloglikelihood = np.sum(measured.conj()*alpha, axis=0).real + 2 * np.log(factor[0].diagonal().real).sum()
    decay_axes = (slice(None),) + (None,) * mean.ndim
    return deterministic[decay_axes]*mean, cov_post, deterministic, negloglikelihood


def innovation_control(design, samples, indices, future, prior, rho, variance):
    """Independent scalar-observation Kalman recursion for the pilot-only fit."""
    mean = np.zeros(len(prior), complex)
    stationary = np.diag(prior)
    cov = stationary.copy().astype(complex)
    last = indices[0]
    for row, observed, t in zip(design, samples, indices):
        transition = rho ** (t-last)
        mean *= transition
        cov = transition**2 * cov + (1-transition**2)*stationary
        h = cov @ row.conj()
        innovation_var = float((row @ h).real + variance)
        mean += h * ((observed-row @ mean)/innovation_var)
        cov -= np.outer(h, h.conj())/innovation_var
        last = t
    return rho**(future-last)[:,None]*mean, cov


def induced_cov(regressor, tap_cov, decay, prior, times, origin, rho):
    weighted = decay[:, None, None]*regressor
    initial = np.einsum("tkl,lm,skm->ts", weighted, tap_cov, weighted.conj(), optimize=True)
    white = np.einsum("tkl,l,skl->ts", regressor, prior, regressor.conj(), optimize=True)
    age = times-origin
    process = rho**abs(age[:,None]-age[None,:]) - rho**(age[:,None]+age[None,:])
    cov = initial + white*process
    return (cov+cov.conj().T)/2


def qpsk(rng, shape):
    return ((2*rng.integers(2,size=shape)-1)+1j*(2*rng.integers(2,size=shape)-1))/np.sqrt(2)


def noise(rng, shape):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)


def channel_matrix(lags, taps):
    n = len(taps)
    sources = np.arange(n)[:, None]-lags
    valid = (sources>=0)&(sources<n)
    t,l = np.nonzero(valid)
    mat = np.zeros((n,n),complex)
    mat[t,sources[t,l]] = taps[t,l]
    return mat


def fit_prior(family, parameters, fs, scs, lags, cp):
    """Frozen broad prior tied to scenario labels, with no current trace access."""
    if family == "native":
        _, carrier_hz, speed, delay_s, *_ = parameters
        doppler = carrier_hz * speed / 299_792_458.0
    else:
        delay_s, doppler = parameters[0] * cp / fs, parameters[1] * scs
    # Floor preserves support for uncertain taps, including sampled precursors.
    prior = 0.75*np.exp(-abs(lags)/(max(1.0, delay_s*fs))) + 0.01
    prior /= prior.sum()
    rho = float(np.exp(-max(20.0, np.pi*doppler)/fs))
    return prior, rho


def eval_case(snr, offset, context, settings, save):
    dat, cfg, true_h, raw_clean, standard_obs_noise, standard_rx_noise, g, abase, times, pidx, design, lags, regressor, prior, rho, inv, seed, family, metadata = context
    fs, power = cfg["sample_rate_hz"], cfg["power"]
    var = power*10**(-snr/10)
    raw_p = raw_clean + np.sqrt(var)*standard_obs_noise
    raw_n = np.sqrt(var)*standard_rx_noise
    y = (dat@g.T)@true_h.T + raw_n
    nominal_hz = metadata["common_hz"]-offset
    rep = cfg["pilot_period"]
    adjusted = raw_p*phase(pidx,-nominal_hz,fs)
    q = np.vdot(adjusted[:-rep],adjusted[rep:])
    repeat = nominal_hz+np.angle(q)*fs/(2*np.pi*rep)
    tested = np.r_[nominal_hz, repeat + settings["frequency_grid_radius_steps"] *
                          settings["candidate_hz_step"] * np.linspace(-1,1,
                              2*settings["frequency_grid_radius_steps"]+1)]
    profiling_start = perf_counter_ns()
    probes = raw_p[:, None]*np.exp(-2j*np.pi*pidx[:,None]*tested/fs)
    projected, posterior, decay, likelihood = covariance_action(design, probes, pidx, times, prior, rho, var)
    best = int(np.argmin(likelihood))
    freq = float(tested[best])
    mean = projected[:,:,best]
    repeat_mean = projected[:,:,1+settings["frequency_grid_radius_steps"]]
    raw_err_cov = induced_cov(regressor, posterior, decay, prior, times, pidx[-1], rho)
    prediction_us = (perf_counter_ns()-profiling_start)/1e3
    if save:
        check_mean, check_p = innovation_control(design,raw_p*phase(pidx,-freq,fs),pidx,times,prior,rho,var)
        if max(np.max(abs(check_mean-mean)), np.max(abs(check_p-posterior))) > 5e-11:
            raise RuntimeError("Kalman recursion differs from independent Wiener solve")
        if np.linalg.eigvalsh(raw_err_cov).min() < -1e-10:
            raise RuntimeError("Induced channel-error covariance is not PSD")
    long_ls = inv@adjusted
    checkpoint = Path(__file__)
    methods = [
        ("nominal_ls",nominal_hz,long_ls,False),
        ("repeated_ls",repeat,inv@(raw_p*phase(pidx,-repeat,fs)),False),
        ("wiener_at_repeat",repeat,repeat_mean,False),
        ("joint_frequency_wiener",freq,mean,False),
        ("joint_frequency_wiener_robust",freq,mean,True),
        ("oracle_current",metadata["common_hz"],None,False),
    ]
    metrics = {}
    blocks = np.repeat(np.arange(cfg["blocks"]),len(cfg["active"]))
    labels = np.tile(cfg["active"],cfg["blocks"])
    for method, hz, tap_mean, robust in methods:
        shifted = phase(times,-hz,fs)
        a = abase*shifted
        k = a@true_h@g
        left_est = a@true_h if tap_mean is None else abase@channel_matrix(lags,np.broadcast_to(tap_mean,(len(times),len(lags))))
        k_hat = left_est@g
        cn_obs = var*(a@a.conj().T)
        p_err = abase@raw_err_cov@abase.conj().T if robust else 0
        b = np.linalg.solve(k_hat@k_hat.conj().T + cn_obs + p_err,k_hat).conj().T
        x_hat = (y@a.T)@b.T
        rec = b@k
        wrong_r = np.signbit(x_hat.real)!=np.signbit(dat.real)
        wrong_i = np.signbit(x_hat.imag)!=np.signbit(dat.imag)
        mse_x = float(np.mean(abs(x_hat-dat)**2))
        xdiag = np.diag(rec)
        isi = np.where(blocks[:,None]!=blocks,rec,0)
        ici = rec-isi-np.diag(xdiag)
        measures = dict(ser=float((wrong_r|wrong_i).mean()),
            ber=float((wrong_r.mean()+wrong_i.mean())/2), mse=mse_x,
            unit_mse=float((np.linalg.norm(rec-np.eye(len(rec)))**2
                 + var*np.linalg.norm(b@a)**2)/len(rec)),
            diagonal_mismatch=float(np.mean(abs(xdiag-1)**2)),
            ici=float(np.linalg.norm(ici)**2/len(rec)), isi=float(np.linalg.norm(isi)**2/len(rec)),
            noise=float(var*np.linalg.norm(b@a)**2/len(rec)),
            estimated_frequency_hz=float(hz), relative_effective_csi_error=float(np.linalg.norm(k_hat-k)/np.linalg.norm(k)))
        if robust:
            measures.update(calibration_numerator=float(np.linalg.norm(k_hat-k)**2),
                            calibration_denominator=float(np.trace(p_err).real),
                            posterior_min_eigenvalue=float(np.linalg.eigvalsh(posterior).min()),
                            joint_prediction_wall_us=float(prediction_us))
        if save and method in ("repeated_ls","joint_frequency_wiener_robust","oracle_current"):
            key = f"tracking-{family}-{seed}-{method}"
            write_case(ROOT/"cases"/f"{key}.npz",{
                "case_id":key,"generation_command":"python -m ntn_v3.channel_tracking",
                "code_version":"4b231a121c24a067447f376256f418644acd9219",
                "config_sha256":sha256(PATH.read_bytes()+PHYSICAL.read_bytes()).hexdigest(),
                "producer_sha256":sha256(checkpoint.read_bytes()).hexdigest(),
                "seeds":{"channel":seed,"data":[seed,643]},
                "csi":{"scope":"current true oracle" if tap_mean is None else "causal preamble only",
                       "allocated_samples":[0,settings["training_preamble_samples"]],
                       "observation_rows":[int(pidx[0]),int(pidx[-1])+1],
                       "payload_start":int(times[0]),"sample_rate_hz":fs,"candidate_compensation_hz":tested.tolist()},
                "resources":{"tx_energy":float(np.linalg.norm(g)**2),"pilot_samples":settings["training_preamble_samples"],
                             "guard_samples":cfg["guard"],"snr_db":snr,"nominal_error_hz":offset},
                "original_metrics":{k:measures[k] for k in ("ser","ber","mse")},
            },H_true=true_h,left_est=left_est,G=g,A=a,B=b,Cn=var,x=dat,n=raw_n,y=y,x_hat=x_hat,K_eff=rec,
                time_index=times,frequency_index=labels,symbol_index=blocks,
                pilot_design=design,pilot_observed=raw_p,pilot_observation_indices=pidx,
                tap_prior_variance=prior,tap_lags=lags,tap_ar1=rho,tap_posterior_latest=posterior if robust else np.zeros((0,0)),
                processing_domain_cfo_hz=float(hz))
        metrics[method] = measures
    return metrics


def run_draw(job, cfg, settings, upstream):
    family, cell, pars, index, seed = job
    fft, cp, nblock = (cfg[k] for k in ("fft","cp","blocks"))
    active = np.asarray(cfg["active"])
    period, fs = cfg["pilot_period"], cfg["sample_rate_hz"]
    pilot_count = settings["training_preamble_samples"]
    n = nblock*(fft+cp)
    times = pilot_count+cfg["guard"]+np.arange(n)
    frame = int(times[-1])+1+cfg["guard"]
    if family == "native":
        trace, actual_lags, metadata = native(upstream,frame,fs,seed,pars)
    else:
        trace, actual_lags, metadata = synthetic(frame,fs,seed,pars[0]*cp,pars[1],fs/fft)
    lags = np.arange(cfg["configured_lag_bounds"][0],cfg["configured_lag_bounds"][1]+1)
    if not (lags[0]<=actual_lags[0] and actual_lags[-1]<=lags[-1]):
        raise ValueError("Trace goes beyond frozen estimator support")
    rng = np.random.default_rng(np.random.SeedSequence([seed,643]))
    pilot = np.tile(qpsk(rng,period),pilot_count//period)*np.sqrt(cfg["power"])
    pidx = np.arange(lags[-1], pilot_count+lags[0])
    design = pilot[pidx[:,None]-lags]
    local = trace[times-actual_lags[0]]
    h = channel_matrix(actual_lags,local)
    raw_clean = np.sum(pilot[pidx[:,None]-actual_lags]*trace[pidx-actual_lags[0]],axis=1)
    g_base = np.exp(2j*np.pi*np.arange(-cp,fft)[:,None]*active/fft)/np.sqrt(fft+cp)
    g = block_diag(*([g_base]*nblock))
    a_base = np.pad(np.exp(-2j*np.pi*active[:,None]*np.arange(fft)/fft)/np.sqrt(fft),
                    ((0,0),(cp,0)))
    a = block_diag(*([a_base]*nblock))
    src = np.arange(n)[:,None]-lags
    indices = (src>=0)&(src<n)
    regressor = np.transpose(g[src.clip(0,n-1)]*indices[:,:,None],(0,2,1))
    prior,rho = fit_prior(family,pars,fs,fs/fft,lags,cp)
    symbols = qpsk(rng,(cfg["frames"],g.shape[1]))
    z_p, z = noise(rng,len(pidx)), noise(rng,(cfg["frames"],n))
    context = (symbols,cfg,h,raw_clean,z_p,z,g,a,times,pidx,design,lags,regressor,prior,rho,
               np.linalg.pinv(design),seed,family,metadata)
    rows = {}
    for snr,ofst in itertools.product(settings["snr_db"],settings["residual_hz"]):
        save = index == 0 and snr == 15 and ofst == 180
        rows[f"{snr}:{ofst}"] = eval_case(snr,ofst,context,settings,save)
    return dict(seed=seed,family=family,cell=cell,parameters=pars,
                true_taps_sha256=sha256(np.ascontiguousarray(trace).view(np.uint8)).hexdigest(),rows=rows)


def summarize(rows,settings):
    report = {}
    rng = np.random.default_rng(settings["bootstrap_seed"])
    for family in ("native","synthetic"):
        sample = [r for r in rows if r["family"]==family]
        points = {}
        for key in sample[0]["rows"]:
            reference = np.array([r["rows"][key]["repeated_ls"]["ser"] for r in sample])
            cells = sorted(set(r["cell"] for r in sample))
            bycell = [np.array([i for i,r in enumerate(sample) if r["cell"]==c]) for c in cells]
            idx = np.column_stack([rng.choice(c,(settings["bootstrap_draws"],len(c)),replace=True) for c in bycell])
            agg = {}
            for method in sample[0]["rows"][key]:
                results = [r["rows"][key][method] for r in sample]
                values = np.array([d["ser"] for d in results])
                diffs = reference-values
                agg[method] = dict(mean_ser=float(values.mean()),delta_vs_repeat_ls=float(diffs.mean()),
                    exploratory_stratified_paired_95_ci=np.quantile(diffs[idx].mean(axis=1),[.025,.975]).tolist(),
                    mean_effective_csi_error=float(np.mean([d["relative_effective_csi_error"] for d in results])))
                if method.endswith("_robust"):
                    agg[method]["observed_over_predicted_covariance_trace"] = (
                        sum(d["calibration_numerator"] for d in results)/sum(d["calibration_denominator"] for d in results))
                    agg[method]["median_joint_prediction_wall_us"] = float(np.median([d["joint_prediction_wall_us"] for d in results]))
            points[key]=agg
        report[family] = dict(independent_draws=len(sample), cells=len(cells), summary=points)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    cfg, settings = (json.loads(p.read_text()) for p in (PHYSICAL,PATH))
    cfg["power"] = len(cfg["active"])/(cfg["fft"]+cfg["cp"])
    candidates = [("native",cfg["native_scenarios"],settings["native_per_cell"]),
                  ("synthetic",settings["synthetic_cells"],settings["synthetic_per_cell"])]
    jobs = [(family,cell,params,index,settings["seed_begin"]+f*1000+cell*count+index)
            for f,(family,scenarios,count) in enumerate(candidates)
            for cell,params in enumerate(scenarios) for index in range(count)]
    upstream = load_upstream()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda job:run_draw(job,cfg,settings,upstream),jobs))
    row = dict(protocol=settings,config_hash=sha256(PATH.read_bytes()+PHYSICAL.read_bytes()).hexdigest(),
               source_hash=sha256(Path(__file__).read_bytes()).hexdigest(),
               upstream_version=upstream.revision,summary=summarize(rows,settings),draws=rows)
    pending = REPORT.with_suffix(".partial")
    pending.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    pending.replace(REPORT)
    print({family:data["independent_draws"] for family,data in row["summary"].items()},flush=True)


if __name__ == "__main__":
    main()
