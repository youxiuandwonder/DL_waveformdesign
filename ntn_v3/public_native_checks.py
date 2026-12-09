"""Exercise OpenNTN independently and compare common A/B support to history."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .openntn_public import generate

CONFIG = Path("configs/ntn_v3/public_native.json")
RESULT = Path("results/ntn_v3/optimization/public-native.json")


def explicit(taps, lags, count):
    # An explicit signed-lag matrix with all output rows.
    data_index = np.arange(lags[0], count+lags[-1])[:, None] - lags
    actual = (data_index>=0)&(data_index<count)
    rows, cols = np.nonzero(actual)
    matrix = np.zeros((len(taps),count),dtype=complex)
    matrix[rows,data_index[rows,cols]] = taps[rows,cols]
    return matrix


def direct(taps, lags, x):
    # Independently stream one convolution per delay, then align to full output.
    y = np.zeros(len(taps),complex)
    for k, lag in enumerate(lags):
        start = int(lag-lags[0])
        y[start:start+len(x)] += taps[start:start+len(x),k] * x
    return y


def legacy_check(taps,lags,n,model,seed,settings):
    from ntn.link import load_upstream

    upstream = load_upstream()
    ch = upstream.generate_openntn_channel(
        n, sample_rate_hz=settings["sample_rate_hz"], seed=seed,
        model=model, carrier_hz=settings["carrier_hz"], terminal_speed_mps=settings["speed"],
        delay_spread_s=settings["delay_s"], height_m=settings["height"],
        elevation_deg=settings["elevation"], satellite_doppler_hz=settings["common_hz"],
        backend="openntn21",
    )
    if ch.first_lag != lags[0] or ch.taps.shape != taps.shape:
        return dict(same_support=False, historical_shape=list(ch.taps.shape))
    error = np.linalg.norm(ch.taps-taps)
    return dict(same_support=True,max_abs=float(np.max(abs(ch.taps-taps))),
                relative_frobenius=float(error/np.linalg.norm(ch.taps)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-legacy",action="store_true")
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    settings = {k:cfg[k] for k in ("sample_rate_hz","carrier_hz","speed","delay_s","height",
                                   "elevation","common_hz")}
    count = cfg["sample_count"]
    rows = []
    for model in cfg["models"]:
        for seed in cfg["seeds"]:
            taps,lags,metadata = generate(count,seed=seed,model_name=model,**settings)
            digest = sha256(np.ascontiguousarray(taps).view(np.uint8)).hexdigest()
            rng = np.random.default_rng(seed+30000)
            x = rng.normal(size=count) + 1j*rng.normal(size=count)
            mat = explicit(taps,lags,count)
            indices = (0,count//2,count-1)
            probe_residual = max(float(np.max(abs(direct(taps,lags,np.eye(1,count,i).ravel())-mat[:,i])))
                                 for i in indices)
            forward_residual = float(np.max(abs(direct(taps,lags,x)-mat@x)))
            if max(probe_residual,forward_residual)>1e-12:
                raise RuntimeError("Signed-lag matrix did not match direct propagation")
            record = dict(model=model,seed=seed,source=metadata,signed_support=[int(lags[0]),int(lags[-1])],
                          probe_residual=probe_residual,forward_residual=forward_residual,tap_sha256=digest)
            if args.compare_legacy and model in cfg["confirm_models"]:
                record["legacy_comparison"] = legacy_check(taps,lags,count,model,seed,settings)
            rows.append(record)
        print(model,len(cfg["seeds"]),flush=True)
    result = dict(actual_draws=len(rows), independent_tap_hashes=len(set(r["tap_sha256"] for r in rows)),
                  config_sha256=sha256(CONFIG.read_bytes()).hexdigest(), cases=rows)
    RESULT.parent.mkdir(parents=True,exist_ok=True)
    target = RESULT.with_suffix(".partial")
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    target.replace(RESULT)


if __name__=="__main__":
    main()
