"""Generate absolute-time SISO taps directly from the public OpenNTN API."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np


def generate(sample_count, sample_rate_hz, seed, model_name, carrier_hz,
             speed, delay_s, height, elevation, common_hz):
    """Sample the documented TDL CIR and project it onto integer sample delays."""
    import torch
    from openntn import TDL
    from sionna.phy import config

    if sample_count < 1 or not 0 <= seed < 2**31 or sample_rate_hz <= 0:
        raise ValueError("Invalid sample count, seed, or sampling frequency")
    torch.set_num_threads(1)
    config.seed = seed
    model = TDL(model=model_name, delay_spread=delay_s, carrier_frequency=carrier_hz,
                elevation_angle=elevation, satellite_height=height, doppler_shift=common_hz,
                min_speed=speed, max_speed=speed, precision="double", device="cpu")
    delays = model.delays.detach().cpu().numpy().reshape(-1)
    first = -6
    last = int(np.ceil(np.max(delays) * sample_rate_hz)) + 6
    lags = np.arange(first, last + 1, dtype=np.int64)
    # OpenNTN's clock starts at zero. Align the common carrier phase to the
    # absolute sample convention in which row zero corresponds to first lag.
    size = sample_count + len(lags) - 1
    paths, observed_delays = model(1, size, sample_rate_hz)
    delays = observed_delays.detach().cpu().numpy().reshape(-1)
    coefficients = paths.detach().cpu().numpy().reshape(len(delays), size).T
    taps = coefficients @ np.sinc(lags[:, None] - delays * sample_rate_hz).T
    taps *= np.exp(2j * np.pi * common_hz * first / sample_rate_hz)
    metadata = dict(kind="native_public", seed=int(seed), sample_rate_hz=sample_rate_hz,
                    model=model_name, carrier_hz=carrier_hz, terminal_speed_mps=speed,
                    delay_spread_s=delay_s, height_m=height, elevation_deg=elevation,
                    common_hz=common_hz, drift_hz_per_s=0.0, path_delays_s=delays.tolist(),
                    source=dict(openntn=version("openntn"), sionna=version("sionna"),
                                torch=str(torch.__version__), phase_origin="signed-time sample zero",
                                native_geometry="fixed TDL profile"))
    return taps, lags, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--parameters",type=Path,required=True)
    args = parser.parse_args()
    settings = json.loads(args.parameters.read_text())
    taps, lags, data = generate(**settings)
    with args.trace.open("wb") as stream:
        np.savez_compressed(stream,taps=taps,lags=lags,metadata_json=np.asarray(json.dumps(data)))


if __name__ == "__main__":
    main()
