"""Geometry-only timing and common-carrier prediction for a circular LEO pass."""

from hashlib import sha256
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

EARTH = 6_371_000.0
C = 299_792_458.0
MU = 3.986004418e14
CONF = Path("configs/ntn_v3/orbit_geometry.json")
RESULT = Path("results/ntn_v3/orbit_geometry.json")


def state(time, height, central_angle):
    """Slant range and range velocity on a planar circular orbit.

    The observer is stationary, the orbit is on a sphere, and the time axis is
    the tabulated propagation time with first-order Doppler. Pass phase and
    altitude uncertainties are explicit. Multipath is outside this model.
    """
    radius = EARTH + height
    speed = np.sqrt(MU/radius**3)
    angle = central_angle + speed*np.asarray(time)
    slant = np.sqrt(height**2+4*EARTH*radius*np.sin(angle/2)**2)
    rate = speed*EARTH*radius*np.sin(angle)/slant
    return slant, rate


def central_for_elevation(height,elevation):
    # Along the track, solve the receiver's line-of-sight elevation.
    radius = EARTH+height
    horizon = np.arccos(EARTH/radius)
    target = np.deg2rad(elevation)
    return brentq(lambda a:np.arctan2(radius*np.cos(a)-EARTH,radius*np.sin(a))-target,0,horizon)


def predict_one(frequency,height,elevation,sign,rng,cfg):
    truth_angle = sign*central_for_elevation(height,elevation)
    angular_velocity = np.sqrt(MU/(height+EARTH)**3)
    noisy_height = height + rng.normal(0,cfg["altitude_std_m"])
    noisy_angle = truth_angle + angular_velocity*rng.normal(0,cfg["clock_offset_std_s"])
    payload_t = np.arange(cfg["analysis_samples"])/cfg["sample_rate_hz"]
    payload_range,payload_rate = state(payload_t,height,truth_angle)
    entries = []
    for age in cfg["rx_csi_age_s"]:
        t_ref = -age
        lag_range,lag_rate = state(t_ref,height,truth_angle)
        if age <= 0:
            raise ValueError("Prediction must only have access to past anchors")
        probe_duration = min(age/2,cfg["phase_update_interval_s"])
        older_range,_ = state(t_ref-probe_duration,height,truth_angle)
        pilot_rate = (lag_range-older_range)/probe_duration
        guess_ref,guess_ref_rate = state(t_ref,noisy_height,noisy_angle)
        guess_payload,guess_payload_rate = state(payload_t,noisy_height,noisy_angle)
        # A calibrated prediction uses two past unwrapped geometry observations.
        straight = lag_range + pilot_rate*(payload_t-t_ref)
        corrected = lag_range + (guess_payload-guess_ref) + (pilot_rate-guess_ref_rate)*(payload_t-t_ref)
        raw_predict = lag_range + guess_payload-guess_ref
        baselines = {
            "last_range_constant_frequency": (straight, np.broadcast_to(pilot_rate,payload_rate.shape)),
            "broadcast_geometry": (raw_predict,guess_payload_rate),
            "past_range_velocity_anchored_geometry": (corrected,guess_payload_rate+pilot_rate-guess_ref_rate),
        }
        for name,(prediction,pred_rate) in baselines.items():
            time_error = (payload_range-prediction)/C
            wrapped = np.angle(np.exp(-2j*np.pi*frequency*time_error))
            residual_hz = -frequency*(payload_rate-pred_rate)/C
            timing_shift = np.rint(time_error/cfg["timing_quantum_s"])
            entries.append(dict(age_s=age,method=name,delay_error_samples=float(
                abs(time_error[0])/cfg["timing_quantum_s"]),conditional_sample_slip=int(abs(timing_shift[0])),
                common_phase_abs_radians=float(abs(wrapped[0])),
                phase_only_noiseless_qpsk_error=float(np.mean(abs(wrapped)>np.pi/4)),
                residual_cfo_rms_hz=float(np.linalg.norm(residual_hz)/np.sqrt(len(residual_hz))),
                residual_cfo_rms_scs=float(np.linalg.norm(residual_hz)/np.sqrt(len(residual_hz))
                                           /cfg["subcarrier_spacing_hz"])))
    control_time = np.linspace(-.32,.32,25)
    h_step = .001
    numerical = (state(control_time+h_step,height,truth_angle)[0] -
                 state(control_time-h_step,height,truth_angle)[0])/(2*h_step)
    analytical = state(control_time,height,truth_angle)[1]
    if np.max(abs(numerical-analytical))>5e-5:
        raise RuntimeError("Analytic range velocity differs from central difference")
    return entries


def main():
    cfg = json.loads(CONF.read_text())
    rows = []
    for group, (f,h,e) in enumerate(itertools.product(cfg["carrier_hz"],cfg["config_altitude_m"],
                                                       cfg["elevation_deg"])):
        for k in range(cfg["independent_orbits_per_cell"]):
            seed = cfg["seed"]+group*cfg["independent_orbits_per_cell"]+k
            sign = -1 if k%2 else 1
            rng = np.random.default_rng(seed)
            records = predict_one(f,h,e,sign,rng,cfg)
            rows.append(dict(frequency_hz=f,height_m=h,elevation_deg=e,seed=seed,trajectory=sign,scores=records))
    scopes = {}
    for f in cfg["carrier_hz"]:
        for age in cfg["rx_csi_age_s"]:
            methods = {}
            names = sorted(set(r["method"] for r in rows[0]["scores"]))
            for method in names:
                scores = [r for p in rows if p["frequency_hz"]==f for r in p["scores"]
                          if r["age_s"]==age and r["method"]==method]
                methods[method] = {k:float(np.mean([r[k] for r in scores])) for k in
                                   ("residual_cfo_rms_hz","delay_error_samples","phase_only_noiseless_qpsk_error")}
            scopes[f"{f}:{age}"] = methods
    result = dict(input_sha256=sha256(CONF.read_bytes()).hexdigest(),code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope="fixed circular-orbit truth with synthetic metadata-error draws and two past ideal unwrapped range observations",
                  rows=rows,summary=scopes)
    RESULT.parent.mkdir(parents=True,exist_ok=True)
    partial = RESULT.with_suffix(".partial")
    partial.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    partial.replace(RESULT)
    print(f"{len(rows)} geometry/metadata draws",flush=True)


if __name__=="__main__":
    main()
