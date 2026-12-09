"""SISO tabulated NTN reference profiles. TS 38.101-5 V17.6.0, Annex B."""

import numpy as np

PROFILES = {
    "NTN-TDLA100-200": ([0,110,285],[0.,-4.7,-6.5], [False,False,False]),
    "NTN-TDLC5-200": ([0,0,60],[-.6,-8.9,-21.5],[True,False,False]),
}


def generate(profile, seed, count, sample_rate_hz, max_doppler_hz=200, tones=32):
    """Signed-sinc sampled views of tabulated delays, with classical diffuse spectrum.

    Only the tabulated delay/power and maximum Doppler parameters are normative
    here. The finite sum-of-sinusoids SISO realization and LOS phase are
    simulator choices. The common orbital shift is already compensated.
    """
    delays, power_db, los = PROFILES[profile]
    delays=np.array(delays)*1e-9
    power=10**(np.array(power_db)/10)
    power/=power.sum()
    rng=np.random.default_rng(seed)
    last=int(np.ceil(delays.max()*sample_rate_hz))+6
    lags=np.arange(-6,last+1)
    t=np.arange(lags[0],count+last)/sample_rate_hz
    dopplers=[]
    paths=[]
    for p,is_los in zip(power,los):
        if is_los:
            # Fixed common-compensated LOS. Diffuse terms evolve independently.
            speed=np.array([0.])
        else:
            angle=2*np.pi*(np.arange(tones)+rng.random(tones))/tones
            speed=max_doppler_hz*np.cos(angle)
        initial=rng.uniform(-np.pi,np.pi,len(speed))
        coeff=np.sqrt(p/len(speed))*np.exp(1j*(2*np.pi*np.outer(t,speed)+initial)).sum(axis=1)
        dopplers.append(speed)
        paths.append(coeff)
    h=np.column_stack(paths)@np.sinc(lags[:,None]-sample_rate_hz*delays).T
    spectrum=np.concatenate(dopplers)
    weight=np.concatenate([np.full(len(d),p/len(d)) for d,p in zip(dopplers,power)])
    mean=spectrum@weight
    mu=power@delays
    metadata=dict(profile=profile,seed=seed,source="TS 38.101-5 V17.6.0 Tables B.2.1-2/3, B.2.2-1",
                  path_delays_s=delays.tolist(),normalized_powers=power.tolist(),los=los,
                  nominal_maximum_doppler_hz=max_doppler_hz,
                  realized_frequency_extreme_hz=float(abs(spectrum).max()),
                  designed_path_rms_delay_s=float(np.sqrt(power@(delays-mu)**2)),
                  designed_doppler_rms_hz=float(np.sqrt(weight@(spectrum-mean)**2)),
                  assumed_common_offset_hz=0)
    return h,lags,metadata
