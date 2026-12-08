# V2-A channel audit

The reference pilot has a 16-point FFT, a 4-sample CP, active bins ±1…±4, and four adjacent OFDM blocks at 480 kHz. Its subcarrier spacing is 30 kHz and its CP is 8.333 μs. Each audit trace uses 115,200 aligned samples over 240 ms, with independently assigned nominal channel seeds frozen before the formal run. Speed and Doppler-sign sweeps reuse the associated native channel seed for pairing. [Frozen protocol](../../configs/ntn_v2/a_channels.json) · [Simulator mechanism and source hashes](../../research/ntn_v2-openntn-mechanism.md)

| Channel | Construction | Nominal frequency for compensation |
| --- | --- | ---: |
| CH0 | Identity | 0 Hz |
| CH1 | Static unit-energy synthetic channel, lags 0 and 2 samples | 0 Hz |
| CH2 | Static unit-energy synthetic channel, lags 0, 2 and 8 samples | 0 Hz |
| CH3 | CH1 with a signed common constant frequency | +12,000 Hz |
| CH4 | CH3 plus a constant oscillator residual of +180 Hz, equivalent to +0.09 ppm at 2 GHz | +12,000 Hz |
| CH5 | Native 2 GHz OpenNTN TDL-A, 0.1 μs profile scale, 50 m/s terminal speed | +12,000 Hz |
| CH6 | Native 2 GHz OpenNTN TDL-A, 10 μs profile scale, 50 m/s terminal speed | +12,000 Hz |
| CH7 | CH2 reference multipath with a common frequency offset and physical short-arc chirp with timing drift | +12,000 Hz |

CH5 and CH6 use an explicit 12 kHz scenario setting, supplied as the floating-point satellite shift to the 600 km, 50° TDL. Their 50 m/s speed represents 180 km/h with a terminal Doppler limit of 333.564 Hz at 2 GHz. CH4 isolates phase by design. CH7 uses a local expansion about the overhead point of a 600 km circular orbit over a nonrotating spherical Earth. Writing \(R\) for Earth's radius, \(r=R+h\), and \(\mu\) for Earth's gravitational parameter, the range acceleration is \(R\mu/(r^2 h)\). The extra delay is \(\Delta\tau(t)=\ddot\rho t^2/(2c)\). It produces both the signed sinc coordinate offset \(F_s\Delta\tau(t)\) and the carrier phase \(-2\pi f_c\Delta\tau(t)\), for a frequency slope of −581.049668419 Hz/s. The registered constant 12 kHz is independently added to this local curvature control. The absolute geometric propagation delay is outside the aligned channel API. [Channel implementation](../../ntn_v2/channels.py)

## Run and evidence

```bash
OPENBLAS_NUM_THREADS=1 pixi run --locked python -B -m ntn_v2.audit_channels \
  --upstream-root /home/alan/waveformDesign-ntn-source
OPENBLAS_NUM_THREADS=1 pixi run --locked python -B -m unittest discover \
  -s tests -p test_ntn_v2_channels.py
```

The output JSON embeds the protocol, provenance, acceptance booleans, signed-lag and physical-path PDPs, Doppler spectra moments, finite-record temporal correlations and variation statistics. The companion compressed NPZ contains CH5's complete raw complex128 taps, including propagation tails, and an explicit manifest for other scenarios' and sweeps' every-16th-sample diagnostic traces. Row `i` is at physical time `(row_zero_sample + i * row_stride_samples) / physical_sample_rate_hz`. Each column corresponds to increasing signed lag from `first_lag`. For CH5/CH6 the separate CIR arrays come from a direct same-seed TDL replay audited against the original worker's projections. These arrays share the tap time origin and list columns by path delay. All metrics use original full-rate rows. [Audit runner](../../ntn_v2/audit_channels.py) · [Metrics](../../results/ntn_v2/a-channel-audit.json) · [Raw taps and archive manifest](../../results/ntn_v2/a-channel-taps.npz)

Doppler moments use the power sum across columns of the complex FFT, with periodic Hann weighting and no zero padding or demeaning. The full-trace bin spacing is 4.1667 Hz, ENBW is 6.25 Hz, and a pure bin-centered tone has measured centered RMS 2.4056 Hz due to the window. Each 60 ms quarter has 16.667 Hz bins and is used to track CH7's changing common centroid. The coherence crossing is the first normalized vector autocorrelation magnitude below 0.5. Correlations sum over time and matched columns, with a separate energy normalization for each side of the overlap. A constant common frequency rotates the complex correlation and preserves its magnitude. Relative vector change measures the combined phase and gain difference. For PDP variation the audit compares adjacent 20-sample (symbol) and 480-sample (1 ms) windows, including changes in power, delay centroid, delay RMS and normalized PDP. The discrete effective delay span is the equal-tail central 99% interval. The energy outside signed lags `[0,4]` uses the causal CP window and includes negative sinc coefficients. A single seed per scenario gives a representative realization at the reported duration. [Metric definitions](../../ntn_v2/audit_channels.py)

## Measured channels

| Channel | Raw centroid (Hz) | Compensated centroid (Hz) | Centered RMS raw / compensated (Hz) | Signed lag support | RMS delay (μs) | Central 99% span (μs) | Power outside causal CP | Compensated coherence to 0.5 (ms) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| CH0 | 0 | 0 | 2.406 / 2.406 | 0…0 | 0 | 0 | 0% | >120 |
| CH1 | 0 | 0 | 2.406 / 2.406 | 0…2 | 1.299 | 4.167 | 0% | >120 |
| CH2 | 0 | 0 | 2.406 / 2.406 | 0…8 | 6.729 | 16.667 | 21.228% | >120 |
| CH3 | 12,000 | 0 | 2.406 / 2.406 | 0…2 | 1.299 | 4.167 | 0% | >120 |
| CH4 | 12,180 | 180 | 2.406 / 2.406 | 0…2 | 1.299 | 4.167 | 0% | >120 |
| CH5 | 11,990.389 | −9.611 | 246.240 / 246.240 | −6…7 | 0.421 | 2.083 | 0.415% | 0.700 |
| CH6 | 11,989.733 | −10.267 | 243.306 / 243.306 | −6…20 | 9.966 | 31.250 | 35.052% | 0.721 |
| CH7 | 11,930.275 | −69.725 | 19.871 / 19.871 | −6…15 | 6.730 | 16.667 | 21.241% | 4.408 |

For terminal speeds 0, 3, 20, 50 and 100 m/s, the nominal-compensated RMS Doppler values are 2.406, 13.892, 94.549, 246.240 and 478.330 Hz for CH5, and 2.406, 12.729, 95.985, 243.306 and 476.366 Hz for CH6. Switching the native satellite input across −12 kHz, 0 and +12 kHz at the same seed matched a common signed phase rotation to within \(2.83\times10^{-12}\) relative error. The same-seed native CIR replay reproduced the worker taps with relative errors of \(1.28\times10^{-16}\) for CH5 and \(1.25\times10^{-16}\) for CH6. The three independent path RMS Doppler values at the 50 m/s nominal speed were 233.563, 222.829 and 237.167 Hz for CH5 and 242.203, 242.325 and 248.586 Hz for CH6. Their physical-path RMS delays were 0.1005 and 9.9027 μs respectively. [Speed, signed shift and CIR data](../../results/ntn_v2/a-channel-audit.json)

The nominal-compensated relative tap-vector RMS change across one symbol and 1 ms was 0.06385 and 1.3290 for CH5 and 0.06207 and 1.2970 for CH6. For the same intervals, the adjacent normalized lag-PDP total variation averaged 0.00722 and 0.01864 for CH5 and 0.02685 and 0.25102 for CH6. The native path delays were fixed throughout both traces. CH7's quarter-spectrum centroid slope was −581.0432 Hz/s and its changing common phase accounts for the measured coherence loss. All seven registered acceptance checks and the three focused integration tests passed. [Window variation and acceptance](../../results/ntn_v2/a-channel-audit.json) · [Integration tests](../../tests/test_ntn_v2_channels.py)
