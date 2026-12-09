# Independent QPSK link audit

`independent_reference.py` imports only the standard library, NumPy, and SciPy. It can be copied with the case NPZ and its sibling JSON onto an independent machine. It checks the SHA-256 before loading and prohibits pickle. Run one or more cases with `python independent_reference.py case.npz --output verification_report.json`.

The repository also includes paired diagnostics. Use `python -m audit.counterfactuals case.npz --output ablations.json` for A0–A7 and the 16 joint ablations of per-symbol phase correction, ICI, ISI, and raw noise. A8 and A9 require a separately archived refit receiver. Use `python -m audit.anomalies case.npz --output anomalies.json` for single-case triggers, and `--compare TYPE candidate.npz reference.npz` for paired method checks. Comparison types are listed in `audit/anomalies.py`. An operator swap is executed only when both files contain identical true channel, analysis, covariance, words, and noise. The swapped receiver is used as archived and may be mismatched to the swapped transmitter. This is a diagnostic intervention. Any claim about a method under a fresh refit requires a separate experiment.

## Case format 1

All operators map complex column vectors. Word realizations are serialized with one row per word and ordinary matrix transposes in the batched implementation. The native complex precision and dimensions are stored per array. A compression step leaves values unchanged.

| Field | Shape | Meaning |
|---|---|---|
| `H_true` | raw rx × tx | True physical time-domain matrix including the archived tx and rx support |
| `H_est` | raw rx × tx | Raw time-domain estimate when available |
| `left_est` | analysis × tx | Estimated effective analysis-domain channel. At least one of this field and H_est is required |
| `G` | tx × symbols | Transmitter including CP, redundant samples, and any shaping |
| `A` | analysis × raw rx | Synchronization, slicing, and basic analysis |
| `B` | symbols × analysis | Equalizer |
| `Cn` | scalar, raw rx, or raw rx × raw rx | Raw complex noise covariance, with scalar interpreted as independent equal variance and vector as the diagonal |
| `x` | words × symbols | Unit-energy Gray QPSK in transmitted symbol order |
| `n` | words × raw rx | Sampled raw time-domain noise before A |
| `y` | words × raw rx | Raw received signal after adding n |
| `x_hat` | words × symbols | Recovered soft symbols prior to decisions |
| `K_eff` | symbols × symbols | Actual analytical equivalent link |
| `symbol_index` | symbols | Per-coordinate integer OFDM block label |
| `frequency_index` | symbols | Per-coordinate integer bin label, signed bins permitted |
| `time_index` | raw rx | Optional strictly increasing sample index or timestamp. Record units and origin in metadata |
| `metadata_json` | scalar Unicode string | Case provenance and dtype/shape inventory |

Use `audit.evidence.write_case(path, metadata, **arrays)` with the raw runtime objects. The writer records dtypes, shapes, and the digest. Required provenance fields are `case_id`, `generation_command`, `code_version`, `config_sha256`, `seeds`, `csi`, `resources`, and `original_metrics` containing empirical `ser`, `ber`, and `mse`. The producer should include absolute acquisition and use times, physical parameters, normalization, and feasibility residuals when the experiment supplies them. Positive `constraint_residuals` represent violations. Archive dirty development code provenance by including relevant source digests in metadata or the run manifest.

## Reconstruction checks

The independent script explicitly propagates `x Gᵀ Hᵀ + n` in two matrix products, applies the archived A and B, and reconstructs each energy term. It uses the least precise numeric field and a magnitude-weighted forward error budget for alternate matrix contraction orders. It reconstructs all four Gram or effective-link comparisons separately. Energies contributing to MSE are divided by the number of scalar transmitted symbols. The orthogonality off-diagonal energy is an unnormalized squared Frobenius norm. The script checks full covariance for Hermitian positive semidefiniteness when provided.

Hard SER, BER, and MSE are calculated on the same archived words and noise. Positive signs are assigned to real and imaginary axis ties. The expected MSE assumes unit symbol covariance and independent zero-mean noise. Analytic SER conditional on the finite set of archived words assumes proper Gaussian noise. A3 and A4 remove the selected off-diagonal terms from the noiseless response while retaining the original remaining terms. Phase correction rotates the whole perturbed response including its noise. Oracle diagnostics should never be cited as implementable link performance. Above-benchmark trigger rates are empirical and descriptive. A finite seed repeat or a single archived realization supplies no population-level confirmation.

