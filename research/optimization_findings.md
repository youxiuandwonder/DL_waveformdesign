# NTN V3 transmit and E4 evidence

The comparison uses the original C grid (FFT 16, CP 4 samples, 480 kHz, 30 kHz spacing, four blocks, eight active carriers). V2 remains intact. The frozen protocols are optimization_protocol.json and optimization_ser_protocol.json in research/.

## Native replication

CH6, 12 fresh development realizations, 24 fresh paired test realizations. T0-T8 have explicit CP controls. Each receiver capability uses its own fixed global candidate chosen from all nine families on the development set. Test words and noise are paired. Primary effects are adaptive T4 vs receiver-matched CP.

| SNR and receiver | T4 gain in SER pp | Bonferroni-adjusted interval in pp | T4 gain over best global fixed in pp | T5 gain over CP in pp (descriptive) |
|---|---:|---:|---:|---:|
| 10 dB R5 | 0.4984 | 0.3387 to 0.6785 | -0.0281 | 0.5173 |
| 20 dB R1 | 0.4806 | 0.2785 to 0.7306 | 0.1558 | 0.3284 |
| 20 dB R2 | 0.5095 | 0.3003 to 0.7630 | 0.1421 | 0.5085 |

The three primary intervals exceed the frozen 0.2 pp threshold. None of the exploratory comparisons with the global fixed baseline supports a 0.2 pp gain. On the same cells the paired mean gain from receiver-only CP R0 to the matched receiver is 6.9265, 1.7265, and 2.9286 pp. Joint vs sequential T4 gains are 0.5089, 0.4370, and 0.4658 pp, exploratory. A fresh 8192-word resource test retained all selected T4/T5 configurations and every paired primary gain.

At 10 dB R5, reconstruction of the two extremes verifies G = G0 U with unitary U. Propagated observation covariance is invariant and K_eff is unitarily similar to the CP K_eff. Analytical trace MSE changes by less than 2e-16. Thus the native finite-QPSK SER change can arise through the symbol decision coordinates and their noise/interference distribution without reducing trace MSE. This control does not extend the SER conclusion to unseen NTN configurations or deployable CSI.

## Continuous C-grid references

Thirty family/channel cells include T0-T8 and cross-block X4. The MSE objective analytically eliminates each support-limited receiver row. The implementation checks complex chart matrices against V2 at generic coordinates and performs central-difference checks of the profiled gradient. Budgets are 12, 48 and 160 L-BFGS iterations over three starts. Each cell includes diagonal, ICI, ISI, noise, and three separate Gram diagnostics. X4 uses a complete four-block transmit buffer and its lookahead is quantified in the resource replay. T7 covers a fixed CP-local chart only and T5 continuous optimization fixes the carrier permutation to identity.

The initial T8 points passed the two frozen 64-word resource banks but failed the fresh 8192-word OOB measurement by about 0.10, 0.24 and 0.10 dB. The repair uses the expected OOB spectral power computed directly from the synthesis operator and independent unit-covariance inputs, with a fixed 0.05 dB reserve. It uses no words from the independent challenge in the objective. All three repaired points passed the new independent 8192-word resource bank.

| Case | CP analytical actual MSE | Repaired T8 actual MSE | CP observed SER | Repaired T8 observed SER | New OOB slack dB |
|---|---:|---:|---:|---:|---:|
| CH4 R0 oracle | 0.059205 | 0.044432 | 0.1038% | 0/65536 | -0.0352 |
| CH6 R5 oracle | 0.229779 | 0.103927 | 9.7397% | 0.7645% | -0.0722 |
| CH6 R1 observed | 0.083621 | 0.063997 | 0.2670% | 0.0015% | -0.0545 |

The last row uses the same estimated CSI at both ends. It does not establish deployability under delayed TX CSI. Each cell represents one channel, and the repaired optimizer still exhausted its allowed 80- and 240-iteration runs. Approximate KKT residuals range from 2.6e-5 to 7.6e-3. Treat the T8 points as feasible budget-limited controls and keep the high-dimensional convergence issue open. The energy-only analytic control is limited to a two-mode toy problem and agrees with the exhaustive grid. Dense waveform online synthesis, its future-symbol access, and practical RF constraints remain open.

A separate exploratory joint SER search used 32/128/512/2048 nested design words with independent held words on one native CH6 realization. T4 dropped from a design/held SER split of 6.00%/35.79% with 32 words to 18.24%/18.64% with 2048. CP plus analytic LMMSE gave held conditional SER 18.89%. The 2048-word T8 candidate reached held 9.17% but failed the independent OOB measurement by 0.414 dB. Its objective result is a negative feasibility control.

## Reproduction

Run from the repository root in the existing Pixi environment with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.

    python -m ntn_v3.optimization_confirmation
    python -m ntn_v3.optimization_continuous
    python -m ntn_v3.optimization_ser
    python -m ntn_v3.optimization_adversarial
    python -m ntn_v3.optimization_repair
    python -m audit.independent_reference results/ntn_v3/optimization/cases/*.npz --output results/ntn_v3/optimization/independent-verification.json

The numeric reports are under results/ntn_v3/optimization/. Raw NPZ cases have sibling SHA-256 manifests. The independent verifier reconstructed 36 cases. Optimization and native case generation use the pinned upstream adapter and OpenNTN. Reconstructing the evidence only requires NumPy and SciPy. The sampled resource convention is a baseband frame FFT/resampling test and does not establish compliance with an RF mask.
