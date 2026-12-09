# NTN V3 Phase 4 boundary and fixed-waveform controls

All results use the original 16-point C grid with four CP samples, a 480 kHz sample rate, 30 kHz carrier spacing, 32 QPSK payload symbols, and common paired data/noise within each channel. Frozen settings are in configs/ntn_v3/mechanism_*.json, and results and SHA-256 evidence manifests are in results/ntn_v3/mechanism_*/. OpenNTN is used only for the native stage.

## Independent nine-regime boundary sweep

The development set consists of 36 independent channels. The exploration uses 90 disjoint channels with three maximum path-delay/CP ratios (0.4, 1.0, 2.5), three power-weighted RMS path-Doppler/SCS ratios (0.002, 0.02, 0.12), and SNR 0 and 15 dB. Degree of support includes R0, causal R4, and unrestricted R5. Measured post-channel delay and Doppler values are preserved separately from target path ratios. In a given synthetic draw, the old and payload operators come from one physical trajectory. TX can see an exact old snapshot ending 8 ms before payload; RX uses a signed-lag LS fit on pre-payload pilot samples. This is a causal information-bound counterfactual with ideal common synchronization, not a verified physical link with an implemented feedback channel. Transmission assumes the receiver knows the selected codebook member.

The registered 15 dB R4c contrast of lagged T4/T5/T6 selection vs an all-family fixed waveform selected on development pilot scores is -0.0165 percentage points (pp), with paired 95% CI [-0.386, 0.343] pp. The 0.2 pp planning threshold is unresolved. At 15 dB, current-oracle bank selection vs a receiver-matched global fixed waveform has exploratory gains of 0.216 [0.156, 0.276] pp for R4c and 0.135 [0.098, 0.174] pp for R5. Relative to CP the corresponding gains are 0.420 and 0.354 pp. At 0 dB the point estimates of current-oracle vs global fixed are negative across all three receiver supports. These estimates apply to the searched frozen bank only.

The sampled R5 T4/T5 invariance controls have maximum trace MSE change 2.3e-16, eigenvalue change 2e-15, and Gaussian mutual information change 2.9e-14 nats per frame. Paired hard SER nevertheless changes by as much as 1.38 pp. The finite-QPSK rotation changes decision coordinates and diagonal/coupling structure. Nonunitary T6 can change trace MSE and the Gaussian objective; the same equivalence argument does not apply. Results include the desired/diagonal/ICI/ISI/noise decomposition, symbol-error covariance, and whitened distance to one-coordinate neighbors. The last statistic does not enumerate all possible inter-codeword distances.

## Independent delay subdivision

The nine-regime screen suggested larger oracle gains for long delay. A new 24-seed paired experiment fixed 15 dB, causal R4 and low path-Doppler spread 0.002 SCS, varying only normalized path-delay extent through 0.4, 1.25, 1.75 and 2.5 within each seed. Independent development seeds chose both the globally fixed and delay-matched fixed waveforms. The two fixed policies selected T5-02 at extent 2.5, so both give the same oracle adaptation benefit of 0.313 pp with simultaneous 95% CI [0.111, 0.580] pp. This supports a positive effect in those synthetic draws but leaves the 0.2 pp threshold unresolved. The controlled difference between 2.5 and 0.4 relative to local fixed is 0.066 pp [-0.253, 0.414], so the data do not establish a monotonic delay-boundary mechanism.

## Stronger fixed control with labelled training channels

The boundary experiment's development rule scored methods on the estimated channel. The exploratory lagged T4 advantage in the boundary data shrinks from 0.319/0.406 pp against that global control to 0.083/0.116 pp against a like-family fixed T4 control for R4c/R5. This motivated a new trial with 72 independent development trajectories and 108 independent assessment trajectories. The offline label uses the true development channel for scoring, while each trial RX is still fitted to its own estimated channel. No test truth enters waveform selection. This chooses T1-05 globally at both caps; the plug-in scorer chooses T5-02.

| Receiver | Lagged T4 gain vs labelled global fixed (pp) | Simultaneous 95% CI (pp) | Lagged T4 gain vs plug-in global fixed (pp) |
|---|---:|---:|---:|
| R4c | -0.602 | [-1.074, -0.142] | 0.102 |
| R5 | -0.637 | [-1.094, -0.203] | 0.069 |

The labelled-developed fixed T1 increases mean performance over plug-in fixed by about 0.70 pp at both supports. Both primary intervals lie below zero. The stronger global fixed policy also outperforms lagged selection across T4/T5/T6 by approximately 0.58-0.61 pp (exploratory). Therefore comparing against a weak offline fixed policy can mask the cost of using an old TX snapshot.

## T6 historical discrepancy

At 10 dB in native CH6 with oracle CSI, the original apparent R4/R5 T6 gains of 0.623/0.702 pp use a same-family fixed reference. Relative to CP the same original rows are -0.015/0.000 pp. Independent small-grid repetition gains of 0.117/0.140 pp vs CP and wide-grid gains 0.051/0.044 pp vs CP have intervals crossing zero. Relative to same-family fixed the repetition ranges are 0.065-0.209 pp. Original, repeated, and widening experiments differ in grid/seeds/bank choices, so baseline weakness is evidenced quantitatively while the remaining attenuation cannot be attributed uniquely. The prior continuous observed-CSI experiments and this discrete boundary search do not finish robust T6 or statistical continuous optimization on native channels.

## Reproduce and audit

Run from the repository in the Pixi environment. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.

    python -m ntn_v3.mechanism_boundary
    python -m ntn_v3.mechanism_zoom
    python -m ntn_v3.mechanism_fixed_check
    python -m ntn_v3.mechanism_native

    python -m audit.independent_reference results/ntn_v3/mechanism_*/cases/*.npz

Synthetic results are bounded counterfactuals. Normalized Doppler targets of 0.02 and 0.12 are stress controls, not a claim of physical prevalence for the original 2 GHz native setup. Physical boundaries, matched online acquisition, and strong fixed performance on unseen native configurations require separate evidence.

## Native CH6 exact T5 R4 replication

The native test used the original C grid, twelve development seeds, twenty-four fresh paired confirmation seeds, 10 dB, and one prespecified oracle R4 T5 contrast. Each waveform is evaluated at the same R4 support. Selection does either sequential R0-first scoring or joint R4 scoring.

| Comparison | Mean SER gain (pp) | Paired 95% interval (pp) |
|---|---:|---:|
| T5 joint vs sequential, registered | 0.525 | [0.317, 0.750] |
| T5 joint vs matched CP, exploratory | 0.526 | [0.309, 0.763] |
| T5 joint vs best global fixed, exploratory | 0.044 | [0.003, 0.097] |

The registered effect passes 0.2 pp; the nominal same-condition global-fixed effect is smaller. The original exploratory magnitude of 1.013 pp is not recovered. The shared pilot-CSI T5 comparison against sequential/default CP is inconclusive and has negative point estimates. The fresh native T6 mean gains vs CP are 0.112 and 0.119 pp for oracle R4/R5 and shrink to negative 0.370 and 0.334 pp vs stronger global fixed. T6 under shared pilot CSI has negative CP-relative point estimates and uncertainty spanning zero.

Native R4 and R5 both preserve trace MSE and error-covariance eigenvalues for T4/T5. At R4, all output rows in the same OFDM block share the same full-carrier observation support, and T4/T5 right-mix only inside a block. If the right factor is U, the observation covariance remains unchanged and U^H B remains admissible. The effective symbol and error covariance matrices are conjugated by U; their spectra and Gaussian mutual information remain invariant. A full-frame U breaks this receiver-support invariance at R4. Numerically, full-frame Haar increases mean analytical MSE by 0.299 at R4 and changes R5 trace MSE by less than 1e-16 per channel.

The classical SVD and independent full-frame Haar each cleared the resource test on all 24 assessed channels. Haar beat matched CP by 1.174 pp at R5 (exploratory percentile interval [0.743, 1.613]), and beat the registered T5 bank's adaptive result by 0.664 pp ([0.417, 0.911]). At R4, Haar instead lost 20.515 pp vs CP; SVD lost 22.547 pp. At R5, SVD lost 1.157 pp vs CP despite unchanged trace MSE. No basis-selection policy should attribute the finite-QPSK results to a decline in oracle full linear MMSE.

In the first six preselected native confirmation draws, two-start continuous local SER optimization within T4/T5 adds 1.029/0.729 pp over the matched discrete adaptive bank at R4, and 0.999/0.795 pp at R5. These finite-budget, six-draw results are exploratory, use oracle channel information, and were subject to the frozen resource stages without a separate fourth resource bank. They warrant a stronger continuous comparison on a future independent cohort before a confirmatory effectiveness claim.

The NumPy/SciPy reference reconstructed eight native cases and all fourteen prior synthetic Phase 4 cases, for twenty-two cases in total. The baseline rank and receiver-support counterfactuals jointly explain why CP-window gains, receiver-dependent unitary gains, and causal adaptation should be reported separately.
