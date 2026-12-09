# NTN V3 research protocol

The historical audit reference is 4b231a121c24a067447f376256f418644acd9219. V1 and V2 are retained. V3 channel settings are frozen in configs/ntn_v3/channel.json before the corresponding exploratory sweep. Git and local clocks provide provenance. Independent external time attestation remains pending.

## Channel development sweep

The physical realization, raw pilot, payload symbols and payload noise are paired across frequency-offset controls and receiver comparisons. SNR values use the same standardized noise. A seed denotes an independently redrawn channel only when it changes actual channel parameters or native taps. Dependence within seeds carries through to every scored symbol. Native models use configured signed satellite shifts, terminal motion and fixed geometry. Synthetic Doppler and delay extremes are mathematical stress controls. The receiver geometry is four contiguous CP-OFDM blocks, all bands share identical guarded repeated pilots, and every estimator uses the allocated pilot without access to payload symbols. True common compensation and the current effective receiver are annotated as oracles.

Primary development diagnostics are paired SER, average operator MSE and signed phase bias. Report CP-relative delay, SCS-relative measured Doppler spread and residual nominal offset. Any future confirmatory inference will require a separate frozen protocol, independent seeds and a meaningful effect threshold. Treat this sweep as exploratory and interpret its cell means descriptively.

## Stage gates

Replay and independently reconstruct saved cases before interpreting an anomaly. A deployable adaptation claim requires a paired confirmation on new native channels, a CP baseline, a statistically fitted fixed waveform, an unchanged receiver budget, resource-feasible operators and an explicit TX information timeline. Only a confirmed and practically meaningful optimization gap can advance formal low-dimensionality research. Formal learning also requires a demonstrated performance, robustness or latency gap left by classical methods.

## Frozen follow-up contrasts

The mechanism fixed-benchmark challenge registers lagged T4 versus the best fixed matrix selected with development truth labels. The two confirmatory tests use Bonferroni-adjusted channel-level stratified intervals. The native R4 T5 comparison registers joint selection versus R0-first sequential selection under oracle CSI. Other comparisons from that seed bank remain descriptive.

The tracking study holds fixed the preamble, raw payload and noise. It compares long static LS, Wiener using the repeated-pilot correction, the joint likelihood search and uncertainty-aware linear equalization. Exact equivalence between fixed-prior Wiener forecasting and the scalar Kalman recursion is validated for the same model. The nominal model and error statistics are synthetic priors, not an orbital data product.

The orthogonality test changes the right basis in existing native cases and holds both covariance and subspace invariant. Its predefined paths are algebraic mechanism checks with chosen extremes. Formal dictionary and learning stages require favorable independently tested adaptation under causal TX and matched resources. Current results leave that gate closed.
