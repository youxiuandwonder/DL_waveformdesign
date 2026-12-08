# E4 constrained search and conditional SER

`ntn_v2.e4_search.constrained_direct_search` minimizes a scalar objective over a caller-defined parameterization. Supply `(label, params)` starts with a common real array shape, an `evaluate(params)` callback that returns a finite scalar, and a `constraints(params)` callback that returns a finite vector of fixed length. Each residual must be at most zero. Use one start set, box, retraction, and constraint definition for a same-domain comparison between objectives. Different Tx families may pack their own coordinates. For T8, real and imaginary entries can be packed into a single real vector and retracted through the caller's normalization.

```python
from ntn_v2.e4_search import conditional_qpsk_ser, constrained_direct_search


def constraints(params):
    tx = unpack_tx(params)
    resource = measure_resource(C, tx)
    return [resource - resource_ceiling]


def evaluate(params):
    tx = unpack_tx(params)
    transfer, output_noise_cov = effective_link(tx)
    return conditional_qpsk_ser(transfer, output_noise_cov, qpsk_symbols)


result = constrained_direct_search(
    starts, evaluate, constraints, bounds=(lower, upper),
    project=normalize_packed_tx, seed=42,
)
trace_payload = result.to_dict()
```

Here `C` is the caller's resource operator. The caller supplies its independently defined measurement and ceiling in the constraint callback. Clip each proposed vector to the supplied box first, then apply `project` when provided. The projection must preserve shape and yield finite parameters. The search checks the projected point against the box and the constraint callback before evaluating the objective. It calls the constraint callback again on the selected parameters before return. A start with positive residuals can serve as an anchor for feasibility restoration. Such an anchor receives no objective. Bounds broadcast to the parameter shape and may have fixed or unbounded components.

The search visits starts in round-robin order and polls a bounded number of shuffled signed coordinate and seeded random directions at a time. A finite box width sets the coordinate scale. For an unbounded coordinate, the scale is the maximum of one and the largest absolute initial value of that coordinate. A complete unsuccessful signed coordinate cycle triggers radius reduction. `max_iterations` counts individual poll batches, `max_evaluations` caps fresh objective calls, and `min_step` governs radius termination. Supply an evaluation budget at least as large as the number of starts to cover all cold initial evaluations. `improvement_tol` controls movement of a feasible incumbent. The reported result still uses the smallest objective encountered at any feasible evaluation. Equal objectives keep their earliest provenance. A run with no feasible point returns `None` for `params`, `objective`, and `source`. All results describe the best feasible point encountered within the run's budget. The tests include a two-dimensional exhaustive grid comparison as a controlled check.

The JSON-ready trace includes every labeled start and its original parameters plus every checked probe. Each record contains projected parameters, objective or null, feasibility status, residuals, objective provenance, elapsed time, and the poll iteration. It also records incumbent moves, restoration moves, and the final selection with freshly checked residuals. Outside-box records carry the bound violation and have null callback residuals because the callback is defined on the box. Each probe carries its nominal direction type and radius, actual scaled displacement norm, and the residual change divided by that norm when both endpoints have residuals. This is a sampled secant along the projected move. For random probes, the seed, poll order, and projected parameter records are available to reproduce the search. The callbacks should be deterministic for a fixed run context.

An exact in-run memo avoids repeating deterministic checks and objective evaluations at the same projected vector. Pass `warm_evaluations=previous_result.warm_evaluations` to reuse objective values in the same objective context. This requires identical data, noise, objective, and decision rule. Warm entries match the exact projected coordinates. The search checks feasibility in the current run before using a warm score. Switching objectives requires a separate objective memo.

## Conditional QPSK SER

`conditional_qpsk_ser(transfer, noise_cov_or_variance, symbols, *, decision_phase=0.0)` returns mean output marginal SER under independent, uniformly distributed QPSK inputs. Rows of `transfer` describe output observations and row `i` is decoded as input symbol `i`. Pass a square effective transfer and the four equal-radius QPSK points. The decision is nearest QPSK after multiplying each output by `exp(-1j * decision_phase[i])`. Pass a scalar phase for all outputs or an array with one phase in radians per output.

For each output and desired symbol, the calculation enumerates the independent nuisance symbols on all nonzero coupling paths. Conditional on one draw, the real and imaginary axes within that output have Gaussian noise with standard deviation `sqrt(E[abs(n)**2] / 2)`. Two Gaussian tail probabilities give the quadrant error probability as `p_real + (1 - p_real) * p_imag`. At zero variance, each axis uses the sign test with zero assigned to the positive half-axis. The final result averages the probabilities across desired symbols, nuisance draws, and outputs. A proper colored covariance is supported because the mean of marginal output error probabilities uses each output variance even when the output errors are correlated. Inputs for the noise are a scalar complex-sample variance, a vector of per-output variances, or a Hermitian positive semidefinite proper-complex covariance. Dense enumeration grows exponentially in the number of coupled nuisance symbols per output. `chunk_size` bounds memory for enumeration.

For a restricted LMMSE receive matrix `B`, use the effective transfer `B @ H_eff` and output covariance `B @ Rn @ B.conj().T`. The E4-SER conditional reference applies to the declared receiver and decision rule. A caller can include per-output decision phases in its search vector. A claim covering arbitrary receive matrices would require exposing those matrices as search variables under the same observed support and constraints. The implemented SER integrates the Gaussian noise for a finite QPSK grid at each supplied point. The search reports the best assessed value in the declared parameterization and budget.

Run the deterministic optimizer and synthetic SER checks with `pixi run --locked python -B -m unittest discover -s tests -p test_ntn_v2_e4.py -v`.
