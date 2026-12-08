# V2 transmit synthesis catalog

The catalog takes flat CP-OFDM synthesis `G0` from the upstream transmitter. For `B` blocks with `m` active carriers, `n` useful samples and `c` CP samples per block, the matrix has shape `N × d`, where `N = B(n+c)` and `d = Bm`. Sample rows and payload columns both use block-major order. Every candidate preserves these dimensions and matches `||G0||_F²`, the expected frame energy for zero-mean payload with identity covariance. Individual frame energies can differ.

`G0` is rectangular and its CP copies generally make `G0ᴴG0` different from the identity. Unitarity below refers to the square factor applied before or after synthesis. In particular, any right-unitary `U` leaves `G0U(G0U)ᴴ = G0G0ᴴ` even with the CP. A left-unitary sample phase diagonal preserves the covariance eigenvalues and diagonal, while its off-diagonal entries can change.

| Family | Parameterization and action | Covariance and range | CP copies and block support |
| --- | --- | --- | --- |
| T0 | Fixed upstream flat `G0` | Preserved | Preserved |
| T1 | Positive left `N × N` sample diagonal from the original half-sample-centered CP-inclusive log-amplitude cosine window. Up to four shared coefficients within ±0.15. `deployed=True` selects the frozen P2 `cos1_neg_010` window `(-0.10, 0, 0, 0)`. | Can change both | CP copies can change. Block-local. |
| T2 | Unitary left `N × N` sample phase diagonal. One phase per sample position, shared or per block. | Can change covariance and range | CP copies can change. Block-local. |
| T3 | Block-diagonal unitary right `d × d` factor. One phase per carrier position, shared or per block. | Preserved | Preserved |
| T4 | Block-diagonal unitary right `d × d` factor. Shared complex Givens layers alternately pair `(0,1), (2,3), …` and `(1,2), (3,4), …` in `structure.active` order. Each pair takes one angle and one phase. | Preserved | Preserved |
| T5 | Block-diagonal unitary right `d × d` factor. On symbols, apply carrier phases, T4 layers in listed order, then an optional shared carrier permutation. `permutation[j]` is the source index at output `j`. | Preserved | Preserved |
| T6 | Block-diagonal tridiagonal right `d × d` factor. Diagonal amplitudes are `exp(log_gains)` and the upper and lower neighbor couplings are independent complex values. Parameters can be shared or per block. A positive scale matches energy after this preconditioner. | Covariance can change. The range is contained in the range of `G0` and equals it for an invertible factor. | Preserved |
| T7 | `N × d` low-rank edits before energy normalization. Choose CP-local entries or an equal-count replacement of active bins with available inactive bins. | Can change both | CP-local edits can change the copies. Inactive-bin replacement preserves the copies. Both are block-local. |
| T8 | General complex `N × d` synthesis, normalized after specifying an absolute matrix or applying a real step along a complex direction. | Can change both | Can change CP copies and mix blocks |

A T4 or T5 rotation uses `[[cos(θ), exp(iφ) sin(θ)], [-exp(-iφ) sin(θ), cos(θ)]]`. Here “adjacent” refers to positions in the supplied active-carrier ordering. An interval between those positions can include an inactive DFT bin. T6 has the same adjacency convention. Positive diagonal amplitudes alone allow a singular T6 factor when both couplings are present. The nominal payload shape stays fixed and the numerical rank remains available for auditing.

## T7 opportunity and resource screen

A T7 CP-local edit specifies up to `max(1, m//4)` distinct `(cp_offset, column)` cells. The same coordinates and complex coefficients are used in every block. The coefficient vector has Euclidean norm at most `0.25`. Before energy normalization, each block's edit has rank at most the number of selected cells and Frobenius norm at most a quarter of the block's baseline norm. The sample count, data slots and FFT bin allocation stay fixed. Global energy normalization can also scale the useful samples.

The alternative replaces up to `max(1, m//4)` active bins per block with distinct approved inactive bins. The corresponding CP column is frequency-shifted to its destination. This holds carrier count, payload count, FFT size and duration fixed. By default, eligible candidates are vacant non-DC bins inside the span from the lowest to highest active bins. The contiguous V2 active allocation with only a DC gap uses the CP-local branch in the default candidate bank. A caller can provide `available_bins` for inactive guard or edge bins inside its fixed nominal opportunity. The experiment's band, guards and resource thresholds determine which substitutions pass.

The algebraic audit reports energy, covariance change, synthesis rank, energy outside the baseline range, CP mismatch and cross-block support. Spectrum, occupied bandwidth and PAPR are measured independently from the waveforms and resource configuration. Covariance preservation alone gives no resource or SER verdict for finite constellations.

## Candidate and canonical-coordinate API

```python
from ntn_v2.transmitters import (
    build_candidate, candidate_bank, canonical_direction,
    normalize_candidate, pack_dense, prepare_candidate, unpack_dense,
)

G = build_candidate("T3", G0, structure, blocks, {"phases": carrier_phases})
bank = candidate_bank(G0, structure, blocks, entropy=0, per_family=8)
entry = bank[0]  # id, name, family, matrix, parameters, metadata
prepared = prepare_candidate("T3", G0, structure, blocks, {"phases": carrier_phases})
samples = prepared.apply(symbols, lambda grid: upstream.transmit(grid, structure, flat_pulse))
```

The bank returns one T0 and `per_family` entries from each remaining family. T1's first entry is the frozen P2 window. Other entries use deterministic per-family random streams and stable IDs within an entropy setting. T8's finite default menu includes both individual canonical probes and dense complex directions. Exhaustive indexing is available separately for coordinate search.

- T1 uses `coefficients` or `deployed=True`. T2 and T3 use `phases`, a vector or a block-by-position array.
- T4 and T5 use `angles` and optional `phases`, sequences of per-layer vectors. Layer `ℓ` has `(m - ℓ % 2)//2` pairs. T5 adds `carrier_phases` and optional `permutation`.
- T6 accepts `log_gains`, `couplings` and `reverse_couplings`, with trailing widths `m`, `m-1` and `m-1`. `couplings[j]` multiplies input `j+1` into output `j` and `reverse_couplings[j]` multiplies input `j` into output `j+1`.
- T7 accepts `cp_offsets`, `columns` and complex `coefficients`, or a `replacements` mapping from signed active bins to signed inactive bins with optional `available_bins`.
- T8 accepts an absolute `matrix` or a `direction` and optional real `step`. The local estimate is `||G0||_F × (G0 + step × direction)/||G0 + step × direction||_F`. For a later local iterate `Gref`, form `Gref + step × direction` as an absolute `matrix` or pass it to `normalize_candidate(R, G0)`.

The full ambient real space has `2Nd` coordinates. `pack_dense(G)` lists all `Nd` real parts in C order and then all `Nd` imaginary parts in C order. For `k = r*d + j`, `canonical_direction(k, (N,d))` returns `E[r,j]` and `canonical_direction(N*d+k, (N,d))` returns `i E[r,j]`. `unpack_dense` reverses the packing. Energy normalization maps every nonzero absolute estimate to the sphere of dimension `2Nd-1`. A perturbation parallel to the current matrix lies in its radial direction and can vanish after normalization. Canonical coordinates refer to the whole ambient matrix, including CP rows and cross-block entries, without a structural mask.

## Execution and storage

`prepare_candidate(...).apply(symbols, upstream_transmit=...)` calls the flat upstream FFT/CP path for T0–T6. The callback takes the whole `(B,m)` grid and returns `N` flat samples. T1 and T2 multiply the resulting samples. T3–T6 apply the factors directly to the grid. T6 makes a dense-sized pass through the supplied `G0` at preparation time to obtain its normalization scale. The factor path holds that supplied baseline matrix reference. T7 and T8 use dense execution. Calling `build_candidate`, reading `.matrix`, or calling `.apply` without a callback uses the dense representation. Timing gathered by applying stored matrices measures dense execution.

| Family | Factored storage beyond `G0` | Factored work beyond upstream synthesis per frame | Dense generation from `G0` |
| --- | --- | --- | --- |
| T0 | Constant | Constant | Returns validated `G0`; input validation costs `O(Nd)` |
| T1, T2 | `O(N)` | `O(N)` | `O(Nd)` |
| T3, T6 | `O(d)` | `O(d)` | `O(Nd)` |
| T4 | `O(ℓm)` shared pair factors for `ℓ` layers | `O(ℓd)` | `O((1+ℓ)Nd)` |
| T5 | `O(d+ℓm)` | `O((1+ℓ)d)` | `O((1+ℓ)Nd)` |
| T7, T8 | `O(Nd)` dense | `O(Nd)` total | `O(Nd)` |

T0–T6 preparation also validates `G0` in `O(Nd)` time. The T1 scale uses its baseline row energies. An explicitly stored dense matrix takes `O(Nd)` space, with `O(Nd)` work per matrix-vector application. The module does not record execution times or run a Stage C simulation.
