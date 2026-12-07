# NTN physical operator dictionary

The P1 frame uses a 16-point useful symbol, a four-sample cyclic prefix, and four contiguous OFDM blocks. The active-bin axis is `(-4, -3, -2, -1, 1, 2, 3, 4)`. Thus the CP-inclusive block length is $L=20$ and the receiver grid has $d=32$ entries. The helpers accept other positive lengths, oversampling factors, block counts, and ordered active-bin lists.

## Transmit window

`tx_cosine_basis(L, oversample=q)` returns the sampled diagonals of the real log-window generators $A_m$. Its shape is `[L*q, (L-1)//2]`. For mode $m=1,\ldots,\lfloor(L-1)/2\rfloor$, the diagonal at sample $s$ is

$$
[A_m]_{ss}=\cos\!\left(2\pi m\frac{s/q+1/2}{L}\right).
$$

On the base grid, reflection relates sample $s$ to $L-1-s$. The reflection-even space has dimension $\lceil L/2\rceil$. Removing the constant leaves $(L-1)\mathbin{//}2$ directions, and the cosine columns have Gram matrix $(L/2)I$. At $L=20$ all nine directions are used in the complete dictionary. They include the four smooth cosine directions in the pinned upstream pulse. The generators are Hermitian diagonal matrices. Each of the nine raw generators fails the unitary Gram test on the P1 base grid. For multiple blocks the same diagonal is repeated on each block.

`tx_window(L, coefficients, oversample=q)` accepts one real coefficient vector. A shorter vector selects the initial modes. The returned array is the CP-inclusive gain to multiply into each block of the **upstream flat synthesis**. Given $h_q=\sum_m c_m\operatorname{diag}(A_m)$, the gain is

$$
w_q[s]=\frac{\exp(h_q[s])}{\sqrt{L^{-1}\sum_{j=0}^{L-1}\exp(2h_q[qj])}}.
$$

The scalar normalization absorbs the constant mode. The flat gain is exactly one, and the base-grid sum of squared gains is $L$. Upstream flat synthesis already applies the factor $\sqrt{n/L}$. Its expected sample energy is $K/L$ for $K$ independent, zero-mean, unit-energy active symbols. The gain therefore preserves expected energy $K$ per block, including the prefix. This normalization concerns the expected energy over symbols and uses the base grid even when the waveform is evaluated at an oversampled rate. An oversampled energy integral can differ from the base-grid sum. A positive window is unitary only when all gains are one.

A native TX atom takes $O(L)$ work and $O(L)$ diagonal storage per block at the base rate. A fixed window can be evaluated once, then applied in $O(Lq)$ work per oversampled block. This cost is separate from the CP-OFDM synthesis.

## Receive shifts

`rx_shift_offsets(blocks, active)` returns $(\Delta t,\Delta f)$ in atom order. `rx_shift_basis(blocks, active)` returns real arrays of shape `[J, d, d]`, where $J=(2\,\text{blocks}-1)(2\,\text{len(active)}-1)$. Flatten the grid block first, using the supplied active-bin order within each block. Output $(t,f)$ receives a unit coefficient from input $(t+\Delta t,f+\Delta f)$ when that coordinate exists. Boundaries are zero-filled. The frequency offset is measured along the ordered active-bin axis, so on P1 the transition from signed bin $-1$ to $+1$ is one active-bin step.

The P1 prefix is identity, frequency $+1$ and $-1$, time $+1$ and $-1$, then mixed $(+1,+1)$, $(+1,-1)$, $(-1,+1)$, $(-1,-1)$. Remaining offsets are ordered by increasing maximum absolute offset, then increasing total absolute offset, then by absolute time offset, with positive signs first when magnitudes tie. This puts adjacent ICI, adjacent ISI, and their mixed readouts together for a small prefix.

RX coefficients can be complex and are indexed as `b[atom, output]`. The effective receive operator is $B=\sum_k\operatorname{diag}(b_k)B_k$, implemented for the returned matrices as `np.einsum('kr,krc->rc', b, atoms)`. Every output–input coordinate pair belongs to exactly one offset, giving $d$ supported directions per output in the full dictionary. The full row-weighted dictionary spans all complex $d\times d$ matrices. A single scalar per atom would instead share coefficients along each relative offset.

For nonzero offsets, the shift atom is a partial isometry with rank $(\text{blocks}-|\Delta t|)(\text{len(active)}-|\Delta f|)$. Both $B_k^*B_k$ and $B_k B_k^*$ are diagonal coordinate projections onto the supported input and output sets, respectively. The adjoint reverses the two offsets. The zero offset is the identity permutation and is unitary. Disjoint support makes the atom Gram matrix under the Frobenius inner product diagonal with the ranks on its diagonal. Frequency-only atoms read ICI neighbors, time-only atoms read the same active bin across blocks for ISI, and mixed atoms read other active bins across blocks for frequency-selective ISI.

A native shift gathers up to $d$ entries and writes a $d$-entry output in $O(d)$ work. Its sparse representation uses at most $d$ coordinates, or it can be represented by the two offsets and the grid shape. The identity is diagonal and can pass its input through. A prefix of $j$ row-weighted atoms takes $O(jd)$ work via native shifts, with exact arithmetic count governed by the supported readouts. The materialized NumPy dictionary uses $O(Jd^2)$ storage for an explicit matrix interface. All shifts combined have $d^2$ supported readouts, so the complete row-weighted operator can incur dense $O(d^2)$ matrix-vector work.

The audit also measures a separate global phase control $e^{i\phi}I$. It is diagonal, unitary, and costs one complex multiplication per entry. The check evaluates this control on the receive grid. The same classification applies to a common TX sample phase.

## Reproduce the audit

From the WSL project root, run the following command. It loads the same pinned waveformDesign checkout as the [NTN link](../ntn/link.py). The default lookup and revision requirements are in the [WSL environment guide](ntn-environment.md).

```bash
pixi run --locked python -B -m ntn.check_operators
```

The [audit JSON](../results/ntn-operator-audit.json) records evidence for every atom. It compares the four registered TX directions individually and jointly against upstream synthesis at factors 1, 2, 4, and 8, after accounting for the flat synthesis normalization. The largest sample residual was $1.56\times10^{-16}$ and the largest expected frame energy error was $7.11\times10^{-15}$ against a target of 32. The 105 RX shifts cover the full $32\times32$ grid exactly once. A complex dense target was reconstructed with zero residual, and the receive shift adjoint pairs and atom Gram matrix matched exactly. The checks also exercise smaller and asymmetric grids and require no channel or resource-scan data.
