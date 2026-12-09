# Independent reproduction review

## Standalone numerical replay

A compact bundle snapshot was copied outside the Git checkout into a newly created temporary directory. The replay ran with an empty environment except for PATH and the deterministic BLAS thread setting. Python isolated mode excluded the source checkout and user site directories. The only third-party imports were NumPy and SciPy.

- All 94 indexed files passed SHA-256 verification.
- All 40 indexed NPZ cases reproduced, including exact SER, BER, decisions and confusion tables.
- Maximum differences in reconstructed raw signal, soft symbols and effective operator were 1.55e-15, 2.22e-15 and 1.33e-15, respectively.
- Appending bytes to one copied NPZ caused a SHA-256 failure and exit status 1. The original bundle was untouched.

The portable checker is `audit/public_replay.py`. It verifies the bundle manifest, requires the indexed NPZs and sidecars to agree with the recorded case list, and recomputes decision and operator summaries. Its integrity check verifies consistency against the supplied manifest. A manifest supplied with the same artifact does not provide external authenticity or an independent creation timestamp.

## Cache recovery exercise

A four-word, one-seed synthetic channel run in a separate temporary directory emitted three NPZs. After deleting the nominal long-LS NPZ, the original inner channel cache returned success without regenerating the missing case. In a second trial, a manually altered SER field in the per-seed summary survived rerun because the embedded input hash and repeated long-LS NPZ still existed. This exercise demonstrates an actual false cache hit. Recovery requires per-seed output validation or bypassing that cache when the outer runner detects invalid outputs.

In the inspected runner, channel studies indexed only the summary glob and omitted case NPZs and SHA sidecars from their checkpoint state. The corresponding optimization studies indexed their result JSONs without their exported cases. Checking both artifacts and expected counts is needed to distinguish complete outputs from partial prior runs. The public replay rejects an unindexed compact case even if the case itself is a valid NPZ.

## Native provenance and public access

An unauthenticated GET to the GitHub API for `youxiuandwonder/waveformDesign` returned HTTP 404. The pinned local upstream snapshot identifies revision `ab6adf60809e98d3a1127de1934c6933075bff45` and had no license file within three directory levels. The current native simulation imports CP construction and receive analysis, channel geometry/worker adapters, and pulse/window functions from that snapshot. Exact regeneration of the native physical traces still requires authorized access. Standalone replay of archived numerical cases was demonstrated without those imports. [Source project](https://github.com/youxiuandwonder/DL_waveformdesign)

OpenNTN 2.1.0 is publicly available and identifies MIT and Apache-2.0 licensing for its own components. It supplies NTN-TDL/CDL models, while the pinned private bridge supplies repository-specific sampling, signed-lag support and synchronization conventions. A fresh implementation using the public OpenNTN API would need controls against the archived native operators before claiming equivalence. [OpenNTN 2.1.0](https://pypi.org/project/openntn/2.1.0/)
