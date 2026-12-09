# NTN V3 numerical audit

The compact bundle contains actual channel, transmit and receive matrices, raw noise, symbol decisions and SHA-256 sidecars. It includes the frozen and realized statistics for the native T4 and T5 comparisons, the synthetic delayed-T4 challenge, mechanism controls, and the scoped issue registry. The full archived case hashes are indexed in the manifest.

For the numerical and statistical replay, install Python 3.12, NumPy and SciPy. From the extracted bundle:

```sh
OPENBLAS_NUM_THREADS=1 python -I public_replay.py
OPENBLAS_NUM_THREADS=1 python -I independent_statistics.py native_confirmation_counts.json --output native_recheck.json
OPENBLAS_NUM_THREADS=1 python -I phase4_statistics.py phase4_native_counts.json phase4_synthetic_counts.json --output phase4_recheck.json
OPENBLAS_NUM_THREADS=1 python -I tracking_reference.py cases/tracking-*-joint_frequency_wiener_robust.npz --output tracking_recheck.json
```

The first command checks bundle integrity and reproduces the saved raw case outputs. The latter three start from archived counts or pilot observations. Recheck outputs are additional files and sit outside the shipped manifest. Oracle methods use information unavailable at deployment. The compact examples include selected extremes and make no independent population claim.

## Public OpenNTN control

The common A/B projection and new C/D trace controls can also be generated with the public OpenNTN 2.1.0 and Sionna 2.0.1 distributions. The test environment used CPU PyTorch 2.9.1. The example below is runnable without the waveformDesign source tree:

```sh
OPENBLAS_NUM_THREADS=1 python -I openntn_public.py --parameters openntn_example.json --trace regenerated_openntn_case.npz
```

The original V1/V2 source pipeline still needs the historically pinned private adapter. See array_format.md for the numerical fields and reproduction_commands.txt for the full WSL pipeline. The bundle contains no private upstream source.
