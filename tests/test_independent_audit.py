import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit.anomalies import analyze
from audit.counterfactuals import diagnose
from audit.evidence import write_case
from audit.independent_reference import load_case, reconstruct, verify_case


def fixture():
    h = np.array([[1 + .1j, .3j, .2], [.1, 1 - .2j, -.1j], [.2j, .4, 1]], dtype=complex)
    g = np.array([[1, 0, .2], [.3, 1j, 0], [0, .1j, 1]], dtype=complex)
    a = np.eye(3, dtype=complex)
    a[0, 2] = .1j
    b = np.diag([.6j, .7, .8]).astype(complex)
    b[2, 0] = -.1j
    x = np.array([[1+1j, 1-1j, -1-1j], [-1+1j, 1+1j, 1-1j]]) / np.sqrt(2)
    n = np.array([[.1j, -.1, 0], [-.05j, 0, .1j]])
    y = x @ (h @ g).T + n
    estimated = (y @ a.T) @ b.T
    symbols = np.count_nonzero((x.real >= 0) != (estimated.real >= 0))
    imag = np.count_nonzero((x.imag >= 0) != (estimated.imag >= 0))
    ser = np.count_nonzero(((x.real >= 0) != (estimated.real >= 0)) |
                           ((x.imag >= 0) != (estimated.imag >= 0))) / x.size
    metadata = {
        "case_id": "controlled_fixture", "generation_command": "python -m unittest",
        "code_version": "controlled_fixture", "config_sha256": "0" * 64,
        "seeds": {"deterministic": True}, "csi": {"acquisition": 0, "use": 1}, "resources": {},
        "original_metrics": {"ser": ser, "ber": (symbols + imag) / (2 * x.size),
                             "mse": float(np.mean(np.abs(estimated - x) ** 2))},
    }
    arrays = {
        "H_true": h, "left_est": a @ h, "G": g, "A": a, "B": b, "Cn": np.array(.02),
        "x": x, "n": n, "y": y, "x_hat": estimated, "K_eff": b @ a @ h @ g,
        "symbol_index": np.array([0, 0, 1]), "frequency_index": np.array([-1, 1, -1]),
        "time_index": .01 * np.arange(3),
    }
    return arrays, metadata


class IndependentAuditTest(unittest.TestCase):
    def test_case_roundtrip_and_analytical_energy(self):
        arrays, metadata = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.npz"
            write_case(path, metadata, **arrays)
            verified = verify_case(path)
            self.assertTrue(verified["verified"])
            self.assertEqual(verified["decisions"]["ser"], metadata["original_metrics"]["ser"])
            self.assertEqual(sum(map(sum, verified["decisions"]["confusion_matrix"])), arrays["x"].size)
            self.assertAlmostEqual(
                verified["unit_covariance_mse"],
                (np.linalg.norm(arrays["K_eff"] - np.eye(3)) ** 2 +
                 .02 * np.linalg.norm(arrays["B"] @ arrays["A"]) ** 2) / 3,
                places=13,
            )
            self.assertGreater(verified["energy_per_symbol"]["ici_energy"], 0)
            self.assertGreater(verified["energy_per_symbol"]["isi_energy"], 0)
            self.assertEqual(len(diagnose(path)["paired_factorial"]), 16)

    def test_valid_full_colored_covariance(self):
        arrays, _ = fixture()
        s = np.array([[1, .3j, 0], [0, 2, .2], [.4, 0, 3]])
        arrays["Cn"] = s @ s.conj().T
        _, results = reconstruct(arrays)
        r = arrays["B"] @ arrays["A"] @ s
        np.testing.assert_allclose(results["output_covariance"], r @ r.conj().T, rtol=1e-13, atol=1e-14)

    def test_deliberate_mutations_fail_with_fresh_checksums(self):
        mutations = {
            "H_true": lambda x: x + .1,
            "G": lambda x: x.T,
            "A": lambda x: x.T.conj(),
            "B": lambda x: x[:, :-1],
            "Cn": lambda x: -x,
            "x": lambda x: -x,
            "n": lambda x: x + .1j,
            "y": lambda x: x[:, :-1],
            "x_hat": lambda x: x.conj(),
            "K_eff": lambda x: x.T,
            "symbol_index": lambda x: np.zeros_like(x),
        }
        with tempfile.TemporaryDirectory() as directory:
            for field, mutation in mutations.items():
                with self.subTest(field=field):
                    arrays, metadata = fixture()
                    arrays[field] = mutation(arrays[field])
                    path = Path(directory) / f"{field}.npz"
                    write_case(path, metadata, **arrays)
                    with self.assertRaises(ValueError):
                        verify_case(path)

    def test_checksum_and_original_score_independent_failures(self):
        arrays, metadata = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.npz"
            metadata["original_metrics"]["mse"] = 999.
            write_case(path, metadata, **arrays)
            with self.assertRaisesRegex(ValueError, "original mse"):
                verify_case(path)
            with path.open("ab") as stream:
                stream.write(b"deliberate corruption")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_case(path)

    def test_oracle_phase_refutes_irreducible_interference_explanation(self):
        arrays, metadata = fixture()
        arrays.update({name: np.eye(3, dtype=complex) for name in ("G", "A", "B")})
        arrays["H_true"] = arrays["left_est"] = -np.eye(3, dtype=complex)
        arrays["K_eff"] = -np.eye(3, dtype=complex)
        arrays["n"] = np.zeros_like(arrays["n"])
        arrays["Cn"] = np.array(0.0)
        arrays["y"] = arrays["x_hat"] = -arrays["x"]
        metadata["original_metrics"] = {"ser": 1.0, "ber": 1.0, "mse": 4.0}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rotation.npz"
            write_case(path, metadata, **arrays)
            result = diagnose(path)
            self.assertEqual(result["ablations"]["A0_original"]["ser"], 1.0)
            self.assertEqual(result["ablations"]["A1_common_phase"]["ser"], 0.0)
            self.assertEqual(result["ablations"]["A6_remove_interference"]["ser"], 1.0)
            flagged = analyze([path])["records"]
            self.assertEqual([row["trigger"] for row in flagged], ["ABOVE_RANDOM_BENCHMARK"])
            self.assertEqual(flagged[0]["case_counterfactuals"][0]["ablations"]["A1_common_phase"]["ser"], 0.0)


if __name__ == "__main__":
    unittest.main()

