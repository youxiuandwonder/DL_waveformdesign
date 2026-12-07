"""Run numerical checks with ``pixi run python -B -m ntn.check_learn_dictionaries``."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises

from .learn_dictionaries import fit_dictionaries
from .operators import rx_shift_basis


ROUND_OFF = 2e-13


def check_physical_and_structured_orders():
    physical = rx_shift_basis(2, (0, 2, 4))
    tx = np.zeros((2, 9))
    tx[0, [3, 5]] = [2, -1]
    tx[1, 6] = 1
    rx = np.stack((100 * physical[5] + 1j * physical[1], 8j * physical[4] + physical[2]))
    pairs = fit_dictionaries(tx, rx, physical, max_k=6)

    assert_array_equal(pairs["physical"].tx_directions, np.eye(9)[:, :6])
    assert_array_equal(pairs["physical"].rx_atoms, physical[:6])
    assert pairs["physical"].tx_coordinate_order == tuple(range(6))
    assert pairs["physical"].rx_shift_order == tuple(range(6))
    structured = pairs["structured"]
    assert structured.tx_coordinate_order == (3, 5, 6, 0, 1, 2)
    assert structured.rx_shift_order == (0, 5, 4, 1, 2, 3)
    assert_array_equal(structured.tx_directions, np.eye(9)[:, structured.tx_coordinate_order])
    assert_array_equal(structured.rx_atoms, physical[list(structured.rx_shift_order)])
    assert np.any(np.all(structured.rx_atoms[1] == 0, axis=1))

    permuted = physical[[1, 0, 2, 3, 4, 5]]
    pairs = fit_dictionaries(tx, rx, permuted, max_k=2)
    assert_array_equal(pairs["physical"].rx_atoms[0], physical[1])
    assert_array_equal(pairs["structured"].rx_atoms[0], np.eye(6))
    no_identity = fit_dictionaries(tx, rx, physical[1:], max_k=2)
    assert_array_equal(no_identity["structured"].rx_atoms[0], physical[5])


def check_uncentered_pca_and_free_fits():
    physical = rx_shift_basis(2, (0, 2, 4))
    tx = np.zeros((7, 9))
    tx[:3, :2] = [[4, 0], [4, 1], [4, -1]]
    rng = np.random.default_rng(736)
    rx = rng.standard_normal((7, 6, 6)) + 1j * rng.standard_normal((7, 6, 6))
    rx += 2 + 3j
    pairs = fit_dictionaries(tx, rx, physical, max_k=6)
    pca, free = pairs["pca"], pairs["free"]
    assert_allclose(pca.tx_directions[:, 0], np.eye(9)[:, 0], atol=ROUND_OFF)
    tx_values = np.linalg.svd(tx, compute_uv=False)
    flattened_rx = rx.reshape(len(rx), -1)
    matrix_values = np.linalg.svd(flattened_rx, compute_uv=False)
    row_values = np.linalg.svd(rx.transpose(1, 0, 2), compute_uv=False)
    assert_allclose(pca.tx_directions.T @ pca.tx_directions, np.eye(6), atol=ROUND_OFF)
    assert_allclose(free.tx_directions.T @ free.tx_directions, np.eye(6), atol=ROUND_OFF)
    pca_flat = pca.rx_atoms.reshape(6, -1)
    assert_allclose(pca_flat @ pca_flat.conj().T, np.eye(6), atol=ROUND_OFF)
    free_rows = free.rx_atoms.transpose(1, 0, 2)
    assert_allclose(
        free_rows @ free_rows.conj().transpose(0, 2, 1),
        np.broadcast_to(np.eye(6), (6, 6, 6)),
        atol=ROUND_OFF,
    )

    for k in range(1, 7):
        tx_basis = pca.tx_directions[:, :k]
        tx_residual = tx - (tx @ tx_basis) @ tx_basis.T
        assert_allclose(np.linalg.norm(tx_residual) ** 2, np.sum(tx_values[k:] ** 2), atol=ROUND_OFF)
        atoms = pca_flat[:k]
        matrix_residual = flattened_rx - (flattened_rx @ atoms.conj().T) @ atoms
        assert_allclose(
            np.linalg.norm(matrix_residual) ** 2, np.sum(matrix_values[k:] ** 2), atol=ROUND_OFF
        )
        atoms = free.rx_atoms[:k]
        coefficients = np.einsum("nrc,krc->nkr", rx, atoms.conj())
        reconstruction = np.stack([np.einsum("kr,krc->rc", b, atoms) for b in coefficients])
        assert_allclose(
            np.linalg.norm(rx - reconstruction) ** 2, np.sum(row_values[:, k:] ** 2), atol=ROUND_OFF
        )

    # Compare rank one with the actual rowwise coefficient model for both fits.
    def rank_one_loss(atom):
        coefficients = np.einsum("nrc,rc->nr", rx, atom.conj()) / np.sum(abs(atom) ** 2, axis=1)
        return np.linalg.norm(rx - coefficients[:, :, None] * atom) ** 2

    assert rank_one_loss(free.rx_atoms[0]) < rank_one_loss(pca.rx_atoms[0])

    # A dominant channel and an orthogonal weaker channel can both benefit
    # from rotating the first free direction toward the weaker channel.
    tx = np.zeros((2, 9))
    tx[:, :2] = [[2, 0], [0, 1]]
    pairs = fit_dictionaries(tx, rx[:2], physical, max_k=2)

    def worst_tx_loss(pair):
        direction = pair.tx_directions[:, 0]
        residual = tx - (tx @ direction)[:, None] * direction
        return np.max(np.sum(residual**2, axis=1))

    assert abs(pairs["free"].tx_directions[1, 0]) > 0.1
    assert worst_tx_loss(pairs["free"]) < worst_tx_loss(pairs["pca"])


def check_reproducible_prefixes_and_rank_deficits():
    physical = rx_shift_basis(2, (0, 2, 4))
    tx = np.zeros((2, 9))
    tx[:, :2] = np.eye(2)  # Tied nonzero directions and a deficient sample rank.
    rx = np.zeros((2, 6, 6), dtype=complex)
    rx[0, 0, 2] = 1j
    rx[1, 1, 3] = 1
    pairs = fit_dictionaries(tx, rx, physical, max_k=6)
    repeat = fit_dictionaries(tx, rx, physical, max_k=np.int64(6))
    shorter = fit_dictionaries(tx, rx, physical, max_k=3)
    for name, pair in pairs.items():
        assert pair.tx_directions.shape == (9, 6) and pair.tx_directions.dtype == np.float64
        assert pair.rx_atoms.shape == (6, 6, 6) and pair.rx_atoms.dtype == np.complex128
        assert_array_equal(pair.tx_directions, repeat[name].tx_directions)
        assert_array_equal(pair.rx_atoms, repeat[name].rx_atoms)
        assert_array_equal(pair.tx_directions[:, :3], shorter[name].tx_directions)
        assert_array_equal(pair.rx_atoms[:3], shorter[name].rx_atoms)

    pca_tx = pairs["pca"].tx_directions
    assert_allclose(pca_tx[:, :2] @ pca_tx[:, :2].T, np.diag([1, 1] + [0] * 7), atol=ROUND_OFF)
    assert_allclose(pca_tx[:, 2:], np.eye(9)[:, 2:6], atol=ROUND_OFF)
    assert_allclose(pairs["free"].rx_atoms[:, 2, :], np.eye(6), atol=ROUND_OFF)
    zeros = fit_dictionaries(tx * 0, rx * 0, physical, max_k=6)
    assert_array_equal(zeros["pca"].tx_directions, np.eye(9)[:, :6])
    assert_array_equal(zeros["free"].rx_atoms, np.broadcast_to(np.eye(6)[:, None, :], (6, 6, 6)))

    for scale in (1e-320, 1e300):
        scaled = fit_dictionaries(tx * scale, rx * scale, physical, max_k=6)
        for name, pair in pairs.items():
            assert_array_equal(pair.tx_directions, scaled[name].tx_directions)
            assert_array_equal(pair.rx_atoms, scaled[name].rx_atoms)


def check_validation():
    physical = rx_shift_basis(2, (0, 2, 4))
    tx = np.ones((1, 9))
    rx = np.ones((1, 6, 6))
    for bad_k in (0, True, 2.0, 7):
        assert_raises(ValueError, fit_dictionaries, tx, rx, physical, max_k=bad_k)
    assert_raises(ValueError, fit_dictionaries, tx, rx, physical[:1], max_k=2)
    assert_raises(ValueError, fit_dictionaries, tx[:, :1], rx, physical, max_k=2)
    assert_raises(ValueError, fit_dictionaries, tx, rx[:, :-1], physical, max_k=1)
    assert_raises(ValueError, fit_dictionaries, tx, rx, physical[:, :-1], max_k=1)
    assert_raises(ValueError, fit_dictionaries, tx[:0], rx, physical, max_k=1)
    assert_raises(ValueError, fit_dictionaries, tx, np.tile(rx, (2, 1, 1)), physical, max_k=1)
    assert_raises(ValueError, fit_dictionaries, tx.astype(complex), rx, physical, max_k=1)
    assert_raises(ValueError, fit_dictionaries, tx, rx * np.inf, physical, max_k=1)


if __name__ == "__main__":
    check_physical_and_structured_orders()
    check_uncentered_pca_and_free_fits()
    check_reproducible_prefixes_and_rank_deficits()
    check_validation()
    print("All dictionary learning checks passed.")
