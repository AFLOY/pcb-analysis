"""Parallel GMRES Arnoldi orthogonalization (DGKS CGS2) and basis combination."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from electrical import backend as _backend
from electrical.sheet_peec.sheet_peec import _gmres_restarted


def _linalg():
    core = _backend.core()
    return getattr(core, "linalg", None) if core is not None else None


needs_native_gmres = pytest.mark.skipif(
    _linalg() is None or not hasattr(_linalg(), "arnoldi_orthogonalize"),
    reason="electrical._pcbcore.linalg.arnoldi_orthogonalize is not built",
)


@needs_native_gmres
@pytest.mark.parametrize("n", [64, 5000])
@pytest.mark.parametrize("threads", [1, 4, 8])
def test_arnoldi_orthogonalize_preserves_orthogonality_and_decomposition(n: int, threads: int) -> None:
    linalg = _linalg()
    rng = np.random.default_rng(123)
    k = 24
    # Build orthonormal basis V via QR
    raw = rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))
    q, _ = np.linalg.qr(raw, mode="reduced")
    V = np.ascontiguousarray(q.T, dtype=np.complex128)  # (k, n)

    # Construct a nearly linearly dependent vector to force DGKS reorthogonalization
    coeffs = rng.standard_normal(k) + 1j * rng.standard_normal(k)
    pert = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-6
    w_orig = np.ascontiguousarray(coeffs @ V + pert, dtype=np.complex128)
    w = w_orig.copy()

    h_col, h0, h1 = linalg.arnoldi_orthogonalize(V, k, w, threads)
    assert np.isclose(h0, np.linalg.norm(w_orig), rtol=1e-13)
    assert np.isclose(h1, np.linalg.norm(w), rtol=1e-13)
    # Decomposition: w_orig == h_col @ V + w
    reconstructed = h_col @ V + w
    assert np.linalg.norm(reconstructed - w_orig) <= 1e-13 * h0
    # Orthogonality to machine precision even under 1e-6 cancellation
    dots = np.abs(V.conj() @ w)
    assert float(np.max(dots)) <= 1e-13 * h1


@needs_native_gmres
def test_arnoldi_orthogonalize_is_bit_identical_across_thread_counts() -> None:
    linalg = _linalg()
    rng = np.random.default_rng(7)
    n, k = 10000, 16
    q, _ = np.linalg.qr(rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k)), mode="reduced")
    V = np.ascontiguousarray(q.T, dtype=np.complex128)
    w0 = np.ascontiguousarray(rng.standard_normal(n) + 1j * rng.standard_normal(n), dtype=np.complex128)

    w1, w4, w8 = w0.copy(), w0.copy(), w0.copy()
    h1_c, a0, a1 = linalg.arnoldi_orthogonalize(V, k, w1, 1)
    h4_c, b0, b1 = linalg.arnoldi_orthogonalize(V, k, w4, 4)
    h8_c, c0, c1 = linalg.arnoldi_orthogonalize(V, k, w8, 8)
    assert np.array_equal(h1_c, h4_c) and np.array_equal(h1_c, h8_c)
    assert np.array_equal(w1, w4) and np.array_equal(w1, w8)
    assert a0 == b0 == c0 and a1 == b1 == c1


@needs_native_gmres
@pytest.mark.parametrize("threads", [1, 4])
def test_combine_basis_matches_numpy_matmul(threads: int) -> None:
    linalg = _linalg()
    rng = np.random.default_rng(11)
    n, k = 4096, 20
    V = np.ascontiguousarray(rng.standard_normal((k, n)) + 1j * rng.standard_normal((k, n)), dtype=np.complex128)
    y = np.ascontiguousarray(rng.standard_normal(k) + 1j * rng.standard_normal(k), dtype=np.complex128)
    x0 = np.ascontiguousarray(rng.standard_normal(n) + 1j * rng.standard_normal(n), dtype=np.complex128)
    x = x0.copy()
    linalg.combine_basis(V, y, x, threads)
    expected = x0 + y @ V
    assert np.allclose(x, expected, rtol=1e-13, atol=1e-13)


def test_gmres_restarted_matches_scipy_on_complex_nonsymmetric_system() -> None:
    rng = np.random.default_rng(99)
    n = 400
    diag = np.linspace(1.0, 20.0, n) + 1j * np.linspace(-5.0, 5.0, n)
    off = sp.random(n, n, density=0.02, random_state=99, format="csr")
    A = sp.diags(diag, format="csr") + 0.1 * (off - 0.5j * off.T)
    M_inv = sp.diags(1.0 / diag, format="csr")
    b = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    x_ref, info_ref = spla.gmres(A, b, M=M_inv, rtol=1e-11, restart=30, maxiter=50)
    assert info_ref == 0
    x_par, info_par, iters = _gmres_restarted(
        lambda v: A @ v,
        lambda v: M_inv @ v,
        b,
        rtol=1e-11,
        restart=30,
        maxiter=50,
        threads=4,
    )
    assert info_par == 0
    assert iters > 0
    rel_res = np.linalg.norm(A @ x_par - b) / np.linalg.norm(b)
    assert rel_res <= 1e-10
    assert np.linalg.norm(x_par - x_ref) <= 1e-9 * np.linalg.norm(x_ref)
