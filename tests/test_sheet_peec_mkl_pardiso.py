"""The near preconditioner factored by Intel oneMKL PARDISO (``near_factorization='mkl_pardiso'``).

Runs where ``libmkl_rt`` can be loaded; thread resolution, layer detection, and
refusal without oneMKL run everywhere.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from electrical.sheet_peec import mkl_pardiso, near_factor
from electrical.sheet_peec.mkl_pardiso import MklPardisoQuasiDefiniteNear, mkl_pardiso_available

needs_mkl = pytest.mark.skipif(not mkl_pardiso_available(), reason="Intel oneMKL (libmkl_rt) is not available")


def _near_system(seed: int = 0):
    rng = np.random.default_rng(seed)
    branches, nodes = 40, 15
    coupling = sp.random(branches, branches, density=0.1, random_state=seed) * 1e-5
    near = sp.diags(1e-3 + 1e-4 * rng.random(branches)) + 1j * 2e-3 * (coupling + coupling.T + sp.identity(branches))
    reduced = sp.random(
        branches, nodes, density=0.2, random_state=seed + 1, data_rvs=lambda n: rng.choice([-1.0, 1.0], n)
    )
    reduced = sp.csr_matrix(reduced + sp.eye(branches, nodes))
    return sp.csr_matrix(near), reduced


@needs_mkl
@pytest.mark.parametrize("threads", [1, 2])
def test_mkl_pardiso_solves_the_near_saddle_point_matrix(threads: int) -> None:
    near, reduced = _near_system()
    saddle = sp.bmat([[near, -reduced], [reduced.T, None]], format="csc")
    rng = np.random.default_rng(3)
    vector = rng.standard_normal(saddle.shape[0]) + 1j * rng.standard_normal(saddle.shape[0])
    block = rng.standard_normal((saddle.shape[0], 3)) + 1j * rng.standard_normal((saddle.shape[0], 3))
    near_factor.clear_near_factor_cache()
    factor = MklPardisoQuasiDefiniteNear(near, reduced, 1e-12, threads=threads)
    try:
        assert np.allclose(factor.solve(vector), spl.spsolve(saddle, vector), rtol=1e-7, atol=0)
        solved = factor.solve(block)
        assert solved.shape == block.shape
        for column in range(block.shape[1]):
            assert np.allclose(solved[:, column], spl.spsolve(saddle, block[:, column]), rtol=1e-7, atol=0)
    finally:
        factor.close()
        near_factor.clear_near_factor_cache()


@needs_mkl
def test_mkl_pardiso_reuses_analysis_for_matching_matrix() -> None:
    near_factor.clear_near_factor_cache()
    near, reduced = _near_system()
    first = MklPardisoQuasiDefiniteNear(near, reduced, threads=2)
    assert not first.reused_analysis
    first.close()
    second = MklPardisoQuasiDefiniteNear(near, reduced, threads=2)
    assert second.reused_analysis
    third = MklPardisoQuasiDefiniteNear(near, reduced, threads=2)
    assert not third.reused_analysis
    second.close()
    third.close()
    # Different frequency values get a fresh analysis so MC64 scaling matches them.
    shifted = MklPardisoQuasiDefiniteNear(near.real + 2j * near.imag, reduced, threads=2)
    assert not shifted.reused_analysis
    shifted.close()
    with pytest.raises(RuntimeError):
        second.solve(np.zeros(second.size, dtype=complex))
    near_factor.clear_near_factor_cache()


@needs_mkl
@pytest.mark.parametrize("cases", [1, 3])
def test_solving_with_mkl_pardiso_matches_superlu(cases: int) -> None:
    from electrical.sheet_peec import current_field_contract as cfc
    from test_current_field_contract import _problem

    value = _problem(frequency_hz=3e7)
    settings = {"maximum_filaments": 64, "preconditioner": "near", "relative_tolerance": 1e-10}
    problems = [value] * cases
    reference = cfc.solve_current_field_problems(problems, dict(settings, near_factorization="superlu"))
    pardiso = cfc.solve_current_field_problems(
        problems, dict(settings, near_factorization="mkl_pardiso", near_factor_threads=2)
    )
    for left, right in zip(reference, pardiso):
        assert right.metrics["near_factorization"] == "mkl_pardiso"
        assert right.metrics["near_factor_threads"] == 2
        assert right.metrics["converged"]
        keys = list(left.voltage_phasor)
        a = np.array([left.voltage_phasor[k] for k in keys])
        b = np.array([right.voltage_phasor[k] for k in keys])
        assert np.max(np.abs(a - b)) <= 1e-8 * np.max(np.abs(a))


def test_mkl_pardiso_default_threads_cap_at_32(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(near_factor, "thread_budget", lambda: 8)
    assert near_factor.resolve_near_factor_threads(None, "mkl_pardiso") == 8
    assert near_factor.resolve_near_factor_threads(None, "mumps_quasi_definite") == 1
    monkeypatch.setattr(near_factor, "thread_budget", lambda: 96)
    assert near_factor.resolve_near_factor_threads(None, "mkl_pardiso") == 32
    assert near_factor.resolve_near_factor_threads("budget", "mkl_pardiso") == 96
    assert near_factor.resolve_near_factor_threads(48, "mkl_pardiso") == 48


def test_mkl_threading_layer_honors_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PCB_MKL_THREADING_LAYER", "gnu")
    assert mkl_pardiso.detect_mkl_threading_layer() == "gnu"
    monkeypatch.delenv("PCB_MKL_THREADING_LAYER")
    monkeypatch.setenv("MKL_THREADING_LAYER", "intel")
    assert mkl_pardiso.detect_mkl_threading_layer() == "intel"


def test_mkl_pardiso_is_refused_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from electrical.sheet_peec import sheet_peec

    monkeypatch.setattr(mkl_pardiso, "mkl_pardiso_available", lambda: False)
    with pytest.raises(ValueError, match="oneMKL"):
        sheet_peec.solve_sheet_cases(None, None, [], near_factorization="mkl_pardiso")  # type: ignore[arg-type]
