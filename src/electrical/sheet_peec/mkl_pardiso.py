"""Intel oneMKL PARDISO backend for the near-field saddle-point preconditioner.

Calls ``pardiso`` in ``libmkl_rt`` via :mod:`ctypes` on the complex symmetric
quasi-definite upper-triangular CSR matrix ``[[Z, -A], [-A^T, -delta I]]``.

The OpenMP threading layer is matched to the runtime already loaded by
``electrical._pcbcore`` (unless overridden by ``PCB_MKL_THREADING_LAYER`` or
``MKL_THREADING_LAYER``): ``INTEL`` when ``libiomp5`` or LLVM/AOCC ``libomp``
is present (both share the ``__kmpc_*`` ABI and thread pool), and ``GNU`` when
only GCC's ``libgomp`` is present.  Mixing two incompatible OpenMP runtimes in
one process causes severe oversubscription.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from electrical import backend as _backend

MKL_THREADING_INTEL = 0
MKL_THREADING_SEQUENTIAL = 1
MKL_THREADING_GNU = 3
MKL_THREADING_TBB = 4

_LAYER_MAP = {
    "intel": MKL_THREADING_INTEL,
    "sequential": MKL_THREADING_SEQUENTIAL,
    "gnu": MKL_THREADING_GNU,
    "tbb": MKL_THREADING_TBB,
}

# PARDISO's triangular solve saturates around 32 threads on multi-NUMA CPUs;
# capping the automatic default avoids cross-NUMA barrier overhead while still
# allowing explicit counts or "budget" to request more.
MKL_PARDISO_MAX_DEFAULT_THREADS = 32

_MKL_LIB: ctypes.CDLL | None = None
_MKL_PATH: str | None = None
_MKL_LAYER: str | None = None


def _candidate_mkl_paths() -> list[str]:
    paths: list[str] = []
    explicit = os.environ.get("PCB_MKL_RT_PATH")
    if explicit:
        paths.append(explicit)
    mklroot = os.environ.get("MKLROOT")
    if mklroot:
        for rel in (
            "lib/libmkl_rt.so.3",
            "lib/libmkl_rt.so.2",
            "lib/libmkl_rt.so",
            "lib/intel64/libmkl_rt.so.3",
            "lib/intel64/libmkl_rt.so.2",
            "lib/intel64/libmkl_rt.so",
            "redist/intel64/mkl_rt.2.dll",
            "bin/mkl_rt.2.dll",
            "lib/libmkl_rt.dylib",
        ):
            candidate = Path(mklroot) / rel
            if candidate.exists():
                paths.append(str(candidate))
    if sys.platform == "win32":
        paths.extend(("mkl_rt.2.dll", "mkl_rt.dll"))
    elif sys.platform == "darwin":
        paths.extend(("libmkl_rt.2.dylib", "libmkl_rt.dylib"))
    else:
        paths.extend(("libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so"))
    found = ctypes.util.find_library("mkl_rt")
    if found:
        paths.append(found)
    return paths


def detect_mkl_threading_layer() -> str:
    """Choose an MKL OpenMP threading layer compatible with loaded runtimes."""
    explicit = (
        os.environ.get("PCB_MKL_THREADING_LAYER")
        or os.environ.get("MKL_THREADING_LAYER")
        or ""
    ).strip().lower()
    if explicit in _LAYER_MAP:
        return explicit
    # Ensure the native C++ extension (if present) is loaded before inspecting
    # mapped shared libraries so its OpenMP runtime is visible.
    try:
        _backend.core()
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            maps = ""
        has_kmpc = ("libiomp5" in maps) or ("/libomp.so" in maps)
        has_gomp = "libgomp.so" in maps
        if has_kmpc:
            return "intel"
        if has_gomp:
            return "gnu"
    return "intel"


def _configure_layer(lib: ctypes.CDLL, layer_name: str) -> None:
    if layer_name in _LAYER_MAP and hasattr(lib, "MKL_Set_Threading_Layer"):
        lib.MKL_Set_Threading_Layer.argtypes = [ctypes.c_int]
        lib.MKL_Set_Threading_Layer.restype = ctypes.c_int
        lib.MKL_Set_Threading_Layer(_LAYER_MAP[layer_name])


def load_mkl_rt() -> tuple[ctypes.CDLL, str]:
    """Load ``libmkl_rt`` once and configure a compatible threading layer."""
    global _MKL_LIB, _MKL_PATH, _MKL_LAYER
    if _MKL_LIB is not None and _MKL_PATH is not None:
        return _MKL_LIB, _MKL_PATH
    preferred = detect_mkl_threading_layer()
    fallback = "gnu" if preferred == "intel" else "intel"
    explicit = bool(
        (os.environ.get("PCB_MKL_THREADING_LAYER") or os.environ.get("MKL_THREADING_LAYER") or "").strip()
    )
    layers_to_try = (preferred,) if explicit else (preferred, fallback)
    last_error: Exception | None = None
    for candidate in _candidate_mkl_paths():
        try:
            lib = ctypes.CDLL(candidate)
        except OSError as exc:
            last_error = exc
            continue
        for layer_name in layers_to_try:
            try:
                _configure_layer(lib, layer_name)
                # Resolving pardiso verifies the selected threading library loads cleanly.
                _ = lib.pardiso
                _MKL_LIB = lib
                _MKL_PATH = candidate
                _MKL_LAYER = layer_name
                return lib, candidate
            except OSError as exc:
                last_error = exc
    raise RuntimeError(f"libmkl_rt could not be loaded: {last_error}")


def mkl_pardiso_available() -> bool:
    """True when ``libmkl_rt`` with ``pardiso`` can be loaded."""
    try:
        load_mkl_rt()
    except RuntimeError:
        return False
    return True


def mkl_threading_layer() -> str | None:
    """The threading layer configured on the loaded ``libmkl_rt``."""
    return _MKL_LAYER


def mkl_version_string() -> str:
    lib, path = load_mkl_rt()
    if hasattr(lib, "MKL_Get_Version_String"):
        buf = ctypes.create_string_buffer(256)
        lib.MKL_Get_Version_String.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.MKL_Get_Version_String(buf, 256)
        return f"{buf.value.decode(errors='replace').strip()} ({path})"
    return path


def _analysis_key(upper: sp.csr_matrix, threads: int) -> bytes:
    """Cache key including values because PARDISO MC64 scaling/matching runs in phase 11."""
    digest = hashlib.blake2b(digest_size=20)
    digest.update(np.asarray(upper.shape, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(upper.indptr, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(upper.indices, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(upper.data, dtype=np.complex128).tobytes())
    return digest.digest() + int(threads).to_bytes(4, "little")


class _PardisoHandle:
    """Owns a PARDISO ``pt`` handle and its symbolic analysis buffers."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        size: int,
        ia: np.ndarray,
        ja: np.ndarray,
        threads: int,
        parallel_metis: bool = True,
    ) -> None:
        self.lib = lib
        self.size = int(size)
        self.threads = max(1, int(threads))
        self.ia = ia
        self.ja = ja
        self.perm = np.zeros(self.size, dtype=np.int32)
        self.pt = (ctypes.c_int64 * 64)()
        self.iparm = np.zeros(64, dtype=np.int32)
        self.active = True

        c_mtype = ctypes.c_int(6)  # complex symmetric
        if hasattr(lib, "pardisoinit"):
            lib.pardisoinit(self.pt, ctypes.byref(c_mtype), ctypes.c_void_p(self.iparm.ctypes.data))
        self.iparm[0] = 1                               # non-default values
        # Minimum degree (0) for tiny graphs, METIS (2) for medium, parallel METIS (3) for large.
        if self.size < 64:
            self.iparm[1] = 0
        elif parallel_metis and self.threads > 1 and self.size >= 4096:
            self.iparm[1] = 3
        else:
            self.iparm[1] = 2
        self.iparm[7] = 0                               # no iterative refinement (preconditioner)
        self.iparm[9] = 13                              # pivot perturbation 1e-13 (below -delta)
        self.iparm[10] = 1                              # scaling for saddle-point scale disparity
        self.iparm[12] = 1                              # weighted matching for indefinite stability
        self.iparm[17] = -1                             # report factor nnz
        self.iparm[18] = 0                              # skip Mflops report
        self.iparm[20] = 0                              # 1x1 pivoting (30% faster solve on quasi-definite)
        self.iparm[24] = 0                              # parallel forward/backward solve
        self.iparm[34] = 1                              # 0-based CSR indexing

    def set_threads(self) -> None:
        if hasattr(self.lib, "MKL_Set_Num_Threads"):
            self.lib.MKL_Set_Num_Threads.argtypes = [ctypes.c_int]
            self.lib.MKL_Set_Num_Threads(self.threads)

    def call(
        self,
        *,
        phase: int,
        a: np.ndarray | None,
        nrhs: int = 1,
        b: np.ndarray | None = None,
        x: np.ndarray | None = None,
    ) -> None:
        self.set_threads()
        maxfct = ctypes.c_int(1)
        mnum = ctypes.c_int(1)
        mtype = ctypes.c_int(6)
        c_phase = ctypes.c_int(phase)
        n = ctypes.c_int(self.size)
        c_nrhs = ctypes.c_int(nrhs)
        msglvl = ctypes.c_int(0)
        error = ctypes.c_int(0)
        a_ptr = ctypes.c_void_p(0 if a is None else a.ctypes.data)
        b_ptr = ctypes.c_void_p(0 if b is None else b.ctypes.data)
        x_ptr = ctypes.c_void_p(0 if x is None else x.ctypes.data)
        self.lib.pardiso(
            self.pt,
            ctypes.byref(maxfct),
            ctypes.byref(mnum),
            ctypes.byref(mtype),
            ctypes.byref(c_phase),
            ctypes.byref(n),
            a_ptr,
            ctypes.c_void_p(self.ia.ctypes.data),
            ctypes.c_void_p(self.ja.ctypes.data),
            ctypes.c_void_p(self.perm.ctypes.data),
            ctypes.byref(c_nrhs),
            ctypes.c_void_p(self.iparm.ctypes.data),
            ctypes.byref(msglvl),
            b_ptr,
            x_ptr,
            ctypes.byref(error),
        )
        if error.value != 0:
            raise RuntimeError(f"oneMKL PARDISO phase={phase} failed with error={error.value}")

    def release(self) -> None:
        if self.active:
            self.active = False
            try:
                self.call(phase=-1, a=None)
            except Exception:
                pass

    def __del__(self) -> None:
        self.release()


# Single cached symbolic analysis for the next frequency of the same mesh.
_MKL_ANALYSES: dict[bytes, _PardisoHandle] = {}


def clear_mkl_analysis_cache() -> None:
    """Release any cached oneMKL PARDISO symbolic analyses."""
    handles = list(_MKL_ANALYSES.values())
    _MKL_ANALYSES.clear()
    for handle in handles:
        handle.release()


class MklPardisoQuasiDefiniteNear:
    """Complex symmetric quasi-definite near preconditioner via oneMKL PARDISO.

    ``solve(v)`` returns ``M^-1 v`` for the unregularized sign convention, for
    a vector or an ``(n, k)`` block.  ``close()`` keeps the symbolic analysis
    for the mesh's next frequency.
    """

    def __init__(
        self,
        near: Any,
        reduced: Any,
        regularization: float = 1e-12,
        threads: int | None = None,
        *,
        parallel_metis: bool = True,
    ) -> None:
        from electrical.threads import thread_budget

        from .near_factor import MUMPS_CHECK_RESIDUAL, quasi_definite_near_matrix

        try:
            lib, _ = load_mkl_rt()
        except RuntimeError as exc:
            raise ValueError(
                "near_factorization='mkl_pardiso' needs Intel oneMKL (libmkl_rt) on the library path or MKLROOT"
            ) from exc

        self.threads = (
            max(1, min(thread_budget(), MKL_PARDISO_MAX_DEFAULT_THREADS))
            if threads is None
            else max(1, int(threads))
        )

        matrix, sign, delta = quasi_definite_near_matrix(near, reduced, regularization)
        upper = sp.triu(matrix, format="csr")
        upper.sort_indices()
        self.size = int(upper.shape[0])
        # Small systems (< 2048 unknowns) run on 1 thread: faster than OpenMP overhead
        # and bit-identical across thread budgets.
        self.effective_threads = 1 if self.size < 2048 else self.threads
        self.delta = delta
        self._sign = sign.real.copy()
        self._a = np.ascontiguousarray(upper.data, dtype=np.complex128)
        self._key = _analysis_key(upper, self.effective_threads)
        self._refinement_steps = 0
        self._full_matrix: sp.csr_matrix | None = None

        handle = _MKL_ANALYSES.pop(self._key, None)
        self.reused_analysis = handle is not None
        if handle is None:
            ia = np.ascontiguousarray(upper.indptr, dtype=np.int32)
            ja = np.ascontiguousarray(upper.indices, dtype=np.int32)
            handle = _PardisoHandle(
                lib, self.size, ia, ja, self.effective_threads, parallel_metis=parallel_metis
            )
            t0 = time.perf_counter()
            try:
                handle.call(phase=11, a=self._a)
            except RuntimeError as exc:
                # METIS can return error=-2 on disconnected small graphs; retry with MD ordering.
                if "error=-2" in str(exc) and handle.iparm[1] != 0:
                    handle.release()
                    handle = _PardisoHandle(
                        lib, self.size, ia, ja, self.effective_threads, parallel_metis=False
                    )
                    handle.iparm[1] = 0
                    handle.call(phase=11, a=self._a)
                else:
                    handle.release()
                    raise
            except Exception:
                handle.release()
                raise
            self.analysis_seconds = time.perf_counter() - t0
        else:
            self.analysis_seconds = 0.0

        t1 = time.perf_counter()
        try:
            handle.call(phase=22, a=self._a)
        except Exception:
            handle.release()
            raise
        self.factor_seconds = time.perf_counter() - t1
        self.factor_entries = int(handle.iparm[17])
        self._handle: _PardisoHandle | None = handle

        probe = np.random.default_rng(0).standard_normal(self.size).astype(np.complex128)
        check = self._solve_raw(probe)
        self.check_residual = float(np.linalg.norm(matrix @ check - probe) / np.linalg.norm(probe))
        if not self.check_residual <= MUMPS_CHECK_RESIDUAL:
            # Static pivoting can occasionally lose extra digits on severely
            # ill-conditioned geometries; fall back to 1-step refinement before rejecting.
            self._full_matrix = matrix
            self._refinement_steps = 1
            check = self._solve_refined(probe)
            self.check_residual = float(np.linalg.norm(matrix @ check - probe) / np.linalg.norm(probe))
        if not self.check_residual <= MUMPS_CHECK_RESIDUAL:
            self._handle = None
            handle.release()
            raise RuntimeError(
                f"oneMKL PARDISO near factor solved its own matrix only to {self.check_residual:.1e} "
                f"(threads={self.threads})"
            )

    def _solve_raw(self, rhs: np.ndarray) -> np.ndarray:
        handle = self._handle
        if handle is None:
            raise RuntimeError("the near factor was closed")
        if rhs.ndim == 1:
            b = np.ascontiguousarray(rhs, dtype=np.complex128)
            x = np.empty_like(b)
            handle.call(phase=33, a=self._a, nrhs=1, b=b, x=x)
            return x
        columns = rhs.shape[1]
        # Always loop nrhs=1 per column: oneMKL PARDISO's multi-RHS complex
        # symmetric solve falls back to sequential execution, and solving each
        # column identically keeps lockstep bit-for-bit identical to alone.
        out = np.empty(rhs.shape, dtype=np.complex128)
        for col in range(columns):
            b_col = np.ascontiguousarray(rhs[:, col], dtype=np.complex128)
            x_col = np.empty_like(b_col)
            handle.call(phase=33, a=self._a, nrhs=1, b=b_col, x=x_col)
            out[:, col] = x_col
        return out

    def _solve_refined(self, rhs: np.ndarray) -> np.ndarray:
        x = self._solve_raw(rhs)
        if self._refinement_steps > 0 and self._full_matrix is not None:
            for _ in range(self._refinement_steps):
                x = x + self._solve_raw(rhs - self._full_matrix @ x)
        return x

    def solve(self, vector: np.ndarray) -> np.ndarray:
        if self._handle is None:
            raise RuntimeError("the near factor was closed")
        sign = self._sign if vector.ndim == 1 else self._sign[:, None]
        return self._solve_refined(np.asarray(vector, dtype=np.complex128) * sign)

    __call__ = solve

    def close(self) -> None:
        """Keep the symbolic analysis for the next frequency and detach this factor."""
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        clear_mkl_analysis_cache()
        _MKL_ANALYSES[self._key] = handle
