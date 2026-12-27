"""The near preconditioner with its couplings to the next cells whole against tapered: iterations, time, memory, answer.

``sheet_peec._near_taper`` keeps 1 of a coupling within a cell, 1/2 to the next cell and 1/4 diagonally.  Each case below
is solved with the couplings whole (before) and with the taper, one process a run.  The operator does not depend on the
taper, so the answers have to agree.  ``CRITERIA`` was written before the comparison was run.

    P=.venv/bin/python; S=experiments/sheet_near_coupling_benchmark.py; O=benchmark-results/near_taper
    $P $S --part small --out ${O}_small.json                # likewise --part large, --part spectrum
    $P $S --remeasure ${O}_small.json ${O}_large.json --out benchmark-results/remeasured.json
    $P $S --merge ${O}_*.json --second benchmark-results/remeasured.json --out docs/SHEET_NEAR_COUPLING_RESULTS.json

A solve takes the default thread budget (the operator and the orthogonalisation) and the default threads of its near factor,
one for MUMPS and the budget for oneMKL PARDISO; both are in ``environment``.  ``auto`` takes oneMKL where it is found
(``PCB_MKL_RT_PATH``); its merged record goes into the other's by ``--onemkl``.  Two at a time, solves of one and the same matrix differ by up to 1.27x in time.  ``--remeasure`` therefore repeats every
case whose wall ratio came out above ``CLOSE``, passed or not, alone and ``REPEATS`` runs a side, and the merged record
judges those cases by it.  ``spectrum`` finds the smallest eigenvalue of the near inductance of the smaller meshes.
``--backend cuda`` solves the ``near`` cases on the device, one at a time (that path has no ``block``: ``--skip block``); its part
files go into the record by ``--cuda``.
``--problem name=file.json.gz`` adds a ``port-impedance-problem/v1`` of a board that is not in this repository.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "experiments"), str(ROOT / "tests")]

SOLUTION_TOLERANCE, WALL_RATIO, WALL_RATIO_LOW, MEMORY_RATIO = 1e-6, 1.10, 1.35, 1.05
CRITERIA = (
    "the taper is adopted when in every case it converges; where the whole couplings converge too the answers agree "
    f"to {SOLUTION_TOLERANCE:g} of the largest entry, the median wall time of the solve is at most {WALL_RATIO:g}x -- "
    f"{WALL_RATIO_LOW:g}x for the planes at 800 kHz, where the resistance covers the whole couplings' negative directions and "
    f"a slower solve was accepted for having nothing to tune -- and the peak RSS at most {MEMORY_RATIO:g}x theirs"
)
# name: (part, fixture arguments).  max_iterations counts restart cycles of 120.
CASES = {
    "plane 0.5 mm, 800 kHz": ("small", ("plane", 0.5, 8e5, "near")),
    "plane 0.25 mm, 800 kHz": ("small", ("plane", 0.25, 8e5, "near")),
    "plane 0.2 mm, 800 kHz": ("small", ("plane", 0.2, 8e5, "near")),
    "plane 0.25 mm, 30 MHz": ("small", ("plane", 0.25, 3e7, "near")),
    "plane 0.25 mm, 800 kHz, block": ("small", ("plane", 0.25, 8e5, "block")),
    "plane 0.5 mm, 30 MHz, block": ("block", ("plane", 0.5, 3e7, "block")),
    "plane 0.25 mm, 30 MHz, block": ("block", ("plane", 0.25, 3e7, "block")),
    "hot loop 0.4 mm, no strands, 1 MHz, block": ("block", ("hot", "0p4mm", 1e6, {"preconditioner": "block", "edge_strands": False})),
    "hot loop 0.4 mm, no strands, 30 MHz, block": ("block", ("hot", "0p4mm", 3e7, {"preconditioner": "block", "edge_strands": False})),
    "hot loop 0.4 mm, 1 MHz": ("small", ("hot", "0p4mm", 1e6)),
    "hot loop 0.2 mm, 1 MHz": ("small", ("hot", "0p2mm", 1e6)),
    "strip pair 0.2 mm, one filament, 30 MHz": ("small", ("strip", 0.2, 3e7, {"maximum_filaments": 1, "edge_strands": False})),
    "strip pair 0.4 mm, filaments, 30 MHz": ("small", ("strip", 0.4, 3e7, {"maximum_filaments": 64, "edge_strands": False})),
    "strip pair 0.4 mm, edge strands, 30 MHz": ("small", ("strip", 0.4, 3e7, {"maximum_filaments": 64})),
    "strip line, graded grid (pFFT), 1 MHz": ("small", ("graded", 1e6)),
    "strip line, graded grid (pFFT), 30 MHz": ("small", ("graded", 3e7)),
    "boost stage, 3 ports, 1 MHz": ("small", ("boost", 1e6)),
    "boost stage, 3 ports, 30 MHz": ("small", ("boost", 3e7)),
    "boost stage, 3 ports, 100 MHz": ("small", ("boost", 1e8)),
    "boost stage, 3 ports, 10 MHz": ("small", ("boost", 1e7)),
    "strip pair 0.2 mm, edge strands, 1 MHz": ("small", ("strip", 0.2, 1e6, {"maximum_filaments": 64})),
    "strip pair 0.2 mm, edge strands, 10 MHz": ("small", ("strip", 0.2, 1e7, {"maximum_filaments": 64})),
    "plane 0.15 mm, 5 MHz": ("large", ("plane", 0.15, 5e6, "near")),
    "plane 0.1 mm, 8 MHz": ("large", ("plane", 0.1, 8e6, "near")),
    "hot loop 0.1 mm, 1 MHz": ("large", ("hot", "0p1mm", 1e6)),
    "hot loop 0.4 mm, 30 MHz": ("large", ("hot", "0p4mm", 3e7)),
    "hot loop 0.2 mm, 30 MHz": ("large", ("hot", "0p2mm", 3e7)),
    "hot loop 0.1 mm, 30 MHz": ("large", ("hot", "0p1mm", 3e7)),
    "strip pair 0.2 mm, filaments, 30 MHz": ("large", ("strip", 0.2, 3e7, {"maximum_filaments": 64, "edge_strands": False})),
    "plane 0.1 mm, 800 kHz": ("large", ("plane", 0.1, 8e5, "near")),
}
SPECTRUM = ("plane 0.5 mm, 800 kHz", "hot loop 0.4 mm, 1 MHz", "hot loop 0.4 mm, 30 MHz", "strip pair 0.2 mm, one filament, 30 MHz",
            "strip pair 0.4 mm, filaments, 30 MHz", "strip pair 0.4 mm, edge strands, 30 MHz",
            "strip line, graded grid (pFFT), 30 MHz")
CYCLES = 10                      # of 120 iterations; the large cases may take what they need
RESTART = 120
CLOSE, REPEATS = 0.9, 5


def _answer(fixture, cycles, backend="cpu"):
    """The case's answer (node voltages or port impedances) and the relative tolerance it was asked to."""
    from electrical.sheet_peec import solve_port_impedance_problem
    from electrical.sheet_peec.current_field_contract import solve_current_field_problem
    from electrical.sheet_peec.sheet_peec import solve_sheet_case

    kind, *rest = fixture
    asked = {"maximum_iterations": cycles, "restart": RESTART, "execution_backend": backend}

    def field(value, settings):
        voltage = solve_current_field_problem(value, {**settings, **asked, "relative_tolerance": 1e-9}).voltage_phasor
        return np.array([voltage[key] for key in sorted(voltage)]), 1e-9

    def ports(value, frequency, count):
        at = np.linspace(0, len(value["ports"]) - 1, count).round().astype(int)
        value = dict(value, frequencies_hz=[frequency], ports=[value["ports"][k] for k in at])
        result = solve_port_impedance_problem(value, {**asked, "maximum_filaments": 1, "relative_tolerance": 1e-6})
        return result.impedances[0].z_ohm.ravel(), 1e-6

    def case(mesh, operator, terminals, frequency, preconditioner):
        options = dict(frequency_hz=frequency, preconditioner=preconditioner, tolerance=1e-9, restart=RESTART, max_iterations=cycles)
        if backend == "cuda":
            from electrical.sheet_peec.sheet_cuda import solve_sheet_case_cuda

            return solve_sheet_case_cuda(mesh, operator, terminals, **options)[0].node_voltage, 1e-9
        return solve_sheet_case(mesh, operator, terminals, **options).node_voltage, 1e-9

    if kind == "plane":
        from sheet_preconditioner_benchmark import build

        return case(*build(rest[0]), rest[1], rest[2])
    if kind == "graded":
        from electrical.matrix_free_mpir_fem import TensorGrid, graded_edges
        from electrical.sheet_peec.sheet_peec import SheetMesh, Terminal, ViaBranch
        from electrical.sheet_peec.sheet_pfft import PfftSheetInductanceOperator
        from sheet_pfft_acceptance import STACKUP

        edges = graded_edges(0.0, 12e-3, coarse_pitch_m=0.5e-3, fine_pitch_m=0.1e-3,
                             refine_m=[(0.0, 1.0e-3), (11e-3, 12e-3)], margin_m=0.5e-3)
        grid = TensorGrid(edges, np.linspace(0.0, 1.0e-3, 11))
        rows, cols = grid.shape
        mesh = SheetMesh((rows, cols), None, STACKUP, np.ones((2, rows, cols), bool), grid=grid,
                         vias=tuple(ViaBranch(r, cols - 1, 1, 0, 1e-4) for r in range(rows)))
        ends = [Terminal(name, layer, tuple((r, 0) for r in range(rows)), amperes)
                for name, layer, amperes in (("in", 0, 1.0), ("out", 1, -1.0))]
        return case(mesh, PfftSheetInductanceOperator(mesh), ends, rest[0], "near")
    if kind == "hot":
        from sheet_cuda_hot_loop_benchmark import load_problem

        value = load_problem(rest[0])
        return field(dict(value, frequency_hz=rest[1]), {**value["solver_settings"], **(rest[2] if len(rest) > 2 else {})})
    if kind == "strip":
        from test_sheet_peec_edge_strands import _strip_pair

        return field(_strip_pair(5.0, 20.0, rest[0], rest[1]), rest[2])
    if kind == "boost":
        from port_impedance_scale_benchmark import board

        return ports(board(), rest[0], 3)
    if kind == "file":
        with gzip.open(rest[0], "rt", encoding="utf-8") as handle:
            return ports(json.load(handle), rest[1], 2)
    raise ValueError(kind)


def _run(fixture, tapered, cycles, spectrum, out):
    """One solve in this process: the AC solves' iterations, residual and time, the process's peak memory."""
    from electrical.sheet_peec import mkl_pardiso, near_factor, sheet_peec

    if not tapered:
        sheet_peec._near_taper = lambda rows, columns: np.ones(np.broadcast(rows, columns).shape)
    solves, entries, matrices = [], [], []
    solve_ac, near_of = sheet_peec._solve_ac, sheet_peec._near_impedance

    def timed(*arguments, **options):
        began = time.perf_counter()
        solutions = solve_ac(*arguments, **options)
        seconds = time.perf_counter() - began
        for solution in solutions if isinstance(solutions, (list, tuple)) else [solutions]:
            solves.append((int(solution.iterations), float(solution.residual), bool(solution.converged), seconds))
            seconds = 0.0
        return solutions

    def kept(*arguments):
        near = near_of(*arguments)
        entries.append(int(near.nnz))
        matrices.append(near)
        return near

    def noting(factorization):
        class Factor(factorization):
            def __init__(self, *arguments, **options):
                super().__init__(*arguments, **options)
                factored.append((self.factor_entries, self.threads, self.check_residual))
        return Factor

    factored: list[tuple[int, int, float]] = []
    sheet_peec._solve_ac, sheet_peec._near_impedance = timed, kept
    sheet_peec.MumpsQuasiDefiniteNear = noting(near_factor.MumpsQuasiDefiniteNear)
    mkl_pardiso.MklPardisoQuasiDefiniteNear = noting(mkl_pardiso.MklPardisoQuasiDefiniteNear)
    answer, tolerance = _answer(fixture, cycles)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    record = {
        "tapered": tapered, "branches": int(matrices[-1].shape[0]), "tolerance": tolerance,
        "iterations": [s[0] for s in solves], "residual": max(s[1] for s in solves), "converged": all(s[2] for s in solves),
        "solve_s": sum(s[3] for s in solves), "peak_rss_mb": round(peak, 1), "near_entries": entries[-1],
        **dict(zip(("factor_entries", "factor_threads", "factor_check_residual"), factored[-1] if factored else (None,) * 3)),
    }
    if spectrum:
        record["lowest_eigenvalue"] = _lowest(matrices[-1])
    np.save(str(out) + ".npy", answer)
    Path(out).write_text(json.dumps(record))


def _run_cuda(fixture, tapered, cycles, out):
    """The same on the device: a first solve of one cycle compiles the kernels, then the timed one starts with empty caches."""
    import threading

    import cupy as cp

    from electrical.sheet_peec import sheet_cuda, sheet_peec

    if not tapered:
        whole = lambda rows, columns: np.ones(np.broadcast(rows, columns).shape)  # noqa: E731
        sheet_peec._near_taper = sheet_cuda._near_taper = whole
    _answer(fixture, 1, "cuda")
    sheet_cuda.clear_cuda_sheet_caches()
    cp.get_default_memory_pool().free_all_blocks()
    solves, solve_cases = [], sheet_cuda.solve_sheet_cases_cuda

    def timed(*arguments, **options):
        began = time.perf_counter()
        solved = solve_cases(*arguments, **options)
        solves.append((solved, time.perf_counter() - began))
        return solved

    sheet_cuda.solve_sheet_cases_cuda = timed
    device, done = cp.cuda.Device(0), threading.Event()
    before = device.mem_info[0]
    lowest_free = [before]

    def watch():
        while not done.wait(0.01):
            lowest_free[0] = min(lowest_free[0], device.mem_info[0])

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        answer, tolerance = _answer(fixture, cycles, "cuda")
    finally:
        done.set()
        watcher.join()
    pairs = [pair for solved, _seconds in solves for pair in solved]
    np.save(str(out) + ".npy", answer)
    Path(out).write_text(json.dumps({
        "tapered": tapered, "tolerance": tolerance, "iterations": [int(s.iterations) for s, _ in pairs],
        "residual": max(float(s.residual) for s, _ in pairs), "converged": all(bool(s.converged) for s, _ in pairs),
        "solve_s": sum(seconds for _solved, seconds in solves), "prepare_s": pairs[0][1].prepare_ms / 1000.0,
        "peak_device_mb": round((before - lowest_free[0]) / 2**20, 1),
        "peak_cupy_pool_mb": round(max(m.memory_pool_peak_bytes for _, m in pairs) / 2**20, 1),
        "preconditioner_factorization_backend": pairs[0][1].preconditioner_factorization_backend,
    }))


def _lowest(near):
    """The smallest eigenvalue of the near inductance scaled to a unit diagonal (a branch's own term is 1)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh

    own = sp.diags(1.0 / np.sqrt(near.diagonal().imag))
    scaled = own @ near.imag @ own
    scaled = ((scaled + scaled.T) / 2).tocsc()
    # Shift-inverted twice from below the spectrum: from its Gershgorin bound for an estimate, then from just below
    # that.  Without the shift Lanczos does not separate the smallest ones, which lie close together.
    shift = -float(abs(scaled).sum(axis=0).max())
    for margin, tolerance in ((0.05, 1e-3), (0.0, 1e-6)):
        lowest = float(eigsh(scaled, k=1, sigma=shift, which="LM", return_eigenvectors=False, tol=tolerance)[0])
        shift = lowest - margin
    return lowest


def _child(name, fixture, tapered, cycles, limit, folder, tag, spectrum=False, backend="cpu"):
    out = Path(folder) / f"{abs(hash((name, tapered, tag, spectrum)))}.json"
    command = [sys.executable, __file__, "--child", json.dumps([fixture, tapered, cycles, spectrum]), "--backend", backend,
               "--out", str(out)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return {"tapered": tapered, "converged": False, "stopped_after_s": limit}, None
    if done.returncode:
        return {"tapered": tapered, "converged": False, "failed": done.stderr.strip().splitlines()[-1][:200]}, None
    return json.loads(out.read_text()), np.load(str(out) + ".npy")


def _median(runs):
    ends = [r for r, _ in runs if "solve_s" in r]
    if not ends:
        return runs[0][0]
    walls = [r["solve_s"] for r in ends]
    memory = _memory(ends[0])
    return dict(ends[0], solve_s=round(statistics.median(walls), 3), solve_s_runs=[round(w, 3) for w in walls],
                **{memory: statistics.median(r[memory] for r in ends)})


def _memory(record):
    """What the memory criterion is judged on: the process's peak on the host, the device's for a solve on it."""
    return "peak_device_mb" if "peak_device_mb" in record else "peak_rss_mb"


def _difference(runs, reference):
    a, b = runs[0][1], reference[0][1]
    return None if a is None or b is None else float(np.abs(a - b).max() / np.abs(b).max())


def compare(name, repeats, fixture, cycles, limit, folder, backend="cpu"):
    runs = {False: [], True: []}
    for turn in range(repeats):
        for tapered in (False, True) if turn % 2 == 0 else (True, False):
            runs[tapered].append(_child(name, fixture, tapered, cycles, limit, folder, turn, backend=backend))
    before, after = _median(runs[False]), _median(runs[True])
    allowed = WALL_RATIO_LOW if name.startswith("plane") and "800 kHz" in name else WALL_RATIO
    row = {"case": name, "before": before, "after": after, "restart_cycles_allowed": cycles, "wall_ratio_allowed": allowed}
    both = before["converged"] and after["converged"]
    if both:
        row["difference"] = _difference(runs[True], runs[False])
        row["wall_ratio"] = after["solve_s"] / before["solve_s"]
        row["memory_ratio"] = after[_memory(after)] / max(before[_memory(before)], 1.0)
    row["passes"] = bool(after["converged"] and (not both or (
        row["difference"] <= SOLUTION_TOLERANCE and row["wall_ratio"] <= allowed and row["memory_ratio"] <= MEMORY_RATIO)))
    print(f"{name:42s} {before.get('iterations')} {before.get('solve_s')} s -> {after.get('iterations')} {after.get('solve_s')} s "
          f"ratio {row.get('wall_ratio')} diff {row.get('difference')} mem {row.get('memory_ratio')} {'pass' if row['passes'] else 'FAIL'}", flush=True)
    return row


def spectrum(name, limit, folder):
    """The smallest eigenvalue of the near reactance before and after, on one restart cycle's solve."""
    lowest = [_child(name, CASES[name][1], tapered, 1, limit, folder, "spectrum", True)[0].get("lowest_eigenvalue")
              for tapered in (False, True)]
    print(name, lowest, flush=True)
    return {"case": name, "whole": lowest[0], "tapered": lowest[1]}


def _device_steps(row):
    """A device row with iterations for the cycles its single-excitation path counts.

    CuPy's GMRES does not stop within a cycle, and the cycles grow 10, 20, 40, 80, 120, 120, ...: 3 are 70 iterations, 4 are 150.
    The lockstep path of several excitations stops where it converges and counts iterations itself.
    """
    for side in (row["before"], row["after"], *(row.get("first_measurement", {}).get(k, {}) for k in ("before", "after"))):
        if "iterations" in side and "lockstep" not in side["preconditioner_factorization_backend"]:
            side["restart_cycles"] = side["iterations"]
            side["iterations"] = [sum(min(RESTART, 10 * 2**k) for k in range(cycles)) for cycles in side["restart_cycles"]]
    return row


def _by_device(files, seconds, accepted):
    """The part files of ``--backend cuda`` and their repeats, a record for each device they were run on."""
    parts, repeats = ([json.loads(Path(p).read_text()) for p in sorted(names)] for names in (files, seconds))
    records = {}
    for device in dict.fromkeys(p["environment"]["device"] for p in parts):
        here = [p for p in parts if p["environment"]["device"] == device]
        rows = [_device_steps(row) for row in _merged(here, [p for p in repeats if p["environment"]["device"] == device])]
        failed = [r["case"] for r in rows if not r["passes"]]
        records[device] = {
            "measured_utc": max(p["measured_utc"] for p in here), "environment": here[0]["environment"], "cases": rows,
            "decision": {"adopted": all(c in accepted for c in failed), "failed_cases": failed,
                         "accepted_outside_the_criteria_by_the_owner": [c for c in failed if c in accepted],
                         "criteria": "the same, the memory being the device's in use at its peak"},
        }
    return records


def _merged(parts, repeats):
    """The rows of the part files, those measured again (``repeats``) by that, with the first kept beside it."""
    rows = [row for part in parts for row in part["cases"]]
    again = {row["case"]: row for part in repeats for row in part["cases"]}
    return [dict(again[r["case"]], first_measurement=r) if r["case"] in again else r for r in rows]


def _superseded(record):
    """The two fitted rules measured before the taper, a line a case."""
    def lines(cases):
        return [{"case": r["case"], "iterations_before": r["before"].get("iterations"), "iterations": r["after"].get("iterations"),
                 "wall_ratio": r.get("wall_ratio"), "passes": r["passes"]} for r in cases]

    every = record["scaled_at_every_frequency"]
    return {
        "scaled_by_0.6_at_every_frequency": {"commit": every["commit"], "adopted": False, "cases": lines(every["cases"])},
        "scaled_by_0.6_above_a_reactance_of_twice_the_resistance": {
            "commit": record["environment"]["commit"], "adopted": False, "criteria": record["decision"]["criteria"],
            "cases": lines(record["cases"])},
        "iterations_over_the_scale": [{"case": r["case"], "scales": [
            {k: q.get(k) for k in ("scale", "iterations", "lowest_eigenvalue")} for q in r["scales"]]} for r in record["scan"]],
    }


def _environment(backend="cpu"):
    import scipy

    from dc_native_benchmark import _cpu_model
    from electrical.sheet_peec.near_factor import resolve_near_factor_threads, resolve_near_factorization
    from electrical.threads import thread_budget

    factorization = resolve_near_factorization("auto")
    library = None
    if factorization == "mkl_pardiso":
        from electrical.sheet_peec.mkl_pardiso import mkl_version_string

        library = mkl_version_string().split(" (")[0]
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    if backend == "cuda":
        from electrical.sheet_peec.sheet_cuda import resolve_cuda_near_factorization
        from sheet_cuda_hot_loop_benchmark import environment

        return {**environment("cuda"), "cpu": _cpu_model(), "commit": commit, "near_factorization": resolve_cuda_near_factorization("auto")}
    return {"cpu": _cpu_model(), "cpu_count": os.cpu_count(), "device": "CPU", "platform": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "commit": commit,
            "near_factorization": factorization, "near_factorization_library": library,
            "thread_budget": thread_budget(), "near_factor_threads": resolve_near_factor_threads(None, factorization), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("small", "large", "block", "spectrum", "problem"))
    parser.add_argument("--case", action="append", help="only the cases whose name contains this")
    parser.add_argument("--problem", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--frequency", type=float, action="append", help="of --problem")
    parser.add_argument("--jobs", type=int, default=2, help="cases solved side by side, one core each")
    parser.add_argument("--time-limit", type=float, default=60.0, help="seconds one solve may take")
    parser.add_argument("--merge", nargs="+")
    parser.add_argument("--remeasure", nargs="+", help="part files: repeat their cases whose wall ratio is above CLOSE")
    parser.add_argument("--second", help="with --merge: the file --remeasure wrote")
    parser.add_argument("--onemkl", help="with --merge: the merged record of the same cases with oneMKL PARDISO")
    parser.add_argument("--skip", action="append", default=[], help="not the cases whose name contains this")
    parser.add_argument("--accept", action="append", default=[], help="with --merge: a case outside the criteria the owner of the repository accepted")
    parser.add_argument("--superseded", help="with --merge: the record of the fitted rules this one replaced")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu", help="cuda: solve on the device, one case at a time")
    parser.add_argument("--cuda", nargs="+", help="with --merge: the part files of --backend cuda")
    parser.add_argument("--cuda-second", nargs="+", default=[], help="with --cuda: the files --backend cuda --remeasure wrote")
    parser.add_argument("--accept-cuda", action="append", default=[], help="with --cuda: as --accept, for the devices")
    parser.add_argument("--cuda-memory", help="with --cuda: the device memory of a lockstep solve against its iterations, whole and tapered")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.child:
        fixture, tapered, cycles, lowest = json.loads(args.child)
        if args.backend == "cuda":
            _run_cuda(fixture, tapered, cycles, args.out)
        else:
            _run(fixture, tapered, cycles, lowest, args.out)
        return
    jobs_at_once = 1 if args.backend == "cuda" else args.jobs
    if args.merge:
        parts = [json.loads(Path(p).read_text()) for p in sorted(args.merge)]
        rows = _merged(parts, [json.loads(Path(args.second).read_text())] if args.second else [])
        report = {
            "benchmark": "sheet PEEC near preconditioner: couplings to the next cells whole (before) against tapered",
            "measured_utc": max(p["measured_utc"] for p in parts), "environment": parts[0]["environment"],
            "settings": parts[0]["settings"], "cases": rows, "smallest_eigenvalue": [row for part in parts for row in part["spectrum"]],
            "superseded": _superseded(json.loads(Path(args.superseded).read_text())) if args.superseded else None,
            "decision": {"adopted": bool(rows) and all(r["passes"] or r["case"] in args.accept for r in rows), "criteria": CRITERIA,
                         "accepted_outside_the_criteria_by_the_owner": args.accept,
                         "measurement": (f"two cases at a time; those with a wall ratio above {CLOSE:g} again alone, {REPEATS} runs a "
                                         "side, and judged by that (first_measurement keeps the other)") if args.second else "one pass",
                         "failed_cases": [r["case"] for r in rows if not r["passes"]],
                         "not_measured": "CUDA (no device on this host)"},
        }
        if args.onemkl:
            other = json.loads(Path(args.onemkl).read_text())
            report["onemkl_pardiso"] = {k: other[k] for k in ("measured_utc", "environment", "cases", "decision")}
        if args.cuda:
            report["cuda"] = _by_device(args.cuda, args.cuda_second, args.accept_cuda)
            if args.cuda_memory:
                report["cuda_lockstep_memory"] = json.loads(Path(args.cuda_memory).read_text())
            report["decision"]["not_measured"] = "block on CUDA (the device path has no block preconditioner)"
    else:
        chosen = {n: c for n, c in CASES.items() if (not args.case or any(k in n for k in args.case))
                  and not any(k in n for k in args.skip)}
        rows, lowest = [], []
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(jobs_at_once) as pool:
            if args.remeasure:
                close = [r["case"] for p in args.remeasure for r in json.loads(Path(p).read_text())["cases"]
                         if r.get("wall_ratio", 0.0) > CLOSE]
                rows = [compare(n, REPEATS, CASES[n][1], CYCLES, args.time_limit, folder, args.backend) for n in close]
            elif args.part == "spectrum":
                small = [r for r in chosen if r in SPECTRUM]
                lowest = list(pool.map(lambda n: spectrum(n, args.time_limit, folder), small))
            elif args.part == "problem":
                jobs = [(f"{p.split('=', 1)[0]}, {f / 1e6:g} MHz", ("file", p.split("=", 1)[1], f)) for p in args.problem for f in args.frequency]
                rows = list(pool.map(lambda j: compare(j[0], 1, j[1], CYCLES, args.time_limit, folder, args.backend), jobs))
            else:
                cycles = 200 if args.part == "large" else CYCLES
                rows = list(pool.map(lambda n: compare(n, 1, chosen[n][1], cycles, args.time_limit, folder, args.backend),
                                     [n for n, c in chosen.items() if c[0] == args.part]))
        report = {"measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "environment": _environment(args.backend),
                  "settings": {"restart": RESTART, "solution_tolerance": SOLUTION_TOLERANCE},
                  "cases": rows, "spectrum": lowest}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
