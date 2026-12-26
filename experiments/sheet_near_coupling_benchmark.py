"""The near preconditioner with its couplings between cells whole against scaled: iterations, time, memory, answer.

``sheet_peec.NEAR_COUPLING_SCALE`` is the share of its coupling to the next cells a branch keeps in the near
preconditioner where a cell's reactance is above ``NEAR_COUPLING_REACTANCE`` times its resistance.  Each case below is
solved with the couplings whole (before) and by the solver's own rule, one process a run, the two taking turns; the part
``scan`` solves a few cases over the scale instead, whatever their reactance.  The operator does not depend on the
scale, so the answers have to agree.

``CRITERIA`` was written before the first comparison and has not been changed.  That comparison scaled the couplings at
every frequency and failed one case; its rows are kept (``--unconditional``).  The scale and the reactance ratio were
chosen on the cases marked ``chosen_on``; the others were added with the rule and had not been solved with it.

    P=.venv/bin/python; S=experiments/sheet_near_coupling_benchmark.py
    $P $S --part small --out benchmark-results/near_coupling_small.json     # likewise --part large, --part scan
    $P $S --merge benchmark-results/near_coupling_*.json --unconditional benchmark-results/unconditional_*.json \
        --out docs/SHEET_NEAR_COUPLING_RESULTS.json

Two at a time and three runs a side, solves of one and the same matrix differed by up to 1.27x in time.  ``--remeasure``
therefore repeats every case whose wall ratio came out above ``CLOSE``, passed or not, alone and ``REPEATS`` runs a side;
the merged record judges those cases by the second measurement and keeps the first.

    $P $S --remeasure benchmark-results/near_coupling_*.json --out benchmark-results/remeasured.json    # then --merge ... --second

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

BEFORE = 1.0
SCAN = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.0)
SOLUTION_TOLERANCE, WALL_RATIO, MEMORY_RATIO = 1e-6, 1.10, 1.05
CRITERIA = (
    "the scaled couplings are adopted when in every case they converge; where the whole ones converge too the answers agree "
    f"to {SOLUTION_TOLERANCE:g} of the largest entry, the median wall time of the solve is at most {WALL_RATIO:g}x and the "
    f"peak RSS at most {MEMORY_RATIO:g}x theirs"
)
# name: (part, chosen_on, repeats, fixture arguments).  max_iterations counts restart cycles of 120.
CASES = {
    "plane 0.5 mm, 800 kHz": ("small", True, 3, ("plane", 0.5, 8e5, "near")),
    "plane 0.25 mm, 800 kHz": ("small", True, 3, ("plane", 0.25, 8e5, "near")),
    "plane 0.2 mm, 800 kHz": ("small", True, 3, ("plane", 0.2, 8e5, "near")),
    "plane 0.25 mm, 30 MHz": ("small", True, 3, ("plane", 0.25, 3e7, "near")),
    "plane 0.25 mm, 800 kHz, block": ("small", True, 3, ("plane", 0.25, 8e5, "block")),
    "hot loop 0.4 mm, 1 MHz": ("small", True, 3, ("hot", "0p4mm", 1e6)),
    "hot loop 0.2 mm, 1 MHz": ("small", True, 3, ("hot", "0p2mm", 1e6)),
    "strip pair 0.2 mm, one filament, 30 MHz": ("small", True, 3, ("strip", 0.2, 3e7, {"maximum_filaments": 1, "edge_strands": False})),
    "strip pair 0.4 mm, filaments, 30 MHz": ("small", True, 3, ("strip", 0.4, 3e7, {"maximum_filaments": 64, "edge_strands": False})),
    "strip pair 0.4 mm, edge strands, 30 MHz": ("small", True, 3, ("strip", 0.4, 3e7, {"maximum_filaments": 64})),
    "strip line, graded grid (pFFT), 1 MHz": ("small", True, 3, ("graded", 1e6)),
    "strip line, graded grid (pFFT), 30 MHz": ("small", True, 3, ("graded", 3e7)),
    "boost stage, 3 ports, 1 MHz": ("small", True, 3, ("boost", 1e6)),
    "boost stage, 3 ports, 30 MHz": ("small", True, 1, ("boost", 3e7)),
    "boost stage, 3 ports, 100 MHz": ("small", True, 1, ("boost", 1e8)),
    "boost stage, 3 ports, 10 MHz": ("small", False, 3, ("boost", 1e7)),
    "strip pair 0.2 mm, edge strands, 1 MHz": ("small", False, 3, ("strip", 0.2, 1e6, {"maximum_filaments": 64})),
    "strip pair 0.2 mm, edge strands, 10 MHz": ("small", False, 3, ("strip", 0.2, 1e7, {"maximum_filaments": 64})),
    "plane 0.15 mm, 5 MHz": ("large", False, 3, ("plane", 0.15, 5e6, "near")),
    "plane 0.1 mm, 8 MHz": ("large", False, 1, ("plane", 0.1, 8e6, "near")),
    "hot loop 0.1 mm, 1 MHz": ("large", False, 1, ("hot", "0p1mm", 1e6)),
    "hot loop 0.4 mm, 30 MHz": ("large", True, 1, ("hot", "0p4mm", 3e7)),
    "hot loop 0.2 mm, 30 MHz": ("large", True, 1, ("hot", "0p2mm", 3e7)),
    "hot loop 0.1 mm, 30 MHz": ("large", True, 1, ("hot", "0p1mm", 3e7)),
    "strip pair 0.2 mm, filaments, 30 MHz": ("large", True, 1, ("strip", 0.2, 3e7, {"maximum_filaments": 64, "edge_strands": False})),
    "plane 0.1 mm, 800 kHz": ("large", True, 3, ("plane", 0.1, 8e5, "near")),
}
SCANNED = ("plane 0.5 mm, 800 kHz", "hot loop 0.4 mm, 1 MHz", "strip pair 0.2 mm, one filament, 30 MHz",
           "strip pair 0.4 mm, filaments, 30 MHz")
CYCLES = 10                      # of 120 iterations; the large cases may take what they need
RESTART = 120
CLOSE, REPEATS = 0.9, 5


def _answer(fixture, cycles):
    """The case's answer (node voltages or port impedances) and the relative tolerance it was asked to."""
    from electrical.sheet_peec import solve_port_impedance_problem
    from electrical.sheet_peec.current_field_contract import solve_current_field_problem
    from electrical.sheet_peec.sheet_peec import solve_sheet_case

    kind, *rest = fixture
    asked = {"maximum_iterations": cycles, "restart": RESTART}

    def field(value, settings):
        voltage = solve_current_field_problem(value, {**settings, **asked, "relative_tolerance": 1e-9}).voltage_phasor
        return np.array([voltage[key] for key in sorted(voltage)]), 1e-9

    def ports(value, frequency, count):
        at = np.linspace(0, len(value["ports"]) - 1, count).round().astype(int)
        value = dict(value, frequencies_hz=[frequency], ports=[value["ports"][k] for k in at])
        result = solve_port_impedance_problem(value, {**asked, "maximum_filaments": 1, "relative_tolerance": 1e-6})
        return result.impedances[0].z_ohm.ravel(), 1e-6

    def case(mesh, operator, terminals, frequency, preconditioner):
        solution = solve_sheet_case(mesh, operator, terminals, frequency_hz=frequency, preconditioner=preconditioner,
                                    tolerance=1e-9, restart=RESTART, max_iterations=cycles)
        return solution.node_voltage, 1e-9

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
        return field(dict(value, frequency_hz=rest[1]), value["solver_settings"])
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


def _run(fixture, scale, cycles, spectrum, out):
    """One solve in this process: the AC solves' iterations, residual and time, the process's peak memory.

    ``scale``: the couplings' whatever the reactance; ``None``: the solver's own rule.
    """
    from electrical.sheet_peec import near_factor, sheet_peec

    if scale is not None:
        sheet_peec._near_coupling_scale = lambda *arguments: float(scale)
    solves, entries, matrices, scales = [], [], [], []
    rule = sheet_peec._near_coupling_scale

    def ruled(*arguments):
        scales.append(rule(*arguments))
        return scales[-1]

    sheet_peec._near_coupling_scale = ruled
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

    class Factor(near_factor.MumpsQuasiDefiniteNear):
        def __init__(self, *arguments, **options):
            super().__init__(*arguments, **options)
            factored.append(self.factor_entries)

    factored: list[int] = []
    sheet_peec._solve_ac, sheet_peec._near_impedance = timed, kept
    sheet_peec.MumpsQuasiDefiniteNear = Factor
    answer, tolerance = _answer(fixture, cycles)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    record = {
        "scale": scales[-1], "branches": int(matrices[-1].shape[0]), "tolerance": tolerance,
        "iterations": [s[0] for s in solves], "residual": max(s[1] for s in solves), "converged": all(s[2] for s in solves),
        "solve_s": sum(s[3] for s in solves), "peak_rss_mb": round(peak, 1), "near_entries": entries[-1],
        "factor_entries": factored[-1] if factored else None,
    }
    if spectrum:
        record["lowest_eigenvalue"] = _lowest(matrices[-1])
    np.save(str(out) + ".npy", answer)
    Path(out).write_text(json.dumps(record))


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


def _child(name, fixture, scale, cycles, limit, folder, tag, spectrum=False):
    out = Path(folder) / f"{abs(hash((name, scale, tag)))}.json"
    command = [sys.executable, __file__, "--child", json.dumps([fixture, scale, cycles, spectrum]), "--out", str(out)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return {"scale": scale, "converged": False, "stopped_after_s": limit}, None
    if done.returncode:
        return {"scale": scale, "converged": False, "failed": done.stderr.strip().splitlines()[-1][:200]}, None
    return json.loads(out.read_text()), np.load(str(out) + ".npy")


def _median(runs):
    ends = [r for r, _ in runs if "solve_s" in r]
    if not ends:
        return runs[0][0]
    walls = [r["solve_s"] for r in ends]
    return dict(ends[0], solve_s=round(statistics.median(walls), 3), solve_s_runs=[round(w, 3) for w in walls],
                peak_rss_mb=statistics.median(r["peak_rss_mb"] for r in ends))


def _difference(runs, reference):
    a, b = runs[0][1], reference[0][1]
    return None if a is None or b is None else float(np.abs(a - b).max() / np.abs(b).max())


def compare(name, chosen_on, repeats, fixture, cycles, limit, folder):
    runs = {BEFORE: [], None: []}
    for turn in range(repeats):
        for scale in (BEFORE, None) if turn % 2 == 0 else (None, BEFORE):
            runs[scale].append(_child(name, fixture, scale, cycles, limit, folder, turn))
    before, after = _median(runs[BEFORE]), _median(runs[None])
    row = {"case": name, "chosen_on": chosen_on, "before": before, "after": after, "restart_cycles_allowed": cycles}
    both = before["converged"] and after["converged"]
    if both:
        row["difference"] = _difference(runs[None], runs[BEFORE])
        row["wall_ratio"] = after["solve_s"] / before["solve_s"]
        row["memory_ratio"] = after["peak_rss_mb"] / before["peak_rss_mb"]
    row["passes"] = bool(after["converged"] and (not both or (
        row["difference"] <= SOLUTION_TOLERANCE and row["wall_ratio"] <= WALL_RATIO and row["memory_ratio"] <= MEMORY_RATIO)))
    print(f"{name:42s} {before.get('iterations')} {before.get('solve_s')} s -> {after.get('iterations')} {after.get('solve_s')} s "
          f"diff {row.get('difference')} mem {row.get('memory_ratio')} {'pass' if row['passes'] else 'FAIL'}", flush=True)
    return row


def scan(name, fixture, limit, folder):
    runs = {scale: [_child(name, fixture, scale, CYCLES, limit, folder, "scan", True)] for scale in SCAN}
    rows = [dict(_median(runs[scale]), difference=_difference(runs[scale], runs[0.6])) for scale in SCAN]
    print(name, [(r["scale"], r.get("iterations"), r.get("lowest_eigenvalue")) for r in rows], flush=True)
    return {"case": name, "scales": rows}


def _environment():
    import scipy

    from dc_native_benchmark import _cpu_model
    from electrical.sheet_peec.near_factor import resolve_near_factorization

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"cpu": _cpu_model(), "cpu_count": os.cpu_count(), "device": "CPU", "platform": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "commit": commit,
            "near_factorization": resolve_near_factorization("auto"), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("small", "large", "scan", "problem"))
    parser.add_argument("--case", action="append", help="only the cases whose name contains this")
    parser.add_argument("--problem", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--held-out", action="store_true", help="--problem was not solved with the scale before")
    parser.add_argument("--frequency", type=float, action="append", help="of --problem")
    parser.add_argument("--jobs", type=int, default=4, help="cases solved side by side, one core each")
    parser.add_argument("--time-limit", type=float, default=60.0, help="seconds one solve may take")
    parser.add_argument("--merge", nargs="+")
    parser.add_argument("--remeasure", nargs="+", help="part files: repeat their cases whose wall ratio is above CLOSE")
    parser.add_argument("--second", help="with --merge: the file --remeasure wrote")
    parser.add_argument("--unconditional", nargs="+", default=[], help="with --merge: the runs that scaled at every frequency")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.child:
        _run(*json.loads(args.child), args.out)
        return
    if args.merge:
        parts = [json.loads(Path(p).read_text()) for p in sorted(args.merge)]
        rows = [row for part in parts for row in part["cases"]]
        first = [json.loads(Path(p).read_text()) for p in sorted(args.unconditional)]
        second = {row["case"]: row for row in json.loads(Path(args.second).read_text())["cases"]} if args.second else {}
        rows = [dict(second[r["case"]], first_measurement=r) if r["case"] in second else r for r in rows]
        report = {
            "benchmark": "sheet PEEC near preconditioner: couplings between cells whole (before) against scaled",
            "measured_utc": max(p["measured_utc"] for p in parts), "environment": parts[0]["environment"],
            "settings": parts[0]["settings"], "cases": rows, "scan": [row for part in parts for row in part["scan"]],
            "scaled_at_every_frequency": {
                "adopted": False, "commit": first[0]["environment"]["commit"] if first else None,
                "failed_cases": [r["case"] for part in first for r in part["cases"] if not r["passes"]],
                "cases": [row for part in first for row in part["cases"]]},
            "decision": {"adopted": bool(rows) and all(r["passes"] for r in rows), "criteria": CRITERIA,
                         "measurement": (f"two cases at a time; those with a wall ratio above {CLOSE:g} again alone, {REPEATS} runs a "
                                         "side, and judged by that (first_measurement keeps the other)") if second else "one pass",
                         "failed_cases": [r["case"] for r in rows if not r["passes"]],
                         "not_measured": "CUDA (no device on this host), oneMKL PARDISO (not installed here)"},
        }
    else:
        chosen = {n: c for n, c in CASES.items() if not args.case or any(k in n for k in args.case)}
        rows, scans = [], []
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(args.jobs) as pool:
            if args.remeasure:
                close = [r["case"] for p in sorted(args.remeasure) for r in json.loads(Path(p).read_text())["cases"]
                         if r.get("wall_ratio", 0.0) > CLOSE and r["case"] in CASES]
                rows = [compare(n, CASES[n][1], REPEATS, CASES[n][3], CYCLES, args.time_limit, folder) for n in close]
            elif args.part == "scan":
                scans = list(pool.map(lambda n: scan(n, CASES[n][3], args.time_limit, folder), [n for n in SCANNED if n in chosen]))
            elif args.part == "problem":
                jobs = [(f"{p.split('=', 1)[0]}, {f / 1e6:g} MHz", ("file", p.split("=", 1)[1], f)) for p in args.problem for f in args.frequency]
                rows = list(pool.map(lambda j: compare(j[0], not args.held_out, 1, j[1], CYCLES, args.time_limit, folder), jobs))
            else:
                cycles = CYCLES if args.part == "small" else 200
                rows = list(pool.map(lambda n: compare(n, *chosen[n][1:], cycles, args.time_limit, folder),
                                     [n for n, c in chosen.items() if c[0] == args.part]))
        report = {"measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "environment": _environment(),
                  "settings": {"restart": RESTART, "threads_per_solve": 1, "solution_tolerance": SOLUTION_TOLERANCE},
                  "cases": rows, "scan": scans}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
