"""The capacitance matrix of sheet copper: against closed forms and a 2D field solve, its cost on a board, and how far lumping carries.

- ``microstrip``: a strip pair on a slab is a microstrip and its mirror image; Hammerstad and Jensen (1980).
- ``thick``: strips with side walls in one medium, against a 2D boundary-element solve (walls included).
- ``board``: the four-layer boost stage of ``port_impedance_scale_benchmark.py``: time, iterations, storage and the
  matrix against a finer charge grid, beside one frequency of the same board's impedance solve.
- ``lumped``: a 40 mm strip pair in ``BoardNetwork``, the capacitance hung on the reference pads or divided between
  the pads, against the transmission line of the same R, L and C: what lumping costs, by frequency.
- ``divided``: a power stage over its plane against the same mesh solved with the charge an unknown of the AC
  equations (dense): the capacitance on the reference pads, divided by the potentials of a direct current, and by those
  of the impedance solve.
- ``solver``: the board's capacitance divided between the pads by the block solve and by the candidate not adopted (every
  distribution on its own, read from the tag ``EACH_ALONE``): time, steps, residual, peak memory and the matrices' difference.

Each part is a run of its own (``--part``), and ``--merge`` puts them together with the decision:

    for part in accuracy board reference lumped divided impedance solver; do
        .venv/bin/python experiments/sheet_capacitance_acceptance.py --part $part --out benchmark-results/sheet_capacitance_$part.json
    done
    .venv/bin/python experiments/sheet_capacitance_acceptance.py --merge benchmark-results/sheet_capacitance_*.json \\
        --out docs/SHEET_CAPACITANCE_RESULTS.json

``board``, ``impedance`` and ``solver`` are timed and need the machine to themselves.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import platform
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from electrical.port_network import BoardNetwork, CurrentSource, DielectricCapacitance, Part, SeriesRLC, Tie, VoltageSource  # noqa: E402
from electrical.sheet_peec import (  # noqa: E402
    BoardDielectric, PortImpedanceProblem, SheetInductanceOperator, SheetLayer, SheetMesh, SheetStackup, capacitance_matrix,
    solve_port_capacitance_problem, solve_port_impedance_problem,
)
from electrical.sheet_peec import port_capacitance_contract  # noqa: E402
from electrical.sheet_peec.sheet_capacitance import VACUUM_PERMITTIVITY, conductor_labels  # noqa: E402
from electrical.threads import thread_budget_scope  # noqa: E402

PITCH = 0.2e-3
EPS = 4.3
BOARD_HZ = 30e6
ACCURACY, COST = 0.05, 0.10          # the criteria: relative error of the extrapolated matrix, share of an impedance solve
EACH_ALONE = "work/sheet-capacitance-rebased"       # the experiment's last capacitance_matrix with a solve per distribution
VARIANTS = {"cell": {}, "extrapolated": {"extrapolate": True}}


def _per_metre(mesh_of, dielectric_of, **options) -> float:
    """The capacitance per length between two conductors: the difference of two lengths, without the ends."""
    values, lengths = [], (16e-3, 24e-3)
    for length in lengths:
        mesh = mesh_of(round(length / PITCH))
        values.append(capacitance_matrix(mesh, dielectric_of(mesh), **options).isolated().between("conductor0", "conductor1"))
    return (values[1] - values[0]) / (lengths[1] - lengths[0])


def _strip_pair(width: float, gap: float, copper: float):
    stackup = SheetStackup((SheetLayer("F.Cu", gap + copper, copper), SheetLayer("B.Cu", 0.0, copper)))
    rows = round(width / PITCH)
    return lambda n: SheetMesh((rows, n), PITCH, stackup, np.ones((2, rows, n), dtype=bool))


def _coplanar_pair(width: float, gap: float, copper: float):
    stackup = SheetStackup((SheetLayer("F.Cu", 0.0, copper),))
    w, g = round(width / PITCH), round(gap / PITCH)

    def mesh(n: int) -> SheetMesh:
        occupancy = np.zeros((1, 2 * w + g, n), dtype=bool)
        occupancy[0, :w] = occupancy[0, w + g :] = True
        return SheetMesh(occupancy.shape[1:], PITCH, stackup, occupancy)

    return mesh


def hammerstad_jensen(width: float, height: float, eps: float) -> float:
    """A strip without thickness over a ground, F/m."""
    u = width / height
    f = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    zeta = 1.0 / (VACUUM_PERMITTIVITY * 299_792_458.0)
    impedance = zeta / (2.0 * math.pi) * math.log(f / u + math.sqrt(1.0 + 4.0 / u**2))
    a = 1.0 + math.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432)) / 49.0 + math.log(1.0 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((eps - 0.9) / (eps + 3.0)) ** 0.053
    return ((eps + 1.0) / 2.0 + (eps - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)) / (299_792_458.0 * impedance)


def boundary_elements(rectangles, panels: int = 120) -> float:
    """The capacitance per length between two rectangular conductors in vacuum, F/m: 2D, constant panels, walls included."""
    def graded(a, b, n):
        return a + (b - a) * (np.sin(np.linspace(-math.pi / 2, math.pi / 2, n + 1)) + 1.0) / 2.0

    start, end, owner = [], [], []
    for k, (x0, x1, z0, z1) in enumerate(rectangles):
        x, z = graded(x0, x1, panels), graded(z0, z1, max(16, panels // 3))
        for edge in (np.stack([x, np.full_like(x, z0)], 1), np.stack([x, np.full_like(x, z1)], 1),
                     np.stack([np.full_like(z, x0), z], 1), np.stack([np.full_like(z, x1), z], 1)):
            start.append(edge[:-1])
            end.append(edge[1:])
            owner += [k] * (len(edge) - 1)
    a, b, owner = np.concatenate(start), np.concatenate(end), np.array(owner)
    length = np.linalg.norm(b - a, axis=1)
    along = (b - a) / length[:, None]
    offset = 0.5 * (a + b)[:, None] - 0.5 * (a + b)[None]
    u = np.einsum("ijk,jk->ij", offset, along)
    v = np.abs(np.einsum("ijk,jk->ij", offset, np.stack([-along[:, 1], along[:, 0]], 1)))

    def primitive(s):
        return 0.5 * s * np.log(s * s + v * v + 1e-300) - s + v * np.arctan2(s, v)

    n = len(length)
    system = np.zeros((n + 2, n + 2))
    system[:n, :n] = -(primitive(u + length / 2) - primitive(u - length / 2)) / length / (2.0 * math.pi * VACUUM_PERMITTIVITY)
    system[np.arange(n), n + owner] = -1.0
    system[n + owner, np.arange(n)] = 1.0
    drive = np.zeros(n + 2)
    drive[n:] = 1.0, -1.0
    potential = np.linalg.solve(system, drive)[n:]
    return 1.0 / (potential[0] - potential[1])


def microstrip() -> list[dict]:
    rows = []
    for width, gap in ((4.8e-3, 1.51e-3), (1.2e-3, 1.51e-3), (4.8e-3, 0.2e-3)):
        reference = 0.5 * hammerstad_jensen(width, gap / 2.0, EPS)
        mesh, slab = _strip_pair(width, gap, 1e-7), lambda m: BoardDielectric.between_outer_copper(m.stackup, EPS)
        rows.append({"width_mm": width * 1e3, "gap_mm": gap * 1e3, "reference_pf_per_m": reference * 1e12,
                     **{name: _per_metre(mesh, slab, **o) / reference - 1.0 for name, o in VARIANTS.items()}})
    return rows


def thick() -> list[dict]:
    rows = []
    for kind, width, gap, copper in (("coplanar", 1e-3, 0.2e-3, 71e-6), ("coplanar", 1e-3, 0.2e-3, 35e-6),
                                     ("stacked", 1e-3, 0.2e-3, 71e-6), ("stacked", 4.8e-3, 0.2e-3, 35e-6)):
        if kind == "coplanar":
            rectangles, mesh = [(0, width, 0, copper), (width + gap, 2 * width + gap, 0, copper)], _coplanar_pair(width, gap, copper)
        else:
            rectangles, mesh = [(0, width, 0, copper), (0, width, gap + copper, gap + 2 * copper)], _strip_pair(width, gap, copper)
        reference = boundary_elements(rectangles)
        rows.append({"kind": kind, "width_mm": width * 1e3, "gap_mm": gap * 1e3, "copper_um": copper * 1e6,
                     "reference_pf_per_m": reference * 1e12,
                     "reference_change_from_half_the_panels": boundary_elements(rectangles, 60) / reference - 1.0,
                     **{name: _per_metre(mesh, lambda m: BoardDielectric(), **o) / reference - 1.0 for name, o in VARIANTS.items()}})
    return rows


def _board_problem(barrels: bool = True) -> PortImpedanceProblem:
    """The boost stage; without ``barrels`` its vias only join their foils, for the capacitance."""
    from experiments.port_impedance_scale_benchmark import board as fixture

    board = fixture((BOARD_HZ,))
    if not barrels:
        board["vertical_connections"] = [{k: v for k, v in via.items() if k != "barrel"} for via in board["vertical_connections"]]
    return PortImpedanceProblem.from_mapping({**board, "dielectric": {"relative_permittivity": EPS, "loss_tangent": 0.02}})


def _board_run(threads: int, settings: dict, barrels: bool = True) -> dict:
    with thread_budget_scope(threads):
        results = [solve_port_capacitance_problem(_board_problem(barrels), settings) for _ in range(5)]
    result, runs = results[-1], [r.metrics["seconds"] for r in results]
    matrix = result.between_conductors()
    return {
        "seconds": float(np.median(runs)), "runs": runs,
        **{key: result.metrics[key] for key in ("iterations", "residual", "nodes", "charged_barrels")},
        "pieces_of_copper": len(result.conductors),
        "branches_pf": {f"{a}|{b}": matrix.between(a, b) * 1e12
                        for i, a in enumerate(matrix.names) for b in matrix.names[i + 1 :]},
    }


def board(threads: int) -> dict:
    return {"cell": _board_run(threads, {"capacitance_extrapolate": False}), "extrapolated": _board_run(threads, {}),
            "foils_alone": _board_run(threads, {}, barrels=False)}


def reference(threads: int) -> dict:
    """The board's matrix from charge cells of a half and a quarter of the mesh's: what ``board`` is compared with."""
    return _board_run(threads, {"capacitance_refinement": 2})


def impedance(threads: int) -> dict:
    """One frequency of the board's impedance with one current sheet per foil and the default edge strands, and its
    capacitance divided between the pads."""
    settings = {"maximum_filaments": 1, "relative_tolerance": 1e-6}
    with thread_budget_scope(threads):
        started = time.perf_counter()
        copper, memory = _peak(lambda: solve_port_impedance_problem(_board_problem(), settings, keep_solutions=True))
        seconds = time.perf_counter() - started
        print(f"impedance {seconds:.1f} s", memory, flush=True)
        divided = {}
        for name, options, barrels in (("cell", {"capacitance_extrapolate": False}, True), ("extrapolated", {}, True), ("foils_alone", {}, False)):
            results = [solve_port_capacitance_problem(_board_problem(barrels), options, impedance=copper) for _ in range(5)]
            result, runs = results[-1], [r.metrics["seconds"] for r in results]
            matrix = result.between_pads()
            divided[name] = {
                "seconds": float(np.median(runs)), "runs": runs,
                **{key: result.metrics[key] for key in ("iterations", "residual")},
                "distributions": len(result.pads.names), "branches": len(result.parts()),
                "smallest_eigenvalue_over_largest": float(np.divide(*np.linalg.eigvalsh(matrix.c_f)[[1, -1]])),
            }
            print(name, divided[name], flush=True)
    return {"seconds": seconds, **memory, "ports": len(copper.ports), "frequency_hz": BOARD_HZ, "settings": settings, "divided": divided}


def _capacitance_matrix_each_alone():
    shown = subprocess.run(["git", "show", f"{EACH_ALONE}:src/electrical/sheet_peec/sheet_capacitance.py"], cwd=ROOT,
                           capture_output=True, text=True)
    if shown.returncode:
        raise SystemExit(f"the solve per distribution is not in this clone; fetch the tag {EACH_ALONE}: {shown.stderr.strip()}")
    source = shown.stdout
    module = types.ModuleType("electrical.sheet_peec.sheet_capacitance_each_alone")
    module.__package__ = "electrical.sheet_peec"
    sys.modules[module.__name__] = module                             # its dataclasses look their module up
    exec(compile(source, module.__name__, "exec"), module.__dict__)
    return module.capacitance_matrix


def _memory(key: str) -> int:
    return next(int(line.split()[1]) * 1024 for line in Path("/proc/self/status").read_text().splitlines() if line.startswith(key))


def _peak(solve):
    """What ``solve`` returns, and the memory it added at its peak and kept, in MiB: right for a process's first solve
    alone, as a later one finds the pages of those before it."""
    Path("/proc/self/clear_refs").write_text("5")                     # the peak starts over
    before = _memory("VmRSS")
    result = solve()
    return result, {"peak_memory_mib": (_memory("VmHWM") - before) / 2**20, "kept_memory_mib": (_memory("VmRSS") - before) / 2**20}


def _one_solver(name: str, tolerance: float, runs: int, threads: int, names: list[str], potentials: np.ndarray):
    """One solver in a process of its own: its first run for the memory, all of them for the time."""
    problem = _board_problem()
    mesh = port_capacitance_contract._conductor_mesh(problem)
    solve = _capacitance_matrix_each_alone() if name == "each_alone" else capacitance_matrix
    seconds = []

    def run():
        started = time.perf_counter()
        matrix = solve(mesh, problem.dielectric, tolerance=tolerance, potentials=potentials, names=names, extrapolate=True)
        seconds.append(time.perf_counter() - started)
        return matrix

    with thread_budget_scope(threads):
        matrix, memory = _peak(run)
        for _ in range(runs - 1):
            run()
    return matrix.c_f, matrix.loss_f, {"seconds": float(np.median(seconds)), "runs": seconds, "iterations": matrix.iterations,
                                       "residual": matrix.residual, "peak_memory_mib": memory["peak_memory_mib"]}


def solver(threads: int) -> dict:
    with thread_budget_scope(threads):
        problem = _board_problem()
        copper = solve_port_impedance_problem(problem, {"maximum_filaments": 1, "relative_tolerance": 1e-6}, keep_solutions=True)
        base = port_capacitance_contract._conductor_mesh(problem)
        conductors = port_capacitance_contract._name_conductors(problem, base)
        mesh, names, potentials, of, _ = port_capacitance_contract._pad_distributions(problem, copper, base, conductors)
    # the same nodes in the order of a mesh the other processes can build
    potentials = potentials[[mesh.node_index[key] for key in base.node_index]]
    matrices, out = {}, {"each_alone_at": EACH_ALONE, "distributions": len(names), "nodes": int(mesh.node_count)}
    for name, tolerance, runs in (("block", 1e-5, 5), ("each_alone", 1e-5, 1), ("converged", 1e-11, 1)):
        with multiprocessing.get_context("spawn").Pool(1) as process:
            c_f, loss_f, out[name] = process.apply(_one_solver, (name, tolerance, runs, threads, list(names), potentials))
        matrices[name] = {"c_f": c_f, "loss_f": loss_f}
        print(name, out[name], flush=True)
    gather = (np.asarray(of)[:, None] == np.arange(len(conductors))).astype(float)
    truth = matrices["converged"]
    for name in ("block", "each_alone"):
        error = out[name]["against_converged"] = {}
        for kind in ("c_f", "loss_f"):
            want, got = truth[kind], matrices[name][kind]
            size = np.sqrt(np.diag(want))
            error[kind] = {"largest_over_sqrt_of_diagonal": float((np.abs(got - want) / np.outer(size, size)).max())}
        want, got = gather.T @ truth["c_f"] @ gather, gather.T @ matrices[name]["c_f"] @ gather
        size = np.sqrt(np.diag(want))
        error["conductors"] = [
            {"branch": f"{conductors[i].name}|{conductors[j].name}", "coupling": float(-want[i, j] / (size[i] * size[j])),
             "relative_error": float(got[i, j] / want[i, j] - 1.0)}
            for i in range(len(want)) for j in range(i + 1, len(want))]
    return out


def lumped(threads: int) -> dict:
    """The input impedance of a strip pair, 4.8 x 40 mm at 0.4 mm cells, 1.51 mm apart."""
    pitch_mm, rows, columns, gap, copper = 0.4, 12, 100, 1.51, 0.035
    frequencies = [1e6, 30e6, 100e6, 200e6, 300e6]

    def pad(net, end, layer, column):
        return {"name": f"{net}.{end}", "part": end, "net": net, "cells": [{"layer": layer, "x": column, "y": y} for y in range(rows)]}

    def problem(reference_end: str) -> dict:
        port_end = "far" if reference_end == "near" else "near"
        cells = [{"x": x, "y": y} for y in range(rows) for x in range(columns)]
        return {
            "schema": "port-impedance-problem/v1", "name": "strip_pair",
            "grid": {"rows": rows, "columns": columns, "pitch_mm": pitch_mm},
            "layers": [{"name": n, "order": i, "center_z_mm": z, "thickness_mm": copper, "resistivity_ohm_m": 1.724e-8}
                       for i, (n, z) in enumerate((("F.Cu", gap + copper), ("B.Cu", 0.0)))],
            "copper_by_layer": {"F.Cu": cells, "B.Cu": cells}, "vertical_connections": [], "frequencies_hz": frequencies,
            "pads": [pad(n, e, l, c) for n, l in (("GO", "F.Cu"), ("RET", "B.Cu")) for e, c in (("near", 0), ("far", columns - 1))],
            "ports": [{"pad": f"{n}.{port_end}", "reference": f"{n}.{reference_end}"} for n in ("GO", "RET")],
            "dielectric": {"relative_permittivity": EPS},
        }

    rows_out = []
    with thread_budget_scope(threads):
        solved = {}
        for end in ("near", "far"):
            solved[end] = (solve_port_impedance_problem(problem(end), {"maximum_filaments": 1}, keep_solutions=True),
                           solve_port_capacitance_problem(problem(end)))
        divided = solve_port_capacitance_problem(problem("far"), impedance=solved["far"][0])
        capacitance = solved["near"][1].between_conductors().between("GO", "RET")
        for k, frequency in enumerate(frequencies):
            z = solved["near"][0].impedances[k].z_ohm
            series = z[0, 0] + z[1, 1] - z[0, 1] - z[1, 0]
            shunt = 2j * math.pi * frequency * capacitance
            root, angle = np.sqrt(series / shunt), np.sqrt(series * shunt)
            row = {"frequency_hz": frequency, "electrical_length_rad": float(abs(angle.imag))}
            for load, line in (("short", root * np.tanh(angle)), ("open", root / np.tanh(angle))):
                item = {"line_ohm": abs(line)}
                for end, (copper_z, matrix) in solved.items():
                    for name, parts in (("lumped", list(matrix.parts())), ("no_capacitance", []), ("divided", list(divided.parts()))):
                        if name == "divided" and end == "near":
                            continue
                        if load == "open" and not parts:
                            continue
                        network = BoardNetwork(
                            [copper_z.impedances[k]], parts + ([Part("short", "GO.far", "RET.far", Tie())] if load == "short" else []),
                            ground="RET.near", current_sources=[CurrentSource("I", "RET.near", "GO.near", {frequency: 1.0})])
                        voltage = network.solve(frequency).pad_voltage_v["GO.near"]
                        item[f"{name}_reference_{end}"] = abs(voltage / line - 1.0)
                row[load] = item
            rows_out.append(row)
    return {"capacitance_pf": capacitance * 1e12, "length_mm": pitch_mm * columns, "rows": rows_out}


def _direct_current_weights(mesh: SheetMesh, pads: dict[str, list[int]], references: dict[str, str]) -> np.ndarray:
    """The candidate not adopted: how a direct current's potential follows the pads', a column per pad."""
    _, labels = conductor_labels(mesh)
    incidence = mesh.incidence()
    laplacian = (incidence.T @ scipy.sparse.diags(1.0 / mesh.resistances()) @ incidence).toarray()
    # a tie of every conductor to nowhere: with no net current into it, it carries none
    laplacian += (labels[:, None] == labels[None, :]) * laplacian.max() / len(laplacian)
    names, mean = list(pads), np.zeros((mesh.node_count, len(pads)))
    for k, nodes in enumerate(pads.values()):
        mean[nodes, k] = 1.0 / len(nodes)
    drive = np.stack([mean[:, names.index(p)] - mean[:, names.index(r)] for p, r in references.items()], axis=1)
    response = np.linalg.solve(laplacian, drive)
    for reference in set(references.values()):
        on = labels == labels[pads[reference][0]]
        response[on] -= mean[:, names.index(reference)] @ response
    ports = np.linalg.solve((drive.T @ response).T, response.T).T
    weights = np.zeros_like(mean)
    for k, port in enumerate(references):
        weights[:, names.index(port)] = ports[:, k]
    for reference in set(references.values()):
        on = labels == labels[pads[reference][0]]
        weights[on, names.index(reference)] = 1.0 - weights[on].sum(axis=1)
    return weights


def _stage(gap_mm: float, frequencies: list[float]) -> dict:
    """VIN and SW pours and a sense trace over a PGND plane, 24 x 16 mm at 0.8 mm cells."""
    def box(layer, y0, y1, x0, x1):
        return [{"layer": layer, "x": x, "y": y} for y in range(y0, y1) for x in range(x0, x1)]

    top = box("F.Cu", 1, 9, 1, 12) + box("F.Cu", 1, 9, 13, 29) + box("F.Cu", 9, 16, 20, 29) + box("F.Cu", 11, 13, 1, 19)
    pads = {
        "PGND.in": box("B.Cu", 2, 5, 1, 3), "PGND.q": box("B.Cu", 3, 6, 13, 15), "PGND.out": box("B.Cu", 12, 15, 26, 28),
        "VIN.in": box("F.Cu", 2, 5, 1, 3), "VIN.q": box("F.Cu", 3, 6, 10, 12), "SW.q": box("F.Cu", 3, 6, 13, 15),
        "SW.l": box("F.Cu", 12, 15, 26, 28), "SW.d": box("F.Cu", 2, 4, 26, 28),
        "SENSE.a": box("F.Cu", 11, 13, 1, 2), "SENSE.b": box("F.Cu", 11, 13, 18, 19),
    }
    references = {"PGND.q": "PGND.in", "PGND.out": "PGND.in", "VIN.q": "VIN.in", "SW.l": "SW.q", "SW.d": "SW.q", "SENSE.b": "SENSE.a"}
    return {
        "schema": "port-impedance-problem/v1", "name": "stage", "grid": {"rows": 20, "columns": 30, "pitch_mm": 0.8},
        "layers": [{"name": n, "order": i, "center_z_mm": z, "thickness_mm": 0.035, "resistivity_ohm_m": 1.724e-8}
                   for i, (n, z) in enumerate((("F.Cu", gap_mm + 0.035), ("B.Cu", 0.0)))],
        "copper_by_layer": {"F.Cu": [{"x": c["x"], "y": c["y"]} for c in top], "B.Cu": [{"x": x, "y": y} for y in range(20) for x in range(30)]},
        "vertical_connections": [], "frequencies_hz": frequencies, "dielectric": {"relative_permittivity": EPS},
        "pads": [{"name": n, "part": n.split(".")[1], "net": n.split(".")[0], "cells": c} for n, c in pads.items()],
        "ports": [{"pad": p, "reference": r} for p, r in references.items()],
    }


def _pads_with_charge(mesh: SheetMesh, dielectric: BoardDielectric, pads: dict[str, list[int]], frequencies: list[float]) -> list[np.ndarray]:
    """The admittance between the pads from ``Z I = A V``, ``A^T I + j omega C V = I_src``, dense."""
    operator = SheetInductanceOperator(mesh.shape, mesh.pitch_m, mesh.stackup)
    inductance = np.stack([mesh.gather(*operator.apply(*mesh.scatter(unit))).real for unit in np.eye(mesh.branch_count)], axis=1)
    cells = np.eye(mesh.node_count)
    capacitance = capacitance_matrix(mesh, dielectric, potentials=cells, tolerance=1e-8).c_f
    incidence = mesh.incidence().toarray()
    mean = np.stack([np.isin(np.arange(mesh.node_count), nodes) / len(nodes) for nodes in pads.values()], axis=1)
    drive = mean[:, 1:] - mean[:, :1]
    to_pads = np.vstack([-np.ones(len(pads) - 1), np.eye(len(pads) - 1)])
    out = []
    for frequency in frequencies:
        omega = 2.0 * math.pi * frequency
        copper = incidence.T @ np.linalg.solve(np.diag(mesh.resistances()) + 1j * omega * inductance, incidence)
        out.append(to_pads @ np.linalg.inv(drive.T @ np.linalg.solve(copper + 1j * omega * capacitance, drive)) @ to_pads.T)
    return out


def divided(threads: int) -> dict:
    frequencies = [30e6, 100e6, 200e6, 300e6]
    settings = {"capacitance_extrapolate": False}                     # the cells the reference has
    out = {}
    with thread_budget_scope(threads):
        for gap in (0.2, 1.51):
            problem = PortImpedanceProblem.from_mapping(_stage(gap, frequencies))
            copper = solve_port_impedance_problem(problem, {"maximum_filaments": 1, "edge_strands": False}, keep_solutions=True)
            mesh = copper.meshes[-1]
            index = {layer.name.split("#")[0]: k for k, layer in enumerate(mesh.stackup.layers)}
            assert len(index) == len(mesh.stackup)                    # one sheet per foil, as in the dense reference
            pads = {pad.name: [mesh.node_index[(index[layer], y, x)] for layer, x, y in pad.cells] for pad in problem.pads}
            whole = _pads_with_charge(mesh, problem.dielectric, pads, frequencies)
            direct = capacitance_matrix(mesh, problem.dielectric, potentials=_direct_current_weights(mesh, pads, copper.references),
                                        names=list(pads), tolerance=1e-8).isolated()
            by_impedance = solve_port_capacitance_problem(problem, settings, impedance=copper)
            methods = {
                "reference_pads": solve_port_capacitance_problem(problem, settings).parts(),
                "direct_current_weights": tuple(
                    Part(f"C:{a}|{b}", a, b, DielectricCapacitance(-float(direct.c_f[i, j])))
                    for i, a in enumerate(direct.names) for j, b in enumerate(direct.names) if i < j),
                "impedance_weights": by_impedance.parts(),
            }
            names = list(pads)
            sense = Part("R", "SENSE.a", "PGND.in", SeriesRLC(1e3))
            rows = []
            for k, frequency in enumerate(frequencies):
                def loop(y: np.ndarray) -> complex:
                    return _between(y, names, "SW.q", "PGND.q", (("SW.d", "PGND.out", 1e9), ("SENSE.a", "PGND.in", 1e-3)))

                def coupling(y: np.ndarray) -> complex:
                    y = _load(y, names, (("SENSE.a", "PGND.in", 1e-3),))
                    free = [i for i, n in enumerate(names) if n not in ("PGND.in", "SW.q")]
                    return np.linalg.solve(y[np.ix_(free, free)], -y[free, names.index("SW.q")])[free.index(names.index("SENSE.a"))]

                truth = {"loop_ohm": abs(loop(whole[k])), "sense_per_volt": abs(coupling(whole[k]))}
                row = {"frequency_hz": frequency, **truth}
                for name, parts in methods.items():
                    shorted = BoardNetwork([copper.impedances[k]], [*parts, sense, Part("short", "SW.d", "PGND.out", Tie())], ground="PGND.q",
                                           current_sources=[CurrentSource("I", "PGND.q", "SW.q", {frequency: 1.0})]).solve(frequency)
                    driven = BoardNetwork([copper.impedances[k]], [*parts, sense], ground="PGND.in",
                                          voltage_sources=[VoltageSource("V", "SW.q", "PGND.in", {frequency: 1.0})]).solve(frequency)
                    row[name] = {"loop": abs(shorted.pad_voltage_v["SW.q"] / loop(whole[k]) - 1.0),
                                 "sense": abs(driven.pad_voltage_v["SENSE.a"] / coupling(whole[k]) - 1.0)}
                rows.append(row)
            out[f"{gap:g}"] = {"gap_mm": gap, "nodes": int(mesh.node_count), "rows": rows}
    return out


def _load(y: np.ndarray, names: list[str], loads) -> np.ndarray:
    y = y.copy()
    for a, b, load in loads:
        i, j = names.index(a), names.index(b)
        y[[i, j], [i, j]] += load
        y[[i, j], [j, i]] -= load
    return y


def _between(y: np.ndarray, names: list[str], into: str, out: str, loads) -> complex:
    y, kept = _load(y, names, loads), [k for k, n in enumerate(names) if n != out]
    drive = np.array([float(names[k] == into) for k in kept])
    return np.linalg.solve(y[np.ix_(kept, kept)], drive)[kept.index(names.index(into))]


def _environment(threads: int) -> dict:
    model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), platform.processor())
    return {"cpu": model, "threads": threads, "device": "CPU", "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "cupy": None,
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def accuracy(threads: int) -> dict:
    with thread_budget_scope(threads):
        return {"cell_mm": PITCH * 1e3, "microstrip": microstrip(), "thick": thick()}


PARTS = {"accuracy": accuracy, "board": board, "reference": reference, "lumped": lumped, "divided": divided, "impedance": impedance, "solver": solver}


def _merge(paths: list[str]) -> dict:
    report: dict = {"schema": "sheet-capacitance-acceptance/v1", "relative_permittivity": EPS}
    environments = {}
    for path in paths:
        part = json.loads(Path(path).read_text())
        report[part["part"]], environments[part["part"]] = part["result"], part["environment"]
    missing = sorted(set(PARTS) - set(environments))
    if missing:
        raise SystemExit(f"parts not measured: {missing}")
    worst = max(abs(row["extrapolated"]) for row in report["accuracy"]["microstrip"] + report["accuracy"]["thick"])
    fine = report["reference"]["branches_pf"]
    for name in ("cell", "extrapolated"):
        run = report["board"][name]
        run["largest_branch_change_against_reference"] = max(abs(run["branches_pf"][k] / fine[k] - 1.0) for k in fine)
    share = report["board"]["extrapolated"]["seconds"] / report["impedance"]["seconds"]
    divided_share = report["impedance"]["divided"]["extrapolated"]["seconds"] / report["impedance"]["seconds"]
    without = {"conductors": report["board"]["foils_alone"]["seconds"] / report["impedance"]["seconds"],
               "divided": report["impedance"]["divided"]["foils_alone"]["seconds"] / report["impedance"]["seconds"]}
    met, divided_met = (bool(worst <= ACCURACY and part <= COST) for part in (share, divided_share))
    report["decision"] = {
        "status": "adopted" if met else "not adopted",
        "criteria": {"largest_error": ACCURACY, "share_of_one_impedance_frequency": COST},
        "largest_error": worst, "share_of_one_impedance_frequency": share,
        "meets_criteria": met,
        "divided_between_pads": {
            "share_of_one_impedance_frequency": divided_share, "meets_criteria": divided_met,
            "status": "adopted" if divided_met else "adopted over the time criterion: the walls of the via barrels take it there, "
                      "and without them a signal net through a via is 17 to 69 % off (SHEET_VIA_CAPACITANCE_FEM3D_RESULTS.json); "
                      "paid once for all frequencies"},
        "share_without_barrel_walls": without,
    }
    block, alone = report["solver"]["block"], report["solver"]["each_alone"]
    report["decision"]["solver"] = {
        "status": "the block adopted, each distribution alone not",
        "each_alone_over_block_seconds": alone["seconds"] / block["seconds"],
        "each_alone_over_block_peak_memory": alone["peak_memory_mib"] / block["peak_memory_mib"],
        "largest_branch_error": max(abs(row["relative_error"]) for row in block["against_converged"]["conductors"]),
    }
    report["environment"] = environments
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=8)
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--part", choices=sorted(PARTS))
    chosen.add_argument("--merge", nargs="+", metavar="JSON")
    args = parser.parse_args()
    if args.merge:
        report = _merge(args.merge)
    else:
        report = {"part": args.part, "result": PARTS[args.part](args.threads), "environment": _environment(args.threads)}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
