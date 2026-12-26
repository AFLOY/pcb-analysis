"""The capacitance matrix of sheet copper: against closed forms and a 2D field solve, its cost on a board, and how far lumping carries.

- ``microstrip``: a strip pair on a slab is a microstrip and its mirror image; Hammerstad and Jensen (1980).
- ``thick``: strips with side walls in one medium, against a 2D boundary-element solve (walls included).
- ``board``: the four-layer boost stage of ``port_impedance_scale_benchmark.py``: time, iterations, storage and the
  matrix against a finer charge grid, beside one frequency of the same board's impedance solve.
- ``lumped``: a 40 mm strip pair in ``BoardNetwork``, the capacitance hung on the reference pads, against the
  transmission line of the same R, L and C: what lumping costs, by frequency.

Each part is a run of its own (``--part``), and ``--merge`` puts them together with the decision:

    for part in accuracy board reference lumped impedance; do
        .venv/bin/python experiments/sheet_capacitance_acceptance.py --part $part --out benchmark-results/sheet_capacitance_$part.json
    done
    .venv/bin/python experiments/sheet_capacitance_acceptance.py --merge benchmark-results/sheet_capacitance_*.json \\
        --out docs/SHEET_CAPACITANCE_RESULTS.json

``board`` and ``impedance`` are timed and need the machine to themselves.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from electrical.port_network import BoardNetwork, CurrentSource, Part, Tie  # noqa: E402
from electrical.sheet_peec import (  # noqa: E402
    BoardDielectric, PortImpedanceProblem, SheetLayer, SheetMesh, SheetStackup, capacitance_matrix,
    solve_port_capacitance_problem, solve_port_impedance_problem,
)
from electrical.sheet_peec.sheet_capacitance import VACUUM_PERMITTIVITY  # noqa: E402
from electrical.threads import thread_budget_scope  # noqa: E402

PITCH = 0.2e-3
EPS = 4.3
BOARD_HZ = 30e6
ACCURACY, COST = 0.05, 0.10          # the criteria: relative error of the extrapolated matrix, share of an impedance solve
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


def _board_problem() -> PortImpedanceProblem:
    from experiments.port_impedance_scale_benchmark import board as fixture

    return PortImpedanceProblem.from_mapping({**fixture((BOARD_HZ,)), "dielectric": {"relative_permittivity": EPS, "loss_tangent": 0.02}})


def _board_run(threads: int, settings: dict) -> dict:
    with thread_budget_scope(threads):
        result = solve_port_capacitance_problem(_board_problem(), settings)
    matrix = result.between_conductors()
    return {
        **{key: result.metrics[key] for key in ("seconds", "iterations", "residual", "nodes")},
        "pieces_of_copper": len(result.conductors),
        "branches_pf": {f"{a}|{b}": matrix.between(a, b) * 1e12
                        for i, a in enumerate(matrix.names) for b in matrix.names[i + 1 :]},
    }


def board(threads: int) -> dict:
    return {"cell": _board_run(threads, {"capacitance_extrapolate": False}), "extrapolated": _board_run(threads, {})}


def reference(threads: int) -> dict:
    """The board's matrix from charge cells of a half and a quarter of the mesh's: what ``board`` is compared with."""
    return _board_run(threads, {"capacitance_refinement": 2})


def impedance(threads: int) -> dict:
    """One frequency of the board's impedance with one current sheet per foil and the default edge strands."""
    settings = {"maximum_filaments": 1, "relative_tolerance": 1e-6}
    with thread_budget_scope(threads):
        started = time.perf_counter()
        copper = solve_port_impedance_problem(_board_problem(), settings)
    return {"seconds": time.perf_counter() - started, "ports": len(copper.ports), "frequency_hz": BOARD_HZ, "settings": settings}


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
        solved = {end: (solve_port_impedance_problem(problem(end), {"maximum_filaments": 1}),
                        solve_port_capacitance_problem(problem(end))) for end in ("near", "far")}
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
                    for name, parts in (("lumped", list(matrix.parts())), ("no_capacitance", [])):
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


def _environment(threads: int) -> dict:
    model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), platform.processor())
    return {"cpu": model, "threads": threads, "device": "CPU", "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "cupy": None,
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def accuracy(threads: int) -> dict:
    with thread_budget_scope(threads):
        return {"cell_mm": PITCH * 1e3, "microstrip": microstrip(), "thick": thick()}


PARTS = {"accuracy": accuracy, "board": board, "reference": reference, "lumped": lumped, "impedance": impedance}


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
    report["decision"] = {
        "status": "experiment, not adopted",
        "criteria": {"largest_error": ACCURACY, "share_of_one_impedance_frequency": COST},
        "largest_error": worst, "share_of_one_impedance_frequency": share,
        "meets_criteria": bool(worst <= ACCURACY and share <= COST),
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
