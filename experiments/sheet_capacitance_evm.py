"""The capacitance of real copper in a real loop: the hot loop of TI's LM5145EVM-HD-20A and the ringing of its SW node.

Nothing here was measured with an instrument.  The board file (``--board``, a KiCad copy of TI's four-layer layout) is
not part of this repository and is only read.

- ``ring``: the copper with a port at every pad of the FETs, the diode, the inductor and the seven input capacitors;
  the frequency the SW node rings at with the high side on, without the board's capacitance, with it divided between
  the pads and with it on the reference pads, beside what 20 % of the low-side FET's output capacitance does.
- ``direct``: the same copper on 1 mm cells with the charge an unknown of the AC equations (dense), as the reference.
- ``preconditioner``: why this board needs the near preconditioner's couplings damped (``DAMPING``).

    P=.venv/bin/python; S=experiments/sheet_capacitance_evm.py; B=<LM5145EVM-HD-20A-4L.kicad_pcb>
    $P $S --board $B --part ring --cell 0.5 --out benchmark-results/evm_ring_050.json     # likewise --cell 0.25
    $P $S --board $B --part direct --out benchmark-results/evm_direct.json                # likewise preconditioner
    $P $S --merge benchmark-results/evm_*.json --out docs/SHEET_CAPACITANCE_EVM_RESULTS.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import shapely
from scipy.interpolate import CubicSpline
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from electrical.port_network import BoardNetwork, CurrentSource, Part, SeriesRLC  # noqa: E402
from electrical.sheet_peec import (  # noqa: E402
    BoardDielectric, sheet_capacitance, sheet_peec, solve_port_capacitance_problem, solve_port_impedance_problem,
)
from electrical.threads import thread_budget_scope  # noqa: E402
from experiments.sheet_capacitance_acceptance import _environment  # noqa: E402
from geometry.cad_import import dielectric_from_kicad_stackup, read_kicad_stackup  # noqa: E402

LAYERS = ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")
SW, VIN, PGND = NETS = ("Net-(U1-SW)", "VIN", "PGND")
OTHERS = ("VOUT", "V+", "/HO", "Net-(Q2-G)", "VCC")   # they take their cells from the three nets and are left out
WINDOW = (128.0, 100.0, 34.0, 21.0)                   # x, y, width, height in mm: the power stage's input side
CAPACITORS = ("C3", "C4", "C5", "C6", "C7", "C8", "C9")
PADS = {"Q1.D": ("Q1", "56789", VIN), "Q1.S": ("Q1", "123", SW), "Q2.D": ("Q2", "56789", SW), "Q2.S": ("Q2", "123", PGND),
        "D1.K": ("D1", "56789", SW), "D1.A": ("D1", "1234", PGND), "L2.1": ("L2", "1", SW)}
for _c in CAPACITORS:
    PADS[_c + ".1"], PADS[_c + ".2"] = (_c, "1", VIN), (_c, "2", PGND)
REFERENCE = {VIN: "Q1.D", SW: "Q2.D", PGND: "Q2.S"}
COPPER_OHM_M = 1.724e-8
# Parts at 48 V.  Q2: 530 pF typical at 40 V (datasheet), as a junction with 0.7 V.  D1's 350 pF at 0 V is the
# assumption of its SPICE model, not a datasheet value.  Package and body inductances are not known: three guesses.
COSS_F = 530e-12 * math.sqrt((40 + 0.7) / (48 + 0.7))
DIODE_F = 350e-12 / math.sqrt(1 + 48 / 0.6)
STRAYS = ((0.0, 0.0), (0.3e-9, 0.3e-9), (0.6e-9, 0.5e-9))
DAMPING = 0.6
RING_HZ, DIRECT_HZ = (100e6, 200e6, 400e6), (100e6, 140e6, 180e6, 220e6, 260e6, 300e6)


# ---- the board file ------------------------------------------------------------------------------------------------
def _tree(path):
    stack = [[]]
    for token in re.finditer(r'"(?:[^"\\]|\\.)*"|[()]|[^\s()]+', Path(path).read_text(encoding="utf-8")):
        text = token.group()
        if text == "(":
            stack.append([])
        elif text == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(text.strip('"'))
    return stack[0][0]


def _all(node, key):
    return [child for child in node if isinstance(child, list) and child and child[0] == key]


def _one(node, key):
    found = _all(node, key)
    return found[0][1:] if found else []


def _points(node):
    return [(float(p[1]), float(p[2])) for p in _all(_all(node, "pts")[0], "xy")]


def _pad_shape(pad, footprint):
    """KiCad: y down, a pad's angle is absolute, its position turns with the footprint."""
    at, where = [float(v) for v in _one(pad, "at")], [float(v) for v in _one(footprint, "at")]
    (width, height), kind = map(float, _one(pad, "size")), pad[3]
    if kind == "circle" or kind == "oval" and width == height:
        shape = Point(0, 0).buffer(width / 2)
    elif kind == "oval":
        r = min(width, height) / 2
        shape = LineString([(r - width / 2, 0), (width / 2 - r, 0)] if width > height else
                           [(0, r - height / 2), (0, height / 2 - r)]).buffer(r)
    else:
        shape = box(-width / 2, -height / 2, width / 2, height / 2)
        if kind == "custom":
            shape = unary_union([shape, *(Polygon(_points(q)).buffer(0) for g in _all(pad, "primitives") for q in _all(g, "gr_poly"))])
    turn = math.radians(where[2] if len(where) > 2 else 0.0)
    x, y = at[0] * math.cos(turn) + at[1] * math.sin(turn), at[1] * math.cos(turn) - at[0] * math.sin(turn)
    return affinity.translate(affinity.rotate(shape, -(at[2] if len(at) > 2 else 0.0), origin=(0, 0)), where[0] + x, where[1] + y)


class Board:
    def __init__(self, path):
        tree, copper = _tree(path), defaultdict(list)
        self.pads, self.vias, self.path = {}, [], path
        for footprint in _all(tree, "footprint"):
            name = next((p[2] for p in _all(footprint, "property") if p[1] == "Reference"), "?")
            for pad in _all(footprint, "pad"):
                on = [k for k in LAYERS if k in _one(pad, "layers") or "*.Cu" in _one(pad, "layers")]
                net, shape = (_one(pad, "net") or ["-"])[-1], _pad_shape(pad, footprint)
                if on:
                    self.pads.setdefault((name, pad[1]), []).append((net, on, shape))
                for layer in on:
                    copper[net, layer].append(shape)
        for zone in _all(tree, "zone"):
            net = (_one(zone, "net_name") or _one(zone, "net") or ["-"])[-1]
            for fill in _all(zone, "filled_polygon"):
                copper[net, _one(fill, "layer")[0]].append(Polygon(_points(fill)).buffer(0))
        for track in _all(tree, "segment"):
            ends = [tuple(map(float, _one(track, k))) for k in ("start", "end")]
            copper[_one(track, "net")[-1], _one(track, "layer")[0]].append(LineString(ends).buffer(float(_one(track, "width")[0]) / 2))
        for via in _all(tree, "via"):
            (x, y), net = map(float, _one(via, "at")), _one(via, "net")[-1]
            self.vias.append((net, x, y, float(_one(via, "drill")[0])))
            for layer in LAYERS:
                copper[net, layer].append(Point(x, y).buffer(float(_one(via, "size")[0]) / 2))
        self.copper = {key: unary_union(shapes) for key, shapes in copper.items()}


def _problem(board, cell, frequencies, *, reach=0.25, ports=None, permittivity=None):
    """``port-impedance-problem/v1`` of the window: a cell is the net's that covers half of it; copper no pad reaches is left out."""
    entries = read_kicad_stackup(board.path)
    thickness = {e.name: e.thickness_mm for e in entries}
    names = [e.name for e in entries]
    span = names[names.index("F.Cu"):names.index("B.Cu") + 1]
    height = {n: sum(thickness[m] for m in span[span.index(n) + 1:]) + thickness[n] / 2 for n in LAYERS}
    x0, y0, width, depth = WINDOW
    cols, rows, over = round(width / cell), round(depth / cell), (np.arange(4) + 0.5) / 4
    gx, gy = np.meshgrid((x0 + cell * (np.arange(cols)[:, None] + over)).ravel(), (y0 + cell * (np.arange(rows)[:, None] + over)).ravel())
    owner = np.zeros((4, rows, cols), int)
    for k, layer in enumerate(LAYERS):
        for number, net in enumerate(NETS + OTHERS, 1):
            shape = board.copper.get((net, layer))
            if shape is not None:
                owner[k][shapely.contains_xy(shape, gx, gy).reshape(rows, 4, cols, 4).mean((1, 3)) >= 0.5] = number
    owner[owner > len(NETS)] = 0
    holes = {}
    for net, x, y, drill in board.vias:
        r, c = int((y - y0) // cell), int((x - x0) // cell)
        if net in NETS and 0 <= r < rows and 0 <= c < cols and (r, c) not in holes:
            holes[r, c] = drill
            owner[:, r, c] = NETS.index(net) + 1
    cx, cy = np.meshgrid(x0 + cell * (np.arange(cols) + 0.5), y0 + cell * (np.arange(rows) + 0.5))
    pads = {}
    for name, (part, numbers, net) in PADS.items():
        layer = LAYERS.index(board.pads[part, numbers[0]][0][1][0])
        shape = unary_union([p[2] for n in numbers for p in board.pads[part, n]]).buffer(cell * reach)
        pads[name] = (layer, shapely.contains_xy(shape, cx, cy) & (owner[layer] == NETS.index(net) + 1))
        if not pads[name][1].any():
            raise ValueError(f"{name} covers no cell of {cell} mm")
    node = np.arange(owner.size).reshape(owner.shape)
    pairs = [(node[:, :-1][m], node[:, 1:][m]) for m in [(owner[:, :-1] == owner[:, 1:]) & (owner[:, 1:] > 0)]]
    pairs += [(node[:, :, :-1][m], node[:, :, 1:][m]) for m in [(owner[:, :, :-1] == owner[:, :, 1:]) & (owner[:, :, 1:] > 0)]]
    pairs += [(np.array([node[k, r, c] for r, c in holes]), np.array([node[k + 1, r, c] for r, c in holes])) for k in range(3)]
    i, j = (np.concatenate(side) for side in zip(*pairs))
    label = connected_components(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(owner.size,) * 2), directed=False)[1].reshape(owner.shape)
    owner[~np.isin(label, np.unique(np.concatenate([label[k][m] for k, m in pads.values()])))] = 0
    foil, tube = 0.025, []
    for n, ((r, c), drill) in enumerate(holes.items()):
        if owner[0, r, c]:
            area = math.pi / 4 * (drill**2 - (drill - 2 * foil) ** 2) * 1e-6
            tube.append({"name": f"v{n}", "cell": {"x": c, "y": r}, "barrel": {"outer_diameter_mm": drill, "drill_diameter_mm": drill - 2 * foil},
                         "segments": [{"upper_layer": a, "lower_layer": b, "length_mm": height[a] - height[b],
                                       "resistance_ohm": COPPER_OHM_M * (height[a] - height[b]) * 1e-3 / area} for a, b in zip(LAYERS, LAYERS[1:])]})
    cells = lambda mask: [{"x": int(c), "y": int(r)} for r, c in zip(*np.nonzero(mask))]  # noqa: E731
    ports = [n for n in PADS if n not in REFERENCE.values()] if ports is None else ports
    laminate = dielectric_from_kicad_stackup(entries).as_mapping()
    return {
        "schema": "port-impedance-problem/v1", "name": "LM5145EVM-HD-20A hot loop",
        "grid": {"rows": rows, "columns": cols, "pitch_mm": cell},
        "layers": [{"name": n, "order": k, "center_z_mm": height[n], "thickness_mm": thickness[n], "resistivity_ohm_m": COPPER_OHM_M} for k, n in enumerate(LAYERS)],
        "copper_by_layer": {n: cells(owner[k] > 0) for k, n in enumerate(LAYERS)},
        "cell_regions": {n: [dict(q, region=int(owner[k, q["y"], q["x"]])) for q in cells(owner[k] > 0)] for k, n in enumerate(LAYERS)},
        "vertical_connections": tube, "frequencies_hz": list(frequencies),
        "pads": [{"name": n, "part": PADS[n][0], "net": PADS[n][2], "cells": [dict(q, layer=LAYERS[k]) for q in cells(m)]} for n, (k, m) in pads.items()],
        "ports": [{"pad": n, "reference": REFERENCE[PADS[n][2]]} for n in ports],
        "dielectric": laminate if permittivity is None else dict(laminate, relative_permittivity=permittivity),
    }


# ---- the solves ----------------------------------------------------------------------------------------------------
_NEAR, _AC, SEEN = sheet_peec._near_impedance, sheet_peec._solve_ac, {}


def _damp(scale):
    """Scale the couplings the near preconditioner keeps.  The operator, and so the residual, stay the solver's own."""
    def near(*arguments):
        z = _NEAR(*arguments)
        own = sp.diags(z.diagonal())
        SEEN["near"] = (own + scale * (z - own)).tocsr()
        return SEEN["near"]

    def solve(mesh, operator, *arguments, **options):
        SEEN.update(mesh=mesh, operator=operator)
        return _AC(mesh, operator, *arguments, **options)

    sheet_peec._near_impedance, sheet_peec._solve_ac = near, solve


def _solve(problem, **settings):
    began = time.perf_counter()
    result = solve_port_impedance_problem(problem, {"maximum_filaments": 1, "restart": 100, **settings}, keep_solutions=True)
    rows = [{"frequency_hz": m["frequency_hz"], "cells": m["nodes"], "branches": m["branches"], "iterations": m["maximum_iterations"],
             "converged": m["converged"], "residual": max(s.residual for s in z.solutions), "solve_s": m["solve_seconds"]}
            for m, z in zip(result.metrics["frequencies"], result.impedances)]
    return result, {"wall_s": time.perf_counter() - began, "frequencies": rows}


def _loads(package, body, coss=COSS_F):
    """name, pads, R, L, C (0: none): the high side on, the low side and the diode as capacitances."""
    return [("Q1", "Q1.D", "Q1.S", 9.6e-3, package, 0.0), ("Q2", "Q2.D", "Q2.S", 0.02, package, coss), ("D1", "D1.K", "D1.A", 0.045, package, DIODE_F),
            *((c, c + ".1", c + ".2", *((0.05, body, 9e-9) if c == "C9" else (3e-3, body, 1.5e-6))) for c in CAPACITORS)]


def _peak(impedance, low, high):
    """The frequency in (low, high) where the impedance across the low side is largest."""
    f = np.linspace(low, high, 121)
    for step in range(4):
        z = np.array([impedance(x) for x in f])
        k = int(z.argmax())
        if step == 0 and k in (0, len(f) - 1):
            raise ValueError("the resonance is outside the solved band")
        k = min(max(k, 1), len(f) - 2)
        best, f = (float(f[k]), float(z[k])), np.linspace(f[k - 1], f[k + 1], 13)
    return best


def _compared(kinds, base="none"):
    return {k: {"ring_hz": f, "ohm": z, "shift": f / kinds[base][0] - 1} for k, (f, z) in kinds.items()}


def _by_net(result):
    """The pads' branches summed between nets: what a net carries at one potential."""
    total = np.zeros((len(NETS),) * 2)
    for q in result.parts():
        i, j = (NETS.index(PADS[p][2]) for p in (q.a, q.b))
        if i != j:
            total[i, j] += q.model.capacitance_f
            total[j, i] += q.model.capacitance_f
    return total.tolist()


def ring(board, cell, threads):
    problem = _problem(board, cell, RING_HZ)
    _damp(DAMPING)
    with thread_budget_scope(threads):
        copper, solve = _solve(problem, relative_tolerance=1e-6, maximum_iterations=5)
        solved, seconds = {"none": None}, {}
        # the slab takes one permittivity: the stackup's mean, and the outer cores' that SW and VIN face PGND across
        for name, eps, given in (("divided", None, copper), ("reference", None, None), ("divided, core permittivity", 4.8, copper)):
            began = time.perf_counter()
            solved[name] = solve_port_capacitance_problem(_problem(board, cell, RING_HZ, permittivity=eps), impedance=given)
            seconds[name] = time.perf_counter() - began

        def peak(result, package, body, coss=COSS_F):
            parts = [Part(n, a, b, SeriesRLC(r, l, c)) for n, a, b, r, l, c in _loads(package, body, coss)]
            network = BoardNetwork(copper.sweep(), [*parts, *(result.parts() if result else ())], ground="Q2.S",
                                   current_sources=[CurrentSource("I", "Q2.S", "Q2.D", {})])
            at = list(network.pads).index("Q2.D")
            return _peak(lambda f: abs(network.transfer(float(f)).pad_voltage_v[at, 0]), RING_HZ[0] * 1.001, RING_HZ[-1] * 0.999)

        rows = []
        for package, body in STRAYS:
            kinds = {name: peak(result, package, body) for name, result in solved.items()}
            kinds.update({f"output capacitance x {s}": peak(None, package, body, COSS_F * s) for s in (0.8, 1.2)})
            rows.append({"package_h": package, "body_h": body, "cases": _compared(kinds)})
    return {"cell_mm": cell, "impedance": solve, "capacitance_s": seconds, "nets": list(NETS),
            "net_c_f": _by_net(solved["divided"]), "pad_branches": len(solved["divided"].parts()), "dielectric": problem["dielectric"], "ring": rows}


def direct(board, cell, threads):
    """Z I = A V, A^T I + j omega C V = I_src on the solver's own mesh, L and P written out."""
    problem = _problem(board, cell, [200e6], reach=0.3)
    _damp(DAMPING)
    with thread_budget_scope(threads):
        copper, solve = _solve(problem, relative_tolerance=1e-8, maximum_iterations=5, edge_strands=False)
        mesh, operator = SEEN["mesh"], SEEN["operator"]
        plain = {"capacitance_extrapolate": False}                # the dense C has no extrapolation either
        found = {"divided": solve_port_capacitance_problem(problem, plain, impedance=copper), "reference": solve_port_capacitance_problem(problem, plain)}
        n, nb, a, r = mesh.node_count, mesh.branch_count, mesh.incidence().toarray(), mesh.resistances()
        inductance = np.zeros((nb, nb))
        for start in range(0, nb, 16):
            unit = np.eye(nb)[start:start + 16]
            for k, field in enumerate(operator.apply_many([(*mesh.scatter(u), mesh.scatter_vertical(u)) for u in unit]), start):
                row = np.array(mesh.gather(field[0], field[1])).real
                back = mesh.gather_vertical(field[2], row)
                inductance[k] = (row if back is None else back).real
        inductance = (inductance + inductance.T) / 2
        d = problem["dielectric"]
        charge = sheet_capacitance.ChargeCells.of_mesh(mesh)
        potential = sheet_capacitance.SheetPotentialOperator(
            mesh.shape, mesh.pitch_m, charge.sheet_z_m, BoardDielectric.between_outer_copper(mesh.stackup, d["relative_permittivity"], d["loss_tangent"]))
        s, y, x = charge.cells.T
        p = np.empty((len(s),) * 2)
        for (i, j), table in potential.tables.items():
            for one, two in {(i, j), (j, i)}:
                u, v = np.flatnonzero(s == one), np.flatnonzero(s == two)
                p[np.ix_(u, v)] = table[abs(y[u][:, None] - y[v]), abs(x[u][:, None] - x[v])]
        onto = np.zeros((len(s), n))
        onto[np.arange(len(s)), charge.node] = 1
        c = onto.T @ np.linalg.solve(p, onto)
        names = [q["name"] for q in problem["pads"]]
        at, count = names.index, len(names)
        layer = {k.name.split("#")[0]: i for i, k in enumerate(mesh.stackup.layers)}
        pads = np.zeros((n, count))
        for k, q in enumerate(problem["pads"]):
            pads[[mesh.node_index[layer[e["layer"]], e["y"], e["x"]] for e in q["cells"]], k] = 1 / len(q["cells"])
        first = np.unique(sheet_capacitance.conductor_labels(mesh)[1], return_index=True)[1]
        keep = np.setdiff1d(np.arange(n), first)
        ports = np.array([[(m == q["pad"]) * 1.0 - (m == q["reference"]) for m in names] for q in problem["ports"]])
        solved = {"none": [], "direct": []}
        for f in DIRECT_HZ:
            omega = 2 * math.pi * f
            g = a.T @ np.linalg.solve(np.diag(r) + 1j * omega * inductance, a.astype(complex))
            v = np.linalg.solve(g + 1j * omega * c, pads[:, 1:] - pads[:, [0]])
            v = pads.T @ v
            full = np.zeros((count,) * 2, complex)
            full[1:, 1:] = np.linalg.inv((v - v[0])[1:])
            full[0, 1:], full[1:, 0], full[0, 0] = -full[1:, 1:].sum(0), -full[1:, 1:].sum(1), full[1:, 1:].sum()
            u = np.zeros((n, len(ports)), complex)
            u[keep] = np.linalg.solve(g[np.ix_(keep, keep)], (pads @ ports.T)[keep])
            solved["direct"].append(full)
            solved["none"].append(ports.T @ np.linalg.inv(ports @ (pads.T @ u)) @ ports)
    smooth = {k: CubicSpline(DIRECT_HZ, np.array(v) * np.array(DIRECT_HZ)[:, None, None]) for k, v in solved.items()}

    def add(y, one, two, value):
        i, j = at(one), at(two)
        y[i, i] += value
        y[j, j] += value
        y[i, j] -= value
        y[j, i] -= value

    def across(kind, f, package, body):
        y, omega = smooth["direct" if kind == "direct" else "none"](f) / f, 2 * math.pi * f
        for q in found[kind].parts() if kind in found else ():
            add(y, q.a, q.b, 1j * omega * q.model.capacitance_f)
        for _, one, two, r, l, cap in _loads(package, body):
            add(y, one, two, 1 / (r + 1j * omega * l + (1 / (1j * omega * cap) if cap else 0)))
        rest = [k for k in range(count) if k != at("Q2.S")]
        return abs(np.linalg.solve(y[np.ix_(rest, rest)], np.eye(count)[rest, at("Q2.D")])[rest.index(at("Q2.D"))])

    rows = [{"package_h": package, "body_h": body, "cases": _compared({
        k: _peak(lambda f: across(k, f, package, body), DIRECT_HZ[0] * 1.001, DIRECT_HZ[-1] * 0.999)  # noqa: B023
        for k in ("none", "direct", "divided", "reference")})} for package, body in STRAYS]
    return {"cell_mm": cell, "impedance": solve, "nodes": n, "branches": nb, "ring": rows}


def preconditioner(board, cell, threads):
    rows = []
    with thread_budget_scope(threads):
        for frequency in (1e6, 30e6):
            problem = _problem(board, cell, [frequency], ports=["C5.1"])
            for scale in (1.0, 0.9, 0.7, 0.6, 0.5, 0.0):
                _damp(scale)
                result, solve = _solve(problem, relative_tolerance=1e-6, maximum_iterations=2, edge_strands=False)
                z, last = result.impedances[0].z_ohm[0, 0], solve["frequencies"][0]
                rows.append({"scale": scale, **last, "inductance_h": z.imag / (2 * math.pi * frequency), "resistance_ohm": z.real})
                if frequency > 1e6:
                    near = sp.csr_matrix(SEEN["near"].imag)
                    ends = [float(eigsh(near, k=1, which=w, return_eigenvectors=False, tol=1e-2, maxiter=5000)[0]) for w in ("SA", "LA")]
                    rows[-1]["lowest_over_highest_eigenvalue"] = ends[0] / ends[1]
    return {"cell_mm": cell, "ports": "C5.1 to Q1.D", "rows": rows}


PARTS = {"ring": (ring, 0.5), "direct": (direct, 1.0), "preconditioner": (preconditioner, 0.5)}


def _merge(paths):
    read = [json.loads(Path(p).read_text()) for p in paths]
    rings = sorted((r["result"] for r in read if r["part"] == "ring"), key=lambda r: -r["cell_mm"])
    one = {r["part"]: r["result"] for r in read if r["part"] != "ring"}
    against = [{k: abs(row["cases"][k]["ring_hz"] / row["cases"]["direct"]["ring_hz"] - 1) for k in ("none", "divided", "reference")} for row in one["direct"]["ring"]]
    worst = {k: max(r[k] for r in against) for k in against[0]}
    shifts = [row["cases"]["divided"]["shift"] for r in rings for row in r["ring"]]
    return {
        "decision": {"adopted": False, "worst_ring_error_against_direct": worst, "ring_shift_by_board_capacitance": [min(shifts), max(shifts)],
                     "reason": "the division between pads holds on real copper; the board's capacitance itself is below what the FET's output "
                               "capacitance is known to, so a measured ringing frequency cannot confirm it, and none was available to compare with"},
        "instrument_measurement": False, "preconditioner_damping": DAMPING, "coss_f": COSS_F, "diode_f": DIODE_F,
        "ring": rings, **one, "environment": {r["part"] + (f" {r['result']['cell_mm']} mm" if r["part"] == "ring" else ""): r["environment"] for r in read},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--board")
    parser.add_argument("--cell", type=float)
    parser.add_argument("--threads", type=int, default=8)
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--part", choices=sorted(PARTS))
    chosen.add_argument("--merge", nargs="+", metavar="JSON")
    args = parser.parse_args()
    if args.merge:
        report = _merge(args.merge)
    else:
        if not args.board:
            parser.error("--part needs --board")
        run, cell = PARTS[args.part]
        report = {"part": args.part, "result": run(Board(args.board), args.cell or cell, args.threads), "environment": _environment(args.threads)}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
