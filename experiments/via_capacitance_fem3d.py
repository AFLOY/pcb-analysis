"""The capacitance around vias: ``sheet_capacitance`` against a 3D electrostatic finite-element solve.

The sheet model puts charge on the foils' faces and on the walls of the via barrels it is given.  Pieces of board
(:func:`cases`), four in one dielectric and three between a prepreg and two cores, each solved four ways:

- the FEM with the barrels: the reference;
- the FEM without them, every net still at one potential.  The difference of the two is what the barrels carry;
- the sheet model, at several cells, with the barrels' walls and without them: the first is held against the first,
  the second against the second, where the difference is the grid's.  Between cores and a prepreg also with their
  permittivities averaged.

Compared are the branches between the nets of a board without net charge (``SheetCapacitance.isolated``).

FEM: ``-div(eps grad u) = 0`` outside the copper, one solve per net, H1 of order ``--order`` on a mesh refined where
the flux's recovery error is large; the energy bounds the capacitance from above and falls with every level.  Needs
NGSolve (not a dependency of this package); the sheet half needs this package.  Run them with an interpreter each:

    <python with ngsolve> experiments/via_capacitance_fem3d.py --part fem --case antipad --out benchmark-results/via_c_fem_antipad.json
    .venv/bin/python experiments/via_capacitance_fem3d.py --part sheet --out benchmark-results/via_c_sheet.json
    .venv/bin/python experiments/via_capacitance_fem3d.py --part merge --merge benchmark-results/via_c_*.json --out <record>.json

``merge`` takes the finite elements to their limit (the energy's error falls as one over the unknowns on these meshes;
``fem_step`` is how far that last step goes) and states every branch against it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EPS0 = 8.8541878128e-12
EPS = 4.3
HALF = 3.0                              # a board is 6 x 6 mm where its case does not say; all lengths here in mm
PAD, BARREL, ANTIPAD, TRACE = 0.3, 0.15, 0.5, 0.3
STACKS = {                              # (layer, lower face, thickness), the slab between the outer foils' inner faces
    "four": ((("F", 1.57, 0.035), ("In1", 1.335, 0.035), ("In2", 0.2, 0.035), ("B", -0.035, 0.035)), (0.0, 1.57)),
    "two": ((("F", 1.41224, 0.07112), ("B", -0.07112, 0.07112)), (0.0, 1.41224)),
    # the LM5145EVM-HD-20A's: thin cores outside, whose copper the prepreg between them flows around
    "power": ((("F", 1.41224, 0.07112), ("In1", 1.18872, 0.07112), ("In2", 0.1524, 0.07112), ("B", -0.07112, 0.07112)), (0.0, 1.41224)),
}
LAMINATES = {                           # (permittivity, thickness) from the bottom up; EPS throughout where there is none
    "power": ((4.8, 0.1524), (4.2, 1.10744), (4.8, 0.1524)),
}


def laminate(stack: str) -> tuple[tuple[float, float], ...]:
    bottom, top = STACKS[stack][1]
    return LAMINATES.get(stack, ((EPS, top - bottom),))


def box(x0, y0, x1, y1):
    return ("box", x0, y0, x1, y1)


def disc(x, y, r):
    return ("disc", x, y, r)


def cases() -> dict[str, dict]:
    """``copper[net][layer] = (added, cut)`` in primitives, and ``vias[net]``: barrels through the whole board."""
    whole = box(-HALF, -HALF, HALF, HALF)
    plane = lambda *holes: ([whole], [disc(x, y, ANTIPAD) for x, y in holes])  # noqa: E731
    here = [(0.0, 0.0)]
    pads = lambda at: ([disc(x, y, PAD) for x, y in at], [])  # noqa: E731
    out = {}
    # a pad on each outer layer, the barrel through two planes
    out["antipad"] = dict(stack="four", vias={"S": here}, copper={
        "S": {"F": pads(here), "B": pads(here)}, "GND": {"In1": plane(*here), "In2": plane(*here)}}, joins={"GND": [(2.5, 2.5)]})
    # a trace changing sides through two planes
    half = TRACE / 2
    out["layer_change"] = dict(stack="four", vias={"S": here}, copper={
        "S": {"F": ([disc(0, 0, PAD), box(-HALF, -half, 0, half)], []), "B": ([disc(0, 0, PAD), box(0, -half, HALF, half)], [])},
        "GND": {"In1": plane(*here), "In2": plane(*here)}}, joins={"GND": [(2.5, 2.5)]})
    # two nets' vias 1 mm apart in a stitched ground pour, two layers
    a, b, stitches = (-0.5, 0.0), (0.5, 0.0), [(x, y) for x in (-2.5, 2.5) for y in (-2.5, 2.5)]
    pour = lambda *cuts: ([whole], [disc(*a, ANTIPAD), disc(*b, ANTIPAD), *cuts])  # noqa: E731
    gap = half + 0.2
    out["neighbours"] = dict(stack="two", vias={"SW": [a], "SENSE": [b], "GND": stitches}, copper={
        "SW": {"F": ([disc(*a, PAD), box(-HALF, -half, a[0], half)], []), "B": pads([a])},
        "SENSE": {"F": pads([b]), "B": ([disc(*b, PAD), box(b[0], -half, HALF, half)], [])},
        "GND": {"F": pour(box(-HALF, -gap, a[0], gap)), "B": pour(box(b[0], -gap, HALF, gap))}}, joins={})
    # a supply pour on two layers over ground on the other two, joined by a 3 x 2 array
    supply = [(x, y) for x in (-1.2, 0.0, 1.2) for y in (-0.6, 0.6)]
    ground = [(-2.4, 2.4), (2.4, -2.4)]
    out["supply_array"] = dict(stack="four", vias={"VIN": supply, "GND": ground}, copper={
        "VIN": {"F": plane(*ground), "In2": plane(*ground)},
        "GND": {"In1": plane(*supply), "B": plane(*supply)}}, joins={})
    # the first and the last on the evaluation board's stackup, whose cores and prepreg differ
    out["antipad_layered"] = dict(out["antipad"], stack="power", copper={k: dict(v) for k, v in out["antipad"]["copper"].items()})
    out["supply_layered"] = dict(out["supply_array"], stack="power", copper={k: dict(v) for k, v in out["supply_array"]["copper"].items()})
    # a power stage of 12 x 12 mm: input, switched node and ground, each on several layers and joined by arrays
    vin = [(x, y) for x in (-4.5, -3.3, -2.1) for y in (-1.2, 0.0, 1.2)]
    sw, gnd = [(4.0, -4.0), (4.0, -2.0)], [(3.5, 3.5), (5.0, 3.5), (3.5, 5.0), (5.0, 5.0), (-5.0, -4.5)]
    clear = lambda *at: [disc(x, y, ANTIPAD) for x, y in at]  # noqa: E731
    out["power_stage"] = dict(stack="power", half=6.0, vias={"VIN": vin, "SW": sw, "GND": gnd}, copper={
        "VIN": {"F": ([box(-6, -6, -0.2, 6)], clear(gnd[-1])), "In2": ([box(-6, -6, 2.0, 6)], clear(gnd[-1]))},
        "SW": {"F": ([box(0.2, -6, 6, 2.0)], []), "B": ([box(2.8, -5.2, 5.2, -0.8)], [])},
        "GND": {"F": ([box(0.2, 2.4, 6, 6), disc(*gnd[-1], PAD)], []), "In1": ([box(-6, -6, 6, 6)], clear(*vin, *sw)),
                "In2": ([box(2.4, -6, 6, 6), disc(*gnd[-1], PAD)], clear(*sw)),
                "B": ([box(-6, -6, 6, 6)], [*clear(*vin), box(2.4, -5.6, 5.6, -0.4)])}}, joins={})
    # the ends of a through barrel carry a pad on the layers its net has no copper on
    for case in out.values():
        for net, at in case["vias"].items():
            for layer in ("F", "B"):
                if layer not in case["copper"][net]:
                    case["copper"][net][layer] = pads(at)
    return out


# ---------------------------------------------------------------- finite elements

def solve_fem(name: str, barrels: bool, order: int, levels: int, unknowns: int, far_mm: float) -> dict:
    import ngsolve as ng
    from netgen.occ import Box, Cylinder, Glue, OCCGeometry, Pnt, X, Y, Z

    case = cases()[name]
    layers, (bottom, top) = STACKS[case["stack"]]
    heights = {layer: (low, thick) for layer, low, thick in layers}
    low, high = min(z for _, z, _ in layers), max(z + t for _, z, t in layers)

    def solid(prim, z, t):
        if prim[0] == "box":
            return Box(Pnt(prim[1], prim[2], z), Pnt(prim[3], prim[4], z + t))
        return Cylinder(Pnt(prim[1], prim[2], z), Z, r=prim[3], h=t)

    copper = {}
    for net, by_layer in case["copper"].items():
        parts = []
        for layer, (added, cut) in by_layer.items():
            z, t = heights[layer]
            shape = solid(added[0], z, t)
            for prim in added[1:]:
                shape = shape + solid(prim, z, t)
            for prim in cut:
                shape = shape - solid(prim, z, t)
            parts.append(shape)
        if barrels:
            parts += [Cylinder(Pnt(x, y, low), Z, r=BARREL, h=high - low) for x, y in case["vias"].get(net, ())]
        whole = parts[0]
        for part in parts[1:]:
            whole = whole + part
        whole.faces.name = net
        copper[net] = whole
    space = Box(Pnt(-far_mm, -far_mm, -far_mm), Pnt(far_mm, far_mm, far_mm))
    space.faces.name = "far"
    # the laminate ends with the copper of a board this size; the sheet model's slab has no end
    slabs, air, z = [], space - Box(Pnt(-far_mm, -far_mm, bottom), Pnt(far_mm, far_mm, top)), bottom
    plies = laminate(case["stack"])
    for index, (_, thick) in enumerate(plies):
        end = top if index + 1 == len(plies) else z + thick
        slab = Box(Pnt(-far_mm, -far_mm, z), Pnt(far_mm, far_mm, end))
        for side in (X, Y):             # its sides alone: its faces are where the outer foils lie
            slab.faces.Min(side).name = slab.faces.Max(side).name = "far"
        for shape in copper.values():
            slab = slab - shape
        slab.mat(f"ply{index}")
        slabs.append(slab)
        z = end
    for shape in copper.values():
        air = air - shape
    air.mat("air")
    started = time.perf_counter()
    mesh = ng.Mesh(OCCGeometry(Glue([*slabs, air])).GenerateMesh(maxh=far_mm / 4, grading=0.35))
    mesh.Curve(order)
    eps = mesh.MaterialCF({"air": 1.0, **{f"ply{index}": value for index, (value, _) in enumerate(plies)}})
    nets, rows = list(copper), []
    with ng.TaskManager():
        for level in range(levels):
            space_h1 = ng.H1(mesh, order=order, dirichlet="|".join([*nets, "far"]))
            u, v = space_h1.TnT()
            form = ng.BilinearForm(eps * ng.grad(u) * ng.grad(v) * ng.dx, symmetric=True, condense=False)
            smoother = ng.Preconditioner(form, "bddc")
            form.Assemble()
            fields = []
            for net in nets:
                field = ng.GridFunction(space_h1)
                field.Set(mesh.BoundaryCF({net: 1.0}, default=0.0), definedon=mesh.Boundaries("|".join([*nets, "far"])))
                rest = field.vec.CreateVector()
                rest.data = -form.mat * field.vec
                solve = ng.solvers.CGSolver(form.mat, smoother.mat, tol=1e-9, maxiter=400)
                field.vec.data += solve * rest
                fields.append(field)
            matrix = np.zeros((len(nets), len(nets)))
            image = fields[0].vec.CreateVector()
            for j, field in enumerate(fields):
                image.data = form.mat * field.vec
                for i, other in enumerate(fields):
                    matrix[i, j] = ng.InnerProduct(other.vec, image) * EPS0 * 1e-3
            rows.append({"unknowns": space_h1.ndof, "elements": mesh.ne, "c_f": (0.5 * (matrix + matrix.T)).tolist(),
                         "seconds": round(time.perf_counter() - started, 1)})
            print(name, "barrels" if barrels else "foils only", json.dumps(rows[-1]), flush=True)
            if level + 1 == levels or space_h1.ndof > unknowns:
                break
            error = np.zeros(mesh.ne)
            recovered = ng.HDiv(mesh, order=order - 1)
            for own, field in enumerate(fields):
                flux = ng.GridFunction(recovered)
                flux.Set(eps * ng.grad(field))
                local = ng.Integrate(1 / eps * ng.InnerProduct(flux - eps * ng.grad(field), flux - eps * ng.grad(field)),
                                     mesh, ng.VOL, element_wise=True)
                error += np.asarray(local.NumPy()) / matrix[own, own]
            worst = np.argsort(error)[::-1]     # the fewest elements that hold half of the squared error
            marked = np.zeros(mesh.ne, dtype=bool)
            marked[worst[: 1 + int(np.searchsorted(np.cumsum(error[worst]), 0.5 * error.sum()))]] = True
            mesh.ngmesh.Elements3D().NumPy()["refine"] = marked
            mesh.Refine()
            mesh.Curve(order)
    return {"case": name, "barrels": barrels, "nets": nets, "order": order, "far_mm": far_mm, "levels": rows}


# ---------------------------------------------------------------- the sheet model

def solve_sheet(name: str, pitch_mm: float, extrapolate: bool, walls: bool = True, averaged: bool = False) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from electrical.sheet_peec import (
        BoardDielectric, DielectricLayer, SheetLayer, SheetMesh, SheetStackup, ViaBarrel, ViaBranch, capacitance_matrix)
    from electrical.sheet_peec.sheet_capacitance import conductor_labels

    case = cases()[name]
    layers, (bottom, top) = STACKS[case["stack"]]
    half = case.get("half", HALF)
    count = int(round(2 * half / pitch_mm))
    samples = 8
    at = -half + (np.arange(count * samples) + 0.5) * pitch_mm / samples
    x, y = np.meshgrid(at, at)

    def covered(prims) -> np.ndarray:
        inside = np.zeros(x.shape, dtype=bool)
        for prim in prims:
            if prim[0] == "box":
                inside |= (x > prim[1]) & (x < prim[3]) & (y > prim[2]) & (y < prim[4])
            else:
                inside |= (x - prim[1]) ** 2 + (y - prim[2]) ** 2 < prim[3] ** 2
        return inside

    names = [layer for layer, _, _ in layers]
    occupancy = np.zeros((len(layers), count, count), dtype=bool)
    owner = np.full(occupancy.shape, -1)
    nets = list(case["copper"])
    for index, net in enumerate(nets):
        for layer, (added, cut) in case["copper"][net].items():
            inside = covered(added) & ~covered(cut) if cut else covered(added)
            cells = inside.reshape(count, samples, count, samples).mean(axis=(1, 3)) >= 0.5
            owner[names.index(layer)][cells] = index
            occupancy[names.index(layer)] |= cells
    vias, barrels = [], []
    for index, net in enumerate(nets):
        for vx, vy in [*case["vias"].get(net, ()), *case["joins"].get(net, ())]:
            row, col = (min(int((v + half) / pitch_mm), count - 1) for v in (vy, vx))
            on = [k for k in range(len(layers)) if owner[k, row, col] == index]
            vias += [ViaBranch(row, col, lower, upper, 1e-3) for upper, lower in zip(on, on[1:])]
            if walls and (vx, vy) in case["vias"].get(net, ()):
                barrels += [ViaBarrel(row, col, names[lower], names[upper], BARREL * 1e-3, (vx + half) * 1e-3, (vy + half) * 1e-3)
                            for upper, lower in zip(on, on[1:])]
    stackup = SheetStackup(tuple(SheetLayer(layer, (z + t / 2) * 1e-3, t * 1e-3, 1.724e-8) for layer, z, t in layers))
    mesh = SheetMesh((count, count), pitch_mm * 1e-3, stackup, occupancy, vias=tuple(vias))
    pieces, labels = conductor_labels(mesh)
    of = {}
    for node, k in mesh.node_index.items():
        of.setdefault(int(labels[k]), nets[owner[node]])
    if pieces != len(nets):
        raise SystemExit(f"{name}: {pieces} pieces of copper for {len(nets)} nets at {pitch_mm} mm")
    started = time.perf_counter()
    dielectric = BoardDielectric.of_layers([DielectricLayer(eps, 0.0, thick * 1e-3) for eps, thick in laminate(case["stack"])], bottom * 1e-3)
    if averaged:
        dielectric = BoardDielectric(dielectric.relative_permittivity, 0.0, bottom * 1e-3, top * 1e-3)
    result = capacitance_matrix(mesh, dielectric, extrapolate=extrapolate, barrels=barrels)
    order = [next(k for k, net in of.items() if net == wanted) for wanted in nets]
    return {"case": name, "pitch_mm": pitch_mm, "extrapolated": extrapolate, "barrels": walls, "averaged": averaged, "nets": nets, "nodes": mesh.node_count,
            "c_f": result.c_f[np.ix_(order, order)].tolist(), "iterations": result.iterations,
            "seconds": round(time.perf_counter() - started, 2)}


# ---------------------------------------------------------------- the two together

CRITERION = 0.05                        # of the capacitance's acceptance (docs/SHEET_CAPACITANCE_RESULTS.json)


def between_nets(c_f) -> np.ndarray:
    """The branches of a board without net charge, in pF."""
    c, ones = np.asarray(c_f), np.ones(len(c_f))
    lift = np.eye(len(c)) - np.outer(ones, ones @ c) / float(ones @ c @ ones)
    return -(lift.T @ c @ lift) * 1e12


def merge(paths: list[Path]) -> dict:
    parts = [json.loads(path.read_text()) for path in paths]
    fem = {(row["case"], row["barrels"]): row for part in parts if part["part"] == "fem" for row in part["rows"]}
    sheet = {(row["case"], row["pitch_mm"], row["extrapolated"], row["barrels"]): between_nets(row["c_f"])
             for part in parts if part["part"] == "sheet" for row in part["rows"] if not row["averaged"]}
    averaged = {(row["case"], row["pitch_mm"], row["extrapolated"]): between_nets(row["c_f"])
                for part in parts if part["part"] == "sheet" for row in part["rows"] if row["averaged"]}
    branches = []
    for case in cases():
        limit, step = {}, {}
        for barrels in (True, False):
            before, last = fem[case, barrels]["levels"][-2:]
            a, b = between_nets(before["c_f"]), between_nets(last["c_f"])
            limit[barrels] = b - (a - b) / (last["unknowns"] / before["unknowns"] - 1.0)
            step[barrels] = b
        nets = fem[case, True]["nets"]
        for i in range(len(nets)):
            for j in range(i + 1, len(nets)):
                whole, foils = limit[True][i, j], limit[False][i, j]
                branches.append({
                    "case": case, "branch": f"{nets[i]} - {nets[j]}", "laminate": laminate(cases()[case]["stack"]), "fem_pf": whole, "fem_step": step[True][i, j] / whole - 1.0,
                    "fem_foils_only_pf": foils, "fem_foils_only_step": step[False][i, j] / foils - 1.0,
                    "carried_by_the_barrels": 1.0 - foils / whole,
                    "sheet": [{"pitch_mm": pitch, "extrapolated": extrapolated, "pf": pf[i, j], "error": pf[i, j] / whole - 1.0,
                               "foils_only_pf": bare[i, j], "foils_only_error": bare[i, j] / whole - 1.0,
                               "error_of_the_grid": bare[i, j] / foils - 1.0,
                               "error_of_the_barrels": (pf[i, j] - bare[i, j]) / (whole - foils) - 1.0,
                               **({"mean_permittivity_pf": averaged[name, pitch, extrapolated][i, j],
                                   "mean_permittivity_error": averaged[name, pitch, extrapolated][i, j] / whole - 1.0}
                                  if (name, pitch, extrapolated) in averaged else {})}
                              for (name, pitch, extrapolated, walls), pf in sheet.items() if walls and name == case
                              for bare in [sheet[name, pitch, extrapolated, False]]]})
    chosen = {b["case"] + ", " + b["branch"]: min((r for r in b["sheet"] if r["extrapolated"]), key=lambda r: r["pitch_mm"]) for b in branches}
    met = {k: bool(abs(r["error"]) <= CRITERION) for k, r in chosen.items()}
    return {"benchmark": "the capacitance around vias: sheet_capacitance against a 3D electrostatic FEM",
            "environment": {kind: [e for k, e in enumerate(found) if e not in found[:k]] for kind in ("fem", "sheet")
                            for found in [[part["environment"] for part in parts if part["part"] == kind]]}, "measured_utc": sorted({p["measured_utc"] for p in parts}),
            "branches": branches, "criterion": CRITERION,
            "decision": {"adopted": all(met.values()), "what": "charge on the walls of via barrels, and the laminate layer by layer",
                         "cells_mm": {k: r["pitch_mm"] for k, r in chosen.items()}, "extrapolated": True,
                         "error": {k: r["error"] for k, r in chosen.items()},
                         "error_without_the_walls": {k: r["foils_only_error"] for k, r in chosen.items()},
                         "error_with_the_mean_permittivity": {k: r["mean_permittivity_error"] for k, r in chosen.items()
                                                              if "mean_permittivity_error" in r},
                         "within_the_criterion": met},
            "fem_levels": [{**row, "levels": [{k: v for k, v in level.items() if k != "seconds"} for level in row["levels"]]} for row in fem.values()]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("fem", "sheet", "merge"), required=True)
    parser.add_argument("--merge", type=Path, nargs="+", default=[], help="the parts' outputs")
    parser.add_argument("--case", choices=tuple(cases()), nargs="+", default=list(cases()))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--levels", type=int, default=12)
    parser.add_argument("--unknowns", type=int, default=600_000, help="stop refining beyond this many")
    parser.add_argument("--far-mm", type=float, default=25.0)
    parser.add_argument("--threads", type=int, default=2, help="of the finite-element solve")
    parser.add_argument("--foils-only", type=int, choices=(0, 1), help="one of the two finite-element solves alone")
    parser.add_argument("--pitch-mm", type=float, nargs="+", default=[0.2, 0.1, 0.05])
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.part == "merge":
        args.out.write_text(json.dumps(merge(args.merge), indent=1) + "\n")
        return
    if args.part == "fem":
        import ngsolve

        ngsolve.SetNumThreads(args.threads)
        rows = [solve_fem(name, barrels, args.order, args.levels, args.unknowns, args.far_mm)
                for name in args.case for barrels in (True, False) if args.foils_only is None or barrels != bool(args.foils_only)]
        versions = {"ngsolve": ngsolve.__version__}
    else:
        rows = [solve_sheet(name, pitch, extrapolate, walls, averaged)
                for name in args.case for pitch in args.pitch_mm for extrapolate in (False, True)
                for walls, averaged in ((True, False), (False, False), (True, True)) if not averaged or len(laminate(cases()[name]["stack"])) > 1]
        versions = {"scipy": __import__("scipy").__version__}
    args.out.write_text(json.dumps({
        "part": args.part, "measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
                        "device": "CPU", "cpu_count": os.cpu_count(), **versions}, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
