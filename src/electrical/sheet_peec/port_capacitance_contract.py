"""The capacitance between the conductors of a port-impedance problem, as parts of its network.

``port-impedance-problem/v1`` states routed copper and its pads; with one more
key it states what the copper is embedded in::

    "dielectric": {"relative_permittivity": 4.3, "loss_tangent": 0.02,
                   "bottom_z_mm": 0.0, "top_z_mm": 1.51}

``bottom_z_mm`` and ``top_z_mm`` bound the laminate, with air on both sides;
left out, it runs from the lowest layer's upper face to the highest layer's
lower face.  Cores and prepregs of different materials are stated from the
bottom up, the height of every inner copper layer counted to the one whose
resin fills it::

    "dielectric": {"layers": [
        {"relative_permittivity": 4.8, "loss_tangent": 0.02, "thickness_mm": 0.15},
        {"relative_permittivity": 4.2, "loss_tangent": 0.02, "thickness_mm": 1.11},
        {"relative_permittivity": 4.8, "loss_tangent": 0.02, "thickness_mm": 0.15}]}

:func:`solve_port_capacitance_problem` gives the capacitance matrix of every
piece of copper (:func:`~electrical.sheet_peec.sheet_capacitance.capacitance_matrix`),
each named after the nets of its pads, and
:meth:`PortCapacitanceResult.parts` the branches a
:class:`~electrical.port_network.BoardNetwork` takes beside the copper's
impedance matrix.

Where the branches hang is a choice.  Alone, the capacitance between two
conductors joins their reference pads: right between nets, wrong within a
loop, whose voltage falls along the copper.  Given the impedance result of the
same problem, solved with ``keep_solutions``, the capacitance is divided
between all the pads by the potentials that solve found
(:func:`~electrical.sheet_peec.sheet_capacitance.pad_weights`), which is right
to first order in it.  Either way the board has to be short against the
wavelength.

A vertical connection that states its barrel (``barrel``, or
``resistance_barrel`` on the cells its wall was laid on) has charge on its
wall (:mod:`~electrical.sheet_peec.sheet_barrel_charge`); one that does not
only joins its foils.  Either ends at the last foil it is said to join, not
at the board's surface.

Copper that carries no port is left floating without net charge; it hands the
field on between its neighbours.  The capacitance does not depend on
frequency.  A cell the copper covers in part (``copper_faces_by_layer``)
counts as covered.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from electrical.port_network import DielectricCapacitance, Part

from .port_impedance_contract import PortImpedanceProblem, PortImpedanceResult, _port_pads
from .sheet_barrel_charge import ViaBarrel
from .sheet_capacitance import SheetCapacitance, capacitance_matrix, conductor_labels, pad_weights
from .sheet_operator import SheetLayer, SheetStackup
from .sheet_peec import SheetMesh, ViaBranch, _conductor_of_layer
from .sheet_ports import _pad_nodes

PORT_CAPACITANCE_RESULT_SCHEMA = "port-capacitance-result/v1"


@dataclass(frozen=True)
class ConductorPads:
    """One piece of copper: the name it goes by, the solve's pads on it and the pad its capacitance hangs on."""

    name: str
    pads: tuple[str, ...]
    reference: str | None
    """The reference pad of its ports; ``None`` for copper without a port, which floats."""


@dataclass(frozen=True)
class PortCapacitanceResult:
    name: str
    conductors: tuple[ConductorPads, ...]
    capacitance: SheetCapacitance
    """Every piece of copper, floating ones included, potentials against infinity."""
    metrics: dict[str, Any] = field(default_factory=dict)
    pads: SheetCapacitance | None = None
    """The same copper divided between its port and reference pads, floating copper beside them."""

    def between_conductors(self) -> SheetCapacitance:
        """The matrix of the conductors with ports: the others floating, and no net charge on the board."""
        return self.capacitance.floating([c.name for c in self.conductors if c.reference is None]).isolated()

    def between_pads(self) -> SheetCapacitance:
        """The matrix of the port and reference pads: floating copper eliminated, no net charge on the board."""
        if self.pads is None:
            raise ValueError("the capacitance was not divided between the pads; solve with the impedance's result")
        ports = {pad for c in self.conductors if c.reference is not None for pad in c.pads}
        return self.pads.floating([name for name in self.pads.names if name not in ports]).isolated()

    def parts(self, prefix: str = "Cpar", minimum_f: float = 0.0) -> tuple[Part, ...]:
        """The branches of the capacitance for a ``BoardNetwork``.

        One per pair of pads where the capacitance was divided between them,
        else one per pair of conductors with ports, between their reference
        pads.  ``minimum_f`` leaves out the branches smaller than it.
        Between pads some are negative, and only all of them together are a
        capacitance: leaving out the small ones is an approximation.
        """
        if self.pads is not None:
            matrix = self.between_pads()
            return tuple(
                Part(f"{prefix}:{a}|{b}", a, b, DielectricCapacitance(-float(matrix.c_f[i, j]), -float(matrix.loss_f[i, j])))
                for i, a in enumerate(matrix.names) for j, b in enumerate(matrix.names)
                if i < j and abs(matrix.c_f[i, j]) > max(0.0, float(minimum_f))
            )
        matrix = self.between_conductors()
        reference = {c.name: c.reference for c in self.conductors}
        parts = []
        for i, first in enumerate(matrix.names):
            for j, second in enumerate(matrix.names[i + 1 :], start=i + 1):
                capacitance = -float(matrix.c_f[i, j])
                if capacitance <= max(0.0, float(minimum_f)):
                    continue
                parts.append(Part(
                    f"{prefix}:{first}|{second}", str(reference[first]), str(reference[second]),
                    DielectricCapacitance(capacitance, -float(matrix.loss_f[i, j])),
                ))
        return tuple(parts)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema": PORT_CAPACITANCE_RESULT_SCHEMA,
            "name": self.name,
            "conductors": [{"name": c.name, "pads": list(c.pads), "reference": c.reference} for c in self.conductors],
            "c_f": self.capacitance.c_f.tolist(),
            "loss_f": self.capacitance.loss_f.tolist(),
            "between_pads": None if self.pads is None else {
                "names": list(self.pads.names), "c_f": self.pads.c_f.tolist(), "loss_f": self.pads.loss_f.tolist()},
            "metrics": self.metrics,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PortCapacitanceResult":
        if str(value.get("schema") or "") != PORT_CAPACITANCE_RESULT_SCHEMA:
            raise ValueError(f"unsupported port-capacitance result schema: {value.get('schema')}")
        conductors = tuple(
            ConductorPads(str(c["name"]), tuple(str(p) for p in c["pads"]), None if c["reference"] is None else str(c["reference"]))
            for c in value["conductors"]
        )
        c, loss = np.asarray(value["c_f"], dtype=float), np.asarray(value["loss_f"], dtype=float)
        if c.shape != (len(conductors),) * 2 or loss.shape != c.shape:
            raise ValueError("a capacitance matrix does not match the conductors")
        divided = value.get("between_pads")
        pads = None if divided is None else SheetCapacitance(
            tuple(str(n) for n in divided["names"]), np.asarray(divided["c_f"], dtype=float), np.asarray(divided["loss_f"], dtype=float))
        return cls(str(value["name"]), conductors, SheetCapacitance(tuple(k.name for k in conductors), c, loss),
                   dict(value.get("metrics") or {}), pads)


def _conductor_mesh(problem: PortImpedanceProblem) -> SheetMesh:
    """The copper as one sheet per layer: which cells are one conductor is all that is read off it."""
    index = {layer.name: k for k, layer in enumerate(problem.layers)}
    stackup = SheetStackup(tuple(
        SheetLayer(layer.name, layer.center_z_mm * 1e-3, layer.thickness_mm * 1e-3, layer.resistivity_ohm_m)
        for layer in problem.layers
    ))
    shape = (problem.rows, problem.columns)
    occupancy = np.zeros((len(stackup), *shape), dtype=bool)
    for name, cells in problem.copper_by_layer.items():
        for x, y in cells:
            occupancy[index[name], y, x] = True
    region = None
    if problem.cell_regions:
        region = np.zeros(occupancy.shape, dtype=np.int64)
        for name, items in problem.cell_regions.items():
            for (x, y), number in items.items():
                region[index[name], y, x] = int(number)
    vias = tuple(
        ViaBranch(y, x, index[segment.lower_layer], index[segment.upper_layer], segment.resistance_ohm)
        for _, (x, y), segment in problem.vertical_segments
    )
    pitch = None if problem.pitch_mm is None else problem.pitch_mm * 1e-3
    return SheetMesh(shape, pitch, stackup, occupancy, vias=vias, grid=problem.grid, region=region)


def _barrels(problem: PortImpedanceProblem) -> tuple[ViaBarrel, ...]:
    """The barrels the vertical connections state, whose walls carry charge.

    ``barrel`` is one on its cell.  ``resistance_barrel`` is one the front end
    laid on several cells under one name: its axis is their mean, weighted by
    the share of the wall each carries.
    """
    pitch = float(problem.pitch_mm)  # type: ignore[arg-type]
    walls: dict[tuple, list[list[tuple[int, int, float]]]] = {}
    for number, (name, (x, y), segment) in enumerate(problem.vertical_segments):
        outer = segment.skin_outer_diameter_mm
        if outer is None:
            continue
        single = segment.barrel_outer_diameter_mm is not None or not name
        found = walls.setdefault((number if single else name, segment.upper_layer, segment.lower_layer, outer), [])
        for cells in found:                                     # a name used again elsewhere is another barrel
            if math.hypot(x - cells[0][0], y - cells[0][1]) * pitch <= outer + 1.5 * pitch:
                cells.append((x, y, 1.0 / segment.resistance_ohm))
                break
        else:
            found.append([(x, y, 1.0 / segment.resistance_ohm)])
    barrels = []
    for (_, upper, lower, outer), found in walls.items():
        for cells in found:
            total = math.fsum(share for _, _, share in cells)
            cx, cy = (math.fsum(cell[k] * cell[2] for cell in cells) / total for k in (0, 1))
            x, y, _ = min(cells, key=lambda cell: math.hypot(cell[0] - cx, cell[1] - cy))
            barrels.append(ViaBarrel(y, x, lower, upper, 0.5e-3 * outer, (cx + 0.5) * pitch * 1e-3, (cy + 0.5) * pitch * 1e-3))
    return tuple(barrels)


def _through_other_copper(mesh: SheetMesh, barrels: tuple[ViaBarrel, ...]) -> int:
    """How many barrels pass a foil whose cell there belongs to other copper: a hole around them finer than the cells."""
    _, labels = conductor_labels(mesh)
    names = [layer.name for layer in mesh.stackup.layers]
    heights = [layer.z_m for layer in mesh.stackup.layers]
    count = 0
    for barrel in barrels:
        low, high = sorted((names.index(barrel.lower_foil), names.index(barrel.upper_foil)), key=lambda k: heights[k])
        own = labels[mesh.node_index[(low, barrel.row, barrel.col)]]
        passed = (mesh.node_index.get((k, barrel.row, barrel.col)) for k in range(len(names)) if heights[low] < heights[k] < heights[high])
        count += any(node is not None and labels[node] != own for node in passed)
    return count


def _name_conductors(problem: PortImpedanceProblem, mesh: SheetMesh) -> tuple[ConductorPads, ...]:
    index = {layer.name: k for k, layer in enumerate(problem.layers)}
    count, labels = conductor_labels(mesh)
    stated = {pad.name: pad for pad in problem.pads}
    ports = problem.port_groups()
    pads: list[list[str]] = [[] for _ in range(count)]
    nets: list[list[str]] = [[] for _ in range(count)]
    references: list[list[str]] = [[] for _ in range(count)]
    for group, members in problem.pad_groups().items():
        cells = [cell for name in members for cell in stated[name].cells]
        on = sorted({int(labels[mesh.node_index[(index[layer], y, x)]]) for layer, x, y in cells})
        if len(on) != 1:
            raise ValueError(f"pad {group} covers {len(on)} pieces of copper that nothing joins")
        pads[on[0]].append(group)
        for name in members:
            net = stated[name].net
            if net is not None and net not in nets[on[0]]:
                nets[on[0]].append(net)
        reference = ports.get(group, group if group in ports.values() else None)
        if reference is not None and reference not in references[on[0]]:
            references[on[0]].append(reference)
    named, used = [], {}
    for k in range(count):
        if len(references[k]) > 1:
            raise ValueError(f"one piece of copper has several reference pads: {references[k]}")
        name = "+".join(nets[k]) or (pads[k][0] if pads[k] else "floating")
        used[name] = used.get(name, 0) + 1
        named.append(ConductorPads(name if used[name] == 1 else f"{name}#{used[name]}", tuple(pads[k]),
                                   references[k][0] if references[k] else None))
    return tuple(named)


def _pad_distributions(
    problem: PortImpedanceProblem, impedance: PortImpedanceResult, base: SheetMesh, conductors: tuple[ConductorPads, ...],
) -> tuple[SheetMesh, tuple[str, ...], np.ndarray, np.ndarray, float]:
    """The potentials of the impedance's own mesh that divide its charge between the pads.

    ``(mesh, names, potentials, conductor of each column, frequency)``: the
    pads' weights at the highest solved frequency, and 1 V on every piece of
    copper without a port.
    """
    if impedance.meshes is None or impedance.impedances[-1].solutions is None:
        raise ValueError("the impedance's solutions were not kept; solve with keep_solutions=True")
    if dict(impedance.references) != problem.port_groups():
        raise ValueError("the impedance is not of this problem's ports")
    solved, mesh = impedance.impedances[-1], impedance.meshes[-1]
    if not all(solved.converged):
        raise ValueError(f"the impedance did not converge at {solved.frequency_hz:g} Hz, which the pads' weights come from")
    layers: dict[str, list[int]] = {}
    for index, layer in enumerate(mesh.stackup.layers):
        layers.setdefault(_conductor_of_layer(layer.name), []).append(index)
    pads = {pad.name: _pad_nodes(mesh, pad) for pad in _port_pads(problem, {name: tuple(on) for name, on in layers.items()})}
    names, weights = pad_weights(mesh, solved, pads)
    # the conductors of that mesh by the names the copper was given on its own
    count, labels = conductor_labels(mesh)
    _, base_labels = conductor_labels(base)
    base_layer = {layer.name: index for index, layer in enumerate(base.stackup.layers)}
    a_cell_of = {int(labels[node]): cell for cell, node in mesh.node_index.items()}
    piece = []
    for k in range(count):
        layer, row, col = a_cell_of[k]
        name = _conductor_of_layer(mesh.stackup.layers[layer].name)
        piece.append(int(base_labels[base.node_index[(base_layer[name], row, col)]]))
    if sorted(piece) != list(range(len(conductors))):
        raise ValueError("the impedance is not of this problem's copper")
    floating = [k for k in range(count) if conductors[piece[k]].reference is None]
    of = [piece[labels[pads[name][0]]] for name in names] + [piece[k] for k in floating]
    potentials = np.column_stack([weights, *((labels == k).astype(float) for k in floating)])
    return (mesh, (*names, *(f"floating:{conductors[piece[k]].name}" for k in floating)), potentials,
            np.asarray(of, dtype=np.int64), solved.frequency_hz)


def solve_port_capacitance_problem(
    value: Mapping[str, Any] | PortImpedanceProblem,
    settings: Mapping[str, Any] | None = None,
    *,
    impedance: PortImpedanceResult | None = None,
) -> PortCapacitanceResult:
    """The capacitance matrix of the copper of ``port-impedance-problem/v1`` with a ``dielectric``.

    ``impedance`` (the same problem's ``solve_port_impedance_problem`` with
    ``keep_solutions=True``) divides the capacitance between the pads, by the
    copper's potentials at the highest frequency solved; the matrix itself
    stays independent of frequency.  That frequency should have the
    inductance above the resistance, a few megahertz for 35 um copper.

    Settings: ``capacitance_tolerance`` (1e-5, the part of ``sqrt(C_ii C_jj)``
    an entry may still be off when the solve ends), ``capacitance_iterations``
    (500), ``capacitance_refinement`` (1, the charge cells along a mesh cell)
    and ``capacitance_extrapolate`` (true: the limit of that charge grid and
    one twice as fine).  Other keys are the impedance solve's and are not read.
    """
    settings = dict(settings or {})
    problem = value if isinstance(value, PortImpedanceProblem) else PortImpedanceProblem.from_mapping(value)
    if problem.dielectric is None:
        raise ValueError("the capacitance needs the problem's dielectric")
    started = time.perf_counter()
    mesh = _conductor_mesh(problem)
    conductors = _name_conductors(problem, mesh)
    refinement = int(settings.get("capacitance_refinement", 1))
    extrapolate = bool(settings.get("capacitance_extrapolate", True))
    options: dict[str, Any] = {
        "tolerance": float(settings.get("capacitance_tolerance", 1e-5)),
        "max_iterations": int(settings.get("capacitance_iterations", 500)),
        "refinement": refinement, "extrapolate": extrapolate,
        "barrels": _barrels(problem) if mesh.grid.is_uniform else (),    # any other grid is refused below
    }
    pads, frequency = None, None
    if impedance is None:
        matrix = capacitance_matrix(mesh, problem.dielectric, **options).named([c.name for c in conductors])
    else:
        solved_mesh, names, potentials, of, frequency = _pad_distributions(problem, impedance, mesh, conductors)
        pads = capacitance_matrix(solved_mesh, problem.dielectric, potentials=potentials, names=names, **options)
        # the weights over a conductor sum to one, so its pads' columns sum to the conductor's own
        gather = (of[:, None] == np.arange(len(conductors))).astype(float)
        matrix = SheetCapacitance(tuple(c.name for c in conductors), gather.T @ pads.c_f @ gather, gather.T @ pads.loss_f @ gather,
                                  pads.iterations, pads.residual)
    dielectric = problem.dielectric
    return PortCapacitanceResult(problem.name, conductors, matrix, {
        "nodes": int(mesh.node_count),
        "refinement": refinement,
        "extrapolated": extrapolate,
        "iterations": matrix.iterations,
        "residual": matrix.residual,
        "charged_barrels": len(options["barrels"]),
        "barrels_through_other_copper": _through_other_copper(mesh, options["barrels"]),
        "vertical_segments_without_barrel": sum(s.skin_outer_diameter_mm is None for _, _, s in problem.vertical_segments),
        "partly_covered_cells_taken_whole": problem.copper_faces is not None,
        "dielectric": {
            "relative_permittivity": dielectric.relative_permittivity,
            "loss_tangent": dielectric.loss_tangent,
            "bottom_z_mm": None if dielectric.bottom_z_m is None else dielectric.bottom_z_m * 1e3,
            "top_z_mm": None if dielectric.top_z_m is None else dielectric.top_z_m * 1e3,
            "layers": [{"relative_permittivity": layer.relative_permittivity, "loss_tangent": layer.loss_tangent,
                        "thickness_mm": layer.thickness_m * 1e3} for layer in dielectric.layers],
        },
        "divided_between_pads_at_hz": frequency,
        "seconds": time.perf_counter() - started,
    }, pads)


__all__ = ["PORT_CAPACITANCE_RESULT_SCHEMA", "ConductorPads", "PortCapacitanceResult", "solve_port_capacitance_problem"]
