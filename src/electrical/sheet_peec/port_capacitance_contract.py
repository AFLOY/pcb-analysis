"""The capacitance between the conductors of a port-impedance problem, as parts of its network.

``port-impedance-problem/v1`` states routed copper and its pads; with one more
key it states what the copper is embedded in::

    "dielectric": {"relative_permittivity": 4.3, "loss_tangent": 0.02,
                   "bottom_z_mm": 0.0, "top_z_mm": 1.51}

``bottom_z_mm`` and ``top_z_mm`` bound the laminate, with air on both sides;
left out, it runs from the lowest layer's upper face to the highest layer's
lower face.

:func:`solve_port_capacitance_problem` gives the capacitance matrix of every
piece of copper (:func:`~electrical.sheet_peec.sheet_capacitance.capacitance_matrix`),
each named after the nets of its pads, and
:meth:`PortCapacitanceResult.parts` the branches a
:class:`~electrical.port_network.BoardNetwork` takes beside the copper's
impedance matrix.  The branches are lumped: each joins the reference pads of
two conductors, so a conductor's own voltage drop does not act on them, and
the board has to be short against the wavelength.

Copper that carries no port is left floating without net charge; it hands the
field on between its neighbours.  The capacitance does not depend on
frequency.  A cell the copper covers in part (``copper_faces_by_layer``)
counts as covered.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from electrical.port_network import DielectricCapacitance, Part

from .port_impedance_contract import PortImpedanceProblem
from .sheet_capacitance import SheetCapacitance, capacitance_matrix, conductor_labels
from .sheet_operator import SheetLayer, SheetStackup
from .sheet_peec import SheetMesh, ViaBranch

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

    def between_conductors(self) -> SheetCapacitance:
        """The matrix of the conductors with ports: the others floating, and no net charge on the board."""
        return self.capacitance.floating([c.name for c in self.conductors if c.reference is None]).isolated()

    def parts(self, prefix: str = "Cpar", minimum_f: float = 0.0) -> tuple[Part, ...]:
        """One branch per pair of conductors with ports, between their reference pads.

        ``minimum_f`` leaves out the branches below it.
        """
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
        return cls(str(value["name"]), conductors, SheetCapacitance(tuple(k.name for k in conductors), c, loss),
                   dict(value.get("metrics") or {}))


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


def solve_port_capacitance_problem(
    value: Mapping[str, Any] | PortImpedanceProblem, settings: Mapping[str, Any] | None = None
) -> PortCapacitanceResult:
    """The capacitance matrix of the copper of ``port-impedance-problem/v1`` with a ``dielectric``.

    Settings: ``capacitance_tolerance`` (1e-8), ``capacitance_iterations``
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
    matrix = capacitance_matrix(
        mesh, problem.dielectric,
        tolerance=float(settings.get("capacitance_tolerance", 1e-8)),
        max_iterations=int(settings.get("capacitance_iterations", 500)),
        refinement=refinement, extrapolate=extrapolate,
    ).named([c.name for c in conductors])
    dielectric = problem.dielectric
    return PortCapacitanceResult(problem.name, conductors, matrix, {
        "nodes": int(mesh.node_count),
        "refinement": refinement,
        "extrapolated": extrapolate,
        "iterations": matrix.iterations,
        "residual": matrix.residual,
        "partly_covered_cells_taken_whole": problem.copper_faces is not None,
        "dielectric": {
            "relative_permittivity": dielectric.relative_permittivity,
            "loss_tangent": dielectric.loss_tangent,
            "bottom_z_mm": None if dielectric.bottom_z_m is None else dielectric.bottom_z_m * 1e3,
            "top_z_mm": None if dielectric.top_z_m is None else dielectric.top_z_m * 1e3,
        },
        "seconds": time.perf_counter() - started,
    })


__all__ = ["PORT_CAPACITANCE_RESULT_SCHEMA", "ConductorPads", "PortCapacitanceResult", "solve_port_capacitance_problem"]
