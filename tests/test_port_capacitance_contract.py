"""The capacitance between the conductors of a port-impedance problem, and its branches in the board network."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from electrical.port_network import BoardNetwork, CurrentSource, DielectricCapacitance, Part, SeriesRLC, VoltageSource
from electrical.sheet_peec import (
    BoardDielectric,
    PortCapacitanceResult,
    PortImpedanceProblem,
    SheetLayer,
    SheetMesh,
    SheetStackup,
    capacitance_matrix,
    solve_port_capacitance_problem,
    solve_port_impedance_problem,
)

PITCH_MM, COPPER_MM, GAP_MM, RHO = 0.2, 0.035, 0.2, 1.724e-8
ROWS, COLUMNS = 16, 24
FR4 = {"relative_permittivity": 4.3, "loss_tangent": 0.02}
TRACES = {"SW": range(1, 5), "island": range(7, 9), "SENSE": range(11, 15)}


def _cells(rows, columns=range(2, 22)):
    return [{"x": x, "y": y} for y in rows for x in columns]


def _pad(net: str, end: str, layer: str, rows, column: int) -> dict:
    return {"name": f"{net}.{end}", "part": end, "net": net, "cells": [{"layer": layer, "x": column, "y": y} for y in rows]}


def _problem(**changes) -> dict:
    """SW and SENSE side by side on F.Cu, an island without a pad between them, over a GND plane."""
    pads = []
    for net in ("SW", "SENSE"):
        pads += [_pad(net, "near", "F.Cu", TRACES[net], 2), _pad(net, "far", "F.Cu", TRACES[net], 21)]
    pads += [_pad("GND", "near", "B.Cu", range(1, 15), 2), _pad("GND", "far", "B.Cu", range(1, 15), 21)]
    problem = {
        "schema": "port-impedance-problem/v1",
        "name": "traces",
        "grid": {"rows": ROWS, "columns": COLUMNS, "pitch_mm": PITCH_MM},
        "layers": [
            {"name": "F.Cu", "order": 0, "center_z_mm": GAP_MM + COPPER_MM, "thickness_mm": COPPER_MM, "resistivity_ohm_m": RHO},
            {"name": "B.Cu", "order": 1, "center_z_mm": 0.0, "thickness_mm": COPPER_MM, "resistivity_ohm_m": RHO},
        ],
        "copper_by_layer": {"F.Cu": [c for rows in TRACES.values() for c in _cells(rows)], "B.Cu": _cells(range(ROWS), range(COLUMNS))},
        "vertical_connections": [],
        "frequencies_hz": [1e6],
        "pads": pads,
        "ports": [{"pad": f"{net}.near", "reference": f"{net}.far"} for net in ("SW", "SENSE", "GND")],
        "dielectric": dict(FR4),
    }
    problem.update(changes)
    return problem


def test_the_contract_gives_the_matrix_of_the_same_copper_built_by_hand() -> None:
    result = solve_port_capacitance_problem(_problem())
    assert [(c.name, c.reference) for c in result.conductors] == [
        ("SW", "SW.far"), ("floating", None), ("SENSE", "SENSE.far"), ("GND", "GND.far")]
    assert result.conductors[0].pads == ("SW.near", "SW.far")
    stackup = SheetStackup((SheetLayer("F.Cu", (GAP_MM + COPPER_MM) * 1e-3, COPPER_MM * 1e-3), SheetLayer("B.Cu", 0.0, COPPER_MM * 1e-3)))
    occupancy = np.zeros((2, ROWS, COLUMNS), dtype=bool)
    occupancy[1] = True
    for rows in TRACES.values():
        occupancy[0, rows, 2:22] = True
    mesh = SheetMesh((ROWS, COLUMNS), PITCH_MM * 1e-3, stackup, occupancy)
    slab = BoardDielectric.between_outer_copper(stackup, 4.3, 0.02)
    direct = capacitance_matrix(mesh, slab, extrapolate=True)
    np.testing.assert_allclose(result.capacitance.c_f, direct.c_f, rtol=1e-9)
    np.testing.assert_allclose(result.capacitance.loss_f, direct.loss_f, rtol=1e-9)
    plain = solve_port_capacitance_problem(_problem(), {"capacitance_extrapolate": False})
    np.testing.assert_allclose(plain.capacitance.c_f, capacitance_matrix(mesh, slab).c_f, rtol=1e-9)
    between = result.between_conductors()
    assert between.names == ("SW", "SENSE", "GND")
    np.testing.assert_allclose(between.c_f, direct.named(("SW", "floating", "SENSE", "GND")).floating(["floating"]).isolated().c_f, rtol=1e-9)


def test_the_result_survives_json() -> None:
    result = solve_port_capacitance_problem(_problem())
    again = PortCapacitanceResult.from_mapping(json.loads(json.dumps(result.to_mapping())))
    assert again.conductors == result.conductors and again.metrics == result.metrics
    np.testing.assert_array_equal(again.capacitance.c_f, result.capacitance.c_f)
    assert again.parts() == result.parts()
    with pytest.raises(ValueError, match="schema"):
        PortCapacitanceResult.from_mapping({"schema": "x"})


def test_the_branches_divide_a_switched_voltage_onto_a_quiet_trace() -> None:
    capacitance = solve_port_capacitance_problem(_problem())
    parts = capacitance.parts()
    assert {(p.a, p.b) for p in parts} == {("SW.far", "SENSE.far"), ("SW.far", "GND.far"), ("SENSE.far", "GND.far")}
    copper = solve_port_impedance_problem(_problem(), {"maximum_filaments": 1, "edge_strands": False}).impedances
    f, load = 1e6, 50e3
    network = BoardNetwork(
        copper, [*parts, Part("R", "SENSE.far", "GND.far", SeriesRLC(load))], ground="GND.far",
        voltage_sources=[VoltageSource("Vsw", "SW.far", "GND.far", {f: 1.0})])
    solved = network.solve(f)
    matrix = capacitance.between_conductors()
    omega = 2.0 * math.pi * f
    admittance = {(a, b): omega * complex(-matrix.loss_f[i, j], -matrix.c_f[i, j])
                  for i, a in enumerate(matrix.names) for j, b in enumerate(matrix.names) if i != j}
    quiet = admittance["SW", "SENSE"] / (admittance["SW", "SENSE"] + admittance["SENSE", "GND"] + 1.0 / load)
    # the network adds the branches (1e-8 S here) to the copper's admittance (1e3 S): digits go there
    assert solved.pad_voltage_v["SENSE.far"] == pytest.approx(quiet, rel=1e-7)
    assert abs(quiet) > 1e-3
    coupled = solved.part_current_a["Cpar:SW|GND"]
    assert coupled == pytest.approx(admittance["SW", "GND"], rel=1e-7)
    # without the branches the quiet conductor has no path to ground but its resistor, and nothing drives it
    alone = BoardNetwork(copper, [Part("R", "SENSE.far", "GND.far", SeriesRLC(load))], ground="GND.far",
                         voltage_sources=[VoltageSource("Vsw", "SW.far", "GND.far", {f: 1.0})]).solve(f)
    assert abs(alone.pad_voltage_v["SENSE.far"]) < 1e-9


def test_nets_nothing_else_ties_down_are_held_by_their_capacitance() -> None:
    f, current = 1e6, 1e-3
    copper = solve_port_impedance_problem(_problem(), {"maximum_filaments": 1, "edge_strands": False}).impedances
    capacitance = solve_port_capacitance_problem(_problem())
    solved = BoardNetwork(copper, capacitance.parts(), ground="GND.far",
                          current_sources=[CurrentSource("I", "GND.far", "SW.far", {f: current})]).solve(f)
    matrix = capacitance.between_conductors()
    assert matrix.names[2] == "GND"
    held = 2.0 * math.pi * f * (matrix.loss_f + 1j * matrix.c_f)[:2, :2]
    by_hand = np.linalg.solve(held, [current, 0.0])
    np.testing.assert_allclose([solved.pad_voltage_v["SW.far"], solved.pad_voltage_v["SENSE.far"]], by_hand, rtol=1e-6)
    assert np.linalg.eigvalsh(matrix.loss_f[:2, :2]).min() > 0.0            # the branches together dissipate


def test_a_small_branch_can_be_left_out_and_a_branch_has_to_be_a_capacitance() -> None:
    result = solve_port_capacitance_problem(_problem())
    coupling = result.between_conductors().between("SW", "SENSE")
    kept = result.parts(prefix="X", minimum_f=1.01 * coupling)
    assert [p.name for p in kept] == ["X:SW|GND", "X:SENSE|GND"]
    assert DielectricCapacitance(1e-12, 2e-14).impedance(1e9) == pytest.approx(1.0 / complex(2e-5, 1e-3))
    with pytest.raises(ValueError, match="positive"):
        DielectricCapacitance(0.0)


def test_vias_regions_and_an_explicit_slab() -> None:
    problem = _problem(vertical_connections=[{"name": "v", "cell": {"x": 5, "y": 12}, "segments": [
        {"upper_layer": "F.Cu", "lower_layer": "B.Cu", "resistance_ohm": 1e-3, "length_mm": GAP_MM}]}])
    problem["ports"] = [{"pad": "SW.near", "reference": "SW.far"}, {"pad": "GND.near", "reference": "GND.far"}]
    joined = solve_port_capacitance_problem(problem)
    assert [c.name for c in joined.conductors] == ["SW", "floating", "SENSE+GND"]
    # two pours with no gap between them on the grid, kept apart by their regions
    halves = _problem(cell_regions={"B.Cu": [{"x": x, "y": y, "region": 1 + (x > 11)} for y in range(ROWS) for x in range(COLUMNS)]})
    halves["ports"] = halves["ports"][:2]
    assert [c.name for c in solve_port_capacitance_problem(halves).conductors] == ["SW", "floating", "SENSE", "GND", "GND#2"]
    stated = solve_port_capacitance_problem(_problem(dielectric={**FR4, "bottom_z_mm": COPPER_MM / 2, "top_z_mm": GAP_MM + COPPER_MM / 2}))
    np.testing.assert_allclose(stated.capacitance.c_f, solve_port_capacitance_problem(_problem()).capacitance.c_f, rtol=1e-9)
    thicker = solve_port_capacitance_problem(_problem(dielectric={**FR4, "bottom_z_mm": -1.0, "top_z_mm": GAP_MM + COPPER_MM / 2}))
    assert thicker.capacitance.c_f[3, 3] > stated.capacitance.c_f[3, 3]


def test_what_the_contract_refuses() -> None:
    def fails(match: str, problem: dict) -> None:
        with pytest.raises(ValueError, match=match):
            solve_port_capacitance_problem(problem)

    fails("needs the problem's dielectric", {k: v for k, v in _problem().items() if k != "dielectric"})
    fails("not \\['epsilon_r'\\]", _problem(dielectric={"epsilon_r": 4.3}))
    fails("needs its relative_permittivity", _problem(dielectric={"loss_tangent": 0.02}))
    fails("both its bottom and its top", _problem(dielectric={**FR4, "top_z_mm": 0.2}))
    split = _problem()
    split["pads"][1]["cells"].append({"layer": "B.Cu", "x": 21, "y": 1})
    fails("2 pieces of copper", split)
    several = _problem()
    several["pads"].append(_pad("SW", "middle", "F.Cu", TRACES["SW"], 11))
    several["pads"].append(_pad("SW", "third", "F.Cu", TRACES["SW"], 8))
    several["ports"].append({"pad": "SW.middle", "reference": "SW.third"})
    fails("several reference pads", several)
    # the impedance solve parses the dielectric and does not use it
    assert PortImpedanceProblem.from_mapping(_problem()).dielectric == BoardDielectric(
        4.3, 0.02, 0.5e-3 * COPPER_MM, (GAP_MM + COPPER_MM) * 1e-3 - 0.5e-3 * COPPER_MM)
