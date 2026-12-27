"""The capacitance between the conductors of a port-impedance problem, and its branches in the board network."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from electrical.port_network import BoardNetwork, CurrentSource, Part, SeriesRLC, VoltageSource
from electrical.sheet_peec import (
    BoardDielectric,
    PortCapacitanceResult,
    PortImpedanceProblem,
    SheetInductanceOperator,
    SheetLayer,
    SheetMesh,
    SheetStackup,
    capacitance_matrix,
    solve_port_capacitance_problem,
    solve_port_impedance_problem,
)

from electrical.sheet_peec.sheet_capacitance import ChargeCells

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


def _apart(matrix: np.ndarray, reference: np.ndarray) -> float:
    """The largest difference of two symmetric matrices over the reference's ``sqrt(M_ii M_jj)``."""
    size = np.sqrt(np.diag(reference))
    return float((np.abs(matrix - reference) / np.outer(size, size)).max())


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
    direct = capacitance_matrix(mesh, slab, extrapolate=True, tolerance=1e-5)
    np.testing.assert_allclose(result.capacitance.c_f, direct.c_f, rtol=1e-9)
    np.testing.assert_allclose(result.capacitance.loss_f, direct.loss_f, rtol=1e-9)
    plain = solve_port_capacitance_problem(_problem(), {"capacitance_extrapolate": False})
    np.testing.assert_allclose(plain.capacitance.c_f, capacitance_matrix(mesh, slab, tolerance=1e-5).c_f, rtol=1e-9)
    # the tolerance is the matrix's, of sqrt(C_ii C_jj); the loss is first order in the charges
    converged = capacitance_matrix(mesh, slab, extrapolate=True, tolerance=1e-10)
    assert _apart(direct.c_f, converged.c_f) < 1e-5 and _apart(direct.loss_f, converged.loss_f) < 1e-3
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


def test_a_small_branch_can_be_left_out() -> None:
    result = solve_port_capacitance_problem(_problem())
    coupling = result.between_conductors().between("SW", "SENSE")
    kept = result.parts(prefix="X", minimum_f=1.01 * coupling)
    assert [p.name for p in kept] == ["X:SW|GND", "X:SENSE|GND"]


def _with_charge_in_the_solve(frequency_hz: float) -> tuple[tuple[str, ...], np.ndarray]:
    """The admittance between the pads of ``_problem()`` with the charge an unknown of the AC solve, dense:
    ``Z I = A V``, ``A^T I + j omega C V = I_src``, on one sheet per foil.  What dividing the capacitance approximates."""
    stackup = SheetStackup((SheetLayer("F.Cu", (GAP_MM + COPPER_MM) * 1e-3, COPPER_MM * 1e-3, RHO), SheetLayer("B.Cu", 0.0, COPPER_MM * 1e-3, RHO)))
    occupancy = np.zeros((2, ROWS, COLUMNS), dtype=bool)
    occupancy[1] = True
    for rows in TRACES.values():
        occupancy[0, rows, 2:22] = True
    mesh = SheetMesh((ROWS, COLUMNS), PITCH_MM * 1e-3, stackup, occupancy)
    operator = SheetInductanceOperator(mesh.shape, mesh.pitch_m, stackup)
    inductance = np.stack([mesh.gather(*operator.apply(*mesh.scatter(unit))).real for unit in np.eye(mesh.branch_count)], axis=1)
    slab = BoardDielectric.between_outer_copper(stackup, **{"relative_permittivity": 4.3, "loss_tangent": 0.0})
    cells = np.eye(mesh.node_count)
    capacitance = np.column_stack([
        capacitance_matrix(mesh, slab, potentials=cells[:, k : k + 160], tolerance=1e-8, keep_charge=True).charge
        for k in range(0, mesh.node_count, 160)])
    places = ChargeCells.of_mesh(mesh)
    at_nodes = np.zeros((mesh.node_count, mesh.node_count))
    np.add.at(at_nodes, places.node, capacitance)
    omega = 2.0 * math.pi * frequency_hz
    incidence = mesh.incidence().toarray()
    # the impedance solve leaves copper without a pad out: here too the island is one potential and carries no eddy current
    island = np.abs(incidence[:, [mesh.node_index[(0, r, c)] for r in TRACES["island"] for c in range(2, 22)]]).sum(axis=1) > 0
    inductance[island] = inductance[:, island] = 0.0
    admittance = incidence.T @ np.linalg.solve(np.diag(mesh.resistances()) + 1j * omega * inductance, incidence)
    names, spread = [], []
    for pad in _problem()["pads"]:
        names.append(pad["name"])
        column = np.zeros(mesh.node_count)
        column[[mesh.node_index[(0 if c["layer"] == "F.Cu" else 1, c["y"], c["x"])] for c in pad["cells"]]] = 1.0 / len(pad["cells"])
        spread.append(column)
    spread = np.stack(spread, axis=1)
    # driven from pad to pad: the board stands free, and what enters it leaves it
    drive = spread[:, 1:] - spread[:, :1]
    between = np.linalg.inv(drive.T @ np.linalg.solve(admittance + 1j * omega * at_nodes, drive))
    to_pads = np.vstack([-np.ones(len(names) - 1), np.eye(len(names) - 1)])
    return tuple(names), to_pads @ between @ to_pads.T


def _loaded(admittance: np.ndarray, into: int, out: int, loads=()) -> complex:
    """The impedance seen between two pads with further admittances across others."""
    y = admittance.copy()
    for a, b, load in loads:
        y[[a, b], [a, b]] += load
        y[[a, b], [b, a]] -= load
    kept = [k for k in range(len(y)) if k != out]
    drive = np.zeros(len(kept))
    drive[kept.index(into)] = 1.0
    return np.linalg.solve(y[np.ix_(kept, kept)], drive)[kept.index(into)]


def test_divided_between_the_pads_it_follows_a_solve_with_the_charge_in_it() -> None:
    # 800 MHz on 4.4 mm of trace: the loop over its shorted far end sees the capacitance at a few parts in a thousand
    f = 800e6
    problem = _problem(frequencies_hz=[30e6, f], dielectric={"relative_permittivity": 4.3})
    copper = solve_port_impedance_problem(problem, {"maximum_filaments": 1, "edge_strands": False}, keep_solutions=True)
    settings = {"capacitance_extrapolate": False}
    lumped = solve_port_capacitance_problem(problem, settings)
    divided = solve_port_capacitance_problem(problem, settings, impedance=copper)
    assert divided.metrics["divided_between_pads_at_hz"] == f and lumped.pads is None
    assert _apart(divided.capacitance.c_f, lumped.capacitance.c_f) < 1e-5           # the conductors' matrix is one
    assert np.linalg.eigvalsh(divided.pads.c_f).min() > 0.0
    with pytest.raises(ValueError, match="not divided"):
        lumped.between_pads()

    names, whole = _with_charge_in_the_solve(f)
    near, back, far, end = (names.index(n) for n in ("SW.near", "GND.near", "SW.far", "GND.far"))

    def seen(parts, shorted: bool) -> complex:
        loads = [Part("load", "SW.far", "GND.far", SeriesRLC(1e-6))] if shorted else []
        sense = Part("R", "SENSE.near", "GND.near", SeriesRLC(1e3))
        solved = BoardNetwork(copper.impedances, [*parts, *loads, sense], ground="GND.near",
                              current_sources=[CurrentSource("I", "GND.near", "SW.near", {f: 1.0})]).solve(f)
        return solved.pad_voltage_v["SW.near"]

    sense = (names.index("SENSE.near"), back, 1e-3)
    for shorted, loads in ((True, [(far, end, 1e6), sense]), (False, [sense])):
        reference = _loaded(whole, near, back, loads)
        error = [abs(seen(result.parts(), shorted) / reference - 1.0) for result in (lumped, divided)]
        # what is left is second order in the capacitance for the loop; open, the series inductance it charges through
        assert error[1] < (0.01 if shorted else 0.3) * error[0], (shorted, error)
        assert error[1] < 3e-3


def test_the_division_on_the_mesh_the_impedance_is_usually_solved_on() -> None:
    # skin filaments or face sheets, edge strands, a via, a region: the names have to find their copper again
    problem = _problem(
        frequencies_hz=[1e6, 30e6],
        vertical_connections=[{"name": "v", "cell": {"x": 20, "y": 12}, "segments": [
            {"upper_layer": "F.Cu", "lower_layer": "B.Cu", "resistance_ohm": 1e-3, "length_mm": GAP_MM}]}])
    problem["ports"] = [{"pad": "SW.near", "reference": "SW.far"}, {"pad": "GND.near", "reference": "GND.far"},
                        {"pad": "SENSE.near", "reference": "GND.far"}]
    copper = solve_port_impedance_problem(problem, keep_solutions=True)
    assert len(copper.meshes[-1].stackup) > 2
    alone = solve_port_capacitance_problem(problem)
    result = solve_port_capacitance_problem(problem, impedance=copper)
    assert result.conductors == alone.conductors
    assert result.pads.names == ("SW.near", "GND.near", "SENSE.near", "SW.far", "GND.far", "floating:floating")
    assert _apart(result.capacitance.c_f, alone.capacitance.c_f) < 1e-5
    assert _apart(result.capacitance.loss_f, alone.capacitance.loss_f) < 1e-3
    matrix = result.between_pads()
    np.testing.assert_allclose(matrix.c_f.sum(axis=1), 0.0, atol=1e-9 * np.abs(matrix.c_f).max())
    assert np.linalg.eigvalsh(matrix.c_f).min() > -1e-9 * np.abs(matrix.c_f).max()
    again = PortCapacitanceResult.from_mapping(json.loads(json.dumps(result.to_mapping())))
    assert again.parts() == result.parts() and len(result.parts()) == 10


def test_what_the_division_refuses() -> None:
    problem = _problem()
    settings = {"maximum_filaments": 1, "edge_strands": False}
    with pytest.raises(ValueError, match="keep_solutions"):
        solve_port_capacitance_problem(problem, impedance=solve_port_impedance_problem(problem, settings))
    copper = solve_port_impedance_problem(problem, settings, keep_solutions=True)
    other = _problem()
    other["ports"] = other["ports"][:2]
    with pytest.raises(ValueError, match="not of this problem's ports"):
        solve_port_capacitance_problem(other, impedance=copper)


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


def test_a_laminate_of_several_layers() -> None:
    """Stated between the outer copper layers or from its own bottom; equal layers are the plain slab."""
    def laminate(*layers, **beside) -> dict:
        return {"layers": [dict(zip(("relative_permittivity", "loss_tangent", "thickness_mm"), layer)) for layer in layers], **beside}

    gap = GAP_MM
    plain = solve_port_capacitance_problem(_problem())
    halves = solve_port_capacitance_problem(_problem(dielectric=laminate((4.3, 0.02, gap / 2), (4.3, 0.02, gap / 2))))
    assert _apart(halves.capacitance.c_f, plain.capacitance.c_f) < 1e-9
    low, high = (4.8, 0.02, gap / 4), (4.2, 0.01, 3 * gap / 4)
    result = solve_port_capacitance_problem(_problem(dielectric=laminate(low, high)))
    placed = solve_port_capacitance_problem(_problem(dielectric=laminate(low, high, bottom_z_mm=COPPER_MM / 2)))
    assert _apart(placed.capacitance.c_f, result.capacitance.c_f) < 1e-9
    assert [layer["relative_permittivity"] for layer in result.metrics["dielectric"]["layers"]] == [4.8, 4.2]
    # over a plane wide against the gap the layers are in series
    series = (0.25 / 4.8 + 0.75 / 4.2) ** -1
    mean = solve_port_capacitance_problem(_problem(dielectric={"relative_permittivity": series}))
    assert _apart(result.capacitance.c_f, mean.capacitance.c_f) < 0.01
    for text, wrong in (("mm thick and the outer", laminate(low)), ("only bottom_z_mm", laminate(low, high, top_z_mm=1.0)),
                        ("takes relative_permittivity, thickness_mm", {"layers": [{"relative_permittivity": 4.3}]}),
                        ("at least one layer", {"layers": [], "bottom_z_mm": 0.0})):
        with pytest.raises(ValueError, match=text):
            solve_port_capacitance_problem(_problem(dielectric=wrong))


def _via(cells, **stated) -> list[dict]:
    """A via of SW through a hole in GND to a pad below, its wall on ``cells``."""
    return [{"name": "SW_v", "cell": {"x": x, "y": y}, **stated, "segments": [
        {"upper_layer": "F.Cu", "lower_layer": "B.Cu", "resistance_ohm": 1e-3 * len(cells), "length_mm": 1.5}]} for x, y in cells]


def _through_the_plane(vias: list[dict], hole: int = 3) -> dict:
    layers = [{"name": name, "order": k, "center_z_mm": z, "thickness_mm": COPPER_MM, "resistivity_ohm_m": RHO}
              for k, (name, z) in enumerate((("F.Cu", 1.5), ("In.Cu", 1.2), ("B.Cu", 0.0)))]
    away = {(x, y) for x in range(12 - hole, 13 + hole) for y in range(3 - hole, 4 + hole)}
    copper = {"F.Cu": _cells(range(2, 5)), "B.Cu": _cells(range(2, 5), range(11, 14)),
              "In.Cu": [c for c in _cells(range(ROWS), range(COLUMNS)) if (c["x"], c["y"]) not in away]}
    pads = [_pad("SW", "near", "F.Cu", range(2, 5), 2), _pad("SW", "far", "F.Cu", range(2, 5), 21),
            _pad("GND", "near", "In.Cu", range(8, 12), 2), _pad("GND", "far", "In.Cu", range(8, 12), 21)]
    return _problem(layers=layers, copper_by_layer=copper, pads=pads, vertical_connections=vias, frequencies_hz=[1e6, 30e6],
                    ports=[{"pad": f"{net}.near", "reference": f"{net}.far"} for net in ("SW", "GND")])


def test_a_stated_barrel_has_charge_on_its_wall() -> None:
    section = {"outer_diameter_mm": 0.3, "drill_diameter_mm": 0.25}
    bare = solve_port_capacitance_problem(_through_the_plane(_via([(12, 3)])))
    whole = solve_port_capacitance_problem(_through_the_plane(_via([(12, 3)], barrel=section)))
    between = lambda result: result.between_conductors().between("SW", "GND")  # noqa: E731
    assert [result.metrics["charged_barrels"] for result in (bare, whole)] == [0, 1]
    assert [result.metrics["vertical_segments_without_barrel"] for result in (bare, whole)] == [1, 0]
    assert between(whole) > 1.05 * between(bare)
    # laid on the cells its wall runs through, with a name in common, it is one barrel still
    laid = solve_port_capacitance_problem(_through_the_plane(_via([(11, 3), (13, 3), (12, 2), (12, 4)], resistance_barrel=section)))
    assert laid.metrics["charged_barrels"] == 1
    assert between(laid) == pytest.approx(between(whole), rel=1e-4)
    # a second hole under the same name, elsewhere, is another
    apart = _via([(12, 3)], resistance_barrel=section) + _via([(18, 3)], resistance_barrel=section)
    problem = _through_the_plane(apart)
    problem["copper_by_layer"]["B.Cu"] += _cells(range(2, 5), range(17, 20))
    both = solve_port_capacitance_problem(problem)
    assert both.metrics["charged_barrels"] == 2 and both.metrics["barrels_through_other_copper"] == 1
    assert whole.metrics["barrels_through_other_copper"] == 0


def test_the_wall_s_charge_is_divided_between_the_pads_too() -> None:
    problem = _through_the_plane(_via([(12, 3)], barrel={"outer_diameter_mm": 0.3, "drill_diameter_mm": 0.25}))
    copper = solve_port_impedance_problem(problem, keep_solutions=True)
    assert len(copper.meshes[-1].stackup) > 3
    alone, result = solve_port_capacitance_problem(problem), solve_port_capacitance_problem(problem, impedance=copper)
    assert result.metrics["charged_barrels"] == 1
    assert _apart(result.capacitance.c_f, alone.capacitance.c_f) < 1e-5
    assert _apart(result.capacitance.loss_f, alone.capacitance.loss_f) < 1e-3
    matrix = result.between_pads()
    np.testing.assert_allclose(matrix.c_f.sum(axis=1), 0.0, atol=1e-9 * np.abs(matrix.c_f).max())
    assert np.linalg.eigvalsh(matrix.c_f).min() > -1e-9 * np.abs(matrix.c_f).max()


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
