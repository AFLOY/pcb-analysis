from __future__ import annotations

import math

import pytest

from electrical.sheet_peec.current_field_contract import (
    CURRENT_FIELD_PROBLEM_SCHEMA,
    CURRENT_FIELD_RESULT_SCHEMA,
    CurrentFieldProblem,
    build_current_field_sheet_inputs,
    solve_current_field_problem,
    solve_current_field_problems,
)
from electrical.sheet_peec.sheet_cuda import CudaSheetTelemetry


def _problem(*, frequency_hz: float = 0.0) -> dict:
    layers = [
        {
            "name": "F.Cu",
            "order": 0,
            "center_z_mm": 0.0,
            "thickness_mm": 0.035,
            "resistivity_ohm_m": 1.724e-8,
            "thickness_source": "board_stackup",
        },
        {
            "name": "In1.Cu",
            "order": 1,
            "center_z_mm": -0.1525,
            "thickness_mm": 0.07,
            "resistivity_ohm_m": 1.724e-8,
            "thickness_source": "board_stackup",
        },
        {
            "name": "B.Cu",
            "order": 2,
            "center_z_mm": -0.44,
            "thickness_mm": 0.105,
            "resistivity_ohm_m": 1.724e-8,
            "thickness_source": "board_stackup",
        },
    ]
    copper = {
        layer["name"]: [{"x": x, "y": 0} for x in range(3)]
        for layer in layers
    }
    connections = []
    for index, x in enumerate((0, 2)):
        connections.append(
            {
                "name": f"vertical_{index:04d}",
                "cell": {"x": x, "y": 0},
                "layers": ["F.Cu", "In1.Cu", "B.Cu"],
                "segments": [
                    {
                        "upper_layer": "F.Cu",
                        "lower_layer": "In1.Cu",
                        "resistance_ohm": 0.0003448275862068966,
                        "length_mm": 0.1525,
                    },
                    {
                        "upper_layer": "In1.Cu",
                        "lower_layer": "B.Cu",
                        "resistance_ohm": 0.0006551724137931035,
                        "length_mm": 0.2875,
                    },
                ],
            }
        )
    return {
        "schema": CURRENT_FIELD_PROBLEM_SCHEMA,
        "name": "three_layer_return",
        "role": "POWER",
        "state": "steady",
        "weight": 1.0,
        "frequency_hz": frequency_hz,
        "grid": {
            "min_x_mm": 0.0,
            "min_y_mm": 0.0,
            "columns": 3,
            "rows": 1,
            "pitch_mm": 0.2,
        },
        "layers": layers,
        "copper_by_layer": copper,
        "vertical_connections": connections,
        "terminals": [
            {
                "name": "terminal_000",
                "pad": "SRC.1",
                "current_a": {"real": 1.0, "imag": 0.0},
                "cells": [{"layer": "F.Cu", "x": 0, "y": 0}],
            },
            {
                "name": "terminal_001",
                "pad": "SNK.1",
                "current_a": {"real": -1.0, "imag": 0.0},
                "cells": [{"layer": "B.Cu", "x": 2, "y": 0}],
            },
        ],
        "current_balance_tolerance_a": 1e-9,
        "source_board_sha256": "fixture",
    }


def test_parser_preserves_dynamic_layer_geometry() -> None:
    problem = CurrentFieldProblem.from_mapping(_problem())

    assert [layer.thickness_mm for layer in problem.layers] == [
        0.035,
        0.07,
        0.105,
    ]
    assert [layer.center_z_mm for layer in problem.layers] == [
        0.0,
        -0.1525,
        -0.44,
    ]
    assert len(problem.vertical_segments) == 4


def test_parser_accepts_balanced_complex_currents() -> None:
    value = _problem(frequency_hz=1000.0)
    value["terminals"][0]["current_a"] = {"real": 0.0, "imag": 1.0}
    value["terminals"][1]["current_a"] = {"real": 0.0, "imag": -1.0}

    problem = CurrentFieldProblem.from_mapping(value)

    assert problem.terminals[0].current_a == 1.0j
    assert problem.terminals[1].current_a == -1.0j


def test_parser_rejects_terminal_outside_conductor() -> None:
    value = _problem()
    value["terminals"][0]["cells"][0]["y"] = 1

    with pytest.raises(ValueError, match="cell is not conductor"):
        CurrentFieldProblem.from_mapping(value)


def test_parser_rejects_the_pre_0_9_0_schema_string() -> None:
    """0.9.0 renamed plane-opt-current-field-problem/v1 without keeping an alias."""

    value = _problem()
    value["schema"] = "plane-opt-current-field-problem/v1"

    with pytest.raises(ValueError, match="unsupported current-field problem schema"):
        CurrentFieldProblem.from_mapping(value)


def test_sheet_mesh_uses_each_layer_own_thickness() -> None:
    mesh, _, terminals, context = build_current_field_sheet_inputs(_problem())

    for actual, expected in zip(
        [layer.thickness_m for layer in mesh.stackup.layers],
        [35e-6, 70e-6, 105e-6],
    ):
        assert math.isclose(actual, expected)
    for actual, expected in zip(
        [layer.z_m for layer in mesh.stackup.layers],
        [0.0, -0.0001525, -0.00044],
    ):
        assert math.isclose(actual, expected)
    assert context.filament_counts == {
        "F.Cu": 1,
        "In1.Cu": 1,
        "B.Cu": 1,
    }
    assert sum(terminal.current_a for terminal in terminals) == 0.0j


def test_end_to_end_dc_contract_result() -> None:
    result = solve_current_field_problem(_problem())

    assert result.metrics["converged"]
    assert result.metrics["problem_schema"] == CURRENT_FIELD_PROBLEM_SCHEMA
    assert result.metrics["result_schema"] == CURRENT_FIELD_RESULT_SCHEMA
    assert result.metrics["source_board_sha256"] == "fixture"
    assert result.metrics["resolved_backend"] == "numpy-scipy-sheet-peec"
    assert not result.metrics["fallback_used"]
    assert result.metrics["resolved_layers"][1]["thickness_mm"] == 0.07
    assert result.metrics["current_closure_error_a"] < 1e-8
    assert result.metrics["voltage_span_v"] > 0.0
    assert result.metrics["current_density_definition"].startswith(
        "maximum_over_thickness_filaments"
    )
    assert math.isclose(
        abs(result.current_density_phasor[("F.Cu", 1, 0)][0]),
        result.current_density[("F.Cu", 1, 0)],
    )


def test_end_to_end_ac_solution_tracks_terminal_phase() -> None:
    real_value = _problem(frequency_hz=1000.0)
    quadrature_value = _problem(frequency_hz=1000.0)
    quadrature_value["terminals"][0]["current_a"] = {
        "real": 0.0,
        "imag": 1.0,
    }
    quadrature_value["terminals"][1]["current_a"] = {
        "real": 0.0,
        "imag": -1.0,
    }

    real_result = solve_current_field_problem(real_value)
    quadrature_result = solve_current_field_problem(quadrature_value)

    assert real_result.metrics["converged"]
    assert quadrature_result.metrics["converged"]
    for node, voltage in real_result.voltage_phasor.items():
        assert quadrature_result.voltage_phasor[node] == pytest.approx(
            1.0j * voltage,
            rel=1e-7,
            abs=1e-12,
        )


def test_problems_of_one_geometry_are_solved_together_to_the_same_bits() -> None:
    # Two excitations of one conductor, and a third problem at another
    # frequency: the batch returns each result as the single solve does.
    first = _problem(frequency_hz=1000.0)
    second = _problem(frequency_hz=1000.0)
    second["name"] = "three_layer_other_way"
    second["terminals"][0]["cells"] = [{"layer": "In1.Cu", "x": 1, "y": 0}]
    other = _problem(frequency_hz=2000.0)  # another frequency: another system
    other["name"] = "three_layer_at_2_khz"
    problems = [first, other, second]
    together = solve_current_field_problems(problems)
    assert [result.metrics["problem_name"] for result in together] == [p["name"] for p in problems]
    for value, result in zip(problems, together):
        alone = solve_current_field_problem(value)
        assert result.metrics["converged"]
        assert result.voltage_phasor == alone.voltage_phasor
        assert result.current_density_phasor == alone.current_density_phasor
        assert result.metrics["solver_iterations"] == alone.metrics["solver_iterations"]


def test_contract_rejects_implicit_backend_fallback() -> None:
    with pytest.raises(ValueError, match="do not allow implicit"):
        solve_current_field_problem(
            _problem(),
            {"execution_backend": "cuda", "fallback_backend": "cpu"},
        )


def test_cuda_telemetry_records_explicit_device_backend() -> None:
    metrics = CudaSheetTelemetry(
        resolved_backend="cupy-sheet-peec:0",
        device_id=0,
        device_name="fixture-device",
        compute_capability="7.5",
        driver_version=13030,
        runtime_version=13020,
        cupy_version="14.1.1",
        prepare_ms=1.0,
        solve_ms=2.0,
        total_ms=3.0,
        krylov_relative_tolerance=1e-12,
        memory_pool_peak_bytes=4096,
        free_memory_before_bytes=8192,
        free_memory_after_bytes=4096,
        preconditioner_factorization_backend="fixture",
    ).as_metrics()

    assert metrics["backend"] == "cuda_sheet_peec"
    assert metrics["resolved_backend"] == "cupy-sheet-peec:0"
    assert not metrics["fallback_used"]


def test_cell_regions_keep_two_adjacent_nets_apart() -> None:
    value = _problem()
    value["cell_regions"] = {"F.Cu": [{"x": 0, "y": 0, "region": 1}, {"x": 1, "y": 0, "region": 2}]}
    problem = CurrentFieldProblem.from_mapping(value)
    assert problem.cell_regions == {"F.Cu": {(0, 0): 1, (1, 0): 2}}
    from electrical.sheet_peec.current_field_contract import _sheet_geometry

    mesh, _operator, geometry = _sheet_geometry(problem, {"maximum_filaments": 1})
    front = geometry.filament_of["F.Cu"][0]
    assert (front, 0, 0) not in mesh.branch_x  # cells 0 and 1 of F.Cu are not joined
    assert (front, 0, 1) in mesh.branch_x      # cell 2 is region 0 and joins cell 1
    value["cell_regions"] = {"F.Cu": [{"x": 0, "y": 1, "region": 1}]}
    with pytest.raises(ValueError, match="off the conductor"):
        CurrentFieldProblem.from_mapping(value)


def test_a_connection_s_barrel_gives_its_vias_the_barrel_s_own_inductance() -> None:
    from electrical.sheet_peec.current_field_contract import _sheet_geometry

    value = _problem(frequency_hz=1e6)
    for connection in value["vertical_connections"]:
        # as geometry.cad_import writes it from the STEP solid
        connection["barrel"] = {"outer_diameter_mm": 0.3, "drill_diameter_mm": 0.25, "solid_pin": False}
    problem = CurrentFieldProblem.from_mapping(value)
    segment = problem.vertical_segments[0][2]
    assert (segment.barrel_outer_diameter_mm, segment.barrel_drill_diameter_mm) == (0.3, 0.25)
    mesh, _operator, _ = _sheet_geometry(problem, {"maximum_filaments": 1})
    barrels = [via for via in mesh.via_branches if via.barrel_radius_m is not None]
    assert barrels and all(via.barrel_radius_m == pytest.approx(0.15e-3) and
                           via.barrel_bore_radius_m == pytest.approx(0.125e-3) for via in barrels)
    columns, _operator, _ = _sheet_geometry(problem, {"maximum_filaments": 1, "via_self_inductance": "column"})
    assert all(via.barrel_radius_m is None for via in columns.via_branches)
    # the solved field moves with the via model, and both solve
    with_barrels = solve_current_field_problem(value, {"maximum_filaments": 1})
    as_columns = solve_current_field_problem(value, {"maximum_filaments": 1, "via_self_inductance": "column"})
    assert with_barrels.voltage_phasor != as_columns.voltage_phasor
    value["vertical_connections"][0]["barrel"] = {"outer_diameter_mm": 0.3, "drill_diameter_mm": 0.3}
    with pytest.raises(ValueError, match="drill_diameter_mm"):
        CurrentFieldProblem.from_mapping(value)


def test_a_connection_on_several_cells_carries_their_sum() -> None:
    # 1 A enters F.Cu at x = 0 and leaves B.Cu at x = 2; F.Cu has no other
    # way down, so the two vertical connections together carry the whole
    # ampere from F.Cu to In1.Cu.  Named as one barrel standing on both
    # cells, that is its current; named apart, each carries its share.
    apart = _problem(frequency_hz=1000.0)
    one = _problem(frequency_hz=1000.0)
    for connection in one["vertical_connections"]:
        connection["name"] = "barrel"
    shares = solve_current_field_problem(apart).metrics
    together = solve_current_field_problem(one).metrics
    assert set(shares["via_current_a_by_connection"]) == {"vertical_0000", "vertical_0001"}
    assert max(shares["via_current_a_by_connection"].values()) < 1.0
    assert shares["max_via_current_a"] == max(shares["via_current_a_by_connection"].values())
    assert together["via_current_a_by_connection"] == {"barrel": pytest.approx(1.0, rel=1e-6)}
    assert together["max_via_current_a"] == pytest.approx(1.0, rel=1e-6)
    # the branches alone each carry part of it
    assert together["max_vertical_connection_current_a"] < 1.0


def test_a_plated_barrel_s_resistance_follows_its_skin_depth() -> None:
    from electrical.sheet_peec.skin_filaments import skin_depth_m, tube_internal_impedance, tube_resistance_ratio

    outer, bore, rho = 0.127e-3, 0.102e-3, 1.724e-8  # a 0.254 mm drill plated 25 um
    dc = rho / (math.pi * (outer**2 - bore**2))
    assert tube_resistance_ratio(outer, bore, 0.0, rho) == 1.0
    assert tube_internal_impedance(outer, bore, 10.0, rho).real == pytest.approx(dc, rel=1e-9)
    ratios = [tube_resistance_ratio(outer, bore, f, rho) for f in (1e6, 3e7, 1.5e8, 3e8)]
    assert ratios == sorted(ratios) and ratios[0] < 1.01 < ratios[1]
    # a wall of many skin depths conducts one skin depth at its outer face only
    f = 3e9
    assert tube_internal_impedance(outer, bore, f, rho).real == pytest.approx(
        rho / (skin_depth_m(f, rho) * 2 * math.pi * outer), rel=0.01)
    # a solid pin tends to the same surface, over its whole section at DC
    assert tube_internal_impedance(outer, 0.0, 10.0, rho).real == pytest.approx(rho / (math.pi * outer**2), rel=1e-9)
    assert tube_internal_impedance(outer, 0.0, f, rho).real == pytest.approx(
        tube_internal_impedance(outer, bore, f, rho).real, rel=1e-6)


def test_a_barrel_section_scales_the_via_resistance_at_the_solve_frequency() -> None:
    from electrical.sheet_peec.current_field_contract import _sheet_geometry
    from electrical.sheet_peec.skin_filaments import tube_resistance_ratio

    section = {"outer_diameter_mm": 0.254, "drill_diameter_mm": 0.204}
    dc = CurrentFieldProblem.from_mapping(_problem(frequency_hz=0.0))
    dc_values = [via.resistance_ohm for via in _sheet_geometry(dc, {"maximum_filaments": 1})[0].via_branches]
    plain = set(dc_values)
    ratio = tube_resistance_ratio(0.127e-3, 0.102e-3, 1.5e8, 1.724e-8)
    for key in ("resistance_barrel", "barrel"):
        value = _problem(frequency_hz=1.5e8)
        for connection in value["vertical_connections"]:
            connection[key] = dict(section)
        problem = CurrentFieldProblem.from_mapping(value)
        mesh = _sheet_geometry(problem, {"maximum_filaments": 1})[0]
        assert sorted(via.resistance_ohm for via in mesh.via_branches) == pytest.approx(
            sorted(r * ratio for r in dc_values), rel=1e-12)
        # a resistance-only section leaves the inductance to the cells' columns
        assert all((via.barrel_radius_m is None) == (key == "resistance_barrel") for via in mesh.via_branches)
        # and at DC the stated resistance stands
        value["frequency_hz"] = 0.0
        at_dc = _sheet_geometry(CurrentFieldProblem.from_mapping(value), {"maximum_filaments": 1})[0]
        assert {via.resistance_ohm for via in at_dc.via_branches} == plain


def test_the_near_preconditioner_keeps_a_cut_layer_s_filaments_together() -> None:
    """A layer cut into skin filaments converges about as fast as one left whole."""
    settings = {"relative_tolerance": 1e-9, "preconditioner": "near", "thickness_model": "filaments"}
    whole = solve_current_field_problem(_problem(frequency_hz=3e7), {**settings, "maximum_filaments": 1})
    cut = solve_current_field_problem(_problem(frequency_hz=3e7), {**settings, "maximum_filaments": 64})
    assert cut.metrics["converged"] and max(cut.metrics["filament_counts"].values()) > 5
    # 31 iterations when the filaments' mutual terms were dropped from the near matrix
    assert cut.metrics["solver_iterations"] <= 3 * whole.metrics["solver_iterations"]


def test_conductors_are_solved_side_by_side_to_the_bits_they_get_alone(monkeypatch) -> None:
    # Three conductors (one problem each, at three frequencies) on a budget
    # of four: they run at once, each in a process of its own on a budget of
    # one, and each result is the one its own solve gives.
    from electrical.sheet_peec import current_field_contract as contract
    from electrical.threads import thread_budget_scope

    monkeypatch.setattr(contract, "CONDUCTOR_PROCESS_FROM_UNKNOWNS", 1)  # these are tiny

    problems = []
    for k, frequency in enumerate((1000.0, 2000.0, 5000.0)):
        value = _problem(frequency_hz=frequency)
        value["name"] = f"three_layer_{k}"
        problems.append(value)
    with thread_budget_scope(4):
        together = solve_current_field_problems(problems)
    assert [result.metrics["problem_name"] for result in together] == [p["name"] for p in problems]
    assert {result.metrics["conductor_width"] for result in together} == {3}
    for value, result in zip(problems, together):
        alone = solve_current_field_problem(value)
        assert alone.metrics["conductor_width"] == 1
        assert result.voltage_phasor == alone.voltage_phasor
        assert result.current_density_phasor == alone.current_density_phasor
        assert result.metrics["solver_iterations"] == alone.metrics["solver_iterations"]


def test_only_the_conductors_that_fit_in_memory_run_side_by_side(monkeypatch) -> None:
    from electrical.sheet_peec import current_field_contract as contract

    estimates = [40, 30, 20, 10]
    monkeypatch.setattr(contract, "_available_memory_bytes", lambda: None)
    assert contract.conductor_width(estimates, 8) == 4  # memory unknown: the budget and the count bound it
    assert contract.conductor_width(estimates, 2) == 2
    assert contract.conductor_width(estimates[:1], 8) == 1
    monkeypatch.setattr(contract, "_available_memory_bytes", lambda: 150)
    assert contract.conductor_width(estimates, 8) == 2  # 40 + 30 fit in half of 150, 40 + 30 + 20 do not
    monkeypatch.setattr(contract, "_available_memory_bytes", lambda: 10)
    assert contract.conductor_width(estimates, 8) == 1  # not even the largest: one at a time


def test_a_conductor_is_reckoned_by_its_unknowns() -> None:
    from electrical.sheet_peec import current_field_contract as contract
    from electrical.sheet_peec import near_factor

    problem = CurrentFieldProblem.from_mapping(_problem())
    # three layers of three cells in a row, one filament each at DC: 3 nodes
    # and 2 branches a layer, and the four vertical segments
    unknowns = 3 * (3 + 2) + len(problem.vertical_segments)
    assert contract.conductor_unknowns(problem, {"maximum_filaments": 1}) == (unknowns, 1)
    per = contract.CONDUCTOR_BYTES_PER_UNKNOWN + contract.CONDUCTOR_BYTES_PER_UNKNOWN_PER_FILAMENT
    mumps = {"maximum_filaments": 1, "near_factorization": "mumps_quasi_definite"} if near_factor.mumps_available() else None
    if mumps is not None:
        assert contract.conductor_bytes(problem, mumps) == per * unknowns
    superlu = {"maximum_filaments": 1, "near_factorization": "superlu"}
    assert contract.conductor_bytes(problem, superlu) == int(per * contract.SUPERLU_MEMORY_RATIO * unknowns)
    # more filaments: more unknowns and more bytes each
    cut = CurrentFieldProblem.from_mapping(_problem(frequency_hz=3e7))
    many, filaments = contract.conductor_unknowns(cut, {"maximum_filaments": 64})
    assert filaments > 1 and many > unknowns
    assert contract.conductor_bytes(cut, superlu | {"maximum_filaments": 64}) > contract.conductor_bytes(problem, superlu) * many / unknowns


def test_a_memory_share_scales_the_lockstep_cut(monkeypatch) -> None:
    from electrical.sheet_peec import sheet_peec

    monkeypatch.setattr(sheet_peec, "_available_memory_bytes", lambda: 1000)
    assert sheet_peec.lockstep_width(10, 100) == 5  # half of 1000 in columns of 100
    with sheet_peec.memory_share(0.5):
        assert sheet_peec.lockstep_width(10, 100) == 2
        with sheet_peec.memory_share(0.5):
            assert sheet_peec.lockstep_width(10, 100) == 1
    assert sheet_peec.lockstep_width(10, 100) == 5


def test_small_conductors_stay_in_the_caller_s_process() -> None:
    # below CONDUCTOR_PROCESS_FROM_UNKNOWNS a worker's start would cost more than the solve
    problems = [_problem(frequency_hz=f) for f in (1000.0, 2000.0)]
    assert {result.metrics["conductor_width"] for result in solve_current_field_problems(problems)} == {1}
