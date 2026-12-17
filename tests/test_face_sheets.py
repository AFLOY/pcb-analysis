"""A foil as two sheets on its faces: the cut and the impedance each sheet carries."""

from __future__ import annotations

import math

import numpy as np
import pytest

from electrical.sheet_peec.current_field_contract import CURRENT_FIELD_PROBLEM_SCHEMA, solve_current_field_problem
from electrical.sheet_peec.skin_filaments import face_sheets, skin_depth_m

RHO = 1.724e-8


def test_the_two_faces_lie_inside_the_foil_at_its_faces_whatever_the_frequency() -> None:
    low, high = face_sheets(70e-6, -1e-3, 1e3), face_sheets(70e-6, -1e-3, 1e8)
    assert low.thicknesses_m == high.thicknesses_m and low.centers_m == high.centers_m
    top, bottom = low.centers_m
    assert top + low.thicknesses_m[0] / 2 == pytest.approx(-1e-3 + 35e-6)
    assert bottom - low.thicknesses_m[1] / 2 == pytest.approx(-1e-3 - 35e-6)
    assert low.face_depth_m == pytest.approx(35e-6)


def test_the_two_faces_are_the_foil_at_low_frequency_and_two_surface_impedances_at_high() -> None:
    layer = face_sheets(70e-6, 0.0).layers("F.Cu", RHO)[0]
    assert layer.sheet_resistance_ohm == pytest.approx(RHO / 35e-6)
    assert layer.face_ratios(0.0) == (1.0, 0.0)
    own, across = layer.face_ratios(1e3)
    # sum mode rho / d a face (the two in parallel the foil), difference mode 3 rho / d
    assert own + across == pytest.approx(1.0, abs=1e-3)
    assert own - across == pytest.approx(3.0, abs=1e-3)
    # the series below |gamma d| = 0.01 meets the closed form
    below, above = layer.face_ratios(9.9e3), layer.face_ratios(1.01e4)
    assert below[0] == pytest.approx(above[0], rel=1e-3) and below[1] == pytest.approx(above[1], rel=1e-3)
    frequency = 1e9
    surface = (1 + 1j) * RHO / skin_depth_m(frequency, RHO)
    own, across = layer.face_ratios(frequency)
    # the face's own impedance is the surface impedance but for the flux the gap lets through, of order delta / t
    assert own * layer.sheet_resistance_ohm == pytest.approx(surface, rel=0.05)
    assert abs(across) < 0.05 * abs(own)


def _strip(frequency: float, settings: dict) -> tuple[complex, dict]:
    cols, rows, pitch = 40, 4, 0.25
    cells = [{"x": x, "y": y} for x in range(cols) for y in range(rows)]
    problem = {
        "schema": CURRENT_FIELD_PROBLEM_SCHEMA, "name": "strip", "role": "LOOP", "state": "steady", "weight": 1.0,
        "frequency_hz": frequency,
        "grid": {"min_x_mm": 0.0, "min_y_mm": 0.0, "columns": cols, "rows": rows, "pitch_mm": pitch},
        "layers": [{"name": "F.Cu", "order": 0, "center_z_mm": 0.0, "thickness_mm": 0.07, "resistivity_ohm_m": RHO,
                    "thickness_source": "board_stackup"}],
        "copper_by_layer": {"F.Cu": cells}, "vertical_connections": [],
        "terminals": [
            {"name": "src", "pad": "A.1", "current_a": {"real": 1.0, "imag": 0.0},
             "cells": [{"layer": "F.Cu", "x": 0, "y": y} for y in range(rows)]},
            {"name": "snk", "pad": "B.1", "current_a": {"real": -1.0, "imag": 0.0},
             "cells": [{"layer": "F.Cu", "x": cols - 1, "y": y} for y in range(rows)]},
        ],
    }
    result = solve_current_field_problem(problem, {"relative_tolerance": 1e-9, **settings})
    v = result.voltage_phasor
    mean = lambda t: np.mean([v[(c["layer"], c["x"], c["y"])] for c in t["cells"]])  # noqa: E731
    return complex(mean(problem["terminals"][0]) - mean(problem["terminals"][1])), result.metrics


def test_a_strip_of_face_sheets_is_the_foil_at_low_frequency_and_loses_more_at_high() -> None:
    one, _ = _strip(1e3, {"maximum_filaments": 1})
    faces, metrics = _strip(1e3, {"thickness_model": "faces"})
    assert metrics["filament_counts"] == {"F.Cu": 2}
    assert faces.real == pytest.approx(one.real, rel=2e-3)
    assert faces.imag == pytest.approx(one.imag, rel=2e-2)
    high, metrics = _strip(3e7, {"thickness_model": "faces"})
    assert metrics["filament_counts"] == {"F.Cu": 2}
    # 70 um against a 12 um skin depth: each face a slab of about one skin depth
    assert high.real > 2.5 * one.real
    # the loss is that of the complex branch impedances, not of their direct-current resistance
    assert metrics["i2r_loss_w"] == pytest.approx(high.real, rel=5e-2)


def test_an_unknown_thickness_model_is_refused() -> None:
    with pytest.raises(ValueError, match="thickness_model"):
        _strip(1e6, {"thickness_model": "surface"})


def test_an_edge_block_is_the_copper_it_covers_at_low_frequency_and_symmetric() -> None:
    from electrical.sheet_peec.face_edges import edge_admittance

    t = 70e-6
    strands = [(-100e-6 + 42e-6, 100e-6), (-100e-6, -94e-6), (-94e-6, -82e-6), (-82e-6, -58e-6)]
    low = edge_admittance(strands, True, False, t, RHO, 1e3, (0.15, 0.35, 0.5))
    assert low.shape == (2 * 4 + 2 * 3, 2 * 4 + 2 * 3)
    assert np.allclose(low, low.T)
    # a uniform field draws the whole cross-section's current: sigma times the cell's copper
    assert low.sum() == pytest.approx(200e-6 * t / RHO, rel=1e-3)
    high = edge_admittance(strands, True, False, t, RHO, 1.5e8, (0.15, 0.35, 0.5))
    assert np.allclose(high, high.T)
    assert np.linalg.eigvalsh(high.real).min() > 0.0          # it only dissipates
    assert abs(high.sum()) < 0.2 * abs(low.sum())              # the skin depth is a tenth of the foil


def test_an_edge_of_face_sheets_has_its_wall_and_loses_less_than_bare_knife_edges() -> None:
    from electrical.sheet_peec import edge_strands

    walled, metrics = _strip(1.5e8, {"thickness_model": "faces"})
    assert metrics["edge_strands"] is True
    pieces = edge_strands.FACE_WALL_PIECES
    try:
        edge_strands.FACE_WALL_PIECES = ()
        bare, _ = _strip(1.5e8, {"thickness_model": "faces"})
    finally:
        edge_strands.FACE_WALL_PIECES = pieces
    # without the walls the current piles on the two knife edges
    assert 0.6 * bare.real < walled.real < 0.97 * bare.real


def test_face_sheets_lockstep_matches_single_excitation() -> None:
    from electrical.sheet_peec.edge_strands import stranded_mesh
    from electrical.sheet_peec.sheet_operator import SheetInductanceOperator, SheetStackup
    from electrical.sheet_peec.sheet_peec import SheetMesh, Terminal, solve_sheet_case, solve_sheet_cases
    from electrical.sheet_peec.skin_filaments import filament_links

    rows, cols, pitch_m = 4, 24, 0.25e-3
    stack = face_sheets(70e-6, 0.0, 3e7, resistivity_ohm_m=RHO)
    layers = stack.layers("F.Cu", RHO)
    stackup = SheetStackup(layers)
    copper = np.ones((2, rows, cols), dtype=bool)
    vias = filament_links(stack, (rows, cols), pitch_m, first_layer=0, resistivity_ohm_m=RHO, occupancy=copper)
    base_mesh = SheetMesh((rows, cols), pitch_m, stackup, copper, vias=vias)
    operator = SheetInductanceOperator((rows, cols), pitch_m, stackup, vertical_levels=base_mesh.vertical_levels)
    mesh = stranded_mesh(base_mesh, operator, first_width_m=0.5 * skin_depth_m(3e7, RHO))
    sets = [
        [
            Terminal("src", 0, tuple((r, 0) for r in range(rows)), 1.0),
            Terminal("snk", 0, tuple((r, cols - 1) for r in range(rows)), -1.0),
        ],
        [
            Terminal("src", 0, tuple((r, 0) for r in range(1, rows - 1)), 1.0),
            Terminal("snk", 0, tuple((r, cols - 1) for r in range(rows)), -1.0),
        ],
    ]
    alone = [solve_sheet_case(mesh, operator, terminals, frequency_hz=3e7, tolerance=1e-9) for terminals in sets]
    together = solve_sheet_cases(mesh, operator, sets, frequency_hz=3e7, tolerance=1e-9)
    for a, b in zip(alone, together):
        assert a.converged and b.converged
        assert np.allclose(a.branch_current, b.branch_current, rtol=1e-9, atol=1e-12)
        assert np.allclose(a.node_voltage, b.node_voltage, rtol=1e-9, atol=1e-12)


def test_port_impedance_contract_reuses_face_sheet_mesh_across_frequencies() -> None:
    from electrical.sheet_peec.port_impedance_contract import (
        PORT_IMPEDANCE_PROBLEM_SCHEMA,
        solve_port_impedance_problem,
    )

    cols, rows, pitch = 24, 4, 0.25
    cells = [{"x": x, "y": y} for x in range(cols) for y in range(rows)]
    problem = {
        "schema": PORT_IMPEDANCE_PROBLEM_SCHEMA,
        "name": "strip_ports",
        "grid": {"min_x_mm": 0.0, "min_y_mm": 0.0, "columns": cols, "rows": rows, "pitch_mm": pitch},
        "layers": [
            {
                "name": "F.Cu",
                "order": 0,
                "center_z_mm": 0.0,
                "thickness_mm": 0.07,
                "resistivity_ohm_m": RHO,
                "thickness_source": "board_stackup",
            }
        ],
        "copper_by_layer": {"F.Cu": cells},
        "vertical_connections": [],
        "frequencies_hz": [1e6, 3e7],
        "pads": [
            {"name": "P1", "cells": [{"layer": "F.Cu", "x": 0, "y": y} for y in range(rows)]},
            {"name": "REF", "cells": [{"layer": "F.Cu", "x": cols - 1, "y": y} for y in range(rows)]},
        ],
        "ports": [{"pad": "P1", "reference": "REF"}],
    }
    result = solve_port_impedance_problem(
        problem,
        {"relative_tolerance": 1e-9},
    )
    assert result.metrics["meshes_built"] == 1
    assert [r["mesh_reused"] for r in result.metrics["frequencies"]] == [False, True]
    assert len(result.impedances) == 2
    assert all(all(item.converged) for item in result.impedances)
    z_low = result.impedances[0].z_ohm[0, 0]
    z_high = result.impedances[1].z_ohm[0, 0]
    assert z_high.real > 2.0 * z_low.real


def test_auto_thickness_model_selects_faces_for_hf_foils_and_filaments_otherwise() -> None:
    # Low-frequency foil: single filament stays 1 layer (no unnecessary 2-sheet overhead)
    _, m_lf = _strip(1e4, {})
    assert m_lf["thickness_model"] == "filaments"
    assert m_lf["filament_counts"] == {"F.Cu": 1}

    # High-frequency foil on uniform grid with edge strands: auto picks 2 face sheets
    _, m_hf = _strip(3e7, {})
    assert m_hf["thickness_model"] == "faces"
    assert m_hf["face_sheet_layers"] == ["F.Cu"]
    assert m_hf["filament_counts"] == {"F.Cu": 2}

    # Explicit filaments option restores graded multi-filament splitting
    _, m_fil = _strip(3e7, {"thickness_model": "filaments"})
    assert m_fil["thickness_model"] == "filaments"
    assert m_fil["filament_counts"]["F.Cu"] > 2

    # Without edge strands or on pFFT, auto falls back to filaments
    _, m_nostrand = _strip(3e7, {"edge_strands": False})
    assert m_nostrand["thickness_model"] == "filaments"
    assert m_nostrand["filament_counts"]["F.Cu"] > 2

    _, m_pfft = _strip(3e7, {"operator": "pfft"})
    assert m_pfft["thickness_model"] == "filaments"
    assert m_pfft["filament_counts"]["F.Cu"] > 2

    # Thick copper inlay (> 0.5 mm) keeps graded filaments under auto
    cols, rows, pitch = 16, 4, 0.25
    cells = [{"x": x, "y": y} for x in range(cols) for y in range(rows)]
    inlay = {
        "schema": CURRENT_FIELD_PROBLEM_SCHEMA,
        "name": "inlay",
        "role": "LOOP",
        "state": "steady",
        "weight": 1.0,
        "frequency_hz": 3e5,
        "grid": {"min_x_mm": 0.0, "min_y_mm": 0.0, "columns": cols, "rows": rows, "pitch_mm": pitch},
        "layers": [
            {
                "name": "INLAY",
                "order": 0,
                "center_z_mm": 0.0,
                "thickness_mm": 3.5,
                "resistivity_ohm_m": RHO,
                "thickness_source": "board_stackup",
            }
        ],
        "copper_by_layer": {"INLAY": cells},
        "vertical_connections": [],
        "terminals": [
            {
                "name": "src",
                "pad": "A.1",
                "current_a": {"real": 1.0, "imag": 0.0},
                "cells": [{"layer": "INLAY", "x": 0, "y": y} for y in range(rows)],
            },
            {
                "name": "snk",
                "pad": "B.1",
                "current_a": {"real": -1.0, "imag": 0.0},
                "cells": [{"layer": "INLAY", "x": cols - 1, "y": y} for y in range(rows)],
            },
        ],
    }
    inlay_res = solve_current_field_problem(inlay, {"relative_tolerance": 1e-8})
    assert inlay_res.metrics["thickness_model"] == "filaments"
    assert inlay_res.metrics["filament_counts"]["INLAY"] > 2


