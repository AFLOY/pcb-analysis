"""Consume a backend-independent PEEC current-field problem and solve it.

The caller (a router or an optimizer) owns the board, configuration and
scenario resolution; pcb-analysis receives the serialized
``current-field-problem/v1`` (one pitch) or ``/v2`` (grid lines) mapping and
owns only the physical sheet mesh and solve.
"""

from __future__ import annotations

import math
import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from electrical.matrix_free_mpir_fem.grid import TensorGrid
from electrical import backend as _backend
from electrical.threads import set_thread_budget, thread_budget

from .sheet_pfft import PfftSheetInductanceOperator
from .near_factor import resolve_near_factor_threads, resolve_near_factorization
from .sheet_operator import SheetInductanceOperator, SheetStackup
from .sheet_peec import (
    AUTO_BLOCK_FROM_UNKNOWNS, SheetMesh, Terminal, ViaBranch, _available_memory_bytes, choose_preconditioner,
    memory_share, solve_sheet_cases,
)
from .sheet_results import cell_current_density_phasor, sheet_fields
from .skin_filaments import face_sheets, filament_links, graded_filaments, skin_depth_m, tube_resistance_ratio

CURRENT_FIELD_PROBLEM_SCHEMA = "current-field-problem/v1"
# v2 carries the grid lines (``x_edges_mm``, ``y_edges_mm``) instead of one pitch,
# so a graded tensor grid can be solved; a uniform grid may use either form.
CURRENT_FIELD_PROBLEM_SCHEMA_V2 = "current-field-problem/v2"
CURRENT_FIELD_RESULT_SCHEMA = "current-field-result/v1"

NamedNode = tuple[str, int, int]


def _complex_value(value: Any, *, field: str) -> complex:
    if isinstance(value, Mapping):
        number = complex(
            float(value.get("real", 0.0)),
            float(value.get("imag", 0.0)),
        )
    else:
        number = complex(value)
    if not math.isfinite(number.real) or not math.isfinite(number.imag):
        raise ValueError(f"{field} must be finite")
    return number


@dataclass(frozen=True)
class CurrentFieldLayer:
    name: str
    order: int
    center_z_mm: float
    thickness_mm: float
    resistivity_ohm_m: float

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CurrentFieldLayer":
        layer = cls(
            name=str(value.get("name") or ""),
            order=int(value["order"]),
            center_z_mm=float(value["center_z_mm"]),
            thickness_mm=float(value["thickness_mm"]),
            resistivity_ohm_m=float(value["resistivity_ohm_m"]),
        )
        if not layer.name:
            raise ValueError("layer name must not be empty")
        if layer.order < 0:
            raise ValueError(f"{layer.name}: layer order must be non-negative")
        if not math.isfinite(layer.center_z_mm):
            raise ValueError(f"{layer.name}: center_z_mm must be finite")
        if layer.thickness_mm <= 0.0 or not math.isfinite(layer.thickness_mm):
            raise ValueError(f"{layer.name}: thickness_mm must be positive")
        if (
            layer.resistivity_ohm_m <= 0.0
            or not math.isfinite(layer.resistivity_ohm_m)
        ):
            raise ValueError(
                f"{layer.name}: resistivity_ohm_m must be positive"
            )
        return layer


@dataclass(frozen=True)
class CurrentFieldTerminal:
    name: str
    pad: str
    current_a: complex
    cells: tuple[NamedNode, ...]


@dataclass(frozen=True)
class CurrentFieldVerticalSegment:
    upper_layer: str
    lower_layer: str
    resistance_ohm: float
    length_mm: float
    # The plated barrel of the connection, when the mapping states one
    # (``barrel``: ``outer_diameter_mm`` and ``drill_diameter_mm``, as
    # geometry.cad_import writes it from the STEP solid).
    barrel_outer_diameter_mm: float | None = None
    barrel_drill_diameter_mm: float = 0.0
    # The cross-section whose skin effect scales ``resistance_ohm`` at the
    # solve frequency: the barrel's, or ``resistance_barrel`` for a barrel the
    # front end laid on several cells (each carrying a share of it), whose
    # inductance is those cells' columns and not the barrel's own.
    skin_outer_diameter_mm: float | None = None
    skin_drill_diameter_mm: float = 0.0

    def resistance_at(self, frequency_hz: float, resistivity_ohm_m: float) -> float:
        """``resistance_ohm`` at a frequency: the DC value times the barrel's Rac/Rdc."""
        if self.skin_outer_diameter_mm is None:
            return self.resistance_ohm
        return self.resistance_ohm * tube_resistance_ratio(
            0.5e-3 * self.skin_outer_diameter_mm,
            0.5e-3 * self.skin_drill_diameter_mm,
            frequency_hz,
            resistivity_ohm_m,
        )


def _barrel_section(barrel: Mapping[str, Any], name: Any) -> tuple[float | None, float]:
    """``(outer, drill)`` diameters of a stated barrel in mm, or ``(None, 0)`` when none is stated."""
    outer = barrel.get("outer_diameter_mm")
    drill = 0.0 if barrel.get("solid_pin") else float(barrel.get("drill_diameter_mm") or 0.0)
    if outer is None:
        return None, 0.0
    outer = float(outer)
    if not math.isfinite(outer) or outer <= 0.0 or not (0.0 <= drill < outer):
        raise ValueError(
            f"vertical connection {name}: a barrel needs "
            "0 <= drill_diameter_mm < outer_diameter_mm"
        )
    return outer, drill


def _parse_geometry(value: Mapping[str, Any]) -> dict[str, Any]:
    """The conductor of a current-field mapping: grid, layers, copper, vertical connections, regions.

    Shared by every contract that states copper the way ``current-field-problem/v2`` does; the
    keys of the result are the field names of :class:`CurrentFieldProblem`.
    """
    grid = value.get("grid") or {}
    rows = int(grid["rows"])
    columns = int(grid["columns"])
    if rows < 1 or columns < 1:
        raise ValueError("grid shape must be positive")
    tensor: TensorGrid | None = None
    if "x_edges_mm" in grid or "y_edges_mm" in grid:
        # Schema v2: the grid lines themselves, in millimetres; graded or not.
        x_edges = np.asarray(grid["x_edges_mm"], dtype=np.float64) * 1e-3
        y_edges = np.asarray(grid["y_edges_mm"], dtype=np.float64) * 1e-3
        if x_edges.size != columns + 1 or y_edges.size != rows + 1:
            raise ValueError("x_edges_mm and y_edges_mm must hold columns + 1 and rows + 1 lines")
        tensor = TensorGrid(x_edges, y_edges)
        pitch_mm = float(tensor.pitch_x_m[0]) * 1e3 if tensor.is_uniform else None
    else:
        pitch_mm = float(grid["pitch_mm"])
        if not math.isfinite(pitch_mm) or pitch_mm <= 0.0:
            raise ValueError("grid pitch must be positive")
    layers = tuple(
        sorted(
            (
                CurrentFieldLayer.from_mapping(item)
                for item in (value.get("layers") or [])
            ),
            key=lambda item: item.order,
        )
    )
    if not layers:
        raise ValueError("at least one conductor layer is required")
    if tuple(layer.order for layer in layers) != tuple(range(len(layers))):
        raise ValueError("layers must use contiguous physical order")
    names = tuple(layer.name for layer in layers)
    names_set = set(names)
    if len(names) != len(names_set):
        raise ValueError("layer names must be unique")
    masks = value.get("copper_by_layer") or {}
    if set(masks) != names_set:
        raise ValueError("copper_by_layer must match the resolved layers")
    copper = {
        name: frozenset(
            (int(cell["x"]), int(cell["y"])) for cell in masks[name]
        )
        for name in names
    }
    for name, cells in copper.items():
        if not cells:
            raise ValueError(f"{name}: conductor mask must not be empty")
        if any(
            not (0 <= x < columns and 0 <= y < rows)
            for x, y in cells
        ):
            raise ValueError(f"{name}: conductor cell lies outside the grid")

    vertical: list[
        tuple[str, tuple[int, int], CurrentFieldVerticalSegment]
    ] = []
    layer_order = {layer.name: layer.order for layer in layers}
    vertical_keys: set[tuple[int, int, str, str]] = set()
    for connection in value.get("vertical_connections") or []:
        cell_value = connection.get("cell") or {}
        cell = (int(cell_value["x"]), int(cell_value["y"]))
        barrel = connection.get("barrel") or {}
        outer, drill = _barrel_section(barrel, connection.get("name"))
        # ``resistance_barrel``: the section only scales the resistance with
        # frequency; ``barrel`` also gives the connection its own inductance.
        skin_outer, skin_drill = (
            (outer, drill) if outer is not None
            else _barrel_section(connection.get("resistance_barrel") or {}, connection.get("name"))
        )
        for segment in connection.get("segments") or []:
            upper = str(segment["upper_layer"])
            lower = str(segment["lower_layer"])
            if upper not in names_set or lower not in names_set:
                raise ValueError(
                    f"vertical connection {connection.get('name')} "
                    "names an unknown layer"
                )
            if layer_order[upper] >= layer_order[lower]:
                raise ValueError(
                    "vertical segment must be ordered front to back"
                )
            if cell not in copper[upper] or cell not in copper[lower]:
                raise ValueError(
                    f"vertical connection {connection.get('name')} "
                    "must land on conductor at both layers"
                )
            resistance = float(segment["resistance_ohm"])
            length = float(segment["length_mm"])
            if (
                not math.isfinite(resistance)
                or not math.isfinite(length)
                or resistance <= 0.0
                or length <= 0.0
            ):
                raise ValueError(
                    "vertical segment resistance and length must be positive"
                )
            key = (cell[0], cell[1], upper, lower)
            if key in vertical_keys:
                raise ValueError("duplicate vertical connection segment")
            vertical_keys.add(key)
            vertical.append(
                (
                    str(connection.get("name") or ""),
                    cell,
                    CurrentFieldVerticalSegment(
                        upper_layer=upper,
                        lower_layer=lower,
                        resistance_ohm=resistance,
                        length_mm=length,
                        barrel_outer_diameter_mm=outer,
                        barrel_drill_diameter_mm=drill if outer is not None else 0.0,
                        skin_outer_diameter_mm=skin_outer,
                        skin_drill_diameter_mm=skin_drill if skin_outer is not None else 0.0,
                    ),
                )
            )

    regions: dict[str, dict[tuple[int, int], int]] | None = None
    if value.get("cell_regions"):
        regions = {}
        for name, items in (value.get("cell_regions") or {}).items():
            if name not in names_set:
                raise ValueError(f"cell_regions names an unknown layer {name!r}")
            regions[name] = {(int(item["x"]), int(item["y"])): int(item["region"]) for item in items}
            if any(cell not in copper[name] for cell in regions[name]):
                raise ValueError(f"{name}: a cell region lies off the conductor")

    # Optional covered fraction of the faces the branches cross (from
    # ``rasterize_board(faces=True)``): per layer, ``x`` and ``y`` lists of
    # [x, y, coverage, offset] for the branch from cell (x, y) to (x + 1, y),
    # respectively (x, y + 1); an unlisted branch's face is covered whole.
    faces: dict[str, tuple[dict[tuple[int, int], tuple[float, float]], dict[tuple[int, int], tuple[float, float]]]] | None = None
    if value.get("copper_faces_by_layer"):
        faces = {}
        for name, item in (value.get("copper_faces_by_layer") or {}).items():
            if name not in names_set:
                raise ValueError(f"copper_faces_by_layer names an unknown layer {name!r}")
            parsed = []
            for axis, step in (("x", (1, 0)), ("y", (0, 1))):
                table: dict[tuple[int, int], tuple[float, float]] = {}
                for x, y, cover, offset in item.get(axis) or []:
                    cell, other = (int(x), int(y)), (int(x) + step[0], int(y) + step[1])
                    if cell not in copper[name] or other not in copper[name]:
                        raise ValueError(f"{name}: a {axis} face lies between cells that are not both copper")
                    if not (0.0 <= float(cover) <= 1.0 and -0.5 <= float(offset) <= 0.5):
                        raise ValueError(f"{name}: a face's coverage must lie in [0, 1] and its offset in [-0.5, 0.5]")
                    table[cell] = (float(cover), float(offset))
                parsed.append(table)
            faces[name] = (parsed[0], parsed[1])
        if pitch_mm is None:
            raise ValueError("face coverage needs a uniform grid")

    return {
        "rows": rows,
        "columns": columns,
        "pitch_mm": pitch_mm,
        "grid": tensor,
        "layers": layers,
        "copper_by_layer": copper,
        "vertical_segments": tuple(vertical),
        "cell_regions": regions,
        "copper_faces": faces,
    }


@dataclass(frozen=True)
class CurrentFieldProblem:
    name: str
    role: str
    frequency_hz: float
    rows: int
    columns: int
    pitch_mm: float | None
    layers: tuple[CurrentFieldLayer, ...]
    copper_by_layer: Mapping[str, frozenset[tuple[int, int]]]
    vertical_segments: tuple[
        tuple[str, tuple[int, int], CurrentFieldVerticalSegment], ...
    ]
    terminals: tuple[CurrentFieldTerminal, ...]
    source_board_sha256: str | None
    grid: TensorGrid | None = None
    # Optional region per conductor cell, by layer: two adjacent cells of
    # different non-zero regions are not joined (two nets closer than a cell);
    # region 0, the default for an unlisted cell, joins any neighbour.
    cell_regions: Mapping[str, Mapping[tuple[int, int], int]] | None = None
    # Optional face coverage by layer: (x-branch faces, y-branch faces), each
    # {cell: (coverage, offset)}; see _parse_geometry.
    copper_faces: Mapping[str, tuple[Mapping[tuple[int, int], tuple[float, float]], Mapping[tuple[int, int], tuple[float, float]]]] | None = None

    @property
    def is_uniform(self) -> bool:
        return self.grid is None or self.grid.is_uniform

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CurrentFieldProblem":
        schema = str(value.get("schema") or "")
        if schema not in (CURRENT_FIELD_PROBLEM_SCHEMA, CURRENT_FIELD_PROBLEM_SCHEMA_V2):
            raise ValueError(f"unsupported current-field problem schema: {schema}")
        geometry = _parse_geometry(value)
        copper = geometry["copper_by_layer"]
        names_set = {layer.name for layer in geometry["layers"]}
        terminals: list[CurrentFieldTerminal] = []
        for item in value.get("terminals") or []:
            cells = tuple(
                (
                    str(cell["layer"]),
                    int(cell["x"]),
                    int(cell["y"]),
                )
                for cell in item.get("cells") or []
            )
            if not cells:
                raise ValueError(f"terminal {item.get('name')} has no cells")
            if any(layer not in names_set for layer, _, _ in cells):
                raise ValueError(
                    f"terminal {item.get('name')} names an unknown layer"
                )
            if any(
                (x, y) not in copper[layer]
                for layer, x, y in cells
            ):
                raise ValueError(
                    f"terminal {item.get('name')} cell is not conductor"
                )
            name = str(item.get("name") or "")
            pad = str(item.get("pad") or "")
            if not name or not pad:
                raise ValueError("terminal name and pad are required")
            terminals.append(
                CurrentFieldTerminal(
                    name=name,
                    pad=pad,
                    current_a=_complex_value(
                        item.get("current_a", 0.0),
                        field=f"terminal {item.get('name')} current",
                    ),
                    cells=cells,
                )
            )
        if len(terminals) < 2:
            raise ValueError("at least two terminals are required")
        if len({terminal.name for terminal in terminals}) != len(terminals):
            raise ValueError("terminal names must be unique")
        if len({terminal.pad for terminal in terminals}) != len(terminals):
            raise ValueError("terminal pads must be unique")
        current_sum = sum(
            (terminal.current_a for terminal in terminals), start=0.0j
        )
        tolerance = float(value.get("current_balance_tolerance_a", 1e-9))
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(
                "current_balance_tolerance_a must be finite and non-negative"
            )
        if abs(current_sum) > tolerance:
            raise ValueError(f"terminal currents sum to {current_sum} A")
        if not any(abs(terminal.current_a) > tolerance for terminal in terminals):
            raise ValueError("terminal excitation must be non-zero")

        problem = cls(
            name=str(value.get("name") or ""),
            role=str(value.get("role") or ""),
            frequency_hz=float(value.get("frequency_hz", 0.0)),
            terminals=tuple(terminals),
            source_board_sha256=(
                None
                if value.get("source_board_sha256") is None
                else str(value.get("source_board_sha256"))
            ),
            **geometry,
        )
        if not problem.name or not problem.role:
            raise ValueError("problem name and role are required")
        if problem.frequency_hz < 0.0 or not math.isfinite(problem.frequency_hz):
            raise ValueError("frequency_hz must be finite and non-negative")
        return problem


@dataclass
class CurrentFieldSolveResult:
    """Sheet result mapped back to the problem's named nodes."""

    metrics: dict[str, Any]
    voltage: dict[NamedNode, float]
    current_density: dict[NamedNode, float]
    voltage_phasor: dict[NamedNode, complex]
    current_density_phasor: dict[NamedNode, tuple[complex, complex]]


@dataclass(frozen=True)
class _SheetContext:
    problem: CurrentFieldProblem
    filament_of: Mapping[str, tuple[int, ...]]
    name_of_filament: Mapping[int, str]
    filament_counts: Mapping[str, int]
    skin_depth_by_layer_m: Mapping[str, float]
    via_name_by_key: Mapping[tuple[int, int, int, int], str] = field(default_factory=dict)


def _nearest_filament(
    indices: Sequence[int],
    target_z_m: float,
    stackup: SheetStackup,
) -> int:
    return min(
        indices,
        key=lambda index: abs(stackup.layers[index].z_m - target_z_m),
    )


def build_current_field_sheet_inputs(
    value: Mapping[str, Any] | CurrentFieldProblem,
    settings: Mapping[str, Any] | None = None,
) -> tuple[SheetMesh, SheetInductanceOperator, list[Terminal], _SheetContext]:
    """Compile schema v1 into the sheet solver's native mesh."""
    problem = (
        value if isinstance(value, CurrentFieldProblem) else CurrentFieldProblem.from_mapping(value)
    )
    mesh, operator, geometry = _sheet_geometry(problem, dict(settings or {}))
    return mesh, operator, _sheet_terminals(problem, geometry), _sheet_context(problem, geometry)


@dataclass(frozen=True)
class _SheetGeometry:
    """What a problem's terminals and fields are mapped through, shared by problems of one geometry."""

    filament_of: Mapping[str, tuple[int, ...]]
    layer_by_name: Mapping[str, CurrentFieldLayer]
    # (row, col, lower filament, upper filament) of each vertical branch -> its connection's name
    via_name_by_key: Mapping[tuple[int, int, int, int], str] = field(default_factory=dict)
    # whether the edge branches were cut into strands, and the faces' coverage applied
    edge_strands: bool = False
    face_coverage: bool = False
    # The preconditioner the solve takes when the settings leave it ``auto`` on the
    # CPU (see :func:`solver_path`), and the path's name for the metrics; ``None``
    # leaves the choice to the solve (the device, or an explicit preconditioner).
    preconditioner: str | None = None
    solver_path: str | None = None


THICKNESS_MODELS = ("auto", "faces", "filaments")
# Layers thicker than this (e.g. a 3.5 mm copper inlay, where the thickness is
# many times the in-plane pitch) keep graded thickness filaments under ``auto``;
# PCB foils up to 0.5 mm take two face sheets once skin splitting is needed.
FACE_AUTO_MAX_THICKNESS_M = 0.5e-3


def _filament_cuts(
    layers: Sequence[CurrentFieldLayer],
    frequency_hz: float,
    settings: Mapping[str, Any],
    *,
    uniform: bool = True,
    reference_frequency_hz: float | None = None,
) -> dict[str, Any]:
    """How each layer's thickness is cut into filaments at one frequency.

    ``thickness_model``:
    - ``"auto"`` (default): uses two face sheets (:func:`face_sheets`) for PCB
      foils (up to :data:`FACE_AUTO_MAX_THICKNESS_M`) on uniform grids with
      edge strands enabled whenever skin splitting would otherwise require more
      than one filament (at ``reference_frequency_hz`` when given, e.g. the top
      frequency of a port sweep, so one mesh serves the whole sweep).  Single-
      filament low-frequency solves, thick inlays, pFFT graded grids and
      ``edge_strands=False`` stay on :func:`graded_filaments`.
    - ``"faces"``: two face sheets for every layer above DC.
    - ``"filaments"``: graded thickness filaments for every layer.
    """
    model = str(settings.get("thickness_model", "auto"))
    if model not in THICKNESS_MODELS:
        raise ValueError("thickness_model must be 'auto', 'faces' or 'filaments'")
    cells_per_skin = float(settings.get("cells_per_skin_depth", 4.0))
    max_filaments = int(settings.get("maximum_filaments", 64))
    if model == "faces" and frequency_hz > 0.0:
        return {
            layer.name: face_sheets(
                layer.thickness_mm * 1e-3, layer.center_z_mm * 1e-3, frequency_hz,
                resistivity_ohm_m=layer.resistivity_ohm_m,
            )
            for layer in layers
        }
    if model == "filaments" or frequency_hz <= 0.0:
        return {
            layer.name: graded_filaments(
                layer.thickness_mm * 1e-3,
                layer.center_z_mm * 1e-3,
                frequency_hz,
                resistivity_ohm_m=layer.resistivity_ohm_m,
                cells_per_skin_depth=cells_per_skin,
                maximum_filaments=max_filaments,
            )
            for layer in layers
        }
    # model == "auto", frequency_hz > 0.0
    strands_allowed = (
        settings.get("edge_strands", "auto") is not False
        and bool(uniform)
        and str(settings.get("operator", "auto")) != "pfft"
    )
    ref_hz = frequency_hz if reference_frequency_hz is None else float(reference_frequency_hz)
    cuts: dict[str, Any] = {}
    for layer in layers:
        thickness_m = layer.thickness_mm * 1e-3
        center_z_m = layer.center_z_mm * 1e-3
        ref_cut = graded_filaments(
            thickness_m,
            center_z_m,
            ref_hz,
            resistivity_ohm_m=layer.resistivity_ohm_m,
            cells_per_skin_depth=cells_per_skin,
            maximum_filaments=max_filaments,
        )
        if strands_allowed and thickness_m <= FACE_AUTO_MAX_THICKNESS_M and len(ref_cut) > 1:
            cuts[layer.name] = face_sheets(
                thickness_m, center_z_m, frequency_hz, resistivity_ohm_m=layer.resistivity_ohm_m
            )
        elif ref_hz == frequency_hz:
            cuts[layer.name] = ref_cut
        else:
            cuts[layer.name] = graded_filaments(
                thickness_m,
                center_z_m,
                frequency_hz,
                resistivity_ohm_m=layer.resistivity_ohm_m,
                cells_per_skin_depth=cells_per_skin,
                maximum_filaments=max_filaments,
            )
    return cuts


def _sheet_geometry(
    problem: CurrentFieldProblem,
    settings: Mapping[str, Any],
    frequency_hz: float | None = None,
    *,
    reference_frequency_hz: float | None = None,
) -> tuple[SheetMesh, Any, _SheetGeometry]:
    """The mesh and the inductance operator of a problem; its terminals play no part.

    ``problem`` needs only the geometry fields :func:`_parse_geometry` gives.
    The thickness is cut for ``frequency_hz`` (default: the problem's own).
    """
    tensor = problem.grid if problem.grid is not None else TensorGrid.uniform(problem.pitch_mm * 1e-3, (problem.rows, problem.columns))
    pitch_m = problem.pitch_mm * 1e-3 if problem.pitch_mm is not None else None
    sheet_layers = []
    filament_of: dict[str, tuple[int, ...]] = {}
    frequency = problem.frequency_hz if frequency_hz is None else frequency_hz
    cuts = _filament_cuts(
        problem.layers,
        frequency,
        settings,
        uniform=tensor.is_uniform,
        reference_frequency_hz=reference_frequency_hz,
    )
    for layer in problem.layers:
        cut = cuts[layer.name]
        indices = tuple(
            range(len(sheet_layers), len(sheet_layers) + len(cut))
        )
        filament_of[layer.name] = indices
        sheet_layers.extend(cut.layers(layer.name, layer.resistivity_ohm_m))
    stackup = SheetStackup(tuple(sheet_layers))
    occupancy = np.zeros(
        (len(stackup), problem.rows, problem.columns), dtype=bool
    )
    for layer_name, cells in problem.copper_by_layer.items():
        for x, y in cells:
            if not (0 <= x < problem.columns and 0 <= y < problem.rows):
                raise ValueError(
                    f"{layer_name}: conductor cell {(x, y)} lies outside the grid"
                )
            for index in filament_of[layer_name]:
                occupancy[index, y, x] = True
    region = None
    if problem.cell_regions:
        region = np.zeros(occupancy.shape, dtype=np.int64)
        for layer_name, cells in problem.cell_regions.items():
            for (x, y), value in cells.items():
                for index in filament_of[layer_name]:
                    region[index, y, x] = int(value)

    vias: list[ViaBranch] = []
    for layer in problem.layers:
        cut = cuts[layer.name]
        if len(cut) > 1:
            vias.extend(
                filament_links(
                    cut,
                    (problem.rows, problem.columns),
                    pitch_m,
                    first_layer=filament_of[layer.name][0],
                    resistivity_ohm_m=layer.resistivity_ohm_m,
                    occupancy=occupancy,
                    cell_area_m2=tensor.cell_area_m2,
                )
            )
    layer_by_name = {layer.name: layer for layer in problem.layers}
    # A connection's barrel gives its own inductance (``barrel``, the default);
    # ``column`` keeps every vertical branch the cell's column.
    via_model = str(settings.get("via_self_inductance", "barrel"))
    if via_model not in {"barrel", "column"}:
        raise ValueError("via_self_inductance must be 'barrel' or 'column'")
    use_barrels = via_model == "barrel"
    seen: set[tuple[int, int, int, int]] = set()
    via_name_by_key: dict[tuple[int, int, int, int], str] = {}
    for connection_name, (x, y), segment in problem.vertical_segments:
        upper_indices = filament_of[segment.upper_layer]
        lower_indices = filament_of[segment.lower_layer]
        upper = _nearest_filament(
            upper_indices,
            layer_by_name[segment.lower_layer].center_z_mm * 1e-3,
            stackup,
        )
        lower = _nearest_filament(
            lower_indices,
            layer_by_name[segment.upper_layer].center_z_mm * 1e-3,
            stackup,
        )
        key = (y, x, lower, upper)
        if key in seen:
            continue
        seen.add(key)
        via_name_by_key[key] = connection_name or f"vertical_{y}_{x}"
        barrel = use_barrels and segment.barrel_outer_diameter_mm is not None
        vias.append(
            ViaBranch(
                row=y,
                col=x,
                lower_layer=lower,
                upper_layer=upper,
                resistance_ohm=segment.resistance_at(
                    frequency, layer_by_name[segment.upper_layer].resistivity_ohm_m
                ),
                barrel_radius_m=0.5e-3 * segment.barrel_outer_diameter_mm if barrel else None,
                barrel_bore_radius_m=0.5e-3 * segment.barrel_drill_diameter_mm if barrel else 0.0,
            )
        )
    mesh = SheetMesh(
        (problem.rows, problem.columns),
        pitch_m,
        stackup,
        occupancy,
        vias=tuple(vias),
        grid=tensor,
        region=region,
    )
    # The convolution operator needs a uniform grid; a graded one takes the
    # precorrected FFT.  ``operator`` in the settings forces either.
    choice = str(settings.get("operator", "auto"))
    if choice not in {"auto", "fft", "pfft"}:
        raise ValueError("operator must be 'auto', 'fft' or 'pfft'")
    if choice == "fft" and not tensor.is_uniform:
        raise ValueError("the convolution operator needs a uniform grid; use operator='pfft'")
    if choice == "pfft" or (choice == "auto" and not tensor.is_uniform):
        operator: Any = PfftSheetInductanceOperator(
            mesh,
            grid_pitch_m=settings.get("pfft_grid_pitch_m"),
            order=int(settings.get("pfft_order", 3)),
            near_radius_cells=int(settings.get("pfft_near_radius_cells", 4)),
        )
    else:
        operator = SheetInductanceOperator(
            mesh.shape,
            pitch_m,
            stackup,
            vertical_levels=mesh.vertical_levels,
        )

    # Edge strands: the branches along the copper's edges cut across their
    # width, the first strand half a skin depth wide at this frequency unless
    # ``edge_strand_first_um`` says otherwise.  See :mod:`.edge_strands`.
    # ``edge_strands`` "auto" (default) cuts them wherever they are built: on
    # the CPU or the device, with the uniform convolution operator and the
    # near preconditioner, above zero frequency (without them R per length was
    # 22 to 27 % low at 30-150 MHz on a 1.2 mm strip pair at 0.1 mm, with
    # them within 1.4 % of a 2D FEM).  True asks for them and refuses a
    # setup that cannot have them; False leaves them out.
    strand_frequency = problem.frequency_hz if frequency_hz is None else frequency_hz
    preconditioner, path = solver_path(mesh, settings)
    # Strands and face coverage need the near preconditioner (only the near
    # factor knows the cut branches): with block or diagonal, explicit or the
    # path's, "auto" leaves both out.
    near_only = str(preconditioner or settings.get("preconditioner", "auto")) not in ("block", "diagonal")
    requested = settings.get("edge_strands", "auto")
    if requested == "auto":
        edge = strand_frequency > 0.0 and near_only and isinstance(operator, SheetInductanceOperator)
    elif isinstance(requested, bool):
        edge = requested and strand_frequency > 0.0
    else:
        raise ValueError("edge_strands must be 'auto', true or false")
    coverage = _branch_coverage(mesh, problem, filament_of) if problem.copper_faces else None
    if coverage and not near_only:
        if preconditioner is None:  # named in the settings; the path's own warning covers its block
            warnings.warn(
                "face coverage left out: the solve takes the block or diagonal preconditioner, which cannot carry "
                "cut branches", RuntimeWarning, stacklevel=2,
            )
        coverage = None
    if edge or coverage:
        if not isinstance(operator, SheetInductanceOperator):
            raise ValueError("edge strands and face coverage need the uniform convolution operator")
        from .edge_strands import EDGE_STRAND_GROWTH, EDGE_STRAND_RADIUS_CELLS, stranded_mesh

        first = settings.get("edge_strand_first_um")
        if not edge:
            first_m = None
        elif first is None:
            resistivity = min(layer.resistivity_ohm_m for layer in problem.layers)
            first_m = 0.5 * skin_depth_m(strand_frequency, resistivity)
        else:
            first_m = float(first) * 1e-6
        mesh = stranded_mesh(
            mesh, operator, first_m,
            growth=float(settings.get("edge_strand_growth", EDGE_STRAND_GROWTH)),
            radius_cells=int(settings.get("edge_strand_radius_cells", EDGE_STRAND_RADIUS_CELLS)),
            coverage=coverage,
            inductance=strand_frequency > 0.0,
        )

    return mesh, operator, _SheetGeometry(
        filament_of=filament_of, layer_by_name=layer_by_name, via_name_by_key=via_name_by_key,
        edge_strands=bool(edge), face_coverage=bool(coverage), preconditioner=preconditioner, solver_path=path,
    )


def solver_path(mesh: SheetMesh, settings: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """``(preconditioner, path)`` of a CPU solve whose settings leave the preconditioner ``auto``.

    The paths in order of preference (user decision, 2026-11-12 and 2026-11-20):

    1. ``mumps+near``: the C++ core links MUMPS; near at every size.
    2. ``superlu+near``: no MUMPS; near factored by SuperLU below
       :data:`AUTO_BLOCK_FROM_UNKNOWNS` unknowns.
    3. ``superlu+block``: no MUMPS from that size on, where SuperLU's near
       factor would not fit; block cannot carry edge strands or face
       coverage, so both are left out (with a warning).
    4. ``scipy``: no C++ core at all; the NumPy/SciPy paths, with 2 or 3 by size.

    The size is the mesh's branches and nodes, an upper bound of the solve's
    unknowns, so the choice is made once, before the branches are cut.
    ``(None, None)`` on the device or for an explicit preconditioner.
    """
    if str(settings.get("execution_backend", "cpu")) == "cuda":
        return None, None
    if str(settings.get("preconditioner", "auto")) != "auto":
        return None, None
    factorization = resolve_near_factorization(str(settings.get("near_factorization", "auto")))
    preconditioner = choose_preconditioner(int(mesh.branch_count) + int(mesh.node_count), factorization)
    if _backend.core() is None:
        path = "scipy"
        _warn_once("scipy", "the C++ core is not built: pcb-analysis runs its NumPy/SciPy paths (slower)")
    else:
        prefix = {"mkl_pardiso": "mkl_pardiso+", "mumps_quasi_definite": "mumps+"}.get(factorization, "superlu+")
        path = prefix + preconditioner
    if preconditioner == "block":
        warnings.warn(
            f"no MUMPS and {int(mesh.branch_count) + int(mesh.node_count)} unknowns (from "
            f"{AUTO_BLOCK_FROM_UNKNOWNS}): solved with SuperLU and the block preconditioner, without edge strands "
            "or face coverage (build the C++ core with -DPCB_NATIVE_MUMPS=ON for near with both)",
            RuntimeWarning, stacklevel=3,
        )
    return preconditioner, path


_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def _branch_coverage(
    mesh: SheetMesh, problem: CurrentFieldProblem, filament_of: Mapping[str, tuple[int, ...]]
) -> dict[int, tuple[float, float]]:
    """``{branch: (coverage, offset)}`` for the in-plane branches whose face the copper covers in part.

    A layer cut into filaments has its face coverage on every filament: the
    copper's outline does not change through its thickness.
    """
    by_layer: dict[int, tuple[Mapping, Mapping]] = {}
    for name, (x_faces, y_faces) in (problem.copper_faces or {}).items():
        for index in filament_of[name]:
            by_layer[index] = (x_faces, y_faces)
    coverage: dict[int, tuple[float, float]] = {}
    position = 0
    for axis, group in ((0, mesh.branch_x), (1, mesh.branch_y)):
        for layer, row, col in group:
            faces = by_layer.get(layer)
            if faces is not None:
                # The contract's cells are (x, y) = (col, row).
                found = faces[axis].get((col, row))
                if found is not None:
                    coverage[position] = found
            position += 1
    return coverage


def _sheet_terminals(problem: CurrentFieldProblem, geometry: _SheetGeometry) -> list[Terminal]:
    filament_of, layer_by_name = geometry.filament_of, geometry.layer_by_name
    terminals: list[Terminal] = []
    for terminal in problem.terminals:
        by_layer: dict[str, list[tuple[int, int]]] = {}
        for layer, x, y in terminal.cells:
            by_layer.setdefault(layer, []).append((y, x))
        share = terminal.current_a / len(by_layer)
        for layer_name, cells in sorted(
            by_layer.items(),
            key=lambda item: layer_by_name[item[0]].order,
        ):
            terminals.append(
                Terminal(
                    name=f"{terminal.pad}#{layer_name}",
                    layer=filament_of[layer_name][0],
                    cells=tuple(sorted(cells)),
                    current_a=share,
                )
            )
    return terminals


def _sheet_context(problem: CurrentFieldProblem, geometry: _SheetGeometry) -> _SheetContext:
    filament_of = geometry.filament_of
    name_of_filament = {
        index: name
        for name, indices in filament_of.items()
        for index in indices
    }
    return _SheetContext(
        problem=problem,
        filament_of=filament_of,
        name_of_filament=name_of_filament,
        filament_counts={name: len(indices) for name, indices in filament_of.items()},
        via_name_by_key=geometry.via_name_by_key,
        skin_depth_by_layer_m={
            layer.name: skin_depth_m(
                problem.frequency_hz, layer.resistivity_ohm_m
            )
            for layer in problem.layers
        },
    )


def solve_current_field_problem(
    value: Mapping[str, Any] | CurrentFieldProblem,
    settings: Mapping[str, Any] | None = None,
) -> CurrentFieldSolveResult:
    """Solve schema v1 and return fields keyed by original layer names."""
    return solve_current_field_problems([value], settings)[0]


def solve_current_field_problems(
    values: Sequence[Mapping[str, Any] | CurrentFieldProblem],
    settings: Mapping[str, Any] | None = None,
) -> list[CurrentFieldSolveResult]:
    """Solve several problems, in the order given, sharing what their geometry shares.

    Problems that differ only in their terminals (and name, role and source)
    are one conductor driven several ways: its mesh and inductance operator
    are built once and the excitations solved together
    (:func:`~electrical.sheet_peec.sheet_peec.solve_sheet_cases`), each to
    the same bits it gets alone.  On CUDA each problem is solved on its own.
    """
    settings = dict(settings or {})
    execution_backend = str(settings.get("execution_backend", "cpu"))
    if execution_backend not in {"cpu", "cuda"}:
        raise ValueError(
            "execution_backend must be 'cpu' or 'cuda'"
        )
    if settings.get("fallback_backend") is not None:
        raise ValueError(
            "current-field sheet solves do not allow implicit backend fallback"
        )
    problems = [
        value if isinstance(value, CurrentFieldProblem) else CurrentFieldProblem.from_mapping(value)
        for value in values
    ]
    groups: list[list[int]] = []
    for index, problem in enumerate(problems):
        for members in groups:
            if _same_geometry(problems[members[0]], problem):
                members.append(index)
                break
        else:
            groups.append([index])
    results: list[CurrentFieldSolveResult | None] = [None] * len(problems)
    width = 1
    if execution_backend == "cpu" and len(groups) > 1:
        estimates = [conductor_bytes(problems[members[0]], settings) for members in groups]
        largest = max(conductor_unknowns(problems[members[0]], settings)[0] for members in groups)
        if largest >= CONDUCTOR_PROCESS_FROM_UNKNOWNS:
            width = conductor_width(estimates, thread_budget())
        # largest first, so that the last to finish is a small one
        groups = [groups[k] for k in sorted(range(len(groups)), key=lambda k: -estimates[k])]

    if width == 1:
        for members in groups:
            for index, result in zip(members, _solve_conductor([problems[k] for k in members], settings, 1)):
                results[index] = result
    else:
        # Conductors share nothing, so they are solved side by side, each in
        # a process of its own on an even share of the budget and of the free
        # memory; each gets the bits it gets alone.  Threads would share one
        # interpreter: on five full-board conductors (1.1M unknowns each) the
        # GMRES steps queued on its lock and five side by side took 0.86 of
        # the time one by one, against 0.27 in processes.
        threads = max(1, thread_budget() // width)
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=width, mp_context=context) as pool:
            futures = [
                (members, pool.submit(_solve_conductor_in_process, [problems[k] for k in members], settings, width, threads))
                for members in groups
            ]
            for members, future in futures:
                for index, result in zip(members, future.result()):
                    results[index] = result
    return [result for result in results if result is not None]


def _solve_conductor(
    problems: Sequence[CurrentFieldProblem], settings: Mapping[str, Any], width: int
) -> list[CurrentFieldSolveResult]:
    """Solve the problems of one conductor (one geometry, several excitations) together."""
    execution_backend = str(settings.get("execution_backend", "cpu"))
    first = problems[0]
    mesh, operator, geometry = _sheet_geometry(first, settings)
    terminal_sets = [_sheet_terminals(problem, geometry) for problem in problems]
    solve_arguments = {
        "frequency_hz": first.frequency_hz,
        "tolerance": float(settings.get("relative_tolerance", 1e-9)),
        "max_iterations": int(settings.get("maximum_iterations", 200)),
        "restart": int(settings.get("restart", 120)),
        "preconditioner": geometry.preconditioner or str(settings.get("preconditioner", "auto")),
    }
    if execution_backend == "cuda":
        from .sheet_cuda import solve_sheet_cases_cuda

        # Every case of one conductor in one call: the operator goes to
        # the device once and cases that drive the same components share
        # the factored preconditioner, as on the CPU.  (One call a case
        # moved the operator and refactored for each of a hot loop's
        # capacitors.)
        solved = [
            (solution, dict(telemetry.as_metrics(), edge_strands=geometry.edge_strands,
                            face_coverage=geometry.face_coverage))
            for solution, telemetry in solve_sheet_cases_cuda(
                mesh,
                operator,
                terminal_sets,
                device_id=int(settings.get("device_id", 0)),
                near_factorization=str(settings.get("near_factorization", "auto")),
                near_regularization=float(settings.get("near_regularization", 1e-8)),
                **solve_arguments,
            )
        ]
    else:
        near_factorization = resolve_near_factorization(str(settings.get("near_factorization", "auto")))
        factor_threads = resolve_near_factor_threads(settings.get("near_factor_threads"), near_factorization)
        backend_metrics = {
            "backend": "sheet_peec",
            "resolved_backend": "numpy-scipy-sheet-peec",
            "fallback_used": False,
            "near_factorization": near_factorization,
            "near_factor_threads": factor_threads,
            "conductor_width": width,
            "edge_strands": geometry.edge_strands,
            "face_coverage": geometry.face_coverage,
            "solver_path": geometry.solver_path,
        }
        with memory_share(1.0 / width):
            solved = [
                (solution, dict(backend_metrics, lockstep_columns=solution.lockstep_columns))
                for solution in solve_sheet_cases(
                    mesh, operator, terminal_sets, near_factorization=near_factorization,
                    near_regularization=(
                        None if settings.get("near_regularization") is None
                        else float(settings["near_regularization"])
                    ),
                    near_factor_threads=factor_threads,
                    **solve_arguments,
                )
            ]
    return [
        _field_result(mesh, operator, solution, terminals, _sheet_context(problem, geometry), metrics)
        for problem, terminals, (solution, metrics) in zip(problems, terminal_sets, solved)
    ]


def _solve_conductor_in_process(
    problems: Sequence[CurrentFieldProblem], settings: Mapping[str, Any], width: int, threads: int
) -> list[CurrentFieldSolveResult]:
    """:func:`_solve_conductor` in a worker process, on its share of the budget."""
    set_thread_budget(threads)
    return _solve_conductor(problems, settings, width)


# Peak memory of one conductor's solve, per saddle-point unknown (branches and
# nodes, every filament counted): a constant and a part per filament of its
# layer, because the near factor couples a branch to the branches of every
# filament of its layer above it.  Measured with near + MUMPS (peak RSS of the
# whole solve, Flow2): 6.4 KB at one filament (EVM-2L hot loop, 0.1 mm,
# 442k unknowns, 2.84 GB) and 22.7 KB at seven (its PGND real fill at 30 MHz,
# 2.45M unknowns, 55.7 GB); the line through them, a quarter added.  SciPy's
# SuperLU, where the core lacks MUMPS, peaks at 8 to 10 KB at one filament
# (sheet_peec.AUTO_BLOCK_FROM_UNKNOWNS) and is taken to grow the same way.
CONDUCTOR_BYTES_PER_UNKNOWN = 4_600
CONDUCTOR_BYTES_PER_UNKNOWN_PER_FILAMENT = 3_400
SUPERLU_MEMORY_RATIO = 1.5
# Conductors solved side by side may together take this fraction of the memory
# available when the call starts.
CONDUCTOR_MEMORY_FRACTION = 0.5
# A worker process costs its start (an interpreter, NumPy, SciPy, this
# package) and the copy of its problems and results, a few seconds; below this
# many unknowns in the largest conductor a call's conductors are solved one
# after another in the caller's process.
CONDUCTOR_PROCESS_FROM_UNKNOWNS = 100_000


def conductor_unknowns(problem: CurrentFieldProblem, settings: Mapping[str, Any]) -> tuple[int, int]:
    """A conductor's saddle-point unknowns and the most filaments any of its layers is cut into.

    Counted without building the mesh: a node per occupied cell and filament,
    a branch per pair of neighbours on a filament, the vertical segments.
    """
    cuts = _filament_cuts(problem.layers, problem.frequency_hz, settings, uniform=problem.is_uniform)
    unknowns = len(problem.vertical_segments)
    for layer in problem.layers:
        cells = problem.copper_by_layer[layer.name]
        pairs = sum((x + 1, y) in cells for x, y in cells) + sum((x, y + 1) in cells for x, y in cells)
        unknowns += len(cuts[layer.name]) * (len(cells) + pairs)
    filaments = max((len(cuts[layer.name]) for layer in problem.layers), default=1)
    return unknowns, filaments


def conductor_bytes(problem: CurrentFieldProblem, settings: Mapping[str, Any]) -> int:
    """Memory the solve of one conductor is reckoned to take, from its cells alone."""
    unknowns, filaments = conductor_unknowns(problem, settings)
    per_unknown = CONDUCTOR_BYTES_PER_UNKNOWN + CONDUCTOR_BYTES_PER_UNKNOWN_PER_FILAMENT * filaments
    if resolve_near_factorization(str(settings.get("near_factorization", "auto"))) == "superlu":
        per_unknown *= SUPERLU_MEMORY_RATIO
    return int(per_unknown * unknowns)


def conductor_width(estimates: Sequence[int], budget: int) -> int:
    """How many conductors of a call to solve side by side, at least one.

    No more than there are conductors or budget threads, and only as many of
    the largest as fit together in :data:`CONDUCTOR_MEMORY_FRACTION` of the
    memory available (all of them when that is unknown).
    """
    width = min(len(estimates), max(1, int(budget)))
    if width < 2:
        return 1
    available = _available_memory_bytes()
    if available is None:
        return width
    allowance = CONDUCTOR_MEMORY_FRACTION * available
    taken = fitted = 0
    for estimate in sorted(estimates, reverse=True)[:width]:
        if taken + estimate > allowance:
            break
        taken += estimate
        fitted += 1
    return max(1, fitted)


def _same_geometry(first: CurrentFieldProblem, second: CurrentFieldProblem) -> bool:
    """Whether two problems are one conductor: everything but terminals, name, role and source agrees."""
    if (first.grid is None) != (second.grid is None):
        return False
    if first.grid is not None and second.grid is not None and not (
        np.array_equal(first.grid.x_edges_m, second.grid.x_edges_m)
        and np.array_equal(first.grid.y_edges_m, second.grid.y_edges_m)
    ):
        return False
    return (
        first.frequency_hz == second.frequency_hz
        and (first.rows, first.columns, first.pitch_mm) == (second.rows, second.columns, second.pitch_mm)
        and first.layers == second.layers
        and dict(first.copper_by_layer) == dict(second.copper_by_layer)
        and first.vertical_segments == second.vertical_segments
        and _regions(first) == _regions(second)
        and _faces(first) == _faces(second)
    )


def _faces(problem: CurrentFieldProblem) -> dict[str, tuple[dict, dict]]:
    return {name: (dict(x), dict(y)) for name, (x, y) in (problem.copper_faces or {}).items()}


def _regions(problem: CurrentFieldProblem) -> dict[str, dict[tuple[int, int], int]]:
    return {name: dict(cells) for name, cells in (problem.cell_regions or {}).items()}


def _via_currents(
    mesh: SheetMesh, solution: Any, name_by_key: Mapping[tuple[int, int, int, int], str]
) -> dict[str, float]:
    """The current each named vertical connection carries, in amperes.

    A connection can stand on several cells -- a plated barrel on the cells its
    wall runs through, each a vertical branch under the connection's name.  Its
    current is the phasor sum of those branches, level by level; a connection
    through several layers carries the largest of its levels.  A branch with no
    name is its own connection.
    """
    offset = len(mesh.branch_x) + len(mesh.branch_y)
    sums: dict[tuple[str, int, int], complex] = {}
    for index, via in enumerate(mesh.via_branches):
        key = (via.row, via.col, via.lower_layer, via.upper_layer)
        name = name_by_key.get(key, f"vertical_{via.row}_{via.col}")
        level = (name, via.lower_layer, via.upper_layer)
        sums[level] = sums.get(level, 0.0) + complex(solution.branch_current[offset + index])
    out: dict[str, float] = {}
    for (name, _, _), value in sums.items():
        out[name] = max(out.get(name, 0.0), float(abs(value)))
    return out


def _field_result(
    mesh: SheetMesh,
    operator: Any,
    solution: Any,
    terminals: list[Terminal],
    context: _SheetContext,
    backend_metrics: Mapping[str, Any],
) -> CurrentFieldSolveResult:
    fields = sheet_fields(mesh, solution, terminals)
    phasor = cell_current_density_phasor(mesh, solution)

    voltage: dict[NamedNode, float] = {}
    voltage_phasor: dict[NamedNode, complex] = {}
    density: dict[NamedNode, float] = {}
    density_phasor: dict[NamedNode, tuple[complex, complex]] = {}
    for (index, row, col), value_at_cell in fields.current_density.items():
        name = context.name_of_filament[index]
        node = (name, col, row)
        # The optimizer has one cell through a physical copper layer's
        # thickness.  Preserve the peak volume density resolved by the
        # filaments rather than making the gate depend on filament count.
        if value_at_cell >= density.get(node, -1.0):
            density[node] = value_at_cell
            density_phasor[node] = phasor[(index, row, col)]
    for (index, row, col), mesh_index in mesh.node_index.items():
        name = context.name_of_filament[index]
        node = (name, col, row)
        if index == context.filament_of[name][0] or node not in voltage:
            voltage[node] = fields.voltage[(index, row, col)]
            voltage_phasor[node] = complex(solution.node_voltage[mesh_index])

    terminal_nodes = {
        cell
        for terminal in context.problem.terminals
        for cell in terminal.cells
    }
    density_values = np.fromiter(density.values(), dtype=float)
    bulk_density = np.fromiter(
        (
            value_at_cell
            for node, value_at_cell in density.items()
            if node not in terminal_nodes
        ),
        dtype=float,
    )
    metrics = dict(fields.metrics)
    metrics.update(backend_metrics)
    via_current = _via_currents(mesh, solution, context.via_name_by_key)
    face_sheet_layers = [
        layer.name
        for layer in context.problem.layers
        if any(mesh.stackup.layers[index].face_depth_m is not None for index in context.filament_of[layer.name])
    ]
    if not face_sheet_layers:
        resolved_thickness_model = "filaments"
    elif len(face_sheet_layers) == len(context.problem.layers):
        resolved_thickness_model = "faces"
    else:
        resolved_thickness_model = "mixed"
    metrics.update(
        {
            "thickness_model": resolved_thickness_model,
            "face_sheet_layers": face_sheet_layers,
            "bulk_p99_current_density_a_per_mm2": (
                float(np.percentile(bulk_density, 99.0))
                if bulk_density.size
                else 0.0
            ),
            "max_current_density_a_per_mm2": (
                float(density_values.max()) if density_values.size else 0.0
            ),
            "problem_schema": CURRENT_FIELD_PROBLEM_SCHEMA if context.problem.grid is None else CURRENT_FIELD_PROBLEM_SCHEMA_V2,
            "inductance_operator": type(operator).__name__,
            "grid_uniform": context.problem.is_uniform,
            "result_schema": CURRENT_FIELD_RESULT_SCHEMA,
            "problem_name": context.problem.name,
            "role": context.problem.role,
            "source_board_sha256": context.problem.source_board_sha256,
            "resolved_layers": [
                {
                    "name": layer.name,
                    "order": layer.order,
                    "center_z_mm": layer.center_z_mm,
                    "thickness_mm": layer.thickness_mm,
                    "resistivity_ohm_m": layer.resistivity_ohm_m,
                }
                for layer in context.problem.layers
            ],
            "filament_counts": dict(context.filament_counts),
            "skin_depth_by_layer_m": dict(context.skin_depth_by_layer_m),
            "vertical_connection_segment_count": len(
                context.problem.vertical_segments
            ),
            "branch_count": mesh.branch_count,
            "vertical_level_count": len(mesh.vertical_levels),
            "operator_kernel_bytes": operator.kernel_bytes,
            "current_density_definition": (
                "maximum_over_thickness_filaments_of_"
                "two_axis_branch_mean_magnitude"
            ),
            "physical_conductor_cell_count": len(density),
            "max_via_current_a": max(via_current.values(), default=0.0),
            "via_current_a_by_connection": via_current,
        }
    )
    return CurrentFieldSolveResult(
        metrics=metrics,
        voltage=voltage,
        current_density=density,
        voltage_phasor=voltage_phasor,
        current_density_phasor=density_phasor,
    )
