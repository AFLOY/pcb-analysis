"""Sheet PEEC: the 2.5D electrical solver of this repository.

A PCB is a few thin conductive sheets at known heights.  The inductance
operator is a two-dimensional transform per layer pair rather than a
three-dimensional one over the board's height; at zero frequency the solve
reproduces a resistor network to machine precision and above it the transform
path matches a dense assembly of the same operator.  The thickness of each
sheet is cut into graded filaments for the skin effect, and
``current_field_contract`` is the serialised problem/result schema a router
speaks; ``port_impedance_contract`` states routed copper's pads as ports.
A CUDA path (``sheet_cuda``) mirrors the CPU solve.  ``sheet_capacitance`` is
the electrostatic half, the capacitance between the conductors, with the walls
of via barrels in ``sheet_barrel_charge``; ``port_capacitance_contract`` places
it between the pads of the same problem.
"""

from .current_field_contract import (
    CURRENT_FIELD_PROBLEM_SCHEMA,
    CURRENT_FIELD_RESULT_SCHEMA,
    CurrentFieldProblem,
    CurrentFieldSolveResult,
    build_current_field_sheet_inputs,
    solve_current_field_problem,
)
from .dc_network import (
    ConductanceNetwork,
    DCNetworkSolution,
    solve_conductance_network,
    split_branch_sensitivity,
)
from .sheet_cuda import (
    CudaSheetSolveError,
    CudaSheetTelemetry,
    CudaSheetUnavailableError,
    solve_sheet_case_cuda,
    solve_sheet_cases_cuda,
)
from .sheet_inductance import (
    CellGeometry,
    build_kernel,
    mutual_partial_inductance,
    self_partial_inductance,
)
from .port_capacitance_contract import (
    PORT_CAPACITANCE_RESULT_SCHEMA,
    ConductorPads,
    PortCapacitanceResult,
    solve_port_capacitance_problem,
)
from .port_impedance_contract import (
    PORT_IMPEDANCE_PROBLEM_SCHEMA,
    PORT_IMPEDANCE_RESULT_SCHEMA,
    PortImpedanceProblem,
    PortImpedanceResult,
    ProblemPad,
    solve_port_impedance_problem,
)
from .sheet_barrel_charge import ViaBarrel
from .sheet_capacitance import (
    BoardDielectric,
    DielectricLayer,
    SheetCapacitance,
    SheetPotentialOperator,
    capacitance_matrix,
)
from .sheet_operator import SheetInductanceOperator, SheetLayer, SheetStackup
from .sheet_peec import (
    SheetMesh,
    SheetSolution,
    Terminal,
    ViaBranch,
    solve_sheet_case,
    via_resistance,
)
from .sheet_ports import PortPad, SheetPortImpedance, merge_pads, solve_port_impedance
from .sheet_results import (
    SheetFields,
    cell_current_density,
    cell_current_density_phasor,
    sheet_fields,
    vertical_currents,
)
from .skin_filaments import skin_depth_m
from .skin_screen import LayerSkin, classify_layer_thickness

__all__ = [
    "PORT_CAPACITANCE_RESULT_SCHEMA",
    "ConductorPads",
    "PortCapacitanceResult",
    "solve_port_capacitance_problem",
    "PORT_IMPEDANCE_PROBLEM_SCHEMA",
    "PORT_IMPEDANCE_RESULT_SCHEMA",
    "PortImpedanceProblem",
    "PortImpedanceResult",
    "ProblemPad",
    "solve_port_impedance_problem",
    "PortPad",
    "SheetPortImpedance",
    "merge_pads",
    "solve_port_impedance",
    "CURRENT_FIELD_PROBLEM_SCHEMA",
    "CURRENT_FIELD_RESULT_SCHEMA",
    "BoardDielectric",
    "DielectricLayer",
    "SheetCapacitance",
    "SheetPotentialOperator",
    "capacitance_matrix",
    "CellGeometry",
    "ConductanceNetwork",
    "CudaSheetSolveError",
    "CudaSheetTelemetry",
    "CudaSheetUnavailableError",
    "CurrentFieldProblem",
    "CurrentFieldSolveResult",
    "DCNetworkSolution",
    "LayerSkin",
    "SheetFields",
    "SheetInductanceOperator",
    "SheetLayer",
    "SheetMesh",
    "SheetSolution",
    "SheetStackup",
    "Terminal",
    "ViaBarrel",
    "ViaBranch",
    "build_kernel",
    "build_current_field_sheet_inputs",
    "cell_current_density",
    "cell_current_density_phasor",
    "classify_layer_thickness",
    "mutual_partial_inductance",
    "self_partial_inductance",
    "sheet_fields",
    "skin_depth_m",
    "split_branch_sensitivity",
    "solve_conductance_network",
    "solve_current_field_problem",
    "solve_sheet_case",
    "solve_sheet_case_cuda",
    "solve_sheet_cases_cuda",
    "via_resistance",
    "vertical_currents",
]
