# Accelerated electrical, thermal, EMC, and coupled PCB analysis

[![CI](https://github.com/AFLOY/pcb-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/AFLOY/pcb-analysis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

> **Status: beta.** pcb-analysis is under active development. The public API,
> the JSON schemas and the defaults can change between minor releases (0.9.0
> renamed the current-field contract), and the numerical results have been
> validated on a small set of boards so far. Please report problems and
> mismatches as GitHub issues.

Accelerated PEEC and matrix-free FEM solvers for electrical and thermal PCB
analysis, radiated-emission evaluation for EMC, and PDN optimization.

The repository has three solver families: `electrical`, `thermal` and `emc`.

These solvers are designed to analyse PCBs faster, so that they can be embedded
in an automated, LLM-driven PCB design workflow.

## Features

- **electrical**: 2.5D sheet PEEC for current density, voltage drop and
  skin effect on multilayer copper, and the capacitance between its nets and
  pads; matrix-free FEM for DC conduction and 2D
  frequency-domain Maxwell; 3D voxel PEEC (PyPEEC) for thick conductors.
- **thermal**: steady and transient heat conduction through the board stack,
  with convection, radiation and fixed-temperature boundaries.
- **emc**: near-field scans, far-field patterns and CISPR 32 / FCC Part 15
  margins computed from a solved current distribution.
- **multiphysics**: electro-thermal fixed point with temperature-dependent
  copper, and emission of the cold or heated current.
- **geometry**: reads a KiCad (or any mechanical) STEP export into the
  solvers' grids, keeping the plated via and through-hole barrels.
- NumPy on the CPU everywhere; CUDA (CuPy) and OpenMP C++ kernels where they
  pay off.

## Install

```console
pip install pcb-analysis            # CPU only
pip install 'pcb-analysis[cuda]'    # adds CuPy and nvmath-python (cuDSS) for the CUDA paths
```

Requirements:

- Python 3.11 or later. The base install includes OpenCASCADE (`cadquery-ocp`) and PyPEEC.
- Optional: an NVIDIA driver with CUDA 13.x for `[cuda]`. Run `nvidia-smi` to check it.
- `kicad-cli` (KiCad 8 or later) for the KiCad path below.

> **Performance note — compile the native C++ core (`electrical._pcbcore`) for real boards.**
> The PyPI wheel is pure Python and does **not** ship precompiled native binaries.
> Without building the C++ core, CPU solves fall back to pure Python / SciPy
> (single-threaded SuperLU and single-threaded GMRES, falling back further to the
> slower `block` preconditioner above 400k unknowns), which is **much slower**
> on realistic PCBs.
>
> For full CPU performance, build the native OpenMP C++ core from a clone:
>
> ```console
> git clone https://github.com/AFLOY/pcb-analysis.git
> cd pcb-analysis
> pip install -e '.[native]'
> cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
> cmake --build build/native -j
> ```
>
> For AC sheet PEEC on multi-core CPUs, installing **Intel oneMKL** (`libmkl_rt`
> on `LD_LIBRARY_PATH` or `MKLROOT`, e.g. Intel oneAPI or `pip install mkl`) is
> also strongly recommended: `near_factorization="auto"` automatically picks
> parallel oneMKL PARDISO (up to 32 threads) alongside OpenMP-parallel GMRES,
> delivering 2.5×–3.7× speed-ups over single-threaded MUMPS on large boards.
> Without oneMKL, link MUMPS (`-DPCB_NATIVE_MUMPS=ON`, see [Development](#development)).

Each release is also attached to its GitHub release (wheel, sdist and
SHA-256 checksums). To install one without PyPI:

```console
pip install 'git+https://github.com/AFLOY/pcb-analysis.git@v0.15.0'
```

## How to use: start from KiCad

KiCad is the recommended environment. Design the board there, export it as
STEP with its copper, and let pcb-analysis read the copper back onto a grid.

**1. Export the board with its copper.**
`--include-tracks`, `--include-pads` and `--include-zones` write the copper
as solids. Vias and through-holes then come out as the plated barrels KiCad
models, and pcb-analysis reads those barrels as they are, so do not add
`--fill-all-vias`.

```bash
kicad-cli pcb export step --include-tracks --include-pads --include-zones \
  --include-inner-copper --no-extra-pad-thickness --no-components --force \
  --output power_module.step power_module.kicad_pcb
```

**2. Solve it.** The stackup comes from the `.kicad_pcb`. The body map sorts
the solids into the board, one copper sheet per layer and the barrels. Two
pads act as the input faces: 1 A enters at the input connector's VIN pin
(J1 pad 3) and leaves at the MOSFET's source pad (Q1 pad 3). The API has no
pad object: each pad's centre is read from the KiCad board (the pad
properties, in mm), and the copper cells under it become the terminal's cells.
`current_field_problem_mapping` collects the grid, copper, barrels and terminals
into one current-field problem.

```python
import numpy as np
from geometry.cad_import import (
    board_barrels, board_vias, kicad_step_body_map, layers_from_kicad_stackup,
    load_step, current_field_problem_mapping, rasterize_board, read_kicad_stackup, resolve_bodies,
)
from electrical.sheet_peec import solve_current_field_problem

board = "power_module.kicad_pcb"
layers, board_top_mm = layers_from_kicad_stackup(read_kicad_stackup(board))
body_map = kicad_step_body_map(layers, board_top_z_mm=board_top_mm)   # board, copper layers, barrels
resolved = resolve_bodies(load_step("power_module.step"), body_map)
raster = rasterize_board(resolved, body_map.board, pitch_mm=0.25, y_down=True)

def pad_cells(layer, x_mm, y_mm, half_width_mm=0.5):
    """Copper cells of `layer` around a pad centre given in KiCad coordinates."""
    row, col = raster.cell_of(x_mm * 1e-3, -y_mm * 1e-3)   # the STEP export negates KiCad's y
    k = [spec.name for spec in raster.layers].index(layer)
    r = int(np.ceil(half_width_mm / raster.pitch_mm))
    rows, cols = raster.shape
    return [{"layer": layer, "x": c, "y": y}
            for y in range(max(row - r, 0), min(row + r + 1, rows))
            for c in range(max(col - r, 0), min(col + r + 1, cols)) if raster.occupancy[k, y, c] > 0]

terminals = [
    {"name": "VIN", "pad": "J1.3", "current_a": 1.0, "cells": pad_cells("F.Cu", 129.0, 97.58)},
    {"name": "SRC", "pad": "Q1.3", "current_a": -1.0, "cells": pad_cells("F.Cu", 149.26, 95.675)},
]
problem = current_field_problem_mapping(raster, terminals=terminals, frequency_hz=0.0,
                                    vias=board_vias(resolved, raster), barrels=board_barrels(resolved, raster))
result = solve_current_field_problem(problem)             # DC sheet PEEC on the CPU
print(f"voltage span {result.metrics['voltage_span_v'] * 1e3:.3f} mV, "
      f"peak current density {result.metrics['max_current_density_a_per_mm2']:.2f} A/mm2")
```

On the example board (two layers, a 139 × 139 grid) this takes a few seconds
on a desktop CPU.

## Next steps

Each package README continues from the same export, one step at a time:

| Package | What you get |
|---|---|
| [electrical](https://github.com/AFLOY/pcb-analysis/blob/main/src/electrical/README.md) | terminals and current cases, DC and AC sheet PEEC, the matrix-free FEM |
| [thermal](https://github.com/AFLOY/pcb-analysis/blob/main/src/thermal/README.md) | board thermal mesh, heat sources, convection, temperature rise |
| [emc](https://github.com/AFLOY/pcb-analysis/blob/main/src/emc/README.md) | radiated field and limit margin from the solved current |
| [multiphysics](https://github.com/AFLOY/pcb-analysis/blob/main/src/multiphysics/README.md) | electro-thermal coupling and emission of the heated board |
| [geometry](https://github.com/AFLOY/pcb-analysis/blob/main/src/geometry/README.md) | body maps, rasterising, plated barrels, the current-field problem |

## Reproducibility

Results are bit-for-bit identical only when the input, the machine, the build
and the thread counts are the same: the thread budget and, for the CPU sheet
solve, `near_factor_threads`. Results computed with other thread
counts agree within the solver's tolerance, not to the bit. Under
`near_factorization="auto"`, Intel oneMKL PARDISO (when `libmkl_rt` is
available) defaults to `min(thread_budget(), 32)` threads (`1` below 2,048
unknowns), while MUMPS defaults to one thread unless `near_factor_threads`
(an integer, or `"budget"` for the thread budget) asks for more. Details are in
[DESIGN.md](https://github.com/AFLOY/pcb-analysis/blob/main/docs/DESIGN.md#reproducibility).

## Documentation

The methods, their limits and the measurements behind each design decision:

- [Architecture and design](https://github.com/AFLOY/pcb-analysis/blob/main/docs/DESIGN.md) and [requirements](https://github.com/AFLOY/pcb-analysis/blob/main/docs/REQUIREMENTS.md)
- [Sheet PEEC](https://github.com/AFLOY/pcb-analysis/blob/main/docs/SHEET_PEEC.md), [matrix-free MPIR-FEM](https://github.com/AFLOY/pcb-analysis/blob/main/docs/MATRIX_FREE_MPIR_FEM.md),
  [3D voxel PEEC](https://github.com/AFLOY/pcb-analysis/blob/main/docs/VOXEL_PEEC.md)
- [Thermal MPIR-FEM](https://github.com/AFLOY/pcb-analysis/blob/main/docs/THERMAL_MPIR_FEM.md)
- [EMC dipole superposition](https://github.com/AFLOY/pcb-analysis/blob/main/docs/EMC_DIPOLE_SUPERPOSITION.md)
- [Coupled scenarios](https://github.com/AFLOY/pcb-analysis/blob/main/docs/MULTIPHYSICS_SCENARIOS.md)
- [STEP and KiCad input](https://github.com/AFLOY/pcb-analysis/blob/main/docs/GEOMETRY_CAD_IMPORT.md)
- Reports: [sheet PEEC versus matrix-free FEM](https://github.com/AFLOY/pcb-analysis/blob/main/docs/PEEC_FEM_COMPARISON_REPORT.html),
  [Maxwell accuracy and CPU timing](https://github.com/AFLOY/pcb-analysis/blob/main/docs/MAXWELL_VALIDATION_REPORT.html)

Release and migration notes are in
[CHANGELOG.md](https://github.com/AFLOY/pcb-analysis/blob/main/CHANGELOG.md).

## Development

```console
pip install -e '.[test]'              # from a clone; CPU only, as CI runs it
python -m pytest tests/
pip install -e '.[native]'            # optional C++ kernels (pybind11, OpenMP)
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
```

Tests that need the C++ kernels are skipped until they are built. The first
configure downloads SuperLU 7.0.1 (pinned by hash) for the solver core
`electrical._pcbcore`. `CMakeLists.txt` lists the native targets; `-DPCB_NATIVE_OPENMP=OFF` drops
OpenMP and `-DPCB_NATIVE_MARCH=x86-64-v3` (for example) replaces
`-march=native`. For the CPU near preconditioner, `near_factorization="auto"`
uses Intel oneMKL PARDISO dynamically whenever `libmkl_rt` is available,
otherwise MUMPS when linked (`-DPCB_NATIVE_MUMPS=ON -DMUMPS_ROOT=<prefix>`,
built once per machine with `cpp/third_party/build_mumps.sh` and the same
compilers as the core). Without either, the near preconditioner is factored by
SciPy's SuperLU, and from 400,000 unknowns the solve falls back to the slower
`block` preconditioner, whose memory still fits. The scripts in `experiments/`
regenerate the numbers quoted in `docs/`; run them from the repository root.

## License

[MIT](https://github.com/AFLOY/pcb-analysis/blob/main/LICENSE)
