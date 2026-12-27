# Sheet PEEC: solving a board as sheets rather than voxels

## Why

PyPEEC solves an arbitrary three-dimensional voxel model, so a multilayer board
is not beyond it. What it costs is set by the mesher taking one cell size for
the whole model: the copper and the laminate share a `z` step. A step fine
enough to hold 35um of copper makes a 1.6mm board 45 steps tall, and the
coupling operators live on a circulant embedding of that box.

Measured on `power_module` (34.7mm square, 0.2mm grid, F.Cu + B.Cu):

| | voxel box | prepared operators |
|---|---|---|
| one copper layer | 98 x 94 x 1 | 4.5 MiB |
| two copper layers | 162 x 152 x 45 | 541.1 MiB |

The conductor roughly doubled. The operators grew by a factor of 120, and none
of that growth is copper: 1,108,080 voxels of box hold 29,006 of conductor.

A PCB is not an arbitrary volume. It is a few thin sheets at heights the
stackup states. Meshing it that way pays for the copper alone.

## The mesh

One grid of cells per copper layer. A branch joins two adjacent occupied cells
and carries current along x or along y; the bar it stands for is one pitch
long, one pitch wide, and as thick as the copper. A via adds a branch between
the two layers it joins.

Three properties of this mesh make the operator cheap.

- Two branches carrying current along different axes have zero mutual partial
  inductance: the defining integral carries `dl_i . dl_j`. So there is an x
  operator and a y operator and nothing between them, and a via, carrying
  current along z, couples to neither. Vertical branches do couple to one
  another, being parallel, and that coupling is a second convolution: a level is
  one pair of layers joined by vertical branches, every branch of a level spans
  the same height, so the coupling of a level pair depends on the in-plane
  offset alone. See "Vertical branches" below.
- Between two branches of the same axis the coupling depends only on their
  in-plane offset and their layers' separation. In plane that is a convolution:
  one table per layer pair per axis serves every branch of that pair.
- On a square mesh of square cells the y table is the x table transposed.

The result on the same board:

| | prepared operators |
|---|---|
| 3D voxel, PyPEEC | 541.1 MiB |
| 2.5D sheet | 5.6 MiB |

The saving shrinks as layers are added -- pairs grow as the square of the layer
count while the voxel height does not -- so this is a statement about boards of
few layers, which is what these are.

## The kernel

`sheet_inductance` evaluates Ruehli's partial mutual inductance between two
parallel rectangular bars,

    L_ij = (mu0 / 4 pi a_i a_j) * int_Vi int_Vj 1/|r - r'| dV' dV

in closed form (Hoer and Love), as a signed sum of a sixfold antiderivative
over the corner differences.

Quadrature was tried and abandoned. It fails exactly where this mesh needs the
answer: the self term places two bars on top of each other, where a product
rule puts nodes at zero separation and the result diverges; and the nearest
neighbours of a 0.2mm cell are close enough that no affordable order resolves
the peak of `1/r` -- a six-point rule was 150% wrong on a near term.

The closed form is exact in exact arithmetic. In floating point its 64 terms
individually grow like the fifth power of the corner coordinates while their
signed sum stays of order the answer, so distant bars cancel their own
precision away. Measured for a 0.2mm cell, along the current:

| offset, cells | surviving fraction | centre-to-centre limit, relative error |
|---|---|---|
| 1 | 6.3e-2 | 1.0e-1 |
| 4 | 1.5e-4 | 5.1e-3 |
| 16 | 8.1e-8 | 3.2e-4 |
| 24 | 7.8e-9 | 1.4e-4 |
| 64 | 2.5e-11 | -- |
| 128 | 4.0e-13 | -- |

The two regimes overlap widely, so `NEAR_RADIUS_CELLS = 24` sits far from
either one's difficulty: the closed form still carries seven digits there and
the centre-to-centre limit is already within 1.4e-4. Outside the near radius
the limit is used. Asked for the closed form where it cannot deliver, the
module raises rather than returning the noise.

## Checks

The kernel is held against formulas derived independently of it:

| check | agreement |
|---|---|
| self term vs Grover's rectangular-bar formula, aspect ratios 10 to 1000 | 0.007% to 0.17% |
| mutual term vs the exact parallel-filament formula | 0.0002% to 0.006% |
| reciprocity | 1e-11 |

The operator is held against a direct sum over the same closed form, with no
transform anywhere in the reference:

| check | result |
|---|---|
| transform path vs direct assembly, both axes | 3.2e-11 |
| x current producing y flux | exactly zero |
| positive definite | yes |
| padding suppresses wrap-around between opposite edges | yes |

The solver is held against two references:

| check | result |
|---|---|
| zero frequency vs an independent dense resistor network | 1.6e-19 on a scale of 7.2e-4 |
| the only path between two layers carries the whole current | 1.000000 A |
| transform path vs a dense direct solve, 0 / 3e5 / 1e8 Hz | 1.2e-14 / 4.2e-11 / 3.7e-11 |
| departure from the resistive answer against frequency | linear, to 3 decimal places |

The zero-frequency check is the load-bearing one. There the inductance drops
out and what remains is exactly a resistor network, so any error in the
incidence, the resistances, the source handling or the grounding shows up
separated from any question about the inductance.

## Vertical branches

A branch running through the board couples to no in-plane branch and to every
other vertical branch. The second half of that was missing: only a scalar self
term existed, defaulting to zero.

It could not be fixed by supplying the self term alone. A neighbouring column
carries 46% to 69% of the branch's own coupling, measured across the filament
interfaces of a 3.5mm inlay, and redistribution currents in neighbouring columns
often oppose one another -- so the mutual terms cancel much of the loop
inductance the self terms would claim. Self without mutual overstates it.

The fix is a third convolution, built the same way as the two in-plane ones. A
*level* is one pair of layers joined by vertical branches. Every branch of a
level spans the same height, so the coupling of a level pair depends on the
in-plane offset alone. For a 3.5mm inlay cut into eleven filaments there are ten
levels and 55 tables, 1.1 MiB, 2.1s to build.

The levels are stated, not inferred: which layers a board joins is a property of
its vias and of how thick copper was cut, neither of which the stackup says. A
mesh carrying a level the operator was not built for is refused rather than
solved with that coupling silently dropped.

### What it changed

Measured on a 1.6 x 3.5mm inlay bar at 300kHz, the resistance ratio over a fixed
1.6mm window at the centre, against the bar's length:

| length | L/t | Rac/Rdc |
|---|---|---|
| 2.4mm | 0.69 | 2.774 |
| 4.8mm | 1.37 | 4.155 |
| 9.6mm | 2.74 | 4.998 |
| 19.2mm | 5.49 | 5.313 |

against the field solve's 5.92 for the same bar. It rises with length and is
still rising at 19.2mm, which is what an entry length of roughly the largest
transverse dimension over pi -- about 1.1mm here -- predicts: the excitation
fixes the end-face current density to the DC profile and the bar has to relax
out of it.

A note on what this cannot be compared against. An earlier version of this
document said a value above the projection ceiling was one "a converged solve
cannot produce". That was wrong. The ceiling is the loss the mesh holds when
given the *true* current distribution; a solve is not required to reproduce that
distribution, and a coarse in-plane grid that cannot resolve the side-wall skin
layer will concentrate current differently from the way physics does. The
measurement above exceeds the ceiling of 4.93 at 9.6mm and beyond, which
demonstrates the point: the ceiling bounds what the mesh can represent, not what
the solve returns.

So the vertical operator's justification rests on the physics rather than on
that comparison. Vertical branches are parallel and therefore couple; the
coupling to a neighbouring column is 46% to 69% of a branch's own; and
redistribution currents in neighbouring columns oppose one another, so the
mutual terms cancel much of the loop inductance the self terms would claim.
Supplying the self term alone would have been worse than supplying neither.

### Barrels and the length of a via (measured, `SHEET_VIA_RESULTS.json`)

Two things about vias were wrong in the vertical operator, though the
couplings themselves were there.

- **The self term followed the cell, not the drill.**  A vertical branch is
  a column of one cell's cross-section.  `ViaBranch.barrel_radius_m` (and
  `barrel_bore_radius_m`, 0 for a solid pin) now make the branch the plated
  barrel it is: its own inductance becomes
  `barrel_self_inductance(span, r_outer, r_bore)`, the two-filament formula
  at the tube's geometric mean distance from itself (Grover), and its
  couplings stay the operator's, which beyond a cell or two do not depend on
  the cross-section.  The solve applies `L_barrel - L_column` on each barrel
  branch's diagonal by wrapping the operator, so the products, the near
  matrix and the preconditioners' self terms all see it, on the convolution
  and the pFFT operator alike, and on the CUDA solve (the device products
  add the same diagonal).  Overlapping barrels are refused.  The contracts read each vertical
  connection's `barrel` (`geometry.cad_import` writes it from the STEP solid)
  and use it unless `via_self_inductance` is `"column"`.
- **Far apart, a via was a point.**  Past `NEAR_RADIUS_CELLS` (24) pitches
  the uniform kernel took `mu0 l_a l_b / (4 pi r)`, and the pFFT coupled via
  levels on its grid through the point kernel at the mid-plane separation.
  Both now use two parallel filaments of the two spans with their axial
  offset (`parallel_filament_mutual_inductance`); the pFFT keeps one line
  kernel per level pair.  The C++ core and the NumPy references compute the
  same tables.

Current (main 8e157fe, NumPy) against candidate (C++ core built), 1.6 mm
vias, 0.3 mm drill with 25 um plating, 1 MHz, tolerance 1e-10.  A 1 mm
go/return pair joined by a one-cell trace; the vias' share of the loop
against the barrels' closed form `2 (L_barrel - M)`, nH:

| cells | barrels' closed form | current (columns) | candidate (barrels) |
|---|---:|---:|---:|
| 0.10 mm | 0.9649 | 1.6692 (+73.0 %) | 0.9647 (-0.02 %) |
| 0.20 mm | 0.9649 | 1.2453 (+29.1 %) | 0.9643 (-0.06 %) |
| 0.25 mm | 0.9649 | 1.1121 (+15.3 %) | 0.9639 (-0.10 %) |

A 3 x 3 array carrying one current, against the barrels' closed form, nH:

| cells / via pitch | closed form | current (columns) | candidate (barrels) |
|---|---:|---:|---:|
| 0.1 / 0.5 mm | 0.3253 | 0.3645 (+12.1 %) | 0.3254 (+0.04 %) |
| 0.2 / 1.0 mm | 0.2213 | 0.2371 (+7.1 %) | 0.2215 (+0.07 %) |

Via structures on 0.1 mm cells read off the pFFT operator (projection
0.2 mm, near reach 4, the current-field contract's) against the uniform
operator, no solve:

| structure | uniform | current pFFT | candidate pFFT |
|---|---:|---:|---:|
| 3x3 at 1.0 mm, one current | 0.2606 | +5.55 % | -0.016 % |
| 3x3 at 0.5 mm, one current | 0.3645 | +2.96 % | -0.005 % |
| go/return 1.0 mm | 1.6692 | -4.00 % | +0.019 % |
| go/return 2.0 mm | 1.8695 | -0.62 % | +0.001 % |
| 2 go + 2 return interleaved 1.0 mm | 3.1152 | -6.71 % | +0.045 % |

The two-layer plane of `sheet_preconditioner_benchmark.py` (33 x 30.3 mm at
0.25 mm, 31944 nodes, 40 vias, 30 MHz, `near`, 1e-9), one solve on AMD Ryzen 7 9700X 8-Core Processor:

| run | solve | iterations | residual | R | L |
|---|---:|---:|---:|---:|---:|
| current, columns | 12.51 s | 182 | 9.8e-10 | 0.7165 mOhm | 9.5388 nH |
| candidate, columns | 12.32 s | 182 | 9.8e-10 | 0.7165 mOhm | 9.5387 nH |
| candidate, barrels | 12.38 s | 182 | 9.4e-10 | 0.6761 mOhm | 9.5357 nH |

With columns the two trees agree within 6e-6 of R and L: on this board,
whose vias stand 15 cells apart, the far form and the C++ kernels move the
impedance by rounding-level amounts.  The
barrels lower the loop's R by 5.6 % at 30 MHz: lighter vias draw more of the
current through them.  The C++ kernels do not change the solve time here --
the near-field LU dominates it.  Decision: adopted (every check in the JSON).
Not measured here: CUDA timings (the CUDA solve with barrels is checked
against the CPU in `tests/test_sheet_cuda_device.py`), a graded board
through the contract, and barrels covering several cells.

## Thick copper: the inlay

The sheet form assumes the current is uniform through a layer's thickness. For
foil that holds: 35um against a 121um skin depth at 300kHz is uniform to a few
per cent. A copper inlay is a different conductor.

| frequency | skin depth | 35um foil, t/d | 3.5mm inlay, t/d | inlay Rac/Rdc |
|---|---|---|---|---|
| 1 kHz | 2.090 mm | 0.017 | 1.67 | 1.04 |
| 10 kHz | 0.661 mm | 0.053 | 5.30 | 2.64 |
| 100 kHz | 0.209 mm | 0.167 | 16.75 | 8.37 |
| 300 kHz | 0.121 mm | 0.290 | 29.01 | 14.50 |
| 1 MHz | 0.066 mm | 0.530 | 52.96 | 26.48 |

A 3.5mm inlay is uniform through its thickness only below about 89 Hz. At the
switching frequency it is 29 skin depths thick and its resistance is 14.5 times
its direct-current value. One filament would miss that by the same factor and
would put the current where it is not.

`skin_filaments` cuts a conductor into filaments thinner than the skin depth,
graded so they are fine at the faces where the current is and coarse in the
middle where it is not. Each filament is a layer of the existing stackup, so
nothing else in the formulation changes, and the proximity effect between
filaments falls out of the mutual inductance already there rather than being
modelled separately. The 3.5mm inlay at 300kHz takes nine filaments:

    60um  121um  241um  483um  1690um  483um  241um  121um  60um

The foil is returned as one filament unchanged, so the same call applies to
every layer of a board.

This is where placing conductors at stated heights pays hardest against a
uniform voxel grid. For the same board at 300kHz:

| | prepared operators |
|---|---|
| 3D voxel, dz = 60um -- cannot represent the 35um foil at all | 0.95 GiB |
| 3D voxel, dz = 35um, nz = 114 | 1.65 GiB |
| 2.5D sheet, 11 filaments | 122.7 MiB |

The voxel grid has one `dz` for the whole board, so resolving a 60um filament
in the inlay forces every millimetre of the board's height to be cut at 60um --
and since that is coarser than the foil, it has to go finer still. Filaments
are placed only in the copper.

The sheet advantage narrows from 97x to 13x, because eleven filaments make 66
layer pairs. It does not disappear, and grading the cut is available only on
this side.

### What the cut is worth, against a field solve

An independent finite-difference solve of the eddy-current problem on the bar's
cross-section is the reference: infinitely long, so no end effects, and sharing
no code with this formulation. For a 1.6 x 3.5 mm copper bar at 300 kHz it gives
`Rac/Rdc = 5.10 / 5.70 / 5.87` at `h = 100 / 50 / 25 um`, extrapolating to
**5.92 +/- 0.03**.

Two things were then measured. First, whether the operator represents a
developed state at all: the field solve's own converged complex current density
was integrated onto the sheet mesh's branches, repeated along every column, and
`u = R I + j w L I` applied directly -- no solve, no terminals, and no vertical
current, so the vertical-branch operator does not enter. For a
developed mode `u_b / pitch` has to be one common axial field for every branch
of the cross section, and it is: the dominant imaginary part spans +/-3.7%, the
worst departure over all branches 6.1%.

Second, the loss that mesh can hold given that exact profile -- its ceiling,
independent of how well any solve converges:

| in-plane pitch | filaments per skin depth | filaments | ceiling Rac/Rdc | of the field solve |
|---|---|---|---|---|
| 200 um | 2 | 9 | 4.53 | 77% |
| 100 um | 2 | 9 | 5.16 | 88% |
| 50 um | 2 | 9 | 5.37 | 92% |
| 200 um | 4 | 11 | 4.93 | 84% |
| 200 um | 8 | 13 | 5.28 | 90% |
| 100 um | 4 | 11 | 5.56 | 95% |

So the two directions cost about the same and neither alone is enough. At the
0.2 mm grid the optimizer currently uses, with the default two filaments per
skin depth, the sheet mesh **understates this bar's AC resistance by 23%** and no
amount of solver convergence will recover it. Reaching 95% takes a 100 um
in-plane grid together with four filaments per skin depth.

That is a bounded, measured error rather than an unknown one, and it is a
statement about resolution, not about the formulation. Whether 23% is
acceptable is a question for whoever reads the gate; it is not a question this
module can settle.

## Edges: strands and face coverage

Two errors of the uniform grid sit at a conductor's edge, and both are
optional corrections here (measured 2026-11-11/12 against a 2D eddy-current
FEM of a go/return strip pair, 71 um copper 1.48 mm apart, and on the
LM5145EVM-HD-20A-2L real fill):

**Lateral crowding (`edge_strands`).**  Thickness filaments fix the current
crowding toward the faces, but toward the edges a cell of 0.1 mm cannot hold
a skin depth (12 um at 30 MHz): with filaments alone R per length at 0.1 mm
was 12 to 22 % low at 30 MHz and 15 to 27 % at 150 MHz (widths 4.8 and 1.2 mm;
up to 31 % at 0.2 and 0.4 mm), and it
converged with the pitch only logarithmically.  With the setting
`edge_strands` the in-plane branches along an edge are cut across their width
into strands graded from half a skin depth (`edge_strand_first_um`, growth
`edge_strand_growth` 2), each strand's current projected onto three grid
points across by quadratic weights, and the pairs within
`edge_strand_radius_cells` (2) precorrected to the exact partial inductance.
The corrections repeat along a straight edge, so they are kept as blocks per
(offset, layer pair, strand layout) and applied by the C++ core
(`StrandCorrection`): 12 MB where the explicit entries took 187 MB.  R is
then within -2.7..+0.4 % of the FEM at every width, pitch and frequency
measured (most within 1.5 %) and L within 0.4 %; the 4.8 mm pair at 0.1 mm
and 150 MHz took 3,084 s against 2,557 s without (8 threads).  These runs used
the `exp/sheet-edge-strands` code; the released code was rerun without
strands only (docs/SHEET_EDGE_STRANDS_DEFAULT_RESULTS.json).

**Staircase (`copper_faces_by_layer`).**  A 45 degree edge on the grid is a
staircase whose corner-touching cells carry nothing: the diagonal pair's DC
resistance was +6.1 % (0.1 mm) high and +5.0 % at 0.2 mm through
`rasterize_board` (+8.2 % with a cell-centre raster), and L about +7 %.
`rasterize_board(faces=True)` records how much of every grid face the copper
covers (exact, from the section); the problem carries it as
`copper_faces_by_layer`, every touched cell becomes a node (a cell cut in two
by the edge excepted) and each branch is narrowed to its covered face, its
partial width a strand of the edge correction.  The diagonal pair's DC error
went to +0.02 % at 0.1 mm (-1.2 % at 0.2 mm), on the prototype tree; at
30 MHz and 0.1 mm with strands too, R -2.3 % and L -0.7 % of the FEM
(docs/SHEET_FACE_COVERAGE_DEFAULT_RESULTS.json).  On the EVM-2L real fill
(214 kHz, the stage-03 path on Flow2, 2026-11-14, eight cases) both defaults
moved the loss by -0.67 to +0.20 % and the current density peaks by -3 to
-19 %, and took the evaluation from 1497 to 1935 s (+29 %) at 20.8 / 20.9 GB
peak memory (docs/SHEET_EDGE_CORRECTIONS_REALFILL_COST_RESULTS.json).  An
earlier run with face coverage alone on older code (2026-11-11) had taken
30 % more time and twice the memory; that does not hold for the defaults.

**Decision (2026-11-14): both on by default.**  `edge_strands` defaults to
`"auto"`: strands are cut wherever they are built -- on the CPU or on CUDA,
with the uniform convolution operator and the near preconditioner (the `auto`
preconditioner takes `near` for a stranded mesh), above zero frequency --
and `True` asks for them and refuses a setup without them.
`rasterize_board(faces="auto")` records the faces on a uniform grid when the
geometry native extension is built.  The metrics record both
(`edge_strands`, `face_coverage`).  A port-impedance sweep cuts its strands
once, for its top frequency, so the mesh and the impedance stay smooth in
frequency.  The hybrid triangle/square mesh (`exp/sheet-hybrid-triangles`,
tag `work/sheet-hybrid-triangles`) met the same two errors by geometry, but
its thickness filaments' near zone outgrew the larger nets' memory at
30-150 MHz (measured, not adopted).

Rechecked on `exp/uniform-edge-via-accuracy` against the 2D FEM: a 1.2 mm
strip pair at 0.1 mm without strands was 22 % (30 MHz) and 27 % (150 MHz)
low; at 45 degrees it was +5.1 % at 1 MHz from the staircase alone, and with
the faces and strands -0.02 % (1 MHz), -2.1 % (30 MHz) and -4.8 % (150 MHz),
L within 0.5 %.  The 45-degree staircase at 150 MHz is the largest error left
(0 degrees: -1.4 %).

**Vias against a 3D FEM.**  Five two-layer cases (Coulomb-gauged A-V FEM,
NGSolve, second order; two meshes within 0.2 % at DC and 214 kHz and 1.3 to
2.3 % at 1 MHz; docs/SHEET_VIA_FEM3D_RESULTS.json): a via pair, the
pair 0.27 mm from the plates' edge, a 3 x 2 array carrying all the current
between layers, two vias in thermal reliefs, one 0.6 mm drill.  Laid on the
grid as plane_opt lays them (the barrel's footprint filled copper, its
resistance rho * D / A over the wall cells by their share of the
circumference), the uniform grid at 0.1 mm with the default edge strands and
face coverage was within -1.14..+0.34 % at DC, 214 kHz and 1 MHz (0.05 mm:
-2.0..+0.8 %); the faces took the reliefs' DC error from +1.41 % to -0.15 %.
The array's sharing follows the FEM: outer and inner vias 0.2025 / 0.1050 of
the port current at 1 MHz against 0.1996 / 0.1064 (DC 0.1697 / 0.1605
against 0.1701 / 0.1598).  At 0.2 mm the reliefs' 0.2 mm spokes
are lost (+60..+76 %): a relief needs 0.1 mm or less.  The FEM puts the
barrel's effective length at D - T/2, but with the footprint filled that is
not better overall, so the resistance keeps D.

The inductance of an open path depends on the gauge and on the FEM's box, so
only the difference between cases with the same ports is compared
(`inductance` in the same file). At 214 kHz, sheet less FEM, in nH:

| Difference | FEM | 0.25 mm | 0.2 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| reliefs less the array | 0.141 | -0.041 | -0.038 | -0.025 | -0.009 |
| one drill less the array | 0.183 | -0.050 | -0.020 | -0.009 | -0.004 |

The inductance of a closed loop has not been compared with a 3D FEM.

*Current around a barrel (measured, not adopted).* A barrel's wall cells carry
current between the foils and none around it, so it cannot twist on its way
down. Rings that join them, five and eleven along the height, move the
resistance of the five cases by at most 0.08 % and the inductance by at most
0.0002 nH at DC, 214 kHz and 1 MHz (`around_the_barrel`). What is off at
coarse cells is the raster in the foils around the via, not the barrel.

## Two face sheets (`thickness_model="auto"`)

Cutting every foil into graded thickness filaments scales the operator tables
and near-field LU fill rapidly at high frequency (7 to 9 filaments per 71 um
foil at 30 to 150 MHz) and forces a frequency sweep to rebuild its mesh
whenever the filament count changes.  `skin_filaments.face_sheets` replaces a
foil by two thin sheets on its top and bottom faces (`FACE_SHEET_FRACTION =
0.05` of the foil thickness) regardless of frequency:

- **Interior slab (`SheetLayer.face_ratios`, `face_coupling`):** each cell's
  pair of face branches carries the differential surface admittance of the
  copper slab between them (sum mode `eta coth(gamma d)`, difference mode
  `j omega mu d T / (1 - T)` with `T = tanh(gamma d) / (gamma d)`), entering
  the branch impedances, the near preconditioner, the CUDA path and the Joule
  loss.
- **Edges (`face_edges.edge_admittance`, `FACE_WALL_PIECES`):** where a foil
  meets an open edge with `edge_strands` enabled, each face branch adds half of
  the foil's side wall split from the corner inwards (`0.15 / 0.35 / 0.5`), and
  its face and wall strands carry the Schur-complement differential surface
  admittance of a 2D bilinear-FEM edge cross-section computed once per strand
  layout.

**Default (`thickness_model="auto"`):** `current_field_contract` and
`port_impedance_contract` default to `thickness_model="auto"`.  A layer takes
two face sheets when all of the following hold: AC (`frequency_hz > 0`),
uniform grid with `edge_strands` enabled and `operator != "pfft"`, foil
thickness `<= FACE_AUTO_MAX_THICKNESS_M` (0.5 mm), and skin splitting would
otherwise require more than one filament (evaluated at the sweep's top
frequency in `port_impedance_contract` so the whole sweep shares one mesh).
Low-frequency single-filament foils, thick inlays (`> 0.5 mm`), pFFT graded
grids, `edge_strands=False` and `maximum_filaments=1` stay on
`graded_filaments`.  `thickness_model="filaments"` forces the graded thickness
cut everywhere and `"faces"` forces face sheets above DC.

Measured (`docs/SHEET_TWO_FACE_SHEETS_RESULTS.json`, commit `6d34f12`,
tolerance `1e-9`, `OPENBLAS_NUM_THREADS=1`):

1. **Current-field strip pair** (4.8 × 12.0 mm, two 71 um layers 1.48 mm apart,
   0.2 mm uniform pitch, via wall at far end) on local CPU (AMD Ryzen 7 9700X,
   Python 3.12.14, NumPy 2.3.5, SciPy 1.17.1, C++ core without MUMPS) and on
   Flow2 GB200 (`t2-dev`, node `t2038`, driver `610.57.04`, CUDA `13020`,
   CuPy `14.2.0`, nvmath `1.0.0`, `cudss_quasi_definite_ldlt_host_near`):

| Backend | Frequency | Model (resolved) | Filaments | Branches | Kernel / VRAM | Wall (s) | Speed-up | R (mOhm) | L (nH) | CPU vs CUDA / vs `filaments` |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 214 kHz | `filaments` (`filaments`) | 1 + 1 | 5,944 | 320.2 KB | 0.174 | — | 1.2766 | 3.1708 | — |
| CPU | 214 kHz | `auto` (`filaments`) | 1 + 1 | 5,944 | 320.2 KB | 0.145 | 1.20× | 1.2766 | 3.1708 | exact 1-layer match |
| CPU | 30 MHz | `filaments` (`filaments`) | 7 + 7 | 65,632 | 13,770.8 KB | 70.301 | — | 5.7165 | 3.0378 | — |
| CPU | 30 MHz | `auto` (`faces`) | 2 + 2 | 18,680 | 1,189.5 KB | 3.653 | 19.24× | 5.6831 | 3.0480 | R -0.58 %, L +0.34 % |
| CPU | 150 MHz | `filaments` (`filaments`) | 9 + 9 | 88,152 | 22,646.2 KB | 293.185 | — | 12.7333 | 3.0208 | — |
| CPU | 150 MHz | `auto` (`faces`) | 2 + 2 | 19,336 | 1,189.5 KB | 9.979 | 29.38× | 12.7979 | 3.0314 | R +0.51 %, L +0.35 % |
| CUDA | 214 kHz | `auto` (`filaments`) | 1 + 1 | 5,944 | 13.0 MB | 0.794 | — | 1.276615 | 3.170797 | `max_v_diff` 1.5e-14 V vs CPU |
| CUDA | 30 MHz | `filaments` (`filaments`) | 7 + 7 | 65,632 | 427.7 MB | 28.175 | — | 5.716547 | 3.037841 | — |
| CUDA | 30 MHz | `auto` (`faces`) | 2 + 2 | 18,680 | 119.4 MB | 3.179 | 8.86× | 5.683128 | 3.048033 | `max_v_diff` 8.0e-13 V vs CPU |
| CUDA | 150 MHz | `filaments` (`filaments`) | 9 + 9 | 88,152 | 603.9 MB | 61.454 | — | 12.733330 | 3.020785 | — |
| CUDA | 150 MHz | `auto` (`faces`) | 2 + 2 | 19,336 | 124.4 MB | 4.392 | 13.99× | 12.797871 | 3.031426 | `max_v_diff` 4.0e-12 V vs CPU |

2. **Port-impedance sweep** (2.0 × 10.0 mm, two 71 um layers, 0.25 mm pitch,
   2 ports, 1 / 10 / 30 / 100 MHz, tolerance `1e-9`):

| Backend | Model | Meshes built | Sheet layers | Max iterations | Wall (s) | Speed-up | Note |
|---|---|---:|---|---|---:|---:|---|
| CPU (9700X) | `filaments` | 4 | `[6, 10, 14, 18]` | `[18, 63, 92, 116]` | 21.183 | — | — |
| CPU (9700X) | `auto` | 1 | `[4, 4, 4, 4]` | `[18, 37, 46, 63]` | 1.611 | 13.15× | loop R within -1.41 %, L within +0.42 % |
| CUDA (GB200) | `filaments` | 4 | `[6, 10, 14, 18]` | `[22, 90, 136, 174]` | 71.687 | — | — |
| CUDA (GB200) | `auto` | 1 | `[4, 4, 4, 4]` | `[21, 43, 56, 90]` | 3.335 | 21.50× | max Z rel diff vs CPU `auto`: `1.5e-12..7.0e-12` |

On the same GB200 node, `tests/test_face_sheets.py`,
`tests/test_sheet_cuda_device.py`,
`tests/test_sheet_peec_cuda_preconditioner.py` and `tests/test_cuda_core.py`
passed all 28 tests with 0 skipped (99.78 s).  **Decision:** adopted
(`thickness_model="auto"` as default; `"filaments"` kept as an explicit
option).  Not measured here: a full real-fill PCB benchmark with MUMPS on
Flow2 Type I, and thick copper inlays (`> 0.5 mm`, which `auto` keeps on
`graded_filaments`).

## Graded grids: precorrected FFT

The convolution operator above needs one pitch: the coupling of two branches
then depends on their offset alone.  A graded tensor grid
(`electrical.matrix_free_mpir_fem.grid`, fine under the parts and along
narrow traces, coarse elsewhere) has branches of different lengths and widths
at irregular positions, and no convolution exists.  `sheet_pfft` keeps the
transform with the precorrected FFT:

1. each branch's current-length product `I_b l_b` is projected onto a
   uniform grid of the coarse pitch through a tensor-product Lagrange
   stencil of `order + 1` points per axis (moments matched to that order);
2. the grid sources are convolved by FFT with `mu0 / (4 pi r)` between grid
   points, one table per layer separation;
3. the vector potential is interpolated back to the branch centres with the
   same stencil and scaled by `l_b`;
4. for pairs within `near_radius_cells` grid cells the grid contribution is
   subtracted and the exact Hoer–Love partial inductance of the two bars
   (per-pair dimensions, `closed_form_mutual_inductance_arrays`) is added, as
   one sparse precorrection built once.  The self terms are therefore exact
   and the preconditioner reads them per branch.  Bars are sampled at Gauss
   points over their extent (three along, two across) so the far field of a
   bar longer than a grid cell stays right, and the near radius is measured
   from the bars' edges.

Vertical branches (barrels and filament links) get the same treatment on
their level pairs.  `SheetMesh` takes the grid (`grid=`, `pitch_m=None`),
gives every branch its bar (`branch_geometry`), scales resistances by
`length / width` and current densities by the cell's transverse extent; the
current-field contract gained schema `v2` whose `grid` carries `x_edges_mm` and
`y_edges_mm` instead of `pitch_mm` (`build_current_field_sheet_inputs` picks the
pFFT operator for a graded grid, `operator="pfft"` forces it), and the CUDA
solve has the same operator on the device (`CudaPfftSheetInductanceOperator`).

A grid is uniform only when every cell is the same square: the convolution
operator and `pitch_mm` take one pitch for both axes.  Equal oblong cells
(0.2 x 0.4 mm, say) go the graded way, and `SheetMesh` refuses a `pitch_m`
its grid's cells do not all have.  Until 0.12.1 such cells were taken as
squares of their x pitch: a 5 x 40 cell strip pair
(`tests/test_port_impedance_contract.py`) on 0.2 x 0.4 mm cells had 4.98 nH,
against 3.99 nH as oblong cells and 3.97 nH on the same copper in 0.2 mm
squares.

Measured (`SHEET_PFFT_RESULTS.json`, `experiments/sheet_pfft_acceptance.py`,
Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz). Operator accuracy as the relative Frobenius error of the dense
in-plane operator (x / y) against the convolution operator on a uniform
8 × 10 mesh at 0.2 mm and against the closed form for every pair on a graded
0.1–0.5 mm mesh; the diagonals agree to `1e-12` in every case:

| Order | Near radius (cells) | Uniform x / y | Graded x / y | Build, graded (ms) |
|---|---|---|---|---|
| 1 | 2 | 2.5e-03 / 2.4e-03 | 3.0e-03 / 3.8e-03 | 222 |
| 2 | 3 | 1.4e-04 / 2.0e-04 | 3.7e-04 / 5.2e-04 | 385 |
| 3 | 3 | 1.2e-04 / 1.4e-04 | 3.3e-04 / 4.5e-04 | 452 |
| 3 | 4 | 3.0e-10 / 2.8e-10 | 6.7e-05 / 1.3e-04 | 623 |
| 3 | 5 | 3.0e-10 / 2.8e-10 | 2.7e-05 / 5.0e-05 | 806 |
| 4 | 5 | 3.0e-10 / 2.8e-10 | 5.7e-06 / 1.2e-05 | 1010 |

The default is order 3, radius 3, on a projection grid of twice the finest
cell. The near terms (one closed form per distinct bar pair and offset, one
grid stencil product per distinct configuration) are the build's cost; the
grid products run in C++ with OpenMP when `electrical.sheet_peec.native` is
built (`native_available()`), else in NumPy. The OpenMP team is the
process-wide thread budget (`electrical.set_thread_budget`), passed explicitly,
so `OMP_NUM_THREADS` no longer sets it. A 12 × 1 mm strip line at 1e+06 Hz
(F.Cu go, B.Cu return, 35 µm copper cut into filaments), loss relative to the
uniform 0.1 mm convolution solve:

| Grid | Operator | Branches | Kernel (MB) | Build (ms) | Apply (ms) | Diagonal: solve (ms) / GMRES | Near: solve (ms) / GMRES | Loss rel. diff |
|---|---|---|---|---|---|---|---|---|
| uniform 0.1 mm | SheetInductanceOperator | 4550 | 0.27 | 84 | 0.5 | 1247 / 221 | 198 / 14 | +0.00e+00 |
| uniform 0.5 mm | SheetInductanceOperator | 142 | 0.01 | 53 | 0.2 | 65 / 69 | 6 / 2 | -1.15e-01 |
| uniform 0.1 mm, pFFT | PfftSheetInductanceOperator | 4550 | 15.00 | 203 | 2.6 | 2227 / 227 | 375 / 13 | -2.10e-04 |
| graded 0.1 mm at the ends, 0.5 mm between | PfftSheetInductanceOperator | 1928 | 4.17 | 270 | 1.3 | 1044 / 216 | 136 / 15 | -2.54e-04 |

### Near-field preconditioner

The saddle-point GMRES was preconditioned with `Z` replaced by its diagonal
(self terms only), which left every mutual term to the Krylov iterations:
about 220 on the strip line, 1,150 to 1,800 on `power_module`. Both operators
now report the exact partial inductance between each branch and its
neighbours within one projection cell (pFFT: kept from the precorrection's
near pairs; convolution: read off the kernel tables), and the default
preconditioner (`preconditioner="near"`) factors the saddle-point matrix with
`R + j omega L_near` in place of `Z` by sparse LU (`"diagonal"` keeps the old
Schur-complement form). The strip-line rows below carry both; the solution
is the same to `1e-10`. On CUDA the factors are SuperLU's applied by device
triangular solves and GMRES runs in cycles growing from ten iterations, which
on `power_module` (uniform, 1 MHz) gives 8 s against 3 s on the CPU and 48 s
with the diagonal form; the near preconditioner makes the CPU path the faster
one for these sizes.

`power_module` from KiCad (fused copper, y-down raster, terminals at the two
ends of the largest B.Cu copper piece, barrels off the copper dropped),
through `solve_current_field_problem`, one filament per layer:

| Grid | f (Hz) | Schema | Operator | Cells | Branches | Kernel (MB) | Wall, diagonal (s) | Wall, near (s) | J max (A/mm²) | J p99 (A/mm²) |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform 0.25 mm (v1) | 0e+00 | v1 | SheetInductanceOperator | 19321 | 23230 | 4.4 | — | 0.3 | 77.270 | 12.482 |
| uniform 0.25 mm (v1) | 1e+06 | v1 | SheetInductanceOperator | 19321 | 23230 | 4.4 | 82.9 | 3.5 | 75.704 | 15.175 |
| graded 0.1 mm under components (v2) | 0e+00 | v2 | PfftSheetInductanceOperator | 32200 | 51545 | 659.3 | — | 29.4 | 45.047 | 12.992 |
| graded 0.1 mm under components (v2) | 1e+06 | v2 | PfftSheetInductanceOperator | 32200 | 51545 | 659.3 | 460.2 | 45.7 | 44.247 | 19.577 |

Decision: adopted. With the near-field preconditioner the 1 MHz solve of
`power_module` takes 3.5 s on the uniform 0.25 mm grid (83 s with the
diagonal one) and 46 s on the component-driven graded grid (460 s), of which
29 s is the pFFT operator build; the graded grid has 2.2× the branches of the
0.25 mm grid, so the fine pitch, not the operator, sets what is left. The
pFFT pays off where the fine cells are a small part of the board (the strip
line: 42 % of the branches, the same loss). With the same preconditioner the
uniform 0.1 mm grid of `power_module` (120k cells, 149k branches) solves at
1 MHz in 18 s (`TRACE_REFINEMENT_RESULTS.json`), so on a trace-dense board
the fine uniform grid with the convolution operator is the practical choice;
see `GEOMETRY_CAD_IMPORT.md` for the trace-aware grading that was measured
and not adopted. The uniform convolution operator stays the choice for
uniform grids: it is exact to its 24-cell seam and cheaper to build.

### Same-layer near field (measured on a hot loop)

`L_near` as the operators report it couples a branch to its neighbours on
every layer. The preconditioner now keeps only the couplings on the branch's
own layer (and the vertical branches' among themselves) and leaves the
layers above and below to the Krylov iterations. Two layers a tenth of a
millimetre apart couple almost as strongly a few cells away as next door, so
cutting that coupling at the near radius is a worse approximation than
dropping it, and its fill dominated the LU.

Kicad_PowerOpt's hot loop of `pk_g00_i29` (four layers, 30 MHz, 0.2 mm grid,
121,383 branches, 183,440 saddle-point unknowns, the seven capacitors' meshes
solved in lockstep), `preconditioner="near"`, tolerance 1e-6, restart 120,
Flow2 compute node, thread budget 48, `OPENBLAS_NUM_THREADS=1`:

| `L_near` kept | GMRES iterations (C3) | Preconditioner solves (s) | Operator (s) | Solve (s) | Copper loop inductance (nH) |
|---|---:|---:|---:|---:|---:|
| all layer pairs (before) | 211 | 195.5 | 30.4 | 264 | 3.054795 |
| own layer + the cells straight above and below | 176 | 105.6 | 22.0 | 156 | 3.054796 |
| own layer (adopted) | 135 | 42.6 | 18.4 | 73 | 3.054797 |

The reference at tolerance 1e-9 is 3.054796. The near and block tables
before the next section predate the change; the next section measures both
again with it.

### Couplings to the next cells, tapered (`SHEET_NEAR_COUPLING_RESULTS.json`)

GMRES did not converge on the copper of TI's LM5145EVM-HD-20A at 30 MHz, and took thousands of
iterations on the 0.4 mm hot loop. `L_near` is the cause: a sheet's partial
inductances cut one cell away are not a definite matrix. In currents that
alternate from cell to cell the couplings kept outweigh the self terms, and
once the resistance no longer covers that, the preconditioner points the wrong
way in those directions. The operator itself is not affected.

The couplings are now tapered with the distance between the two cells: 1 within
a cell (filaments, strands, stacked barrels), 1/2 to the next cell, 1/4
diagonally, 0 beyond. These are not fitted. Lay blocks of 2 x 2 cells over the
grid and keep the couplings within a block: what is left of a definite matrix
is definite. The blocks can be laid four ways, and the weights are how many of
the four have the two cells in one block, so the tapered matrix is the mean of
four definite ones, on any mesh and at any frequency. It serves `near`, under every
factorisation, and `block`, which share the matrix; `diagonal` has no such couplings.

Smallest eigenvalue of the near reactance, a branch's own term as 1:

| Case | Whole | Tapered |
|---|---:|---:|
| plane 0.5 mm, 800 kHz | -0.052 | +0.482 |
| hot loop 0.4 mm, 1 MHz | -0.826 | +0.181 |
| strip pair 0.2 mm, one filament, 30 MHz | -0.414 | +0.293 |
| strip pair 0.4 mm, filaments, 30 MHz | -2.151 | +0.009 |
| strip pair 0.4 mm, edge strands, 30 MHz | -0.593 | +0.093 |
| strip line, graded grid (pFFT), 30 MHz | -0.177 | +0.266 |
| hot loop 0.4 mm, 30 MHz | -0.826 | +0.049 |

`experiments/sheet_near_coupling_benchmark.py`, AMD Ryzen 7 9700X 8-Core Processor,
Python 3.12.14, NumPy 2.3.5, SciPy 1.17.1, near factored by MUMPS on one thread (block
by SuperLU), everything else on the default thread budget of 8, restart 120, tolerance 1e-9 (1e-6 for the boost stage and the LM5145EVM):

| Case | Branches | GMRES iterations, whole | tapered | Solve, whole (s) | tapered (s) | Ratio | Difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| plane 0.5 mm, 30 MHz, block | 15,890 | 1200 (not converged) | 197 | 10.1 | 1.88 | — | — |
| plane 0.25 mm, 30 MHz, block | 63,422 | 1200 (not converged) | 389 | 40 | 12.4 | — | — |
| hot loop 0.4 mm, no strands, 30 MHz, block | 17,863 | 1200 (not converged) | 221 | 15.2 | 3.29 | — | — |
| LM5145EVM-HD-20A copper 0.5 mm, 2 ports, 30 MHz | 31,729 | 1200 / 1200 (not converged) | 79 / 59 | 44.1 | 2.43 | — | — |
| LM5145EVM-HD-20A copper 0.5 mm, 2 ports, 200 MHz | 37,045 | 1200 / 1200 (not converged) | 82 / 77 | 50.5 | 2.39 | — | — |
| hot loop 0.4 mm, 30 MHz | 25,041 | 5078 | 51 | 106 | 1.36 | 0.01 | 2e-11 |
| boost stage, 3 ports, 100 MHz | 67,451 | 857 / 892 / 895 | 49 / 49 / 51 | 80.7 | 3.61 | 0.04 | 8e-10 |
| strip pair 0.2 mm, one filament, 30 MHz | 9,775 | 1087 | 53 | 5.05 | 0.337 | 0.07 | 1e-13 |
| LM5145EVM-HD-20A copper 0.25 mm, 2 ports, 30 MHz | 99,372 | 738 / 711 | 69 / 69 | 61.4 | 5.69 | 0.09 | 2e-09 |
| hot loop 0.2 mm, 30 MHz | 86,117 | 838 | 73 | 57.2 | 5.54 | 0.10 | 3e-12 |
| hot loop 0.1 mm, 30 MHz | 314,558 | 941 | 117 | 260 | 34.4 | 0.13 | 1e-12 |
| strip pair 0.2 mm, filaments, 30 MHz | 98,275 | 633 | 48 | 181 | 26.4 | 0.15 | 4e-13 |
| boost stage, 3 ports, 30 MHz | 64,709 | 239 / 221 / 228 | 49 / 50 / 51 | 23.4 | 4.83 | 0.21 | 3e-09 |
| strip pair 0.4 mm, edge strands, 30 MHz | 9,604 | 133 | 28 | 1.54 | 0.4 | 0.26 | 1e-12 |
| strip pair 0.4 mm, filaments, 30 MHz | 23,144 | 178 | 28 | 7.61 | 2.52 | 0.33 | 8e-13 |
| strip line, graded grid (pFFT), 30 MHz | 1,928 | 92 | 29 | 0.197 | 0.07 | 0.36 | 2e-13 |
| plane 0.25 mm, 30 MHz | 63,422 | 218 | 72 | 10.2 | 4.33 | 0.42 | 4e-12 |
| strip pair 0.2 mm, edge strands, 10 MHz | 30,429 | 133 | 44 | 5.52 | 2.42 | 0.44 | 7e-13 |
| hot loop 0.4 mm, no strands, 1 MHz, block | 17,863 | 533 | 237 | 8.37 | 3.76 | 0.45 | 2e-09 |
| boost stage, 3 ports, 10 MHz | 64,709 | 119 / 122 / 129 | 60 / 62 / 63 | 13 | 5.94 | 0.46 | 2e-10 |
| LM5145EVM-HD-20A copper 0.5 mm, 2 ports, 1 MHz | 26,413 | 97 / 90 | 49 / 46 | 2.87 | 1.42 | 0.49 | 4e-08 |
| hot loop 0.4 mm, 1 MHz | 22,149 | 69 | 50 | 2.06 | 1.17 | 0.57 | 4e-11 |
| strip line, graded grid (pFFT), 1 MHz | 1,928 | 22 | 20 | 0.085 | 0.057 | 0.67 | 4e-12 |
| strip pair 0.2 mm, edge strands, 1 MHz | 29,445 | 54 | 40 | 2.93 | 2.31 | 0.79 | 4e-12 |
| hot loop 0.2 mm, 1 MHz | 79,713 | 59 | 56 | 6.7 | 5.68 | 0.85 | 2e-11 |
| plane 0.1 mm, 8 MHz | 398,734 | 125 | 98 | 39.1 | 33.4 | 0.85 | 9e-13 |
| boost stage, 3 ports, 1 MHz | 59,225 | 44 / 46 / 58 | 43 / 45 / 55 | 3.7 | 3.21 | 0.87 | 1e-09 |
| plane 0.25 mm, 800 kHz, block | 63,422 | 441 | 407 | 11.3 | 10.6 | 0.93 | 2e-11 |
| plane 0.15 mm, 5 MHz | 176,956 | 81 | 76 | 9.36 | 8.81 | 0.94 | 4e-13 |
| plane 0.5 mm, 800 kHz | 15,890 | 43 | 46 | 0.392 | 0.405 | 1.03 | 1e-13 |
| plane 0.2 mm, 800 kHz | 99,721 | 60 | 65 | 3.81 | 4.1 | 1.07 | 1e-13 |
| plane 0.25 mm, 800 kHz | 63,422 | 46 | 60 | 1.96 | 2.34 | 1.20 | 2e-13 |
| plane 0.1 mm, 800 kHz | 398,734 | 62 | 84 | 18.4 | 23 | 1.25 | 3e-13 |
| hot loop 0.1 mm, 1 MHz | 301,074 | 70 | 79 | 19.5 | 24.6 | 1.26 | 7e-12 |

The 5 rows without a ratio were stopped at 1,200 iterations a solve with the couplings whole, so
their tapered answers have none to be compared with. Peak memory was 0.58 to 1.04 of the
earlier. Cases above 0.9x were measured again alone, five runs a side, and are judged
by that: two at a time, solves of one matrix had differed by up to 1.27x.

**Decision:** adopted, 2026-12-27. One case on the CPU and two on CUDA are outside the criteria; the
owner of the repository accepted them, for a preconditioner that does not stall and has nothing to tune.

Against the criteria, set before the comparison (converged in every case, answers
within 1e-6, at most 1.10x the time, 1.35x for the planes at 800 kHz, 1.05x the
memory): 33 of 34 cases pass. The hot loop at 0.1 mm and 1 MHz does not, at 1.26x: its
iterations go from 70 to 79, and MUMPS takes longer to factor this one matrix for as many entries
(not explained; two others it factors no slower). Where the resistance is
the larger part of a fine cell's impedance it covers the negative directions,
and the whole couplings are the closer matrix: the near solves of the planes at 800 kHz take
1.03 to 1.25x. (The block cases at 1 and 30 MHz were added after the
others had been run, under the same criteria.)

**With oneMKL PARDISO** (2026.3-Product Build 20261215, 8 threads, what `auto` takes where it is
installed) the 29 `near` cases all converge as well, and 28 are within the same criteria. The one outside is the same,
at 1.13x. PARDISO does not pivot across the matrix, and its factors solve their
own matrix only to 6e-05 at worst, before and after alike; most of its counts are
higher than MUMPS's, and some move from run to run. A selection; the rest is in the JSON:

| Case | GMRES iterations, whole | tapered | Solve, whole (s) | tapered (s) | Ratio |
|---|---:|---:|---:|---:|---:|
| LM5145EVM-HD-20A copper 0.5 mm, 2 ports, 30 MHz | 1200 / 1200 (not converged) | 71 / 65 | 33.2 | 1.49 | — |
| hot loop 0.4 mm, 30 MHz | 5036 | 67 | 51.3 | 0.618 | 0.01 |
| boost stage, 3 ports, 100 MHz | 857 / 892 / 895 | 55 / 59 / 66 | 71.4 | 3.73 | 0.05 |
| hot loop 0.1 mm, 30 MHz | 941 | 147 | 150 | 22.7 | 0.15 |
| plane 0.15 mm, 5 MHz | 115 | 109 | 7.38 | 6.95 | 0.94 |
| hot loop 0.1 mm, 1 MHz | 97 | 109 | 14.2 | 16.1 | 1.13 |
| plane 0.1 mm, 800 kHz | 95 | 107 | 14.7 | 16.6 | 1.13 |
| plane 0.2 mm, 800 kHz | 85 | 111 | 2.77 | 3.42 | 1.23 |

**On CUDA** (Tesla T4 and A100-SXM4-40GB, CuPy 14.0.1, cuDSS) the 25 `near` cases all converge, two of which did not
in ten cycles with the couplings whole; answers agree to 6e-09, and the near matrix assembled on the
T4 is the host's bit for bit (four meshes). 23 are within the criteria on both, the memory being the device's in use at its
peak. The same two are outside on both, and both take more iterations rather than a larger matrix:

- the plane at 0.2 mm and 800 kHz: 528 MB instead of 344, 1.34x the time on the T4 and 1.36x on the A100 (1.35x
  allowed). With one excitation CuPy's GMRES does not stop within a cycle, and the cycles grow
  10, 20, 40, 80: a solve that needs a little more than 70 iterations runs 150;
- the boost stage at 1 MHz: 1720 MB instead of 1618, for 56 iterations instead of 55, at 0.96x the time. The lockstep
  solve leaves blocks that grow with the basis in CuPy's pool: its peak is 1530 MB at 55
  iterations and 1633 MB at 56, whole or tapered.

| Case | GMRES iterations, whole | tapered | T4, whole (s) | tapered (s) | Ratio | A100, whole (s) | tapered (s) | Ratio | Device memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hot loop 0.4 mm, 30 MHz | 5070 | 70 | 33.2 | 1.07 | 0.03 | 27.2 | 0.809 | 0.03 | 0.48 |
| strip pair 0.2 mm, one filament, 30 MHz | 870 (not converged) | 70 | 3.98 | 0.614 | — | 3.65 | 0.528 | — | — |
| boost stage, 3 ports, 100 MHz | 870 / 870 / 870 (not converged) | 61 / 61 / 61 | 29.3 | 2.81 | — | 9.28 | 1.46 | — | — |
| hot loop 0.1 mm, 30 MHz | 990 | 150 | 65.7 | 17.1 | 0.26 | 14.3 | 6.18 | 0.43 | 0.69 |
| strip pair 0.2 mm, filaments, 30 MHz | 750 | 70 | 28.4 | 9.93 | 0.35 | 13.5 | 3.88 | 0.29 | 0.70 |
| hot loop 0.1 mm, 1 MHz | 150 | 150 | 16.1 | 16.2 | 1.01 | 6.07 | 6.1 | 1.00 | 1.00 |
| plane 0.1 mm, 800 kHz | 150 | 150 | 13.3 | 13.1 | 0.99 | 4.22 | 4.21 | 1.00 | 1.00 |
| boost stage, 3 ports, 1 MHz | 55 / 55 / 55 | 56 / 56 / 56 | 2.5 | 2.35 | 0.94 | 1.36 | 1.3 | 0.96 | 1.06 |
| plane 0.2 mm, 800 kHz | 70 | 150 | 2.07 | 2.78 | 1.34 | 1.19 | 1.62 | 1.36 | 1.53 |

Two fitted rules were measured first and **not adopted**: the couplings to the
next cells times 0.6 at every frequency, and the same only where a cell's
reactance is above twice its resistance. The second is no slower than 1.04x
anywhere, but both of its numbers came from the cases at hand, and the hot loop
with edge strands stayed indefinite (-0.10). A factor of 0.5 to 0.7 gave much the
same iterations, which the taper's 1/2 agrees with. A line a case is in the JSON.

- The LM5145EVM copper is not in this repository; `--problem` takes such a file.
- The iteration counts elsewhere in this document predate the change.

### Hot-loop preconditioner experiments that did not pay

Measured before the same-layer near field, on the same hot loop as the table
above (`pk_g00_i29`, 0.2 mm, 183,440 saddle-point unknowns, seven
capacitors in lockstep, `preconditioner="near"` with every layer pair in
`L_near`, restart 120, Flow2, budget 48, `OPENBLAS_NUM_THREADS=1`). "C3" is
one capacitor's GMRES iteration count; the solve time is the seven meshes'.
None was adopted. The scripts and logs are not kept in the repository.

Diagnosis first. A step's time went to the near LU, not to the operator:
231 s of GMRES at tolerance 1e-6 split into 195.5 s of preconditioner
solves, 30.4 s of operator applications and 5.4 s of the rest. The
residual of one capacitor's mesh (C5, preconditioned norm) stayed above
1e-1 for 75 iterations, reached 1e-2 at 105 and then fell a decade every
30 or so (1e-4 at 168, 1e-6 at 236, 1e-9 at 323); after 25 to 50
iterations 80% of the remaining current error was on the top layer, around
the parts.

| Change | Setting | C3 iterations | Solve (s) | Peak RSS (GB) | Outcome |
|---|---|---:|---:|---:|---|
| baseline | radius 1, tolerance 1e-9 | 328 | 416 | 6.4 | — |
| near radius | 2 cells | 320 | 856 | 9.6 | same iterations, twice the time; 3 and 4 not run |
| GMRES restart | 200 | 308 | 399 | 8.0 | iterations barely move: no restart stagnation |
| GMRES restart | 400 | 307 | 372 | 9.5 | as above |
| two-level (aggregation) | 8 x 8-cell aggregates, Galerkin coarse system of 2,240 branches + 1,298 nodes, dense LU, multiplicative | 308 | 626 | 6.7 | coarse system built in 25 s; each step applies the operator twice |
| two-level (aggregation) | as above, tolerance 1e-6 (baseline 211 / 264 s) | 232 | 483 | 6.6 | slower than near alone |
| block GMRES | the seven right-hand sides in one block Krylov space, right preconditioned, tolerance 1e-6 (baseline 211 / 264 s) | 164 steps | 380 | 10.4 | 22% fewer steps, Gram-Schmidt over 7 x 120 vectors costs them back |
| block GMRES | as above, Gram-Schmidt on row chunks over threads, least squares every 8 steps | 168 steps | 256 | 9.7 | break-even with lockstep |
| block GMRES | tolerance 1e-9 (unthreaded Gram-Schmidt) | 240 steps | 569 | 10.5 | 27% fewer steps, slower |
| block preconditioner | what `auto` picks at this size, tolerance 1e-9 | — | > 2,400 | — | stopped after 40 min unfinished |

On C5's mesh the two-level correction reached a preconditioned residual of
1e-6 in 209 iterations against 236 and 1e-9 in 293 against 323: it removes
some of the slow start, not the decade-per-30-iterations tail. An additive
form (no second operator application) was worse than near alone on a small
synthetic four-layer mesh (44 iterations against 36) and was not run on the
board.

The near saddle matrix of C5 (2,510,957 entries) factored under other
column orderings, each in its own process, a 7-column solve timed:

| Ordering | Factor (s) | 7-column solve (s) | L + U entries | Note |
|---|---:|---:|---:|---|
| COLAMD (SuperLU default, used) | 34.8 | 1.00 | 104.4M | — |
| MMD_ATA | 43.1 | 0.97 | 103.6M | no gain |
| MMD_AT_PLUS_A | — | — | — | not done in 20 min |
| METIS nested dissection, pivot threshold 1.0 | 39.2 | 1.23 | 162.5M | more fill |
| METIS nested dissection, pivot threshold 0.1 | 38.9 | 1.13 | 162.5M | more fill |
| METIS nested dissection, pivot threshold 0.01 | 52.3 | 1.26 | 198.6M | more fill |
| COLAMD, factors in complex64 | 27.8 | 1.11 | 104.1M | no faster; preconditioner residual 6e-4 |

The solve is not limited by the bytes of the factors (single precision did
not help) but by one thread walking them; solving the columns on threads
did help (0.37 s on four threads in pairs), and is adopted.

GMRES tolerance trades iterations for nothing the loop inductance shows,
but was not changed: 1e-6, 1e-7, 1e-8 and 1e-9 took 211, 282, 289 and 328
iterations and 264, 332, 365 and 416 s, the copper loop inductance
3.0547951, 3.0547963, 3.0547963 and 3.0547964 nH.

### Block preconditioner (measured, `SHEET_PRECONDITIONER_RESULTS.json`)

The near preconditioner factors the whole saddle-point matrix
`[[Z_near, −A], [Aᵀ, 0]]` with one sparse LU. Its fill is what runs a board
at the acceptance grid out of memory: on a 33 × 30 mm two-layer plane
(35 µm copper, 1.6 mm apart, a via field, two full-width terminals, 800 kHz)
the LU at 0.2 mm (100k branches, 50k nodes) was OOM-killed at 9.4 GB RSS, and
Kicad_PowerOpt's acceptance evaluation of `power_module` at 0.1 mm reaches
9.8 GB for the same reason. `preconditioner="block"` keeps the same
near-field impedance but applies it by block elimination: `Z_near` factored
on its own (a local stencil, small fill, MMD ordering) and the Schur
complement `Aᵀ Z_near⁻¹ A` replaced by the diagonal variant's nodal
admittance `Aᵀ diag(Z)⁻¹ A`. The far-field coupling is not where the memory
goes: the convolution kernel of this plane is a few MB.

`experiments/sheet_preconditioner_benchmark.py`, AMD Ryzen 7 9700X 8-Core Processor,
16 logical CPUs, Python 3.12.14, NumPy 2.3.5,
`OPENBLAS_NUM_THREADS=1`, tolerance 1e-09, restart 120,
each variant in its own process:

| Pitch (mm) | Preconditioner | Branches / nodes | GMRES iterations | Wall (s) | Peak RSS (MB) | Max relative difference |
|---:|---|---:|---:|---:|---:|---|
| 0.5 | near | 15,890 / 8,052 | 36 | 2.1 | 327 | 0.0e+00 vs near |
| 0.5 | block | 15,890 / 8,052 | 256 | 4.0 | 174 | 9.1e-12 vs near |
| 0.5 | diagonal | 15,890 / 8,052 | 1505 | 14.9 | 134 | 5.7e-10 vs near |
| 0.25 | near | 63,422 / 31,944 | 39 | 27.4 | 2,177 | 0.0e+00 vs near |
| 0.25 | block | 63,422 / 31,944 | 311 | 20.9 | 534 | 2.3e-10 vs near |
| 0.25 | diagonal | 63,422 / 31,944 | 2987 | 112.7 | 334 | 5.1e-10 vs near |
| 0.2 | near | — | — | — | — | not run: the saddle LU of this size was OOM-killed at 9.4 GB RSS on this 14.5 GB host |
| 0.2 | block | 99,721 / 50,160 | 356 | 39.6 | 835 | 0.0e+00 vs block |
| 0.2 | diagonal | 99,721 / 50,160 | 3468 | 210.1 | 491 | 8.0e-10 vs block |

Block reaches the near solution to `1e-9` everywhere. Where the near LU fits
(0.5 mm) it is the faster choice (2.1 s against 4.0 s) at a modest 0.3 GB;
from 64k branches on it needs four times block's memory and is slower
(27.4 s against 20.9 s at 0.25 mm), and at 0.2 mm only block and diagonal
run. The diagonal variant needs 8–10× block's iterations and 3–5× its time.
`preconditioner="auto"` therefore takes `near` below `AUTO_BLOCK_FROM_UNKNOWNS`
(60,000 saddle-point unknowns, between the 0.5 mm and 0.25 mm rows) and
`block` above. **Decision:** `block` adopted as the large-system
preconditioner and `auto` made the default of `solve_sheet_case` and of the
current-field contract (2026-10-05, after the consumer's acceptance
evaluation of `power_module` at 0.1 mm ran in 3.1 GB with `block` where
`near` exceeded 9.8 GB; Kicad_PowerOpt
`docs/research/acceptance_memory_power_module_2026-10-05.json`). The first run of the benchmark judged block by GMRES iterations
(3× near) and failed it; that criterion was replaced by wall time before
adoption because an iteration of the two variants is not the same unit (the
JSON records both the counts and the note).

### Where auto switches to block, measured again (`SHEET_PRECONDITIONER_AUTO_RESULTS.json`)

The 60k switch above was set when the near LU still carried the couplings
across layers.  With the near field cut to each branch's own layer the same
plane was measured again from 0.5 to 0.1 mm, near and block only
(`experiments/sheet_preconditioner_benchmark.py --variants block,near
--near-up-to-mm 0.1`, AMD Ryzen 7 9700X, Python 3.12.14, NumPy 2.3.5,
`OPENBLAS_NUM_THREADS=1`, 800 kHz, tolerance 1e-9, restart 120, each variant
in its own process):

| Pitch (mm) | Saddle unknowns | Near wall (s) | Near peak RSS (MB) | GMRES iterations block / near | Block wall (s) | Block peak RSS (MB) | Block vs near |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 23,942 | 0.64 | 213 | 238 / 32 | 1.43 | 168 | 1.3e-10 |
| 0.25 | 95,366 | 4.69 | 769 | 383 / 38 | 9.21 | 415 | 1.1e-10 |
| 0.2 | 149,881 | 8.37 | 1,227 | 410 / 41 | 15.68 | 613 | 2.5e-10 |
| 0.15 | 265,836 | 20.8 | 2,371 | 641 / 44 | 46.86 | 1,026 | 3.6e-10 |
| 0.1 | 598,714 | 67.88 | 5,955 | 1184 / 49 | 225.39 | 2,310 | 4.9e-10 |

The near LU now fits where it was OOM-killed (0.2 mm: 1.2 GB) and is the
faster variant at every size, at 0.30 to 0.53 of block's time; block keeps
its memory advantage (about 4 KB of peak RSS per unknown against near's 8.1
to 9.9 KB).  On four layers with 0.2 mm between the outer pairs block is no
alternative at all: the 30-port fixture of the next section (83,440
unknowns) did not finish its first frequency in 15 minutes with block, where
near took 100 s.

**Decision** (kept for the SuperLU factor only, see the next section): `auto` takes `near` below `AUTO_BLOCK_FROM_UNKNOWNS` = 400,000
saddle-point unknowns and `block` from there, for memory alone: the size at
which near's peak RSS, at the largest per-unknown figure measured, reaches
4 GB (411,810, from the JSON's `decision.auto_threshold`).  The switch is a
fixed size, not the memory free at solve time, so the choice and the bits of
a solve do not depend on the machine.  Solves between 60k and 400k unknowns
with `auto` now run near: faster, with about twice block's memory, and their
bits move within the tolerance.

### Near at every size, factored by MUMPS (2026-11-12)

The 400k switch sent every conductor of a filled board to block, and block
is where a filled board's time went: Kicad_PowerOpt's real-fill evaluation
of the LM5145EVM-HD-20A-2L spent 2,196 s of 2,917 s in the full-domain
baseline, ten conductor solves at 214 kHz of 1,200 to 1,714 GMRES
iterations each.  The near preconditioner takes a few dozen iterations there,
but SciPy's SuperLU of the saddle matrix does not fit.  MUMPS does: the
saddle matrix `[[Z_near, -A], [A^T, 0]]` with its node rows negated and
`-delta I` in the zero block is quasi-definite, so its symmetric LDL^T exists
for any order, and MUMPS factors it with METIS in a fraction of SuperLU's
fill (`near_factorization="mumps_quasi_definite"`, `src/electrical/sheet_peec/near_factor.py`;
`delta` = 1e-12 of the median `|Z_ii|`, threshold pivoting `CNTL(1)` = 0.01;
a check solve refuses a factor whose own residual exceeds 1e-3).

Flow2 t1-share, AMD EPYC 9965, gcc build of the core and of MUMPS 5.9.1
with a single-threaded OpenBLAS, tolerance 1e-9, restart 120, each line one
process.  The real-fill PGND baseline (two excitations, 214,358 Hz, one
filament, 1,050,851 branches and 425,678 nodes; 48 cores, one NUMA node,
thread budget 48; docs/SHEET_NEAR_MUMPS_DEFAULT_RESULTS.json):

| Preconditioner | GMRES iterations | Wall (s) | Note |
|---|---:|---:|---|
| block (what `auto` took) | 1,523 / 1,714 | 2,233.6 | |
| near, MUMPS | 43 / 43 | 84.5 | loss and span agree with block to 3e-11 |
| near, SuperLU | — | — | killed for memory (PBS, numa=1) |

At 30 MHz, with the conductors cut into filaments (192 cores, thread budget
48, MUMPS with its L0 tree parallelism as it then ran):

| Problem | Branches / nodes | Preconditioner | GMRES iterations | Wall (s) | Peak RSS (GB) |
|---|---:|---|---:|---:|---:|
| EVM hot loop, 0.1 mm | 294,468 / 147,810 | near, MUMPS | 395 | 96.7 | 2.84 |
| EVM hot loop, 0.1 mm | 294,468 / 147,810 | near, SuperLU | 395 | 159.5 | 4.65 |
| EVM hot loop, 0.1 mm | 294,468 / 147,810 | block | — | > 5,400 | stopped by the 5,400 s timeout (no result line) |
| real-fill PGND, 7 filaments a layer | 1,814,730 / 640,094 | near, MUMPS | 470 / 518 | 1,849.0 | 55.7 |
| real-fill PGND, 7 filaments a layer | 1,814,730 / 640,094 | block | — | > 5,400 | stopped by the 5,400 s timeout (no result line) |

MUMPS's peak is about 23 KB per saddle unknown with seven filaments and
6.4 KB with one, against the 8 to 10 KB the SuperLU factor took on the small
plane above; block's memory advantage no longer buys a solve that finishes.

**Decision:** the near factor is `"auto"`: MUMPS where the core is built
with `-DPCB_NATIVE_MUMPS=ON`, SuperLU otherwise.  With MUMPS, `auto` is
`near` at every size.  With SuperLU (a core without MUMPS, or
`near_factorization="superlu"` named) `auto` keeps the switch above and takes
`block` from `AUTO_BLOCK_FROM_UNKNOWNS` = 400,000 unknowns: slower, but the
SuperLU saddle LU of that size would pass 4 GB and of a filled board's
conductor would not fit at all.  `block` and `diagonal` otherwise run only
when named.

**Order of the CPU paths (0.14.1).** The user's order, 2026-11-12 ("MUMPSが無い
ときだけblockに切り替える逃げ道を残そう") and 2026-11-20 ("MUMPS&near,
superLU+near, superLU+block(40万未知数以上の大規模), scipy"):

1. `mumps+near`: the core links MUMPS; near at every size, with edge strands
   and face coverage.
2. `superlu+near`: no MUMPS, below 400,000 unknowns; near by SuperLU, with
   both.
3. `superlu+block`: no MUMPS, from 400,000 unknowns; block cannot carry cut
   branches, so edge strands and face coverage are left out, with a
   `RuntimeWarning` naming the MUMPS build.
4. `scipy`: no C++ core at all; the NumPy/SciPy paths (2 or 3 by size), with a
   one-time warning.

In 0.14.0 a mesh with edge strands or face coverage always took near, so
without MUMPS a solve above 400,000 unknowns factored near by SuperLU, the
path that ran out of memory on a filled board's PGND, and the 0.13 fallback
held only at DC.  `current_field_contract.solver_path` now decides the path
once, from the mesh's branches and nodes (an upper bound of the solve's
unknowns) before the branches are cut, and the solve takes it; the metrics
record it as `solver_path`.  With `preconditioner="block"` or `"diagonal"`
named, face coverage is left out with a warning (0.14.0 refused the solve).
The device chooses for itself (cuDSS or SuperLU near).

**Threads and bits.** MUMPS's OpenMP factorization sums in an order its team
sets.  With its L0 tree parallelism (`ICNTL(48)`, on by default) the bits
changed from run to run at a fixed thread count (three runs of the hot loop
at 0.2 mm on 8 threads: three digests, as reported at the time; the raw
output was not kept).  With it off (`ICNTL(48)` = 0, as
set) a count gives the same bits run after run, but counts differ from one
another, and the speed is much the same (8 threads, L0 off against on: 0.90
of the time on the hot loop at 0.2 mm, 0.96 at 0.1 mm, 1.32 on the
real-fill SW conductor).  Timing and digests of that setting, 214 kHz SW
conductor of the real fill (70,618 branches, 28,664 nodes, two excitations)
and the hot loop at 30 MHz:

| Problem | Factor threads | Wall (s) | Peak RSS (GB) | Digest |
|---|---:|---:|---:|---|
| real-fill SW | SuperLU, budget 8 | 36.6 | 2.73 | `d3e4e2c7` |
| real-fill SW | 1 | 11.7 | 1.24 | `c50e3d80` |
| real-fill SW | 8 | 5.5 | 1.28 | `b015ba26` |
| real-fill SW | 48 | 5.4 | 1.35 | `b015ba26` |
| hot loop, 0.2 mm | 1 | 28.0 | 0.59 | `60ed23e7` |
| hot loop, 0.2 mm | 8 | 19.4 | 0.59 | `1fa11390` |
| hot loop, 0.2 mm | 48 | 19.1 | 0.64 | `1fa11390` |
| hot loop, 0.1 mm | 8 | 87.6 | 2.11 | `81555a63` |
| hot loop, 0.1 mm | 48 | 87.3 | 2.23 | `81555a63` |

On the 8-core Ryzen of the tests 1 and 2, 3, and 4 and more threads gave three
digests.  So the factor runs on one thread unless `near_factor_threads` (an
integer, or `"budget"`) asks for more, and results are promised the same bits
only at the same thread counts ([DESIGN.md](DESIGN.md#reproducibility)).

## The DC network on its own (`dc_network`)

At zero frequency the sheet mesh is a resistor network, and a router that
screens thousands of shapes needs that network and nothing else: no
inductance operator, no preconditioner, an exact answer, and often the
sensitivity of one voltage to every branch. `electrical.sheet_peec.dc_network`
is that solve with the mesh left to the caller.

- `ConductanceNetwork(node_count, left, right, conductance)`: numbered nodes and
  the branches between them, in siemens. The caller decides what a node is (a
  cell on a layer) and which branches exist (in-plane neighbours, vertical
  connections).
- `solve_conductance_network(network, reference, injection,
  objective_weights=None)`: node `reference` is held at 0 V and dropped. The
  reduced Laplacian is factored once by SuperLU (COLAMD ordering, threshold
  pivoting as in SciPy's `splu`) and the forward and every adjoint right-hand
  side (`L λ = c`, the Laplacian being symmetric) are one solve. The result
  carries the potentials, the branch currents, each node's net branch current,
  the I²R loss and the relative residual.
- `split_branch_sensitivity(network, branch_product, in_plane)`: `G·ΔV·Δλ` per
  branch, with an in-plane branch split half to each endpoint (two half-cells
  in series) and vertical branches kept apart. With every conductance scaled
  alike the terms add back to the objective, which is the identity a caller
  can check an adjoint against.

The solve runs in the C++ core (`electrical._pcbcore`, `cpp/src/network/`),
with SuperLU 7.0.1 built from source with its bundled BLAS and linked into
the module: one thread, the same BLAS on every machine. The order of every
floating-point operation is fixed: the matrix is assembled from the branches
in the order given, duplicate entries accumulate in sequence, and node
currents and the loss are running sums in branch order. The same network and
injection therefore give the same bits on every call and at every thread
budget. Without the build, the NumPy implementation in
`_dc_network_reference.py` answers (`splu` with objectives, `spsolve`
without); the two agree to roundoff, not bit for bit.

Kicad_PowerOpt's search screen (`physics/sparse_resistive.py`) moved onto this
module unchanged in numbers (its replay of 80 recorded power_module cases,
each solved with and without an adjoint objective, matched the earlier code
bit for bit). On the C++ core the same replay differs by at most 6.9e-10
relative in any value, excluding the fields that record roundoff itself
(sensitivity closure error, relative residual); the count of cells with a
negative sensitivity moves by 1 to 4 in 28 of 160 solves, cells whose
sensitivity is roundoff-sized.
`tests/test_dc_network.py` checks the solve against a dense one, the adjoint
against a dense solve of `L λ = c`, the sensitivity closure and
reproducibility.

### Near block in strips (measured, `SHEET_NEAR_TILES_RESULTS.json`)

The block preconditioner spends its time in SuperLU: factoring `Z_near` and
solving it twice per GMRES step, all on one thread. `near_tiles=k` cuts the
active branches into `k` strips of equal size in the order of their left
node (the raster order, so bands of rows), drops the couplings of `Z_near`
between strips, and factors and solves the strips side by side on a thread
pool as wide as the thread budget. It is a weaker preconditioner of the same
system, so GMRES still reaches the whole block's solution; the strips factor
with less fill than the whole, which is why one thread gains too, and each
strip is independent, so the result does not depend on the budget. The
operator's flux apply is batched the same way: every layer of every family
in one `scipy.fft.rfft2` and every product in one `irfft2`, with
`workers` the budget, and the mesh scatters and gathers branch currents by
index arrays.

`experiments/sheet_near_tiles_benchmark.py`, AMD Ryzen 7 9700X 8-Core Processor,
8 physical cores, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.1,
BLAS on one thread, the plane of the table above at 800 kHz,
`block`, tolerance 1e-09, restart 120; differences against `near_tiles=1` at
the same budget:

| Pitch (mm) | Threads | `near_tiles` | GMRES iterations | Wall (s) | Max relative difference |
|---:|---:|---:|---:|---:|---|
| 0.5 | 1 | 1 | 256 | 2.59 | 0.0e+00 |
| 0.5 | 1 | 2 | 233 | 1.81 | 1.3e-10 |
| 0.5 | 1 | 4 | 238 | 1.87 | 1.3e-10 |
| 0.5 | 1 | 8 | 213 | 1.55 | 1.7e-10 |
| 0.5 | 1 | 16 | 212 | 1.55 | 1.8e-10 |
| 0.5 | 8 | 1 | 256 | 2.28 | 0.0e+00 |
| 0.5 | 8 | 2 | 233 | 1.34 | 1.3e-10 |
| 0.5 | 8 | 4 | 238 | 1.39 | 1.3e-10 |
| 0.5 | 8 | 8 | 213 | 1.46 | 1.7e-10 |
| 0.5 | 8 | 16 | 212 | 1.54 | 1.8e-10 |
| 0.25 | 1 | 1 | 311 | 14.97 | 0.0e+00 |
| 0.25 | 1 | 2 | 388 | 12.17 | 2.8e-10 |
| 0.25 | 1 | 4 | 383 | 11.56 | 2.9e-10 |
| 0.25 | 1 | 8 | 390 | 11.74 | 3.1e-10 |
| 0.25 | 1 | 16 | 383 | 10.81 | 3.3e-10 |
| 0.25 | 8 | 1 | 311 | 13.99 | 0.0e+00 |
| 0.25 | 8 | 2 | 388 | 9.84 | 2.8e-10 |
| 0.25 | 8 | 4 | 383 | 9.40 | 2.9e-10 |
| 0.25 | 8 | 8 | 390 | 9.96 | 3.1e-10 |
| 0.25 | 8 | 16 | 383 | 10.01 | 3.3e-10 |
| 0.2 | 1 | 1 | 356 | 27.55 | 0.0e+00 |
| 0.2 | 1 | 2 | 407 | 20.48 | 2.2e-10 |
| 0.2 | 1 | 4 | 410 | 20.34 | 3.0e-10 |
| 0.2 | 1 | 8 | 416 | 19.86 | 1.5e-10 |
| 0.2 | 1 | 16 | 435 | 20.29 | 1.3e-10 |
| 0.2 | 8 | 1 | 356 | 25.89 | 0.0e+00 |
| 0.2 | 8 | 2 | 407 | 16.45 | 2.2e-10 |
| 0.2 | 8 | 4 | 410 | 15.76 | 3.0e-10 |
| 0.2 | 8 | 8 | 416 | 17.01 | 1.5e-10 |
| 0.2 | 8 | 16 | 435 | 17.79 | 1.3e-10 |

Flux apply, ms per call, against the per-layer NumPy loop it replaced:

| Pitch (mm) | Per-layer NumPy | Batched, 1 thread | Batched, 8 threads | Max relative difference |
|---:|---:|---:|---:|---|
| 0.5 | 1.1 | 1.1 | 0.4 | 3.9e-16 |
| 0.25 | 2.8 | 2.5 | 0.9 | 4.4e-16 |
| 0.2 | 3.8 | 4.2 | 1.5 | 3.5e-16 |

With the batched FFT and the index scatter alone, the 0.2 mm block solve
takes 25.9 s at 8 threads against 39.6 s in the table above; four strips take
it to 15.8 s. Every strip count converges within 4e-10 of the whole block and
is faster at every pitch and budget; iterations rise by up to 23 % at
0.25 mm, where the fill saved still pays for them. **Decision:**
`DEFAULT_NEAR_TILES = 4`, the fastest count on the largest pitch at the
largest budget (candidates [2, 4, 8, 16]); the batched flux FFT adopted
(batched FFT within 1e-12 of the per-layer NumPy loop at every budget).

### Several excitations of one mesh (measured, `SHEET_CASES_RESULTS.json`)

A board's cases often drive one conductor several ways: the same role in two
switching states, a port basis. Past the near strips, the time of a block
solve is the preconditioner's SuperLU solves and GMRES's Gram-Schmidt, both
reading arrays far larger than the cache and neither running faster on more
threads. `solve_sheet_cases(mesh, operator, terminal_sets)` therefore solves
excitations that drive the same components together: one reduced system and
one preconditioner, and the GMRES solves in lockstep -- each column runs the
same restarted, left-preconditioned GMRES as `solve_sheet_case` on its own
Krylov space, while the operator (`apply_many`) and the preconditioner
(SuperLU with several right-hand sides) are applied to all running columns at
once and the columns' Gram-Schmidt steps run side by side. Each excitation
gets the bits and the iteration count it gets alone on OpenBLAS (Linux,
Windows).  On Apple's Accelerate BLAS (the macOS arm64 wheels of NumPy and
SciPy) the iteration count holds but the bits need not: the pFFT test of
`tests/test_sheet_pfft.py` differed in the last bits on macOS 15 in CI
(2026-11-01), while the smaller uniform-operator test kept them.  The likely
cause is SuperLU's solve with two right-hand sides against two solves of one
on Accelerate; it was not reproduced on a Mac.
`solve_current_field_problems` groups current-field problems of one geometry
the same way.

`experiments/sheet_cases_benchmark.py`, AMD Ryzen 7 9700X 8-Core Processor, thread budget
8, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.1, the plane of the
tables above at 800 kHz, `block`, tolerance 1e-09, restart 120; each
excitation feeds the left edge over a different span of rows:

| Pitch (mm) | Branches | Excitations | GMRES iterations | One by one (s) | Together (s) | Speed-up | Same bits |
|---:|---:|---:|---|---:|---:|---:|---|
| 0.5 | 15,890 | 2 | 238, 241 | 3.0 | 2.2 | 1.38x | yes |
| 0.5 | 15,890 | 4 | 238, 214, 241, 237 | 5.9 | 3.4 | 1.74x | yes |
| 0.25 | 63,422 | 2 | 383, 405 | 19.8 | 14.1 | 1.41x | yes |
| 0.25 | 63,422 | 4 | 383, 411, 405, 414 | 40.4 | 23.7 | 1.71x | yes |
| 0.2 | 99,721 | 2 | 410, 473 | 35.2 | 25.7 | 1.37x | yes |
| 0.2 | 99,721 | 4 | 410, 523, 473, 469 | 74.5 | 47.1 | 1.58x | yes |

**Decision:** adopted (every pitch and count: solutions identical to the bit, converged, and together no slower than one by one).

### Lockstep width by memory (measured, `SHEET_LOCKSTEP_MEMORY_RESULTS.json`)

Every excitation in a lockstep group holds its own Krylov basis -- restart + 1
vectors of the saddle-point size -- and its share of the batched transforms,
so a group's memory grows with its width.  On a four-layer board at 0.1 mm
six excitations of one mesh held 3.5 GB of bases alone (584 MB each) and a
plane_opt run went out of memory.  `solve_sheet_cases` therefore cuts a group
into lockstep columns that fit in `LOCKSTEP_MEMORY_FRACTION` (0.5) of
`MemAvailable` when the Krylov solve starts, after the factors are built.  A
column is reckoned by `lockstep_column_bytes`: `16 · size · (restart + 1 + 8)`
for the basis and work vectors, plus `2 · (2 · layers + levels)` transform
planes of `4 · 48` bytes per grid cell (zero-padded input, spectra,
accumulated products and inverse over a 2 × 2 padding), taken 1.1 times.  A
cut of one is solved alone; the cut changes the time, never the bits, and
each solution reports the width it shared as `lockstep_columns` (the contract
copies it into the metrics).  Off Linux, where `MemAvailable` is unknown, the
group is not cut.

The benchmark runs a group of 2 and of 4 excitations through one full
restart cycle (restart 120, every basis vector written) in separate
processes and takes the peak-RSS difference over the two extra columns:

| mesh | unknowns | measured / column | estimate | estimate / measured |
| --- | ---: | ---: | ---: | ---: |
| plane 0.5 mm | 23,942 | 61 MB | 63 MB | 1.03 |
| plane 0.25 mm | 95,366 | 235 MB | 250 MB | 1.07 |
| plane 0.2 mm | 149,881 | 374 MB | 393 MB | 1.05 |
| four layers 0.25 mm | 181,962 | 450 MB | 494 MB | 1.10 |
| four layers 0.2 mm | 286,154 | 718 MB | 777 MB | 1.08 |

Without the margin the count was within 5 % of the measurement on either
side; repeated measurements move by about 3 %.

**Decision:** adopted (on every case the estimate is at least the measured
column and at most 2.5 times it).

### Conductors side by side (measured, `SHEET_CONDUCTOR_PROCESSES_RESULTS.json`)

A call of `solve_current_field_problems` often holds several conductors: a
board's roles, each with its cases.  One conductor's solve is mostly the
preconditioner's SuperLU solves and GMRES, which do not run faster on more
threads, so a call solved its conductors one after another on a few cores of
whatever budget it had.  Its conductors share nothing, and they are now
solved side by side, each in a worker process of its own (`spawn`) on an even
share of the thread budget and of the free memory (`memory_share`, which the
lockstep cut reads).  How many run at once is the smallest of the conductor
count, the budget, and the largest conductors whose estimate
(`conductor_bytes`: saddle-point unknowns counted from the cells, every
filament, at `CONDUCTOR_BYTES_PER_UNKNOWN` + `CONDUCTOR_BYTES_PER_UNKNOWN_PER_FILAMENT`
times the layer's filaments = 4.6 + 3.4 n KB, the near + MUMPS peaks of
6.4 KB at one filament and 22.7 KB at seven with a quarter added; 1.5 times
that where the near factor is SuperLU) fits together in
`CONDUCTOR_MEMORY_FRACTION` (0.5) of `MemAvailable`.  Below
`CONDUCTOR_PROCESS_FROM_UNKNOWNS` (100k) in the largest conductor a worker's
start would cost more than it saves, and the call stays in the caller's
process.  Each result carries the width as the `conductor_width` metric and
is the one its conductor gets alone, to the bit.

Measured on Flow2 (AMD EPYC 9965, 192 cores, budget 192) with Kicad_PowerOpt's
full-domain baseline of the 2-layer LM5145 EVM: five conductors of 1.09M to
1.26M unknowns at 0.1 mm, two cases each, 214 kHz, `block`, tolerance 1e-9
(1,000 to 1,700 GMRES iterations a case):

| layout | wall (s) | each conductor (s) | speed-up |
| --- | ---: | ---: | ---: |
| one after another | 7,599 | 1,135 to 2,026 | 1.00 |
| five on threads, budget 38 each | 6,548 | 4,795 to 6,548 | 1.16 |
| five in processes, budget 38 each | 2,067 | 1,174 to 2,050 | 3.68 |

On threads every conductor took three to four times its time alone: their
GMRES steps queue on the interpreter's lock.  In processes each takes about
its time alone (largest worker 10.9 GB), and the call ends with its largest
conductor.  The solutions of all ten cases were the same bits in every
layout.

**Decision:** adopted in processes; threads rejected.

### The C++ operator on batches of sets (measured, `SHEET_OPERATOR_BATCHING_RESULTS.json`)

Profiling a hot loop of Kicad_PowerOpt (eight sheet layers of which four are
bridge sheets of a few hundred cells each, 225 × 320 cells, eight
excitations, `near`, tolerance 1e-6) put most of the solve in the C++
`ConvolutionOperator`.  It applied one set of currents at a time, split its
team by layer, and allocated its spectra and every transform's padding afresh,
so each application mapped and faulted in new pages and the time did not fall
past two threads.  The operator now keeps the spectra of the sets it applies
in a workspace between applications and per-thread row buffers, transforms
only the rows that carry data and inverts only the rows kept, runs every
plane's transform as a task of its own, and forms the products over 64-entry
stretches of the spectrum, reading each stretch of a kernel once for every set
in the batch.  `SheetInductanceOperator.apply_many` hands it a lockstep
step's sets together (each column's real and imaginary parts).  Sets whose
spectra fit in 24 MiB go in batches of that size, larger ones in batches of up
to 1 GiB.  Every output keeps its sums over source layers in layer order, so
nothing moves by a bit, whatever the batch or the thread count.  The kernel
products are spelled out as `-fcx-limited-range` makes them, since Clang 17
(AOCC 5.2.0) lacks the flag and took the Annex G path through `__muldc3`
otherwise.  A core built with Clang or AOCC runs on LLVM's libomp, whose
threads spin for 200 ms after each parallel region and starved the SuperLU
and Gram-Schmidt threads of a solve; `electrical.backend` sets
`KMP_BLOCKTIME=0` unless the environment has it.

`experiments/sheet_operator_batching_benchmark.py`, AMD Ryzen 7 9700X 8-Core
Processor, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.1, current ba54a9b against
candidate 0da768b, each core built with GCC 12.5.0 and with AOCC 5.2.0 (clang
17.0.6).  The operator is shaped like that hot loop (8 layers, 7 levels,
225 × 320, 0.25 mm); the solve is `solve_sheet_cases` on the 0.25 mm plane
with four bridge sheets above it (63,575 branches, eight excitations in
lockstep, `near`, 1e-6, restart 120, 187 iterations at most):

| Compiler | Build | One set, 1 / 2 / 4 / 8 threads (ms) | Ten sets on 8 threads (ms a set) | Solve (s) |
|---|---|---|---:|---:|
| GCC 12.5.0 | current | 57.65 / 45.75 / 46.43 / 57.26 | 58.29 | 34.47 |
| GCC 12.5.0 | candidate | 47.95 / 28.16 / 22.83 / 24.68 | 19.94 | 32.43 |
| AOCC 5.2.0 | current | 56.63 / 45.41 / 43.68 / 55.73 | 56.19 | 36.22 |
| AOCC 5.2.0 | candidate | 47.29 / 30.90 / 22.34 / 22.45 | 18.65 | 32.10 |

The operator's outputs and the solutions are the same to the bit in all four
builds.  The plane spends most of its solve in the near preconditioner's
SuperLU solves and in Gram-Schmidt, so its solve gains less (1.06 times with
GCC, 1.13 with AOCC) than the operator does (2.92 and 3.01 times).

**Decision:** adopted (for each compiler: operator and solve identical to the
bit, the operator no slower at any thread budget, the solve faster and
converged).

## Capacitance between conductors (adopted, `SHEET_CAPACITANCE_RESULTS.json`)

**Decision:** adopted. The criteria, set before the measurements, are 5 % of
error against the references below and 10 % of the time of one impedance
frequency; it stays within 3.0 % and takes 5.0 %. **Divided between the pads it
takes 12.0 %, over the 10 %**: 9.8 % for the foils, the rest for the walls of
the via barrels. It is adopted all the same, because without the walls a
signal net through a via is 17 to 69 % off ("Around vias, against a 3D FEM"),
and the time is paid once for all frequencies. The impedance solve is unchanged and still carries no charge; this is a
second, electrostatic solve over the same copper, and runs only when asked for.

`sheet_capacitance` solves `P q = v` for the charge on the copper, `P`
Ruehli's coefficients of potential, and sums it per conductor into the
Maxwell capacitance matrix.

- **Charge sheets.** Every foil carries one at each face, whatever cuts its
  thickness (`foil_faces`). `P` is one 2D convolution per pair of sheets.
- **Barrel walls.** A via whose barrel is stated carries charge on its wall
  between the foils (`sheet_barrel_charge`, "Around vias, against a 3D FEM").
- **Dielectric.** `BoardDielectric` is a slab with air on both sides, or a
  medium without end. The slab is a series of images (`images`), checked
  against the layered boundary-value problem solved directly.
- **Layers of different permittivity.** `BoardDielectric.of_layers` takes the
  cores and prepregs from the bottom up; neighbours of one material become one
  layer, and one layer is the slab above. Between two layers the potential goes
  at most four ways; what each adds behind its shortest path is fitted once, by
  linear least squares, to images at fixed distances (`layered_dielectric`).
  Equal layers give the slab's own series, the potential and the flux meet the
  conditions at every face, and source and observer may be exchanged, within
  2e-6 for the potential (`tests/test_layered_dielectric.py`). The faces are
  flat: an inner foil's height belongs to the prepreg that flows around it.
- **Panels.** The mean of `1/r` over two square cells in closed form within
  20 cells, `1/r` with the cells' second moments beyond.
- **Solve.** Block conjugate gradients over all distributions. The
  preconditioner is a factorised sparse approximate inverse over 3 x 3 cells
  of every sheet. A symmetrised local inverse was tried first and is
  indefinite on four-layer copper, where CG broke down.
- **Loss.** `loss_tangent` enters to first order, `q^T (dP) q`.
- **Edges.** A uniform grid misses the charge crowding at the copper's edges
  to first order in the cell. `extrapolate=True` solves on the mesh's cells
  and on cells half as large, started from the coarser charges, and takes
  the limit; the contract does so by default.

`port-impedance-problem/v1` takes an optional `dielectric`
(`relative_permittivity`, `loss_tangent`, and `bottom_z_mm` / `top_z_mm`,
by default the outer foils' inner faces; or `layers`, each with a
`relative_permittivity`, a `loss_tangent` and a `thickness_mm`, from the bottom
up, and `bottom_z_mm`: without it they have to fill the height between the
outer foils). `dielectric_from_kicad_stackup(...).as_mapping()` states a KiCad
stackup's. `solve_port_capacitance_problem`
names each piece of copper after the nets of its pads;
`PortCapacitanceResult.parts()` are the branches `BoardNetwork` takes beside
the copper's matrix. Copper without a port floats without net charge. The
matrix is `Q^T V + V^T Q - Q^T P Q`, second order in the charges' error.
`capacitance_tolerance` (1e-5) is the matrix's: the part of
`sqrt(C_ii C_jj)` an entry may have left to move when the solve ends.

Accuracy at 0.2 mm cells, capacitance per length:

| Conductors | Reference | pF/m | Mesh cells | Extrapolated |
|---|---|---:|---:|---:|
| microstrip pair, 4.8 mm wide, 1.51 mm apart, slab | Hammerstad–Jensen | 146.6 | -0.5 % | +0.2 % |
| microstrip pair, 1.2 mm wide, 1.51 mm apart, slab | Hammerstad–Jensen | 53.1 | -2.1 % | -0.1 % |
| microstrip pair, 4.8 mm wide, 0.2 mm apart, slab | Hammerstad–Jensen | 945.1 | -0.6 % | -0.2 % |
| coplanar pair, 1 mm wide, 0.2 mm apart, 71 um copper, no slab | 2D boundary elements, side walls included | 25.1 | -11.7 % | -3.0 % |
| coplanar pair, 1 mm wide, 0.2 mm apart, 35 um copper, no slab | 2D boundary elements, side walls included | 23.3 | -9.6 % | -1.8 % |
| stacked pair, 1 mm wide, 0.2 mm apart, 71 um copper, no slab | 2D boundary elements, side walls included | 60.1 | -4.2 % | -1.5 % |
| stacked pair, 4.8 mm wide, 0.2 mm apart, 35 um copper, no slab | 2D boundary elements, side walls included | 231.1 | -0.9 % | -0.3 % |

Cost on the four-layer boost stage of `port_impedance_scale_benchmark.py`
(28,195 cells at 0.25 mm, 5 pieces of copper, AMD Ryzen 7 9700X 8-Core Processor, 8 threads):
0.30 s and 9 iterations on the mesh's cells, 1.07 s and 15
extrapolated (medians of five runs), 0.79 s without the walls of its 196 via barrels. One frequency (30 MHz) of the same board's 30-port
impedance (one filament, edge strands, tolerance 1e-6) takes 21.4 s, so the
capacitance adds 5.0 % of one frequency. The 10 % set beforehand are met. Branches in pF, beside cells of a half
and a quarter extrapolated, and beside the foils without the walls:

| Branch | Mesh cells | Extrapolated | Finer cells | Extrapolated, no walls |
|---|---:|---:|---:|---:|
| VIN – PGND | 33.003 | 33.848 | 33.978 | 31.484 |
| VIN – VOUT | 0.033 | 0.033 | 0.033 | 0.033 |
| VIN – SW | 0.081 | 0.096 | 0.098 | 0.096 |
| PGND – VOUT | 47.458 | 48.721 | 48.914 | 44.943 |
| PGND – SW | 13.142 | 13.245 | 13.266 | 13.245 |
| VOUT – SW | 0.082 | 0.097 | 0.099 | 0.097 |

The largest change against the finer cells is 17.5 % on the mesh's cells and
2.1 % extrapolated, both on a branch of neighbouring pours one cell apart. The
walls add 8 % to VIN and VOUT here: 0.6 mm barrels in 0.75 mm holes.

### Where the branches hang

Alone, the capacitance between two conductors joins their reference pads.
Given the impedance result of the same problem
(`solve_port_capacitance_problem(..., impedance=...)`, that solve with
`keep_solutions=True`), it is divided between all the pads:

    C_pq = w_p^T P^-1 w_q

`w_p` (`pad_weights`) is the copper's potential with pad `p` at 1 V and the
others at 0, read off the port solves with no further field solve. The
weights over a conductor sum to one, so the pads' matrix adds up to the
conductors'. This is the first-order term of the charge in the AC equations.
The weights are taken at the highest solved frequency, their real part, and
used at all: once the inductance outweighs the resistance they no longer
move, and the capacitance is one constant matrix that a SPICE netlist could
hold. Some branches between pads of one conductor are negative; together they
store energy.

A 40 mm strip pair (6.01 pF) against the transmission line of the same R,
L and C, error of the input impedance (near, far: the end of the reference
pads):

| MHz | Length (rad) | Open, near | Open, far | Open, divided | Shorted, no capacitance | Shorted, near | Shorted, far | Shorted, divided |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.002 | 0.0 % | 0.0 % | 0.00 % | 0.0 % | 0.0 % | 0.0 % | 0.00 % |
| 30 | 0.048 | 0.1 % | 0.2 % | 0.02 % | 0.1 % | 0.2 % | 0.1 % | 0.00 % |
| 100 | 0.160 | 0.9 % | 1.7 % | 0.21 % | 0.8 % | 1.7 % | 0.8 % | 0.02 % |
| 200 | 0.319 | 3.5 % | 7.0 % | 0.88 % | 3.4 % | 7.5 % | 3.4 % | 0.06 % |
| 300 | 0.478 | 8.4 % | 16.4 % | 2.06 % | 7.8 % | 19.6 % | 7.8 % | 0.08 % |

A power stage (915 cells of 0.8 mm: VIN and SW pours and a sense trace over a
PGND plane) against the same mesh solved with the charge an unknown of the AC
equations. Loop: the impedance from SW to PGND at the switch, shorted at the
other end. Sense: what a volt on SW leaves on the sense trace over 1 kohm.

| Gap (mm) | MHz | Loop, reference pads | Loop, DC weights | Loop, impedance weights | Sense, reference pads | Sense, DC weights | Sense, impedance weights |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 30 | 0.01 % | 0.06 % | 0.00 % | 23.51 % | 4.98 % | 0.25 % |
| 0.2 | 100 | 0.18 % | 0.70 % | 0.00 % | 185.10 % | 38.13 % | 2.12 % |
| 0.2 | 200 | 1.71 % | 2.94 % | 0.02 % | 111.69 % | 20.93 % | 1.42 % |
| 0.2 | 300 | 10.38 % | 7.29 % | 0.10 % | 104.05 % | 15.47 % | 1.62 % |
| 1.51 | 30 | 0.02 % | 0.01 % | 0.00 % | 0.15 % | 0.03 % | 0.00 % |
| 1.51 | 100 | 0.22 % | 0.07 % | 0.00 % | 1.79 % | 0.27 % | 0.07 % |
| 1.51 | 200 | 0.93 % | 0.28 % | 0.00 % | 7.96 % | 1.03 % | 0.36 % |
| 1.51 | 300 | 2.29 % | 0.63 % | 0.01 % | 20.92 % | 2.45 % | 1.01 % |

- **Reference pads** are right while the copper's own drop does not matter. In
  a loop closed at its far end they are worse than no capacitance at all when
  hung at the near end, and at 0.2 mm the coupling into a neighbouring trace
  is wrong by more than its own size at 100 MHz.
- **DC weights** (measured, not adopted; in the experiment script only) need
  no impedance solve, but a direct current spreads over a plane where the
  return at frequency stays under the trace: at 0.2 mm the loop is worse than
  on the reference pads up to 200 MHz.
- **Impedance weights** are what `impedance=` uses.

On the four-layer boost stage the division takes 35 distributions and
561 branches: 0.52 s on the mesh's cells, 2.57 s extrapolated, 12.0 % of one
frequency of the impedance. The 10 % are not met; without the barrels' walls
it is 2.10 s and 9.8 %. It is paid once, whatever the number of frequencies.

What stays: the board has to be short against the wavelength. An intermediate
pad on a long conductor, made a port, shortens the sections.

Not modelled: solder mask, graded grids (refused), CUDA. A cell partly covered
by copper (`copper_faces_by_layer`) counts as covered.

### Around vias, against a 3D FEM (`SHEET_VIA_CAPACITANCE_FEM3D_RESULTS.json`)

**Decision:** the charge on the walls is adopted. Without it every branch of a
signal net through a via was outside the 5 % set for the capacitance; with it
all are within 2.3 %. So is the laminate layer by layer: with the mean
permittivity of 4.8 outside and 4.2 inside, a supply between an outer foil and
the plane next to it was 9 to 10 % too low, with the layers it is within 0.7 %.

A barrel holds its charge between the foils and in the holes it passes
through. `sheet_barrel_charge` cuts it into cylinders, each evenly charged and
no longer than its diameter:

- **Couplings.** A closed form along the axis and a mean around it, for every
  image of the slab.
- **Far away** a cylinder goes onto the two charge sheets next to it with its
  charge, its centre and its spread kept, and through the sheets' own
  convolution.
- **Near it**, within three times that spread, a sparse matrix replaces the
  coupling by the closed form. Vias that stand alike in their cells share it.
- **Which barrels.** `barrel` of a vertical connection, or `resistance_barrel`
  on several cells under one name, taken as one barrel. A connection that
  states neither only joins its foils
  (`metrics["vertical_segments_without_barrel"]`). A barrel ends at the last
  foil it is said to join.
- **Holes finer than the cells.** `metrics["barrels_through_other_copper"]`
  counts the barrels whose cell belongs to other copper in a foil they pass:
  the grid has no hole there, and their capacitance is too high.

Four 6 x 6 mm pieces of board, 1.6 mm thick (two layers: 1.55 mm; 0.3 mm barrels, 0.6 mm pads, 1 mm anti-pads,
permittivity 4.3) against an electrostatic FEM (NGSolve, second order,
refined to 0.6 to 1.1 million unknowns, the last step to the limit at most 0.7 %), with the barrels and
without them; the sheet at 0.025 mm cells, extrapolated, in pF:

| Piece | Branch | FEM | On the barrels | Sheet | Error | Error without the walls |
|---|---|---:|---:|---:|---:|---:|
| pads on the outer layers, barrel through two planes | S – GND | 0.313 | 48 % | 0.311 | -0.7 % | -48.3 % |
| 3 mm of trace on each side, barrel through two planes | S – GND | 0.870 | 17 % | 0.863 | -0.8 % | -17.3 % |
| two vias 1 mm apart in a ground pour, two layers | SW – SENSE | 0.0261 | 71 % | 0.0264 | +1.0 % | -69.4 % |
| two vias 1 mm apart in a ground pour, two layers | SW – GND | 0.396 | 19 % | 0.387 | -2.3 % | -20.9 % |
| 6 x 6 mm supply on two layers, 3 x 2 array | VIN – GND | 14.91 | 2 % | 14.85 | -0.4 % | -2.1 % |

Three pieces in the laminate of the LM5145EVM (4.8 / 4.2 / 4.8, 0.152 / 1.107
/ 0.152 mm, 71 um foils): the pads and the supply again, and a power stage of
12 x 12 mm on four layers with VIN, SW and GND (VIN through 3 x 3 vias, SW
through 2, GND through 5). The FEM was refined to 0.7 to 2.1 million unknowns,
the last step to the limit at most 0.8 %. The sheet's cells are 0.025 mm,
0.05 mm for the power stage:

| Piece | Branch | FEM (pF) | Sheet, layers | Error | Sheet, mean permittivity | Error |
|---|---|---:|---:|---:|---:|---:|
| pads on the outer layers, barrel through two planes | S – GND | 0.312 | 0.306 | -1.7 % | 0.302 | -3.3 % |
| 6 x 6 mm supply | VIN – GND | 20.72 | 20.58 | -0.7 % | 18.82 | -9.1 % |
| 12 x 12 mm power stage | VIN – GND | 49.86 | 49.68 | -0.4 % | 45.38 | -9.0 % |
| 12 x 12 mm power stage | SW – GND | 16.86 | 16.80 | -0.3 % | 15.20 | -9.8 % |
| 12 x 12 mm power stage | VIN – SW | 0.112 | 0.110 | -1.8 % | 0.110 | -2.3 % |

The same at coarser cells, error of the extrapolated branch:

| Piece, branch | 0.2 mm | 0.1 mm | 0.05 mm | 0.025 mm |
|---|---:|---:|---:|---:|
| pads, S – GND | -4.0 % | +4.5 % | +0.0 % | -0.7 % |
| traces, S – GND | +12.1 % | +13.0 % | -0.6 % | -0.8 % |
| two vias, SW – SENSE | -3.7 % | +10.9 % | +3.1 % | +1.0 % |
| two vias, SW – GND | +5.1 % | +14.6 % | -2.1 % | -2.3 % |
| supply, VIN – GND | +1.9 % | -0.2 % | -0.3 % | -0.4 % |
| pads in three layers, S – GND | -6.0 % | +4.7 % | -0.9 % | -1.7 % |
| supply in three layers, VIN – GND | +1.9 % | -0.5 % | -0.5 % | -0.7 % |
| power stage, VIN – GND | +1.2 % | -0.3 % | -0.4 % | |
| power stage, SW – GND | +0.3 % | -0.4 % | -0.3 % | |
| power stage, VIN – SW | -2.3 % | -1.8 % | -1.8 % | |

- **The walls themselves are right** to 1 % on the signal vias at 0.025 mm,
  and to 7 % at 0.1 mm.
- **At 0.1 and 0.2 mm the raster decides**: a 0.3 mm trace and a 0.6 mm pad do
  not fall on whole cells, and the foils alone are up to 35 % off either way.
  Power copper does not have the problem: 0.2 mm cells are within 1.9 % on
  every branch to GND of the supplies and the power stage.
- **What is left out**: the charge is taken as even around a barrel, so two
  barrels close to each other do not pull theirs together. At 1 mm between
  0.3 mm barrels it does not show.

The impedance did not change: the five via cases of "Vias against a 3D FEM"
give R within -1.14 to +0.34 % of the same reference at DC, 214 kHz and 1 MHz.

### The solve

All distributions go through conjugate gradients as one block. The candidate
measured first, conjugate gradients of its own for every distribution, eight
side by side (measured, not adopted; tag `work/sheet-capacitance-rebased`),
takes more than one frequency of the impedance for the division. The same
35 distributions over the foils alone, extrapolated, both with the tolerance at 1e-5 (the
candidate's is the residual's), against the block at 1e-11 (`solver` in the
results):

| | Each alone | Block |
|---|---:|---:|
| Time (s) | 28.2 | 2.06 |
| Iterations, both grids | 63 | 11 |
| Largest residual | 9.9e-6 | 1.0e-3 |
| Largest error of an entry over `sqrt(C_ii C_jj)` | 5.1e-10 | 1.3e-6 |
| The same of the loss | 3.8e-6 | 3.6e-4 |
| Largest relative error of a branch between conductors | 5.6e-9 | 1.1e-3 |
| Peak memory added (MiB) | 988 | 684 |

**Decision:** the block, 14 times faster in 69 % of the memory.
The impedance solve before it peaks at 1323 MiB and keeps 366 of them for its
solutions, so on this board the division stays below the peak that was there.
The largest relative error is on the weakest branch, 2.7e-5 of the
conductors' own capacitances. The loss is first order in the charges and
loses the most.

- **One block.** Every column steps in the space all of them have searched.
  Directions that depend on the others (two pads at one potential) are
  dropped instead of breaking the block down.
- **Barrel walls.** They follow the cells in the same block. Their rows of the
  preconditioner look at the 64 cells each couples to most.
- **Coarse start.** The finer grid starts from a quarter of each coarser
  charge.
- **When to stop.** Each step gives what it adds to the matrix; the last two
  are continued as a geometric series. The residual says little here: it is
  1.0e-3 when the matrix is within 1.3e-6.
- **Convolution.** The C++ core's operator of the inductance, with the
  potential's kernels for both of its axes; SciPy's transforms where the core
  is not built.
- **Memory.** Memory is measured in a process of its own for each solve; a second
  solve in one process finds the pages of the first and shows less. The block
  is five arrays of a column per distribution, worked on in place. The
  operator takes four columns at a time (all 35 at once cost more memory in
  spectra than the block itself), the preconditioner is kept and applied in
  single precision, and the loss is applied after the iteration's own arrays
  are gone.
- **Measured, not adopted.** Solving the finer grid for the conductors only
  and carrying its edge charges over to the pads by their weights leaves the
  matrix between pads further off than the mesh's cells alone. The coarser
  solve's directions as a second level of the preconditioner save no
  iteration: what is missing on the finer grid sits at the edges.

### A real board: LM5145EVM-HD-20A (`SHEET_CAPACITANCE_EVM_RESULTS.json`)

TI's four-layer layout, read from its KiCad copy by
`experiments/sheet_capacitance_evm.py`: 34 x 21 mm around the two FETs, a port
at every pad of Q1, Q2, D1, L2 and the seven input capacitors (18 ports), the
laminate layer by layer (4.8 / 4.2 / 4.8, mean 4.33). **No instrument was used.** The ringing
frequency of the SW node with the high side on is computed with Q2 as
485 pF and D1 as 39 pF at 48 V (D1's is its SPICE model's assumption); the
package and capacitor-body inductances are guesses, hence three rows.

SW to PGND is 32.2 pF on 0.25 mm cells and 33.7 pF on 0.5 mm, VIN to PGND
84.1 and 82.5 pF, the walls of 441 and 438 via barrels included. Against the same copper on 1 mm cells
with the charge an unknown of the AC equations (dense, 2575 cells, 4909 branches):

| Package / body inductance (nH) | No capacitance (MHz) | Charge solved for | Divided between pads | Reference pads |
|---|---:|---:|---:|---:|
| 0.0 / 0.0 | 225.2 | -1.07 % | -1.04 % | -5.87 % |
| 0.3 / 0.3 | 173.1 | -1.01 % | -1.00 % | -3.46 % |
| 0.6 / 0.5 | 147.4 | -0.97 % | -0.96 % | -2.54 % |

The ringing frequency with the division is within 0.04 % of the direct solve,
on the reference pads within 4.8 %, and leaving the
capacitance out costs 1.1 %: on this loop the reference pads are worse than nothing.
On the finer cells, beside a 20 % change of Q2's output capacitance:

| Cell (mm) | Package / body (nH) | No capacitance (MHz) | Divided | Divided, mean permittivity | Reference pads | Output capacitance x 0.8 | x 1.2 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.0 / 0.0 | 226.4 | -1.23 % | -1.15 % | -7.70 % | +11.1 % | -8.3 % |
| 0.5 | 0.3 / 0.3 | 174.1 | -1.16 % | -1.08 % | -4.34 % | +11.2 % | -8.4 % |
| 0.5 | 0.6 / 0.5 | 148.1 | -1.11 % | -1.02 % | -3.09 % | +11.3 % | -8.4 % |
| 0.25 | 0.0 / 0.0 | 217.5 | -1.11 % | -1.03 % | -7.02 % | +11.0 % | -8.2 % |
| 0.25 | 0.3 / 0.3 | 170.3 | -1.07 % | -0.99 % | -4.13 % | +11.2 % | -8.4 % |
| 0.25 | 0.6 / 0.5 | 145.8 | -1.04 % | -0.96 % | -2.99 % | +11.3 % | -8.4 % |

The board's capacitance moves the ringing by 1.0 to 1.2 %; 20 % of the output
capacitance moves it by 8 to 11 %. A measured ringing frequency of this
board cannot confirm the capacitance: the parts are not known well enough.
TI's user guide (SNVU545A, figures 6 and 7) shows the node at 2 us per
division, where the frequency cannot be read, so nothing was compared with a
measurement. The damping of the ringing is not reported either: these runs
take one filament through the foil, too few for the resistance at 200 MHz.

The 18 ports on 0.25 mm cells (39629 cells, 111024 branches) take 110 to 136 iterations at 100 to
400 MHz.
The capacitance divided between the 18 ports and their references takes 3.75 s on these cells (210 branches; 3.55 s with the mean permittivity),
and one frequency of the impedance 49 to 60 s.

## What is not done

- The barrel's partial self inductance is taken as a given scalar. Nothing
  computes it from the hole.
- A barrel's own partial inductance is still whatever the caller states as a
  scalar; nothing derives it from the hole. It does now take part in the
  vertical operator, but as a column of the in-plane cell's cross-section rather
  than as a plated annulus, so it is understated in the same way its resistance
  once was.
- Skin effect within a barrel: since 0.13.0 a barrel's resistance follows its
  skin depth at the solve frequency (`resistance_barrel`, the section's
  Rac/Rdc); it was compared with a 3D FEM only up to 1 MHz, where the ratio is
  about 1 (see "Vias against a 3D FEM").
- In-plane current crowding at a conductor's edge: since 0.14.0 the uniform
  grid's edge strands resolve it below a cell (see "Edges: strands and face
  coverage"); a graded grid (pFFT operator) still has no strands, so there
  the crowding inside one cell is not resolved.
- The end-to-end solve has not been shown to reach its own ceiling. The
  excitation used so far fixes the end-face current density to the DC profile,
  which is a Neumann condition the bar then has to relax out of over an entry
  length of roughly the largest transverse dimension over pi -- about 1.1mm
  here, against measurement windows only 0.6 to 2.4mm from the ends. An
  equipotential end face, or the field solve's own profile injected with its
  phase, would settle it. `Terminal.current_a` now accepts complex current, but
  the equipotential terminal model is still absent.
- Resistance was read from the mean node potential over a column, which has no
  unique meaning where the cross section is not an equipotential. The
  observable to use is the Joule loss, `sum R_b |I_b|^2 / |I|^2`, which is what
  the field solve computes. Not `Re(I^H Z I)` over a sub-region: cutting a dense
  mutual inductance in half lets reactive power exchange across the cut appear
  in the real part.

## What the tolerance bounds (0.14.1)

The right-hand side of the saddle-point system is the injected current on
the KCL rows, in amperes; the KVL rows' residual is in volts.  Until 0.14.1
the tolerance was on `|b - A x| / |b|` as it stands, and a current error
that keeps KCL -- a loop current, which is what the near preconditioner
leaves -- showed in it only as `Z di`, about 1e-3 ohm of it on a 0.1 mm grid
at 1 MHz.  On the graded test strip (474 branches, 1 MHz) the CPU near solve
stopped at a residual of 3.6e-11 with its currents 5.1e-10 of their peak off
(the loop part of the error 3.1e-10, its KCL part 2e-12), and a CUDA solve
with cuDSS's factors stopped after one cycle at 2.5e-10 with its currents
1.7e-8 to 3.4e-8 off (a GB200; the cuDSS factors solve the matrix
regularized by 1e-8, and one cycle reached the tolerance).  Block and
diagonal leave a KCL error, which the residual sees: their currents were
0.3 to 1 times the residual off.

Both paths now divide the KVL rows by an impedance scale,
`|R + j omega L|` with the median branch resistance and the median own
partial inductance of the grid's branches, so the residual is a ratio of
currents and `tolerance` bounds the currents' relative error (to their
injected current).  The CPU gives SciPy's GMRES the weighted system `W A`,
`W b` with `M^-1 W^-1` as its preconditioner: the preconditioned operator is
still `M^-1 A`, so the iterations are the same and only the restart test
changes.  On the strip every preconditioner's current error is now below
its residual (near: 5e-13 at tolerance 1e-9, four iterations where it took
three).  The weighted residual cannot go below about 6e-14 (`Z i` in
double precision), so a tolerance of 1e-14 does not converge.  The figures
measured before 0.14.1 in this document were solved to the unweighted
residual.

## CUDA execution

`sheet_cuda.py` uses the same mesh and closed-form kernels as the CPU solver.
Prepared spectra, batched 2D transforms, sparse incidence products, Krylov
vectors, and preconditioner triangular solves reside in CuPy. There is no
implicit CPU fallback. The near preconditioner is factored by cuDSS on the
device where nvmath-python is installed (`near_factorization="auto"`, the
default; `cudss_quasi_definite` names it): an LDL^T without pivoting of the
near matrix made quasi-definite by `near_regularization` (1e-8 over the
branches' median `|Z_ii|`), recorded as `cudss_quasi_definite_ldlt` (near
matrix formed on the device), `..._host_near` (a stranded mesh, formed on the
host) or `..._lockstepN` (N excitations together). Without nvmath-python, or
with `near_factorization="superlu"`, SciPy SuperLU factors on the host and
CuPy performs each triangular solve on the device, recorded as
`scipy_superlu_factor_cupy_triangular_solve`; the host factorization then
sets the time (EVM-2L hot loop at 0.1 mm on a GB200: 80 to 586 s against 4 to
7.5 s with cuDSS and 61 to 240 s on 36 CPU cores with SuperLU, no MUMPS).
Each restart cycle solves for the correction of the current residual,
`M^-1 A d = M^-1 (b - A x)` from zero, so the error of factors that were not
pivoted does not stay in the answer: restarting from `x` on
`M^-1 A x = M^-1 b` left the residual at 1e-9 to 4e-9 (EVM-2L hot loop,
0.2 mm, 30 MHz, A100, tolerance 1e-11: 8.6e-10 after 30 cycles that way,
1.5e-12 after 10 this way).
`max_iterations` means restart cycles on both paths. The CUDA adapter runs
CuPy's GMRES one restart cycle at a time and checks the weighted saddle-point
residual ("What the tolerance bounds") between cycles: CuPy judges the left-preconditioned
residual, whose norm differs from the weighted one by a problem-dependent
factor, so each cycle's internal target is the tolerance scaled by the
current ratio of the two residuals (halved), and the loop stops when the
weighted residual meets the tolerance or when that target falls below
`100 eps`. Before this the adapter aimed three decades below the tolerance,
ran every solve to its iteration cap and reported `converged=False` with
residuals well inside the tolerance.

An undriven copper island is omitted as both nodes and branches. Omitting only
its KCL columns while retaining its KVL rows allows the dense inductance
operator to induce current in a component with no closure equation. The
returned current of every omitted branch is zero and `undriven_node_count`
records its size.

`keep_terminal_components=True` (`solve_sheet_case`, `solve_sheet_cases`)
keeps every component a terminal touches, a terminal of `0` A included.
Each such component gets its own gauge, its KCL columns and KVL rows, and
closes its own zero current.  The voltages on it are then the ones the
driven copper induces: the open-port voltages a multi-port impedance across
conductors (a commutation loop's go and return) is read from.  Every
excitation that lists the same terminals keeps the same components, so the
excitations of one port matrix solve in one lockstep group.  The default is
off, and an undriven island is omitted as above.  The CUDA path takes the
option too (`solve_sheet_cases_cuda`, since 0.12.0).

Measured (`tests/test_sheet_peec.py::CrossConductorPortTests`): two 5 x 40
cell strips (0.2 mm cells, 35 um copper) on F.Cu and on In1.Cu 0.2 mm below,
at 1 MHz.  The loop assembled from their 2 x 2 port matrix,
`Z11 - Z12 - Z21 + Z22`, against the same loop closed by vias at the far
end:

| | from the port matrix | closed loop |
|---|---:|---:|
| L | 2.168 nH | 2.186 nH |
| R | 11.727 mOhm | 11.729 mOhm |

These figures are from a 60-cell strip, and the test uses 40 cells with a
2 % / 1 % tolerance.  The partial self inductance of each strip is 8.51 nH
and their mutual inductance 7.43 nH, so a matrix per conductor would
overstate this loop eightfold.  The 0.8 % in L is the inductance of the via
wall itself, self and mutual terms included, which the via-closed loop
carries and the port matrix of the open strips does not.  Vertical branches
do couple to one another: the operator built with `vertical_levels` holds a
kernel per pair of via levels (`build_vertical_kernel`), and the AC solve
refuses a mesh whose levels the operator was not built for.  A via without a
barrel is a pitch x pitch column, whose self inductance follows the cell
size; with `barrel_radius_m` it has the barrel's (see "Barrels and the length
of a via").

`solve_port_impedance(mesh, operator, pads, references, frequency_hz=)`
(`sheet_ports.py`) builds that matrix.  Each port pad names the reference pad
of its own conductor.  Port `k` is driven with 1 A into its pad and out of
its reference, every other pad is a 0 A terminal, and
`z[j, k] = V(port j) - V(reference of j)` uses the mean potential over each
pad's cells.  All excitations list the same pads, so they solve in one
lockstep group with `keep_terminal_components`.  A port whose reference lies
on another conductor is refused by the solve's per-component closure.
`electrical.port_network.realize_port_network` turns the result into a
circuit (docs/PORT_NETWORK.md).

A `PortPad` may cover cells on several layers (`other_layers`, the rings of a
plated pin).  Its current is spread evenly over all its cells on the
conductor and its voltage is the mean over the same cells, so the matrix
stays reciprocal; a one-layer pad gives the same bits as before.
`merge_pads(name, pads)` makes one port of several pads, such as the pins of
one part on one net.  The part's current is kept; what is lost is how it
divides between the pins.  Against the same pins as separate ports tied
together outside the copper (`tests/test_sheet_ports.py`, the 5 x 40 strip
above, 1 MHz):

| pins | merged R / L | tied R / L | difference |
|---|---:|---:|---:|
| side by side across the path (1 and 3 cells, one column) | 4.1713 mOhm / 5.0312 nH | 4.1698 mOhm / 5.0297 nH | 0.04 % / 0.03 % |
| 1 mm apart along the path | 3.8884 mOhm / 4.5682 nH | 4.1380 mOhm / 4.2075 nH | -6.0 % / +8.6 % |

Tied pins 1 mm apart along the path short the copper between them, which
then carries a circulating current an even spread cannot represent.  Merging
is meant for a package's leads, not for pins spread along the copper.  The
default keeps every pad its own port.

With `keep_solutions=True` each port's solve is kept, and
`SheetPortImpedance.superpose(port_currents)` returns the `SheetSolution` of
any port currents as the sum of those solves: the copper's current under a
circuit's solution (`BoardNetwork`'s `copper_port_current_a`) without
another field solve.  It agrees with a direct solve of the same terminal
currents within 1e-7 of the largest branch current at the 1e-10 solve
tolerance.  The kept solves cost one node and one branch vector per port.

### What the device's iteration spends (adopted, `SHEET_CUDA_BANDWIDTH_RESULTS.json`)

**Decision:** adopted, 2026-12-27. No case is slower, the restart cycles are
the same, and R, L and Z agree far within the solver tolerance.

The kernel that mixes the layer pairs was once the whole iteration: with a
foil cut into tens of filaments its first form reached about half a GB200's
memory bandwidth, and `020b7d6` rewrote it. With two face sheets a foil it is
2 % of the iteration, and the time went to four other places:

- **The host.** `SheetMesh.vertical_levels` walked every via branch in Python
  in each product, 22 ms at 0.1 mm, with the device idle. It is read once.
- **Short rows.** cuSPARSE spends on every call what balancing long rows would
  need. The strands' grid maps, the incidence and the face sheets' coupling
  hold a few entries a row and take a kernel of one thread a row
  (`short_row_product`). The strands' precorrection has long rows and keeps
  cuSPARSE.
- **Transform lengths.** Twice the cells can hold large primes (215 x 477 made
  430 x 954). The device takes the next even length of factors 2, 3, 5 and 7
  (`cufft_length`); the host's operator is as it was.
- **The basis of the lockstep solve.** A batched product of a part of it copied
  that part first. One `gemv` pair an excitation reads it where it lies.

EVM-2L hot loop, A100-SXM4-40GB, CuPy 14.0.1, cuDSS; the better of two runs
(filaments: one run):

| Cells | Thickness | Frequency | Iteration before | after | | Whole solve before | after |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.4 mm | faces | 1 MHz | 0.82 s | 0.82 s | 1.0x | 7.9 s | 7.9 s |
| 0.4 mm | faces | 30 MHz | 0.66 s | 0.43 s | 1.5x | 7.4 s | 6.9 s |
| 0.2 mm | faces | 1 MHz | 1.36 s | 0.96 s | 1.4x | 14.9 s | 14.1 s |
| 0.2 mm | faces | 30 MHz | 1.27 s | 0.67 s | 1.9x | 14.4 s | 13.2 s |
| 0.1 mm | faces | 1 MHz | 4.06 s | 1.87 s | 2.2x | 40.9 s | 37.0 s |
| 0.1 mm | faces | 30 MHz | 7.78 s | 3.00 s | 2.6x | 43.8 s | 37.3 s |
| 0.2 mm | filaments | 30 MHz | 11.63 s | 3.25 s | 3.6x | 108.1 s | 97.2 s |

R and L differ by 3e-11 at most. Thirty ports of the four-layer boost stage in
lockstep take 2.46 s instead of 3.09 s at 1 MHz and 3.03 s instead of 4.31 s at
30 MHz, their Z within 2e-13, and the device memory in use peaks at 10.5 GB
instead of 39.9 GB.

What is left at 0.1 mm and 30 MHz (3.7 s with the parts timed): 54 % is
cuDSS's triangular solves, 16 % the transforms, 9 % the Krylov vectors. The rest of the
whole solve is the mesh, the operator's tables and the near matrix, before the
first iteration.

The layer-pair kernel against the device's STREAM triad (1374 GB/s), one
million frequencies: 84 to 95 % up to five layers, 72 to 82 % from 8 to 14,
and 57 to 58 % for 18 and 29 layers with eight vectors.

Not measured: a GB200, neither the rewritten layer-pair kernel nor these changes.

### Routed copper as a port problem (`port_impedance_contract`)

`port-impedance-problem/v1` states routed copper (traces, vias, pads, zones)
the way `current-field-problem/v2` does, and replaces the one excitation by
pads, ports and frequencies, so a caller never builds a `SheetMesh`:

| key | meaning |
|---|---|
| `grid`, `layers`, `copper_by_layer`, `cell_regions`, `vertical_connections` | as in `current-field-problem/v2` (shared parser) |
| `frequencies_hz` | positive, distinct; solved in ascending order (DC is `dc_network`'s) |
| `pads` | `name`, `cells` (`layer`, `x`, `y`), optional `part` and `net` |
| `ports` | `pad` and `reference`, the reference on the port's own conductor |
| `merge_pins` | the pads of one part on one net become one pad `<part>:<net>` (default off) |

`solve_port_impedance_problem(mapping, settings)` builds the mesh and runs
`solve_port_impedance` at every frequency.  It answers
`PortImpedanceResult`: one `SheetPortImpedance` per frequency, which
`BoardNetwork` takes as its copper, and `to_mapping()` /
`from_mapping()` for `port-impedance-result/v1` (`z_ohm` as `real` and `imag`
rows; JSON round-trips the bits).  Settings are the current-field contract's
keys and defaults (`relative_tolerance` 1e-9, the currents' relative error
as in "What the tolerance bounds", `maximum_iterations` 200,
`restart` 120, `preconditioner`, `near_tiles`, `maximum_filaments`,
`cells_per_skin_depth`, `operator`, `pfft_*`), plus `warm_start` (on) and
`execution_backend` (`cpu`, or `cuda` with `device_id`; no fallback).

- A pad on several layers is a `PortPad` over those layers: its current is
  spread evenly over all its cells.  A current-field terminal instead divides
  its current equally between its layers.
- Every pad listed is a terminal, port or not.  A conductor a pad touches is
  solved with no net current, so its eddy current enters the matrix; copper
  no pad touches is left out, as an undriven island is.
- The thickness is cut into filaments per frequency.  Frequencies that cut
  alike share one mesh and one inductance operator (`metrics["meshes_built"]`,
  and per frequency `mesh_reused`, `build_seconds`, `solve_seconds`).
- `warm_start` (default on): a frequency whose mesh an earlier frequency
  solved starts each port's GMRES from that port's solve at the solved
  frequency nearest in log f (`started_from_hz` in its record).  The start is
  the least-residual mix of that solve's real and imaginary branch currents
  and node potentials (`solve_sheet_cases(initial=...)`,
  `solve_port_impedance(initial=...)`).  The matrix agrees with a cold solve
  to the tolerance; its bits depend on which frequencies were solved before.
- `execution_backend="cuda"` solves the ports on the device one after
  another (`solve_sheet_cases_cuda`): the operator moves once, the near
  preconditioner is factored once per frequency, the undriven conductors are
  kept (`keep_terminal_components`) and the warm start is the CPU's.  It
  agrees with the CPU and is not faster: on a T4 the device triangular solves
  of the near LU dominate (`SHEET_CUDA_RESULTS.md`).
- `keep_solutions=True` keeps each port's solve and its mesh
  (`PortImpedanceResult.meshes`, in the order of the matrices;
  `meshes_by_frequency` keys them by frequency, as `network_emission` takes
  them) for `SheetPortImpedance.superpose`.
- `settings["frequency_refinement"]` (`relative_tolerance` 0.01,
  `maximum_solves` 24, `minimum_ratio` 1.05) solves the stated frequencies
  and then the midpoints `electrical.port_network.refine_frequencies` needs
  for R and L to interpolate within the tolerance between them.  The result
  holds every solved frequency, `result.refinement` (the tolerance, whether
  it converged, the frequencies asked for and every check) and
  `result.sweep()` for `BoardNetwork` (docs/PORT_NETWORK.md).

Acceptance (`tests/test_port_impedance_contract.py`): on the two 5 x 40 cell
strips, at 1 and 10 MHz, with vertical connections and a pad over two
layers, and with merged pins, the contract's matrix is bit-identical to
`solve_port_impedance` on the same copper built as a `SheetMesh` by hand.

### A placement candidate's size (measured, `PORT_IMPEDANCE_SCALE_RESULTS.json`)

Kicad_PowerOpt evaluates the top placements of each generation and needs a
candidate's copper as ports in minutes: about 24,000 cells at 0.25 mm, 20
to 40 ports, 3 to 5 frequencies, at most 5 minutes on 8 threads.
`experiments/port_impedance_scale_benchmark.py` states a synthetic
four-layer boost stage as `port-impedance-problem/v1`: 28,195 cells
(F.Cu 10,159, In1.Cu 11,376, In2.Cu 2,520, B.Cu 4,140), 34 pads, 30 ports,
196 barrel vias, layers 0.2, 1.2 and 0.2 mm apart, one filament per layer,
solved at 1, 10, 30 and 100 MHz (83,440 saddle-point unknowns).  AMD Ryzen 7
9700X, thread budget 8, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.1,
`OPENBLAS_NUM_THREADS=1`; each variant in its own process, stopped after
900 s; Z compared with near, cold, 1e-9 (largest entry difference over the
largest entry, per frequency, the worst shown):

| Variant | Total (s) | Per frequency (s) | GMRES iterations (worst port) | Peak RSS (MB) | Z vs reference | R vs reference |
|---|---:|---|---|---:|---:|---:|
| auto (block at this size then), cold, 1e-9 | stopped after 900 s | — | — | — | — | — |
| near, cold, 1e-9 (reference) | 541.4 | 19.8 / 45.1 / 100.1 / 376.3 | 52 / 110 / 259 / 950 | 3,958 | 0 | 0 |
| near, warm, 1e-9 | 341.2 | 19.9 / 41.8 / 72.6 / 206.9 | 52 / 102 / 191 / 540 | 4,094 | 2.5e-10 | 2.5e-07 |
| near, cold, 1e-6 | 346.9 | 14.2 / 29.1 / 66.6 / 237.0 | 37 / 76 / 187 / 654 | 4,056 | 2.4e-07 | 2.7e-04 |
| near, warm, 1e-6 | 170.7 | 14.1 / 26.4 / 41.1 / 89.0 | 37 / 67 / 101 / 271 | 4,068 | 3.0e-08 | 4.1e-05 |

GMRES iterations grow with frequency on these four close layers (the same-
layer near field leaves the coupling across layers to the iterations, and it
weighs more as the inductance outgrows the resistance); 100 MHz dominates.
Starting each frequency from the one below halves the solve at either
tolerance, and at 1e-6 it is also closer to the reference than the cold
solve, because the start already is.

**Decision:** warm starts adopted and on by default in the contract
(`decision.warm_start_adopted`).  At 1e-6 the candidate meets the 5-minute
target (171 s); at the contract's default 1e-9 it does not (341 s).  A
caller that needs Z to a few parts in 1e8 (R to 4e-5 of the largest R) can
set `relative_tolerance` to 1e-6; the default stays 1e-9.  The `auto` row
predates the threshold change above; `auto` now takes near at this size.

Measured device acceptance and CPU comparisons are in
`docs/SHEET_CUDA_RESULTS.md`.

## Multithreaded CPU acceleration: oneMKL PARDISO and parallel GMRES (`SHEET_ONEMKL_PARDISO_RESULTS.json`)

On CPU solves with `near` preconditioning, two serial bottlenecks dominated
large meshes: MUMPS running on one thread by default (`near_factor_threads=1`)
and SciPy's restarted GMRES running Arnoldi orthogonalisation on one thread
under `OPENBLAS_NUM_THREADS=1`.

Three changes were adopted together on `feature/sheet-onemkl-gmres`:

1. **Intel oneMKL PARDISO near preconditioner (`near_factorization="mkl_pardiso"`)**:
   - Loaded dynamically from `libmkl_rt` (`MKLROOT` or library path) via
     `electrical.sheet_peec.mkl_pardiso`.
   - `near_factorization="auto"` selects `mkl_pardiso` when `libmkl_rt` is
     available, falling back to `mumps_quasi_definite` then `superlu`.
   - OpenMP threading layer is matched automatically to the loaded C++ core:
     `INTEL` when `libiomp5` (oneAPI `icpx`) or LLVM/AOCC `libomp` is loaded
     (both share the `__kmpc_*` ABI and thread pool), and `GNU` when only
     GCC's `libgomp` is loaded.  Mixing incompatible runtimes causes severe
     oversubscription (6x–79x slowdown measured on Flow2).
   - `near_factor_threads=None` defaults to `min(thread_budget(), 32)` for
     `mkl_pardiso` (where triangular solve saturates without cross-NUMA
     degradation; `mumps_quasi_definite` stays at `1`).  Small systems
     (`< 2048` unknowns) run on one thread for bit reproducibility across
     budgets, and disconnected small graphs fall back to minimum-degree
     ordering when METIS returns `error=-2`.  Multi-RHS lockstep calls loop
     `nrhs=1` per column so every column uses PARDISO's parallel solve and
     stays bit-identical to single-case solves.
   - If static pivoting leaves `check_residual > 1e-3`, one automatic
     refinement step is applied before accepting or rejecting the factor.
2. **Parallel GMRES Arnoldi orthogonalisation (`electrical._pcbcore.linalg`)**:
   - `arnoldi_orthogonalize` implements fixed-block (`kBlock = 4096`) OpenMP
     DGKS selective-reorthogonalisation CGS2 (`combine_basis` for the final
     update), keeping bit-identical results across every thread count.
3. **Single-case real/imaginary FFT batching**:
   - Complex `impedance()` batches real and imaginary parts into a single
     `operator.apply_many` call, doubling FFT thread parallelism and halving
     spectral kernel reads.

### Flow2 Type I benchmark (`t1250`, 2x AMD EPYC 9965, oneMKL 2026.1.0, `OPENBLAS_NUM_THREADS=1`)

All `feature` rows use default auto settings (`near_factorization="auto"`,
automatic OpenMP layer detection, no `OMP_PROC_BIND` tuning).

| Fixture (unknowns, tol) | Variant | Total (s) | Speedup | Precond (s) | FFT (s) | GMRES other (s) | Iters | R / L |
|---|---|---:|---:|---:|---:|---:|---:|---|
| LM5145EVM 0.1 mm hot loop (462k, 30 MHz, `1e-6`) | `main` MUMPS (`t=1`, `b=32`) | 165.415 | 1.00x | 105.616 | 10.547 | 30.714 | 696 | 14.1515 mΩ / 3.9549 nH |
| | oneMKL only (AOCC, `t=32`) | 69.518 | 2.38x | 14.335 | 7.368 | 35.046 | 696 | 14.1515 mΩ / 3.9549 nH |
| | **oneMKL + parGMRES + FFT batch (AOCC, `t=32`)** | **45.182** | **3.66x** | **15.508** | **4.264** | **12.858** | **696** | 14.1515 mΩ / 3.9549 nH |
| | **oneMKL + parGMRES + FFT batch (AOCC, `t=48`)** | **44.714** | **3.70x** | **14.990** | **4.350** | **12.920** | **696** | 14.1515 mΩ / 3.9549 nH |
| | oneMKL + parGMRES + FFT batch (`icpx`, `t=32`) | 49.843 | 3.32x | 17.335 | 5.355 | 13.993 | 696 | 14.1515 mΩ / 3.9549 nH |
| LM5145EVM 0.2 mm `auto` 2-face (302k, 30 MHz, `1e-6`) | `main` MUMPS (`t=1`, `b=32`) | 80.658 | 1.00x | 51.787 | 1.886 | 8.394 | 261 | 16.6821 mΩ / 4.3282 nH |
| | oneMKL only (AOCC, `t=32`) | 26.446 | 3.05x | 8.689 | 1.260 | 8.382 | 237 | 16.6821 mΩ / 4.3282 nH |
| | **oneMKL + parGMRES + FFT batch (AOCC, `t=16`)** | **22.924** | **3.52x** | **8.471** | **1.591** | **4.085** | **235** | 16.6821 mΩ / 4.3282 nH |
| | **oneMKL + parGMRES + FFT batch (AOCC, `t=32`)** | **22.975** | **3.51x** | **9.244** | **1.243** | **4.288** | **239** | 16.6821 mΩ / 4.3282 nH |
| | oneMKL + parGMRES + FFT batch (`icpx`, `t=32`) | 24.931 | 3.24x | 10.906 | 1.404 | 4.527 | 262 | 16.6821 mΩ / 4.3282 nH |
| 0.1 mm 2-layer plane (599k, 800 kHz, `1e-9`) | `main` MUMPS (`t=1`, `b=32`) | 23.155 | 1.00x | 12.329 | 1.003 | 2.482 | 62 | — |
| | **oneMKL + parGMRES + FFT batch (AOCC, `t=32`)** | **9.514** | **2.43x** | **4.148** | **1.101** | **2.547** | **107** | — |
| | **oneMKL + parGMRES + FFT batch (AOCC, `t=48`)** | **9.294** | **2.49x** | **3.811** | **1.128** | **2.619** | **108** | — |
| | oneMKL + parGMRES + FFT batch (`icpx`, `t=32`) | 9.451 | 2.45x | 4.129 | 1.028 | 2.466 | 96 | — |

Equal-thread `t=8` comparison on the same Flow2 node (`t1251`, `budget=8`,
parallel GMRES + FFT batching enabled for every row, job `240908.jobm`):

| Fixture | MUMPS `t=8` (`ICNTL(48)=0` default, GCC) | MUMPS `t=8` (`ICNTL(48)=1` L0 tree, GCC) | oneMKL `t=8` (GCC / `gnu`) | oneMKL `t=8` (AOCC / `intel`) |
|---|---:|---:|---:|---:|
| LM5145EVM 0.1 mm (462k) | 170.272 s (`173.53 ms`/solve) | 235.275 s (`266.05 ms`/solve) | **68.983 s** (`40.42 ms`, 2.47x) | **67.168 s** (`38.03 ms`, 2.53x) |
| LM5145EVM 0.2 mm 2-face (302k) | 84.354 s (`215.92 ms`/solve) | 54.799 s (`122.26 ms`/solve) | **30.131 s** (`49.79 ms`, 2.80x) | **29.856 s** (`49.56 ms`, 2.83x) |
| 0.1 mm 2-layer plane (599k) | 23.411 s (`209.05 ms`/solve) | 25.948 s (`275.60 ms`/solve) | **12.478 s** (`51.81 ms`, 1.88x) | **12.426 s** (`55.41 ms`, 1.88x) |

On the local workstation (Ryzen 7 9700X, 8 threads, single-channel ~37.7 GB/s
RAM, parallel GMRES + FFT batching enabled), `t=8` MUMPS vs `t=8` oneMKL gave:
LM5145EVM 0.2 mm 1-sheet `30.929 s` vs `21.564 s` (1.43x), `auto` 2-face
`76.626 s` vs `51.002 s` (1.50x), and 0.2 mm 2-layer plane `3.936 s` vs
`2.779 s` (1.42x).

**Measured, not adopted:** PARDISO `iparm[20]=1` (2x2 Bunch–Kaufman, +30% solve
time, slower E2E), always-on iterative refinement `iparm[7]=1/2/-2` (no
iteration reduction at `tol=1e-6`, slower E2E), diagonal saddle-point
equilibration (inconsistent across pitches), and `MKL_THREADING_LAYER=TBB`
under AOCC (88.49 s vs 69.52 s with `INTEL`).

**Decision:** adopted (`SHEET_ONEMKL_PARDISO_RESULTS.json`).  Verified with
`pytest tests/ -q` both without MKL (638 passed, 31 skipped) and with oneMKL
auto-selected (643 passed, 26 skipped; CUDA tests skipped on CPU-only host).
