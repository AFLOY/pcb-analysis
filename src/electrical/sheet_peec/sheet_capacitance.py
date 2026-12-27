"""Capacitance between the conductors of a layered sheet mesh.

The inductive half of the sheet formulation (:mod:`.sheet_operator`) couples
the currents of the branches; this is the electrostatic half, which couples
the charges of the cells.  With ``q`` the charge of every copper cell and
``v`` its potential,

.. math::

    v = P q \\qquad P_{ij} = \\frac{1}{A_i A_j} \\int_{A_i}\\int_{A_j} G(r, r') \\, dA' \\, dA

is Ruehli's coefficient of potential between two square panels.  Three facts
keep it as cheap as the inductance.

* The dielectric is a stack of flat layers, so ``G`` depends on the in-plane
  offset alone and ``P`` is one two-dimensional convolution per pair of
  charge sheets.
* A dielectric slab in air is a series of images, each a free-space ``1/r`` at
  another height (:meth:`BoardDielectric.images`), so one closed form serves
  every pair.  Layers that differ in permittivity take such a series too
  (:mod:`.layered_dielectric`).
* In a homogeneous medium ``P`` is the partial inductance of the same cells
  over ``mu0 eps pitch^2``: the two operators are held against each other in
  the tests.

The charge sits on the *faces* of the copper, not at its middle: every foil
is two charge sheets, one at each face.  Placed at the mid-plane, 71 um foils
0.2 mm apart lose 15 % of their capacitance.  Via barrels whose radius is known
carry charge on their walls too (:mod:`.sheet_barrel_charge`); the others only
join their foils.

What this gives is the static (Maxwell) capacitance matrix of the conductors,
which are taken as equipotentials: no current flows here.  It holds while the
board is short against the wavelength, and it carries no inductance.  Not
modelled: solder mask over uneven copper.  A foil's side walls carry no charge of their
own either; what a cell misses at an edge is mostly the crowding of the
charge toward it, which the grid resolves to first order in the cell
(``refinement`` and ``extrapolate`` of :func:`capacitance_matrix`).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import scipy.fft
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph

from electrical import backend as _backend
from electrical.threads import thread_budget

from .layered_dielectric import layered_images
from .sheet_inductance import VACUUM_PERMEABILITY
from .sheet_operator import SheetStackup
from .sheet_peec import SheetMesh, _conductor_of_layer
from .sheet_ports import SheetPortImpedance

if TYPE_CHECKING:
    from .sheet_barrel_charge import BarrelCharge, ViaBarrel

SPEED_OF_LIGHT_M_PER_S = 299_792_458.0
VACUUM_PERMITTIVITY = 1.0 / (VACUUM_PERMEABILITY * SPEED_OF_LIGHT_M_PER_S**2)

# Offsets (in cells, height included) up to which two panels take the closed
# form; beyond it 1/r with the panels' second moments, which is within 3e-7
# there.  The closed form's own cancellation grows as the cube of the offset
# and leaves ten digits at this radius.
PANEL_NEAR_RADIUS_CELLS = 20

# Images are summed until the weight of the next is below this.
IMAGE_TOLERANCE = 1e-9

# Right-hand sides solved as one block: what bounds the memory of a matrix over many pads.
_BLOCK_COLUMNS = 64

# Columns the operator takes at a time.  Their spectra and grids are held beside the block: 35 columns on
# 8 x 192 x 256 cells peak at 684 MiB by fours, 764 by eights and 852 by twelves, in 2.10, 2.02 and 1.94 s.
_APPLIED_COLUMNS = 4

# A search direction the others already span to this (squared, of unit directions) is left out of a block.
_DEPENDENT = 1e-13

# Charge cells one thread takes at a time, whatever the budget, so that sums over them do not depend on it.
# Of 1024 to 8192 the fastest over 35 columns (Ryzen 7 9700X, 1 MiB of L2 a core; the others 1 to 10 % slower).
_STRETCH = 2048

# And while it moves charges to and from the grid, a few columns of them.
_MOVED = 8192

# Rows of the spectra multiplied at a time, and by one thread.
_MIX_ROWS = 16

# Step of the derivative with respect to a complex permittivity: only the
# first order in it survives in double precision.
_COMPLEX_STEP = 1e-12


@dataclass(frozen=True)
class DielectricLayer:
    """One flat layer of a laminate."""

    relative_permittivity: float
    loss_tangent: float
    thickness_m: float


@dataclass(frozen=True)
class BoardDielectric:
    """The dielectric around the copper: a slab with air above and below, or a medium without end.

    ``bottom_z_m`` and ``top_z_m`` bound the slab in the stackup's ``z``; with
    both left out the dielectric fills all space.  A slab of several
    ``layers``, from the bottom up, comes from :meth:`of_layers`; its
    ``relative_permittivity`` and ``loss_tangent`` are the layers' in series.
    """

    relative_permittivity: float = 1.0
    loss_tangent: float = 0.0
    bottom_z_m: float | None = None
    top_z_m: float | None = None
    layers: tuple[DielectricLayer, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(self.layers))
        permittivity, loss = float(self.relative_permittivity), float(self.loss_tangent)
        if not math.isfinite(permittivity) or permittivity < 1.0:
            raise ValueError("relative_permittivity must be finite and at least 1")
        if not math.isfinite(loss) or loss < 0.0:
            raise ValueError("loss_tangent must be finite and non-negative")
        object.__setattr__(self, "relative_permittivity", permittivity)
        object.__setattr__(self, "loss_tangent", loss)
        if (self.bottom_z_m is None) != (self.top_z_m is None):
            raise ValueError("a dielectric slab needs both its bottom and its top")
        if self.is_slab:
            bottom, top = float(self.bottom_z_m), float(self.top_z_m)  # type: ignore[arg-type]
            if not (math.isfinite(bottom) and math.isfinite(top)) or top <= bottom:
                raise ValueError("a dielectric slab needs bottom_z_m < top_z_m")
            object.__setattr__(self, "bottom_z_m", bottom)
            object.__setattr__(self, "top_z_m", top)
        if self.layers and not (self.is_slab and math.isclose(
                math.fsum(layer.thickness_m for layer in self.layers), self.top_z_m - self.bottom_z_m, rel_tol=1e-9)):  # type: ignore[operator]
            raise ValueError("the layers do not fill the slab; build it with BoardDielectric.of_layers")

    @property
    def is_slab(self) -> bool:
        return self.bottom_z_m is not None

    @classmethod
    def of_layers(cls, layers: Sequence[DielectricLayer], bottom_z_m: float) -> "BoardDielectric":
        """The slab of these layers, from the bottom up.  Neighbours of one material are one layer, and one layer a plain slab."""
        joined: list[DielectricLayer] = []
        for layer in layers:
            one = cls(layer.relative_permittivity, layer.loss_tangent)      # what a dielectric may be, a layer may
            thickness = float(layer.thickness_m)
            if not (math.isfinite(thickness) and thickness > 0.0):
                raise ValueError("a dielectric layer needs a positive thickness_m")
            if joined and (joined[-1].relative_permittivity, joined[-1].loss_tangent) == (one.relative_permittivity, one.loss_tangent):
                thickness += joined.pop().thickness_m
            joined.append(DielectricLayer(one.relative_permittivity, one.loss_tangent, thickness))
        if not joined:
            raise ValueError("a laminate needs at least one layer")
        series = [layer.thickness_m / layer.relative_permittivity for layer in joined]
        total = math.fsum(layer.thickness_m for layer in joined)
        if len(joined) == 1:
            return cls(joined[0].relative_permittivity, joined[0].loss_tangent, bottom_z_m, bottom_z_m + total)
        loss = math.fsum(part * layer.loss_tangent for part, layer in zip(series, joined)) / math.fsum(series)
        return cls(total / math.fsum(series), loss, bottom_z_m, bottom_z_m + total, tuple(joined))

    @property
    def faces_z_m(self) -> tuple[float, ...]:
        """Where the permittivity changes, from the bottom up: none in a medium without end."""
        if not self.is_slab:
            return ()
        faces = [float(self.bottom_z_m)]  # type: ignore[arg-type]
        for layer in self.layers[:-1]:
            faces.append(faces[-1] + layer.thickness_m)
        return (*faces, float(self.top_z_m))  # type: ignore[arg-type]

    def lossy_permittivity(self, share: float) -> complex | tuple[complex, ...]:
        """``eps (1 - j share tan)``, of every layer where there are several: what ``image_lines`` and ``images`` take."""
        def of(layer: "BoardDielectric | DielectricLayer") -> complex:
            return layer.relative_permittivity * (1.0 - 1j * share * layer.loss_tangent)

        return tuple(of(layer) for layer in self.layers) if self.layers else of(self)

    @classmethod
    def between_outer_copper(
        cls, stackup: SheetStackup, relative_permittivity: float, loss_tangent: float = 0.0
    ) -> "BoardDielectric":
        """The slab from the lowest foil's upper face to the highest foil's lower face: a plain laminate."""
        faces = foil_faces(stackup)
        if len(faces) < 2:
            raise ValueError("one copper layer does not say how thick the board is; state the slab")
        ordered = sorted(faces, key=lambda foil: foil.bottom_z_m)
        return cls(relative_permittivity, loss_tangent, ordered[0].top_z_m, ordered[-1].bottom_z_m)

    def image_lines(
        self, z_m: float, source_z_m: float, *, permittivity: complex | Sequence[complex] | None = None,
        tolerance: float = IMAGE_TOLERANCE,
    ) -> list[tuple[complex, float, float]]:
        """``(weight, sign, shift)``: seen from ``z``, a charge at ``s`` has images at the heights ``sign s + shift``.

        The images of :meth:`images` as they move with the source, good for
        every ``z`` and ``s`` on the same side of the dielectric's faces as
        these two.
        """
        if self.layers:
            return self._layered(permittivity).lines(float(z_m), float(source_z_m), tolerance)
        eps = complex(self.relative_permittivity if permittivity is None else permittivity)  # type: ignore[arg-type]
        if not self.is_slab:
            return [(1.0 / eps, 1.0, 0.0)]
        bottom, top = float(self.bottom_z_m), float(self.top_z_m)  # type: ignore[arg-type]
        d = top - bottom
        k = (eps - 1.0) / (eps + 1.0)
        touch = 1e-9 * d

        def side(z: float) -> int:
            return -1 if z < bottom - touch else 1 if z > top + touch else 0

        seen, source = side(float(z_m)), side(float(source_z_m))
        # heights over the slab's lower face, whose mirror takes s to -s; a round trip goes 2 d further
        lines: list[tuple[complex, float, float]] = []
        gain, far = 1.0 + 0.0j, 0.0
        if seen == source != 0:
            lines.append((1.0 + 0.0j, 1.0, 0.0))
        while True:
            if seen == source == 0:
                lines += [(gain / eps, 1.0, far), (gain * k / eps, -1.0, -far), (gain * k / eps, -1.0, 2.0 * d + far)]
                lines.append((gain * k * k / eps, 1.0, -far - 2.0 * d))
            elif seen == source:
                near, other = (2.0 * d - far, -far) if seen > 0 else (far, 2.0 * d + far)
                lines += [(-gain * k, -1.0, near), (gain * k, -1.0, other)]
            elif seen == -source:
                lines.append((gain * (1.0 - k) * (1.0 + k), 1.0, -far if seen > 0 else far))
            else:                                           # one of the two inside: the images lie away from the other
                up = seen > source
                lines += [(gain * (1.0 - k), 1.0, -far if up else far)]
                lines += [(gain * (1.0 - k) * k, -1.0, -far if seen > 0 or source > 0 else 2.0 * d + far)]
            gain *= k * k
            far += 2.0 * d
            if abs(gain) < tolerance:
                break
        return [(weight, sign, shift if sign > 0.0 else shift + 2.0 * bottom) for weight, sign, shift in lines]

    def _layered(self, permittivity: complex | Sequence[complex] | None) -> Any:
        eps = self.lossy_permittivity(0.0) if permittivity is None else permittivity
        return layered_images(self.faces_z_m, tuple(complex(value) for value in eps))  # type: ignore[union-attr]

    def images(
        self, z_m: float, source_z_m: float, *, permittivity: complex | Sequence[complex] | None = None,
        tolerance: float = IMAGE_TOLERANCE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(weights, heights)``: ``4 pi eps0 G = sum w / sqrt(rho^2 + h^2)`` between two heights.

        With ``K = (eps - 1) / (eps + 1)`` and ``d`` the slab's thickness, a
        wave ``exp(-k z)`` of the potential is reflected by ``K`` at each face
        from inside, by ``-K`` from outside, and passes with ``1 +- K``.  The
        round trips sum to ``1 / (1 - K^2 exp(-2 k d))``, whose terms are
        images ``2 d`` further away each.  ``permittivity`` replaces the
        dielectric's own (a complex one gives complex weights), one for every
        layer where there are several.
        """
        if self.layers:
            return self._layered(permittivity).between(float(z_m), float(source_z_m))
        eps = complex(self.relative_permittivity if permittivity is None else permittivity)  # type: ignore[arg-type]
        lines = self.image_lines(z_m, source_z_m, permittivity=eps, tolerance=tolerance)
        if not self.is_slab:
            return np.array([weight for weight, _, _ in lines]), np.array([abs(float(z_m) - float(source_z_m))])
        d = float(self.top_z_m) - float(self.bottom_z_m)  # type: ignore[arg-type]
        weights = [weight for weight, _, _ in lines]
        heights = [abs(float(z_m) - (sign * float(source_z_m) + shift)) for _, sign, shift in lines]
        merged: dict[float, complex] = {}
        for weight, height in zip(weights, heights):
            key = round(height / d, 12) * d
            merged[key] = merged.get(key, 0.0) + weight
        order = sorted(merged)
        return np.array([merged[h] for h in order]), np.array(order)


@dataclass(frozen=True)
class FoilFaces:
    """One copper foil of a stackup: the heights of its faces and the mesh layers that carry them."""

    name: str
    bottom_z_m: float
    top_z_m: float
    bottom_layer: int
    top_layer: int


def foil_faces(stackup: SheetStackup) -> tuple[FoilFaces, ...]:
    """The foils of a stackup, whose layers may be skin filaments or face sheets (``<foil>#<k>``)."""
    members: dict[str, list[int]] = {}
    for index, layer in enumerate(stackup.layers):
        members.setdefault(_conductor_of_layer(layer.name), []).append(index)
    foils = []
    for name, indices in members.items():
        low = min(indices, key=lambda i: stackup.layers[i].z_m)
        high = max(indices, key=lambda i: stackup.layers[i].z_m)
        foils.append(FoilFaces(
            name,
            stackup.layers[low].z_m - 0.5 * stackup.layers[low].thickness_m,
            stackup.layers[high].z_m + 0.5 * stackup.layers[high].thickness_m,
            low,
            high,
        ))
    return tuple(foils)


def _panel_primitive(x: np.ndarray, y: np.ndarray, z: float) -> np.ndarray:
    """The fourfold antiderivative of ``1/r`` in ``x`` and ``y`` (twice each), without the terms a
    second difference in either variable cancels."""
    r = np.sqrt(x * x + y * y + z * z)
    yz, xz = np.hypot(y, z), np.hypot(x, z)
    log_x = np.arcsinh(np.divide(x, yz, out=np.zeros_like(r), where=yz > 0.0))
    log_y = np.arcsinh(np.divide(y, xz, out=np.zeros_like(r), where=xz > 0.0))
    angle = np.arctan(np.divide(x * y, z * r, out=np.zeros_like(r), where=z * r > 0.0))
    return (
        0.5 * (y * y - z * z) * x * log_x
        + 0.5 * (x * x - z * z) * y * log_y
        - x * y * z * angle
        - r * (x * x + y * y - 2.0 * z * z) / 6.0
    )


def panel_potential(
    shape: tuple[int, int],
    pitch_m: float,
    heights_m: np.ndarray,
    weights: np.ndarray,
    *,
    near_radius_cells: int = PANEL_NEAR_RADIUS_CELLS,
) -> np.ndarray:
    """``sum w <1/r>`` between two square cells ``r`` rows, ``c`` columns and each height apart, in 1/m.

    ``<.>`` is the mean over both cells (Galerkin).  One quadrant,
    ``shape`` offsets: the coupling is even in both.
    """
    rows, cols = (int(value) for value in shape)
    row, col = np.arange(rows, dtype=np.float64)[:, None], np.arange(cols, dtype=np.float64)[None, :]
    flat = row * row + col * col
    weights = np.asarray(weights)
    total = np.zeros((rows, cols), dtype=weights.dtype)
    near = min(rows, near_radius_cells + 1), min(cols, near_radius_cells + 1)
    for weight, height in zip(weights, np.asarray(heights_m, dtype=np.float64)):
        z = abs(float(height)) / pitch_m
        square = flat + z * z
        with np.errstate(divide="ignore"):
            inverse = 1.0 / np.sqrt(square)
            # the second moments of the two cells: (1/12) (d2/dx2 + d2/dy2) 1/r, and that sum is -d2/dz2 1/r
            table = inverse + (1.0 - 3.0 * z * z / square) * inverse**3 / 12.0 if square[0, 0] > 0.0 else inverse
            if square[0, 0] == 0.0:
                table[square > 0.0] += inverse[square > 0.0] ** 3 / 12.0
        if z <= near_radius_cells:
            r, c = near
            edge_row = np.abs(np.arange(-1, r + 1, dtype=np.float64))[:, None]
            edge_col = np.abs(np.arange(-1, c + 1, dtype=np.float64))[None, :]
            corner = _panel_primitive(np.broadcast_to(edge_col, (r + 2, c + 2)), np.broadcast_to(edge_row, (r + 2, c + 2)), z)
            exact = corner[2:] - 2.0 * corner[1:-1] + corner[:-2]
            exact = exact[:, 2:] - 2.0 * exact[:, 1:-1] + exact[:, :-2]
            inside = square[:r, :c] <= near_radius_cells**2
            table[:r, :c][inside] = exact[inside]
        total += weight * table
    return total / pitch_m


class SheetPotentialOperator:
    """Apply the coefficients of potential of charge sheets on a uniform grid.

    Charges are ``(..., sheet, row, column)`` in coulombs, the potentials the
    same shape in volts.  Like the inductance operator it does not know the
    copper's shape: a cell off the conductor carries zero.

    ``apply_loss`` is the derivative of the potentials with respect to the
    loss tangents, times the dielectric's: what a lossy dielectric adds to
    them in quadrature, to first order.
    """

    def __init__(
        self, shape: tuple[int, int], pitch_m: float, sheet_z_m: Sequence[float], dielectric: BoardDielectric
    ) -> None:
        rows, cols = (int(value) for value in shape)
        if rows < 1 or cols < 1:
            raise ValueError("the mesh shape must be positive")
        if not float(pitch_m) > 0.0:
            raise ValueError("pitch must be positive")
        if not len(sheet_z_m):
            raise ValueError("at least one charge sheet is required")
        self.shape = (rows, cols)
        self.pitch_m = float(pitch_m)
        self.sheet_z_m = tuple(float(z) for z in sheet_z_m)
        self.dielectric = dielectric
        self.padded = tuple(scipy.fft.next_fast_len(max(1, 2 * n - 1), real=True) for n in (rows, cols))
        scale = 1.0 / (4.0 * math.pi * VACUUM_PERMITTIVITY)
        loss = dielectric.loss_tangent
        lossy_eps = dielectric.lossy_permittivity(_COMPLEX_STEP)
        self.tables: dict[tuple[int, int], np.ndarray] = {}
        self._loss_tables: dict[tuple[int, int], np.ndarray] = {}
        kernels: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        kernel_of: dict[tuple[int, int], tuple] = {}
        for a, z_a in enumerate(self.sheet_z_m):
            for b in range(a, len(self.sheet_z_m)):
                weights, heights = dielectric.images(z_a, self.sheet_z_m[b], permittivity=lossy_eps)
                key = (tuple(np.round(weights.real, 15)), tuple(np.round(weights.imag / _COMPLEX_STEP, 12)),
                       tuple(np.round(heights / self.pitch_m, 12)))
                kernels.setdefault(key, (weights, heights))
                kernel_of[(a, b)] = key

        def tabulated(key: tuple) -> tuple[np.ndarray, np.ndarray | None]:
            weights, heights = kernels[key]
            if not loss > 0.0:
                return scale * panel_potential(self.shape, self.pitch_m, heights, weights.real), None
            # the derivative's images decay a little slower than the potential's own; both are cut together
            both = panel_potential(self.shape, self.pitch_m, heights, weights.real + 1j * weights.imag / _COMPLEX_STEP)
            return scale * both.real, scale * both.imag

        with ThreadPoolExecutor(thread_budget()) as pool:
            known = dict(zip(kernels, pool.map(tabulated, kernels)))
        for pair, key in kernel_of.items():
            self.tables[pair], lossy = known[key]
            if lossy is not None:
                self._loss_tables[pair] = lossy
        self._core = _backend.core()
        # The C++ core's spectra when it is built (the loss's on first use), else SciPy's
        self._natives: dict[bool, Any] = {}
        self._spectra: dict[tuple[int, int], np.ndarray] = {}
        self._loss_spectra: dict[tuple[int, int], np.ndarray] = {}
        if self._core is None:
            self._spectra = self._transformed(self.tables)
            self._loss_spectra = self._transformed(self._loss_tables)
        else:
            self._native(lossy=False)

    def __len__(self) -> int:
        return len(self.sheet_z_m)

    def _transformed(self, tables: dict[tuple[int, int], np.ndarray]) -> dict[tuple[int, int], np.ndarray]:
        rows, cols = self.shape
        done: dict[int, np.ndarray] = {}
        out = {}
        for key, table in tables.items():
            if id(table) not in done:
                wrapped = np.zeros(self.padded)
                wrapped[:rows, :cols] = table
                wrapped[self.padded[0] - rows + 1 :, :cols] = table[:0:-1]
                wrapped[:, self.padded[1] - cols + 1 :] = wrapped[:, cols - 1 : 0 : -1]
                # even in both offsets, so its transform is real
                done[id(table)] = scipy.fft.rfft2(wrapped, workers=thread_budget()).real
            out[key] = done[id(table)]
        return out

    def _native(self, *, lossy: bool) -> Any:
        """The inductance's convolution operator with these tables for both of its axes: it takes the charges in pairs."""
        if lossy not in self._natives:
            rows, cols = self.shape
            tables = self._loss_tables if lossy else self.tables
            wrapped = np.zeros((len(tables), 2 * rows, 2 * cols))        # in the pairs' order, the operator's own
            for into, table in zip(wrapped, tables.values()):
                into[:rows, :cols] = table
                into[rows + 1 :, :cols] = table[:0:-1]
                into[:, cols + 1 :] = into[:, cols - 1 : 0 : -1]
            self._natives[lossy] = self._core.sheet.ConvolutionOperator(
                len(self), rows, cols, 0, wrapped, wrapped, np.zeros((0, 2 * rows, 2 * cols)), thread_budget()
            )
        return self._natives[lossy]

    def _release(self, *, lossy: bool) -> None:
        """Give up one of the two kinds of spectra.  Only for an operator nothing else will apply."""
        self._natives.pop(lossy, None)
        if lossy:
            self._loss_spectra = {}
        else:
            self._spectra = {}

    @property
    def kernel_bytes(self) -> int:
        if self._core is not None:
            return sum(int(native.spectrum_bytes) for native in self._natives.values())
        kept = {id(s): s.nbytes for spectra in (self._spectra, self._loss_spectra) for s in spectra.values()}
        return sum(kept.values())

    def _fields(self, charges: np.ndarray, *, lossy: bool) -> list[np.ndarray]:
        """The potentials of every set of ``charges`` (``(set, sheet, row, column)``), an array each."""
        if self._core is None:
            return list(self._convolve(charges, lossy=lossy))
        sets = list(charges)
        if len(sets) % 2:
            sets.append(np.zeros_like(sets[0]))
        pairs = self._native(lossy=lossy).apply_many(sets[0::2], sets[1::2], None, thread_budget())
        return [field for pair in pairs for field in pair[:2]][: len(charges)]

    def _convolve(self, charges: np.ndarray, *, lossy: bool) -> np.ndarray:
        rows, cols = self.shape
        sheets = len(self)
        charges = np.ascontiguousarray(charges, dtype=np.float64)
        if charges.shape[-3:] != (sheets, rows, cols):
            raise ValueError(f"charges must end in shape {(sheets, rows, cols)}, got {charges.shape}")
        if self._core is not None:
            fields = self._fields(charges.reshape(-1, sheets, rows, cols), lossy=lossy)
            return np.stack(fields).reshape(charges.shape) if fields else np.empty_like(charges)
        spectra = self._loss_spectra if lossy else self._spectra
        transformed = scipy.fft.rfft2(charges, s=self.padded, workers=thread_budget())
        mixed = np.zeros_like(transformed)

        def mix(band: slice) -> None:
            for a in range(sheets):
                for b in range(sheets):
                    mixed[..., a, band, :] += spectra[(min(a, b), max(a, b))][band] * transformed[..., b, band, :]

        # bands of rows: every sheet of a band stays in cache while the pairs run over it
        bands = [slice(start, start + _MIX_ROWS) for start in range(0, self.padded[0], _MIX_ROWS)]
        workers = min(thread_budget(), len(bands))
        if workers > 1:
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(mix, bands))
        else:
            for band in bands:
                mix(band)
        return scipy.fft.irfft2(mixed, s=self.padded, workers=thread_budget())[..., :rows, :cols]

    def apply(self, charges: np.ndarray) -> np.ndarray:
        """The potential of every cell, in volts, for these charges."""
        return self._convolve(charges, lossy=False)

    def apply_loss(self, charges: np.ndarray) -> np.ndarray:
        if not self._loss_tables:
            return np.zeros_like(np.asarray(charges, dtype=np.float64))
        return self._convolve(charges, lossy=True)

    def near_factor(self, cells: np.ndarray, radius_cells: int = 1) -> sp.csr_matrix:
        """A sparse ``G`` with ``G^T G`` close to ``P^-1`` over ``cells`` (``(n, 3)`` of sheet, row, column).

        A factorised sparse approximate inverse (Kolotilina and Yeremin
        1993).  The charge of a cell held at a potential among grounded
        neighbours is local, so each row of ``G`` looks at the cell's
        neighbourhood alone -- every sheet, ``radius_cells`` around, and of
        those the cells that come before it by sheet, row and column.  Over
        them ``P = L L^T`` and the row is the last one of ``L^-1``.  ``G^T G``
        is positive definite whatever was left out; the plain inverse over
        the same neighbourhoods, symmetrised, is not once foils stack up.
        """
        rows, cols = self.shape
        sheets = len(self)
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
        count = len(cells)
        radius = int(radius_cells)
        wide = cols + 2 * radius
        place = np.full((sheets, rows + 2 * radius, wide), -1, dtype=np.int32)
        place[cells[:, 0], cells[:, 1] + radius, cells[:, 2] + radius] = np.arange(count)
        place = place.reshape(-1)
        span = range(-radius, radius + 1)
        slots = np.array([(s, dr, dc) for s in range(sheets) for dr in span for dc in span], dtype=np.int64)
        offset = (slots[:, 0] * (rows + 2 * radius) + slots[:, 1] + radius) * wide + slots[:, 2] + radius
        base = cells[:, 1] * wide + cells[:, 2]
        own = np.flatnonzero((slots[:, 1] == 0) & (slots[:, 2] == 0))[cells[:, 0]]       # the cell's slot, by its sheet
        slot = np.arange(len(slots))
        row_gap = np.minimum(np.abs(slots[:, 1][:, None] - slots[:, 1][None, :]), rows - 1)
        col_gap = np.minimum(np.abs(slots[:, 2][:, None] - slots[:, 2][None, :]), cols - 1)
        whole = np.empty((len(slots), len(slots)))
        for i in range(len(slots)):
            for j in range(len(slots)):
                a, b = sorted((int(slots[i, 0]), int(slots[j, 0])))
                whole[i, j] = self.tables[(a, b)][row_gap[i, j], col_gap[i, j]]
        words = -(-len(slots) // 64)

        def look(part: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Which slots of these cells hold one before it (packed to words), how many, and their cells in slot order."""
            neighbour = place[base[part, None] + offset]
            present = (neighbour >= 0) & (slot <= own[part, None])
            packed = np.zeros((len(present), 8 * words), dtype=np.uint8)
            packed[:, : -(-len(slots) // 8)] = np.packbits(present, axis=1)
            return packed.view(np.uint64), present.sum(axis=1), neighbour[present]

        with ThreadPoolExecutor(thread_budget()) as pool:
            seen = list(pool.map(look, _stretches(count)))
        packed, held, neighbours = (np.concatenate(parts) for parts in zip(*seen))
        kind = np.zeros(count, dtype=np.int64)                              # the patterns, numbered
        for word in packed.T:
            distinct, number = np.unique(word, return_inverse=True)
            kind = np.unique(kind * len(distinct) + number.reshape(-1), return_inverse=True)[1].reshape(-1)
        first = np.unique(kind, return_index=True)[1]
        starts = np.zeros(len(first) + 1, dtype=np.int64)
        starts[1:] = np.cumsum(held[first])
        values = np.empty(starts[-1])
        for k, member in enumerate(first):
            present = np.flatnonzero(np.unpackbits(packed[member].view(np.uint8))[: len(slots)])
            last = np.zeros(len(present))                                   # the cell itself is the last of them
            last[-1] = 1.0
            column = np.linalg.solve(whole[np.ix_(present, present)], last)
            values[starts[k] : starts[k + 1]] = column / math.sqrt(column[-1])
        indptr = np.zeros(count + 1, dtype=np.int64)
        indptr[1:] = np.cumsum(held)
        entry = np.arange(indptr[-1]) + np.repeat(starts[kind] - indptr[:-1], held)
        return sp.csr_matrix((values[entry], neighbours, indptr), shape=(count, count))


def _stretches(count: int, length: int = _STRETCH) -> list[slice]:
    return [slice(start, min(start + length, count)) for start in range(0, count, length)]


@dataclass(frozen=True)
class ChargeCells:
    """Where a mesh's charge sits: a cell on each face of every foil, and the node that feeds it."""

    sheet_z_m: tuple[float, ...]
    cells: np.ndarray
    """``(n, 3)`` of charge sheet, row and column."""
    node: np.ndarray
    """The mesh node each charge cell belongs to."""

    @classmethod
    def of_mesh(cls, mesh: SheetMesh, refinement: int = 1) -> "ChargeCells":
        """``refinement`` charge cells along each side of a mesh cell, all fed by its node."""
        node_of = np.full(mesh.occupancy.shape, -1, dtype=np.int64)
        keys = np.asarray(list(mesh.node_index), dtype=np.int64).reshape(-1, 3)
        node_of[keys[:, 0], keys[:, 1], keys[:, 2]] = np.asarray(list(mesh.node_index.values()), dtype=np.int64)
        step_row, step_col = (step.reshape(-1) for step in np.indices((refinement, refinement)))
        heights, cells, nodes = [], [], []
        for foil in foil_faces(mesh.stackup):
            for z, layer in ((foil.bottom_z_m, foil.bottom_layer), (foil.top_z_m, foil.top_layer)):
                row, col = (np.repeat(index, refinement**2) for index in np.nonzero(mesh.occupancy[layer]))
                nodes.append(node_of[layer, row, col])
                copies = len(row) // refinement**2
                row = row * refinement + np.tile(step_row, copies)
                col = col * refinement + np.tile(step_col, copies)
                cells.append(np.stack([np.full(row.size, len(heights)), row, col], axis=1))
                heights.append(z)
        return cls(tuple(heights), np.concatenate(cells), np.concatenate(nodes))


@dataclass(frozen=True)
class SheetCapacitance:
    """The capacitance matrix of a mesh's conductors: ``Q_i = sum_j c_f[i, j] V_j``, potentials against infinity.

    ``loss_f`` is the dielectric's loss in the same form: the current of
    conductor ``i`` is ``sum_j omega (loss_f + 1j c_f)[i, j] V_j``.
    """

    names: tuple[str, ...]
    c_f: np.ndarray
    loss_f: np.ndarray
    iterations: int = 0
    residual: float = 0.0
    node_conductor: np.ndarray | None = field(default=None, repr=False, compare=False)
    """The conductor of every mesh node, by its place in ``names``."""
    charge: np.ndarray | None = field(default=None, repr=False, compare=False)
    """Column ``j``: the charge of every charge cell with conductor ``j`` at 1 V and the others at 0."""

    def named(self, names: Sequence[str]) -> "SheetCapacitance":
        names = tuple(str(name) for name in names)
        if len(names) != len(self.names) or len(set(names)) != len(names):
            raise ValueError(f"{len(self.names)} different names are needed")
        return SheetCapacitance(names, self.c_f, self.loss_f, self.iterations, self.residual, self.node_conductor, self.charge)

    def floating(self, names: Sequence[str]) -> "SheetCapacitance":
        """The matrix of the other conductors with ``names`` left floating, each without net charge."""
        names = list(names)
        unknown = sorted(set(names) - set(self.names))
        if unknown:
            raise ValueError(f"not conductors of this matrix: {unknown}")
        if not names:
            return self
        free = np.array([name in names for name in self.names])
        if free.all():
            raise ValueError("a conductor has to be left")
        # to first order in the loss: the floating potentials are those without it
        lift = np.eye(len(self.names))[:, ~free]
        lift[free] = -np.linalg.solve(self.c_f[np.ix_(free, free)], self.c_f[np.ix_(free, ~free)])
        return self._projected(tuple(name for name in self.names if name not in names), lift)

    def isolated(self) -> "SheetCapacitance":
        """The matrix of a board that carries no net charge: every potential shifts so that the charges sum to zero.

        What is left are the capacitances between the conductors; the rows sum to zero.
        """
        ones = np.ones(len(self.names))
        lift = np.eye(len(self.names)) - np.outer(ones, ones @ self.c_f) / float(ones @ self.c_f @ ones)
        return self._projected(self.names, lift)

    def _projected(self, names: tuple[str, ...], lift: np.ndarray) -> "SheetCapacitance":
        c, loss = lift.T @ self.c_f @ lift, lift.T @ self.loss_f @ lift
        return SheetCapacitance(names, 0.5 * (c + c.T), 0.5 * (loss + loss.T), self.iterations, self.residual)

    def between(self, first: str, second: str) -> float:
        """The capacitance of the branch between two conductors, in farads."""
        if first == second:
            raise ValueError("a branch joins two conductors")
        return -float(self.c_f[self.names.index(first), self.names.index(second)])


def conductor_labels(mesh: SheetMesh) -> tuple[int, np.ndarray]:
    """How many pieces of copper the mesh has, and the piece of every node (numbered in node order)."""
    incidence = mesh.incidence()
    count, labels = csgraph.connected_components((incidence.T @ incidence).tocsr(), directed=False)
    return int(count), labels


def pad_weights(
    mesh: SheetMesh, impedance: SheetPortImpedance, pads: Mapping[str, Sequence[int]]
) -> tuple[tuple[str, ...], np.ndarray]:
    """How the copper's potential follows its pads', from a port solve on ``mesh`` that kept its solutions.

    ``(names, weights)``: a column per port and per reference pad, a row per
    node: the node's potential with that pad at 1 V and the others at 0, the
    copper alone, no charge.  With ``U`` the potentials over the conductor's
    reference pad for 1 A into each port, the ports' columns are ``U Z^-1``
    and the reference's one less their sum over its conductor.  Driving the
    copper with ``j omega W^T P^-1 W`` between its pads is then right to first
    order in the capacitance: the charge the solve left out, taken at the
    potentials it found.

    Only the real part is returned.  Once the inductance outweighs the
    resistance the weights stop depending on the frequency and their
    imaginary part dies out with ``R / omega L``; below that the capacitance
    does not matter much.  ``pads`` gives the nodes of every port and
    reference pad.  On copper without a port the columns hold what the others
    induce on it, over its mean.
    """
    if impedance.solutions is None:
        raise ValueError("the port solutions were not kept; solve with keep_solutions=True")
    count, labels = conductor_labels(mesh)
    ports = impedance.ports
    names = (*ports, *impedance.reference_pads)
    missing = sorted(set(names) - set(pads))
    if missing:
        raise ValueError(f"pads without nodes: {missing}")
    response = np.stack([solution.node_voltage for solution in impedance.solutions], axis=1)
    if len(response) != mesh.node_count:
        raise ValueError("the port solutions are not on this mesh")
    reference_of: dict[int, str] = {}
    for name in impedance.reference_pads:
        on = {int(k) for k in labels[np.asarray(pads[name])]}
        if len(on) != 1 or on & set(reference_of):
            raise ValueError(f"reference pad {name} has to be the only one on one piece of copper")
        reference_of[on.pop()] = name
    for k in range(count):
        on = labels == k
        level = response[np.asarray(pads[reference_of[k]])] if k in reference_of else response[on]
        response[on] -= level.mean(axis=0)
    weights = np.zeros((mesh.node_count, len(names)))
    weights[:, : len(ports)] = np.linalg.solve(impedance.z_ohm.T, response.T).T.real
    of = np.array([labels[int(pads[port][0])] for port in ports])
    for k, name in reference_of.items():
        column = names.index(name)
        # with the reference at 1 V and the conductor's ports at 0: 1 V everywhere, and the ports at -1 V over it
        weights[:, column] = (labels == k) - weights[:, : len(ports)][:, of == k].sum(axis=1)
    return names, weights


def capacitance_matrix(
    mesh: SheetMesh,
    dielectric: BoardDielectric,
    *,
    tolerance: float = 1e-8,
    max_iterations: int = 500,
    keep_charge: bool = False,
    operator: SheetPotentialOperator | None = None,
    refinement: int = 1,
    extrapolate: bool = False,
    potentials: np.ndarray | None = None,
    names: Sequence[str] | None = None,
    barrels: "Sequence[ViaBarrel] | None" = None,
) -> SheetCapacitance:
    """The static capacitance matrix of every piece of copper in ``mesh``.

    Conductor ``j`` is held at 1 V and the others at 0; ``P q = v`` is solved
    by conjugate gradients, all conductors as one block.  The matrix is
    ``Q^T V + V^T Q - Q^T P Q``, whose error is second order in the charges'.
    ``tolerance`` is the matrix's: the solve ends when no entry has more than
    that part of ``sqrt(C_ii C_jj)`` left to move.

    ``potentials`` replaces the conductors by other distributions, a column
    per one over the mesh's nodes (volts, ``names`` for the columns): entry
    ``[i, j]`` is ``v_i^T P^-1 v_j``, the charge distribution ``j`` draws
    weighted with ``i``.  Copper that is not at one potential reduces to its
    pads this way (:func:`pad_weights`).

    ``refinement`` cuts every mesh cell into that many charge cells a side.
    ``extrapolate`` solves at ``refinement`` and at twice it and takes the
    first-order limit of the two (``2 C(h / 2) - C(h)``): the charge crowds
    toward the copper's edges as the inverse root of the distance, which costs
    a uniform grid an error of the order of the cell.  The coarser charges
    start the finer solve.

    ``barrels`` are the via barrels whose walls carry charge
    (:mod:`.sheet_barrel_charge`): by default those the mesh's via branches
    state a radius for, and none with ``()``.  With ``keep_charge`` their
    segments' charges follow the cells'.
    """
    from .sheet_barrel_charge import barrels_of_mesh

    if mesh.pitch_m is None or not mesh.is_uniform:
        raise ValueError("the capacitance needs a uniform grid")
    refinement = int(refinement)
    if refinement < 1:
        raise ValueError("refinement must be at least 1")
    if extrapolate and (operator is not None or keep_charge):
        raise ValueError("an extrapolated matrix has no one operator and no charges of its own")
    count, labels = conductor_labels(mesh)
    if potentials is None:
        potentials = (labels[:, None] == np.arange(count)).astype(np.float64)
        names = tuple(f"conductor{k}" for k in range(count)) if names is None else names
    potentials = np.asarray(potentials, dtype=np.float64)
    if potentials.ndim != 2 or len(potentials) != mesh.node_count or not potentials.shape[1]:
        raise ValueError("potentials must hold a row per node and a column per distribution")
    names = tuple(f"distribution{k}" for k in range(potentials.shape[1])) if names is None else tuple(str(n) for n in names)
    if len(names) != potentials.shape[1] or len(set(names)) != len(names):
        raise ValueError("every distribution needs a name of its own")
    barrels = barrels_of_mesh(mesh) if barrels is None else tuple(barrels)
    options = dict(tolerance=tolerance, max_iterations=max_iterations, node_conductor=labels, barrels=barrels)
    with ThreadPoolExecutor(thread_budget()) as pool:
        result = _solved(mesh, dielectric, refinement, operator, potentials, names, None, pool, **options)
        if extrapolate:
            start = _halved(result.charge, mesh, refinement)
            coarse = replace(result, charge=None)
            del result
            fine = _solved(mesh, dielectric, 2 * refinement, None, potentials, names, start, pool, **options)
            result = SheetCapacitance(
                names, 2.0 * fine.c_f - coarse.c_f, 2.0 * fine.loss_f - coarse.loss_f,
                coarse.iterations + fine.iterations, max(coarse.residual, fine.residual), labels,
            )
    return result if keep_charge else replace(result, charge=None)


def _halved(charge: np.ndarray, mesh: SheetMesh, refinement: int) -> np.ndarray:
    """The charges of cells cut in four, a quarter each, in the order ``ChargeCells.of_mesh`` gives them."""
    places = ChargeCells.of_mesh(mesh, refinement)
    rows, cols = (n * refinement for n in mesh.shape)
    at = np.full((len(places.sheet_z_m), rows, cols), -1, dtype=np.int64)
    at[tuple(places.cells.T)] = np.arange(len(places.cells))
    sheet, row, col = ChargeCells.of_mesh(mesh, 2 * refinement).cells.T
    finer = charge[at[sheet, row // 2, col // 2]]
    finer *= 0.25
    return np.concatenate([finer, charge[len(places.cells) :]])     # the barrels' segments are the same on any grid


def _solved(
    mesh: SheetMesh, dielectric: BoardDielectric, refinement: int, operator: SheetPotentialOperator | None,
    potentials: np.ndarray, names: tuple[str, ...], start: np.ndarray | None, pool: ThreadPoolExecutor,
    *, tolerance: float, max_iterations: int, node_conductor: np.ndarray, barrels: "Sequence[ViaBarrel]",
) -> SheetCapacitance:
    """The matrix on one grid, with its charges, from ``start`` (written over) or from no charge."""
    places = ChargeCells.of_mesh(mesh, refinement)
    shape = (mesh.shape[0] * refinement, mesh.shape[1] * refinement)
    own = operator is None
    if operator is None:
        operator = SheetPotentialOperator(shape, mesh.pitch_m / refinement, places.sheet_z_m, dielectric)
    elif operator.shape != shape or operator.sheet_z_m != places.sheet_z_m or operator.dielectric != dielectric:
        raise ValueError("the potential operator is not of this mesh and dielectric")
    walls = None
    if barrels:
        from .sheet_barrel_charge import BarrelCharge, BarrelSegments

        segments = BarrelSegments.of(mesh, barrels, places.sheet_z_m, dielectric)
        walls = BarrelCharge(operator, places.cells, segments, pool) if len(segments) else None
    cells = _ChargeSolve(operator, places, pool, walls)
    count = potentials.shape[1]
    charge = np.zeros((len(cells.node), count)) if start is None else start
    rest = np.empty_like(charge)
    iterations = 0
    for first in range(0, count, _BLOCK_COLUMNS):
        part = slice(first, first + _BLOCK_COLUMNS)
        steps, left = cells.solve(potentials[:, part], charge[:, part], rest[:, part], start is not None, tolerance, max_iterations)
        iterations = max(iterations, steps)
        if left > tolerance:
            worst = cells.relative(rest[:, part], potentials[:, part])
            raise RuntimeError(f"the capacitance solve stopped at a residual of {worst:.1e} after {steps} iterations")
    c = cells.against(charge, potentials) + cells.gram(charge, rest)
    residual = cells.relative(rest, potentials)
    del rest
    loss = np.zeros_like(c)
    if dielectric.loss_tangent > 0.0:
        cells.factor = cells.transposed = []                     # the iteration's own: the loss takes their place
        if own:
            operator._release(lossy=False)
        for first in range(0, count, _APPLIED_COLUMNS):
            part = slice(first, first + _APPLIED_COLUMNS)
            loss[:, part] = cells.gram(charge, cells.apply(charge[:, part], lossy=True))
    return SheetCapacitance(names, 0.5 * (c + c.T), 0.5 * (loss + loss.T), iterations, residual, node_conductor, charge)


class _ChargeSolve:
    """``P q = v`` over one set of charge cells and, after them, the segments of the ``walls`` of via barrels:
    a column per distribution of the nodes' potentials."""

    def __init__(
        self, operator: SheetPotentialOperator, places: ChargeCells, pool: ThreadPoolExecutor, walls: "BarrelCharge | None" = None
    ) -> None:
        self.operator, self.pool, self.walls = operator, pool, walls
        self.node = places.node if walls is None else np.concatenate([places.node, walls.segments.node])
        sheet, row, col = places.cells.T
        self.flat = (sheet * operator.shape[0] + row) * operator.shape[1] + col
        self.stretches = _stretches(len(self.node))
        self.moved = _stretches(len(self.flat), _MOVED)
        # single precision, for half the memory to read; a factor on all of it changes no step and keeps it off the
        # small end of the range
        factor = operator.near_factor(places.cells)
        largest, data, indices, indptr = np.abs(factor.data).max(), factor.data, factor.indices, factor.indptr
        data = (data / largest).astype(np.float32)
        if walls is not None:                                   # their rows below the cells'
            rows = walls.near_factor()
            data = np.concatenate([data, (rows.data / largest).astype(np.float32)])
            indices, indptr = np.concatenate([indices, rows.indices]), np.concatenate([indptr, indptr[-1] + rows.indptr[1:]])
        factor = sp.csr_matrix((data, indices, indptr), shape=(len(self.node),) * 2)
        self.factor = [factor[part] for part in self.stretches]
        factor = factor.T.tocsr()
        self.transposed = [factor[part] for part in self.stretches]

    def fill(self, out: np.ndarray, make: Any) -> np.ndarray:
        """``out[stretch] = make(k)`` for the ``k``-th of every stretch of the cells, side by side."""
        def one(k: int) -> None:
            out[self.stretches[k]] = make(k)

        list(self.pool.map(one, range(len(self.stretches))))
        return out

    def total(self, make: Any) -> np.ndarray:
        """The sum of ``make(stretch)`` over the stretches, in their order."""
        return sum(self.pool.map(make, self.stretches))

    def gram(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.total(lambda part: a[part].T @ b[part])

    def against(self, a: np.ndarray, potentials: np.ndarray) -> np.ndarray:
        """``a^T v`` with the potentials the nodes hold their cells at."""
        return self.total(lambda part: a[part].T @ potentials[self.node[part]])

    def relative(self, rest: np.ndarray, potentials: np.ndarray) -> float:
        """The largest residual of a column over the norm of its right-hand side."""
        def squares(part: slice) -> np.ndarray:
            held = potentials[self.node[part]]
            return np.stack([np.einsum("ij,ij->j", rest[part], rest[part]), np.einsum("ij,ij->j", held, held)])

        left, whole = np.sqrt(self.total(squares))
        return float(np.divide(left, whole, out=np.zeros_like(whole), where=whole > 0.0).max())

    def apply(self, charge: np.ndarray, out: np.ndarray | None = None, *, lossy: bool = False) -> np.ndarray:
        """The potentials of the cells, a few columns at a time."""
        out = np.empty_like(charge) if out is None else out
        grid = np.zeros((min(charge.shape[1], _APPLIED_COLUMNS), len(self.operator), *self.operator.shape))
        flat = grid.reshape(len(grid), -1)                  # off the copper it stays zero, but for the walls' places
        walls, cells = self.walls, len(self.flat)
        for first in range(0, charge.shape[1], _APPLIED_COLUMNS):
            columns = slice(first, first + _APPLIED_COLUMNS)
            count = charge[:1, columns].shape[1]

            def scatter(part: slice) -> None:
                at, some = self.flat[part], charge[part, columns]
                for j in range(count):
                    flat[j][at] = some[:, j]

            if walls is not None:
                flat[:, walls.touched] = 0.0
            list(self.pool.map(scatter, self.moved))
            if walls is not None:
                flat[:count, walls.touched] += (walls.spread @ charge[cells:, columns]).T
            fields = [field.reshape(-1) for field in self.operator._fields(grid[:count], lossy=lossy)]

            def gather(part: slice) -> None:
                at, some = self.flat[part], out[part, columns]
                for j in range(count):
                    some[:, j] = fields[j][at]

            list(self.pool.map(gather, self.moved))
            if walls is not None:
                out[cells:, columns] = walls.gathered @ np.stack([field[walls.touched] for field in fields], axis=1)
        if walls is not None:
            walls.add(charge, out, lossy=lossy)
        return out

    def precondition(self, residual: np.ndarray, out: np.ndarray) -> np.ndarray:
        # the residual in single precision lies where the result will, until that is written
        single = out.reshape(-1).view(np.float32)[: out.size].reshape(out.shape)
        self.fill(single, lambda k: residual[self.stretches[k]])
        half = self.fill(np.empty(out.shape, dtype=np.float32), lambda k: self.factor[k] @ single)
        return self.fill(out, lambda k: self.transposed[k] @ half)

    def solve(
        self, potentials: np.ndarray, q: np.ndarray, r: np.ndarray, started: bool, tolerance: float, max_iterations: int
    ) -> tuple[int, float]:
        """Block conjugate gradients on ``q`` in place, ``r`` left as ``v - P q``: ``(iterations, what the matrix may still move)``.

        Every column takes its step in the space all of them have searched
        (O'Leary 1980), so the distributions of many pads over the same
        copper need far fewer steps than each alone.  Directions that depend
        on the others are dropped from the block instead of breaking it down
        (Ji and Li 2017).

        A step adds ``S^T H^-1 S`` to ``v^T q``, the matrix sought; what is
        still to come is bounded by continuing the last two steps as a
        geometric series, and the solve ends once no entry has more than
        ``tolerance`` of ``sqrt(C_ii C_jj)`` left.  ``q`` is a start with
        ``started`` and zero without.
        """
        columns, at = q.shape[1], self.stretches
        image, z, directions = (np.empty(q.shape) for _ in range(3))
        level = np.zeros(columns)
        if started:
            self.apply(q, image)
            self.fill(r, lambda k: potentials[self.node[at[k]]] - image[at[k]])
            level = np.diag(self.against(q, potentials) + self.gram(q, r)).copy()
        else:
            self.fill(r, lambda k: potentials[self.node[at[k]]])
        kept, inverse = 0, np.zeros((0, 0))
        moved = left = math.inf
        for iteration in range(1, max_iterations + 1):
            self.precondition(r, z)
            if kept:
                back = inverse @ self.gram(image[:, :kept], z)
                self.fill(z, lambda k: z[at[k]] - directions[at[k], :kept] @ back)
            overlap = self.gram(z, z)
            size = np.sqrt(np.diag(overlap))
            unit = np.divide(1.0, size, out=np.zeros(columns), where=size > 0.0)
            weight, turn = np.linalg.eigh(overlap * np.outer(unit, unit))
            keep = weight > _DEPENDENT * max(float(weight[-1]), 0.0)
            if not keep.any():
                return iteration - 1, 0.0                       # nothing is left to search for
            basis = (unit[:, None] * turn[:, keep]) / np.sqrt(weight[keep])
            kept = basis.shape[1]
            self.fill(z[:, :kept], lambda k: z[at[k]] @ basis)
            directions, z = z, directions
            towards, pulled = directions[:, :kept], image[:, :kept]
            self.apply(towards, pulled)
            energy = self.gram(towards, pulled)
            inverse = np.linalg.inv(0.5 * (energy + energy.T))
            inverse = 0.5 * (inverse + inverse.T)
            slope = self.gram(towards, r)
            step = inverse @ slope
            self.fill(q, lambda k: q[at[k]] + towards[at[k]] @ step)
            self.fill(r, lambda k: r[at[k]] - pulled[at[k]] @ step)
            gain = slope.T @ step
            level += np.diag(gain)
            scale = np.sqrt(np.where(level > 0.0, level, 1.0))
            before, moved = moved, float((np.abs(gain) / np.outer(scale, scale)).max())
            ratio = moved / before
            left = moved * max(1.0, ratio / (1.0 - ratio)) if ratio < 1.0 else math.inf
            if left <= tolerance:
                return iteration, left
        return max_iterations, left


__all__ = [
    "VACUUM_PERMITTIVITY",
    "BoardDielectric",
    "ChargeCells",
    "FoilFaces",
    "SheetCapacitance",
    "SheetPotentialOperator",
    "capacitance_matrix",
    "conductor_labels",
    "foil_faces",
    "pad_weights",
    "panel_potential",
]
