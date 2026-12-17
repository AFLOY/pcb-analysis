"""The PEEC inductance operator of a layered sheet mesh, applied by 2D transforms.

The mesh is one grid of cells per copper layer.  A branch joins two adjacent
cells and carries current along x or along y; the bar it stands for is one
pitch long, one pitch wide, and as thick as the copper.

Three facts make the operator cheap on this mesh.

* Two branches carrying current along different axes have zero mutual partial
  inductance.  The defining integral carries ``dl_i . dl_j``, which vanishes
  for perpendicular bars.  So there is an x operator and a y operator and
  nothing between them, and a via, which carries current along z, couples to
  neither.  Vertical branches do couple to one another, being parallel; that
  operator is not built here.  See :class:`~electrical.sheet_peec.ViaBranch` for
  what its absence costs and where.
* Between two branches of the same axis, the coupling depends only on their
  offset and on the separation of their layers.  In plane that is a
  convolution, so one table per layer pair serves every branch of that pair.
* On a square mesh of square cells the y table is the x table transposed.  It
  is still built rather than inferred, because the spectrum of a real transform
  is not square and the identity holds only in the spatial domain.

The cost of a layer pair is therefore a pair of two-dimensional transforms over
the board, not one three-dimensional transform over the board's height.  For
the two-sided board this replaces a ``324x304x90`` embedding with eight
``348x348`` ones, which is the whole argument for meshing sheets rather than
voxels.  The saving shrinks as layers are added -- pairs grow as the square of
the layer count while the voxel height does not -- so this is a statement about
boards with few layers, which is what these are.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import scipy.fft

from electrical import backend as _backend
from electrical.threads import thread_budget

from .sheet_inductance import (
    NEAR_RADIUS_CELLS,
    CellGeometry,
    build_kernel,
    build_vertical_kernel,
)

# Resistivity of the copper these boards are built from, in ohm-metres.
COPPER_RESISTIVITY_OHM_M = 1.724e-8


@dataclass(frozen=True)
class SheetLayer:
    """One copper layer: where it sits, how thick it is, what it is made of."""

    name: str
    z_m: float
    thickness_m: float
    resistivity_ohm_m: float = COPPER_RESISTIVITY_OHM_M
    face_depth_m: float | None = None
    """Set on a face sheet: the copper behind it (half the foil it is a face of).

    ``thickness_m`` is then only the thin bar the inductance sees at the face;
    the layer conducts as a slab ``face_depth_m`` deep seen from one side."""

    def __post_init__(self) -> None:
        if not str(self.name):
            raise ValueError("a layer needs a name")
        for field in ("thickness_m", "resistivity_ohm_m"):
            value = float(getattr(self, field))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field} must be finite and positive")
            object.__setattr__(self, field, value)
        object.__setattr__(self, "z_m", float(self.z_m))
        if self.face_depth_m is not None:
            depth = float(self.face_depth_m)
            if not np.isfinite(depth) or depth <= 0.0:
                raise ValueError("face_depth_m must be finite and positive")
            object.__setattr__(self, "face_depth_m", depth)

    @property
    def sheet_resistance_ohm(self) -> float:
        """Give the resistance of one square of this layer.

        A branch of a uniform grid is as long as it is wide, so its resistance
        is this regardless of the pitch.
        """
        return self.resistivity_ohm_m / (self.face_depth_m if self.face_depth_m is not None else self.thickness_m)

    def face_ratios(self, frequency_hz: float) -> tuple[complex, complex]:
        """A square's own impedance and its coupling to the square across the foil, at
        ``frequency_hz``, as multiples of its direct-current resistance ``rho / d``.

        ``(1, 0)`` for an ordinary layer, whose current the mesh takes as
        uniform through it.  Two face sheets stand for a foil ``2 d`` thick
        with free space between them, so what each carries is the copper's
        response less the free space's (the differential surface admittance
        of a slab).  Their sum mode, the faces sharing the current, is the
        slab seen from both sides, ``eta coth(gamma d)``; their difference
        mode is set so that the pair lets through the flux of a tangential
        field that the slab does, ``T = tanh(gamma d) / (gamma d)`` of it:
        ``j omega mu d T / (1 - T)``, which is ``3 rho / d`` at low frequency
        and the surface impedance ``eta`` at high.  The own impedance is half
        their sum and the coupling half their difference: ``(2, -1)`` at low
        frequency, the two in parallel the foil."""
        if self.face_depth_m is None or frequency_hz <= 0.0:
            return 1.0 + 0.0j, 0.0j
        gamma_d = np.sqrt(2j * np.pi * frequency_hz * 4.0e-7 * np.pi / self.resistivity_ohm_m) * self.face_depth_m
        square = gamma_d * gamma_d                     # j omega mu sigma d^2: j omega mu d over rho / d
        if abs(gamma_d) < 1e-2:
            share = 1.0 + square / 3.0
            difference = 3.0 + 6.0 * square / 5.0
        else:
            hyperbolic = np.tanh(gamma_d)
            through = hyperbolic / gamma_d
            share = gamma_d / hyperbolic
            difference = square * through / (1.0 - through)
        return complex((share + difference) / 2.0), complex((share - difference) / 2.0)

    def impedance_ratio(self, frequency_hz: float) -> complex:
        """The first of :meth:`face_ratios`."""
        return self.face_ratios(frequency_hz)[0]


@dataclass(frozen=True)
class SheetStackup:
    """The copper layers of a board, front to back."""

    layers: tuple[SheetLayer, ...]

    def __post_init__(self) -> None:
        layers = tuple(self.layers)
        if not layers:
            raise ValueError("a stackup needs at least one copper layer")
        names = [layer.name for layer in layers]
        if len(set(names)) != len(names):
            raise ValueError("layer names must be unique")
        object.__setattr__(self, "layers", layers)

    def __len__(self) -> int:
        return len(self.layers)

    def index(self, name: str) -> int:
        for position, layer in enumerate(self.layers):
            if layer.name == name:
                return position
        raise KeyError(f"no copper layer named {name!r}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(layer.name for layer in self.layers)

    def separation_m(self, first: int, second: int) -> float:
        return self.layers[second].z_m - self.layers[first].z_m


class SheetInductanceOperator:
    """Apply the partial inductance of a layered sheet mesh to branch currents.

    Currents are held as ``(layer, row, column)`` arrays, one for the branches
    along x and one for those along y.  Entry ``[l, r, c]`` of the x array is
    the branch of layer ``l`` running from cell ``(r, c)`` to ``(r, c + 1)``;
    the y array is the same with rows.  A cell outside the conductor simply
    carries zero, so the operator never needs to know the copper's shape and
    one built operator serves every candidate shape on that board.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        pitch_m: float,
        stackup: SheetStackup,
        *,
        vertical_levels: Sequence[tuple[int, int]] = (),
        near_radius_cells: int = NEAR_RADIUS_CELLS,
    ) -> None:
        rows, cols = (int(value) for value in shape)
        if rows < 1 or cols < 1:
            raise ValueError("the mesh shape must be positive")
        if float(pitch_m) <= 0.0:
            raise ValueError("pitch must be positive")
        self.shape = (rows, cols)
        self.pitch_m = float(pitch_m)
        self.stackup = stackup
        # A circular transform of a padded grid gives the linear convolution
        # the physics asks for; without the padding a branch at one edge of the
        # board would couple to one at the other.
        self.padded = (2 * rows, 2 * cols)

        # One prepared spectrum per layer pair per axis.  The two axes are
        # transposes of each other only when the mesh is square as well as the
        # cell, so both are built rather than one inferred from the other: the
        # spectrum of a real transform is not square and cannot be transposed
        # at all.
        self._tables: dict[tuple[str, int, int], np.ndarray] = {}
        for first in range(len(stackup)):
            for second in range(first, len(stackup)):
                # The two layers need not be equally thick.  A conductor thick
                # against the skin depth is carried here as a stack of
                # filaments of graded thickness, so unequal pairs are the
                # normal case for an inlay rather than an exception.
                cell = CellGeometry(
                    length_m=self.pitch_m,
                    width_m=self.pitch_m,
                    thickness_m=stackup.layers[first].thickness_m,
                )
                other = CellGeometry(
                    length_m=self.pitch_m,
                    width_m=self.pitch_m,
                    thickness_m=stackup.layers[second].thickness_m,
                )
                for axis in ("x", "y"):
                    table = build_kernel(
                        self.padded,
                        cell,
                        stackup.separation_m(first, second),
                        other=other,
                        axis=axis,
                        near_radius_cells=near_radius_cells,
                    )
                    self._tables[(axis, first, second)] = table

        # Vertical branches carry current along z.  They couple to no in-plane
        # branch, being perpendicular to both, but they are parallel to one
        # another and so couple among themselves.  A level is one pair of layers
        # joined by vertical branches: every branch joining the same two layers
        # spans the same height, so the coupling of a level pair depends on the
        # in-plane offset alone and is a convolution like the others.
        #
        # The levels are stated rather than inferred.  Which layers a board
        # joins is a property of its vias and of how thick copper was cut into
        # filaments, neither of which the stackup alone says.  A mesh carrying a
        # level the operator was not told about is refused by the solver instead
        # of quietly losing that coupling.
        self.vertical_levels = tuple(
            (int(lower), int(upper)) for lower, upper in vertical_levels
        )
        for lower, upper in self.vertical_levels:
            if not (0 <= lower < len(stackup) and 0 <= upper < len(stackup)):
                raise ValueError(f"vertical level ({lower}, {upper}) names no layer")
            if lower == upper:
                raise ValueError("a vertical level joins two different layers")
        self._vertical_geometry = [
            (
                abs(stackup.separation_m(lower, upper)),
                (stackup.layers[lower].z_m + stackup.layers[upper].z_m) / 2.0,
            )
            for lower, upper in self.vertical_levels
        ]
        self._tables_z: dict[tuple[int, int], np.ndarray] = {}
        for first in range(len(self.vertical_levels)):
            span_a, center_a = self._vertical_geometry[first]
            for second in range(first, len(self.vertical_levels)):
                span_b, center_b = self._vertical_geometry[second]
                table = build_vertical_kernel(
                    self.padded,
                    self.pitch_m,
                    span_a,
                    span_b,
                    center_b - center_a,
                    near_radius_cells=near_radius_cells,
                )
                self._tables_z[(first, second)] = table

        # The C++ core applies the operator when it is built; it keeps the
        # spectra of these tables.  Otherwise NumPy does, from spectra kept here.
        core = _backend.core()
        self._native: Any = None
        self._kernels: dict[tuple[str, int, int], np.ndarray] = {}
        self._kernels_z: dict[tuple[int, int], np.ndarray] = {}
        if core is not None:
            def stacked(tables: dict, keys: list) -> np.ndarray:
                if not keys:
                    return np.zeros((0, *self.padded))
                return np.ascontiguousarray(np.stack([tables[key] for key in keys]))

            pairs = [(first, second) for first in range(len(stackup)) for second in range(first, len(stackup))]
            levels = len(self.vertical_levels)
            level_pairs = [(first, second) for first in range(levels) for second in range(first, levels)]
            self._native = core.sheet.ConvolutionOperator(
                len(stackup), rows, cols, levels,
                stacked(self._tables, [("x", a, b) for a, b in pairs]),
                stacked(self._tables, [("y", a, b) for a, b in pairs]),
                stacked(self._tables_z, level_pairs),
                thread_budget(),
            )
        else:
            self._kernels = {key: np.fft.rfft2(table) for key, table in self._tables.items()}
            self._kernels_z = {key: np.fft.rfft2(table) for key, table in self._tables_z.items()}

    def _kernel(self, axis: str, first: int, second: int) -> np.ndarray:
        # The coupling of a pair does not depend on which of the two is asked
        # about first: reciprocity, and the separation enters the kernel only
        # through its magnitude for a symmetric cell.
        key = (axis, first, second) if first <= second else (axis, second, first)
        return self._kernels[key]

    def _kernel_z(self, first: int, second: int) -> np.ndarray:
        key = (first, second) if first <= second else (second, first)
        return self._kernels_z[key]

    @property
    def kernel_bytes(self) -> int:
        """Report what the prepared spectra occupy."""
        if self._native is not None:
            return int(self._native.spectrum_bytes)
        return sum(table.nbytes for table in self._kernels.values()) + sum(
            table.nbytes for table in self._kernels_z.values()
        )

    def apply(
        self,
        currents_x: np.ndarray,
        currents_y: np.ndarray,
        currents_z: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Give the flux linkage of each branch, in webers, for these currents.

        Passing ``currents_z`` adds the vertical operator and returns three
        arrays instead of two.  Omitting it returns the two in-plane arrays, as
        it always has; that is correct only where no vertical current flows.

        Every layer of every family is transformed in one batched FFT, and
        every target's product in one batched inverse, on the thread budget:
        a one-layer mesh still has its two families and all their rows to
        share out.
        """
        return self.apply_many([(currents_x, currents_y, currents_z)])[0]

    def apply_many(
        self, currents: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray | None]]
    ) -> list[tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """:meth:`apply` to several sets of currents at once.

        Every layer of every set goes through one batched FFT and every
        product through one batched inverse, so excitations solved side by
        side share the transforms' threads; each set's result is the one
        :meth:`apply` gives it alone, to the bit.
        """
        rows, cols = self.shape
        layers = len(self.stackup)
        expected = (layers, rows, cols)
        levels = len(self.vertical_levels)
        stacked: list[np.ndarray] = []
        starts: list[int] = []
        for currents_x, currents_y, currents_z in currents:
            for name, array in (("currents_x", currents_x), ("currents_y", currents_y)):
                if array.shape != expected:
                    raise ValueError(f"{name} must have shape {expected}, got {array.shape}")
            if currents_z is not None:
                vertical_expected = (levels, rows, cols)
                if currents_z.shape != vertical_expected:
                    raise ValueError(
                        f"currents_z must have shape {vertical_expected}, "
                        f"got {currents_z.shape}"
                    )
            starts.append(sum(len(array) for array in stacked))
            stacked.extend([currents_x, currents_y])
            if currents_z is not None and levels:
                stacked.append(currents_z)

        if self._native is not None:
            # The C++ core applies the sets together, those with vertical
            # currents in one call and those without in another, each set to
            # the bits it gets alone: the kernels are read once per stretch of
            # the spectrum for all of them.
            results: list[tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]] = [None] * len(currents)  # type: ignore[list-item]
            vertical = [index for index, item in enumerate(currents) if item[2] is not None and levels]
            in_plane = [index for index, item in enumerate(currents) if not (item[2] is not None and levels)]
            for members, with_z in ((vertical, True), (in_plane, False)):
                if not members:
                    continue
                applied = self._native.apply_many(
                    [currents[index][0] for index in members],
                    [currents[index][1] for index in members],
                    [currents[index][2] for index in members] if with_z else None,
                    threads=thread_budget(),
                )
                for index, (flux_x, flux_y, flux_z) in zip(members, applied):
                    currents_z = currents[index][2]
                    if currents_z is None:
                        results[index] = (flux_x, flux_y)
                    else:
                        results[index] = (
                            flux_x, flux_y, flux_z if flux_z is not None else np.zeros_like(currents_z, dtype=np.float64)
                        )
            return results

        workers = thread_budget()
        spectra = scipy.fft.rfft2(np.concatenate(stacked, axis=0), s=self.padded, workers=workers)
        accumulated = np.zeros_like(spectra)
        for start, (_, _, currents_z) in zip(starts, currents):
            for target in range(layers):
                for source in range(layers):
                    accumulated[start + target] += self._kernel("x", target, source) * spectra[start + source]
                    accumulated[start + layers + target] += (
                        self._kernel("y", target, source) * spectra[start + layers + source]
                    )
            if currents_z is not None:
                for target in range(levels):
                    for source in range(levels):
                        accumulated[start + 2 * layers + target] += (
                            self._kernel_z(target, source) * spectra[start + 2 * layers + source]
                        )
        flux = scipy.fft.irfft2(accumulated, s=self.padded, workers=workers)[:, :rows, :cols]
        results: list[tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for start, (_, _, currents_z) in zip(starts, currents):
            flux_x, flux_y = flux[start : start + layers], flux[start + layers : start + 2 * layers]
            if currents_z is None:
                results.append((flux_x, flux_y))
            elif not levels:
                results.append((flux_x, flux_y, np.zeros_like(currents_z)))
            else:
                results.append((flux_x, flux_y, flux[start + 2 * layers : start + 2 * layers + levels]))
        return results

    def near_inductance(self, mesh: Any, radius_cells: int = 1) -> Any:
        """Exact partial inductance between branches within ``radius_cells`` of each other, in mesh branch order.

        Read off the convolution tables: the coupling of two like-directed
        branches ``(dr, dc)`` apart on layers ``(a, b)`` is one table entry.
        Self terms included, axes uncoupled, vertical branches among
        themselves.  This is the sparse ``L`` of the solver's near-field
        preconditioner.
        """

        import scipy.sparse as sp

        rows, cols = self.shape
        layer_count = len(self.stackup)
        core = _backend.core()
        if core is not None:
            levels = list(self.vertical_levels)
            index_of = {key: position for position, key in enumerate(levels)}
            pairs = [(a, b) for a in range(layer_count) for b in range(a, layer_count)]
            level_pairs = [(a, b) for a in range(len(levels)) for b in range(a, len(levels))]

            def stacked(tables: dict, keys: list) -> np.ndarray:
                return np.ascontiguousarray(np.stack([tables[k] for k in keys])) if keys else np.zeros((0, *self.padded))

            def cells(group) -> np.ndarray:
                return np.asarray(group, dtype=np.int64).reshape(-1, 3)

            vias = np.asarray(
                [(index_of[(v.lower_layer, v.upper_layer)], v.row, v.col) for v in mesh.via_branches] if levels else [],
                dtype=np.int64,
            ).reshape(-1, 3)
            entries_i, entries_j, values = core.sheet.uniform_near_field(
                layer_count, rows, cols, len(levels), int(radius_cells),
                stacked(self._tables, [("x", a, b) for a, b in pairs]),
                stacked(self._tables, [("y", a, b) for a, b in pairs]),
                stacked(self._tables_z, level_pairs),
                cells(mesh.branch_x), cells(mesh.branch_y), vias,
            )
            return sp.csr_matrix((values, (entries_i, entries_j)), shape=(mesh.branch_count, mesh.branch_count))
        tables = self._tables
        tables_z = self._tables_z
        padded_rows, padded_cols = self.padded
        count = mesh.branch_count
        span = range(-radius_cells, radius_cells + 1)
        parts_i: list[np.ndarray] = []
        parts_j: list[np.ndarray] = []
        parts_v: list[np.ndarray] = []
        parts_slot: list[np.ndarray] = []

        def couple(sources: np.ndarray, first: int, levels_count: int, table_of: Any) -> None:
            # sources: (n, 3) of (layer or level, row, col); branch k is first + k.
            lookup = np.full((levels_count, rows, cols), -1, dtype=np.int64)
            lookup[sources[:, 0], sources[:, 1], sources[:, 2]] = np.arange(first, first + len(sources))
            # A branch repeated at one place couples once, as its last copy.
            keep = np.flatnonzero(lookup[sources[:, 0], sources[:, 1], sources[:, 2]] == np.arange(first, first + len(sources)))
            sources = sources[keep]
            source_index = first + keep
            # Each source's entries in the order (other layer, dr, dc), the
            # order a branch-by-branch walk emits them in, so the matrix is the
            # same to the bit whichever way it is built.
            slots = [(other, dr, dc) for other in range(levels_count) for dr in span for dc in span]
            for slot, (other, dr, dc) in enumerate(slots):
                row, col = sources[:, 1] + dr, sources[:, 2] + dc
                inside = np.flatnonzero((row >= 0) & (row < rows) & (col >= 0) & (col < cols))
                target = lookup[other, row[inside], col[inside]]
                hit = target >= 0
                chosen = inside[hit]
                per_level = np.array(
                    [table_of(level, other)[dr % padded_rows, dc % padded_cols] for level in range(levels_count)]
                )
                parts_i.append(source_index[chosen])
                parts_j.append(target[hit])
                parts_v.append(per_level[sources[chosen, 0]])
                parts_slot.append(np.full(len(chosen), slot, dtype=np.int64))

        offset = 0
        for axis, group in (("x", mesh.branch_x), ("y", mesh.branch_y)):
            if group:
                couple(
                    np.asarray(group, dtype=np.int64).reshape(-1, 3),
                    offset,
                    layer_count,
                    lambda layer, other, axis=axis: tables[(axis, min(layer, other), max(layer, other))],
                )
            offset += len(group)
        levels = list(self.vertical_levels)
        if mesh.via_branches and levels:
            index_of = {key: position for position, key in enumerate(levels)}
            sources = np.array(
                [(index_of[(via.lower_layer, via.upper_layer)], via.row, via.col) for via in mesh.via_branches],
                dtype=np.int64,
            )
            couple(sources, offset, len(levels), lambda level, other: tables_z[(min(level, other), max(level, other))])
        if not parts_i:
            return sp.csr_matrix((count, count))
        entries_i = np.concatenate(parts_i)
        order = np.lexsort((np.concatenate(parts_slot), entries_i))
        return sp.csr_matrix(
            (np.concatenate(parts_v)[order], (entries_i[order], np.concatenate(parts_j)[order])), shape=(count, count)
        )

    def dense_matrix(self, axis: str = "x") -> np.ndarray:
        """Assemble the same operator as a dense matrix, for checking.

        Only usable on a small mesh -- the matrix has one row per branch -- and
        present so that the transform path can be held against a direct sum
        rather than against itself.
        """
        if axis not in {"x", "y"}:
            raise ValueError("axis must be 'x' or 'y'")
        rows, cols = self.shape
        count = len(self.stackup) * rows * cols
        matrix = np.zeros((count, count), dtype=np.float64)
        basis_x = np.zeros((len(self.stackup), rows, cols))
        basis_y = np.zeros_like(basis_x)
        for column in range(count):
            flat = basis_x if axis == "x" else basis_y
            flat.flat[column] = 1.0
            out_x, out_y = self.apply(basis_x, basis_y)
            matrix[:, column] = (out_x if axis == "x" else out_y).reshape(-1)
            flat.flat[column] = 0.0
        return matrix
