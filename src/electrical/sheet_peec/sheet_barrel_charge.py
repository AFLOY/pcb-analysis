"""The charge on via barrels, beside the charge sheets of :mod:`.sheet_capacitance`.

A barrel joins foils and crosses the gaps between them, past the planes it is
kept clear of, and its wall carries charge there.  A signal via through two
planes holds as much on the wall as on its pads.

- **Segments.**  The wall between two foils is cut into cylinders no longer
  than their diameter, and at the faces of every foil it passes.  Each carries
  its charge evenly.  Where a foil has copper around the barrel its wall
  carries none.
- **Couplings.**  The potential of such a cylinder is a closed form along it
  and a mean around it, for every image of the dielectric.
- **On the grid.**  Far away a segment is put on the two charge sheets above
  and below it, on the cells around its axis, so that its charge, its centre
  and its spread are kept, and goes through the sheets' own convolution.
  Near it (:data:`NEAR_SPREADS`) the coupling is replaced by the closed form:
  a sparse matrix, the only thing a product gains.

The wall is taken as a closed cylinder.  Its charge does not vary around it:
what barrels side by side pull towards or push away from each other is left
out.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline

from .sheet_capacitance import (
    _COMPLEX_STEP,
    VACUUM_PERMITTIVITY,
    BoardDielectric,
    SheetPotentialOperator,
    _stretches,
    foil_faces,
)
from .sheet_peec import SheetMesh, _conductor_of_layer

# The closed form holds out to this many times the spread of a segment put on its two sheets, and at least this many
# cells past the wall.  Beyond, what is left of the difference is below 1 % and changes sign around the barrel.
NEAR_SPREADS = 3.0
NEAR_CELLS = 3.0

# The arms of the cross that keeps the spread, of the length it has to make up for: 0.7 leaves less at a distance
# than 1 and 1.4.
_ARM = 0.7

# Images weaker than this are left out of the closed forms.
_IMAGE_TOLERANCE = 1e-6

# Points around a barrel, for an image past four radii too, and along the radial tables per barrel radius.
_AROUND = 64
_AROUND_FAR = 8
_TABLE_STEPS = 16

# Cells a segment's row of the preconditioner looks at, and the segments whose products go to one thread.
_LOOKED_AT = 64
_ROWS = 64


@dataclass(frozen=True)
class ViaBarrel:
    """A barrel between two foils it joins, and nothing in between.

    ``row`` and ``col`` are a cell where it meets the copper of both.
    ``x_m`` and ``y_m`` place its axis over the grid's corner (columns along
    ``x``); left out, it stands on that cell's centre.
    """

    row: int
    col: int
    lower_foil: str
    upper_foil: str
    radius_m: float
    x_m: float | None = None
    y_m: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.radius_m) and self.radius_m > 0.0):
            raise ValueError("a barrel needs a positive radius")
        if self.lower_foil == self.upper_foil:
            raise ValueError("a barrel joins two different foils")
        if (self.x_m is None) != (self.y_m is None):
            raise ValueError("a barrel's axis needs both x_m and y_m")

    def axis(self, pitch_m: float) -> tuple[float, float]:
        if self.x_m is None:
            return (self.col + 0.5) * pitch_m, (self.row + 0.5) * pitch_m
        return float(self.x_m), float(self.y_m)  # type: ignore[arg-type]


@dataclass(frozen=True)
class BarrelSegments:
    """The walls cut into cylinders: an entry of every array per segment."""

    barrel: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    radius_m: np.ndarray
    low_z_m: np.ndarray
    high_z_m: np.ndarray
    node: np.ndarray
    """The mesh node each hangs on: the barrel's cell on the nearer of its two foils."""
    below: np.ndarray
    above: np.ndarray
    """The charge sheets next to each, by their place among the operator's."""

    def __len__(self) -> int:
        return len(self.barrel)

    @classmethod
    def of(
        cls, mesh: SheetMesh, barrels: Sequence[ViaBarrel], sheet_z_m: Sequence[float], dielectric: BoardDielectric
    ) -> "BarrelSegments":
        foils = {foil.name: foil for foil in foil_faces(mesh.stackup)}
        order = np.argsort(np.asarray(sheet_z_m, dtype=np.float64), kind="stable")
        heights = np.asarray(sheet_z_m, dtype=np.float64)[order]
        stops = list(heights)
        if dielectric.is_slab:
            stops += [float(dielectric.bottom_z_m), float(dielectric.top_z_m)]  # type: ignore[arg-type]
        axes = np.array([barrel.axis(mesh.pitch_m) for barrel in barrels]).reshape(-1, 2)
        rows: list[tuple] = []
        taken: dict[tuple, list[int]] = {}
        for index, barrel in enumerate(barrels):
            if barrel.lower_foil not in foils or barrel.upper_foil not in foils:
                raise ValueError(f"a barrel joins {barrel.lower_foil} and {barrel.upper_foil}, which are not both foils of the mesh")
            lower, upper = foils[barrel.lower_foil], foils[barrel.upper_foil]
            if lower.top_z_m > upper.bottom_z_m:
                lower, upper = upper, lower
            ends = [mesh.node_index.get((layer, barrel.row, barrel.col)) for layer in (lower.top_layer, upper.bottom_layer)]
            if None in ends:
                raise ValueError(f"a barrel does not meet copper on both foils at row {barrel.row}, column {barrel.col}")
            x, y = axes[index]
            if not (0.0 <= x <= mesh.shape[1] * mesh.pitch_m and 0.0 <= y <= mesh.shape[0] * mesh.pitch_m):
                raise ValueError("a barrel's axis lies outside the grid")
            along = taken.setdefault((lower.name, upper.name), [])
            if along and np.hypot(*(axes[along] - axes[index]).T).min() < 0.5 * barrel.radius_m:
                continue                                        # the same hole stated twice
            along.append(index)
            bottom, top = lower.top_z_m, upper.bottom_z_m
            touch = 1e-9 * (top - bottom)
            buried = [(foil.bottom_z_m, foil.top_z_m) for foil in foils.values()
                      if mesh.occupancy[foil.bottom_layer, barrel.row, barrel.col]]
            cuts = sorted({bottom, top, *(z for z in stops if bottom + touch < z < top - touch)})
            for a, b in zip(cuts, cuts[1:]):
                if any(low - touch <= a and b <= high + touch for low, high in buried):
                    continue
                pieces = max(1, math.ceil((b - a) / (2.0 * barrel.radius_m) - 1e-9))
                edges = a + (b - a) * np.arange(pieces + 1) / pieces
                for start, end in zip(edges, edges[1:]):
                    middle = 0.5 * (start + end)
                    place = int(np.clip(np.searchsorted(heights, middle) - 1, 0, len(heights) - 2))
                    rows.append((index, x, y, barrel.radius_m, start, end,
                                 ends[0] if middle - bottom <= top - middle else ends[1], order[place], order[place + 1]))
        columns = list(zip(*rows)) if rows else [()] * 9
        return cls(
            np.array(columns[0], dtype=np.int64), *(np.array(column, dtype=np.float64) for column in columns[1:6]),
            *(np.array(column, dtype=np.int64) for column in columns[6:]),
        )


class BarrelCharge:
    """What the barrels' segments add to a product of the charge sheets' operator.

    With ``W`` the segments on the grid and ``P`` the operator, the couplings
    are ``W^T P`` and ``W^T P W``, plus what the closed forms are more than
    these for segments and cells, and segments and segments, near each other.
    """

    def __init__(
        self, operator: SheetPotentialOperator, cells: np.ndarray, segments: BarrelSegments, pool: ThreadPoolExecutor
    ) -> None:
        self.operator, self.segments, self.pool = operator, segments, pool
        self.cells = np.asarray(cells, dtype=np.int64)
        self.place = np.full((len(operator), *operator.shape), -1, dtype=np.int64)
        self.place[tuple(self.cells.T)] = np.arange(len(self.cells))
        self._lay()
        rows, cols = operator.shape
        self.touched, place = np.unique((self.at[..., 0] * rows + self.at[..., 1]) * cols + self.at[..., 2], return_inverse=True)
        count = len(segments)
        self.spread = sp.csr_matrix(
            (self.share.reshape(-1), (place.reshape(-1), np.repeat(np.arange(count), self.share.shape[1]))), shape=(len(self.touched), count))
        self.gathered = self.spread.T.tocsr()
        self._images: dict[tuple, tuple[np.ndarray, list]] = {}
        self.stencils = list(pool.map(self._around, _alike(self.stood)))
        self._pairs = self._between_segments()
        self._held: tuple | None = None

    def _lay(self) -> None:
        """The segments on the grid: ``at`` (sheet, row, column) and ``share`` of each of its places.

        Two sheets, by the segment's height between them, and four cells, by
        its axis, keep the charge and its centre.  What a wall is wider and
        shorter than that pair of sheets is apart, a cross around the axis
        gives back: a potential's curvature along ``z`` is that across it,
        turned round.
        """
        s, h = self.segments, self.operator.pitch_m
        rows, cols = self.operator.shape
        z = np.asarray(self.operator.sheet_z_m)
        middle = 0.5 * (s.low_z_m + s.high_z_m)
        gap = z[s.above] - z[s.below]
        lift = np.clip((middle - z[s.below]) / gap, 0.0, 1.0)
        self.reach = np.maximum(NEAR_SPREADS * np.sqrt(0.25 * gap**2 + 0.5 * s.radius_m**2), NEAR_CELLS * h + s.radius_m)
        shares, places = [], []
        anchors, offsets = [], []
        for along, size in ((s.y_m / h - 0.5, rows), (s.x_m / h - 0.5, cols)):
            along = np.round(along, 9)                          # an axis on a cell's edge falls to one side for all
            first = np.clip(np.floor(along).astype(np.int64), 0, max(size - 2, 0))
            past = along - first
            u = np.clip(past, 0.0, 1.0)
            wide = lift * (1.0 - lift) * gap**2 + 0.5 * s.radius_m**2 - (s.high_z_m - s.low_z_m) ** 2 / 12.0
            wide = wide / h**2 - 1.0 / 12.0 - u * (1.0 - u)
            arm = np.maximum(1, np.round(_ARM * np.sqrt(np.maximum(wide, 0.0)))).astype(np.int64)
            centre = np.minimum(first + (u > 0.5), size - 1)
            fits = (centre - arm >= 0) & (centre + arm < size)
            weight = np.where(fits, 0.5 * wide / arm**2, 0.0)
            arm = np.where(fits, arm, 0)
            anchors.append(first)
            offsets += [np.round(past, 9), centre - first, arm]
            places.append((first, np.minimum(first + 1, size - 1), centre, centre - arm, centre + arm))
            shares.append((1.0 - u, u, weight))
        (r0, r1, r, up, down), (c0, c1, c, left, right) = places
        (v0, v1, wy), (u0, u1, wx) = shares
        spots = [(r0, c0, v0 * u0), (r0, c1, v0 * u1), (r1, c0, v1 * u0), (r1, c1, v1 * u1),
                 (r, c, -2.0 * (wx + wy)), (up, c, wy), (down, c, wy), (r, left, wx), (r, right, wx)]
        self.at = np.stack([np.stack([sheet, row, col], axis=1) for sheet in (s.below, s.above) for row, col, _ in spots], axis=1)
        self.share = np.stack([level * share for level in (1.0 - lift, lift) for _, _, share in spots], axis=1)
        self.anchor = np.stack(anchors, axis=1)
        # segments of one size that stand alike in their cells have the same couplings around them
        self.kind = _numbered(np.round(np.column_stack([s.radius_m, s.low_z_m, s.high_z_m]) / h, 9))
        self.stood = _numbered(np.column_stack([self.kind, *offsets]))

    def _seen_from(self, z: float, j: int) -> tuple[np.ndarray, list]:
        """The images of segment ``j``: ``(weights without loss and to first order in it, (sign, shift) of each)``."""
        source = 0.5 * (self.segments.low_z_m[j] + self.segments.high_z_m[j])
        key = (z, source)
        if key not in self._images:
            dielectric = self.operator.dielectric
            images = dielectric.image_lines(
                z, source, permittivity=dielectric.relative_permittivity * (1.0 - 1j * _COMPLEX_STEP), tolerance=_IMAGE_TOLERANCE)
            weight = np.array([w for w, _, _ in images]) / (4.0 * math.pi * VACUUM_PERMITTIVITY)
            self._images[key] = (np.stack([weight.real, weight.imag / _COMPLEX_STEP * dielectric.loss_tangent]), [at[1:] for at in images])
        return self._images[key]

    def _tables(self) -> list[dict]:
        operator = self.operator
        return [operator.tables, operator._loss_tables] if operator.dielectric.loss_tangent > 0.0 else [operator.tables]

    def _around(self, alike: np.ndarray) -> "_Stencil":
        """The couplings of segments that stand alike to the cells within their reach, whether copper or not."""
        operator, j = self.operator, int(alike[0])
        h, sheets = operator.pitch_m, range(len(operator))
        reach = int(math.ceil(self.reach[j] / h)) + 1
        step = np.arange(-reach, reach + 2)                     # from the anchor's cell
        axis = np.array([self.segments.y_m[j], self.segments.x_m[j]]) / h - 0.5 - self.anchor[j]
        dy, dx = ((step - offset) * h for offset in axis)
        down, right = np.nonzero(np.hypot(dx[None, :], dy[:, None]) <= self.reach[j])
        x, y = dx[right], dy[down]
        gauss, share = np.polynomial.legendre.leggauss(3)
        exact = np.zeros((2, len(sheets), len(x)))
        for sheet in sheets:
            z = operator.sheet_z_m[sheet]
            table = self._radial(j, *self._seen_from(z, j), z, self.reach[j] + h)
            for a, wa in zip(gauss, share):
                for b, wb in zip(gauss, share):
                    exact[:, sheet] += 0.25 * wa * wb * table(np.hypot(x + 0.5 * h * a, y + 0.5 * h * b)).T
        n = len(sheets)
        less = -self._gridded(j, np.repeat(sheets, len(x)), np.tile(step[down], n), np.tile(step[right], n)).reshape(-1, n, len(x))
        less += exact[: len(less)]
        return _Stencil(alike, step[down], step[right], exact[0], less)

    def _cells_of(self, stencil: "_Stencil", some: np.ndarray, sheet: np.ndarray, point: np.ndarray) -> np.ndarray:
        """The cell at each of a stencil's points for every one of the segments ``some``, -1 off the copper."""
        rows, cols = self.operator.shape
        row = self.anchor[some, 0].reshape(-1, *[1] * point.ndim) + stencil.down[point]
        col = self.anchor[some, 1].reshape(-1, *[1] * point.ndim) + stencil.right[point]
        on = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        return np.where(on, self.place[sheet, np.where(on, row, 0), np.where(on, col, 0)], -1)

    def _between_segments(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(one, other, closed form, closed form less the grid's (without loss, with it))`` of segments near each other,
        every pair once."""
        s, h = self.segments, self.operator.pitch_m
        first, second = [], []
        for start in range(0, len(s), 512):
            i = np.arange(start, min(start + 512, len(s)))
            apart = np.hypot(s.x_m[i, None] - s.x_m[None], s.y_m[i, None] - s.y_m[None])
            left, right = np.nonzero((apart <= np.maximum(self.reach[i, None], self.reach[None])) & (i[:, None] <= np.arange(len(s))))
            first.append(i[left])
            second.append(right)
        a, b = np.concatenate(first), np.concatenate(second)
        # vias stand in rows: most pairs occur many times
        same = _numbered(np.column_stack([self.stood[a], self.stood[b], self.anchor[b] - self.anchor[a]]))
        pick = np.unique(same, return_index=True)[1]
        one, other = a[pick], b[pick]
        whole = np.zeros((2, len(pick)))
        apart = np.round(np.hypot(s.x_m[one] - s.x_m[other], s.y_m[one] - s.y_m[other]) / h, 9)

        def sized(on: np.ndarray) -> None:
            i, j = int(one[on[0]]), int(other[on[0]])
            distance, place = np.unique(apart[on], return_inverse=True)
            found = self._between(i, j, distance * h, *self._seen_from(0.5 * (s.low_z_m[i] + s.high_z_m[i]), j))
            whole[:, on] = found[:, place.reshape(-1)]

        list(self.pool.map(sized, _alike(self.kind[one] * len(s) + self.kind[other])))
        less = whole[: len(self._tables())].copy()

        def gridded(on: np.ndarray) -> None:
            """What the grid gives segments like ``other``, at the places of every ``one``: those of many fall together."""
            j = int(other[on[0]])
            at = self.at[one[on]]
            at[..., 1:] -= self.anchor[other[on], None]
            low = at[..., 1:].min(axis=(0, 1))
            wide = at[..., 1:].max(axis=(0, 1)) - low + 1
            spot, place = np.unique((at[..., 0] * wide[0] + at[..., 1] - low[0]) * wide[1] + at[..., 2] - low[1], return_inverse=True)
            place = place.reshape(at.shape[:2])
            rest, right = np.divmod(spot, wide[1])
            sheet, down = np.divmod(rest, wide[0])
            less[:, on] -= np.einsum("ij,kij->ki", self.share[one[on]], self._gridded(j, sheet, down + low[0], right + low[1])[:, place])

        list(self.pool.map(gridded, _alike(self.stood[other])))
        return a, b, whole[0, same], less[:, same]

    def _gridded(self, j: int, sheet: np.ndarray, down: np.ndarray, right: np.ndarray) -> np.ndarray:
        """What the grid gives segment ``j`` at cells counted from its anchor, without loss and with it; ``sheet`` ascends."""
        rows, cols = self.operator.shape
        out = np.zeros((len(self._tables()), len(sheet)))
        parts = [(k, slice(*np.searchsorted(sheet, (k, k + 1)))) for k in np.unique(sheet).tolist()]
        for (source, r, c), share in zip((self.at[j] - (0, *self.anchor[j])).tolist(), self.share[j]):
            far = np.minimum(np.abs(down - r), rows - 1), np.minimum(np.abs(right - c), cols - 1)
            for onto, tables in zip(out, self._tables()):
                for k, part in parts:
                    onto[part] += share * tables[(min(k, source), max(k, source))][far[0][part], far[1][part]]
        return out

    def _less(self, lossy: bool) -> tuple[list, list, sp.csr_matrix]:
        """The near couplings by blocks of segments and by blocks of cells, and the segments' own; the last asked for is kept."""
        if self._held is None or self._held[0] != lossy:
            self._held = None
            s, cells = len(self.segments), len(self.cells)

            def found(item: tuple["_Stencil", slice]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                stencil, part = item
                some = stencil.segments[part]
                cell = self._cells_of(stencil, some, np.arange(len(self.operator))[:, None], np.arange(len(stencil.down))[None])
                member, sheet, point = np.nonzero(cell >= 0)
                return some[member].astype(np.int32), cell[member, sheet, point].astype(np.int32), stencil.less[int(lossy), sheet, point]

            work = [(stencil, part) for stencil in self.stencils for part in _stretches(len(stencil.segments), 16)]
            who, which, value = (np.concatenate(part) for part in zip(*self.pool.map(found, work)))
            less = sp.csr_matrix((value, (who, which)), shape=(s, cells))
            del who, which, value
            across = less.T.tocsr()
            blocks = []
            for part in _stretches(s, _ROWS):                   # each with the cells it reads
                block = less[part]
                read, place = np.unique(block.indices, return_inverse=True)
                blocks.append((read, sp.csr_matrix((block.data, place.reshape(-1), block.indptr), shape=(block.shape[0], len(read)))))
            a, b, _, own = self._pairs
            own = sp.csr_matrix((own[int(lossy)] * np.where(a == b, 0.5, 1.0), (a, b)), shape=(s, s))
            self._held = (lossy, blocks, [across[part] for part in _stretches(cells)], (own + own.T).tocsr())
        return self._held[1:]

    def add(self, charge: np.ndarray, out: np.ndarray, *, lossy: bool = False) -> None:
        """The couplings the grid does not have, onto the potentials ``out`` of the cells and the segments after them."""
        near, across, own = self._less(lossy)
        cells = len(self.cells)
        walls = np.ascontiguousarray(charge[cells:])

        def onto_cells(item: tuple) -> None:
            part, block = item
            out[part] += block @ walls

        def onto_segments(item: tuple) -> None:
            part, (read, block) = item
            out[cells + part.start : cells + part.stop] += block @ charge[read]

        list(self.pool.map(onto_cells, zip(_stretches(cells), across)))
        list(self.pool.map(onto_segments, zip(_stretches(len(walls), _ROWS), near)))
        out[cells:] += own @ walls

    def _radial(self, j: int, weights: np.ndarray, lines: list, z: float, far: float) -> CubicSpline:
        """The mean of ``sum w / r`` over the segment, by the distance from its axis."""
        s = self.segments
        radius, low, high = s.radius_m[j], s.low_z_m[j], s.high_z_m[j]
        step = radius / _TABLE_STEPS
        # evenly to four radii, then stretched
        inner = np.arange(0.0, 4.0 * radius + 0.5 * step, step)
        outer = [inner[-1]]
        while outer[-1] < far:
            step *= 1.1
            outer.append(outer[-1] + step)
        rho = np.concatenate([inner, outer[1:]])
        near, far_off = (
            np.sqrt(np.maximum(rho[:, None] ** 2 + radius**2 - 2.0 * rho[:, None] * radius * np.cos(_angles(count)), 0.0))
            for count in (_AROUND, _AROUND_FAR))
        total = np.zeros((len(rho), 2))
        for weight, (sign, shift) in zip(weights.T, lines):
            bottom, top = sorted((sign * low + shift, sign * high + shift))
            distance = far_off if max(bottom - z, z - top) > 4.0 * radius else near
            total += np.outer((np.arcsinh((top - z) / distance) - np.arcsinh((bottom - z) / distance)).mean(axis=1), weight)
        return CubicSpline(rho, total / (high - low))

    def _between(self, i: int, j: int, apart: np.ndarray, weights: np.ndarray, lines: list) -> np.ndarray:
        """The mean of ``sum w / r`` over segment ``i`` and one like ``j``, by the distances ``apart`` of their axes."""
        s = self.segments
        low, high = s.low_z_m[i], s.high_z_m[i]
        both = (high - low) * (s.high_z_m[j] - s.low_z_m[j])
        out = np.zeros((2, len(apart)))
        for start in range(0, len(apart), 64):
            gap = apart[start : start + 64, None]
            # around the one, on the axis of the other; on the same axis, between two points around the wall
            near, far_off = (np.where(
                gap < 1e-6 * s.radius_m[i],
                2.0 * s.radius_m[i] * np.sin(0.5 * _angles(count)),
                np.sqrt(np.maximum(gap**2 + s.radius_m[j] ** 2 - 2.0 * gap * s.radius_m[j] * np.cos(_angles(count)), 0.0)),
            ) for count in (_AROUND, _AROUND_FAR))

            def twice(z: float) -> np.ndarray:
                return z * np.arcsinh(z / distance) - np.sqrt(z * z + distance**2)

            same = (gap[:, 0] < 1e-6 * s.radius_m[i]).astype(np.float64)
            total = np.zeros((2, len(gap)))
            for weight, (sign, shift) in zip(weights.T, lines):
                bottom, top = sorted((sign * s.low_z_m[j] + shift, sign * s.high_z_m[j] + shift))
                distance = far_off if max(bottom - high, low - top) > 4.0 * max(s.radius_m[i], s.radius_m[j]) else near
                part = (twice(top - low) - twice(top - high) - twice(bottom - low) + twice(bottom - high)).mean(axis=1)
                # a cylinder on itself goes as the logarithm of the distance, whose mean these points miss by ln 2 / n
                shared = max(0.0, min(top, high) - max(bottom, low))
                total += np.outer(weight, part + same * 2.0 * shared * math.log(2.0) / _AROUND)
            out[:, start : start + 64] = total / both
        return out

    def near_factor(self) -> sp.csr_matrix:
        """The segments' rows of ``SheetPotentialOperator.near_factor``, over the cells and the segments.

        Each looks at the segments of its barrel before it between the same
        two sheets, and at the :data:`_LOOKED_AT` cells it couples to most.
        """
        s, operator, cells = self.segments, self.operator, len(self.cells)
        a, b, whole, _ = self._pairs
        closed = sp.csr_matrix((whole, (b, a)), shape=(len(s), len(s)))     # the lower half
        size = np.sqrt([operator.tables[(k, k)][0, 0] for k in range(len(operator))])
        of = np.empty(len(s), dtype=np.int64)
        for number, stencil in enumerate(self.stencils):
            of[stencil.segments] = number

        def rows_of(stencil: "_Stencil") -> list[tuple[int, np.ndarray, np.ndarray]]:
            strength = (stencil.exact / size[:, None]).reshape(-1)
            sheet, point = np.divmod(np.argsort(-strength, kind="stable")[: 8 * _LOOKED_AT], len(stencil.down))
            wide = [min(int(np.ptp(along[point])) + 1, n) for along, n in zip((stencil.down, stencil.right), operator.shape)]
            tables = np.array([[operator.tables[(min(k, m), max(k, m))][: wide[0], : wide[1]] for m in range(len(operator))]
                               for k in range(len(operator))])
            cell = self._cells_of(stencil, stencil.segments, sheet, point)
            present = cell >= 0
            present &= np.cumsum(present, axis=1) <= _LOOKED_AT
            out = []
            for alike in _alike(_numbered(present)):            # the same cells there: the same row
                j, held = int(stencil.segments[alike[0]]), np.flatnonzero(present[alike[0]])
                first = int(np.searchsorted(s.barrel, s.barrel[j]))
                on = first + np.flatnonzero(s.below[first : j + 1] == s.below[j])
                n = len(held)
                matrix = np.empty((n + len(on),) * 2)
                at, row, col = sheet[held], stencil.down[point[held]], stencil.right[point[held]]
                matrix[:n, :n] = tables[at[:, None], at, np.abs(row[:, None] - row), np.abs(col[:, None] - col)]
                own = closed[on][:, on].toarray()
                matrix[n:, n:] = own + np.tril(own, -1).T
                for k, i in enumerate(on):                      # on one axis and between the same sheets: the same points
                    matrix[n + k, :n] = matrix[:n, n + k] = self.stencils[of[i]].exact[at, point[held]]
                last = np.zeros(len(matrix))
                last[-1] = 1.0
                line = np.linalg.solve(matrix, last)
                line /= math.sqrt(line[-1])
                back = j - on
                out += [(int(m), np.concatenate([cell[k, held], cells + int(m) - back]), line) for k, m in zip(alike, stencil.segments[alike])]
            return out

        rows = sorted((row for part in self.pool.map(rows_of, self.stencils) for row in part), key=lambda row: row[0])
        starts = np.cumsum([0, *(len(line) for _, _, line in rows)])
        return sp.csr_matrix((np.concatenate([row[2] for row in rows]), np.concatenate([row[1] for row in rows]), starts),
                             shape=(len(s), cells + len(s)))


@dataclass(frozen=True)
class _Stencil:
    """The couplings around segments that stand alike, by sheet and point (``down``, ``right`` from their anchors)."""

    segments: np.ndarray
    down: np.ndarray
    right: np.ndarray
    exact: np.ndarray
    less: np.ndarray


def _numbered(rows: np.ndarray) -> np.ndarray:
    """The rows' numbers: the same for equal ones."""
    return np.unique(rows, axis=0, return_inverse=True)[1].reshape(-1)


def _angles(count: int) -> np.ndarray:
    return 2.0 * math.pi * (np.arange(count) + 0.5) / count


def _alike(key: np.ndarray) -> list[np.ndarray]:
    """The places of every value of ``key``."""
    if not len(key):
        return []
    order = np.argsort(key, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(key[order])) + 1)


def barrels_of_mesh(mesh: SheetMesh) -> tuple[ViaBarrel, ...]:
    """The barrels the mesh's via branches state (``barrel_radius_m``), each on its cell."""
    foil = [_conductor_of_layer(layer.name) for layer in mesh.stackup.layers]
    return tuple(
        ViaBarrel(via.row, via.col, foil[via.lower_layer], foil[via.upper_layer], via.barrel_radius_m)
        for via in mesh.via_branches
        if via.barrel_radius_m is not None and foil[via.lower_layer] != foil[via.upper_layer]
    )


__all__ = ["BarrelCharge", "BarrelSegments", "ViaBarrel", "barrels_of_mesh"]
