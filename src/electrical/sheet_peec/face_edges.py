"""The edge of a foil solved as face sheets: what its strands carry.

Away from an edge the two faces of a foil are a slab, and each cell's two
branches carry its differential surface admittance in closed form
(:meth:`SheetLayer.face_ratios`).  Within a thickness of an edge the field
turns the corner: the wall carries current and the faces' strands are no
longer a slab's.  There the admittance is that of the cross-section itself,

    Y = (S_cu - S_air) / (j omega mu),

``S`` the Dirichlet-to-Neumann map of the copper (with ``j omega mu sigma``)
and of the free space the sheets stand in, here the Schur complement onto the
perimeter of a bilinear finite-element matrix on a graded grid of the edge's
cross-section: the edge cell, and on a side where the copper goes on, three
thicknesses of it.  ``Y`` is then taken onto the edge branch's strands -- the
face strands of the two sheets and the two halves of each wall -- each
strand's field its nodes' and its current theirs; what couples a strand to
the copper beyond the cell goes to the strand of that face at its own place
(itself, or the one across the foil), so that a field uniform along a face
draws what it did.  The block's inverse times the branch's length is the
strands' impedance matrix.

Against a 2D FEM of a strip pair (71 um copper, 1.2 and 4.8 mm wide) the
cross-section's own solve with this block is within 0.5 % in R at 1, 30 and
150 MHz with the walls resolved and within 4.2 % with each wall one element
(measured on ``exp/two-face-sheets``).
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

MU0 = 4.0e-7 * math.pi
# Copper kept beyond the cell on a side where it goes on, in foil thicknesses.
EDGE_EXTENSION_THICKNESSES = 3.0


def _graded(start: float, stop: float, first: float, growth: float, largest: float, fine_start: bool, fine_stop: bool) -> np.ndarray:
    """Nodes from ``start`` to ``stop``: ``first`` wide at a fine end, growing to ``largest``."""
    length = stop - start
    def ramp() -> list[float]:
        steps, total, step = [], 0.0, first
        while total + step < length / (2.0 if fine_start and fine_stop else 1.0):
            steps.append(step)
            total += step
            if step >= largest:
                break
            step = min(step * growth, largest)
        return steps
    left = ramp() if fine_start else []
    right = ramp() if fine_stop else []
    middle = length - sum(left) - sum(right)
    count = max(1, int(math.ceil(middle / largest - 1e-9))) if middle > 1e-15 else 0
    steps = left + [middle / count] * count + right[::-1]
    return start + np.concatenate([[0.0], np.cumsum(steps)])


def _line_matrices(nodes: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    h = np.diff(nodes)
    n = len(nodes)
    main_k = np.zeros(n); main_m = np.zeros(n)
    main_k[:-1] += 1.0 / h; main_k[1:] += 1.0 / h
    main_m[:-1] += h / 3.0; main_m[1:] += h / 3.0
    stiffness = sp.diags([-1.0 / h, main_k, -1.0 / h], [-1, 0, 1], format="csr")
    mass = sp.diags([h / 6.0, main_m, h / 6.0], [-1, 0, 1], format="csr")
    return stiffness, mass


def edge_admittance(
    strands: list[tuple[float, float]], open_minus: bool, open_plus: bool, thickness_m: float,
    resistivity_ohm_m: float, frequency_hz: float, wall_pieces: tuple[float, ...] = (1.0,),
) -> np.ndarray:
    """The admittance per length of an edge branch's strands, complex symmetric.

    ``strands`` are the face strands' ``(low, high)`` across the branch, the
    same on both faces; ``wall_pieces`` the cut of each half wall from its
    face to the foil's middle, as fractions of the half.  The order is: the
    upper face's strands, the lower face's, then for each open side (minus
    first) and each piece the upper half's and the lower half's.
    """
    if not (open_minus or open_plus):
        raise ValueError("an edge block needs an open side")
    t = float(thickness_m)
    omega = 2.0 * math.pi * frequency_hz
    depth = math.sqrt(2.0 * resistivity_ohm_m / (omega * MU0))
    first = min(depth / 4.0, t / 12.0)
    low = min(a for a, _b in strands)
    high = max(b for _a, b in strands)
    extension = EDGE_EXTENSION_THICKNESSES * t
    x0 = low - (0.0 if open_minus else extension)
    x1 = high + (0.0 if open_plus else extension)
    breaks = sorted({x0, x1, *(a for a, _b in strands), *(b for _a, b in strands)})
    pieces = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        if b - a < 1e-12:
            continue
        nodes = _graded(a, b, first, 1.5, t / 5.0, open_minus and abs(a - x0) < 1e-12, open_plus and abs(b - x1) < 1e-12)
        pieces.append(nodes if not pieces else nodes[1:])
    x = np.concatenate(pieces)
    y = _graded(0.0, t, first, 1.5, t / 5.0, True, True)
    nx, ny = len(x), len(y)
    kx, mx = _line_matrices(x)
    ky, my = _line_matrices(y)
    stiffness = (sp.kron(kx, my) + sp.kron(mx, ky)).tocsc()
    mass = sp.kron(mx, my).tocsc()
    ring = [(i, 0) for i in range(nx)] + [(nx - 1, j) for j in range(1, ny)] + \
           [(i, ny - 1) for i in range(nx - 2, -1, -1)] + [(0, j) for j in range(ny - 2, 0, -1)]
    boundary = np.asarray([i * ny + j for i, j in ring])
    inner = np.setdiff1d(np.arange(nx * ny), boundary)

    def schur(matrix: sp.csc_matrix) -> np.ndarray:
        bb = matrix[boundary][:, boundary].toarray()
        bi = matrix[boundary][:, inner]
        ib = matrix[inner][:, boundary].toarray()
        return bb - bi @ spl.splu(matrix[inner][:, inner].tocsc()).solve(ib)

    copper = schur((stiffness + (1j * omega * MU0 / resistivity_ohm_m) * mass).tocsc())
    air = schur(stiffness.astype(np.float64))
    admittance = (copper - air) / (1j * omega * MU0)

    # every perimeter node's share of each strand: the part of its dual segment that lies in it
    faces = len(strands)
    walls = [side for side, is_open in ((0, open_minus), (1, open_plus)) if is_open]
    cut = len(wall_pieces)
    wall_at = {side: 2 * faces + 2 * cut * k for k, side in enumerate(walls)}
    size = 2 * faces + 2 * cut * len(walls)
    beyond_upper, beyond_lower, beyond_far = size, size + 1, size + 2
    bounds = np.concatenate([[0.0], np.cumsum(wall_pieces)]) * (t / 2.0) / float(np.sum(wall_pieces))
    share = np.zeros((len(ring), beyond_far + 1))
    xm = np.concatenate([[x[0]], (x[:-1] + x[1:]) / 2.0, [x[-1]]])
    ym = np.concatenate([[y[0]], (y[:-1] + y[1:]) / 2.0, [y[-1]]])
    for node, (i, j) in enumerate(ring):
        total = 0.0
        if j in (0, ny - 1):
            upper = j == ny - 1
            a, b = xm[i], xm[i + 1]
            covered = 0.0
            for k, (s0, s1) in enumerate(strands):
                part = max(0.0, min(b, s1) - max(a, s0))
                share[node, (0 if upper else faces) + k] += part
                covered += part
            share[node, beyond_upper if upper else beyond_lower] += (b - a) - covered
            total += b - a
        if i in (0, nx - 1):
            side = 0 if i == 0 else 1
            a, b = ym[j], ym[j + 1]
            if side in wall_at:
                for piece in range(cut):
                    # the upper half's piece hangs from the upper face, the lower half's stands on the lower
                    top0, top1 = t - bounds[piece + 1], t - bounds[piece]
                    share[node, wall_at[side] + 2 * piece] += max(0.0, min(b, top1) - max(a, top0))
                    share[node, wall_at[side] + 2 * piece + 1] += max(0.0, min(b, bounds[piece + 1]) - max(a, bounds[piece]))
            else:
                share[node, beyond_far] += b - a
            total += b - a
        share[node] /= total
    reduced = share.T @ admittance @ share
    block = reduced[:size, :size].copy()
    index = np.arange(size)
    across = np.concatenate([np.arange(faces, 2 * faces), np.arange(faces), np.arange(2 * faces, size)])
    upper_place = np.where(index < faces, index, np.where(index < 2 * faces, across, index))
    lower_place = np.where(index < faces, across, index)
    block[index, upper_place] += reduced[:size, beyond_upper]
    block[index, lower_place] += reduced[:size, beyond_lower]
    block[index, index] += reduced[:size, beyond_far]
    return 0.5 * (block + block.T)
