"""The potential of a point charge in a stack of flat dielectric layers, as images.

One slab in air is a series of images (:meth:`.sheet_capacitance.BoardDielectric.image_lines`),
and so is any stack of layers, but the paths between its faces multiply.  This
finds a short series instead.  Between two of the regions the faces bound, a
wave ``exp(-k z)`` of the potential goes at most four ways,

.. math::

    V(k) = \\sum_{t=1}^{4} g_t(k) \\, e^{-k h_t}

with ``h_t`` the length of the shortest path of each and ``g_t`` its
reflections, a rational function of ``exp(-2 k d_i)`` over the layers'
thicknesses ``d_i``.  ``g_t`` runs smoothly from ``k = 0`` to a constant: the
constant is one image, and the rest is fitted by images at fixed distances
behind it, spread evenly by their logarithm.  The fit is linear, so nothing
iterates and the derivative with respect to the permittivities passes through.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np

# Each image of the fit lies this much further away than the one before.  The largest error over k is 1e-7 with layers of
# 4.8 and 4.2 and 2e-7 with 3 and 10.2.  At 1.25 it is less, but the images are then so alike that the cut below decides
# between them, and a derivative with respect to a permittivity is lost in what that changes.
_SPACING = 1.4

# Singular values of the fit below this part of the largest are left out.
_CUT = 1e-10

# Where the round trips have fallen to this, the images end.
_FADED = 1e-9

# Wavenumbers the fit looks at.
_SAMPLES = 400


class LayeredImages:
    """The images between any two heights of a stack of layers with air above and below.

    ``faces_m`` ascend, one more than the layers; ``permittivities`` may be
    complex.  A region is a layer, or the air below (0) or above (the last).
    """

    def __init__(self, faces_m: Sequence[float], permittivities: Sequence[complex]) -> None:
        self.faces = np.asarray(faces_m, dtype=np.float64)
        layers = len(self.faces) - 1
        if layers < 1 or len(permittivities) != layers:
            raise ValueError("a stack of layers needs one permittivity between each two faces")
        self.permittivity = np.array([1.0, *permittivities, 1.0], dtype=np.complex128)
        thickness = np.diff(self.faces)
        if not (thickness > 0.0).all():
            raise ValueError("the faces of the layers must ascend")
        total, thinnest = float(thickness.sum()), float(thickness.min())
        contrast = float(np.abs((self.permittivity - 1.0) / (self.permittivity + 1.0)).max())
        trips = max(1.0, math.log(_FADED) / (2.0 * math.log(contrast))) if contrast > 0.0 else 1.0
        nearest, furthest = 2.0 * thinnest, 2.0 * total * trips
        count = 1 + max(1, math.ceil(math.log(furthest / nearest) / math.log(_SPACING)))
        self.behind = np.geomspace(nearest, furthest, count)
        # to where a round trip of the thinnest layer is lost in double precision, and the limit itself
        self.wavenumber = np.array([0.0, *np.geomspace(1e-4 / furthest, 25.0 / thinnest, _SAMPLES), math.inf])
        decay = np.exp(-np.outer(self.wavenumber[:-1], self.behind))
        self._fit = np.linalg.pinv(decay, rcond=_CUT)
        self._round = [None, *(np.exp(-2.0 * self.wavenumber * d) for d in thickness), None]
        self._upward = self._reflections(range(layers, -1, -1), 1)
        self._downward = self._reflections(range(1, layers + 2), -1)
        self._known: dict[tuple[int, int], list[tuple[np.ndarray, float, float, float]]] = {}

    def _reflections(self, regions: range, towards: int) -> list:
        """What comes back of a wave that leaves each region upward or downward, at the face it leaves by."""
        eps, out = self.permittivity, [np.zeros(len(self.wavenumber), dtype=np.complex128) for _ in self.permittivity]
        for i in regions:
            beyond = i + towards
            step = (eps[i] - eps[beyond]) / (eps[i] + eps[beyond])
            further = out[beyond] * self._round[beyond] if 0 < beyond < len(eps) - 1 else 0.0
            out[i] = (step + further) / (1.0 + step * further)
        return out

    def region(self, z_m: float) -> int:
        """The region ``z_m`` lies in; on a face, a layer beside it."""
        touch = 1e-9 * float(self.faces[-1] - self.faces[0])
        if z_m < self.faces[0] - touch:
            return 0
        if z_m > self.faces[-1] + touch:
            return len(self.faces)
        return int(np.clip(np.searchsorted(self.faces, z_m), 1, len(self.faces) - 1))

    def _upwards(self, seen: int, source: int) -> list[tuple[np.ndarray, float, float, float]]:
        """``(g, sign, shift, away)`` of each way from region ``source`` to ``seen``, the same or above it.

        A way's shortest path is as from the height ``sign s + shift``, and
        the images behind it lie towards ``away``.  The direct way within a
        region is not among them.
        """
        last = len(self.faces)                                  # the air above
        eps, up, down, trip = self.permittivity, self._upward, self._downward, self._round
        floor = 2.0 * float(self.faces[source - 1]) if source > 0 else None
        ceiling = 2.0 * float(self.faces[seen]) if seen < last else None
        inside = 0 < source < last
        trips = 1.0 / (1.0 - up[source] * down[source] * trip[source]) if inside else 1.0
        passed = trips / eps[source]
        if seen > source:
            passed = passed * (1.0 + up[source])
            for i in range(source + 1, min(seen + 1, last)):
                passed = passed / (1.0 + up[i] * trip[i]) * (1.0 + up[i] if i < seen else 1.0)
        ways = [(passed, 1.0, 0.0, -1.0)] if seen > source else []
        if floor is not None:
            ways.append((passed * down[source], -1.0, floor, -1.0))
        if ceiling is not None:
            ways.append((passed * up[seen], -1.0, ceiling, 1.0))
        if floor is not None and ceiling is not None:
            both = passed * up[seen] * down[source]
            ways.append((both, 1.0, ceiling - floor, 1.0))
            if seen == source:
                ways.append((both, 1.0, floor - ceiling, -1.0))
        return ways

    def _ways(self, z_m: float, source_z_m: float) -> tuple[complex | None, list[tuple[np.ndarray, float, float, float]]]:
        """The weight of the direct way, if both lie in one region, and the others as :meth:`_upwards` gives them."""
        seen, source = self.region(z_m), self.region(source_z_m)
        if (seen, source) not in self._known:
            if seen >= source:
                ways = self._upwards(seen, source)
            else:                                               # the same paths walked back: |s - (z + c)| = |z - (s - c)|
                ways = [(g, sign, -shift, -away) if sign > 0.0 else (g, sign, shift, away)
                        for g, sign, shift, away in self._upwards(source, seen)]
            self._known[(seen, source)] = ways
        return 1.0 / complex(self.permittivity[source]) if seen == source else None, self._known[(seen, source)]

    def lines(self, z_m: float, source_z_m: float, tolerance: float) -> list[tuple[complex, float, float]]:
        """``(weight, sign, shift)``: seen from ``z``, a charge at ``s`` has images at the heights ``sign s + shift``.

        They hold for every ``z`` and ``s`` in the regions of these two.
        Images are left out that together weigh less than ``tolerance``.
        """
        direct, ways = self._ways(z_m, source_z_m)
        out = [] if direct is None else [(direct, 1.0, 0.0)]
        for g, sign, shift, away in ways:
            out.append((complex(g[-1]), sign, shift))
            out += [(complex(w), sign, shift + away * float(h)) for w, h in zip(self._fit @ (g[:-1] - g[-1]), self.behind)]
        weight = np.array([w for w, _, _ in out])
        least = tolerance / len(out)
        slope = float(np.abs(self.permittivity.imag / self.permittivity.real).max())
        kept = (np.abs(weight.real) > least) | (np.abs(weight.imag) > least * slope)
        return [line for line, keep in zip(out, kept) if keep]

    def between(self, z_m: float, source_z_m: float) -> tuple[np.ndarray, np.ndarray]:
        """``(weights, heights)`` between two heights: the shortest paths, and one fit for all behind the first of them."""
        direct, ways = self._ways(z_m, source_z_m)
        heights = [abs(z_m - (sign * source_z_m + shift)) for _, sign, shift, _ in ways]
        first = min(heights)
        weights = [g[-1] for g, *_ in ways]
        behind = sum((g[:-1] - g[-1]) * np.exp(-self.wavenumber[:-1] * (height - first)) for (g, *_), height in zip(ways, heights))
        if direct is not None:
            weights, heights = [direct, *weights], [abs(z_m - source_z_m), *heights]
        return np.array([*weights, *(self._fit @ behind)]), np.array([*heights, *(first + self.behind)])


@lru_cache(maxsize=16)
def layered_images(faces_m: tuple[float, ...], permittivities: tuple[complex, ...]) -> LayeredImages:
    """:class:`LayeredImages`, kept for the next question about the same stack."""
    return LayeredImages(faces_m, permittivities)


__all__ = ["LayeredImages", "layered_images"]
