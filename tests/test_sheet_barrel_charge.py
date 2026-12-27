"""The charge on via barrels: its couplings against quadrature, its place in the solve, and what it adds to a via."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from electrical import backend
from electrical.sheet_peec import SheetLayer, SheetMesh, SheetStackup, ViaBarrel, ViaBranch
from experiments import via_capacitance_fem3d as fem
from electrical.sheet_peec.sheet_barrel_charge import BarrelCharge, BarrelSegments, barrels_of_mesh
from electrical.sheet_peec.sheet_capacitance import (
    VACUUM_PERMITTIVITY,
    BoardDielectric,
    ChargeCells,
    SheetPotentialOperator,
    capacitance_matrix,
    conductor_labels,
)

PITCH, COPPER, RADIUS = 0.2e-3, 35e-6, 0.15e-3
# foils at the bottom, a fifth of a millimetre from the top, and at the top: a wide gap and a narrow one
HEIGHTS = {"B": 0.0, "In": 1.0e-3, "F": 1.2e-3}
SIZE = 20


def _stackup() -> SheetStackup:
    return SheetStackup(tuple(SheetLayer(name, z, COPPER) for name, z in HEIGHTS.items()))


def _slab(loss: float = 0.02) -> BoardDielectric:
    return BoardDielectric.between_outer_copper(_stackup(), 4.3, loss)


def _through_a_plane(vias=((9, 9),), hole: int = 2, size: int = SIZE, radius: float | None = RADIUS) -> SheetMesh:
    """Vias from pads on B to pads on F, each through a square hole in the plane between them."""
    occupancy = np.zeros((3, size, size), dtype=bool)
    occupancy[1, 1:-1, 1:-1] = True
    for row, col in vias:
        occupancy[1, row - hole : row + hole + 1, col - hole : col + hole + 1] = False
        occupancy[::2, row - 1 : row + 2, col - 1 : col + 2] = True
    return SheetMesh((size, size), PITCH, _stackup(), occupancy,
                     vias=tuple(ViaBranch(row, col, 0, 2, 1e-3, barrel_radius_m=radius) for row, col in vias))


def _walls(mesh: SheetMesh, slab: BoardDielectric, pool: ThreadPoolExecutor, barrels=None) -> tuple[ChargeCells, BarrelCharge]:
    places = ChargeCells.of_mesh(mesh)
    operator = SheetPotentialOperator(mesh.shape, PITCH, places.sheet_z_m, slab)
    segments = BarrelSegments.of(mesh, barrels_of_mesh(mesh) if barrels is None else barrels, places.sheet_z_m, slab)
    return places, BarrelCharge(operator, places.cells, segments, pool)


def _product(places: ChargeCells, walls: BarrelCharge, charge: np.ndarray, *, lossy: bool = False) -> np.ndarray:
    from electrical.sheet_peec.sheet_capacitance import _ChargeSolve

    return _ChargeSolve(walls.operator, places, walls.pool, walls).apply(charge, lossy=lossy)


def _dense(places: ChargeCells, walls: BarrelCharge, *, lossy: bool = False) -> np.ndarray:
    return _product(places, walls, np.eye(len(places.cells) + len(walls.segments)), lossy=lossy)


def _summed(slab: BoardDielectric, points: np.ndarray, weight: np.ndarray, sources: np.ndarray, share: np.ndarray, permittivity=None) -> complex:
    """The mean potential over ``points`` of a unit charge over ``sources``, every pair with the images of its own heights."""
    total = 0.0
    for z in np.unique(points[:, 2]):
        at = points[:, 2] == z
        for source in np.unique(sources[:, 2]):
            on = sources[:, 2] == source
            strength, heights = slab.images(z, source, permittivity=permittivity)
            across = np.hypot(points[at, 0, None] - sources[on, 0], points[at, 1, None] - sources[on, 1])
            total += np.einsum("i,j,ijk,k->", weight[at], share[on], 1.0 / np.sqrt(across[..., None] ** 2 + heights**2), strength)
    return total / (4.0 * math.pi * VACUUM_PERMITTIVITY)


def _wall_points(walls: BarrelCharge, j: int, around: int, along: int) -> tuple[np.ndarray, np.ndarray]:
    s = walls.segments
    nodes, gauss = np.polynomial.legendre.leggauss(along)
    angle = 2.0 * math.pi * np.arange(around) / around
    z = 0.5 * (s.low_z_m[j] + s.high_z_m[j]) + 0.5 * (s.high_z_m[j] - s.low_z_m[j]) * nodes
    points = np.array([(s.x_m[j] + s.radius_m[j] * math.cos(a), s.y_m[j] + s.radius_m[j] * math.sin(a), h) for h in z for a in angle])
    return points, np.repeat(0.5 * gauss, around) / around


def test_the_images_follow_their_source() -> None:
    slab = BoardDielectric(4.3, 0.0, 0.0, 1.0)
    for z in (-0.3, 0.0, 0.4, 1.0, 1.2):
        for source, moved in ((0.3, 0.8), (1.1, 1.4), (-0.2, -0.7)):
            lines = slab.image_lines(z, source)
            weights, heights = slab.images(z, moved)
            for across in (0.05, 0.6, 4.0):
                followed = sum(w / math.hypot(across, z - (sign * moved + shift)) for w, sign, shift in lines)
                assert followed == pytest.approx(np.sum(weights / np.hypot(across, heights)), rel=1e-7)


def test_the_couplings_against_quadrature() -> None:
    mesh, slab = _through_a_plane(((9, 7), (9, 12))), _slab()
    complexly = slab.relative_permittivity * (1.0 - 1j * slab.loss_tangent)
    with ThreadPoolExecutor(2) as pool:
        # one of the two off its cell's centre
        barrels = [ViaBarrel(9, 7, "B", "F", RADIUS), ViaBarrel(9, 12, "F", "B", RADIUS, 12.3 * PITCH, 9.71 * PITCH)]
        places, walls = _walls(mesh, slab, pool, barrels)
        whole, loss = _dense(places, walls), _dense(places, walls, lossy=True)
    cells, s = len(places.cells), walls.segments
    nodes, gauss = np.polynomial.legendre.leggauss(6)
    x, y = np.meshgrid(0.5 * nodes, 0.5 * nodes)
    square = 0.25 * np.outer(gauss, gauss).reshape(-1)
    rng = np.random.default_rng(4)
    seen = 0
    for j in range(len(s)):
        wall, share = _wall_points(walls, j, 32, 8)
        apart = np.hypot((places.cells[:, 2] + 0.5) * PITCH - s.x_m[j], (places.cells[:, 1] + 0.5) * PITCH - s.y_m[j])
        # past the cells the wall runs into, near and far
        for i in rng.choice(np.flatnonzero(apart > RADIUS + 0.75 * PITCH), 6, replace=False):
            sheet, row, col = places.cells[i]
            panel = np.stack([(col + 0.5 + x.reshape(-1)) * PITCH, (row + 0.5 + y.reshape(-1)) * PITCH, np.full(36, places.sheet_z_m[sheet])], 1)
            expected = _summed(slab, panel, square, wall, share, complexly)
            assert whole[cells + j, i] == pytest.approx(expected.real, rel=0.012)
            assert loss[cells + j, i] == pytest.approx(expected.imag, rel=0.03)
            seen += 1
        for i in range(len(s)):
            if s.barrel[i] != s.barrel[j]:
                other, weight = _wall_points(walls, i, 32, 8)
                assert whole[cells + i, cells + j] == pytest.approx(_summed(slab, other, weight, wall, share), rel=0.03)
    assert seen == 6 * len(s)


def test_a_wall_on_itself_against_quadrature() -> None:
    """Two points of cylinders on one axis: their heights apart are spread as a trapezoid, their angle evenly."""
    mesh = _through_a_plane()
    for slab in (BoardDielectric(), _slab(0.0)):
        with ThreadPoolExecutor(1) as pool:
            places, walls = _walls(mesh, slab, pool)
            whole = _dense(places, walls)[len(places.cells) :, len(places.cells) :]
        s = walls.segments
        for i in range(len(s)):
            for j in range(max(0, i - 1), i + 1):
                expected = 0.0
                for weight, sign, shift in slab.image_lines(0.5 * (s.low_z_m[i] + s.high_z_m[i]), 0.5 * (s.low_z_m[j] + s.high_z_m[j])):
                    if abs(weight) < 1e-5:
                        continue
                    low, high = sorted((sign * s.low_z_m[j] + shift, sign * s.high_z_m[j] + shift))
                    corners = sorted((low - s.high_z_m[i], low - s.low_z_m[i], high - s.high_z_m[i], high - s.low_z_m[i]))
                    top = 2.0 / (corners[3] + corners[2] - corners[1] - corners[0])

                    def along(angle: float) -> float:
                        apart = 2.0 * RADIUS * math.sin(0.5 * angle)
                        density = lambda u: np.interp(u, corners, [0.0, top, top, 0.0]) / math.hypot(u, apart)  # noqa: E731
                        return sum(quad(density, a, b, points=[0.0] if a < 0.0 < b else None, epsrel=1e-5)[0]
                                   for a, b in zip(corners, corners[1:]) if b > a + 1e-12)

                    expected += weight.real * quad(along, 0.0, math.pi, epsrel=1e-4)[0] / math.pi
                expected /= 4.0 * math.pi * VACUUM_PERMITTIVITY
                # the piece within a plane's hole is as short as the foil is thick, two steps around the wall
                short = min(s.high_z_m[k] - s.low_z_m[k] for k in (i, j)) < 2.0 * COPPER
                assert whole[i, j] == pytest.approx(expected, rel=4e-3 if short else 5e-4), (i, j)


def test_the_product_is_symmetric_and_positive() -> None:
    mesh = _through_a_plane(((5, 5), (5, 12), (12, 8)))
    with ThreadPoolExecutor(2) as pool:
        places, walls = _walls(mesh, _slab(), pool)
        whole, loss = _dense(places, walls), _dense(places, walls, lossy=True)
    for matrix in (whole, loss):
        assert np.abs(matrix - matrix.T).max() < 1e-9 * np.abs(matrix).max()
    assert np.linalg.eigvalsh(whole)[0] > 0.0


def test_the_solve_is_the_dense_one() -> None:
    mesh, slab = _through_a_plane(((5, 5), (12, 11))), _slab()
    with ThreadPoolExecutor(2) as pool:
        places, walls = _walls(mesh, slab, pool)
        whole, loss = _dense(places, walls), _dense(places, walls, lossy=True)
    count, labels = conductor_labels(mesh)
    node = np.concatenate([places.node, walls.segments.node])
    held = (labels[node][:, None] == np.arange(count)).astype(float)
    charge = np.linalg.solve(whole, held)
    result = capacitance_matrix(mesh, slab, keep_charge=True, tolerance=1e-12)
    size = np.abs(charge.T @ held).max()
    np.testing.assert_allclose(result.c_f, charge.T @ held, atol=1e-7 * size)
    np.testing.assert_allclose(result.loss_f, charge.T @ loss @ charge, atol=1e-6 * size)
    np.testing.assert_allclose(result.charge, charge, atol=1e-4 * np.abs(charge).max())
    assert result.iterations < 30
    # without the core's convolution the same
    with backend.use_reference():
        np.testing.assert_allclose(capacitance_matrix(mesh, slab, tolerance=1e-12).c_f, result.c_f, atol=1e-7 * size)


def test_vias_that_stand_alike_are_alike() -> None:
    """An axis on the edge of a cell rounds to either side of it; the board's symmetry must not depend on that."""
    mesh, slab = _through_a_plane(((5, 5), (5, 14), (14, 5), (14, 14)), size=20), _slab()
    corners = [(5, 5), (5, 14), (14, 5), (14, 14)]
    # to one side of the pads' centres, in floating point a hair more or less than half a cell
    barrels = [ViaBarrel(row, col, "B", "F", RADIUS, (0.1 * (2 * col + (2 if col > 9 else 0))) * 1e-3, (0.1 * 2 * row + (0.2 if row > 9 else 0.0)) * 1e-3)
               for row, col in corners]
    c = capacitance_matrix(mesh, slab, barrels=barrels, tolerance=1e-10).c_f
    _, labels = conductor_labels(mesh)
    order = [labels[mesh.node_index[(0, row, col)]] for row, col in corners]
    vias = c[np.ix_(order, order)]
    np.testing.assert_allclose(np.diag(vias), vias[0, 0], rtol=2e-3)
    np.testing.assert_allclose([vias[0, 1], vias[2, 3], vias[0, 2], vias[1, 3]], vias[0, 1], rtol=2e-3)


def test_what_the_wall_adds_is_what_a_3d_fem_adds() -> None:
    """A via through two planes, 0.1 mm cells: the FEM's branch with the barrel less that with the foils alone."""
    recorded = json.loads((Path(__file__).resolve().parents[1] / "docs" / "SHEET_VIA_CAPACITANCE_FEM3D_RESULTS.json").read_text())
    branch = next(b for b in recorded["branches"] if b["case"] == "antipad")
    walls, foils = (fem.solve_sheet("antipad", 0.1, False, on)["c_f"] for on in (True, False))
    adds = (fem.between_nets(walls) - fem.between_nets(foils))[0, 1]
    assert adds == pytest.approx(branch["fem_pf"] - branch["fem_foils_only_pf"], rel=0.05)
    assert adds > 0.4 * branch["fem_pf"]


def test_only_a_stated_radius_has_a_wall() -> None:
    slab = _slab()
    with_wall, without = _through_a_plane(), _through_a_plane(radius=None)
    assert barrels_of_mesh(without) == ()
    assert barrels_of_mesh(with_wall) == (ViaBarrel(9, 9, "B", "F", RADIUS),)
    foils = capacitance_matrix(without, slab)
    np.testing.assert_array_equal(capacitance_matrix(with_wall, slab, barrels=()).c_f, foils.c_f)
    assert capacitance_matrix(with_wall, slab).isolated().between("conductor0", "conductor1") > 1.2 * foils.isolated().between("conductor0", "conductor1")


def test_the_segments_of_a_barrel() -> None:
    mesh, slab = _through_a_plane(), _slab()
    heights = ChargeCells.of_mesh(mesh).sheet_z_m
    half = 0.5 * COPPER
    s = BarrelSegments.of(mesh, barrels_of_mesh(mesh), heights, slab)
    # face to face, cut at the plane's faces, and no longer than the diameter
    assert (s.low_z_m[0], s.high_z_m[-1]) == pytest.approx((half, 1.2e-3 - half))
    np.testing.assert_allclose(s.low_z_m[1:], s.high_z_m[:-1])
    for face in (1.0e-3 - half, 1.0e-3 + half):
        assert np.isclose(s.low_z_m, face).any()
    assert (s.high_z_m - s.low_z_m).max() <= 2.0 * RADIUS * (1.0 + 1e-9)
    assert set(s.node) == {mesh.node_index[(0, 9, 9)], mesh.node_index[(2, 9, 9)]}
    # copper of the foil it passes leaves it no charge there
    filled = SheetMesh(mesh.shape, PITCH, mesh.stackup, mesh.occupancy | (np.arange(3) == 1)[:, None, None], vias=mesh.vias)
    inside = BarrelSegments.of(filled, barrels_of_mesh(filled), heights, slab)
    assert len(inside) == len(s) - 1
    # the same hole stated twice is one, another beside it is not
    twice = BarrelSegments.of(mesh, [*barrels_of_mesh(mesh), ViaBarrel(9, 9, "F", "B", RADIUS)], heights, slab)
    assert len(twice) == len(s)
    beside = BarrelSegments.of(mesh, [*barrels_of_mesh(mesh), ViaBarrel(9, 10, "F", "B", RADIUS)], heights, slab)
    assert len(beside) == 2 * len(s)


def test_a_finer_grid_and_its_limit_with_walls() -> None:
    mesh, slab = _through_a_plane(), _slab(0.0)
    one, two = (capacitance_matrix(mesh, slab, refinement=k, tolerance=1e-10).c_f for k in (1, 2))
    limit = capacitance_matrix(mesh, slab, extrapolate=True, tolerance=1e-10).c_f
    np.testing.assert_allclose(limit, 2.0 * two - one, atol=1e-7 * np.abs(limit).max())


def test_what_a_barrel_refuses() -> None:
    mesh, slab = _through_a_plane(), _slab()
    for arguments in ((9, 9, "B", "F", 0.0), (9, 9, "B", "B", RADIUS), (9, 9, "B", "F", RADIUS, 1e-3)):
        with pytest.raises(ValueError):
            ViaBarrel(*arguments)
    good = ViaBarrel(9, 9, "B", "F", RADIUS)
    for bad, says in ((replace(good, upper_foil="C"), "not both foils"), (replace(good, row=2), "does not meet copper"),
                      (replace(good, x_m=-1e-3, y_m=0.0), "outside the grid")):
        with pytest.raises(ValueError, match=says):
            capacitance_matrix(mesh, slab, barrels=[bad])
