"""The images of a stack of dielectric layers, and the capacitance of copper in one."""

from __future__ import annotations

import numpy as np
import pytest

from electrical.sheet_peec import (
    BoardDielectric, DielectricLayer, SheetLayer, SheetMesh, SheetPotentialOperator, SheetStackup, ViaBarrel, ViaBranch, capacitance_matrix,
)
from electrical.sheet_peec.layered_dielectric import LayeredImages

FACES = (0.0, 0.15, 1.26, 1.41)
RHO = np.geomspace(1e-3, 300.0, 40)
HEIGHTS = (-0.3, 0.0, 0.07, 0.15, 0.6, 1.26, 1.3, 1.41, 1.7)
COPPER = 0.035e-3


def _potential(weights, heights) -> np.ndarray:
    return (np.asarray(weights) / np.hypot(RHO[:, None], np.asarray(heights))).sum(axis=1)


def _seen(images: LayeredImages, z: float, source: float, region_of: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The potential at ``z`` and its slope along it, by the images seen from the region ``region_of`` lies in."""
    weights, signs, shifts = (np.array(part) for part in zip(*images.lines(z if region_of is None else region_of, source, 1e-12)))
    above = z - (signs * source + shifts)
    distance = np.hypot(RHO[:, None], above)
    return (weights / distance).sum(axis=1), (-weights * above / distance**3).sum(axis=1)


def test_equal_layers_are_the_slab() -> None:
    """Three layers of one material against the slab's own series, a complex permittivity included."""
    eps = 4.3 * (1.0 - 0.02j)
    images, slab = LayeredImages(FACES, (eps,) * 3), BoardDielectric(4.3, 0.0, FACES[0], FACES[-1])
    for z in HEIGHTS:
        for source in HEIGHTS:
            expected = _potential(*slab.images(z, source, permittivity=eps))
            np.testing.assert_allclose(_potential(*images.between(z, source)), expected, rtol=2e-6)
            np.testing.assert_allclose(_seen(images, z, source)[0], expected, rtol=2e-6)


@pytest.mark.parametrize("permittivities", [(4.8, 4.2, 4.8), (3.0, 10.2, 4.4)])
def test_the_field_obeys_the_faces(permittivities) -> None:
    """Every image is a solution of Laplace's equation, so the conditions at the faces and at infinity decide the rest."""
    images, eps = LayeredImages(FACES, permittivities), (1.0, *permittivities, 1.0)
    for source in HEIGHTS:
        for number, face in enumerate(FACES):
            if face == source:
                continue
            (below, fall_below), (above, fall_above) = (_seen(images, face, source, face + side) for side in (-1e-3, 1e-3))
            np.testing.assert_allclose(below, above, rtol=2e-6)
            flux = np.abs(eps[number] * fall_below - eps[number + 1] * fall_above)
            assert np.all(flux < 1e-5 / np.hypot(RHO, face - source))
        for z in HEIGHTS:
            there, back = _potential(*images.between(z, source)), _potential(*images.between(source, z))
            np.testing.assert_allclose(there, back, rtol=2e-6)
            np.testing.assert_allclose(_seen(images, z, source)[0], there, rtol=2e-6)


def _board(eps: tuple[float, ...], loss: tuple[float, ...] = (0.0,) * 3) -> tuple[SheetMesh, BoardDielectric, list[ViaBarrel]]:
    """Four foils: a via through two planes, a pour over the upper plane, and a core with a prepreg on either side."""
    gaps = (0.15e-3, 1.0e-3, 0.15e-3)
    names, low = ("B", "In2", "In1", "F"), [0.0]
    for gap in gaps:
        low.append(low[-1] + COPPER + gap)
    stackup = SheetStackup(tuple(SheetLayer(name, z + 0.5 * COPPER, COPPER) for name, z in zip(names, low)))
    occupancy = np.zeros((4, 20, 20), dtype=bool)
    occupancy[1:3] = True
    occupancy[1:3, 7:12, 7:12] = False
    occupancy[::3, 8:11, 8:11] = True
    occupancy[3, 1:19, 14:19] = True
    mesh = SheetMesh((20, 20), 0.2e-3, stackup, occupancy, vias=(ViaBranch(9, 9, 0, 3, 1e-3), ViaBranch(2, 2, 1, 2, 1e-3)))
    heights = (gaps[0] + COPPER, gaps[1], gaps[2] + COPPER)
    laminate = BoardDielectric.of_layers([DielectricLayer(*layer) for layer in zip(eps, loss, heights)], COPPER)
    return mesh, laminate, [ViaBarrel(9, 9, "B", "F", 0.15e-3)]


def test_the_matrix_does_not_jump_where_layers_become_one() -> None:
    mesh, slab, barrels = _board((4.3, 4.3, 4.3))
    assert not slab.layers and slab.relative_permittivity == 4.3
    _, layered, _ = _board((4.3, 4.3 * (1 + 1e-9), 4.3))
    assert len(layered.layers) == 3
    one, other = (capacitance_matrix(mesh, dielectric, barrels=barrels, tolerance=1e-10).c_f for dielectric in (slab, layered))
    size = np.sqrt(np.diag(one))
    assert np.abs(one - other).max(initial=0.0) <= 1e-6 * size.max() ** 2


def test_a_thin_layer_decides_between_its_foils() -> None:
    """Over the upper plane the pour sees the thin prepreg: its capacitance follows that permittivity, not the mean."""
    def between(eps) -> float:
        mesh, dielectric, barrels = _board(eps)
        return capacitance_matrix(mesh, dielectric, barrels=barrels).isolated().between("conductor1", "conductor2")

    mean = _board((4.8, 4.2, 4.8))[1].relative_permittivity
    assert mean == pytest.approx(1.37 / (0.37 / 4.8 + 1.0 / 4.2), rel=1e-2)
    layered, high, averaged = between((4.8, 4.2, 4.8)), between((4.8,) * 3), between((mean,) * 3)
    assert averaged < layered < high
    assert (layered - averaged) / (high - averaged) > 0.9


def test_the_loss_is_each_layers_own() -> None:
    """To first order the loss is the sum over the layers of ``tan * eps dC/deps``."""
    eps, loss, step = np.array([4.8, 4.2, 3.6]), (0.02, 0.0, 0.01), 1e-4
    mesh, dielectric, barrels = _board(tuple(eps), loss)
    result = capacitance_matrix(mesh, dielectric, barrels=barrels, tolerance=1e-11)
    expected = np.zeros_like(result.c_f)
    for layer in (0, 2):
        up, down = (capacitance_matrix(mesh, _board(tuple(eps * np.where(np.arange(3) == layer, 1 + s, 1.0)))[1], barrels=barrels,
                                       tolerance=1e-11).c_f for s in (step, -step))
        expected += loss[layer] * (up - down) / (2 * step)
    size = np.sqrt(np.diag(result.c_f))
    assert np.abs(result.loss_f - expected).max() <= 1e-6 * size.max() ** 2


def test_sheets_that_differ_in_loss_alone_keep_their_own_kernels() -> None:
    layers = [DielectricLayer(4.3, 0.0, 0.2e-3), DielectricLayer(4.0, 0.0, 0.6e-3), DielectricLayer(4.3, 0.05, 0.2e-3)]
    operator = SheetPotentialOperator((6, 6), 0.2e-3, [0.0, 1e-3], BoardDielectric.of_layers(layers, 0.0))
    np.testing.assert_allclose(operator.tables[(0, 0)], operator.tables[(1, 1)], rtol=1e-9)
    assert operator._loss_tables[(1, 1)][0, 0] > 5.0 * operator._loss_tables[(0, 0)][0, 0] > 0.0


def test_layers_that_are_none_are_refused() -> None:
    with pytest.raises(ValueError, match="at least one layer"):
        BoardDielectric.of_layers([], 0.0)
    with pytest.raises(ValueError, match="thickness"):
        BoardDielectric.of_layers([DielectricLayer(4.3, 0.0, 0.0)], 0.0)
    with pytest.raises(ValueError, match="at least 1"):
        BoardDielectric.of_layers([DielectricLayer(0.5, 0.0, 1e-3)], 0.0)
    with pytest.raises(ValueError, match="of_layers"):
        BoardDielectric(4.3, 0.0, 0.0, 1e-3, (DielectricLayer(4.3, 0.0, 2e-3),))
    with pytest.raises(ValueError, match="ascend"):
        LayeredImages((0.0, 0.0, 1.0), (4.0, 3.0))
