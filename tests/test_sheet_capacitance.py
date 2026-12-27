"""The electrostatic half of the sheet PEEC: images, panels, the operator and the capacitance matrix."""

from __future__ import annotations

import math

import numpy as np
import pytest

from electrical import backend
from electrical.sheet_peec import sheet_capacitance
from electrical.sheet_peec import SheetInductanceOperator, SheetLayer, SheetMesh, SheetStackup, ViaBranch
from electrical.sheet_peec.sheet_capacitance import (
    VACUUM_PERMITTIVITY,
    BoardDielectric,
    ChargeCells,
    SheetPotentialOperator,
    capacitance_matrix,
    foil_faces,
    panel_potential,
)
from electrical.sheet_peec.sheet_inductance import VACUUM_PERMEABILITY
from electrical.sheet_peec.skin_filaments import face_sheets, graded_filaments

PITCH = 0.2e-3
COPPER = 35e-6


def _layered_potential(k: float, eps: complex, bottom: float, top: float, z: float, source: float) -> complex:
    """``2 k eps0`` times the spectral potential at ``z`` of a unit charge sheet at ``source``: the boundary
    value problem solved as it stands, with no images."""
    planes = sorted({bottom, top, source})
    regions = len(planes) + 1
    middle = [planes[0] - 1.0, *(0.5 * (a + b) for a, b in zip(planes, planes[1:])), planes[-1] + 1.0]
    permittivity = [eps if bottom < m < top else 1.0 for m in middle]
    a = np.zeros((2 * regions, 2 * regions), dtype=complex)
    b = np.zeros(2 * regions, dtype=complex)
    a[0, 1] = 1.0                       # nothing falls from below: region 0 holds exp(+k z) only
    a[1, 2 * regions - 2] = 1.0
    for i, plane in enumerate(planes):
        for region, sign in ((i, 1.0), (i + 1, -1.0)):
            up, down = math.exp(k * (plane - planes[0])), math.exp(-k * (plane - planes[0]))
            a[2 + 2 * i, 2 * region : 2 * region + 2] = sign * up, sign * down
            a[3 + 2 * i, 2 * region : 2 * region + 2] = sign * permittivity[region] * up, -sign * permittivity[region] * down
        b[3 + 2 * i] = 2.0 if plane == source else 0.0
    x = np.linalg.solve(a, b)
    region = sum(z > plane for plane in planes)
    return x[2 * region] * math.exp(k * (z - planes[0])) + x[2 * region + 1] * math.exp(-k * (z - planes[0]))


@pytest.mark.parametrize("z, source", [
    (0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.3, 0.3), (0.2, 0.7), (0.7, 0.2),   # inside, faces included
    (1.05, 1.05), (1.05, 1.2), (-0.05, -0.2), (1.05, 0.4), (0.4, -0.05), (-0.05, 1.05),
])
@pytest.mark.parametrize("eps", [1.0, 4.3, 4.3 - 0.4j])
def test_the_images_are_the_layered_medium(z: float, source: float, eps: complex) -> None:
    weights, heights = BoardDielectric(4.3, 0.0, 0.0, 1.0).images(z, source, permittivity=eps)
    for k in (0.05, 0.7, 6.0):
        images = np.sum(weights * np.exp(-k * heights))
        assert images == pytest.approx(_layered_potential(k, eps, 0.0, 1.0, z, source), rel=1e-7)


def test_a_dielectric_without_faces_and_what_it_refuses() -> None:
    weights, heights = BoardDielectric(4.0).images(0.1, 0.4)
    np.testing.assert_allclose(weights, [0.25])
    np.testing.assert_allclose(heights, [0.3])
    for arguments in ((0.5,), (4.0, -0.1), (4.0, 0.0, 0.0), (4.0, 0.0, 1.0, 1.0)):
        with pytest.raises(ValueError):
            BoardDielectric(*arguments)


def test_the_panel_kernel_against_quadrature_and_its_own_far_form() -> None:
    # the self term of a square, <1/r> = 4 [ln(1 + sqrt 2) + (1 - sqrt 2) / 3] / p
    own = panel_potential((1, 1), PITCH, np.array([0.0]), np.array([1.0]))[0, 0] * PITCH
    assert own == pytest.approx(4.0 * (math.log(1.0 + math.sqrt(2.0)) + (1.0 - math.sqrt(2.0)) / 3.0), rel=1e-12)
    nodes, gauss = np.polynomial.legendre.leggauss(8)
    nodes, gauss = nodes / 2.0, gauss / 2.0
    for row, col, height in ((0, 2, 0.0), (1, 2, 0.5), (0, 0, 1.0), (3, 5, 2.0), (12, 9, 0.3)):
        table = panel_potential((row + 1, col + 1), PITCH, np.array([height * PITCH]), np.array([1.0]))[row, col] * PITCH
        x = col + nodes[:, None] - nodes[None, :]
        y = row + nodes[:, None] - nodes[None, :]
        w = gauss[:, None] * gauss[None, :]
        reference = np.einsum("ij,kl,ijkl->", w, w, 1.0 / np.sqrt(x[:, :, None, None] ** 2 + y[None, None] ** 2 + height**2))
        assert table == pytest.approx(reference, rel=1e-5 if height == 1.0 else 1e-6)
    for height in (0.0, 0.4, 5.0, 40.0):
        near = panel_potential((40, 40), PITCH, np.array([height * PITCH]), np.array([1.0]), near_radius_cells=30)
        usual = panel_potential((40, 40), PITCH, np.array([height * PITCH]), np.array([1.0]))
        np.testing.assert_allclose(usual, near, rtol=3e-7)


def test_the_operator_is_the_inductance_operator_over_mu_eps_pitch_squared_in_one_medium() -> None:
    shape, eps = (7, 11), 4.3
    thin = 0.05 * PITCH
    stackup = SheetStackup((SheetLayer("a", 0.0, thin), SheetLayer("b", 1.5 * PITCH, thin)))
    inductance = SheetInductanceOperator(shape, PITCH, stackup)
    potential = SheetPotentialOperator(shape, PITCH, [0.0, 1.5 * PITCH], BoardDielectric(eps))
    charge = np.random.default_rng(1).standard_normal((2, *shape))
    flux, _ = inductance.apply(charge, np.zeros_like(charge))
    expected = flux / (VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY * eps * PITCH**2)
    # the bars are 0.05 pitch thick where the panels have no thickness: 2 % of the self term
    np.testing.assert_allclose(potential.apply(charge), expected, atol=0.03 * np.abs(expected).max())
    thinner = SheetStackup((SheetLayer("a", 0.0, thin / 5), SheetLayer("b", 1.5 * PITCH, thin / 5)))
    flux, _ = SheetInductanceOperator(shape, PITCH, thinner, near_radius_cells=6).apply(charge, np.zeros_like(charge))
    closer = flux / (VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY * eps * PITCH**2)
    assert np.abs(potential.apply(charge) - closer).max() < 0.35 * np.abs(potential.apply(charge) - expected).max()


def test_the_operator_against_a_direct_sum_over_its_tables() -> None:
    shape, heights = (5, 6), [0.0, 0.2e-3, 0.235e-3]
    operator = SheetPotentialOperator(shape, PITCH, heights, BoardDielectric(4.3, 0.02, 0.0, 0.2e-3))
    charge = np.random.default_rng(2).standard_normal((2, 3, *shape))
    row, col = (a.reshape(-1) for a in np.indices(shape))
    for apply, tables in ((operator.apply, operator.tables), (operator.apply_loss, operator._loss_tables)):
        result = apply(charge)
        for a in range(3):
            direct = sum(
                np.einsum("ij,sj->si", tables[tuple(sorted((a, b)))][np.abs(row[:, None] - row), np.abs(col[:, None] - col)],
                          charge[:, b].reshape(2, -1))
                for b in range(3)
            )
            np.testing.assert_allclose(result[:, a].reshape(2, -1), direct, rtol=1e-9, atol=1e-12 * np.abs(direct).max())


def _strips(width: int, length: int, gap: float, *, pitch: float = PITCH, copper: float = COPPER, columns: int | None = None):
    stackup = SheetStackup((SheetLayer("F.Cu", gap + copper, copper), SheetLayer("B.Cu", 0.0, copper)))
    return SheetMesh((width, length), pitch, stackup, np.ones((2, width, length), dtype=bool))


def test_an_isolated_square_plate() -> None:
    # a square plate of side a in free space: 0.3667892 * 4 pi eps0 a (Read 1997)
    cells, side = 40, 8e-3
    stackup = SheetStackup((SheetLayer("F.Cu", 0.0, 1e-9),))
    mesh = SheetMesh((cells, cells), side / cells, stackup, np.ones((1, cells, cells), dtype=bool))
    # the plate's two faces coincide here, so the charge has to be one sheet: a foil thin against the cell
    result = capacitance_matrix(mesh, BoardDielectric())
    exact = 0.3667892 * 4.0 * math.pi * VACUUM_PERMITTIVITY * side
    assert result.c_f[0, 0] == pytest.approx(exact, rel=0.01)
    assert result.c_f[0, 0] < exact                                             # Galerkin: from below


def _microstrip_c(width: float, height: float, eps: float) -> float:
    """Hammerstad and Jensen (1980): a strip without thickness over a ground, F/m."""
    u = width / height
    f = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    impedance = math.sqrt(VACUUM_PERMEABILITY / VACUUM_PERMITTIVITY) / (2.0 * math.pi) * math.log(f / u + math.sqrt(1.0 + 4.0 / u**2))
    a = 1.0 + math.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432)) / 49.0 + math.log(1.0 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((eps - 0.9) / (eps + 3.0)) ** 0.053
    effective = (eps + 1.0) / 2.0 + (eps - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)
    return effective / (299_792_458.0 * impedance)


@pytest.mark.parametrize("eps", [1.0, 4.3])
def test_a_strip_pair_on_a_slab_is_a_microstrip_and_its_mirror_image(eps: float) -> None:
    gap, width = 1.5e-3, 24
    pair = []
    for length in (100, 200):
        mesh = _strips(width, length, gap, copper=1e-7)
        slab = BoardDielectric.between_outer_copper(mesh.stackup, eps)
        assert slab.top_z_m - slab.bottom_z_m == pytest.approx(gap)
        pair.append(capacitance_matrix(mesh, slab).isolated().between("conductor0", "conductor1"))
    per_metre = (pair[1] - pair[0]) / (100 * PITCH)
    reference = 0.5 * _microstrip_c(width * PITCH, 0.5 * gap, eps)
    assert per_metre == pytest.approx(reference, rel=0.012)
    assert per_metre < reference


def test_finer_charge_cells_and_the_limit_they_run_to() -> None:
    gap, width, eps = 1.5e-3, 6, 4.3                      # 1.2 mm wide at 0.2 mm: a coarse strip
    reference = 0.5 * _microstrip_c(width * PITCH, 0.5 * gap, eps)
    meshes = [_strips(width, length, gap, copper=1e-7) for length in (60, 120)]
    slab = BoardDielectric.between_outer_copper(meshes[0].stackup, eps)

    def per_metre(**options) -> float:
        short, long = (capacitance_matrix(m, slab, **options).isolated().between("conductor0", "conductor1") for m in meshes)
        return (long - short) / (60 * PITCH)

    error = [per_metre(refinement=r) / reference - 1.0 for r in (1, 2, 4)]
    assert error[0] < error[1] < error[2] < 0.0
    assert 0.4 < error[1] / error[0] < 0.65                                      # first order in the cell
    limit = per_metre(extrapolate=True) / reference - 1.0
    assert abs(limit) < 0.35 * abs(error[1])
    whole = capacitance_matrix(meshes[0], slab, refinement=2, keep_charge=True)
    assert len(whole.charge) == 4 * len(capacitance_matrix(meshes[0], slab, keep_charge=True).charge)
    for options in ({"refinement": 0}, {"extrapolate": True, "keep_charge": True}):
        with pytest.raises(ValueError):
            capacitance_matrix(meshes[0], slab, **options)


def test_the_charge_is_on_the_faces_however_the_foil_is_cut() -> None:
    gap, copper, eps = 0.2e-3, 71e-6, 4.3
    layers = {}
    for name, cut in (
        ("whole", lambda z: None),
        ("filaments", lambda z: graded_filaments(copper, z, 30e6)),
        ("faces", lambda z: face_sheets(copper, z, 30e6)),
    ):
        stack = []
        for foil, z in (("F.Cu", gap + copper), ("B.Cu", 0.0)):
            stack += [SheetLayer(foil, z, copper)] if cut(z) is None else list(cut(z).layers(foil, 1.724e-8))
        layers[name] = SheetStackup(tuple(stack))
    values = {}
    for name, stackup in layers.items():
        faces = foil_faces(stackup)
        np.testing.assert_allclose([(f.bottom_z_m, f.top_z_m) for f in faces],
                                   [(gap + copper / 2, gap + 1.5 * copper), (-copper / 2, copper / 2)], atol=1e-12)
        mesh = SheetMesh((10, 20), PITCH, stackup, np.ones((len(stackup), 10, 20), dtype=bool))
        cells = ChargeCells.of_mesh(mesh)
        assert len(cells.sheet_z_m) == 4 and len(cells.cells) == 4 * 200
        if name == "whole":
            values[name] = capacitance_matrix(mesh, BoardDielectric(eps)).c_f
        else:                                          # a filament's nodes are joined by links the mesh is not given here
            operator = SheetPotentialOperator(mesh.shape, PITCH, cells.sheet_z_m, BoardDielectric(eps))
            whole = SheetPotentialOperator(mesh.shape, PITCH, ChargeCells.of_mesh(
                SheetMesh((10, 20), PITCH, layers["whole"], np.ones((2, 10, 20), dtype=bool))).sheet_z_m, BoardDielectric(eps))
            for key, table in operator.tables.items():
                np.testing.assert_allclose(table, whole.tables[key], rtol=1e-9)
    area = 200 * PITCH**2
    parallel_plate = VACUUM_PERMITTIVITY * eps * area / gap
    # the plates face each other over the gap between the faces, 0.2 mm, not over the 0.271 mm between the middles
    assert -values["whole"][0, 1] > parallel_plate


def test_the_loss_of_the_dielectric() -> None:
    mesh = _strips(10, 20, 0.2e-3)
    everywhere = capacitance_matrix(mesh, BoardDielectric(4.3, 0.02))
    np.testing.assert_allclose(everywhere.loss_f, 0.02 * everywhere.c_f, rtol=1e-6)          # one medium: tan delta itself
    slab = BoardDielectric.between_outer_copper(mesh.stackup, 4.3, 0.02)
    laminate = capacitance_matrix(mesh, slab).isolated()
    share = laminate.loss_f[0, 0] / laminate.c_f[0, 0]
    assert 0.9 * 0.02 < share < 0.02                                                        # part of the field is in the air
    step = 1e-4
    up, down = (capacitance_matrix(mesh, BoardDielectric(4.3 * (1 + s), 0.0, slab.bottom_z_m, slab.top_z_m)).c_f for s in (step, -step))
    lossy = capacitance_matrix(mesh, slab).loss_f
    np.testing.assert_allclose(lossy, 0.02 * (up - down) / (2 * step), rtol=1e-4)            # eps dC/deps tan delta
    assert np.all(capacitance_matrix(mesh, BoardDielectric(4.3)).loss_f == 0.0)


def _three_traces():
    """Aggressor and victim beside each other over a plane, and an island nobody drives between them."""
    stackup = SheetStackup((SheetLayer("F.Cu", 0.235e-3, COPPER), SheetLayer("B.Cu", 0.0, COPPER)))
    occupancy = np.zeros((2, 16, 24), dtype=bool)
    occupancy[1] = True
    occupancy[0, 1:5, 2:22] = occupancy[0, 7:9, 2:22] = occupancy[0, 11:15, 2:22] = True
    return stackup, occupancy


def test_several_conductors_and_a_floating_island() -> None:
    stackup, occupancy = _three_traces()
    mesh = SheetMesh(occupancy.shape[1:], PITCH, stackup, occupancy)
    slab = BoardDielectric.between_outer_copper(stackup, 4.3)
    # the charges are first order in what the solve leaves, the matrix second
    whole = capacitance_matrix(mesh, slab, keep_charge=True, tolerance=1e-12).named(("aggressor", "island", "victim", "plane"))
    assert np.all(np.diag(whole.c_f) > 0.0)
    assert np.all(whole.c_f[~np.eye(4, dtype=bool)] < 0.0)
    assert np.all(whole.c_f.sum(axis=1) > 0.0)                                              # some field lines end at infinity
    assert np.linalg.eigvalsh(whole.c_f).min() > 0.0
    places = ChargeCells.of_mesh(mesh)
    owner = whole.node_conductor[places.node]
    np.testing.assert_allclose([[whole.charge[owner == i, j].sum() for j in range(4)] for i in range(4)], whole.c_f, rtol=3e-7)
    # floating: solve for the island's potential by hand
    left = whole.floating(["island"])
    potentials = np.array([1.0, 0.0, 0.0, 0.0])
    potentials[1] = -whole.c_f[1] @ potentials / whole.c_f[1, 1]
    np.testing.assert_allclose(left.c_f[:, 0], (whole.c_f @ potentials)[[0, 2, 3]], rtol=1e-9)
    assert left.names == ("aggressor", "victim", "plane")
    assert left.between("aggressor", "victim") > whole.between("aggressor", "victim")        # the island hands the field on
    # isolated: no net charge whatever the potentials, and a common potential does nothing
    alone = whole.isolated()
    np.testing.assert_allclose(alone.c_f.sum(axis=0), 0.0, atol=1e-10 * np.abs(alone.c_f).max())
    np.testing.assert_allclose(alone.c_f.sum(axis=1), 0.0, atol=1e-10 * np.abs(alone.c_f).max())
    with pytest.raises(ValueError, match="not conductors"):
        whole.floating(["nobody"])
    with pytest.raises(ValueError, match="has to be left"):
        whole.floating(whole.names)


@pytest.mark.parametrize("refinement", [1, 2])
def test_a_four_layer_stack_against_a_dense_solve(refinement: int) -> None:
    # eight charge sheets, the pairs of a foil 35 um apart under 0.25 mm cells: a local inverse of P,
    # symmetrised, is indefinite here and conjugate gradients break down on it
    pitch = 0.25e-3
    stackup = SheetStackup(tuple(SheetLayer(n, z, COPPER) for n, z in (("F.Cu", 0.0), ("In1.Cu", -0.2e-3), ("In2.Cu", -1.4e-3), ("B.Cu", -1.6e-3))))
    occupancy = np.ones((4, 9, 11), dtype=bool)
    occupancy[0, :, 5] = occupancy[2, 4] = False
    mesh = SheetMesh((9, 11), pitch, stackup, occupancy)
    slab = BoardDielectric.between_outer_copper(stackup, 4.3)
    result = capacitance_matrix(mesh, slab, refinement=refinement)
    assert len(result.names) == 6 and result.iterations < 60
    places = ChargeCells.of_mesh(mesh, refinement)
    operator = SheetPotentialOperator((9 * refinement, 11 * refinement), pitch / refinement, places.sheet_z_m, slab)
    sheet, row, col = places.cells.T
    dense = np.empty((len(sheet), len(sheet)))
    for (a, b), table in operator.tables.items():
        for i, j in {(a, b), (b, a)}:
            on, to = np.flatnonzero(sheet == i), np.flatnonzero(sheet == j)
            dense[np.ix_(on, to)] = table[np.abs(row[on][:, None] - row[to]), np.abs(col[on][:, None] - col[to])]
    assert np.linalg.eigvalsh(dense).min() > 0.0
    held = (result.node_conductor[places.node][:, None] == np.arange(6)).astype(float)
    np.testing.assert_allclose(result.c_f, held.T @ np.linalg.solve(dense, held), rtol=1e-6, atol=1e-9 * result.c_f.max())


def test_a_via_makes_two_pieces_one_conductor_and_a_region_keeps_them_apart() -> None:
    stackup, occupancy = _three_traces()
    slab = BoardDielectric.between_outer_copper(stackup, 4.3)
    apart = capacitance_matrix(SheetMesh(occupancy.shape[1:], PITCH, stackup, occupancy), slab)
    joined = capacitance_matrix(
        SheetMesh(occupancy.shape[1:], PITCH, stackup, occupancy, vias=(ViaBranch(12, 5, 1, 0, 1e-3),)), slab)
    assert len(apart.names) == 4 and len(joined.names) == 3
    merge = np.zeros((4, 3))
    merge[[0, 1, 2, 3], [0, 1, 2, 2]] = 1.0
    np.testing.assert_allclose(joined.c_f, merge.T @ apart.c_f @ merge, rtol=3e-7)
    region = np.ones(occupancy.shape, dtype=np.int64)
    region[1, :, 12:] = 2
    split = capacitance_matrix(SheetMesh(occupancy.shape[1:], PITCH, stackup, occupancy, region=region), slab)
    assert len(split.names) == 5


def test_the_operator_and_its_reference_give_the_same_potentials() -> None:
    shape, heights = (7, 5), [0.0, 0.2e-3, 0.235e-3]
    slab = BoardDielectric(4.3, 0.02, 0.0, 0.2e-3)
    native = SheetPotentialOperator(shape, PITCH, heights, slab)
    with backend.use_reference():
        reference = SheetPotentialOperator(shape, PITCH, heights, slab)
    rng = np.random.default_rng(5)
    for lead in ((), (1,), (3,), (2, 2)):                       # odd and even counts of sets: the core takes pairs
        charge = rng.standard_normal((*lead, 3, *shape))
        for ours, theirs in ((native.apply, reference.apply), (native.apply_loss, reference.apply_loss)):
            field = ours(charge)
            assert field.shape == charge.shape
            np.testing.assert_allclose(field, theirs(charge), rtol=1e-10, atol=1e-12 * np.abs(field).max())


def test_the_matrix_is_the_same_without_the_core() -> None:
    stackup, occupancy = _three_traces()
    slab = BoardDielectric.between_outer_copper(stackup, 4.3, 0.02)
    mesh = SheetMesh(occupancy.shape[1:], PITCH, stackup, occupancy)
    # Converged well past the default: the single-precision preconditioner turns round-off, a platform's own, into
    # other steps.  At 1e-8 those move the loss, first order in the charges, by up to 4e-6; here by 1e-7.
    ours = capacitance_matrix(mesh, slab, extrapolate=True, tolerance=1e-12)
    with backend.use_reference():
        reference = capacitance_matrix(mesh, slab, extrapolate=True, tolerance=1e-12)
    assert abs(ours.iterations - reference.iterations) <= 1
    for a, b, bound in ((ours.c_f, reference.c_f, 1e-10), (ours.loss_f, reference.loss_f, 1e-6)):
        size = np.sqrt(np.diag(b))
        assert (np.abs(a - b) <= bound * np.outer(size, size)).all()


def _scattered(mesh: SheetMesh, columns: int) -> np.ndarray:
    return np.random.default_rng(7).random((mesh.node_count, columns))


def test_dependent_distributions_do_not_break_the_block_down() -> None:
    stackup, occupancy = _three_traces()
    slab = BoardDielectric.between_outer_copper(stackup, 4.3, 0.02)
    mesh = SheetMesh(occupancy.shape[1:], PITCH, stackup, occupancy)
    a, b = _scattered(mesh, 2).T
    # one twice, a sum of two others, one at zero, one far smaller than the rest
    of = np.array([[1, 0], [1, 0], [0, 1], [1, 1], [0, 0], [0, 1e-9]], dtype=np.float64)
    for extrapolate in (False, True):
        pair = capacitance_matrix(mesh, slab, potentials=np.stack([a, b], axis=1), extrapolate=extrapolate, tolerance=1e-10)
        all_six = capacitance_matrix(mesh, slab, potentials=np.stack([a, b], axis=1) @ of.T, extrapolate=extrapolate, tolerance=1e-10)
        size = np.sqrt(np.diag(of @ pair.c_f @ of.T))
        assert (np.abs(all_six.c_f - of @ pair.c_f @ of.T) <= 1e-8 * np.outer(size, size)).all()
        assert all_six.residual < 1e-3


def test_more_distributions_than_one_block_and_a_coarse_start_change_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    stackup, occupancy = _three_traces()
    slab = BoardDielectric.between_outer_copper(stackup, 4.3, 0.02)
    mesh = SheetMesh(occupancy.shape[1:], PITCH, stackup, occupancy)
    potentials = _scattered(mesh, 7)
    coarse, fine = (capacitance_matrix(mesh, slab, potentials=potentials, refinement=r, tolerance=1e-11) for r in (1, 2))
    both = capacitance_matrix(mesh, slab, potentials=potentials, extrapolate=True, tolerance=1e-11)      # the finer from the coarser
    np.testing.assert_allclose(both.c_f, 2.0 * fine.c_f - coarse.c_f, rtol=1e-9)
    np.testing.assert_allclose(both.loss_f, 2.0 * fine.loss_f - coarse.loss_f, rtol=1e-4)
    monkeypatch.setattr(sheet_capacitance, "_BLOCK_COLUMNS", 3)
    np.testing.assert_allclose(capacitance_matrix(mesh, slab, potentials=potentials, tolerance=1e-11).c_f, coarse.c_f, rtol=1e-9)


def test_the_solve_ends_within_its_tolerance_of_the_matrix() -> None:
    stackup, occupancy = _three_traces()
    slab = BoardDielectric.between_outer_copper(stackup, 4.3)
    mesh = SheetMesh(occupancy.shape[1:], PITCH, stackup, occupancy)
    for potentials in (None, _scattered(mesh, 5)):
        converged = capacitance_matrix(mesh, slab, potentials=potentials, tolerance=1e-12)
        size = np.sqrt(np.diag(converged.c_f))
        steps = []
        for tolerance in (1e-2, 1e-4, 1e-6, 1e-8):
            result = capacitance_matrix(mesh, slab, potentials=potentials, tolerance=tolerance)
            assert (np.abs(result.c_f - converged.c_f) <= tolerance * np.outer(size, size)).all()
            steps.append(result.iterations)
        assert steps == sorted(steps) and steps[-1] < 20


def test_what_the_capacitance_refuses() -> None:
    from electrical.matrix_free_mpir_fem.grid import TensorGrid

    stackup = SheetStackup((SheetLayer("F.Cu", 0.0, COPPER),))
    graded = SheetMesh((2, 2), None, stackup, np.ones((1, 2, 2), dtype=bool), grid=TensorGrid(np.array([0.0, 1e-4, 3e-4]), np.array([0.0, 1e-4, 2e-4])))
    with pytest.raises(ValueError, match="uniform grid"):
        capacitance_matrix(graded, BoardDielectric())
    with pytest.raises(ValueError, match="how thick"):
        BoardDielectric.between_outer_copper(stackup, 4.3)
    mesh = _strips(4, 6, 0.2e-3)
    with pytest.raises(RuntimeError, match="stopped at a residual"):
        capacitance_matrix(mesh, BoardDielectric(4.3), max_iterations=1)
    with pytest.raises(ValueError, match="not of this mesh"):
        capacitance_matrix(mesh, BoardDielectric(4.3), operator=SheetPotentialOperator((4, 6), PITCH, [0.0], BoardDielectric(4.3)))
