"""What the CUDA sheet solve lays out on the host: checked without a device."""

from __future__ import annotations

import numpy as np

from electrical.sheet_peec import SheetLayer, SheetMesh, SheetStackup, ViaBranch
from electrical.sheet_peec.sheet_cuda import _embedded, cufft_length


def test_the_transform_length_is_even_long_enough_and_of_small_factors() -> None:
    assert [cufft_length(n) for n in (1, 8, 11, 43, 215, 477)] == [2, 16, 24, 90, 432, 960]
    for cells in range(1, 400):
        length = cufft_length(cells)
        assert length % 2 == 0 and length >= 2 * cells
        for factor in (2, 3, 5, 7):
            while length % factor == 0:
                length //= factor
        assert length == 1


def test_a_table_on_a_longer_transform_convolves_the_same() -> None:
    rng = np.random.default_rng(1)
    rows, cols = 11, 13
    table = rng.standard_normal((2 * rows, 2 * cols))
    charges = rng.standard_normal((rows, cols))

    def convolved(kernel: np.ndarray) -> np.ndarray:
        shape = kernel.shape
        return np.fft.irfft2(np.fft.rfft2(kernel) * np.fft.rfft2(charges, s=shape), s=shape)[:rows, :cols]

    padded = (cufft_length(rows), cufft_length(cols))
    assert padded != table.shape
    assert np.allclose(convolved(_embedded(table, (rows, cols), padded)), convolved(table), rtol=0.0, atol=1e-12)
    assert _embedded(table, (rows, cols), table.shape) is table


def test_the_mesh_reads_its_vertical_levels_off_its_branches_once() -> None:
    stackup = SheetStackup(tuple(SheetLayer(name, z * 1e-3, 35e-6, 1.7e-8) for name, z in (("a", 1.0), ("b", 0.5), ("c", 0.0))))
    vias = (ViaBranch(1, 1, 2, 1, 1e-3), ViaBranch(0, 0, 1, 0, 1e-3), ViaBranch(2, 2, 2, 1, 1e-3))
    mesh = SheetMesh((3, 4), 1e-4, stackup, np.ones((3, 3, 4), dtype=bool), vias=vias)
    assert mesh.vertical_levels == tuple(dict.fromkeys((via.lower_layer, via.upper_layer) for via in mesh.via_branches))
    assert set(mesh.vertical_levels) == {(2, 1), (1, 0)}
    assert mesh.vertical_levels is mesh.vertical_levels
