"""The dielectric a KiCad board's stackup states."""

from __future__ import annotations

from dataclasses import replace

import pytest

from geometry.cad_import import dielectric_from_kicad_stackup, layers_from_kicad_stackup, read_kicad_stackup

BOARD = """(kicad_pcb
  (setup
    (stackup
      (layer "F.SilkS" (type "Top Silk Screen"))
      (layer "F.Mask" (type "Top Solder Mask") (thickness 0.01) (epsilon_r 3.3) (loss_tangent 0))
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "prepreg") (thickness 0.2) (material "FR4") (epsilon_r 4.0) (loss_tangent 0.01))
      (layer "In1.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 2" (type "core") (thickness 0.9) (material "FR4") {core})
      (layer "B.Cu" (type "copper") (thickness 0.035))
      (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01) (epsilon_r 3.3) (loss_tangent 0))
    )
  )
)"""


def _entries(tmp_path, core: str):
    board = tmp_path / "b.kicad_pcb"
    board.write_text(BOARD.replace("{core}", core), encoding="utf-8")
    return read_kicad_stackup(board)


def test_the_laminate_layer_by_layer(tmp_path) -> None:
    entries = _entries(tmp_path, "(epsilon_r 4.5) (loss_tangent 0.02)")
    assert [(e.relative_permittivity, e.loss_tangent) for e in entries if e.type in ("core", "prepreg")] == [(4.0, 0.01), (4.5, 0.02)]
    assert entries[2].relative_permittivity is None
    laminate = dielectric_from_kicad_stackup(entries)
    # the prepreg's resin fills the inner copper's height, the core does not
    assert laminate.layers == (pytest.approx((4.5, 0.02, 0.9)), pytest.approx((4.0, 0.01, 0.235)))
    series = 0.235 / 4.0, 0.9 / 4.5
    assert laminate.relative_permittivity == pytest.approx(1.135 / sum(series))
    assert laminate.loss_tangent == pytest.approx((series[0] * 0.01 + series[1] * 0.02) / sum(series))
    assert laminate.permittivity_spread == pytest.approx(1.0 - 4.0 / laminate.relative_permittivity)
    layers = layers_from_kicad_stackup(entries)[0]
    assert len(layers) == 3
    # between the outer copper layers, as the problem's own layers place them
    assert sum(item["thickness_mm"] for item in laminate.as_mapping()["layers"]) == pytest.approx(
        layers[-1].bottom_z_mm - layers[0].bottom_z_mm - layers[0].thickness_mm)


def test_copper_between_two_of_a_kind_is_halved(tmp_path) -> None:
    entries = _entries(tmp_path, "(epsilon_r 4.5) (loss_tangent 0.02)")
    alike = [replace(e, type="prepreg") if e.type == "core" else e for e in entries]
    assert [height for _, _, height in dielectric_from_kicad_stackup(alike).layers] == pytest.approx([0.9175, 0.2175])


def test_a_laminate_without_a_permittivity_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="dielectric 2"):
        dielectric_from_kicad_stackup(_entries(tmp_path, ""))
    with pytest.raises(ValueError, match="two copper layers"):
        dielectric_from_kicad_stackup(_entries(tmp_path, "(epsilon_r 4.5)")[:4])
    stated = _entries(tmp_path, "(epsilon_r 4.5)")
    with pytest.raises(ValueError, match="beside In1.Cu"):
        dielectric_from_kicad_stackup([e for e in stated if e.name != "dielectric 1"])
