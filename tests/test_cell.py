import math

import pytest

from os_optics_lc import EPSILON_0, Cauchy, Cell, DriveMap, Layer, freedericksz_threshold_v

from conftest import negative_material, positive_material


def test_cauchy_index():
    assert Cauchy(1.5, 0.01, 0.001).index(500.0) == pytest.approx(1.5 + 0.01 / 0.25 + 0.001 / 0.0625)


def test_mode_needs_matching_anisotropy_and_pretilt():
    with pytest.raises(ValueError, match="positive dielectric"):
        Cell(negative_material(), 3.0, "ECB", 2.0)
    with pytest.raises(ValueError, match="negative dielectric"):
        Cell(positive_material(), 3.0, "VA", 88.0)
    with pytest.raises(ValueError, match="pretilt"):
        Cell(positive_material(), 3.0, "ECB", 60.0)
    with pytest.raises(ValueError, match="pretilt"):
        Cell(negative_material(), 3.0, "VA", 10.0)
    with pytest.raises(ValueError, match="mirror_reflectance"):
        Cell(positive_material(), 3.0, mirror_reflectance=1.2)
    with pytest.raises(ValueError, match="index"):
        Layer(0.0, 1.0)


def test_threshold_formula():
    mat = positive_material()
    expected = math.pi * math.sqrt(12e-12 / (EPSILON_0 * 10.0))
    assert freedericksz_threshold_v(mat, "ECB") == pytest.approx(expected, rel=1e-15)
    neg = negative_material()
    assert freedericksz_threshold_v(neg, "VA") == pytest.approx(math.pi * math.sqrt(16e-12 / (EPSILON_0 * 4.0)))


def test_drive_maps():
    linear = DriveMap.linear(256, 0.5, 5.0)
    assert linear.levels == 256 and linear.voltage(0) == 0.5 and linear.voltage(255) == 5.0
    assert linear.voltage(51) == pytest.approx(0.5 + 4.5 * 51 / 255)
    table = DriveMap.table([0.0, 1.0, 3.0])
    assert table.voltage(2) == 3.0 and table.kind == "TABLE"
    with pytest.raises(ValueError):
        table.voltage(3)
    with pytest.raises(ValueError):
        DriveMap.table([1.0])
    with pytest.raises(ValueError):
        DriveMap.table([-1.0, 1.0])
