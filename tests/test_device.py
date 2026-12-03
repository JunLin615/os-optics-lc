"""Uniform gray levels (look-up tables) and pixel patterns."""

import dataclasses
import math

import numpy as np
import pytest

from os_optics_lc import DriveMap, Incident, lookup_table, pattern_field, reflect

WAVELENGTH = 633.0


@pytest.mark.parametrize("method", ["jones", "berreman"])
def test_uniform_gray_ecb(ecb_cell, drive, method):
    table = lookup_table(ecb_cell, drive, WAVELENGTH, method=method, incident=Incident((1, 1)))
    above = table.voltages_v > 1.2 * ecb_cell.threshold_v
    # The extraordinary index falls as the director tilts up: phase decreases with voltage (strictly above threshold).
    assert np.all(np.diff(table.phase_rad) <= 1e-12)
    assert np.all(np.diff(table.phase_rad[above]) < 0)
    assert table.stroke_rad < -math.pi
    # The orthogonal (ordinary) axis is not modulated: constant phase and amplitude, no coupling.
    assert np.ptp(table.orthogonal_phase_rad) < 1e-9
    assert np.allclose(table.orthogonal_amplitude, 1.0, atol=1e-12)
    assert np.all(table.cross_amplitude < 1e-12)
    # Ideal mirror, lossless layer: every level reflects all the power (45 deg input mixes both axes).
    assert np.allclose(table.power_ratio, 1.0, atol=1e-12)


def test_uniform_gray_va(va_cell, drive):
    table = lookup_table(va_cell, drive, WAVELENGTH)
    above = table.voltages_v > 1.2 * va_cell.threshold_v
    # A VA director falls from the normal: the modulated-axis phase rises with voltage.
    assert np.all(np.diff(table.phase_rad) >= -1e-12)
    assert np.all(np.diff(table.phase_rad[above]) > 0)
    assert table.stroke_rad > math.pi
    assert np.ptp(table.orthogonal_phase_rad) < 1e-9
    assert np.allclose(table.power_ratio, 1.0, atol=1e-12)


def test_modulated_axis_input_stays_polarized_along_it(ecb_cell, drive):
    cell = dataclasses.replace(ecb_cell, alignment_azimuth_deg=30.0)
    table = lookup_table(cell, drive, WAVELENGTH)  # default incident: along the modulated axis
    a = np.array([math.cos(math.radians(30)), math.sin(math.radians(30))])
    out = table.jones @ a
    assert np.allclose(np.abs(out @ np.array([-a[1], a[0]])), 0.0, atol=1e-12)
    assert np.allclose(np.angle(out @ a), np.angle(np.exp(1j * table.phase_rad)), atol=1e-12)


def _blazed_levels(rows: int, columns: int, period: int, levels: int) -> np.ndarray:
    ramp = (np.arange(columns) % period) * (levels - 1) // (period - 1)
    return np.tile(ramp, (rows, 1)).astype(np.int64)


@pytest.mark.parametrize("method", ["jones", "berreman"])
def test_phase_grating_pixels_equal_per_level_reflections(ecb_cell, drive, method):
    pattern = _blazed_levels(4, 16, 8, drive.levels)
    yy, xx = np.mgrid[0:4, 0:16]
    gauss = np.exp(-((xx - 7.5) ** 2 + (yy - 1.5) ** 2) / 20.0)
    incident = np.stack([gauss * 0.8, gauss * 0.6j], axis=-1)
    result = pattern_field(ecb_cell, drive, pattern, incident, WAVELENGTH, method=method)
    assert result.field.shape == (4, 16, 2)
    assert set(result.levels.tolist()) == set(np.unique(pattern).tolist())
    for (r, c), level in np.ndenumerate(pattern):
        single = reflect(ecb_cell, WAVELENGTH, voltage_v=drive.voltage(level), incident=tuple(incident[r, c]),
                         method=method)
        # independent director solves agree to the solver tolerance
        assert np.allclose(result.field[r, c], single.field, atol=1e-9)


def test_a_per_pixel_incident_array_states_its_own_power(ecb_cell, drive):
    # The table of a per-pixel incident array is for a plane wave along the modulated axis (not for an unrelated
    # x-polarized wave); the pattern's own reflected / incident power is PatternField.power_ratio.
    cell = dataclasses.replace(ecb_cell, alignment_azimuth_deg=30.0, mirror_reflectance=0.81)
    pattern = _blazed_levels(3, 5, 5, drive.levels)
    incident = np.zeros((3, 5, 2), dtype=complex)
    incident[..., 0], incident[..., 1] = 0.8, 0.6j
    result = pattern_field(cell, drive, pattern, incident, WAVELENGTH)
    a = math.radians(30.0)
    assert result.table.incident.jones == pytest.approx((math.cos(a), math.sin(a)))
    assert np.allclose(result.table.power_ratio, 0.81, atol=1e-12)  # lossless layer on the mirror
    assert result.power_ratio == pytest.approx(0.81, rel=1e-12)
    assert np.array_equal(result.incident, incident)
    for phase_reference in ("MIRROR", "ORTHOGONAL"):
        uniform = pattern_field(cell, drive, pattern, (0.8, 0.6j), WAVELENGTH, phase_reference=phase_reference)
        assert uniform.table.incident.jones == pytest.approx((0.8, 0.6j))
        assert uniform.power_ratio == pytest.approx(0.81, rel=1e-12)
    oblique = pattern_field(cell, drive, pattern, Incident((1, 0), polar_deg=10.0), WAVELENGTH, method="berreman")
    with pytest.raises(ValueError, match="normal incidence"):
        oblique.power_ratio


def test_orthogonal_reference_removes_the_orthogonal_phase(ecb_cell, drive):
    pattern = _blazed_levels(2, 8, 4, drive.levels)
    mirror = pattern_field(ecb_cell, drive, pattern, (1, 1j), WAVELENGTH)
    ortho = pattern_field(ecb_cell, drive, pattern, (1, 1j), WAVELENGTH, phase_reference="ORTHOGONAL")
    phase_b = mirror.table.orthogonal_phase_rad[0]
    assert np.allclose(ortho.field, mirror.field * np.exp(-1j * phase_b), atol=1e-12)
    # orthogonal (y) component is now the unmodulated real reflection
    assert np.allclose(ortho.field[..., 1], 1j, atol=1e-12)


def test_pattern_arguments(ecb_cell, drive):
    with pytest.raises(ValueError, match="no entry|level"):
        pattern_field(ecb_cell, drive, np.full((2, 2), drive.levels), (1, 0), WAVELENGTH)
    with pytest.raises(ValueError, match="integer"):
        pattern_field(ecb_cell, drive, np.full((2, 2), 0.5), (1, 0), WAVELENGTH)
    with pytest.raises(ValueError, match="shape"):
        pattern_field(ecb_cell, drive, np.zeros((2, 2), dtype=int), np.ones((3, 2, 2)), WAVELENGTH)
    table = lookup_table(ecb_cell, DriveMap.table([0.0, 2.0, 4.0]), WAVELENGTH, levels=[2, 0])
    assert table.levels.tolist() == [0, 2] and table.voltages_v.tolist() == [0.0, 4.0]
