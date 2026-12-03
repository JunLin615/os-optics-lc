"""Reflective round trip: analytic limits, an independent oblique-incidence closed form, power, conventions."""

import cmath
import dataclasses
import math

import numpy as np
import pytest

from os_optics_lc import Cell, Incident, Layer, reflect, solve_director

from conftest import negative_material, positive_material

WAVELENGTH = 532.0


def k0():
    return 2 * math.pi / (WAVELENGTH * 1e-3)


@pytest.mark.parametrize("gap_um", [3.0, 0.2])
def test_undeformed_cell_is_the_analytic_retarder(gap_um):
    # Ideal limit (no tilt gradient, homogeneous alignment): R_aa = exp(i 2 k0 n_e d), R_bb = exp(i 2 k0 n_o d).
    cell = Cell(positive_material(), gap_um, "ECB", 0.0)
    n_o, n_e = cell.material.indices(WAVELENGTH)
    result = reflect(cell, WAVELENGTH, voltage_v=0.0, method="jones")
    assert result.phase_rad == pytest.approx(2 * k0() * n_e * gap_um, rel=1e-13)
    assert result.orthogonal_phase_rad == pytest.approx(2 * k0() * n_o * gap_um, rel=1e-13)
    assert result.retardance_rad == pytest.approx(2 * k0() * (n_e - n_o) * gap_um, rel=1e-12)
    assert result.amplitude == pytest.approx(1, abs=1e-15) and result.cross_amplitude < 1e-15


def test_berreman_index_matched_slab_is_the_analytic_phase():
    cell = Cell(positive_material(), 3.0, "ECB", 0.0)
    n_o, n_e = cell.material.indices(WAVELENGTH)
    matched_e = dataclasses.replace(cell, incident_index=n_e)
    assert reflect(matched_e, WAVELENGTH, voltage_v=0.0, method="berreman").phase_rad == pytest.approx(
        2 * k0() * n_e * 3.0, abs=1e-9)
    matched_o = reflect(cell, WAVELENGTH, voltage_v=0.0, method="berreman")  # default: matched to n_o
    assert matched_o.orthogonal_phase_rad == pytest.approx(2 * k0() * n_o * 3.0, abs=1e-9)


def _slab_on_mirror(y_layer: complex, q_layer: float, y_incident: float, thickness_um: float) -> complex:
    """Closed form for one homogeneous layer on a perfect conductor (tangential-field reflection normalized to a
    conductor at the top): input admittance Y_in = -i Y cot(k0 q d), R = -(Y_i + Y_in) / (Y_i - Y_in)."""

    y_in = -1j * y_layer / cmath.tan(k0() * q_layer * thickness_um)
    return -(y_incident + y_in) / (y_incident - y_in)


@pytest.mark.parametrize("polar_deg", [0.0, 8.0, 25.0])
def test_berreman_oblique_uniaxial_slab_matches_the_closed_form(polar_deg):
    # Director along +X (in the plane of incidence), air above (strong Fabry-Perot), p -> x, s -> y.
    cell = Cell(positive_material(), 2.7, "ECB", 0.0, incident_index=1.0)
    n_o, n_e = cell.material.indices(WAVELENGTH)
    xi = math.sin(math.radians(polar_deg))
    q_i = math.sqrt(1 - xi * xi)
    q_p = n_e * math.sqrt(1 - xi * xi / (n_o * n_o))  # TM with eps_xx = n_e^2, eps_zz = n_o^2
    q_s = math.sqrt(n_o * n_o - xi * xi)
    r_p = _slab_on_mirror(n_e * n_e / q_p, q_p, 1 / q_i, 2.7)
    r_s = _slab_on_mirror(q_s, q_s, q_i, 2.7)
    result = reflect(cell, WAVELENGTH, voltage_v=0.0, incident=Incident((1, 0), polar_deg, 0.0), method="berreman")
    assert result.jones_matrix[0, 0] == pytest.approx(r_p, abs=1e-10)
    assert result.jones_matrix[1, 1] == pytest.approx(r_s, abs=1e-10)
    assert abs(result.jones_matrix[0, 1]) < 1e-12 and abs(result.jones_matrix[1, 0]) < 1e-12


@pytest.mark.parametrize(
    "incident",
    [Incident((1, 0)), Incident((0.6, 0.8j)), Incident((0.3, 1j), 5.0, 70.0), Incident((1, -1), 10.0, 200.0)],
)
@pytest.mark.parametrize("method", ["jones", "berreman"])
def test_ideal_mirror_conserves_power(ecb_cell, incident, method):
    cell = dataclasses.replace(ecb_cell, alignment_azimuth_deg=30.0, incident_index=1.0)
    if method == "jones" and incident.polar_deg:
        with pytest.raises(ValueError, match="normal-incidence"):
            reflect(cell, WAVELENGTH, voltage_v=2.0, incident=incident, method=method)
        return
    result = reflect(cell, WAVELENGTH, voltage_v=2.0, incident=incident, method=method)
    assert result.power_ratio == pytest.approx(1.0, abs=1e-12)
    if incident.polar_deg == 0:
        m = result.jones_matrix
        assert np.allclose(m.conj().T @ m, np.eye(2), atol=1e-12)


def test_mirror_reflectance_scales_power(ecb_cell):
    cell = dataclasses.replace(ecb_cell, mirror_reflectance=0.8)
    for method in ("jones", "berreman"):
        # the orthogonal axis meets no interface (incident index matched to n_o): exactly R
        b_pol = reflect(cell, WAVELENGTH, voltage_v=2.0, incident=(0, 1), method=method)
        assert b_pol.power_ratio == pytest.approx(0.8, abs=1e-12)
    jones = reflect(cell, WAVELENGTH, voltage_v=2.0, incident=(1, 1j), method="jones")
    assert jones.power_ratio == pytest.approx(0.8, abs=1e-12)


def test_berreman_and_jones_differ_only_by_the_interface_ripple(ecb_cell):
    cell = dataclasses.replace(ecb_cell, alignment_azimuth_deg=30.0)
    n_o, n_e = cell.material.indices(WAVELENGTH)
    r = (n_e - n_o) / (n_e + n_o)  # largest extraordinary index step at the n_o-matched top
    for voltage in np.linspace(0.0, 5.0, 11):
        j = reflect(cell, WAVELENGTH, voltage_v=voltage, method="jones")
        b = reflect(cell, WAVELENGTH, voltage_v=voltage, method="berreman")
        assert abs(j.orthogonal_phase_rad - b.orthogonal_phase_rad) < 1e-9
        assert abs(j.retardance_rad - b.retardance_rad) <= 2.1 * math.asin(r)
        assert b.cross_amplitude < 1e-12


def test_small_oblique_angle_is_continuous(ecb_cell):
    # Off the director plane the eigenmodes turn linearly with the angle (strongly where the director is near the
    # normal), so the cross terms start linearly; the diagonal changes only to second order.
    director = solve_director(ecb_cell, 2.0)
    normal = reflect(ecb_cell, WAVELENGTH, director=director, method="berreman")
    assert normal.cross_amplitude < 1e-12
    cross, shift = [], []
    for polar in (0.01, 0.001):
        tilted = reflect(ecb_cell, WAVELENGTH, director=director, incident=Incident((1, 0), polar, 40.0),
                         method="berreman")
        assert np.allclose(np.diag(tilted.jones_matrix), np.diag(normal.jones_matrix), atol=1e-5)
        cross.append(tilted.cross_amplitude)
        shift.append(tilted.phase_rad - normal.phase_rad)
    assert cross[1] / cross[0] == pytest.approx(0.1, rel=1e-3)
    assert shift[1] / shift[0] == pytest.approx(0.01, rel=1e-3)


def test_phase_sign_longer_path_is_positive(ecb_cell):
    thicker = dataclasses.replace(ecb_cell, gap_um=ecb_cell.gap_um + 0.01)
    for method in ("jones", "berreman"):
        a = reflect(ecb_cell, WAVELENGTH, voltage_v=0.0, method=method)
        b = reflect(thicker, WAVELENGTH, voltage_v=0.0, method=method)
        assert b.orthogonal_phase_rad - a.orthogonal_phase_rad == pytest.approx(
            2 * k0() * ecb_cell.material.indices(WAVELENGTH)[0] * 0.01, rel=1e-9)


def test_cover_layer_adds_its_round_trip_phase(ecb_cell):
    n_o = ecb_cell.material.indices(WAVELENGTH)[0]
    covered = dataclasses.replace(ecb_cell, cover_layers=(Layer(n_o, 0.5, "matched cover"),))
    for method in ("jones", "berreman"):
        a = reflect(ecb_cell, WAVELENGTH, voltage_v=1.0, method=method)
        b = reflect(covered, WAVELENGTH, voltage_v=1.0, method=method)
        assert b.orthogonal_phase_rad - a.orthogonal_phase_rad == pytest.approx(2 * k0() * n_o * 0.5, abs=1e-9)


def test_polarization_outputs(ecb_cell):
    # 45 deg input on an undeformed ECB cell: output ellipse set by the retardance.
    cell = dataclasses.replace(ecb_cell, pretilt_deg=0.0)
    result = reflect(cell, WAVELENGTH, voltage_v=0.0, incident=(1, 1))
    gamma = result.retardance_rad
    s0, s1, s2, s3 = result.stokes
    assert s0 == pytest.approx(2.0)
    assert s1 == pytest.approx(0.0, abs=1e-12)
    assert s2 == pytest.approx(2 * math.cos(gamma), abs=1e-12)
    assert s3 == pytest.approx(-2 * math.sin(gamma), abs=1e-12)  # arg(E_y) - arg(E_x) = -gamma
    assert result.ellipticity_deg == pytest.approx(0.5 * math.degrees(math.asin(-math.sin(gamma))), abs=1e-9)


def test_stokes_s3_sign_is_left_circular_facing_the_source():
    # An undeformed VA cell (director along Z) is isotropic at normal incidence: the reflected Jones vector is the
    # incident one times a common phase. (1, i): arg(E_y) - arg(E_x) = +90 deg; under exp(-i omega t) the real field
    # is (cos wt, sin wt), turning from +X to +Y: counterclockwise viewed facing the source (the reflected wave runs
    # along +Z, toward the viewer): left circular, S3 > 0 (os-optics s3 = +1).
    cell = Cell(negative_material(), 3.0, "VA", 90.0)
    result = reflect(cell, WAVELENGTH, voltage_v=0.0, incident=(1, 1j))
    ex, ey = result.field
    assert abs(ey) == pytest.approx(abs(ex), rel=1e-12)
    assert math.degrees(np.angle(ey / ex)) == pytest.approx(90.0, abs=1e-9)
    assert result.stokes[3] == pytest.approx(result.stokes[0], rel=1e-12)
    assert result.ellipticity_deg == pytest.approx(45.0, abs=1e-6)


def test_reflect_arguments(ecb_cell):
    with pytest.raises(ValueError, match="exactly one"):
        reflect(ecb_cell, WAVELENGTH)
    director = solve_director(ecb_cell, 1.0)
    with pytest.raises(ValueError, match="another gap"):
        reflect(dataclasses.replace(ecb_cell, gap_um=4.0), WAVELENGTH, director=director)
    with pytest.raises(ValueError):
        Incident((0, 0))
    with pytest.raises(ValueError):
        reflect(ecb_cell, WAVELENGTH, voltage_v=1.0, method="fdtd")
