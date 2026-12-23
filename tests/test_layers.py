"""Absorbing cover layers (complex index): Berreman against an independent thin-film recursion, energy, Jones decay."""

from __future__ import annotations

import cmath
import dataclasses
import math

import numpy as np
import pytest
from conftest import positive_material

from os_optics_lc import Cell, DriveMap, Incident, Layer, lookup_table, phase_only_fidelity, reflect

WAVELENGTH = 633.0
K0 = 2 * math.pi / (WAVELENGTH * 1e-3)
ITO = Layer(1.9, 0.15, "ITO", extinction=0.02)
GLASS = Layer(1.52, 0.5, "glass")


def _thin_film(layers_bottom_up, incident_index):
    """Normal-incidence reflection of a stack on a perfect conductor, normalized like the library (ideal mirror at the
    reference plane = 1): the reflection coefficient carried up through each layer and interface."""

    r = -1.0 + 0j
    for i, (n, t) in enumerate(layers_bottom_up):
        r *= cmath.exp(2j * K0 * n * t)
        above = layers_bottom_up[i + 1][0] if i + 1 < len(layers_bottom_up) else incident_index
        r12 = (above - n) / (above + n)
        r = (r12 + r) / (1 + r12 * r)
    return -r


def test_berreman_with_an_absorbing_layer_matches_a_thin_film_recursion():
    material = positive_material()
    n_o, n_e = material.indices(WAVELENGTH)
    cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=0.0, cover_layers=(GLASS, ITO), incident_index=1.0)
    covers = [(layer.complex_index, layer.thickness_um) for layer in reversed(cell.cover_layers)]
    for jones, n_lc, element in (((0, 1), n_o, (1, 1)), ((1, 0), n_e, (0, 0))):
        result = reflect(cell, WAVELENGTH, voltage_v=0.0, incident=Incident(jones), method="berreman")
        expected = _thin_film([(n_lc, cell.gap_um), *covers], 1.0)
        assert abs(result.jones_matrix[element] - expected) < 1e-12
        assert result.loss_ratio == pytest.approx(1 - abs(expected) ** 2, abs=1e-12)
        assert result.loss_ratio > 0.05


def test_energy_closes_for_a_lossless_stack_at_oblique_incidence():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, cover_layers=(GLASS, Layer(1.9, 0.15)),
                incident_index=1.0)
    for voltage in (0.0, 2.0, 5.0):
        result = reflect(cell, WAVELENGTH, voltage_v=voltage, method="berreman",
                         incident=Incident((0.6, 0.8j), polar_deg=20.0, azimuth_deg=30.0))
        assert abs(result.loss_ratio) < 1e-12
    lossy = dataclasses.replace(cell, cover_layers=(GLASS, ITO))
    result = reflect(lossy, WAVELENGTH, voltage_v=2.0, method="berreman",
                     incident=Incident((0.6, 0.8j), polar_deg=20.0, azimuth_deg=30.0))
    assert 0 < result.loss_ratio < 1


def test_jones_round_trip_decays_through_the_absorbing_layer():
    lossless = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, cover_layers=(Layer(1.9, 0.15),))
    lossy = dataclasses.replace(lossless, cover_layers=(ITO,))
    decay = math.exp(-2 * K0 * ITO.extinction * ITO.thickness_um)
    for voltage in (0.0, 3.0):
        a = reflect(lossless, WAVELENGTH, voltage_v=voltage)
        b = reflect(lossy, WAVELENGTH, voltage_v=voltage)
        np.testing.assert_allclose(b.jones_matrix, decay * a.jones_matrix, rtol=0, atol=1e-15)
        assert b.phase_rad == a.phase_rad and b.retardance_rad == a.retardance_rad
        assert b.power_ratio == pytest.approx(decay**2 * a.power_ratio, rel=1e-14)


def test_lossless_layer_keeps_a_real_index_and_gain_is_refused():
    assert isinstance(Layer(1.5, 1.0).complex_index, float)
    assert Layer(1.9, 0.1, extinction=0.01).complex_index == complex(1.9, 0.01)
    with pytest.raises(ValueError, match="gain"):
        Layer(1.9, 0.1, extinction=-0.01)


def test_fidelity_reports_the_absorption_the_engine_orthogonal_axis_misses():
    # The engine reflects the orthogonal axis with sqrt(reflectance), the mirror's: an absorbing cover lowers it.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, cover_layers=(ITO,))
    report = phase_only_fidelity(cell, lookup_table(cell, DriveMap.linear(6, 0.0, 5.0), WAVELENGTH))
    decay = math.exp(-2 * K0 * ITO.extinction * ITO.thickness_um)
    np.testing.assert_allclose(report.orthogonal_amplitude_error, decay - 1, atol=1e-14)


# Oblique incidence (#36). A homogeneous cell at 0 V (pretilt 0: the director lies flat along the alignment azimuth) is
# a uniaxial layer with its optic axis in the plane: in a plane of incidence along or across the director, s and p
# decouple and each sees a diagonal permittivity, so an s / p thin-film recursion of the tangential fields is exact.
ALIGNMENT_DEG = 10.0
METAL = Layer(0.3, 0.02, "thin metal", extinction=3.0)  # n < sin(polar) at 30 and 60 deg: no TIR, it absorbs


def _oblique_thin_film(layers_bottom_up, incident_index, xi):
    """``(R_pp, R_ss)`` of a stack on a perfect conductor at tangential index ``xi`` (normalized like the library).
    ``layers_bottom_up``: ``(eps_x, eps_y, eps_z, t)`` with x in the plane of incidence; an isotropic layer has all
    three equal to ``n^2``. A wave's tangential E reflects at an interface with ``(Y_above - Y) / (Y_above + Y)``:
    ``Y_s = q_s``, ``Y_p = eps_x / q_p``, ``q_s = sqrt(eps_y - xi^2)``, ``q_p = sqrt(eps_x (1 - xi^2 / eps_z))``."""

    def admittances(eps_x, eps_y, eps_z):
        q_s, q_p = cmath.sqrt(eps_y - xi * xi), cmath.sqrt(eps_x * (1 - xi * xi / eps_z))
        return (q_p, eps_x / q_p), (q_s, q_s)

    n2 = incident_index * incident_index
    top = admittances(n2, n2, n2)
    out = []
    for pol in (0, 1):  # p, s
        r = -1.0 + 0j
        for i, (*eps, t) in enumerate(layers_bottom_up):
            q, y = admittances(*eps)[pol]
            r *= cmath.exp(2j * K0 * q * t)
            above = admittances(*layers_bottom_up[i + 1][:3])[pol][1] if i + 1 < len(layers_bottom_up) else top[pol][1]
            r12 = (above - y) / (above + y)
            r = (r12 + r) / (1 + r12 * r)
        out.append(-r)
    return out


def _local(result):
    """The reflection matrix in the (p, s) frame of the plane of incidence."""

    psi = math.radians(result.incident.azimuth_deg)
    rot = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])
    return rot.T @ result.jones_matrix @ rot


@pytest.mark.parametrize("polar", [0.0, 30.0, 60.0])
@pytest.mark.parametrize("cover", [ITO, Layer(1.9, 0.3, "strong absorber", extinction=0.5), METAL],
                         ids=["ito", "k0.5", "metal"])
@pytest.mark.parametrize("across", [True, False], ids=["across-director", "along-director"])
def test_berreman_at_oblique_incidence_matches_an_s_p_thin_film_recursion(polar, cover, across):
    material = positive_material()
    n_o, n_e = material.indices(WAVELENGTH)
    cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=0.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                cover_layers=(GLASS, cover), incident_index=1.0)
    azimuth = ALIGNMENT_DEG + (90.0 if across else 0.0)
    result = reflect(cell, WAVELENGTH, voltage_v=0.0, method="berreman",
                     incident=Incident((0.6, 0.8j), polar_deg=polar, azimuth_deg=azimuth))
    # the director along y (across) or x (along) of the plane of incidence
    lc = (n_o**2, n_e**2, n_o**2) if across else (n_e**2, n_o**2, n_o**2)
    covers = [(n * n, n * n, n * n, t) for n, t in
              ((layer.complex_index, layer.thickness_um) for layer in reversed(cell.cover_layers))]
    r_pp, r_ss = _oblique_thin_film([(*lc, cell.gap_um), *covers], 1.0, math.sin(math.radians(polar)))
    local = _local(result)
    assert abs(local[0, 0] - r_pp) < 1e-12
    assert abs(local[1, 1] - r_ss) < 1e-12
    assert abs(local[0, 1]) < 1e-12 and abs(local[1, 0]) < 1e-12
    assert 0 < result.loss_ratio < 1


def test_a_low_index_cover_past_its_critical_angle_tunnels_exactly():
    # Frustrated total internal reflection: from an immersion medium, a thin low-index layer past its critical angle
    # carries an evanescent wave the transfer matrix handles exactly; the lossless stack keeps all the power.
    material = positive_material()
    n_o, n_e = material.indices(WAVELENGTH)
    for thickness in (0.05, 0.3):
        low = Layer(1.3, thickness, "low index")
        cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=0.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                    cover_layers=(low,), incident_index=1.7)
        polar = 55.0
        xi = 1.7 * math.sin(math.radians(polar))
        assert low.index < xi < n_o
        result = reflect(cell, WAVELENGTH, voltage_v=0.0, method="berreman",
                         incident=Incident((1, 0), polar_deg=polar, azimuth_deg=ALIGNMENT_DEG + 90.0))
        r_pp, r_ss = _oblique_thin_film([(n_o**2, n_e**2, n_o**2, cell.gap_um), (1.69, 1.69, 1.69, thickness)], 1.7, xi)
        local = _local(result)
        assert abs(local[0, 0] - r_pp) < 1e-12 and abs(local[1, 1] - r_ss) < 1e-12
        assert abs(result.loss_ratio) < 1e-12


def test_total_internal_reflection_in_the_liquid_crystal_is_still_refused():
    material = positive_material()
    n_o, _ = material.indices(WAVELENGTH)
    cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=2.0, incident_index=1.7)
    polar = math.degrees(math.asin(n_o / 1.7)) + 1.0
    with pytest.raises(ValueError, match="liquid crystal"):
        reflect(cell, WAVELENGTH, voltage_v=1.0, method="berreman", incident=Incident((1, 0), polar_deg=polar))


def test_cover_phase_estimate_is_the_real_part_of_the_complex_normal_wavenumber():
    # The branch estimate adds 2 k0 t Re(q), q = sqrt((n + i k)^2 - xi^2), for each cover: not sqrt(n^2 - xi^2).
    from os_optics_lc.director import solve_director
    from os_optics_lc.optics import _berreman

    material = positive_material()
    bare = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=2.0, incident_index=1.0)
    director = solve_director(bare, 2.0)
    incident = Incident((1, 0), polar_deg=60.0, azimuth_deg=25.0)
    xi = math.sin(math.radians(60.0))
    _, a0, b0, _, _ = _berreman(bare, director, WAVELENGTH, incident)
    for layer in (Layer(1.0, 0.2, extinction=1.0), METAL, ITO, Layer(1.3, 0.1)):
        covered = dataclasses.replace(bare, cover_layers=(layer,))
        _, a, b, _, _ = _berreman(covered, director, WAVELENGTH, incident)
        expected = 2 * K0 * layer.thickness_um * max(cmath.sqrt(layer.complex_index**2 - xi * xi).real, 0.0)
        assert a - a0 == pytest.approx(expected, abs=1e-12)
        assert b - b0 == pytest.approx(expected, abs=1e-12)


def test_a_cover_that_attenuates_beyond_floating_point_range_is_refused():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0,
                cover_layers=(Layer(1.9, 200.0, extinction=0.5),), incident_index=1.0)
    with pytest.raises(ValueError, match="floating-point range"):
        reflect(cell, WAVELENGTH, voltage_v=1.0, method="berreman")


# The phase branch of a table (#36). Behind a strongly absorbing cover the front reflection dominates and the reflected
# phase stops following the round-trip estimate: each level on its own estimate's branch jumps by 2 pi between
# neighbouring voltages. The table unwraps the departure from the estimate over the voltages instead.
ABSORBED = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0,
                cover_layers=(GLASS, Layer(1.9, 0.3, "strong absorber", extinction=1.0)), incident_index=1.0)
OBLIQUE = Incident((1, 0), polar_deg=40.0)


def test_table_phase_is_continuous_behind_a_strong_absorber():
    drive = DriveMap.linear(32, 0.0, 5.0)
    table = lookup_table(ABSORBED, drive, WAVELENGTH, method="berreman", incident=OBLIQUE)
    single = np.array([reflect(ABSORBED, WAVELENGTH, director=d, method="berreman", incident=OBLIQUE).phase_rad
                       for d in table.directors])
    assert np.max(np.abs(np.diff(single))) > 6.0  # per-level branches jump by about 2 pi
    assert np.max(np.abs(np.diff(table.phase_rad))) < 0.1
    assert np.max(np.abs(np.diff(table.orthogonal_phase_rad))) < 0.1
    # whole turns away from reflect, the level of largest amplitude on its own branch
    turns = (table.phase_rad - single) / (2 * math.pi)
    np.testing.assert_allclose(turns, np.round(turns), atol=1e-9)
    assert table.phase_rad[np.argmax(table.amplitude)] == single[np.argmax(table.amplitude)]
    np.testing.assert_array_equal(table.retardance_rad, table.phase_rad - table.orthogonal_phase_rad)
    # the stroke does not depend on the sampling (the front reflection leaves almost none)
    fine = lookup_table(ABSORBED, DriveMap.linear(128, 0.0, 5.0), WAVELENGTH, method="berreman", incident=OBLIQUE)
    assert abs(fine.stroke_rad - table.stroke_rad) < 1e-9
    assert abs(table.stroke_rad) < 0.1


def test_table_phase_order_follows_voltage_not_level():
    # A drive table whose voltages fall with level: unwrapped in voltage order, the same phases per voltage.
    rising = DriveMap.linear(24, 0.0, 5.0)
    falling = DriveMap.table(rising.voltages_v[::-1])
    up = lookup_table(ABSORBED, rising, WAVELENGTH, method="berreman", incident=OBLIQUE)
    down = lookup_table(ABSORBED, falling, WAVELENGTH, method="berreman", incident=OBLIQUE)
    np.testing.assert_array_equal(down.phase_rad, up.phase_rad[::-1])


def test_a_weakly_absorbing_table_keeps_every_level_on_its_own_branch():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, cover_layers=(GLASS, ITO),
                incident_index=1.0)
    for method, incident in (("jones", Incident((1, 0))), ("berreman", OBLIQUE)):
        table = lookup_table(cell, DriveMap.linear(8, 0.0, 5.0), WAVELENGTH, method=method, incident=incident)
        for row, director in enumerate(table.directors):
            single = reflect(cell, WAVELENGTH, director=director, method=method, incident=incident)
            assert table.phase_rad[row] == single.phase_rad
            assert table.orthogonal_phase_rad[row] == single.orthogonal_phase_rad
            assert table.retardance_rad[row] == single.retardance_rad


def test_subpixel_rows_between_levels_share_the_table_branch():
    from os_optics_lc import subpixel_field

    drive = DriveMap.linear(8, 0.0, 5.0)
    pattern = np.array([[0, 7, 3, 5]])
    field = subpixel_field(ABSORBED, drive, pattern, WAVELENGTH, pitch_mm=(0.008, 0.008), oversampling=(8, 1),
                           fringing_um=1.5, incident=OBLIQUE, method="berreman")
    table = field.table
    assert len(table.levels) > drive.levels  # rows at voltages between the levels
    order = np.argsort(table.voltages_v, kind="stable")
    assert np.max(np.abs(np.diff(table.phase_rad[order]))) < 0.1
    assert np.max(np.abs(np.diff(table.orthogonal_phase_rad[order]))) < 0.1
    np.testing.assert_array_equal(table.retardance_rad, table.phase_rad - table.orthogonal_phase_rad)


@pytest.mark.parametrize("polar", [0.0, 40.0])
def test_a_coarse_table_finds_the_branch_of_a_fine_one(polar):
    # Voltages solved between the levels where the departure or the estimate moves too far: 2 and 4 levels give the
    # phases of a 61-level table at the same voltages, not only the same values modulo 2 pi.
    incident = Incident((1, 0), polar_deg=polar)
    fine = lookup_table(ABSORBED, DriveMap.linear(61, 0.0, 5.0), WAVELENGTH, method="berreman", incident=incident)
    for levels, every in ((2, 60), (4, 20)):
        coarse = lookup_table(ABSORBED, DriveMap.linear(levels, 0.0, 5.0), WAVELENGTH, method="berreman",
                              incident=incident)
        np.testing.assert_allclose(coarse.phase_rad, fine.phase_rad[::every], rtol=0, atol=1e-9)
        np.testing.assert_allclose(coarse.orthogonal_phase_rad, fine.orthogonal_phase_rad[::every], rtol=0, atol=1e-9)
