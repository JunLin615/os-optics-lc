"""Absorbing cover layers (complex index): Berreman against an independent thin-film recursion, energy, Jones decay."""

from __future__ import annotations

import cmath
import dataclasses
import math

import numpy as np
import pytest
from conftest import negative_material, positive_material

from os_optics_lc import (Cell, DriveMap, Incident, Layer, PhaseBranchWarning, lookup_table, phase_only_fidelity,
                         reflect, solve_director)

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


# The phase branch of a table (#36). Behind a strongly absorbing cover the front reflection dominates: the modulated
# element no longer turns about 0 with the liquid-crystal round trip, and each level on its own round-trip estimate's
# branch jumps by 2 pi between neighbouring voltages. The table carries the argument of the element's front reflection
# over the voltages instead (LookupTable, *Branch*).
ABSORBED = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0,
                cover_layers=(GLASS, Layer(1.9, 0.3, "strong absorber", extinction=1.0)), incident_index=1.0)
OBLIQUE = Incident((1, 0), polar_deg=40.0)  # in the director's plane: e and o decoupled
SILVER = Layer(0.13, 0.03, "silver", extinction=3.9)


def test_table_phase_is_continuous_behind_a_strong_absorber():
    drive = DriveMap.linear(32, 0.0, 5.0)
    table = lookup_table(ABSORBED, drive, WAVELENGTH, method="berreman", incident=OBLIQUE)
    single = np.array([reflect(ABSORBED, WAVELENGTH, director=d, method="berreman", incident=OBLIQUE).phase_rad
                       for d in table.directors])
    assert np.max(np.abs(np.diff(single))) > 6.0  # per-level branches jump by about 2 pi
    assert np.max(np.abs(np.diff(table.phase_rad))) < 0.1
    assert np.max(np.abs(np.diff(table.orthogonal_phase_rad))) < 0.1
    # whole turns away from reflect, the lowest voltage on its own branch
    turns = (table.phase_rad - single) / (2 * math.pi)
    np.testing.assert_allclose(turns, np.round(turns), atol=1e-9)
    assert np.argmin(table.voltages_v) == 0 and table.phase_rad[0] == single[0]
    assert table.sampling["phase_branch"] == {"modulated": "centre", "orthogonal": "reflect",
                                              "halvings_exhausted": False}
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
        assert table.sampling["phase_branch"]["modulated"] == ("reflect" if method == "jones" else "round_trip")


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


@pytest.mark.parametrize("cover, polar", [("absorber", 0.0), ("absorber", 40.0), ("silver", 0.0), ("silver", 40.0)])
def test_a_coarse_table_halves_its_voltage_steps_to_the_branch_of_a_fine_one(cover, polar, monkeypatch):
    # Force the halving: the same phases as without it; where the halvings run out, the element is unresolved
    # (reflect()'s rows), warned and noted in the table.
    # Behind the absorber the decoupled front reflection does not move with the voltage (in the plane of incidence as at
    # normal incidence), so nothing more is halved; behind silver the round-trip factor's rest does move.
    import os_optics_lc.device as device

    cell = ABSORBED if cover == "absorber" else dataclasses.replace(ABSORBED, cover_layers=(SILVER,))
    incident = Incident((1, 0), polar_deg=polar)
    drive = DriveMap.linear(2, 0.0, 5.0)
    solved = []
    monkeypatch.setattr(device, "solve_director", lambda *a, **k: solved.append(a[1]) or solve_director(*a, **k))
    plain = lookup_table(cell, drive, WAVELENGTH, method="berreman", incident=incident)
    assert plain.sampling["phase_branch"]["modulated"] == ("centre" if cover == "absorber" else "round_trip")
    unforced, solved[:] = len(solved), []
    monkeypatch.setattr(device, "BRANCH_STEP_RAD", 0.001)
    halved = lookup_table(cell, drive, WAVELENGTH, method="berreman", incident=incident)
    assert len(solved) > unforced if cover == "silver" else len(solved) == unforced
    np.testing.assert_allclose(halved.phase_rad, plain.phase_rad, rtol=0, atol=1e-9)
    assert not halved.sampling["phase_branch"]["halvings_exhausted"]
    monkeypatch.setattr(device, "BRANCH_STEP_RAD", -1.0)
    monkeypatch.setattr(device, "BRANCH_MAX_HALVINGS", 6)  # enough to follow the round trip in quarter turns
    with pytest.warns(PhaseBranchWarning, match="BRANCH_MAX_HALVINGS"):
        limited = lookup_table(cell, drive, WAVELENGTH, method="berreman", incident=incident)
    # the halvings ran out: no branch is claimed, every row keeps reflect()'s
    assert limited.sampling["phase_branch"]["halvings_exhausted"]
    assert limited.sampling["phase_branch"]["modulated"] == "unresolved"
    for row, director in enumerate(limited.directors):
        assert limited.phase_rad[row] == reflect(cell, WAVELENGTH, director=director, method="berreman",
                                                 incident=incident).phase_rad


# A lossless high-finesse Gires-Tournois stack: the reflection turns with the liquid-crystal round trip, but inside a
# resonance much narrower than the level spacing, so its departure from the round-trip estimate winds by 2 pi between
# levels. The table carries the round-trip factor a1 / b0, which has no resonance, and takes the resonance from each
# level's own bounded offset: the stroke does not depend on the levels, and is reflect()'s where reflect()'s per-level
# branches are right. Oblique incidence in the director's plane (GT_IN_PLANE), where e and o are decoupled: off it the
# extraordinary phase also enters through e-o conversion, and the table tracks each determinant separately (see the coupled tests).
GT_CELL = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=20.0,
               cover_layers=(Layer(2.35, 0.633 / 4 / 2.35), Layer(1.46, 0.633 / 4 / 1.46)) * 4, incident_index=1.0)
GT_IN_PLANE = GT_CELL.alignment_azimuth_deg


@pytest.mark.parametrize("polar, stroke", [(0.0, -6.4183), (25.0, -12.4375), (40.0, -12.2503)])
def test_a_gires_tournois_table_has_one_stroke_at_every_level_count(polar, stroke, recwarn):
    incident = Incident((1, 0), polar_deg=polar, azimuth_deg=GT_IN_PLANE)
    strokes = set()
    for levels in (8, 32, 128):
        table = lookup_table(GT_CELL, DriveMap.linear(levels, 0.0, 5.0), WAVELENGTH, method="berreman",
                             incident=incident)
        assert table.sampling["phase_branch"]["modulated"] == "round_trip"
        for row in (0, levels // 3, levels - 1):
            single = reflect(GT_CELL, WAVELENGTH, director=table.directors[row], method="berreman", incident=incident)
            assert table.phase_rad[row] == single.phase_rad
            assert table.orthogonal_phase_rad[row] == single.orthogonal_phase_rad
        assert np.min(table.power_ratio) > 1 - 1e-9
        strokes.add(round(table.stroke_rad, 9))
    assert len(strokes) == 1
    assert strokes.pop() == pytest.approx(stroke, abs=1e-4)  # at 0 deg not -0.135 (a wrong branch in a resonance)
    assert not [w for w in recwarn if issubclass(w.category, PhaseBranchWarning)]


def _continuous_phase(cell, incident, voltages, est_step, step=0.5, depth=30):
    """The modulated phase of ``cell`` at increasing ``voltages`` as one continuous function of voltage, independent of
    the table's branch rule: ``R_aa`` followed from reflect()'s phase at the first voltage, with voltages solved in
    between until it moves by at most ``step`` rad from one to the next and the round-trip estimate by at most
    ``est_step`` (finer than a resonance's width, which ``R_aa`` could otherwise cross unseen between two voltages)."""

    from os_optics_lc.optics import _reflect

    a = math.radians(cell.alignment_azimuth_deg)
    axis = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    def at(voltage, seed):
        director = solve_director(cell, voltage, initial=seed)
        result, branching = _reflect(cell, WAVELENGTH, director=director, method="berreman", incident=incident)
        return voltage, director, (axis.T @ result.jones_matrix @ axis)[0, 0], branching.estimate[0], result.phase_rad

    def follow(lo, hi, level=0):
        change = float(np.angle(hi[2] / lo[2]))
        if abs(change) <= step and abs(hi[3] - lo[3]) <= est_step:
            return change
        assert level < depth, "the phase does not settle: a zero of R_aa on the path"
        mid = at(0.5 * (lo[0] + hi[0]), lo[1])
        return follow(lo, mid, level + 1) + follow(mid, hi, level + 1)

    points = [at(float(voltages[0]), None)]
    out = [points[0][4]]
    for voltage in voltages[1:]:
        points.append(at(float(voltage), points[-1][1]))
        out.append(out[-1] + follow(points[-2], points[-1]))
    return np.array(out)


def test_a_gires_tournois_table_puts_levels_inside_a_resonance_on_the_continuous_branch():
    # At 40 deg reflect()'s rounding puts three levels of a 32-level table a turn below the continuous phase (they fall
    # where the departure from the estimate crosses pi); the table, carrying the round-trip factor, does not.
    incident = Incident((1, 0), polar_deg=40.0, azimuth_deg=GT_IN_PLANE)
    table = lookup_table(GT_CELL, DriveMap.linear(32, 0.0, 5.0), WAVELENGTH, method="berreman", incident=incident)
    np.testing.assert_allclose(table.phase_rad, _continuous_phase(GT_CELL, incident, table.voltages_v, 0.005),
                               rtol=0, atol=1e-9)
    single = np.array([reflect(GT_CELL, WAVELENGTH, director=d, method="berreman", incident=incident).phase_rad
                       for d in table.directors])
    turns = np.round((table.phase_rad - single) / (2 * math.pi))
    assert np.flatnonzero(turns).tolist() == [7, 18, 19] and set(turns[[7, 18, 19]]) == {1.0}
    np.testing.assert_array_equal(table.phase_rad[turns == 0], single[turns == 0])


# Covers that reflect through the liquid crystal but whose phase is far from the round-trip estimate: a thin metal
# front (the estimate takes 2 k0 t Re q, the film's own phase is not small), alone, on glass, and an (H, L)*6
# Gires-Tournois stack at 25 deg, each in the director's plane. reflect()'s per-level rounding to the estimate puts
# some levels a whole turn off; the table, carrying the round-trip factor, matches a continuous reference at every
# level count.
REFLECTING_THROUGH = {
    "silver": dataclasses.replace(ABSORBED, cover_layers=(SILVER,)),
    "silver-on-glass": dataclasses.replace(ABSORBED, cover_layers=(GLASS, SILVER)),
    "thin-metal": dataclasses.replace(ABSORBED, alignment_azimuth_deg=30.0,
                                      cover_layers=(Layer(0.05, 0.02, "metal", extinction=4.0),)),
    "gt-6": dataclasses.replace(GT_CELL, alignment_azimuth_deg=0.0, cover_layers=GT_CELL.cover_layers[:2] * 6),
}


@pytest.mark.parametrize("name, polar, est_step", [
    ("silver", 0.0, 0.2), ("silver", 25.0, 0.2), ("silver", 40.0, 0.2), ("silver-on-glass", 0.0, 0.2),
    ("silver-on-glass", 40.0, 0.2), ("thin-metal", 0.0, 0.2), ("thin-metal", 25.0, 0.2), ("gt-6", 25.0, 0.01),
])
def test_a_table_through_the_liquid_crystal_matches_a_continuous_reference(name, polar, est_step, recwarn):
    cell = REFLECTING_THROUGH[name]
    incident = Incident((1, 0), polar_deg=polar, azimuth_deg=cell.alignment_azimuth_deg)
    fine = lookup_table(cell, DriveMap.linear(16, 0.0, 5.0), WAVELENGTH, method="berreman", incident=incident)
    reference = _continuous_phase(cell, incident, fine.voltages_v, est_step)
    assert fine.sampling["phase_branch"] == {"modulated": "round_trip", "orthogonal": "reflect",
                                             "halvings_exhausted": False}
    np.testing.assert_allclose(fine.phase_rad, reference, rtol=0, atol=1e-9)
    single = np.array([reflect(cell, WAVELENGTH, director=d, method="berreman", incident=incident).phase_rad
                       for d in fine.directors])
    turns = np.round((fine.phase_rad - single) / (2 * math.pi))
    np.testing.assert_allclose(fine.phase_rad - single, 2 * math.pi * turns, rtol=0, atol=1e-9)
    assert turns.any()  # reflect()'s per-level branches are off somewhere
    np.testing.assert_array_equal(fine.phase_rad[turns == 0], single[turns == 0])  # and kept bit for bit elsewhere
    for levels, every in ((2, 15), (4, 5), (6, 3)):
        coarse = lookup_table(cell, DriveMap.linear(levels, 0.0, 5.0), WAVELENGTH, method="berreman",
                              incident=incident)
        np.testing.assert_allclose(coarse.phase_rad, fine.phase_rad[::every], rtol=0, atol=1e-9)
    assert not [w for w in recwarn if issubclass(w.category, PhaseBranchWarning)]


def test_subpixel_rows_between_levels_follow_the_round_trip_behind_silver():
    from os_optics_lc import subpixel_field

    cell = REFLECTING_THROUGH["silver"]
    incident = Incident((1, 0), polar_deg=25.0)
    field = subpixel_field(cell, DriveMap.linear(8, 0.0, 5.0), np.array([[0, 7, 3, 5]]), WAVELENGTH,
                           pitch_mm=(0.008, 0.008), oversampling=(8, 1), fringing_um=1.5, incident=incident,
                           method="berreman")
    table = field.table
    assert len(table.levels) > 8 and table.sampling["phase_branch"]["modulated"] == "round_trip"
    order = np.argsort(table.voltages_v, kind="stable")
    reference = _continuous_phase(cell, incident, table.voltages_v[order], 0.2)
    np.testing.assert_allclose(table.phase_rad[order], reference, rtol=0, atol=1e-9)


def test_a_coupled_table_behind_a_thin_metal_corrects_the_jumps():
    cell = REFLECTING_THROUGH["thin-metal"]
    incident = Incident((1, 0), polar_deg=25.0)
    table = lookup_table(cell, DriveMap.linear(16, 0.0, 5.0), WAVELENGTH, method="berreman", incident=incident)
    assert table.sampling["phase_branch"]["modulated"] == "continuation"
    np.testing.assert_allclose(table.phase_rad, _continuous_phase(cell, incident, table.voltages_v, 0.1),
                               rtol=0, atol=1e-9)
    last = reflect(cell, WAVELENGTH, director=table.directors[-1], method="berreman", incident=incident)
    assert table.phase_rad[-1] - last.phase_rad == pytest.approx(math.tau)


def test_a_decoupled_table_continues_across_a_change_of_regime():
    # The front outweighs the round trip below 4.3 V, the round trip wins above it.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, mirror_reflectance=0.4,
                cover_layers=(Layer(1.0, 0.3, "lossy", extinction=0.3),), incident_index=1.0)
    incident = Incident((1, 0), polar_deg=25.0)
    across = lookup_table(cell, DriveMap.linear(16, 0.0, 5.0), WAVELENGTH, method="berreman", incident=incident)
    assert across.sampling["phase_branch"]["modulated"] == "continuation"
    np.testing.assert_allclose(across.phase_rad, _continuous_phase(cell, incident, across.voltages_v, 0.1),
                               rtol=0, atol=1e-9)
    below = lookup_table(cell, DriveMap.linear(8, 0.0, 4.2), WAVELENGTH, method="berreman", incident=incident)
    assert below.sampling["phase_branch"]["modulated"] == "centre"
    np.testing.assert_allclose(below.phase_rad, _continuous_phase(cell, incident, below.voltages_v, 0.005, step=0.1),
                               rtol=0, atol=1e-9)


# Near critical coupling the zero's margin oscillates with the voltage by about 1e-4 to 1e-3: two levels can both have
# the zero inside |w| < 1 while it leaves the disk in between, and where it crosses the positive real axis out there
# the continuous phase skips the round trip's turn. Every level of these tables is decoupled and in one regime, so a
# check of the margins at the levels alone labels them resolved, a whole turn off (fourth review); the table solves
# the voltage of each crossing of the zero's argument through 0 and finds the zero on the wrong side there.
H_LAYER, L_LAYER = Layer(2.35, 0.633 / 4 / 2.35), Layer(1.46, 0.633 / 4 / 1.46)
REGIME_DIPS = {
    # 25 nm silver, ECB, 4 levels: reflect() strokes -19.066 rad, a margin-only check -12.78, the continuous one -6.50
    "silver-25": (Cell(positive_material(), gap_um=4.0, mode="ECB", pretilt_deg=2.0, mirror_reflectance=0.851693,
                       cover_layers=(Layer(0.13, 0.025, "silver", extinction=3.9),), incident_index=1.0),
                  4, "round_trip", -6.500),
    # (H, L, H) on a VA cell, 3 levels: winding 0 at every level ("centre" by the levels), continuous stroke +5.510
    "hlh-va": (Cell(negative_material(), gap_um=4.0, mode="VA", pretilt_deg=88.0, mirror_reflectance=0.658238,
                    cover_layers=(H_LAYER, L_LAYER, H_LAYER), incident_index=1.0), 3, "centre", 5.510),
}


@pytest.mark.parametrize("name", sorted(REGIME_DIPS))
def test_a_regime_dip_between_levels_switches_to_determinant_continuation(name):
    from os_optics_lc import device
    from os_optics_lc.optics import _reflect

    cell, levels, by_levels, stroke = REGIME_DIPS[name]
    drive = DriveMap.linear(levels, 0.0, 5.0)
    table = lookup_table(cell, drive, WAVELENGTH, method="berreman")
    assert table.sampling["phase_branch"] == {"modulated": "continuation", "orthogonal": "reflect",
                                              "halvings_exhausted": False}
    points = [device._Point.of(v, d, _reflect(cell, WAVELENGTH, director=d, method="berreman"))
              for v, d in zip(table.voltages_v, table.directors)]
    assert all(p.holds(by_levels) for p in points)  # the levels alone are all in one regime
    for row, director in enumerate(table.directors):
        single = reflect(cell, WAVELENGTH, director=director, method="berreman")
        assert table.orthogonal_phase_rad[row] == single.orthogonal_phase_rad
    reference = _continuous_phase(cell, Incident((1, 0)), table.voltages_v, 0.02, step=0.3)
    assert reference[-1] - reference[0] == pytest.approx(stroke, abs=1e-3)
    np.testing.assert_allclose(table.phase_rad, reference, rtol=0, atol=1e-9)


@pytest.mark.parametrize("step_rad", [None, math.pi])
def test_an_index_matched_front_leaves_the_regime_between_two_levels_far_from_it(step_rad, monkeypatch):
    # Fifth review: a bare ECB cell lit from a medium matched to the liquid crystal's surface index, on a weak mirror.
    # Both levels are "centre" with the zero a factor e (1.14 and 1.00 in log) outside |w| = 1, and the round-trip
    # estimate moves by less than a turn between them, yet the zero is inside |w| < 1 over about 3.15 to 3.65 V: no
    # bound from a step's ends holds the zero's modulus between them. The table follows the zero and finds it out of
    # the regime in between, also where the anchor's rest would not have it solve a voltage there (step_rad = pi).
    from os_optics_lc import device
    from os_optics_lc.optics import _reflect

    if step_rad is not None:
        monkeypatch.setattr(device, "BRANCH_STEP_RAD", step_rad)
    material = positive_material()
    n_o, n_e = material.indices(WAVELENGTH)
    tilt = math.radians(10.0)
    surface = 1 / math.sqrt(math.cos(tilt) ** 2 / n_e ** 2 + math.sin(tilt) ** 2 / n_o ** 2)
    cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=10.0, mirror_reflectance=1e-6, incident_index=surface)

    def point(voltage):
        director = solve_director(cell, voltage)
        return device._Point.of(voltage, director, _reflect(cell, WAVELENGTH, director=director, method="berreman"))

    table = lookup_table(cell, DriveMap.linear(2, 2.0, 4.2), WAVELENGTH, method="berreman")
    assert table.sampling["phase_branch"] == {"modulated": "continuation", "orthogonal": "reflect",
                                              "halvings_exhausted": False}
    ends = [point(v) for v in table.voltages_v]
    assert all(p.holds("centre") and p.spare("centre") > 1 for p in ends)
    assert abs(ends[1].estimate - ends[0].estimate) < math.pi
    inside = point(3.4)
    assert inside.winding[0] == 1 and inside.margin[0] > 0.3  # the zero well inside |w| < 1
    np.testing.assert_allclose(table.phase_rad, _continuous_phase(cell, Incident(), table.voltages_v, 0.05),
                               rtol=0, atol=1e-9)


@pytest.mark.parametrize("reflectance, regime, stroke", [(0.85182, "round_trip", -12.783), (0.85002, "centre", -0.217)])
def test_a_near_critical_table_is_labelled_where_the_zero_keeps_its_side(reflectance, regime, stroke, monkeypatch):
    # The same silver cover on slightly stronger and weaker mirrors: the zero stays inside, resp. outside, |w| = 1
    # where its argument crosses 0, which the table solves (a margin of about 1e-3 at every level); its
    # regime is labelled, and the phases are the continuous ones.
    from os_optics_lc import device

    crossings = []
    solve = device._Branch._crossing
    monkeypatch.setattr(device._Branch, "_crossing",
                        lambda self, *args: crossings.append(args[:2]) or solve(self, *args))
    cell = dataclasses.replace(REGIME_DIPS["silver-25"][0], mirror_reflectance=reflectance)
    table = lookup_table(cell, DriveMap.linear(4, 0.0, 5.0), WAVELENGTH, method="berreman")
    assert table.sampling["phase_branch"]["modulated"] == regime
    assert crossings
    np.testing.assert_allclose(table.phase_rad, _continuous_phase(cell, Incident((1, 0)), table.voltages_v, 0.02,
                                                                  step=0.3), rtol=0, atol=1e-9)
    assert table.stroke_rad == pytest.approx(stroke, abs=1e-3)


@pytest.mark.parametrize("dip_at, labelled", [(math.pi, False), (math.pi / 2, True), (2.5, True)])
def test_the_regime_check_solves_the_crossing_of_the_zero(dip_at, labelled):
    # A model of a near-critical element: the zero turns once per pi V against an estimate falling by 2 rad/V, its
    # margin 0.01 except for a narrow dip below 0 (out of the disk). Only where the dip contains a crossing of the
    # zero's argument through 0 (V = pi) does the phase skip a turn; there the check fails, elsewhere it holds,
    # although no voltage the step resolution samples falls in the dip.
    from os_optics_lc import device

    def at(voltage):
        margin = 0.01 - 0.02 * math.exp(-(((voltage - dip_at) / 0.05) ** 2))
        estimate = -2 * voltage
        return device._Point(voltage, None, estimate, (1 if margin > 0 else 0, 0), front=0.5 + 0j, front_offset=0.0,
                             slope=cmath.exp(1j * estimate), slope_offset=0.0,
                             zero=math.exp(-margin) * cmath.exp(-1j * estimate), estimate=estimate,
                             margin=(margin, 1.0), coupling=(0.0, 0.0))

    sampled, crossing = [], []

    class Model(device._Branch):
        def _motion(self, lo, hi):
            return 0.0

        def _solve(self, voltage, seed):
            sampled.append((voltage, bool(crossing)))
            point = at(voltage)
            if not point.holds(self.regime):
                raise device._Unresolved
            return point

        def _crossing(self, *args):
            crossing.append(True)
            try:
                return super()._crossing(*args)
            finally:
                crossing.pop()

    branch = Model(None, WAVELENGTH, Incident(), "berreman", 0, 0.0, regime="round_trip")
    if labelled:
        assert branch.change(at(0.5), at(3.3)) == pytest.approx(-5.6, abs=1e-12)
    else:
        with pytest.raises(device._Unresolved):
            branch.change(at(0.5), at(3.3))
    steps = [v for v, solving in sampled if not solving]  # the voltages of the steps and their midpoint checks
    assert steps and all(at(v).margin[0] > 0 for v in steps)
    assert any(solving for _, solving in sampled)  # the crossing at pi V solved


def test_turn_back_beyond_the_endpoint_reach_only_probes_large_director_motion():
    # Both ends are 0.55 rad from the axis (> pi/8), with zero change and zero anchor rest.
    # A 0.75 rad excursion and return can hide two crossings, the first outside the unit disk.
    from os_optics_lc import device

    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, incident_index=1.52)
    low, high = (solve_director(cell, v, n_z=16) for v in (0., 5.))
    sampled = []

    def point(voltage, director):
        angle = 0.55 - 3 * voltage * (1 - voltage)
        outside = 0.2 < voltage < 0.6
        return device._Point(voltage, director, 0., (int(not outside), 0), slope=1.0, slope_offset=0.,
                             zero=cmath.rect(1.1 if outside else 0.9, angle), estimate=0.,
                             margin=(-0.1 if outside else 0.1, 1.), coupling=(0., 0.))

    class Model(device._Branch):
        def _solve(self, voltage, seed):
            sampled.append(voltage)
            p = point(voltage, high)
            if not p.holds(self.regime):
                raise device._Unresolved
            return p

    branch = Model(cell, WAVELENGTH, Incident(polar_deg=73.), "berreman", 16, 1e-10, regime="round_trip")
    lo, hi = point(0., low), point(1., high)
    assert branch._motion(lo, hi) > 2 * 0.55
    assert branch.change(lo, point(1., low)) == 0.0 and not sampled
    with pytest.raises(device._Unresolved):
        branch.change(lo, hi)
    assert sampled == [0.5]


# Sixth review: incidence from glass at 50 deg in the director's plane (decoupled), near critical coupling, 2 levels.
# The round-trip estimate has a turning point, so the zero's argument has a smooth extremum, here just past 0: the zero
# crosses the positive real axis twice, once outside |w| = 1 and once inside, and the continuous phase is a whole turn
# from a "round_trip" table (strokes from a 12001-point continuation of R_aa). The estimate moves by less than pi / 2
# over the whole range, so the previous revision took it as one step and labelled the table "round_trip".
TURNING_POINTS = {
    "silver-25": ((Layer(0.13, 0.025, "silver", extinction=3.9),), 3.06825, 0.66945, 4.0, -5.1881),
    "ito": ((ITO,), 2.99290, 0.004357, 5.933, 6.8073),
    "glass": ((GLASS,), 2.98816, 0.005953, 6.467, 6.6540),
}


@pytest.mark.parametrize("name", sorted(TURNING_POINTS))
@pytest.mark.parametrize("min_steps", [None, 1])
def test_a_turning_point_of_the_zeros_argument_past_the_axis_counts_both_crossings(name, min_steps, monkeypatch):
    # A sample inside the turn-back is out of the regime. The determinant phases resolve its two crossings.
    # Also with the table's range taken as one step (min_steps 1): the midpoint check finds the turn-back.
    from os_optics_lc import device

    if min_steps is not None:
        monkeypatch.setattr(device, "BRANCH_MIN_STEPS", min_steps)
    covers, gap, reflectance, high, continuous = TURNING_POINTS[name]
    cell = Cell(positive_material(), gap_um=gap, mode="ECB", pretilt_deg=2.0, cover_layers=covers, incident_index=1.52,
                mirror_reflectance=reflectance)
    incident = Incident((1, 0), polar_deg=50.0)
    table = lookup_table(cell, DriveMap.linear(2, 0.0, high), WAVELENGTH, method="berreman", incident=incident)
    assert table.sampling["phase_branch"]["modulated"] == "continuation"
    assert table.stroke_rad == pytest.approx(continuous, abs=1e-3)


def test_reflects_rounding_is_off_by_whole_turns_behind_silver():
    # the case the table corrects (16 levels at normal incidence: levels 9 to 14 a turn above the continuous phase)
    cell = REFLECTING_THROUGH["silver"]
    table = lookup_table(cell, DriveMap.linear(16, 0.0, 5.0), WAVELENGTH, method="berreman")
    single = np.array([reflect(cell, WAVELENGTH, director=d, method="berreman").phase_rad for d in table.directors])
    assert np.round((single - table.phase_rad) / (2 * math.pi)).astype(int).tolist() == [0] * 9 + [1] * 6 + [0]
    assert table.stroke_rad == pytest.approx(-12.481, abs=1e-3)
    oblique = lookup_table(cell, DriveMap.linear(16, 0.0, 5.0), WAVELENGTH, method="berreman",
                           incident=Incident((1, 0), polar_deg=25.0))
    assert oblique.stroke_rad == pytest.approx(-6.467, abs=1e-3)  # reflect()'s branches: -12.751


def _mirror_sweep(cell, director, incident, ws):
    """``(R_aa, R_bb)`` with the mirror's reflection of the extraordinary wave multiplied by each ``w``: the Berreman
    round trip written out again (``optics._berreman``) with that one change."""

    from scipy.linalg import expm

    from os_optics_lc import optics

    n_o, n_e = cell.material.indices(WAVELENGTH)
    xi = cell.incident_index * math.sin(math.radians(incident.polar_deg))
    psi = math.radians(incident.azimuth_deg)
    h = director.gap_um / director.n_z
    eps = optics._dielectric(n_o, n_e, director.tilt_mid_rad, math.radians(director.azimuth_deg) - psi)
    delta = optics._berreman_matrix(eps, xi)
    q0, vec = np.linalg.eig(delta[0])
    order = np.argsort(q0.real)
    v_down, v_up = vec[:, order[:2]], vec[:, order[2:]]
    pec = -np.linalg.solve(v_up[:2], v_down[:2])
    e = int(np.argmax(np.abs(q0[order[2:]] - math.sqrt(n_o * n_o - xi * xi))))
    transfer = np.eye(4, dtype=complex)
    for step in expm(1j * K0 * h * delta):
        transfer = step @ transfer
    for layer in reversed(cell.cover_layers):
        eps_c = np.eye(3)[None] * layer.complex_index**2
        transfer = expm(1j * K0 * layer.thickness_um * optics._berreman_matrix(eps_c, xi)[0]) @ transfer
    down, up = optics._isotropic_modes(cell.incident_index, xi)
    rot, axis = optics._rotation(psi), optics._rotation(math.radians(cell.alignment_azimuth_deg))
    out = []
    for w in ws:
        sweep = np.eye(2, dtype=complex)
        sweep[e, e] = w
        bottom = v_down + math.sqrt(cell.mirror_reflectance) * v_up @ sweep @ pec
        reflected = np.linalg.solve(np.concatenate([transfer @ bottom, -up], axis=1), down)[2:]
        in_axes = axis.T @ rot @ (-reflected) @ rot.T @ axis
        out.append((in_axes[0, 0], in_axes[1, 1]))
    return np.array(out)


@pytest.mark.parametrize("cell, polar, winding", [
    (GT_CELL, 0.0, 1), (GT_CELL, 40.0, 1), (ABSORBED, 0.0, 0), (ABSORBED, 40.0, 0),
    (Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0,
          cover_layers=(GLASS, ITO), incident_index=1.0), 40.0, 1),
], ids=["gt-0", "gt-40", "absorbed-0", "absorbed-40", "ito-40"])
def test_branch_winding_and_circle_match_a_sweep_of_the_mirror(cell, polar, winding):
    # The Moebius form (optics._e_sweep) against the round trip recomputed on a fine sweep of the extraordinary
    # mirror reflection: each element's winding about 0 and the circle it traces.
    from os_optics_lc.director import solve_director
    from os_optics_lc.optics import _reflect

    incident = Incident((1, 0), polar_deg=polar, azimuth_deg=15.0)
    turn = np.linspace(0.0, 2 * math.pi, 4001)
    for voltage in (0.0, 2.0, 5.0):
        director = solve_director(cell, voltage)
        result, branching = _reflect(cell, WAVELENGTH, director=director, method="berreman", incident=incident)
        swept = _mirror_sweep(cell, director, incident, np.exp(1j * turn))
        a = math.radians(cell.alignment_azimuth_deg)
        axis = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        in_axes = axis.T @ result.jones_matrix @ axis
        assert abs(swept[0, 0] - in_axes[0, 0]) < 1e-12 and abs(swept[0, 1] - in_axes[1, 1]) < 1e-12  # w = 1
        assert branching.winding[0] == winding and branching.winding[1] == 0
        for j in (0, 1):
            phase = np.unwrap(np.angle(swept[:, j]))
            assert round((phase[-1] - phase[0]) / (2 * math.pi)) == branching.winding[j]
            radius = np.abs(swept[:, j] - branching.centre[j])
            assert np.ptp(radius) < 1e-10
        assert branching.offset[0] == pytest.approx(np.angle(swept[0, 0] / branching.centre[0]), abs=1e-10)
        if winding == 0:
            assert np.max(np.abs(np.angle(swept[:, 0] / branching.centre[0]))) < math.pi / 2


def test_a_table_with_a_null_between_voltages_keeps_reflects_branch_and_warns(monkeypatch):
    # Where the modulated element turns with the round trip at some voltages and not at others (near critical
    # coupling), no branch continuous in voltage is told: reflect()'s branches, a note in the table, and a warning when
    # two neighbouring rows then differ by more than pi.
    import os_optics_lc.device as device

    of = device._Point.of

    def forced(voltage, director, reflected):  # a change of winding and a field null at a midpoint
        point = of(voltage, director, reflected)
        return dataclasses.replace(point, winding=(1, 0), amplitude=0.0) if voltage == 2.0 else point

    monkeypatch.setattr(device._Point, "of", staticmethod(forced))
    incident = Incident((1, 0), polar_deg=40.0)
    with pytest.warns(PhaseBranchWarning, match="modulated element's phase branch is not resolved"):
        table = lookup_table(ABSORBED, DriveMap.linear(2, 0.0, 4.0), WAVELENGTH, method="berreman", incident=incident)
    assert table.sampling["phase_branch"] == {"modulated": "unresolved", "orthogonal": "reflect",
                                              "halvings_exhausted": False}
    for row, director in enumerate(table.directors):
        assert table.phase_rad[row] == reflect(ABSORBED, WAVELENGTH, director=director, method="berreman",
                                               incident=incident).phase_rad


def test_a_coupled_lossless_table_that_changes_regime_keeps_reflects_branch_silently(recwarn):
    # Off the director's plane at 40 deg the tilted director couples e and o (and the modulated element of a bare cell
    # is handed between the extraordinary and the ordinary path). The continuation agrees with reflect(), which moves less
    # than pi between levels here, so no warning.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0)
    incident = Incident((0.6, 0.8j), polar_deg=40.0)
    table = lookup_table(cell, DriveMap.linear(16, 0.0, 5.0), WAVELENGTH, method="berreman", incident=incident)
    assert table.sampling["phase_branch"]["modulated"] == "continuation"
    assert np.max(np.abs(np.diff(table.phase_rad))) < math.pi
    for row, director in enumerate(table.directors):
        single = reflect(cell, WAVELENGTH, director=director, method="berreman", incident=incident)
        assert table.phase_rad[row] == single.phase_rad
        assert table.orthogonal_phase_rad[row] == single.orthogonal_phase_rad
    assert not [w for w in recwarn if issubclass(w.category, PhaseBranchWarning)]


def test_a_reflective_cover_on_a_weak_mirror_is_front_dominated_too():
    # Lossless, but the attenuated round trip (mirror_reflectance 0.5) is weaker than a (H, L)*3 cover's front
    # reflection: per-level branches jump by about 2 pi, the table's phases stay continuous.
    cell = dataclasses.replace(GT_CELL, cover_layers=GT_CELL.cover_layers[:6], mirror_reflectance=0.5)
    table = lookup_table(cell, DriveMap.linear(16, 0.0, 5.0), WAVELENGTH, method="berreman")
    single = np.array([reflect(cell, WAVELENGTH, director=d, method="berreman").phase_rad for d in table.directors])
    assert np.max(np.abs(np.diff(single))) > 6.0
    assert table.sampling["phase_branch"]["modulated"] == "centre"
    assert np.max(np.abs(np.diff(table.phase_rad))) < 0.5
    turns = (table.phase_rad - single) / (2 * math.pi)
    np.testing.assert_allclose(turns, np.round(turns), atol=1e-9)
    assert table.phase_rad[0] == single[0]


# Off the director's plane at oblique incidence a tilted director couples e and o: the extraordinary phase also enters
# the modulated element through e-o conversion, so its anchors (the round-trip factor, the front reflection) can wind
# between levels. Continue the boundary determinants rather than either scalar anchor.
COUPLED = {
    # an ITO-coated VA cell at 50 deg, 75 deg off the director's plane (4 levels): continuous stroke +6.606 rad
    "ito-va": (Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, alignment_azimuth_deg=75.0,
                    cover_layers=(GLASS, ITO), incident_index=1.0), 50.0, 4, 6.606),
    # an (H, L)*4 VA cell at 30 deg, 75 deg off the plane (8 levels): continuous stroke +6.285 rad
    "gt4-va": (Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, alignment_azimuth_deg=75.0,
                    cover_layers=GT_CELL.cover_layers, incident_index=1.0), 30.0, 8, 6.285),
}


@pytest.mark.parametrize("name", sorted(COUPLED))
def test_a_coupled_table_keeps_reflects_branch_where_it_is_continuous(name):
    # Both were labelled resolved and a whole turn off before the coupling test (strokes +0.323 and +0.002 rad). The
    # continuous phase rises by more than pi between two levels. No unresolved-phase warning is warranted.
    cell, polar, levels, stroke = COUPLED[name]
    incident = Incident((1, 0), polar_deg=polar)
    table = lookup_table(cell, DriveMap.linear(levels, 0.0, 5.0), WAVELENGTH, method="berreman", incident=incident)
    assert table.sampling["phase_branch"] == {"modulated": "continuation", "orthogonal": "continuation",
                                              "halvings_exhausted": False}
    for row, director in enumerate(table.directors):
        single = reflect(cell, WAVELENGTH, director=director, method="berreman", incident=incident)
        assert table.phase_rad[row] == single.phase_rad
        assert table.orthogonal_phase_rad[row] == single.orthogonal_phase_rad
        assert table.retardance_rad[row] == single.retardance_rad
    np.testing.assert_allclose(table.phase_rad, _continuous_phase(cell, incident, table.voltages_v, 0.01), rtol=0,
                               atol=1e-9)
    assert table.stroke_rad == pytest.approx(stroke, abs=1e-3)


def test_a_coupled_table_corrects_both_diagonals_and_retardance():
    # The bare ECB's per-level modulated phase ends a turn low and its orthogonal phase a turn high.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=75.0,
                incident_index=1.0)
    incident = Incident((1, 0), polar_deg=30.0)
    table = lookup_table(cell, DriveMap.linear(4, 0.0, 5.0), WAVELENGTH, method="berreman", incident=incident)
    assert table.sampling["phase_branch"]["modulated"] == "continuation"
    assert table.stroke_rad == pytest.approx(-4.603, abs=1e-3)
    # Independently unwrap both direct fields on a grid finer than a half turn per sample.
    fine = [reflect(cell, WAVELENGTH, voltage_v=v, method="berreman", incident=incident)
            for v in np.linspace(0, 5, 97)]
    for field, key in ((table.phase_rad, "phase_rad"), (table.orthogonal_phase_rad, "orthogonal_phase_rad")):
        raw = np.array([getattr(r, key) for r in fine])
        reference = np.unwrap(raw)
        assert np.max(np.abs(np.diff(reference))) < math.pi / 2
        assert abs(reference[-1] - raw[-1]) == pytest.approx(math.tau)
        np.testing.assert_allclose(field, reference[::32], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(table.retardance_rad, table.phase_rad - table.orthogonal_phase_rad)


def test_unsafe_scalar_crossing_is_not_overruled_by_resampling(monkeypatch):
    from os_optics_lc import device

    # This scalar branch is normally verified with a small margin. Demand a larger one here.
    cell = dataclasses.replace(REGIME_DIPS["silver-25"][0], mirror_reflectance=0.85182)
    monkeypatch.setattr(device, "BRANCH_CROSSING_SPARE", 0.1)
    with pytest.warns(PhaseBranchWarning, match="modulated element's phase branch is not resolved"):
        table = lookup_table(cell, DriveMap.linear(4, 0., 5.), WAVELENGTH, method="berreman")
    assert table.sampling["phase_branch"]["modulated"] == "unresolved"


def test_coupled_subpixel_rows_keep_both_table_branches():
    from os_optics_lc import subpixel_field

    cell = Cell(positive_material(), gap_um=3., mode="ECB", pretilt_deg=2., alignment_azimuth_deg=75.,
                incident_index=1.)
    incident = Incident((1, 0), polar_deg=30.)
    drive = DriveMap.linear(4, 0., 5.)
    table = subpixel_field(cell, drive, np.array([[0, 3]]), WAVELENGTH, pitch_mm=(0.004, 0.004),
                           oversampling=(2, 1), fringing_um=2., incident=incident, method="berreman", n_z=16).table
    assert len(table.levels) > 4 and table.sampling["phase_branch"]["orthogonal"] == "continuation"
    ref = lookup_table(cell, DriveMap.table(tuple(table.voltages_v)), WAVELENGTH,
                       method="berreman", incident=incident, n_z=16)
    np.testing.assert_allclose(table.phase_rad, ref.phase_rad, rtol=0, atol=1e-9)
    np.testing.assert_allclose(table.orthogonal_phase_rad, ref.orthogonal_phase_rad, rtol=0, atol=1e-9)


def test_a_coupled_continuation_stops_at_the_halving_limit(monkeypatch):
    from os_optics_lc import device

    cell, polar, levels, _ = COUPLED["gt4-va"]
    incident = Incident((1, 0), polar_deg=polar)
    monkeypatch.setattr(device, "CONTINUATION_MAX_HALVINGS", 1)
    with pytest.warns(PhaseBranchWarning) as caught:
        table = lookup_table(cell, DriveMap.linear(levels, 0., 5.), WAVELENGTH, method="berreman", incident=incident)
    assert any("CONTINUATION_MAX_HALVINGS" in str(w.message) for w in caught)
    assert table.sampling["phase_branch"] == {"modulated": "unresolved", "orthogonal": "unresolved",
                                              "halvings_exhausted": True}
    for row, director in enumerate(table.directors):
        single = reflect(cell, WAVELENGTH, director=director, method="berreman", incident=incident)
        assert table.phase_rad[row] == single.phase_rad
        assert table.orthogonal_phase_rad[row] == single.orthogonal_phase_rad


def test_coupling_is_rounding_where_e_and_o_decouple_and_large_where_they_do_not():
    # optics._coupling: zero to rounding at normal incidence (any azimuth) and in the director's plane; of the order of
    # the tilt off it, and of the probe's turn for an isotropic layer.
    from os_optics_lc.optics import DECOUPLED_TOL, _decoupled, _reflect

    va = COUPLED["ito-va"][0]
    for cell in (GT_CELL, va):
        for voltage in (0.0, 2.0, 5.0):
            director = solve_director(cell, voltage)
            plane = cell.alignment_azimuth_deg
            for polar, azimuth, expected in ((0.0, 0.0, True), (0.0, 47.0, True), (40.0, plane, True),
                                             (40.0, plane + 180.0, True), (40.0, 0.0, False),
                                             (40.0, plane + 90.0, False)):
                coupling = _reflect(cell, WAVELENGTH, director=director, method="berreman",
                                    incident=Incident((1, 0), polar_deg=polar, azimuth_deg=azimuth))[1].coupling
                assert _decoupled(coupling) is expected
                if expected:
                    assert coupling[0] < 1e-3 * DECOUPLED_TOL[0] and coupling[1] < 1e-3 * DECOUPLED_TOL[1]
                else:
                    assert max(coupling) > 1e-3

