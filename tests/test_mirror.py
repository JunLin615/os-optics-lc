"""Multilayer mirrors below the liquid crystal (#12): the stack against an independent Abeles characteristic-matrix
calculation (normal and oblique incidence, s and p, lossless and absorbing, a quarter-wave stopband), energy and
passivity, the Jones path against the Berreman one, and the phase branch of tables over such a mirror."""

from __future__ import annotations

import cmath
import dataclasses
import math
import warnings

import numpy as np
import pytest
from conftest import engine, negative_material, positive_material
from test_layers import _continuous_phase

from os_optics_lc import (Cell, DriveMap, Incident, Layer, Mirror, PhaseBranchWarning, lookup_table,
                          phase_only_fidelity, reflect)

WAVELENGTH = 633.0
K0 = 2 * math.pi / (WAVELENGTH * 1e-3)
N_H, N_L, N_GLASS = 2.35, 1.46, 1.52  # TiO2, SiO2, glass


def _quarter(n, wavelength_nm=WAVELENGTH, name="quarter wave"):
    return Layer(n, wavelength_nm * 1e-3 / (4 * n), name)


#: Aluminium near 633 nm.
ALUMINIUM = Mirror(substrate_index=1.37, substrate_extinction=7.62, name="aluminium")
#: Aluminium under two quarter-wave pairs (an enhanced mirror).
ENHANCED = Mirror(layers=(_quarter(N_H), _quarter(N_L)) * 2, substrate_index=1.37, substrate_extinction=7.62,
                  name="enhanced aluminium")
#: A lossless quarter-wave dielectric mirror, (H L)^8 H, on glass: what it does not reflect it transmits.
BRAGG = Mirror(layers=(_quarter(N_H), _quarter(N_L)) * 8 + (_quarter(N_H),), substrate_index=N_GLASS, name="bragg")
#: An absorbing film and a spacer on a perfect conductor.
COATED_CONDUCTOR = Mirror(layers=(Layer(1.46, 0.12, "spacer"), Layer(1.9, 0.05, "lossy", extinction=0.3)))
MIRRORS = {"aluminium": ALUMINIUM, "enhanced": ENHANCED, "bragg": BRAGG, "coated-conductor": COATED_CONDUCTOR}


def _abeles(layers_top_down, substrate, incident_index, xi, wavelength_nm=WAVELENGTH):
    """Abeles characteristic matrices of a stratified stack, for ``(p, s)``: the reflection coefficient of the
    tangential electric field, the power reflectance and the power transmittance into the substrate.

    ``layers_top_down``: ``(eps_x, eps_y, eps_z, t)`` from the incident medium downward, x in the plane of incidence (an
    isotropic layer has all three equal to ``N^2``); ``substrate``: its ``N`` (``None``: a perfect conductor). Each
    layer, for the wave of normal wavenumber ``k0 q`` and tangential admittance ``Y`` (``Y_s = q_s``, ``Y_p = eps_x /
    q_p``), maps the tangential ``(E, H)`` at its bottom to its top by ``[[cos d, -i sin d / Y], [-i Y sin d, cos d]]``,
    ``d = k0 q t`` (time dependence ``exp(-i omega t)``, ``Im q >= 0``); ``(B, C)`` at the top for unit ``E`` at the
    substrate gives ``r = (Y0 B - C) / (Y0 B + C)`` and ``T = 4 Y0 Re(Y_sub) / |Y0 B + C|^2``."""

    k0 = 2 * math.pi / (wavelength_nm * 1e-3)

    def wave(eps_x, eps_y, eps_z):
        q_s, q_p = cmath.sqrt(eps_y - xi * xi), cmath.sqrt(eps_x * (1 - xi * xi / eps_z))
        return (q_p, eps_x / q_p), (q_s, q_s)

    n2 = incident_index * incident_index
    out = []
    for pol in (0, 1):
        y0 = wave(n2, n2, n2)[pol][1]
        if substrate is None:
            field, y_sub = np.array([0, 1], dtype=complex), None
        else:
            y_sub = wave(*([substrate * substrate] * 3))[pol][1]
            field = np.array([1, y_sub], dtype=complex)
        for *eps, t in reversed(layers_top_down):
            q, y = wave(*eps)[pol]
            d = k0 * q * t
            field = np.array([[cmath.cos(d), -1j * cmath.sin(d) / y], [-1j * y * cmath.sin(d), cmath.cos(d)]]) @ field
        b, c = field
        r = (y0 * b - c) / (y0 * b + c)
        transmitted = 0.0 if y_sub is None else 4 * y0.real * y_sub.real / abs(y0 * b + c) ** 2
        out.append((r, abs(r) ** 2, transmitted))
    return out


def _iso(layer):
    n2 = layer.complex_index ** 2
    return (n2, n2, n2, layer.thickness_um)


def _local(result):
    """The reflection matrix in the (p, s) frame of the plane of incidence."""

    psi = math.radians(result.incident.azimuth_deg)
    rot = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])
    return rot.T @ result.jones_matrix @ rot


@pytest.mark.parametrize("name", MIRRORS)
@pytest.mark.parametrize("medium", [1.0, 1.5, 1.72])
def test_mirror_reflection_coefficient_matches_abeles(name, medium):
    mirror = MIRRORS[name]
    (r_p, _, _), (r_s, _, _) = _abeles([_iso(layer) for layer in mirror.layers], mirror.substrate_complex_index,
                                       medium, 0.0)
    r = mirror.reflection_coefficient(WAVELENGTH, medium)
    assert abs(r - r_s) < 1e-12 and abs(r - r_p) < 1e-12
    assert abs(r) <= 1


def test_bare_mirrors_reduce_to_fresnel_and_a_conductor():
    assert Mirror().reflection_coefficient(WAVELENGTH, 1.5) == -1
    assert Mirror((Layer(1.5, 0.3),)).reflection_coefficient(WAVELENGTH, 1.5) == pytest.approx(
        -cmath.exp(2j * K0 * 1.5 * 0.3), abs=1e-14)
    n = complex(1.37, 7.62)
    assert ALUMINIUM.reflection_coefficient(WAVELENGTH, 1.5) == pytest.approx((1.5 - n) / (1.5 + n), abs=1e-15)
    assert abs(ALUMINIUM.reflection_coefficient(WAVELENGTH, 1.0)) ** 2 == pytest.approx(0.91395, abs=1e-5)  # in air


def test_a_quarter_wave_mirror_has_its_stopband():
    # (H L)^8 H on glass seen from the ordinary index of a liquid crystal: at the design wavelength the admittance
    # (n_H / n_L)^16 n_H^2 / n_s gives R and a real r (phase pi, so 0 relative to a conductor); the first-order
    # stopband spans 2 / pi asin((n_H - n_L) / (n_H + n_L)) in relative wavenumber about it.
    medium = 1.5
    y = (N_H / N_L) ** 16 * N_H * N_H / N_GLASS
    r0 = BRAGG.reflection_coefficient(WAVELENGTH, medium)
    assert r0 == pytest.approx((medium - y) / (medium + y), abs=1e-12)
    assert abs(r0) ** 2 > 0.999 and abs(r0.imag) < 1e-12
    half = 2 / math.pi * math.asin((N_H - N_L) / (N_H + N_L))
    for g in np.linspace(-0.6, 0.6, 13) * half:  # inside the band
        r = BRAGG.reflection_coefficient(WAVELENGTH / (1 + g), medium)
        assert abs(r) ** 2 > 0.99
    for g in (-1.6 * half, 1.6 * half):  # outside it
        assert abs(BRAGG.reflection_coefficient(WAVELENGTH / (1 + g), medium)) ** 2 < 0.5
    # lossless: whatever it does not reflect is transmitted into the glass
    for g in np.linspace(-2, 2, 21) * half:
        wavelength = WAVELENGTH / (1 + g)
        (_, r_p, t_p), (_, r_s, t_s) = _abeles([_iso(layer) for layer in BRAGG.layers], N_GLASS, medium, 0.0,
                                               wavelength)
        assert r_s + t_s == pytest.approx(1, abs=1e-12)
        assert abs(BRAGG.reflection_coefficient(wavelength, medium)) ** 2 == pytest.approx(r_s, abs=1e-12)


# A homogeneous cell at 0 V (pretilt 0: the director flat along the alignment azimuth) is a uniaxial layer with its
# optic axis in the plane: in a plane of incidence along or across the director, s and p decouple and see diagonal
# permittivities, so the whole cell, covers and mirror stack included, is an exact Abeles stack.
ALIGNMENT_DEG = 10.0
ITO = Layer(1.9, 0.15, "ITO", extinction=0.02)
GLASS = Layer(1.52, 0.5, "glass")


@pytest.mark.parametrize("polar", [0.0, 30.0, 60.0])
@pytest.mark.parametrize("name", MIRRORS)
@pytest.mark.parametrize("across", [True, False], ids=["across-director", "along-director"])
@pytest.mark.parametrize("covers", [(), (GLASS, ITO)], ids=["bare", "glass-ito"])
def test_berreman_over_a_mirror_stack_matches_abeles(polar, name, across, covers):
    material = positive_material()
    n_o, n_e = material.indices(WAVELENGTH)
    mirror = MIRRORS[name]
    cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=0.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                cover_layers=covers, incident_index=1.0, mirror=mirror)
    azimuth = ALIGNMENT_DEG + (90.0 if across else 0.0)
    xi = math.sin(math.radians(polar))
    lc = (n_o**2, n_e**2, n_o**2) if across else (n_e**2, n_o**2, n_o**2)
    stack = [_iso(layer) for layer in covers] + [(*lc, cell.gap_um)] + [_iso(layer) for layer in mirror.layers]
    (r_p, big_r_p, t_p), (r_s, big_r_s, t_s) = _abeles(stack, mirror.substrate_complex_index, 1.0, xi)
    for jones, expected, power, transmitted in (((1, 0), r_p, big_r_p, t_p), ((0, 1), r_s, big_r_s, t_s)):
        psi = math.radians(azimuth)
        tangential = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]]) @ np.array(jones)
        result = reflect(cell, WAVELENGTH, voltage_v=0.0, method="berreman",
                         incident=Incident(tuple(tangential), polar_deg=polar, azimuth_deg=azimuth))
        local = _local(result)
        assert abs(local[0, 1]) < 1e-12 and abs(local[1, 0]) < 1e-12
        assert abs(local[(0, 0) if jones == (1, 0) else (1, 1)] - (-expected)) < 1e-12
        assert result.power_ratio == pytest.approx(power, abs=1e-12)
        assert 0 <= result.loss_ratio <= 1
        # what enters the substrate (glass carries it away, a metal absorbs it) is part of the loss, the layers absorb
        # the rest: energy closes for the lossless stack
        assert result.loss_ratio >= transmitted - 1e-12
        if name == "bragg" and not covers:
            assert result.power_ratio + transmitted == pytest.approx(1, abs=1e-12)
        else:
            assert result.loss_ratio > 1e-3


def test_a_bare_conductor_mirror_is_the_default_mirror():
    base = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=20.0,
                cover_layers=(GLASS,), incident_index=1.0)
    stacked = dataclasses.replace(base, mirror=Mirror())
    for method, incident in (("jones", Incident((1, 0))), ("berreman", Incident((1, 0))),
                             ("berreman", Incident((0.6, 0.8j), polar_deg=30.0, azimuth_deg=50.0))):
        for voltage in (0.0, 2.0, 5.0):
            a = reflect(base, WAVELENGTH, voltage_v=voltage, method=method, incident=incident)
            b = reflect(stacked, WAVELENGTH, voltage_v=voltage, method=method, incident=incident)
            np.testing.assert_allclose(b.jones_matrix, a.jones_matrix, rtol=0, atol=1e-14)
            assert (b.phase_rad, b.orthogonal_phase_rad) == (a.phase_rad, a.orthogonal_phase_rad)
    drive = DriveMap.linear(8, 0.0, 5.0)
    for incident in (Incident((1, 0)), Incident((1, 0), polar_deg=40.0, azimuth_deg=20.0)):
        a = lookup_table(base, drive, WAVELENGTH, method="berreman", incident=incident)
        b = lookup_table(stacked, drive, WAVELENGTH, method="berreman", incident=incident)
        np.testing.assert_allclose(b.phase_rad, a.phase_rad, rtol=0, atol=1e-12)
        assert b.sampling["phase_branch"] == a.sampling["phase_branch"]


@pytest.mark.parametrize("name", MIRRORS)
def test_a_mirror_stack_is_passive_at_any_incidence(name):
    # Off the director's plane, with a tilted director and elliptical light: never more power out than in.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=15.0,
                cover_layers=(GLASS, ITO), incident_index=1.0, mirror=MIRRORS[name])
    for voltage in (0.0, 1.5, 4.0):
        for polar, azimuth in ((0.0, 0.0), (35.0, 55.0), (70.0, -20.0)):
            for jones in ((1, 0), (0, 1), (0.6, 0.8j), (1, 1)):
                result = reflect(cell, WAVELENGTH, voltage_v=voltage, method="berreman",
                                 incident=Incident(jones, polar_deg=polar, azimuth_deg=azimuth))
                assert 0 < result.power_ratio < 1


def test_a_lossless_stack_on_a_conductor_keeps_all_the_power():
    mirror = Mirror(layers=(_quarter(N_H), _quarter(N_L)) * 3)
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=15.0,
                cover_layers=(GLASS, Layer(1.9, 0.15)), incident_index=1.0, mirror=mirror)
    for voltage in (0.0, 2.0, 5.0):
        for polar, azimuth in ((0.0, 0.0), (35.0, 55.0)):
            result = reflect(cell, WAVELENGTH, voltage_v=voltage, method="berreman",
                             incident=Incident((0.6, 0.8j), polar_deg=polar, azimuth_deg=azimuth))
            assert abs(result.loss_ratio) < 1e-12


# The Jones round trip against Berreman at normal incidence, index-matched (no cover, the incident medium at n_o): the
# ordinary wave meets no interface but the mirror, so both give exactly the stack's reflection; the extraordinary wave
# differs by the liquid crystal's own interface reflections only, and both put each phase on the same branch.
@pytest.mark.parametrize("name", MIRRORS)
@pytest.mark.parametrize("mode", ["ECB", "VA"])
def test_jones_and_berreman_agree_over_a_mirror_stack(name, mode):
    from os_optics_lc.director import solve_director
    from os_optics_lc.optics import _berreman, _jones

    material = positive_material() if mode == "ECB" else negative_material()
    cell = Cell(material, gap_um=3.0, mode=mode, pretilt_deg=2.0 if mode == "ECB" else 88.0,
                alignment_azimuth_deg=25.0, mirror=MIRRORS[name])
    n_o, n_e = material.indices(WAVELENGTH)
    m_o = -MIRRORS[name].reflection_coefficient(WAVELENGTH, n_o)
    front = (n_e - n_o) / (n_e + n_o)  # the largest the extraordinary wave's interfaces reflect
    for voltage in (0.0, 2.0, 5.0):
        director = solve_director(cell, voltage)
        j = reflect(cell, WAVELENGTH, director=director)
        b = reflect(cell, WAVELENGTH, director=director, method="berreman")
        a = math.radians(cell.alignment_azimuth_deg)
        axis = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        j_ab, b_ab = (axis.T @ r.jones_matrix @ axis for r in (j, b))
        expected_bb = m_o * cmath.exp(2j * K0 * n_o * cell.gap_um)
        assert abs(j_ab[1, 1] - expected_bb) < 1e-12 and abs(b_ab[1, 1] - expected_bb) < 1e-12
        assert j.orthogonal_phase_rad == pytest.approx(b.orthogonal_phase_rad, abs=1e-9)
        assert abs(j_ab[0, 0] - b_ab[0, 0]) < 3 * front  # the liquid crystal's own interfaces
        assert abs(j.phase_rad - b.phase_rad) < 4 * front
        # the same round-trip estimates, mirror phase included
        _, j_a, j_b, _, _ = _jones(cell, director, WAVELENGTH, Incident())
        _, b_a, b_b, _, _ = _berreman(cell, director, WAVELENGTH, Incident())
        assert j_a == pytest.approx(b_a, abs=1e-9) and j_b == pytest.approx(b_b, abs=1e-9)


def test_the_mirror_phase_is_on_its_principal_branch():
    # A spacer matched to the ordinary index on a conductor: the ordinary wave's mirror phase is the spacer's round
    # trip, 2 k0 n_o t, taken in (-pi, pi] (a whole-turn convention), in both methods.
    material = positive_material()
    n_o, _ = material.indices(WAVELENGTH)
    cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=2.0)
    for round_trip in (0.75 * math.pi, 1.25 * math.pi):
        spacer = Layer(n_o, round_trip / (2 * K0 * n_o), "matched spacer")
        stacked = dataclasses.replace(cell, mirror=Mirror((spacer,)))
        expected = round_trip if round_trip < math.pi else round_trip - 2 * math.pi
        for voltage in (0.0, 2.0, 5.0):
            for method in ("jones", "berreman"):
                plain = reflect(cell, WAVELENGTH, voltage_v=voltage, method=method)
                shifted = reflect(stacked, WAVELENGTH, voltage_v=voltage, method=method)
                assert shifted.orthogonal_phase_rad - plain.orthogonal_phase_rad == pytest.approx(expected, abs=1e-9)


# Tables over a mirror stack (LookupTable, *Branch*): the mirror's extraordinary reflection is the w the test sweeps.
# Decoupled (normal incidence, or in the director's plane) each table follows the continuous phase at every level
# count: "round_trip" where the attenuated round trip outweighs the front reflection (a metal, an enhanced metal, a
# Bragg mirror in its stopband, and off it where it still reflects enough), "centre" where the front outweighs it (a
# weak mirror: a Bragg stack off its band at 40 deg, bare glass under a reflecting front).
TABLE_CELLS = {
    "enhanced": Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=20.0,
                     cover_layers=(GLASS, ITO), incident_index=1.0, mirror=ENHANCED),
    "bragg": Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=20.0,
                  cover_layers=(GLASS,), incident_index=1.0, mirror=BRAGG),
    "weak": Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=20.0,
                 cover_layers=(GLASS, Layer(2.3, 0.08, "high index")), incident_index=1.0,
                 mirror=Mirror(substrate_index=N_GLASS)),
    "va-aluminium": Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, alignment_azimuth_deg=20.0,
                         mirror=ALUMINIUM),
}


@pytest.mark.parametrize("name, wavelength, polar, regime", [
    ("enhanced", 633.0, 0.0, "round_trip"), ("enhanced", 633.0, 40.0, "round_trip"),
    ("bragg", 633.0, 0.0, "round_trip"), ("bragg", 633.0, 40.0, "round_trip"), ("bragg", 800.0, 0.0, "round_trip"),
    ("bragg", 800.0, 40.0, "centre"), ("weak", 633.0, 0.0, "centre"), ("weak", 633.0, 40.0, "centre"),
    ("va-aluminium", 633.0, 0.0, "round_trip"), ("va-aluminium", 633.0, 40.0, "round_trip"),
])
def test_a_table_over_a_mirror_stack_follows_the_continuous_phase(name, wavelength, polar, regime, monkeypatch,
                                                                    recwarn):
    import test_layers

    monkeypatch.setattr(test_layers, "WAVELENGTH", wavelength)  # the continuous reference's wavelength
    cell = TABLE_CELLS[name]
    incident = Incident((1, 0), polar_deg=polar, azimuth_deg=cell.alignment_azimuth_deg)
    fine = lookup_table(cell, DriveMap.linear(16, 0.0, 5.0), wavelength, method="berreman", incident=incident)
    assert fine.sampling["phase_branch"] == {"modulated": regime, "orthogonal": "reflect", "halvings_exhausted": False}
    np.testing.assert_allclose(fine.phase_rad, _continuous_phase(cell, incident, fine.voltages_v, 0.05), rtol=0,
                               atol=1e-9)
    single = np.array([reflect(cell, wavelength, director=d, method="berreman", incident=incident).phase_rad
                       for d in fine.directors])
    turns = (fine.phase_rad - single) / (2 * math.pi)
    np.testing.assert_allclose(turns, np.round(turns), rtol=0, atol=1e-9)
    assert fine.phase_rad[0] == single[0]
    for levels, every in ((2, 15), (4, 5), (6, 3)):
        coarse = lookup_table(cell, DriveMap.linear(levels, 0.0, 5.0), wavelength, method="berreman",
                              incident=incident)
        np.testing.assert_allclose(coarse.phase_rad, fine.phase_rad[::every], rtol=0, atol=1e-9)
        np.testing.assert_allclose(coarse.orthogonal_phase_rad, fine.orthogonal_phase_rad[::every], rtol=0, atol=1e-9)
    assert not [w for w in recwarn if issubclass(w.category, PhaseBranchWarning)]


def test_a_coupled_table_over_a_mirror_stack_claims_no_branch():
    # Off the director's plane the tilted director couples e and o (and the stack's s / p split is not a / b): every
    # row keeps reflect()'s branch.
    cell = TABLE_CELLS["weak"]
    incident = Incident((1, 0), polar_deg=25.0, azimuth_deg=60.0)
    with pytest.warns(PhaseBranchWarning, match="not resolved"):
        table = lookup_table(cell, DriveMap.linear(16, 0.0, 5.0), WAVELENGTH, method="berreman", incident=incident)
    assert table.sampling["phase_branch"]["modulated"] == "unresolved"
    for row, director in enumerate(table.directors):
        assert table.phase_rad[row] == reflect(cell, WAVELENGTH, director=director, method="berreman",
                                               incident=incident).phase_rad


def test_a_jones_table_over_a_mirror_stack_is_on_the_berreman_branch():
    cell = TABLE_CELLS["va-aluminium"]
    drive = DriveMap.linear(8, 0.0, 5.0)
    jones = lookup_table(cell, drive, WAVELENGTH)
    berreman = lookup_table(cell, drive, WAVELENGTH, method="berreman")
    assert jones.sampling["phase_branch"]["modulated"] == "reflect"
    np.testing.assert_allclose(jones.phase_rad, berreman.phase_rad, rtol=0, atol=0.05)
    np.testing.assert_allclose(jones.orthogonal_phase_rad, berreman.orthogonal_phase_rad, rtol=0, atol=1e-9)
    # the stack's loss is in the amplitudes: |m_o| on the orthogonal axis
    n_o, _ = cell.material.indices(WAVELENGTH)
    loss = abs(ALUMINIUM.reflection_coefficient(WAVELENGTH, n_o))
    np.testing.assert_allclose(jones.orthogonal_amplitude, loss, rtol=0, atol=1e-12)
    np.testing.assert_allclose(berreman.orthogonal_amplitude, loss, rtol=0, atol=1e-12)


def test_fidelity_reports_the_mirror_loss_the_engine_orthogonal_axis_misses():
    # With a declared mirror the engine's reflectance is 1: the orthogonal axis's loss is what the phase-only model
    # misses, and phase_only_fidelity reports it.
    cell = TABLE_CELLS["va-aluminium"]
    report = phase_only_fidelity(cell, lookup_table(cell, DriveMap.linear(6, 0.0, 5.0), WAVELENGTH))
    n_o, _ = cell.material.indices(WAVELENGTH)
    np.testing.assert_allclose(report.orthogonal_amplitude_error,
                               abs(ALUMINIUM.reflection_coefficient(WAVELENGTH, n_o)) - 1, atol=1e-12)
    other = dataclasses.replace(cell, mirror=ENHANCED)
    table = lookup_table(cell, DriveMap.linear(6, 0.0, 5.0), WAVELENGTH)
    # the error names the mirror stack, not the alignment azimuth or the scalar reflectance
    with pytest.raises(ValueError, match=r"another mirror stack \(mirror 'enhanced aluminium', not mirror "
                                         r"'aluminium'") as refused:
        phase_only_fidelity(cell, table, engine_table=lookup_table(other, DriveMap.linear(6, 0.0, 5.0), WAVELENGTH))
    assert "azimuth" not in str(refused.value) and "reflectance" not in str(refused.value)
    # the same stack under other names (its own and its layers') is the same mirror for the engine
    renamed = dataclasses.replace(cell, mirror=dataclasses.replace(ALUMINIUM, name="Al electrode"))
    held = lookup_table(renamed, DriveMap.linear(6, 0.0, 5.0), WAVELENGTH)
    assert phase_only_fidelity(cell, table, engine_table=held).max_matrix_error == pytest.approx(
        report.max_matrix_error, rel=0, abs=1e-12)
    labelled = dataclasses.replace(ENHANCED, name="x", layers=tuple(dataclasses.replace(layer, name="coat")
                                                                     for layer in ENHANCED.layers))
    assert labelled._physical() == ENHANCED._physical() and labelled != ENHANCED


def test_a_mirror_mismatch_names_what_differs_when_the_names_are_shared():
    # #74: two stacks under one name gave "mirror 'mirror', not mirror 'mirror'". The error now states the differing
    # layer, layer count or substrate, with the values.
    drive = DriveMap.linear(4, 0.0, 5.0)
    base = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                mirror=Mirror((Layer(1.46, 0.1), Layer(2.35, 0.07)), substrate_index=1.37, substrate_extinction=7.62))
    table = lookup_table(base, drive, WAVELENGTH)
    cases = {
        Mirror((Layer(1.46, 0.1), Layer(2.35, 0.08)), substrate_index=1.37, substrate_extinction=7.62):
            r"mirror stack \(layer 2 from the liquid crystal is 2\.35 \+ 0i, 0\.08 um, not 2\.35 \+ 0i, 0\.07 um\)",
        Mirror((Layer(1.46, 0.1),), substrate_index=1.37, substrate_extinction=7.62):
            r"mirror stack \(1 layer\(s\), not 2\)",
        Mirror((Layer(1.46, 0.1), Layer(2.35, 0.07)), substrate_index=1.37, substrate_extinction=7.0):
            r"mirror stack \(substrate 1\.37 \+ 7i, not 1\.37 \+ 7\.62i\)",
        Mirror((Layer(1.46, 0.1), Layer(2.35, 0.07))):
            r"mirror stack \(substrate a perfect conductor, not 1\.37 \+ 7\.62i\)",
        # a difference beyond ten significant digits still prints two different values
        Mirror((Layer(1.46, 0.1), Layer(2.35, 0.07 * (1 + 1e-12))), substrate_index=1.37, substrate_extinction=7.62):
            r"layer 2 from the liquid crystal is 2\.35 \+ 0i, 0\.07000000000007 um, not 2\.35 \+ 0i, 0\.07 um\)",
    }
    for mirror, message in cases.items():
        assert mirror.name == base.mirror.name == "mirror"
        held = lookup_table(dataclasses.replace(base, mirror=mirror), drive, WAVELENGTH)
        with pytest.raises(ValueError, match=message) as refused:
            phase_only_fidelity(base, table, engine_table=held)
        assert "'mirror', not mirror 'mirror'" not in str(refused.value)
    # a declared mirror against the scalar one names the kinds
    scalar = lookup_table(dataclasses.replace(base, mirror=None), drive, WAVELENGTH)
    with pytest.raises(ValueError, match=r"mirror stack \(the scalar mirror, not mirror 'mirror'\)"):
        phase_only_fidelity(base, table, engine_table=scalar)


def test_a_thermal_model_keeps_the_mirror():
    from os_optics_lc import Thermal, at_temperature

    cell = TABLE_CELLS["enhanced"]
    hot = at_temperature(cell, Thermal(reference_c=25.0), 30.0)
    assert hot.mirror == cell.mirror


def test_mirror_declarations_are_validated():
    material = positive_material()
    with pytest.raises(ValueError, match="leave mirror_reflectance at 1"):
        Cell(material, 3.0, mirror_reflectance=0.9, mirror=ALUMINIUM)
    with pytest.raises(ValueError, match="Mirror"):
        Cell(material, 3.0, mirror=Layer(1.5, 0.1))
    with pytest.raises(ValueError, match="Layer"):
        Mirror(layers=(1.5,))
    with pytest.raises(ValueError, match="positive"):
        Mirror(substrate_index=0.0)
    with pytest.raises(ValueError, match="gain"):
        Mirror(substrate_index=1.4, substrate_extinction=-1.0)
    with pytest.raises(ValueError, match="needs a substrate_index"):
        Mirror(substrate_extinction=1.0)
    assert Mirror((Layer(1.5, 0.1),)).layers == (Layer(1.5, 0.1),)  # a list or tuple of layers
    assert Mirror([Layer(1.5, 0.1)]) == Mirror((Layer(1.5, 0.1),))
    with pytest.raises(ValueError, match="medium_index"):
        ALUMINIUM.reflection_coefficient(WAVELENGTH, 0.0)


def test_a_mirror_layer_beyond_floating_point_range_is_refused():
    thick = Mirror(layers=(Layer(1.4, 50.0, "thick metal", extinction=7.6),), substrate_index=1.5)
    cell = Cell(positive_material(), 3.0, mirror=thick)
    for method in ("jones", "berreman"):
        with pytest.raises(ValueError, match="as the mirror's substrate"):
            reflect(cell, WAVELENGTH, voltage_v=1.0, method=method)


def test_a_negative_zero_extinction_is_the_lossless_substrate_past_its_critical_angle():
    # Mirror(..., substrate_extinction=-0.0) passes validation (-0.0 is not negative). Kept as -0.0 it made
    # Im(N^2) = -0, and past the substrate's critical angle cmath.sqrt then took the growing root: the reflection came
    # out as the conjugate of the lossless substrate's (#69). It is stored as +0.0, and the root is the decaying one
    # regardless.
    mirror = Mirror((Layer(1.46, 0.2),), substrate_index=1.2, substrate_extinction=-0.0)
    assert math.copysign(1.0, mirror.substrate_extinction) == 1.0
    assert math.copysign(1.0, Layer(1.5, 0.1, extinction=-0.0).extinction) == 1.0
    lossless = Mirror((Layer(1.46, 0.2),), substrate_index=1.2)
    material = positive_material()
    cells = [Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=0.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                  incident_index=1.7, mirror=m) for m in (lossless, mirror)]
    for polar in (50.0, 60.0):  # 1.7 sin(polar) above 1.2 (past the critical angle, 44.9 deg) at both
        assert 1.7 * math.sin(math.radians(polar)) > 1.2
        incident = Incident((1.0, 0.0), polar_deg=polar, azimuth_deg=0.0)
        expected, got = (reflect(c, WAVELENGTH, voltage_v=0.0, method="berreman", incident=incident) for c in cells)
        np.testing.assert_allclose(got.jones_matrix, expected.jones_matrix, rtol=0, atol=1e-13)
        assert abs(got.loss_ratio) < 1e-12

    # the stack's own root choice, given an N^2 whose imaginary part is a negative zero (as before the fix)
    from os_optics_lc.optics import _mirror_fields

    xi = 1.7 * math.sin(math.radians(60.0))
    raw = object.__new__(Mirror)
    for name, value in (("layers", ()), ("substrate_index", 1.2), ("substrate_extinction", -0.0), ("name", "raw"),
                        ("wavelength_nm", None)):
        object.__setattr__(raw, name, value)
    assert math.copysign(1.0, raw.substrate_complex_index.imag) == -1.0
    fields, _ = _mirror_fields(raw, K0, xi)
    q = fields[2, 1]  # eta_y of the s wave: q
    assert q.imag > 0 and abs(q.real) < 1e-15  # evanescent, decaying into the substrate
    good, _ = _mirror_fields(Mirror(substrate_index=1.2), K0, xi)
    np.testing.assert_array_equal(fields, good)


def test_a_mirror_declared_at_one_wavelength_warns_at_another():
    from os_optics_lc import MirrorDispersionWarning

    declared = dataclasses.replace(ALUMINIUM, wavelength_nm=WAVELENGTH)
    assert declared.wavelength_nm == WAVELENGTH and ALUMINIUM.wavelength_nm is None
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                mirror=declared)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # at its own wavelength (and undeclared) nothing warns
        declared.reflection_coefficient(WAVELENGTH, 1.5)
        ALUMINIUM.reflection_coefficient(532.0, 1.5)
        for method in ("jones", "berreman"):
            reflect(cell, WAVELENGTH, voltage_v=2.0, method=method)
    with pytest.warns(MirrorDispersionWarning, match=r"'aluminium' was declared at 633 nm and is used at 532 nm"):
        declared.reflection_coefficient(532.0, 1.5)
    for method in ("jones", "berreman"):
        with pytest.warns(MirrorDispersionWarning) as caught:
            result = reflect(cell, 532.0, voltage_v=2.0, method=method)
        assert len(caught) == 1 and caught[0].filename == __file__  # once per reflection, at the caller
        # the values are taken unchanged: the reflection is the undeclared mirror's
        plain = reflect(dataclasses.replace(cell, mirror=ALUMINIUM), 532.0, voltage_v=2.0, method=method)
        np.testing.assert_array_equal(result.jones_matrix, plain.jones_matrix)
    with pytest.warns(MirrorDispersionWarning):
        lookup_table(cell, DriveMap.linear(3, 0.0, 4.0), 532.0)
    with pytest.raises(ValueError, match="wavelength_nm must be positive"):
        dataclasses.replace(ALUMINIUM, wavelength_nm=0.0)


def test_a_table_warns_of_a_declared_mirror_once_per_call_at_the_caller():
    # #74: lookup_table warned once per level, and attributed the warning to the package. One check per call now, at
    # the caller, also through the functions that build several tables (temperature_sensitivity builds three).
    from os_optics_lc import MirrorDispersionWarning, Thermal, temperature_sensitivity

    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                mirror=dataclasses.replace(ALUMINIUM, wavelength_nm=WAVELENGTH))
    drive = DriveMap.linear(5, 0.0, 4.0)
    calls = {
        "lookup_table": lambda: lookup_table(cell, drive, 532.0),
        "berreman lookup_table": lambda: lookup_table(cell, drive, 532.0, method="berreman"),
        "temperature_sensitivity": lambda: temperature_sensitivity(cell, Thermal(reference_c=25.0), drive, 532.0,
                                                                   30.0),
    }
    for name, call in calls.items():
        with pytest.warns(MirrorDispersionWarning, match="used at 532 nm") as caught:
            call()
        assert [w.filename for w in caught] == [__file__], name
    # a second call warns again (once per call, not once per session)
    for _ in range(2):
        with pytest.warns(MirrorDispersionWarning) as caught:
            lookup_table(cell, drive, 532.0)
        assert len(caught) == 1
    # a single reflection still warns once, at the caller
    with pytest.warns(MirrorDispersionWarning) as caught:
        reflect(cell, 532.0, voltage_v=1.0)
    assert len(caught) == 1 and caught[0].filename == __file__
    # a fit reflects inside scipy's least_squares callback: its warnings are still the caller's, once per wavelength
    from os_optics_lc import PhaseCurve, fit_cell, fit_stroke

    small = DriveMap.linear(3, 0.0, 4.0)
    data = [(w, 1.0) for w in (532.0, 808.0)]
    fits = {
        "fit_stroke": lambda: fit_stroke(cell, small, data, fit=("ne_a",)),
        "fit_cell": lambda: fit_cell(cell, small, [PhaseCurve(w, (0, 2), (0.0, -s), 0.02) for w, s in data],
                                     fit=("ne_a",)),
    }
    for name, call in fits.items():
        with pytest.warns(MirrorDispersionWarning) as caught:
            call()
        assert sorted(str(w.message).split(" used at ")[1].split(" nm")[0] for w in caught) == ["532", "808"], name
        assert [w.filename for w in caught] == [__file__] * 2, name


def test_a_mirror_substrate_past_its_critical_angle_reflects_totally():
    # A lossless low-index substrate under a spacer, past its critical angle in the liquid crystal: the substrate's
    # wave is evanescent (Im q > 0), and the lossless stack keeps all the power.
    material = positive_material()
    cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=0.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                incident_index=1.7, mirror=Mirror((Layer(1.46, 0.2),), substrate_index=1.2))
    polar = 55.0
    xi = 1.7 * math.sin(math.radians(polar))
    assert 1.2 < xi < material.indices(WAVELENGTH)[0]
    result = reflect(cell, WAVELENGTH, voltage_v=0.0, method="berreman",
                     incident=Incident((0.6, 0.8j), polar_deg=polar, azimuth_deg=ALIGNMENT_DEG + 90.0))
    assert abs(result.loss_ratio) < 1e-12


@engine
def test_a_phase_response_over_a_mirror_stack_carries_its_reflection():
    from os_optics_lc.engine import to_modulator_model, to_phase_response

    cell = TABLE_CELLS["enhanced"]
    drive = DriveMap.linear(8, 0.0, 5.0)
    table = lookup_table(cell, drive, WAVELENGTH)
    payload = to_phase_response(cell, drive, WAVELENGTH)
    amplitude = np.array([float(v) for v in payload["amplitude"]])
    np.testing.assert_allclose(amplitude, table.amplitude, rtol=0, atol=1e-9)
    assert np.max(amplitude) < 0.95
    model = to_modulator_model(cell, drive, [WAVELENGTH, 532.0], pixel_count=(4, 4), pitch_mm=(0.008, 0.008),
                               fill_factor=0.9)
    assert model["reflectance"] == "1"


@engine
def test_an_engine_model_warns_of_a_declared_mirror_once_per_wavelength_at_the_caller():
    # #74: the adapter's tables warn once per call and wavelength, at the caller, not once per level inside the package
    from os_optics_lc import MirrorDispersionWarning
    from os_optics_lc.engine import to_modulator_model, to_phase_response

    cell = dataclasses.replace(TABLE_CELLS["enhanced"],
                               mirror=dataclasses.replace(ENHANCED, wavelength_nm=WAVELENGTH))
    drive = DriveMap.linear(6, 0.0, 5.0)
    with pytest.warns(MirrorDispersionWarning, match="used at 532 nm") as caught:
        to_phase_response(cell, drive, 532.0)
    assert [w.filename for w in caught] == [__file__]
    with pytest.warns(MirrorDispersionWarning) as caught:
        to_modulator_model(cell, drive, [WAVELENGTH, 532.0, 450.0], pixel_count=(4, 4), pitch_mm=(0.008, 0.008),
                           fill_factor=0.9)
    assert sorted(str(w.message).split("used at ")[1][:6] for w in caught) == ["450 nm", "532 nm"]
    assert {w.filename for w in caught} == {__file__}
