"""Polarization coupling (#27): the whole per-level reflection matrix in the engine's ``(a_t, b_t)`` frame
(``engine_reflection_matrix``) and its opt-in export (``coupling="include"``).

The physics checks need no engine. The export tests are engine tests: ``coupling="omit"`` (default) writes exactly what
it wrote before and ``"include"`` is refused by an engine contract without the reflection-matrix fields (os-optics
older than 0.19); the ``engine_jones`` tests run only on a contract that has them and skip otherwise.
"""

from __future__ import annotations

import dataclasses
import math
import types

import numpy as np
import pytest

from os_optics_lc import (
    Cell,
    DriveMap,
    Incident,
    Layer,
    engine_frame,
    engine_reflection_matrix,
    lookup_table,
    pattern_field,
    phase_only_fidelity,
)
from os_optics_lc import engine as adapter
from os_optics_lc.engine import (
    JONES_RESPONSE_FIELDS,
    EngineSupportError,
    device_plane_field,
    to_modulator_model,
    to_phase_response,
)

from conftest import engine, engine_jones, has_jones_contract, negative_material, positive_material

WAVELENGTH = 532.0
ALIGNMENT_DEG = 30.0


@pytest.fixture
def cell() -> Cell:
    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                mirror_reflectance=0.9)


@pytest.fixture
def lossless() -> Cell:
    """A lossless stack on a perfect mirror (index-matched top, no cover): every reflection matrix is unitary."""

    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=ALIGNMENT_DEG)


@pytest.fixture
def drive() -> DriveMap:
    return DriveMap.linear(8, 0.0, 5.0)


def _oblique(cell: Cell, drive: DriveMap, polar_deg: float, azimuth_deg: float):
    a = math.radians(cell.alignment_azimuth_deg)
    incident = Incident((math.cos(a), math.sin(a)), polar_deg=polar_deg, azimuth_deg=azimuth_deg)
    return lookup_table(cell, drive, WAVELENGTH, incident=incident, method="berreman")


def _singular_values(matrices: np.ndarray) -> np.ndarray:
    return np.linalg.svd(matrices, compute_uv=False)


# ------------------------------------------------------------------------------------------------ the matrix (no engine)


def test_engine_frame_at_normal_incidence_is_a_and_minus_b():
    a = math.radians(ALIGNMENT_DEG)
    q = engine_frame(ALIGNMENT_DEG)
    # a_t = a; b_t = d x a with d = -Z: a turned -90 deg (the library's b turned by pi)
    assert np.allclose(q, [[math.cos(a), math.sin(a)], [math.sin(a), -math.cos(a)]], rtol=0, atol=1e-15)


@engine
def test_engine_frame_is_the_engines_modulated_basis():
    # The engine's own decomposition (os_optics.optics.modulator.modulated_basis, on engine main): a_t across the ray
    # nearest the axis and b_t = d x a_t. The library's Q holds their tangential components.
    from os_optics.optics.modulator import modulated_basis

    for polar, azimuth, alignment in [(0.0, 0.0, 30.0), (20.0, 75.0, 30.0), (35.0, -10.0, 30.0), (60.0, 200.0, -15.0)]:
        p, az, al = (math.radians(v) for v in (polar, azimuth, alignment))
        d = np.array([[math.sin(p) * math.cos(az), math.sin(p) * math.sin(az), -math.cos(p)]])
        a_t, b_t, ok = modulated_basis(d, np.array([math.cos(al), math.sin(al), 0.0]), 1e-12)
        assert bool(ok[0])
        assert np.allclose(engine_frame(alignment, polar, azimuth), np.array([a_t[0, :2], b_t[0, :2]]).T, rtol=0, atol=1e-15)


@pytest.mark.parametrize("method", ["jones", "berreman"])
def test_untwisted_cell_at_normal_incidence_has_no_coupling(cell, drive, method):
    # The director lies in the plane of +Z and a: at normal incidence the cell is a linear retarder along a and b, so
    # the matrix is diagonal in that frame, whatever the stack (cover layer, lossy mirror).
    cell = dataclasses.replace(cell, cover_layers=(Layer(1.52, 0.5),))
    table = lookup_table(cell, drive, WAVELENGTH, method=method)
    n = engine_reflection_matrix(table)
    s = math.sqrt(cell.mirror_reflectance)
    assert np.max(np.abs(n[:, 0, 1])) <= 1e-14 and np.max(np.abs(n[:, 1, 0])) <= 1e-14
    assert np.allclose(np.abs(n[:, 0, 0]), table.amplitude / s, rtol=0, atol=1e-14)
    assert np.allclose(np.abs(n[:, 1, 1]), table.orthogonal_amplitude / s, rtol=0, atol=1e-14)
    assert np.allclose(np.angle(n[:, 0, 0] / n[:, 1, 1]), np.angle(np.exp(1j * table.retardance_rad)), rtol=0, atol=1e-12)
    if method == "jones":  # no interfaces: the orthogonal axis keeps the mirror's amplitude exactly
        assert np.allclose(np.abs(n[:, 1, 1]), 1.0, rtol=0, atol=1e-14)


def test_the_matrix_at_normal_incidence_is_the_tangential_one_with_b_reversed(cell, drive):
    table = _oblique(dataclasses.replace(cell, mirror_reflectance=1.0), drive, 0.0, 0.0)
    a = math.radians(ALIGNMENT_DEG)
    axes = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    t = np.einsum("ij,njk,kl->nil", axes.T, table.jones, axes)  # [[R_aa, R_ab], [R_ba, R_bb]], library b
    n = engine_reflection_matrix(table)
    flip = np.diag([1.0, -1.0])
    assert np.allclose(n, flip @ t @ flip, rtol=0, atol=1e-14)


@pytest.mark.parametrize("plane_deg", [ALIGNMENT_DEG, ALIGNMENT_DEG + 180.0])
def test_oblique_incidence_in_the_director_plane_has_no_coupling(lossless, drive, plane_deg):
    # The director lies in the plane of +Z and a: incidence in that plane keeps it a mirror plane of the problem, so TM
    # (a_t) and TE (b_t) do not mix. (In the plane of b the tilted director leans out of the plane of incidence and the
    # axes couple: the tests below.)
    n = engine_reflection_matrix(_oblique(lossless, drive, 25.0, plane_deg))
    assert np.max(np.abs(n[:, 0, 1])) <= 1e-13 and np.max(np.abs(n[:, 1, 0])) <= 1e-13


def test_oblique_incidence_in_the_plane_of_b_couples_a_tilted_director(lossless, drive):
    n = engine_reflection_matrix(_oblique(lossless, drive, 25.0, ALIGNMENT_DEG + 90.0))
    coupling = np.abs(n[:, 0, 1])
    assert coupling[0] < 0.05 < np.max(coupling)  # (level 0: the 2 deg pretilt alone; driven levels tilt further)


@pytest.mark.parametrize(("polar_deg", "azimuth_deg"), [(0.0, 0.0), (20.0, 75.0), (35.0, -10.0), (60.0, 120.0)])
def test_a_lossless_cell_is_unitary_in_the_engine_frame(lossless, drive, polar_deg, azimuth_deg):
    # In (a_t, b_t) the components are orthonormal transverse fields: a lossless stack on a perfect mirror conserves
    # power, so every singular value is 1, also off the planes of the axes, where the tangential matrix is not unitary.
    table = _oblique(lossless, drive, polar_deg, azimuth_deg)
    sv = _singular_values(engine_reflection_matrix(table))
    assert np.max(np.abs(sv - 1.0)) <= 1e-12
    if polar_deg and (azimuth_deg - ALIGNMENT_DEG) % 90:
        tangential = _singular_values(table.jones)
        assert np.max(tangential) > 1.01 and np.min(tangential) < 0.99


@pytest.mark.parametrize(("polar_deg", "azimuth_deg"), [(0.0, 0.0), (20.0, 75.0), (40.0, -30.0)])
def test_a_lossy_cell_is_passive_in_the_engine_frame(drive, polar_deg, azimuth_deg):
    # Physical passivity: sqrt(R_m) N reflects at most the incident power (singular values <= 1); an absorbing cover
    # and a lossy mirror make it strict. (Relative to sqrt(R_m) alone, interface resonances can exceed 1: the
    # adapter's overshoot.)
    cell = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                mirror_reflectance=0.8, cover_layers=(Layer(1.9, 0.05, extinction=0.01),))
    n = engine_reflection_matrix(_oblique(cell, drive, polar_deg, azimuth_deg))
    sv = _singular_values(math.sqrt(cell.mirror_reflectance) * n)
    assert np.max(sv) <= 1.0 + 1e-12
    assert np.max(sv) < 0.999


def test_off_the_axis_planes_oblique_incidence_couples_the_axes(lossless, drive):
    n = engine_reflection_matrix(_oblique(lossless, drive, 20.0, ALIGNMENT_DEG + 45.0))
    assert np.min(np.abs(n[:, 0, 1])) > 1e-3 and np.min(np.abs(n[:, 1, 0])) > 1e-3


def test_the_coupling_moduli_are_the_fidelity_reports_at_normal_incidence(cell, drive):
    table = lookup_table(cell, drive, WAVELENGTH, method="berreman", incident=Incident((1.0, 0.3)))
    n = engine_reflection_matrix(table)
    report = phase_only_fidelity(cell, table)
    assert np.allclose(np.abs(n[:, 0, 1]), report.cross_ab, rtol=0, atol=1e-15)
    assert np.allclose(np.abs(n[:, 1, 0]), report.cross_ba, rtol=0, atol=1e-15)


def test_the_matrix_refuses_a_table_of_another_cell(cell, drive):
    table = lookup_table(cell, drive, WAVELENGTH)
    with pytest.raises(ValueError, match="another cell"):
        engine_reflection_matrix(table, dataclasses.replace(cell, gap_um=3.1))


# ------------------------------------------------------------------------------------------------ the export


def test_omit_is_the_default_table(cell, drive):
    base = to_phase_response(cell, drive, WAVELENGTH, validate=False)
    assert to_phase_response(cell, drive, WAVELENGTH, validate=False, coupling="omit") == base
    assert not set(JONES_RESPONSE_FIELDS) & set(base)


def test_coupling_arguments_are_checked(cell, drive):
    with pytest.raises(ValueError, match="coupling is"):
        to_phase_response(cell, drive, WAVELENGTH, validate=False, coupling="all")
    with pytest.raises(ValueError, match="reference='ORTHOGONAL'"):
        to_phase_response(cell, drive, WAVELENGTH, validate=False, reference="LEVEL_0", coupling="include")


def test_include_is_refused_by_a_contract_without_the_fields(cell, drive, monkeypatch):
    # A contract like 0.18.0's: TabulatedPhaseResponseV1 with no reflection-matrix field (no os-optics needed).
    fields = {name: None for name in ("kind", "wavelength_nm", "phase_rad", "amplitude", "data_kind", "source")}
    fake = types.SimpleNamespace(TabulatedPhaseResponseV1=types.SimpleNamespace(model_fields=fields))
    monkeypatch.setattr(adapter, "_contract", lambda: fake)
    assert adapter.missing_jones_fields() == JONES_RESPONSE_FIELDS
    for call in (lambda: to_phase_response(cell, drive, WAVELENGTH, validate=False, coupling="include"),
                 lambda: to_modulator_model(cell, drive, [WAVELENGTH], pixel_count=(4, 2), pitch_mm=(0.008, 0.008),
                                            fill_factor=1.0, validate=False, coupling="include")):
        with pytest.raises(EngineSupportError, match="orthogonal_amplitude.*coupling_ba_phase_rad.*#237") as info:
            call()
        assert isinstance(info.value, ImportError)


@engine
def test_include_follows_the_installed_contract(cell, drive):
    # Without the fields: refused, naming them, whether or not the payload is validated. An engine with the
    # fields: the payload validates and states them.
    kwargs = dict(pixel_count=(4, 2), pitch_mm=(0.008, 0.008), fill_factor=1.0, coupling="include")
    if not has_jones_contract():
        for validate in (True, False):
            with pytest.raises(EngineSupportError, match="has no orthogonal_amplitude"):
                to_phase_response(cell, drive, WAVELENGTH, validate=validate, coupling="include")
            with pytest.raises(EngineSupportError):
                to_modulator_model(cell, drive, [WAVELENGTH], validate=validate, **kwargs)
        return
    payload = to_phase_response(cell, drive, WAVELENGTH, coupling="include")
    assert set(JONES_RESPONSE_FIELDS) <= set(payload)
    to_modulator_model(cell, drive, [WAVELENGTH], **kwargs)


def _parsed_matrix(response) -> np.ndarray:
    """The matrix an engine response states, rebuilt from its parsed decimal entries (the engine's formula)."""

    phase = np.array([float(v) for v in response.phase_rad])
    amplitude = np.array([float(v) for v in response.amplitude])
    psi = np.array([float(v) for v in response.orthogonal_phase_rad])
    m = np.empty((len(phase), 2, 2), dtype=complex)
    m[:, 0, 0] = amplitude * np.exp(1j * (phase + psi))
    m[:, 0, 1] = np.array([float(v) for v in response.coupling_ab_amplitude]) * np.exp(
        1j * np.array([float(v) for v in response.coupling_ab_phase_rad]))
    m[:, 1, 0] = np.array([float(v) for v in response.coupling_ba_amplitude]) * np.exp(
        1j * np.array([float(v) for v in response.coupling_ba_phase_rad]))
    m[:, 1, 1] = np.array([float(v) for v in response.orthogonal_amplitude]) * np.exp(1j * psi)
    return m


@engine_jones
@pytest.mark.parametrize(("polar_deg", "azimuth_deg"), [(0.0, 0.0), (20.0, 75.0), (35.0, -10.0)])
def test_included_matrix_round_trips_through_the_engine_contract(lossless, drive, polar_deg, azimuth_deg):
    contract = adapter._contract()
    cell = dataclasses.replace(lossless, cover_layers=(Layer(1.5, 0.2),))
    kwargs = dict(method="berreman", polar_deg=polar_deg, azimuth_deg=azimuth_deg)
    payload = to_phase_response(cell, drive, WAVELENGTH, coupling="include", **kwargs)
    response = contract.TabulatedPhaseResponseV1.model_validate(payload)
    assert response.states_jones
    assert max(response.largest_field_gains()) <= 1.0 + 1e-8  # (the contract's passivity, rounding included)
    table = _oblique(cell, drive, polar_deg, azimuth_deg) if polar_deg else lookup_table(cell, drive, WAVELENGTH,
                                                                                         method="berreman")
    assert np.max(np.abs(_parsed_matrix(response) - engine_reflection_matrix(table))) <= 3e-9  # (the 1e-9 grid)
    assert payload["source"].endswith("; full reflection matrix in the (a_t, b_t) frame")
    if polar_deg == 0:  # the a-a entries are the omit table's, the source says what was added
        omit = to_phase_response(cell, drive, WAVELENGTH, **kwargs)
        assert (payload["phase_rad"], payload["amplitude"]) == (omit["phase_rad"], omit["amplitude"])
        assert payload["source"] == omit["source"] + "; full reflection matrix in the (a_t, b_t) frame"
    else:
        # Off the axis planes the tangential a-a element of a lossless cell overshoots (its matrix is not unitary), so
        # the scalar table is refused; in the engine frame the matrix is unitary and needs no clip.
        with pytest.raises(ValueError, match="modulated-axis amplitude reaches"):
            to_phase_response(cell, drive, WAVELENGTH, **kwargs)
        assert np.allclose(_singular_values(_parsed_matrix(response)), 1.0, rtol=0, atol=5e-9)
    # the payload is the contract's canonical dump (a second pass changes nothing)
    assert contract.TabulatedPhaseResponseV1.model_validate(payload).model_dump(mode="json") == payload


@engine_jones
def test_a_zero_coupling_element_is_written_as_zero(cell, drive):
    payload = to_phase_response(cell, drive, WAVELENGTH, coupling="include")
    for name in ("coupling_ab", "coupling_ba"):
        assert set(payload[f"{name}_amplitude"]) == {"0"} and set(payload[f"{name}_phase_rad"]) == {"0"}
    assert set(payload["orthogonal_amplitude"]) == {"1"}  # (the Jones round trip: no interface on the b axis)


@engine_jones
def test_included_model_reproduces_the_library_field(cell, drive):
    # The engine's per-pixel matrices (device_plane_field reads them from the model) give the library's own field, its
    # common phase included (phase reference MIRROR): what coupling="omit" drops by referencing the orthogonal axis.
    cell = dataclasses.replace(cell, mirror_reflectance=1.0, cover_layers=(Layer(1.6, 0.3),))
    model = to_modulator_model(cell, drive, [WAVELENGTH], pixel_count=(4, 2), pitch_mm=(0.008, 0.008), fill_factor=1.0,
                               method="berreman", coupling="include")
    pattern = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    rng = np.random.default_rng(27)
    incident = rng.normal(size=(2, 4, 2)) + 1j * rng.normal(size=(2, 4, 2))
    field = device_plane_field(model, pattern, incident, WAVELENGTH)
    assert field.matrix is not None and field.matrix.shape == (2, 4, 2, 2)
    direct = pattern_field(cell, drive, pattern, incident, WAVELENGTH, phase_reference="MIRROR", method="berreman").field
    assert np.max(np.abs(field.field - direct)) <= 3e-9 * float(np.max(np.abs(direct)))


@engine_jones
def test_included_matrix_overshoot_is_refused_or_scaled(drive):
    # A Berreman ECB cell under a mismatched cover over a lossy mirror: interface resonances lift the matrix above
    # sqrt(R_m) (the scalar table's amplitude overshoot), refused by default and scaled to 1 per level with "clip".
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                mirror_reflectance=0.5, cover_layers=(Layer(1.9, 0.08),))
    with pytest.raises(ValueError, match="largest singular value") as refused:
        to_phase_response(cell, drive, WAVELENGTH, method="berreman", coupling="include")
    # the one cause in the engine frame, where a lossless stack is unitary at any angle
    assert ("): interface resonances of the declared stack over a lossy mirror, not a matrix the engine can carry"
            in str(refused.value))
    payload = to_phase_response(cell, drive, WAVELENGTH, method="berreman", coupling="include", amplitude_overshoot="clip")
    assert "matrix scaled to a largest singular value of 1 at" in payload["source"]
    response = adapter._contract().TabulatedPhaseResponseV1.model_validate(payload)
    gains = np.array(response.largest_field_gains())
    assert np.max(gains) <= 1.0 + 1e-8 and np.max(gains) >= 1.0 - 1e-8


def test_at_normal_incidence_include_differs_from_omit_only_where_the_matrix_is_scaled(drive):
    # Normal incidence, a reflecting cover over a lossy mirror: the phase is always the "omit" table's, the amplitude
    # too wherever the matrix needs no scaling (its largest singular value at most 1; one above 1 by no more than
    # AMPLITUDE_SLACK is scaled too, as rounding, but not counted as an overshoot). "include" tests the largest singular
    # value, which |N_bb| alone lifts above 1 at some levels: "clip" then writes a lower amplitude than "omit", and
    # "refuse" refuses a level that "omit" accepts.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=ALIGNMENT_DEG,
                mirror_reflectance=0.5, cover_layers=(Layer(1.9, 0.10),))
    table = lookup_table(cell, drive, WAVELENGTH, method="berreman")
    phase_omit, amplitude_omit, _ = adapter._scalar_values(cell, table, "ORTHOGONAL", "clip")
    _, phase_include, amplitude_include, psi, _ = adapter._jones_values(cell, table, "clip")
    assert np.array_equal(phase_omit, phase_include)
    # the matrix the code tests: the engine-frame matrix with its a-a element written from the omit entries
    written = engine_reflection_matrix(table, cell)
    written[:, 0, 0] = table.amplitude / math.sqrt(cell.mirror_reflectance) * np.exp(1j * (phase_include + psi))
    gain = _singular_values(written)[:, 0]
    scaled = gain > 1.0
    assert np.array_equal(amplitude_omit[~scaled], amplitude_include[~scaled])
    assert np.all(amplitude_include[scaled] <= amplitude_omit[scaled])
    assert np.max(amplitude_omit - amplitude_include) > 1e-4
    refused = gain > 1.0 + adapter.AMPLITUDE_SLACK
    only_the_matrix = refused & (table.amplitude / math.sqrt(cell.mirror_reflectance) <= 1.0)
    assert only_the_matrix.any()
    levels = DriveMap(tuple(np.asarray(drive.voltages_v)[only_the_matrix][:2]))
    accepted = lookup_table(cell, levels, WAVELENGTH, method="berreman")
    adapter._scalar_values(cell, accepted, "ORTHOGONAL", "refuse")
    with pytest.raises(ValueError, match="largest singular value"):
        adapter._jones_values(cell, accepted, "refuse")
