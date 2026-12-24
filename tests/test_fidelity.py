"""Phase-only fidelity report: the engine's thin-element model against the library's full reflection matrix."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
import scipy.linalg
from conftest import engine, negative_material, positive_material

from os_optics_lc import Cell, DriveMap, Incident, Thermal, at_temperature, lookup_table, phase_only_fidelity

DRIVE = DriveMap.linear(12, 0.0, 5.0)


def test_normal_incidence_jones_is_exact_for_the_engine():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=0.0, mirror_reflectance=0.9,
                alignment_azimuth_deg=30.0)
    report = phase_only_fidelity(cell, lookup_table(cell, DRIVE, 633.0))
    assert report.max_matrix_error < 1e-12
    assert report.max_field_error < 1e-12
    assert np.all(report.cross_ab < 1e-12) and np.all(report.cross_ba < 1e-12)
    assert np.all(np.abs(report.orthogonal_amplitude_error) < 1e-12)
    # an undeformed cell (level 0, below threshold) carries no amplitude ripple
    assert report.amplitude_ripple[0] < 1e-12


def test_va_cell_converts_polarization_and_the_engine_represents_it():
    cell = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0)
    table = lookup_table(cell, DRIVE, 633.0)
    report = phase_only_fidelity(cell, table, incident_jones=(1 / math.sqrt(2), 1 / math.sqrt(2)))
    # 45 deg to the modulated axis: the retardance converts polarization, periodic in the retardance
    expected = np.sin(table.retardance_rad / 2) ** 2
    np.testing.assert_allclose(report.conversion, expected, atol=1e-12)
    assert report.conversion.max() > 0.5  # the stroke passes a half-wave retardance
    assert report.max_conversion_error < 1e-12
    assert report.max_field_error < 1e-12


def test_oblique_berreman_reports_the_coupling_the_engine_drops():
    # An independent rebuild in the device x / y frame: alignment azimuth 37 deg, a complex incident polarization and a
    # plane of incidence at -60 deg, with the plane-wave power metric (p weighted by 1 / cos^2) built from scratch.
    cell = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, alignment_azimuth_deg=37.0,
                mirror_reflectance=0.7)
    polar, azimuth = 20.0, -60.0
    table = lookup_table(cell, DRIVE, 633.0, method="berreman",
                         incident=Incident((0.3, 0.8j), polar_deg=polar, azimuth_deg=azimuth))
    report = phase_only_fidelity(cell, table)
    assert report.method == "berreman" and report.polar_deg == polar
    assert report.max_matrix_error > 0.05
    assert max(report.cross_ab.max(), report.cross_ba.max()) > 0.05

    s = math.sqrt(cell.mirror_reflectance)
    al = math.radians(cell.alignment_azimuth_deg)
    a, b = np.array([math.cos(al), math.sin(al)]), np.array([-math.sin(al), math.cos(al)])
    p_dir = np.array([math.cos(math.radians(azimuth)), math.sin(math.radians(azimuth))])
    s_dir = np.array([-p_dir[1], p_dir[0]])
    cos_i = math.cos(math.radians(polar))
    weight = np.outer(p_dir, p_dir) / cos_i**2 + np.outer(s_dir, s_dir)  # flux = E^H W E

    def power(field):
        return float(np.real(np.conj(field) @ weight @ field))

    j = np.array([0.3, 0.8j]) / np.linalg.norm([0.3, 0.8j])
    for g in range(len(table.levels)):
        r = table.jones[g] * np.exp(-1j * table.orthogonal_phase_rad[g])
        raa = a @ table.jones[g] @ a
        amp = min(abs(raa) / s, 1.0)
        m = s * (amp * np.exp(1j * table.retardance_rad[g]) * np.outer(a, a) + np.outer(b, b))
        out, err = r @ j, (r - m) @ j
        assert report.field_error[g] == pytest.approx(math.sqrt(power(err) / power(out)), rel=1e-10)
        # conversion: the share of reflected power W-orthogonal to the incident polarization
        jw = j / math.sqrt(power(j))
        along = abs(np.conj(jw) @ weight @ out) ** 2
        assert report.conversion[g] == pytest.approx(1 - along / power(out), abs=1e-12)
        # matrix_error: the largest W-norm gain of E over every incident polarization, the square root of the
        # largest generalized eigenvalue of (E^H W E, W)
        e = r - m
        gain = float(np.max(scipy.linalg.eigh(np.conj(e).T @ weight @ e, weight, eigvals_only=True)))
        assert report.matrix_error[g] == pytest.approx(math.sqrt(gain) / s, rel=1e-12, abs=1e-15)
        assert report.matrix_error[g] >= math.sqrt(power(err) / power(j)) / s - 1e-12


def test_report_is_serialisable_with_provenance():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0)
    record = phase_only_fidelity(cell, lookup_table(cell, DRIVE, 532.0)).to_dict()
    text = json.dumps(record)
    assert json.loads(text)["data_kind"] == "INDEPENDENTLY_COMPUTED"
    assert record["source"].endswith(" jones")
    assert record["inputs"]["mode"] == "ECB" and record["inputs"]["gap_um"] == 3.0
    assert len(record["field_error"]) == DRIVE.levels
    assert set(record["summary"]) == {"max_matrix_error", "max_field_error", "max_conversion_error"}


def test_refuses_a_table_of_another_cell_and_a_zero_incident():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0)
    table = lookup_table(cell, DRIVE, 532.0, levels=[0, 5])
    with pytest.raises(ValueError, match="another cell"):
        phase_only_fidelity(Cell(positive_material(), gap_um=2.0, mode="ECB", pretilt_deg=2.0), table)
    with pytest.raises(ValueError, match="incident_jones"):
        phase_only_fidelity(cell, table, incident_jones=(0.0, 0.0))


def test_refuses_a_table_without_its_cell_of_another_gap():
    # A table that records no cell (sampling["cell"] dropped) is still checked against the cell by its gap.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0)
    table = lookup_table(cell, DRIVE, 532.0, levels=[0, 5])
    bare = dataclasses.replace(table, sampling={k: v for k, v in table.sampling.items() if k != "cell"})
    with pytest.raises(ValueError, match="another gap"):
        phase_only_fidelity(dataclasses.replace(cell, gap_um=3.1), bare)
    assert phase_only_fidelity(cell, bare).max_matrix_error < 1e-12


def test_engine_table_at_another_temperature_with_gap_expansion():
    # The engine holds the table of the cell at 35 C, gap expanded, and the device runs at 25 C. Below threshold an
    # ECB cell with zero pretilt is undeformed at both: T = s diag(exp(i r_25), 1), M = s diag(exp(i r_35), 1) with
    # r = 2 k0 (n_e - n_o) d, so the error is |exp(i r_25) - exp(i r_35)| = 2 |sin((r_25 - r_35) / 2)| exactly.
    thermal = Thermal(reference_c=25.0, dn_o_dt=2e-5, dn_e_dt=-6e-4, gap_expansion_dt=5e-5)
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=0.0, mirror_reflectance=0.9,
                alignment_azimuth_deg=30.0)
    hot = at_temperature(cell, thermal, 35.0)
    assert hot.gap_um != cell.gap_um
    table, held = lookup_table(cell, DRIVE, 633.0, levels=[0, 8]), lookup_table(hot, DRIVE, 633.0, levels=[0, 8])
    report = phase_only_fidelity(cell, table, engine_table=held)

    k0 = 2 * math.pi / 0.633
    r = [2 * k0 * (c.material.birefringence(633.0)) * c.gap_um for c in (cell, hot)]
    expected = 2 * abs(math.sin((r[0] - r[1]) / 2))
    assert expected > 0.3  # a real error: 0.36 rad of retardance over 10 K
    assert report.matrix_error[0] == pytest.approx(expected, rel=1e-9)
    assert report.field_error[0] == pytest.approx(expected, rel=1e-9)  # the table's incident is along a
    # M_g is the held table's (the engine's), the device's own quantities are the 25 C table's
    s = math.sqrt(cell.mirror_reflectance)
    np.testing.assert_allclose(report.engine_matrix[:, 0, 0], held.amplitude * np.exp(1j * held.retardance_rad),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(report.engine_matrix[:, 1, 1], s, rtol=0, atol=0)
    own = phase_only_fidelity(cell, table)
    np.testing.assert_array_equal(report.conversion, own.conversion)
    assert own.max_matrix_error < 1e-12


@engine
def test_engine_matrix_is_the_table_the_engine_contract_accepts():
    from os_optics_lc.engine import to_phase_response

    cell = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, mirror_reflectance=0.8,
                alignment_azimuth_deg=20.0)
    table = lookup_table(cell, DRIVE, 633.0)
    report = phase_only_fidelity(cell, table)
    payload = to_phase_response(cell, DRIVE, 633.0)  # validated with the engine contract
    s = math.sqrt(cell.mirror_reflectance)
    phase = np.array([float(v) for v in payload["phase_rad"]])
    amplitude = np.array([float(v) for v in payload["amplitude"]])
    np.testing.assert_allclose(report.engine_matrix[:, 0, 0], s * amplitude * np.exp(1j * phase), atol=2e-9)
    np.testing.assert_allclose(report.engine_matrix[:, 1, 1], s, atol=0)
    assert report.max_matrix_error < 1e-12


def test_refuses_an_engine_table_without_its_cell():
    # Without sampling["cell"] the engine table's alignment azimuth and mirror reflectance cannot be checked (#50).
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0)
    table = lookup_table(cell, DRIVE, 532.0, levels=[0, 5])
    held = lookup_table(dataclasses.replace(cell, alignment_azimuth_deg=0.0), DRIVE, 532.0, levels=[0, 5])
    bare = dataclasses.replace(held, sampling={k: v for k, v in held.sampling.items() if k != "cell"})
    with pytest.raises(ValueError, match="another alignment azimuth"):
        phase_only_fidelity(cell, table, engine_table=held)
    with pytest.raises(ValueError, match="records no cell"):
        phase_only_fidelity(cell, table, engine_table=bare)
    # the table itself, given as its own engine table, needs no cell of its own (it is checked by its gap)
    own = dataclasses.replace(table, sampling={k: v for k, v in table.sampling.items() if k != "cell"})
    assert phase_only_fidelity(cell, own, engine_table=own).max_matrix_error < 1e-12
    # nor does an equal copy of it (#58): the same wavelength, incidence and per-level arrays are the same table,
    # however its sampling reads; a copy with any value changed is another table and is refused
    report = phase_only_fidelity(cell, table)
    for engine_table in (own, dataclasses.replace(own, amplitude=own.amplitude.copy())):
        copied = phase_only_fidelity(cell, table, engine_table=engine_table)
        assert np.array_equal(copied.engine_matrix, report.engine_matrix)
        assert copied.max_matrix_error == report.max_matrix_error
    # ... its labels included (#74): a copy whose sampling names another method reports the table's own
    relabelled = dataclasses.replace(own, sampling=own.sampling | {"method": "relabelled"})
    assert phase_only_fidelity(cell, table, engine_table=relabelled).inputs["engine_table"] == \
        report.inputs["engine_table"]
    assert phase_only_fidelity(cell, own, engine_table=table).max_matrix_error < 1e-12
    for name, changed in (("amplitude", own.amplitude * (1 - 1e-12)), ("jones", own.jones * np.exp(1e-12j))):
        with pytest.raises(ValueError, match="records no cell"):
            phase_only_fidelity(cell, table, engine_table=dataclasses.replace(own, **{name: changed}))
    with pytest.raises(ValueError, match="records no cell"):
        phase_only_fidelity(cell, table, engine_table=dataclasses.replace(own, incident=Incident(polar_deg=1e-9)))
