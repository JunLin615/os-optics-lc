"""Phase-only fidelity report: the engine's thin-element model against the library's full reflection matrix."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from conftest import engine, negative_material, positive_material

from os_optics_lc import Cell, DriveMap, Incident, lookup_table, phase_only_fidelity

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
