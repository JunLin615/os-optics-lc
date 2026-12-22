"""Phase-only fidelity report: the engine's thin-element model against the library's full reflection matrix."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from conftest import negative_material, positive_material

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
    cell = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0)
    table = lookup_table(cell, DRIVE, 633.0, method="berreman",
                         incident=Incident((1.0, 0.0), polar_deg=12.0, azimuth_deg=45.0))
    report = phase_only_fidelity(cell, table)
    assert report.method == "berreman" and report.polar_deg == 12.0
    assert report.max_matrix_error > 0.05
    assert max(report.cross_ab.max(), report.cross_ba.max()) > 0.05
    # field_error is |E J| / |T J| with E = T - M, from the table's own matrices
    s = math.sqrt(cell.mirror_reflectance)
    t = table.jones * np.exp(-1j * table.orthogonal_phase_rad)[:, None, None]  # alignment azimuth 0: a / b = x / y
    j = np.array([1.0, 0.0])
    expected = np.linalg.norm((t - report.engine_matrix) @ j, axis=1) / np.linalg.norm(t @ j, axis=1)
    np.testing.assert_allclose(report.field_error, expected, rtol=1e-12)
    assert report.matrix_error[0] >= report.field_error[0] * np.linalg.norm(t[0] @ j) / s - 1e-12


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
    with pytest.raises(ValueError, match="another gap"):
        phase_only_fidelity(Cell(positive_material(), gap_um=2.0, mode="ECB", pretilt_deg=2.0), table)
    with pytest.raises(ValueError, match="incident_jones"):
        phase_only_fidelity(cell, table, incident_jones=(0.0, 0.0))


@pytest.mark.engine
def test_engine_matrix_is_the_table_the_engine_contract_accepts():
    pytest.importorskip("os_optics", reason="os-optics with the MODULATOR contract (0.15 and later) is not installed")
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
