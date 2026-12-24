"""Berreman tables over a lossy mirror: an amplitude above sqrt(mirror_reflectance) is refused, or clipped on request."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from conftest import engine, negative_material, positive_material

from os_optics_lc import Cell, DriveMap, Incident, lookup_table, phase_only_fidelity
from os_optics_lc.engine import AMPLITUDE_SLACK, _in_axis_plane, quantized_text, to_modulator_model, to_phase_response

DRIVE = DriveMap.linear(16, 0.0, 6.0)
LOSSY = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, mirror_reflectance=0.9)


def test_overshoot_is_refused_by_default_and_names_the_option():
    with pytest.raises(ValueError, match="amplitude_overshoot='clip'"):
        to_phase_response(LOSSY, DRIVE, 532.0, validate=False, method="berreman")
    with pytest.raises(ValueError, match="'refuse' or 'clip'"):
        to_phase_response(LOSSY, DRIVE, 532.0, validate=False, amplitude_overshoot="scale")


def test_clip_writes_one_and_states_it():
    table = lookup_table(LOSSY, DRIVE, 532.0, method="berreman")
    ratio = table.amplitude / math.sqrt(LOSSY.mirror_reflectance)
    over = ratio > 1 + 1e-9
    assert over.any()
    payload = to_phase_response(LOSSY, DRIVE, 532.0, validate=False, method="berreman", amplitude_overshoot="clip")
    assert payload["amplitude"] == [quantized_text(v) for v in np.minimum(ratio, 1.0)]
    assert payload["phase_rad"] == [quantized_text(v) for v in table.retardance_rad]
    assert payload["source"].endswith(
        f"; amplitude clipped to 1 at {int(over.sum())} levels (largest {float(ratio.max()):.10g})")


def test_clip_changes_nothing_when_no_level_overshoots():
    lossless = dataclasses.replace(LOSSY, mirror_reflectance=1.0)
    for method in ("jones", "berreman"):
        assert (to_phase_response(lossless, DRIVE, 532.0, validate=False, method=method, amplitude_overshoot="clip")
                == to_phase_response(lossless, DRIVE, 532.0, validate=False, method=method))


def test_fidelity_reports_the_clip_as_the_overshoot():
    table = lookup_table(LOSSY, DRIVE, 532.0, method="berreman")
    report = phase_only_fidelity(LOSSY, table)
    ratio = table.amplitude / math.sqrt(LOSSY.mirror_reflectance)
    # incident along the modulated axis: the only error is the clipped share of R_aa
    expected = np.maximum(ratio - 1.0, 0.0) / ratio
    np.testing.assert_allclose(report.field_error, expected, atol=1e-12)


@engine
def test_clipped_model_validates_with_the_engine_contract():
    model = to_modulator_model(LOSSY, DRIVE, [532.0, 633.0], pixel_count=(32, 16), pitch_mm=(0.008, 0.008),
                               fill_factor=0.9, method="berreman", amplitude_overshoot="clip")
    assert model["reflectance"] == "0.9"
    assert any("amplitude clipped" in r["source"] for r in model["phase_responses"])
    for response in model["phase_responses"]:
        assert max(float(a) for a in response["amplitude"]) <= 1.0


def test_fidelity_engine_matrix_is_the_clipped_payload():
    table = lookup_table(LOSSY, DRIVE, 532.0, method="berreman")
    report = phase_only_fidelity(LOSSY, table)
    payload = to_phase_response(LOSSY, DRIVE, 532.0, validate=False, method="berreman", amplitude_overshoot="clip")
    s = math.sqrt(LOSSY.mirror_reflectance)
    amplitude = np.array([float(v) for v in payload["amplitude"]])
    phase = np.array([float(v) for v in payload["phase_rad"]])
    np.testing.assert_allclose(report.engine_matrix[:, 0, 0], s * amplitude * np.exp(1j * phase), atol=2e-9)



def test_the_refusal_names_the_causes_that_apply():
    # A lossy mirror at normal incidence: interface resonances only. A lossless mirror at oblique incidence off the
    # planes of the two axes: the tangential matrix only (no resonance can lift a lossless stack's power). Both: both.
    with pytest.raises(ValueError, match="resonances of the declared stack over a lossy mirror, not a") as lossy:
        to_phase_response(LOSSY, DRIVE, 532.0, validate=False, method="berreman")
    assert "tangential" not in str(lossy.value)
    lossless = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0)
    with pytest.raises(ValueError, match=r"reaches 1\.0000\d+ of sqrt\(mirror_reflectance\): oblique incidence off the "
                                         "planes of the two axes, where the modulated axis is neither s nor p and the "
                                         "tangential reflection matrix is not unitary") as oblique:
        to_phase_response(lossless, DRIVE, 532.0, validate=False, method="berreman", polar_deg=20.0, azimuth_deg=45.0)
    assert "resonances" not in str(oblique.value)
    lossy_ecb = dataclasses.replace(lossless, mirror_reflectance=0.9)
    with pytest.raises(ValueError, match="over a lossy mirror or oblique incidence off the planes"):
        to_phase_response(lossy_ecb, DRIVE, 532.0, validate=False, method="berreman", polar_deg=20.0, azimuth_deg=45.0)


@pytest.mark.parametrize("azimuth_deg", [30.0, 120.0, -60.0, 210.0, 390.0])
def test_in_an_axis_plane_only_the_resonances_are_named(azimuth_deg):
    # The plane of incidence at the alignment azimuth (the director's plane) or 90 deg from it, either way round: a is s
    # or p, so R_aa is a diagonal element of the s / p matrix and a lossless mirror cannot lift it above 1. Over a lossy
    # mirror an overshoot there is the resonances' alone. (At 120 deg the tilted director couples s and p and the
    # tangential matrix is not unitary, yet |R_aa| stays at most 1.)
    lossless = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0)
    for polar_deg in (20.0, 45.0):
        table = lookup_table(lossless, DRIVE, 532.0, method="berreman",
                             incident=Incident(polar_deg=polar_deg, azimuth_deg=azimuth_deg))
        assert np.max(table.amplitude) <= 1 + AMPLITUDE_SLACK
    lossy = dataclasses.replace(lossless, mirror_reflectance=0.5)
    with pytest.raises(ValueError, match=r"of sqrt\(mirror_reflectance\): interface resonances of the declared stack "
                                         "over a lossy mirror, not a table") as refused:
        to_phase_response(lossy, DRIVE, 532.0, validate=False, method="berreman", polar_deg=20.0,
                          azimuth_deg=azimuth_deg)
    assert "oblique" not in str(refused.value)


def test_axis_planes_are_the_alignment_azimuth_and_its_perpendicular():
    for azimuth in (30.0, 120.0, 210.0, 300.0, -60.0, -150.0, 390.0, 30.0 + 1e-12, 120.0 - 1e-12):
        assert _in_axis_plane(azimuth, 30.0), azimuth
    for azimuth in (0.0, 45.0, 75.0, 165.0, 30.0 + 1e-6, 119.9):
        assert not _in_axis_plane(azimuth, 30.0), azimuth
    assert _in_axis_plane(0.0, 0.0) and _in_axis_plane(-90.0, 0.0) and _in_axis_plane(1e-12, 360.0)
