"""Berreman tables over a lossy mirror: an amplitude above sqrt(mirror_reflectance) is refused, or clipped on request."""

from __future__ import annotations

import dataclasses
import importlib
import math

import numpy as np
import pytest
from conftest import negative_material

from os_optics_lc import Cell, DriveMap, lookup_table, phase_only_fidelity
from os_optics_lc.engine import quantized_text, to_modulator_model, to_phase_response

DRIVE = DriveMap.linear(16, 0.0, 6.0)
LOSSY = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, mirror_reflectance=0.9)


def _has_contract() -> bool:
    try:
        importlib.import_module("os_optics._vendor.shared_contracts.design_catalog.modulator")
    except ImportError:
        return False
    return True


def engine(test):
    """Mark ``test`` as an engine test (``-m engine``) that skips without the MODULATOR contract."""

    skip = pytest.mark.skipif(not _has_contract(), reason="os-optics with the MODULATOR contract is not installed")
    return pytest.mark.engine(skip(test))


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
        f"; amplitude clipped to 1 at {int(over.sum())} levels (largest {float(ratio.max()):.6g})")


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
