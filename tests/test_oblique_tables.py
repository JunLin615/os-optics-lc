"""Engine tables at the setup's angle of incidence (``polar_deg`` / ``azimuth_deg`` of the adapter)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import engine, negative_material

from os_optics_lc import Cell, DriveMap, Incident, lookup_table, phase_only_fidelity
from os_optics_lc.engine import quantized_text, to_modulator_model, to_phase_response

DRIVE = DriveMap.linear(8, 0.0, 6.0)
CELL = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, alignment_azimuth_deg=20.0)


def test_normal_incidence_table_is_unchanged():
    default = to_phase_response(CELL, DRIVE, 532.0, validate=False)
    assert to_phase_response(CELL, DRIVE, 532.0, validate=False, polar_deg=0.0, azimuth_deg=33.0) == default
    assert "incidence" not in default["source"]


def test_oblique_table_needs_berreman_and_finite_angles():
    with pytest.raises(ValueError, match="berreman"):
        to_phase_response(CELL, DRIVE, 532.0, validate=False, polar_deg=10.0)
    with pytest.raises(ValueError, match="finite"):
        to_phase_response(CELL, DRIVE, 532.0, validate=False, polar_deg=float("nan"), method="berreman")


def test_oblique_table_is_the_retardance_at_that_incidence():
    payload = to_phase_response(CELL, DRIVE, 532.0, validate=False, method="berreman", polar_deg=10.0,
                                azimuth_deg=20.0)
    a = math.radians(CELL.alignment_azimuth_deg)
    table = lookup_table(CELL, DRIVE, 532.0, method="berreman",
                         incident=Incident((math.cos(a), math.sin(a)), polar_deg=10.0, azimuth_deg=20.0))
    assert payload["phase_rad"] == [quantized_text(v) for v in table.retardance_rad]
    assert payload["amplitude"] == [quantized_text(v) for v in np.clip(table.amplitude, 0.0, 1.0)]
    assert payload["source"].endswith("; incidence polar 10 deg, azimuth 20 deg")
    normal = to_phase_response(CELL, DRIVE, 532.0, validate=False, method="berreman")
    assert payload["phase_rad"] != normal["phase_rad"]


def test_the_table_at_the_setup_angle_is_what_the_engine_model_needs():
    # In the plane of the modulated axis the phase-only form holds at 10 deg, but the normal-incidence table does not.
    a = math.radians(CELL.alignment_azimuth_deg)
    incident = Incident((math.cos(a), math.sin(a)), polar_deg=10.0, azimuth_deg=CELL.alignment_azimuth_deg)
    oblique = lookup_table(CELL, DRIVE, 532.0, method="berreman", incident=incident)
    normal = lookup_table(CELL, DRIVE, 532.0, method="berreman")
    own = phase_only_fidelity(CELL, oblique)
    given_normal = phase_only_fidelity(CELL, oblique, engine_table=normal)
    assert own.max_field_error < 1e-3
    assert given_normal.max_field_error > 0.1
    assert given_normal.inputs["engine_table"]["polar_deg"] == 0.0
    # only the engine model changes: the device's own quantities are those of the oblique table
    np.testing.assert_array_equal(given_normal.cross_ab, own.cross_ab)
    np.testing.assert_array_equal(given_normal.conversion, own.conversion)


def test_engine_table_must_match_levels_and_wavelength():
    table = lookup_table(CELL, DRIVE, 532.0, levels=[0, 3])
    with pytest.raises(ValueError, match="other levels or another wavelength"):
        phase_only_fidelity(CELL, table, engine_table=lookup_table(CELL, DRIVE, 532.0, levels=[0, 4]))
    with pytest.raises(ValueError, match="other levels or another wavelength"):
        phase_only_fidelity(CELL, table, engine_table=lookup_table(CELL, DRIVE, 633.0, levels=[0, 3]))


@engine
def test_oblique_model_validates_with_the_engine_contract():
    model = to_modulator_model(CELL, DRIVE, [532.0, 633.0], pixel_count=(64, 32), pitch_mm=(0.008, 0.008),
                               fill_factor=0.9, method="berreman", polar_deg=8.0, azimuth_deg=20.0)
    assert len(model["phase_responses"]) == 2
    for response in model["phase_responses"]:
        assert response["source"].endswith("; incidence polar 8 deg, azimuth 20 deg")
    single = to_phase_response(CELL, DRIVE, 633.0, method="berreman", polar_deg=8.0, azimuth_deg=20.0)
    assert model["phase_responses"][1] == single


def test_fidelity_checks_the_tables_belong_to_compatible_cells():
    import dataclasses

    table = lookup_table(CELL, DRIVE, 532.0, levels=[0, 3])
    assert table.sampling["cell"] == CELL
    with pytest.raises(ValueError, match="another cell"):
        phase_only_fidelity(dataclasses.replace(CELL, pretilt_deg=85.0), table)
    for other, named in ((dataclasses.replace(CELL, alignment_azimuth_deg=21.0), "another alignment azimuth"),
                         (dataclasses.replace(CELL, mirror_reflectance=0.8), "another mirror reflectance")):
        with pytest.raises(ValueError, match=named):
            phase_only_fidelity(CELL, table, engine_table=lookup_table(other, DRIVE, 532.0, levels=[0, 3]))
    # another temperature (another material) is allowed: it is the error of a table computed elsewhere
    warmer = dataclasses.replace(CELL, gap_um=CELL.gap_um, material=dataclasses.replace(CELL.material, k33_pn=15.0))
    phase_only_fidelity(CELL, table, engine_table=lookup_table(warmer, DRIVE, 532.0, levels=[0, 3]))
