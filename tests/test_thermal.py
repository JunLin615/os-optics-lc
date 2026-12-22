"""The linearised thermal model: shifted cells, phase-versus-temperature slopes and engine tables at a temperature."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest
from conftest import negative_material, positive_material

from os_optics_lc import Cell, DriveMap, Thermal, at_temperature, lookup_table, temperature_sensitivity
from os_optics_lc.engine import to_modulator_model, to_phase_response

DRIVE = DriveMap.linear(10, 0.0, 5.0)
THERMAL = Thermal(reference_c=25.0, dn_o_dt=2e-5, dn_e_dt=-6e-4, dk11_rel_dt=-0.01, dk33_rel_dt=-0.012,
                  deps_par_dt=-0.04, deps_perp_dt=0.01, gap_expansion_dt=5e-5, valid_c=(15.0, 45.0))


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


def test_reference_temperature_is_the_cell_itself():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0)
    assert at_temperature(cell, THERMAL, 25.0) is cell
    assert (to_phase_response(cell, DRIVE, 532.0, validate=False, thermal=THERMAL, temperature_c=25.0)["phase_rad"]
            == to_phase_response(cell, DRIVE, 532.0, validate=False)["phase_rad"])


def test_shifted_parameters_follow_the_declared_coefficients():
    cell = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0)
    hot = at_temperature(cell, THERMAL, 35.0)
    m, h = cell.material, hot.material
    assert h.n_o.index(633.0) == pytest.approx(m.n_o.index(633.0) + 2e-4, abs=1e-15)
    assert h.n_e.index(633.0) == pytest.approx(m.n_e.index(633.0) - 6e-3, abs=1e-15)
    assert h.k11_pn == pytest.approx(m.k11_pn * 0.9) and h.k33_pn == pytest.approx(m.k33_pn * 0.88)
    assert h.eps_par == pytest.approx(m.eps_par - 0.4) and h.eps_perp == pytest.approx(m.eps_perp + 0.1)
    assert hot.gap_um == pytest.approx(3.0 * (1 + 5e-4))
    assert (hot.mode, hot.pretilt_deg, hot.mirror_reflectance) == (cell.mode, cell.pretilt_deg, cell.mirror_reflectance)


def test_outside_the_valid_range_is_refused():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0)
    with pytest.raises(ValueError, match="outside the thermal model's valid range"):
        at_temperature(cell, THERMAL, 46.0)
    with pytest.raises(ValueError, match="holds reference_c"):
        Thermal(reference_c=25.0, valid_c=(30.0, 40.0))
    assert Thermal(reference_c=25.0).valid_c == (15.0, 35.0)


def test_undeformed_slope_is_the_analytic_one():
    # Below threshold an ECB cell with zero pretilt stays undeformed: retardance 2 k0 (n_e - n_o) d, whose slope is
    # 2 k0 [(dn_e/dT - dn_o/dT) d + (n_e - n_o) d0 alpha] at the temperature: a quadratic in dT, whose central
    # difference is exact.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=0.0)
    sens = temperature_sensitivity(cell, THERMAL, DRIVE, 633.0, 30.0, levels=[0])
    hot = at_temperature(cell, THERMAL, 30.0)
    n_o, n_e = hot.material.indices(633.0)
    k0 = 2 * math.pi / 0.633
    d0, alpha = cell.gap_um, THERMAL.gap_expansion_dt
    # d(T) = d0 (1 + alpha dT): the slope of (n_e - n_o)(T) d(T) at dT = 5 K
    slope = 2 * k0 * ((THERMAL.dn_e_dt - THERMAL.dn_o_dt) * hot.gap_um + (n_e - n_o) * d0 * alpha)
    assert sens.retardance_slope_rad_per_k[0] == pytest.approx(slope, rel=1e-9)
    assert sens.retardance_rad[0] == pytest.approx(2 * k0 * (n_e - n_o) * hot.gap_um, rel=1e-12)


def test_slope_predicts_a_small_temperature_step():
    cell = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0)
    sens = temperature_sensitivity(cell, THERMAL, DRIVE, 532.0, 25.0, step_k=0.25)

    def miss(dt: float) -> float:
        after = lookup_table(at_temperature(cell, THERMAL, 25.0 + dt), DRIVE, 532.0)
        return float(np.max(np.abs(after.retardance_rad - (sens.retardance_rad + dt * sens.retardance_slope_rad_per_k))))

    # the linear prediction misses by the curvature term only: second order in the step
    assert miss(0.2) < 1e-4 * np.max(np.abs(sens.retardance_rad))
    assert miss(0.05) < 0.3 * miss(0.1)
    # driven levels are the thermally sensitive ones: the rest state hardly moves
    assert abs(sens.retardance_slope_rad_per_k[0]) < 0.1 * np.max(np.abs(sens.retardance_slope_rad_per_k))
    pattern = np.array([[0, 9], [9, 4]])
    np.testing.assert_array_equal(sens.pattern_slope_rad_per_k(pattern),
                                  sens.retardance_slope_rad_per_k[pattern])
    with pytest.raises(ValueError, match="does not"):
        sens.pattern_slope_rad_per_k(np.array([[10]]))


def test_engine_table_states_the_temperature():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0)
    payload = to_phase_response(cell, DRIVE, 532.0, validate=False, thermal=THERMAL, temperature_c=20.0)
    assert payload["source"].endswith("; temperature 20 C (linear thermal model about 25 C)")
    assert payload != to_phase_response(cell, DRIVE, 532.0, validate=False)
    with pytest.raises(ValueError, match="both thermal and temperature_c"):
        to_phase_response(cell, DRIVE, 532.0, validate=False, temperature_c=20.0)


@engine
def test_model_at_a_temperature_validates_with_the_engine_contract():
    cell = Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0)
    model = to_modulator_model(cell, DRIVE, [532.0, 633.0], pixel_count=(32, 16), pitch_mm=(0.008, 0.008),
                               fill_factor=0.9, thermal=THERMAL, temperature_c=20.0)
    for response in model["phase_responses"]:
        assert "temperature 20 C" in response["source"]
