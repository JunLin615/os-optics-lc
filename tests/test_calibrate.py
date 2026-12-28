"""Calibration from measured level curves (fit_cell) and its uncertainty in the tables (table_uncertainty), on synthetic
numbers (issue #15)."""

from __future__ import annotations

import dataclasses
import math
import re

import numpy as np
import pytest
from conftest import engine

from os_optics_lc import (Cauchy, DriveMap, Layer, PhaseCurve, Thermal, at_temperature, fit_cell, fit_stroke,
                          lookup_table, table_uncertainty)

WAVELENGTHS = (450.0, 532.0, 650.0)


def _curves(cell, drive, levels, sigma, rng=None, *, wavelengths=WAVELENGTHS, reference="RELATIVE", wrapped=False,
            temperature_c=None, n_z=128, method="jones"):
    """Synthetic measured curves of ``cell``: the table's phase relative to the first level (``"RELATIVE"``) or its
    retardance (``"ORTHOGONAL"``), with Gaussian noise of ``sigma`` (none without ``rng``), wrapped if asked."""

    out = []
    for w in wavelengths:
        table = lookup_table(cell, drive, w, levels=levels, n_z=n_z, method=method)
        rows = table.index_of(np.asarray(levels))
        q = (table.phase_rad - table.phase_rad[0] if reference == "RELATIVE" else table.retardance_rad)[rows]
        if rng is not None:
            q = q + rng.normal(0.0, sigma, len(q))
        if wrapped:
            q = np.mod(q, 2 * math.pi)
        out.append(PhaseCurve(w, tuple(levels), tuple(q), sigma, reference=reference, wrapped=wrapped,
                              temperature_c=temperature_c))
    return out


def _with(cell, *, n_e=None, gap_um=None, pretilt_deg=None, **material):
    m = dataclasses.replace(cell.material, n_e=n_e or cell.material.n_e, **material)
    return dataclasses.replace(cell, material=m, gap_um=gap_um or cell.gap_um,
                               pretilt_deg=cell.pretilt_deg if pretilt_deg is None else pretilt_deg)


@pytest.fixture
def drive64():
    return DriveMap.linear(64, 0.0, 5.0)


LEVELS = tuple(range(0, 64, 4)) + (63,)


def test_noisy_level_curves_recover_the_cell_within_the_stated_sigma(ecb_cell, drive64):
    rng = np.random.default_rng(11)
    curves = _curves(ecb_cell, drive64, LEVELS, 0.02, rng)
    start = _with(ecb_cell, n_e=Cauchy(1.66, 0.012), k11_pn=11.0, pretilt_deg=3.0)
    fit = fit_cell(start, drive64, curves, fit=("ne_a", "ne_b_um2", "k11_pn", "pretilt_deg"))
    truth = {"ne_a": 1.68, "ne_b_um2": 0.015, "k11_pn": 12.0, "pretilt_deg": 2.0}
    assert fit.success and fit.consistent
    for name, value in truth.items():
        assert math.isfinite(fit.sigma[name]) and abs(fit.parameters[name] - value) < 3 * fit.sigma[name], name
    assert len(fit.constrained) == 4 and not fit.unconstrained
    assert fit.degrees_of_freedom == len(LEVELS) * 3 - 3 - 4
    assert fit.covariance.shape == (4, 4) and np.allclose(fit.covariance, fit.covariance.T)
    assert np.sqrt(np.diag(fit.covariance)) == pytest.approx([fit.sigma[n] for n in fit.names])
    # the fitted cell fed to lookup_table reproduces the curves: the model is the table's own (bit for bit, Jones),
    # within the declared band per point (chi2 per degree of freedom near 1)
    for curve, model, offset, residual in zip(fit.curves, fit.model_rad, fit.offsets_rad, fit.residuals_rad):
        table = lookup_table(fit.cell, fit.drive, curve.wavelength_nm, levels=curve.levels)
        assert np.array_equal(model, table.phase_rad)
        np.testing.assert_allclose(model - np.array(curve.phase_rad) - offset, residual, atol=1e-12)
        assert np.max(np.abs(residual) / curve.sigmas) < 4
    assert 0.5 < fit.reduced_chi2 < 1.6
    assert "constrain 4 parameter combination(s)" in fit.statement and "chi2" in fit.statement


def test_a_drive_scale_and_offset_are_recovered(va_cell):
    declared = DriveMap.linear(32, 0.0, 6.0)
    true_drive = DriveMap(tuple(0.95 * v + 0.2 for v in declared.voltages_v), declared.kind)
    levels = tuple(range(0, 32, 2)) + (31,)
    rng = np.random.default_rng(5)
    curves = _curves(va_cell, true_drive, levels, 0.01, rng, wavelengths=(532.0, 650.0))
    fit = fit_cell(va_cell, declared, curves, fit=("drive_scale", "drive_offset_v", "ne_a"))
    assert fit.consistent and not fit.unconstrained
    for name, value in (("drive_scale", 0.95), ("drive_offset_v", 0.2), ("ne_a", 1.60)):
        assert abs(fit.parameters[name] - value) < 3 * fit.sigma[name], name
    np.testing.assert_allclose(fit.drive.voltages_v, true_drive.voltages_v, atol=3e-2)
    assert fit.calibrated_drive(declared).voltages_v == fit.drive.voltages_v


def test_full_strokes_alone_give_fit_strokes_answer(ecb_cell):
    # A full stroke is a RELATIVE curve of the first and last level (the stroke's sigma is that of the difference).
    drive = DriveMap.linear(2, 0.0, 5.0)
    data = [(w, abs(lookup_table(ecb_cell, drive, w).stroke_rad)) for w in (450.0, 532.0, 808.0)]
    start = _with(ecb_cell, n_e=Cauchy(1.64, 0.008))
    stroke = fit_stroke(start, drive, data)
    curves = [PhaseCurve(w, (0, 1), (0.0, -s), 0.02 / math.sqrt(2)) for w, s in data]
    cell = fit_cell(start, drive, curves)
    for name in ("ne_a", "ne_b_um2"):
        assert cell.parameters[name] == pytest.approx(stroke.parameters[name], abs=1e-10)
    np.testing.assert_allclose(cell.uncertainties, stroke.uncertainties, rtol=1e-6)
    assert cell.degrees_of_freedom == stroke.degrees_of_freedom == 1
    assert len(cell.constrained) == len(stroke.constrained) == 2


@pytest.mark.parametrize("data", [
    [(450.0, 0.01), (532.0, 0.5), (650.0, 1.0)],
    [(450.0, 0.05), (532.0, 1.0), (808.0, 2.0)],
])
def test_strokes_on_the_birefringence_limit_reach_fit_strokes_constrained_optimum(ecb_cell, data):
    drive = DriveMap.linear(2, 0.0, 5.0)
    stroke = fit_stroke(ecb_cell, drive, data)
    cell = fit_cell(ecb_cell, drive, [PhaseCurve(w, (0, 1), (0.0, -s), 0.02 / math.sqrt(2)) for w, s in data])
    for name in ("ne_a", "ne_b_um2"):
        assert cell.parameters[name] == pytest.approx(stroke.parameters[name], abs=1e-7)
    assert 0 < cell.cell.material.birefringence(450.0) < 1e-9
    assert cell.rejected["birefringence"] > 0
    assert "closed the birefringence" in cell.statement and "one-sided" in cell.statement


def test_scaling_the_elastic_constants_and_permittivities_together_is_reported_and_shared_by_the_table(ecb_cell,
                                                                                                    drive64):
    rng = np.random.default_rng(2)
    curves = _curves(ecb_cell, drive64, LEVELS, 0.01, rng, wavelengths=(532.0,))
    fit = fit_cell(ecb_cell, drive64, curves, fit=("k11_pn", "k33_pn", "eps_par", "eps_perp"))
    assert len(fit.constrained) == 3 and len(fit.unconstrained) == 1
    # the free direction is the common scaling: (K11, K33, eps_par, eps_perp) / their scale steps, normalized
    free = fit.directions[-1] / fit.directions[-1][2]
    expected = np.array([12.0 / 1, 18.0 / 1, 15.0 / 0.5, 5.0 / 0.5]) / 30.0
    np.testing.assert_allclose(free, expected, atol=0.03)
    assert all(math.isinf(fit.sigma[n]) for n in fit.names)
    # no drive parameter is fitted: the third combination is eps_perp / K11 at the declared voltages
    assert "K33 / K11, eps_par / eps_perp and eps_perp / K11 (the level voltages as declared)" in fit.statement
    assert "drive_scale" not in fit.statement
    assert "Not constrained" in fit.statement
    # a degeneracy of the director is one of every table: the table does not move along it
    uncertainty = table_uncertainty(fit, 633.0, levels=LEVELS)
    assert uncertainty.bounded and uncertainty.exact_degeneracies == (True,)
    assert uncertainty.unconstrained[0][2] <= 1e-6
    assert "is an exact degeneracy of the director" in uncertainty.statement
    assert "that the table shares" in uncertainty.statement


def test_a_drive_scale_with_both_permittivities_is_degenerate(ecb_cell, drive64):
    curves = _curves(ecb_cell, drive64, LEVELS, 0.01, np.random.default_rng(3), wavelengths=(532.0,))
    fit = fit_cell(ecb_cell, drive64, curves, fit=("eps_par", "eps_perp", "drive_scale"))
    assert len(fit.unconstrained) == 1
    free = fit.directions[-1] / fit.directions[-1][2]
    # eps / s^2: d eps = -2 eps ds / s, in scale steps (0.5 for eps, 0.01 for the scale)
    np.testing.assert_allclose(free, [-2 * 15.0 * 0.01 / 0.5, -2 * 5.0 * 0.01 / 0.5, 1.0], atol=0.03)
    assert "an exact degeneracy of the director" in fit.statement
    assert "drive_scale^2 * eps_perp / K11 at each temperature" in fit.statement


def _exact_map_leaves_the_table(cell, drive, wavelength_nm, *, k=1.0, eps=1.0, scale=1.0, thermal=None,
                                temperature_c=None):
    """The largest change of the retardance when K11 and K33 are multiplied by ``k``, both permittivities by ``eps``
    and the level voltages by ``scale`` (an exact degeneracy of the director when ``scale^2 * eps / k == 1``)."""

    m = cell.material
    mapped = dataclasses.replace(cell, material=dataclasses.replace(
        m, k11_pn=k * m.k11_pn, k33_pn=k * m.k33_pn, eps_par=eps * m.eps_par, eps_perp=eps * m.eps_perp))
    scaled = DriveMap(tuple(scale * v for v in drive.voltages_v), drive.kind)
    if temperature_c is not None:
        cell, mapped = at_temperature(cell, thermal, temperature_c), at_temperature(mapped, thermal, temperature_c)
    a = lookup_table(cell, drive, wavelength_nm, levels=LEVELS)
    b = lookup_table(mapped, scaled, wavelength_nm, levels=LEVELS)
    return float(np.max(np.abs(a.retardance_rad - b.retardance_rad)))


def test_a_curved_exact_degeneracy_is_shared_by_the_table_not_extrapolated(ecb_cell, drive64):
    # Regression (#15 review): the free direction of (eps_par, eps_perp, drive_scale) is the exact valley eps / s^2
    # against s, curved in the parameters; a linear probe one scale step along it saw the curvature (about 1e-5 rad
    # per step), which a rounding sigma of about 1e5 steps then turned into "about 1 rad" in the engine source.
    curves = _curves(ecb_cell, drive64, LEVELS, 0.01, np.random.default_rng(3), wavelengths=(532.0,))
    fit = fit_cell(ecb_cell, drive64, curves, fit=("eps_par", "eps_perp", "drive_scale"))
    # the valley is exact: permittivities over lambda^2 with the drive scale times lambda change no table
    assert _exact_map_leaves_the_table(fit.cell, fit.drive, 633.0, eps=1 / 1.3**2, scale=1.3) < 1e-12
    for wavelength in (532.0, 633.0):
        uncertainty = table_uncertainty(fit, wavelength, levels=LEVELS)
        assert uncertainty.bounded and uncertainty.exact_degeneracies == (True,)
        (_, sigma, change, amplitude), = uncertainty.unconstrained
        assert math.isinf(sigma) and change < 1e-11 and amplitude < 1e-11
        assert "exact degeneracy of the director" in uncertainty.statement
        assert "that the table shares" in uncertainty.statement and "does not depend on it" in uncertainty.statement
        assert "extrapolation" not in uncertainty.statement and "Not bounded" not in uncertainty.statement
        note, compact = uncertainty.source_note(), uncertainty.source_note(compact=True)
        assert "weak" not in note and "not bounded" not in note and "rad more" not in note
        assert ("1 exact degeneracy(ies) of the model, unconstrained by the data, that the table does not depend "
                "on") in note
        assert "weak" not in compact and "unbounded" not in compact and "1 exact degen." in compact


def test_exact_degeneracies_across_temperatures_are_shared_by_the_table(ecb_cell, drive64):
    # Regression (#15 review): K11, K33, both permittivities and the drive scale from curves at two temperatures with
    # relative elastic slopes and no permittivity slopes: two exact degeneracies (the K-and-eps scale, eps / s^2), which
    # every table of the thermal model shares; the linear probe had written "about 0.1 rad" for them.
    names = ("k11_pn", "k33_pn", "eps_par", "eps_perp", "drive_scale")
    relative = Thermal(30.0, dk11_rel_dt=-0.01, dk33_rel_dt=-0.008, valid_c=(0.0, 60.0))
    fit = fit_cell(ecb_cell, drive64, _thermal_curves(ecb_cell, drive64, relative, (5.0, 55.0), 0.005,
                                                      np.random.default_rng(2)), fit=names, thermal=relative)
    assert len(fit.constrained) == 3 and fit.statement.count("an exact degeneracy of the director") == 2
    for k, eps, scale in ((1.3, 1.3, 1.0), (1.0, 1 / 1.3**2, 1.3)):
        assert _exact_map_leaves_the_table(fit.cell, fit.drive, 633.0, k=k, eps=eps, scale=scale, thermal=relative,
                                           temperature_c=40.0) < 1e-12
    for temperature in (None, 40.0):
        uncertainty = table_uncertainty(fit, 633.0, levels=LEVELS, temperature_c=temperature)
        assert uncertainty.bounded and uncertainty.exact_degeneracies == (True, True)
        assert all(math.isinf(s) and c < 1e-10 for _, s, c, _ in uncertainty.unconstrained)
        assert "rad more" not in uncertainty.source_note() and "weak" not in uncertainty.source_note(compact=True)
        assert "2 exact degeneracy(ies)" in uncertainty.source_note()


def test_an_exact_degeneracy_the_tables_temperature_breaks_is_stated_along_its_exact_valley(ecb_cell, drive64):
    # At one temperature under permittivity slopes the K-and-eps(T) scale is exact; a table at another temperature,
    # where the slopes shift the permittivities by fixed amounts, does not share it. Its change is measured along the
    # exact valley and stated as unbounded, never extrapolated with the fit's rounding sigma.
    names = ("k11_pn", "k33_pn", "eps_par", "eps_perp")
    sloped = Thermal(30.0, deps_par_dt=-0.05, deps_perp_dt=-0.005, valid_c=(0.0, 60.0))
    fit = fit_cell(ecb_cell, drive64, _thermal_curves(ecb_cell, drive64, sloped, (55.0,), 0.005,
                                                      np.random.default_rng(2)), fit=names, thermal=sloped)
    assert len(fit.constrained) == 3
    shared = table_uncertainty(fit, 633.0, levels=LEVELS, temperature_c=55.0)
    assert shared.bounded and shared.exact_degeneracies == (True,) and shared.unconstrained[0][2] < 1e-11
    broken = table_uncertainty(fit, 633.0, levels=LEVELS, temperature_c=40.0)
    assert not broken.bounded and broken.exact_degeneracies == (True,)
    (_, sigma, change, _), = broken.unconstrained
    assert math.isinf(sigma) and change > 1e-3
    assert "which the table's temperature (40 C, where the permittivity slopes" in broken.statement
    assert "breaks: along its exact valley the table moves by up to" in broken.statement
    # a thermal model equal to the fit's (not the same object) is the fit's
    same = table_uncertainty(fit, 633.0, levels=LEVELS, temperature_c=40.0, thermal=dataclasses.replace(sloped))
    assert same.statement == broken.statement and "other than the fit's" not in same.statement
    assert "extrapolation" not in broken.statement
    note = broken.source_note()
    assert "rad more" not in note and "weak" not in note
    assert "not bounded by the data along 1 exact degeneracy(ies) of the curves" in note
    assert f"up to {change:.2g} rad per scale step" in note
    # the change is that of the exact map: eps(55 C) and K scaled together, one scale step either way
    m, dt = fit.cell.material, 55.0 - 30.0
    at = np.array([m.k11_pn, m.k33_pn, m.eps_par + sloped.deps_par_dt * dt, m.eps_perp + sloped.deps_perp_dt * dt])
    lam = 1.0 / np.linalg.norm(at / np.array([1.0, 1.0, 0.5, 0.5]))  # one scale step along the valley

    def mapped(factor):
        material = dataclasses.replace(
            m, k11_pn=factor * m.k11_pn, k33_pn=factor * m.k33_pn,
            eps_par=factor * at[2] - sloped.deps_par_dt * dt, eps_perp=factor * at[3] - sloped.deps_perp_dt * dt)
        cell = at_temperature(dataclasses.replace(fit.cell, material=material), sloped, 40.0)
        return lookup_table(cell, fit.drive, 633.0, levels=LEVELS).retardance_rad

    direct = float(np.max(np.abs(mapped(1 + lam) - mapped(1 - lam)))) / 2
    assert change == pytest.approx(direct, rel=0.02)


def test_the_gap_with_the_birefringence_leaves_a_table_elsewhere_unbounded(ecb_cell, drive64):
    # One curve fixes d * delta_n; at 0.05 rad it separates the gap from n_e (through n_eff's dependence on n_e beyond
    # delta_n) by less than a scale step. (At 0.01 rad the same curve constrains both.)
    curves = _curves(ecb_cell, drive64, LEVELS, 0.05, np.random.default_rng(4), wavelengths=(532.0,))
    fit = fit_cell(ecb_cell, drive64, curves, fit=("gap_um", "ne_a"))
    assert len(fit.unconstrained) == 1 and "gap_um" in fit.unconstrained[0]
    assert "second-order effects" in fit.statement
    uncertainty = table_uncertainty(fit, 450.0, levels=LEVELS)
    assert not uncertainty.bounded
    assert uncertainty.unconstrained[0][2] > 1e-6
    assert "do not bound it" in uncertainty.statement
    # the combination has a finite sigma: the source carries the extrapolated change at that sigma
    (_, sigma, change, _), = uncertainty.unconstrained
    note = uncertainty.source_note()
    assert math.isfinite(sigma) and "weakly bounded along 1 parameter combination(s)" in note
    assert f"about {sigma * change:.2g} rad more at their 1-sigma" in note and "not bounded" not in note
    assert f"1 weak comb. ~{sigma * change:.2g} rad at 1-sigma" in uncertainty.source_note(compact=True)


def _orthogonal_532(ecb_cell, drive64, seed):
    table = lookup_table(ecb_cell, drive64, 532.0, levels=LEVELS)
    q = table.retardance_rad[table.index_of(np.asarray(LEVELS))] + np.random.default_rng(seed).normal(0, 0.01,
                                                                                                    len(LEVELS))
    return [PhaseCurve(532.0, LEVELS, tuple(q), 0.01, reference="ORTHOGONAL")]


#: The unit direction in (ne_a, ne_b_um2) scale steps (0.01, 0.001) that holds n_e at 532 nm.
_CAUCHY_AT_532 = np.array([-0.001 / 0.532**2 / 0.01, 1.0]) / math.hypot(0.001 / 0.532**2 / 0.01, 1.0)


def _cauchy_valley_change(fit, wavelength_nm, direction):
    """Half the change of the retardance between one scale step either way along ``direction`` (scale steps of
    ``ne_a``, ``ne_b_um2``): the dispersion's exact valley, which is straight (n_e at a wavelength is linear in the
    Cauchy coefficients)."""

    m = fit.cell.material

    def table(sign):
        da, db = sign * direction[0] * 0.01, sign * direction[1] * 0.001
        n_e = Cauchy(m.n_e.a + da, m.n_e.b_um2 + db, m.n_e.c_um4)
        cell = dataclasses.replace(fit.cell, material=dataclasses.replace(m, n_e=n_e))
        return lookup_table(cell, fit.drive, wavelength_nm, levels=LEVELS).retardance_rad

    return float(np.max(np.abs(table(1.0) - table(-1.0)))) / 2


def _representative_at_532(fit):
    # The measurements fix n_e(532) alone. Roundoff in the fit can place n_e(800) below n_o (#94).
    # Move along the exact linear degeneracy to the initial b, keeping the fitted n_e(532) and Jacobian.
    m = fit.cell.material
    b = fit.initial["ne_b_um2"]
    a = m.n_e.a + (m.n_e.b_um2 - b) / 0.532**2
    material = dataclasses.replace(m, n_e=Cauchy(a, b, m.n_e.c_um4))
    assert material.n_e.index(532.0) == pytest.approx(m.n_e.index(532.0), abs=1e-14)
    return dataclasses.replace(fit, cell=dataclasses.replace(fit.cell, material=material),
                               parameters={**fit.parameters, "ne_a": a, "ne_b_um2": b})


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rounding_level_free_directions_that_mix_are_classified_on_their_span(ecb_cell, drive64, seed):
    # Regression (#15 review): (ne_a, ne_b, eps_par, eps_perp, drive_scale) from one 532 nm ORTHOGONAL curve leaves two
    # exact degeneracies free, the director's (eps / s^2 against s) and the dispersion's (Cauchy a against b, exact at
    # one wavelength). Their singular values are both rounding, so their singular vectors mix (the director's lay at
    # 0.9983 of its null space for seed 1); a test of each vector alone probed it along a straight line and turned
    # 8.5e-6 rad per step and a rounding sigma of 1.25e5 steps into "about 1.07 rad", bounded=False. Both exact maps
    # leave the 532 nm table unchanged.
    from os_optics_lc.engine import to_calibrated_phase_response

    names = ("ne_a", "ne_b_um2", "eps_par", "eps_perp", "drive_scale")
    fit = fit_cell(ecb_cell, drive64, _orthogonal_532(ecb_cell, drive64, seed), fit=names)
    assert len(fit.constrained) == 3 and len(fit.unconstrained) == 2
    assert all(math.isinf(fit.sigma[n]) for n in names)
    assert fit.statement.count("an exact degeneracy of the director") == 1
    assert "an exact degeneracy of the n_e dispersion at the measured wavelength(s)" in fit.statement
    assert "weakly constrained" not in fit.statement
    assert _exact_map_leaves_the_table(fit.cell, fit.drive, 532.0, eps=1 / 1.3**2, scale=1.3) < 1e-12
    assert _cauchy_valley_change(fit, 532.0, _CAUCHY_AT_532) < 1e-12
    uncertainty = table_uncertainty(fit, 532.0, levels=LEVELS)
    assert uncertainty.bounded and uncertainty.exact_degeneracies == (True, True)
    assert all(math.isinf(s) and c < 1e-10 and a < 1e-10 for _, s, c, a in uncertainty.unconstrained)
    assert "exact degeneracy of the director" in uncertainty.statement
    assert "exact degeneracy of the n_e dispersion at the curves' wavelength(s) (532 nm" in uncertainty.statement
    assert "extrapolation" not in uncertainty.statement and "Not bounded" not in uncertainty.statement
    note, compact = uncertainty.source_note(), uncertainty.source_note(compact=True)
    assert "rad more" not in note and "weak" not in note and "not bounded" not in note
    assert "2 exact degeneracy(ies) of the model, unconstrained by the data, that the table does not depend on" in note
    assert "weak" not in compact and "unbounded" not in compact and "2 exact degen." in compact
    payload, _ = to_calibrated_phase_response(fit, 532.0, validate=False)
    assert "rad more" not in payload["source"] and "weak" not in payload["source"]
    # at another wavelength the dispersion's degeneracy moves the table (stated with its real change along the valley,
    # never extrapolated with a rounding sigma); the director's is still shared
    away = table_uncertainty(_representative_at_532(fit), 800.0, levels=LEVELS)
    assert not away.bounded and away.exact_degeneracies == (True, True)
    (director, d_sigma, d_change, _), (dispersion, c_sigma, c_change, _) = away.unconstrained
    assert "eps_par" in director and "ne_a" in dispersion and "eps_par" not in dispersion
    assert math.isinf(d_sigma) and d_change < 1e-10 and math.isinf(c_sigma) and c_change > 1e-3
    assert "which the table's wavelength (800 nm) breaks" in away.statement and "extrapolation" not in away.statement
    compact = away.source_note(compact=True)
    assert "weak" not in compact and "1 exact degen. table does not depend on" in compact
    assert f"1 exact degen. broken here, unbounded, ~{c_change:.2g} rad/step" in compact


def test_the_dispersion_at_one_wavelength_is_exact_and_a_table_at_another_is_unbounded(ecb_cell, drive64):
    fit = fit_cell(ecb_cell, drive64, _orthogonal_532(ecb_cell, drive64, 1), fit=("ne_a", "ne_b_um2"))
    assert len(fit.constrained) == 1
    assert "an exact degeneracy of the n_e dispersion at the measured wavelength(s)" in fit.statement
    assert "only through n_e at the 1 measured wavelength(s)" in fit.statement
    shared = table_uncertainty(fit, 532.0, levels=LEVELS)
    assert shared.bounded and shared.exact_degeneracies == (True,) and shared.unconstrained[0][2] < 1e-11
    fit = _representative_at_532(fit)
    broken = table_uncertainty(fit, 800.0, levels=LEVELS)
    assert not broken.bounded and broken.exact_degeneracies == (True,)
    (combination, sigma, change, _), = broken.unconstrained
    assert math.isinf(sigma) and change > 1e-3
    # the change is that of the exact map: n_e at 532 nm held, one scale step either way
    assert change == pytest.approx(_cauchy_valley_change(fit, 800.0, _CAUCHY_AT_532), rel=1e-6)
    assert "which the table's wavelength (800 nm) breaks" in broken.statement
    assert "fix a Cauchy coefficient of it, or measure at the table's wavelength" in broken.statement
    assert "extrapolation" not in broken.statement and "one sigma would move" not in broken.statement
    note, compact = broken.source_note(), broken.source_note(compact=True)
    assert "rad more" not in note and "weak" not in note and "weak" not in compact
    assert "not bounded by the data along 1 exact degeneracy(ies) of the curves" in note
    assert f"up to {change:.2g} rad per scale step" in note
    assert f"1 exact degen. broken here, unbounded, ~{change:.2g} rad/step" in compact


def test_a_probe_that_cannot_be_followed_says_so(ecb_cell, drive64, monkeypatch):
    from os_optics_lc import calibrate

    curves = _curves(ecb_cell, drive64, LEVELS, 0.01, np.random.default_rng(3), wavelengths=(532.0,))
    fit = fit_cell(ecb_cell, drive64, curves, fit=("eps_par", "eps_perp", "drive_scale"))
    monkeypatch.setattr(calibrate, "_valley_point", lambda *args, **kwargs: None)  # no Newton step converges
    uncertainty = table_uncertainty(fit, 532.0, levels=LEVELS)
    assert not uncertainty.bounded and uncertainty.exact_degeneracies == (True,)
    assert math.isnan(uncertainty.unconstrained[0][2])
    assert "the table could not be followed" in uncertainty.statement
    note, compact = uncertainty.source_note(), uncertainty.source_note(compact=True)
    for text in (uncertainty.statement, note, compact):
        assert "inf rad" not in text and "nan" not in text
    assert "1 unconstrained parameter combination(s) the table could not be followed along" in note
    assert "1 comb. not followable, unbounded" in compact


@pytest.mark.parametrize("reference", ["RELATIVE", "ORTHOGONAL"])
def test_wrapped_curves_are_fitted_on_the_models_branch(ecb_cell, drive64, reference):
    levels = tuple(range(0, 64, 2)) + (63,)
    rng = np.random.default_rng(6)
    clean = _curves(ecb_cell, drive64, levels, 0.02, None, wavelengths=(450.0, 532.0), reference=reference)
    noise = [rng.normal(0.0, 0.02, len(levels)) for _ in clean]
    wrapped = [dataclasses.replace(c, phase_rad=tuple(np.mod(np.array(c.phase_rad) + e, 2 * math.pi)), wrapped=True)
               for c, e in zip(clean, noise)]
    start = _with(ecb_cell, n_e=Cauchy(1.675, 0.014))
    fit = fit_cell(start, drive64, wrapped)
    assert fit.consistent
    assert abs(fit.parameters["ne_a"] - 1.68) < 3 * fit.sigma["ne_a"]
    for curve, clean_curve, e, unwrapped, offset in zip(wrapped, clean, noise, fit.unwrapped_rad, fit.offsets_rad):
        # each wrapped phase is put back by whole turns onto the model's branch: the clean curve plus its noise, up to
        # one constant number of turns for a RELATIVE curve (its offset carries them)
        shift = unwrapped - (np.array(clean_curve.phase_rad) + e)
        turns = shift / (2 * math.pi)
        np.testing.assert_allclose(turns, np.round(turns), atol=1e-9)
        assert len(set(np.round(turns).tolist())) == 1
        if reference == "ORTHOGONAL":
            assert np.all(np.round(turns) == 0) and offset == 0
    # fine sampling: every step between measured levels below pi
    assert fit.unresolved_branch == ((), ())


def test_coarsely_sampled_wrapped_curves_state_where_the_branch_rests_on_the_model(ecb_cell, drive64):
    levels = tuple(range(0, 64, 8)) + (63,)
    curves = _curves(ecb_cell, drive64, levels, 0.02, np.random.default_rng(8), wavelengths=(450.0,), wrapped=True)
    fit = fit_cell(_with(ecb_cell, n_e=Cauchy(1.679, 0.0149)), drive64, curves)
    assert fit.unresolved_branch[0]
    assert all(b > a for a, b in fit.unresolved_branch[0])
    assert "do not tell the branch" in fit.statement


def test_inconsistent_data_are_flagged_and_refused_by_the_table(ecb_cell, drive64):
    # noise ten times the declared sigma
    rng = np.random.default_rng(9)
    curves = [dataclasses.replace(c, sigma_rad=0.005) for c in _curves(ecb_cell, drive64, LEVELS, 0.05, rng)]
    fit = fit_cell(ecb_cell, drive64, curves)
    assert not fit.consistent and fit.p_value < 1e-3
    assert "not consistent with the model" in fit.statement
    with pytest.raises(ValueError, match="not consistent"):
        table_uncertainty(fit, 532.0, levels=LEVELS)
    scaled = table_uncertainty(fit, 532.0, levels=LEVELS, inconsistent="scale")
    assert scaled.covariance_scale == pytest.approx(fit.reduced_chi2)
    assert "scaled by chi2 / dof" in scaled.statement


def test_failing_data_raise_clear_errors(ecb_cell, drive64):
    with pytest.raises(ValueError, match="two levels"):
        PhaseCurve(532.0, (3,), (1.0,), 0.01)
    with pytest.raises(ValueError, match="one measured phase per level"):
        PhaseCurve(532.0, (0, 1), (1.0,), 0.01, reference="ORTHOGONAL")
    with pytest.raises(ValueError, match="positive"):
        PhaseCurve(532.0, (0, 1), (0.0, 1.0), 0.0)
    with pytest.raises(ValueError, match="at least one"):
        fit_cell(ecb_cell, drive64, [])
    with pytest.raises(ValueError, match="parameters"):
        fit_cell(ecb_cell, drive64, [PhaseCurve(532.0, (0, 1), (0.0, -1.0), 0.01)], fit=("n_o",))
    with pytest.raises(ValueError, match="level 70"):
        fit_cell(ecb_cell, drive64, [PhaseCurve(532.0, (0, 70), (0.0, -1.0), 0.01)])
    with pytest.raises(ValueError, match="thermal"):
        fit_cell(ecb_cell, drive64, [PhaseCurve(532.0, (0, 1), (0.0, -1.0), 0.01, temperature_c=30.0)])
    closed = _with(ecb_cell, n_e=Cauchy(1.50, 0.005))
    with pytest.raises(ValueError, match="starting point"):
        fit_cell(closed, drive64, [PhaseCurve(532.0, (0, 1), (0.0, -1.0), 0.01)])


def test_curves_at_several_temperatures_calibrate_the_cell_at_the_thermal_reference(ecb_cell, drive64):
    thermal = Thermal(25.0, dn_o_dt=-2e-4, dn_e_dt=-8e-4, dk11_rel_dt=-0.01, valid_c=(10.0, 40.0))
    rng = np.random.default_rng(12)
    curves = []
    for t in (15.0, 35.0):
        curves += _curves(at_temperature(ecb_cell, thermal, t), drive64, LEVELS, 0.02, rng,
                          wavelengths=(450.0, 650.0), temperature_c=t)
    start = _with(ecb_cell, n_e=Cauchy(1.66, 0.012), k11_pn=11.0)
    fit = fit_cell(start, drive64, curves, fit=("ne_a", "ne_b_um2", "k11_pn"), thermal=thermal)
    assert fit.consistent and fit.thermal is thermal
    for name, value in (("ne_a", 1.68), ("ne_b_um2", 0.015), ("k11_pn", 12.0)):
        assert abs(fit.parameters[name] - value) < 3 * fit.sigma[name], name
    assert "15, 35 C" in fit.statement
    # a table at a third temperature carries the calibration through the thermal model
    uncertainty = table_uncertainty(fit, 532.0, levels=LEVELS, temperature_c=25.0)
    expected = lookup_table(fit.cell, drive64, 532.0, levels=LEVELS)
    assert np.array_equal(uncertainty.table.retardance_rad, expected.retardance_rad)


def test_a_berreman_calibration_uses_the_berreman_table(ecb_cell):
    cell = dataclasses.replace(ecb_cell, cover_layers=(Layer(1.52, 0.5),), incident_index=1.52,
                               mirror_reflectance=0.9)
    drive = DriveMap.linear(16, 0.0, 5.0)
    levels = tuple(range(0, 16, 3)) + (15,)  # level 15 twice: a repeated measurement
    curves = _curves(cell, drive, levels, 0.02, np.random.default_rng(1), wavelengths=(532.0,), method="berreman")
    fit = fit_cell(_with(cell, n_e=Cauchy(1.675, 0.015)), drive, curves, fit=("ne_a",), method="berreman")
    assert abs(fit.parameters["ne_a"] - 1.68) < 3 * fit.sigma["ne_a"]
    table = lookup_table(fit.cell, drive, 532.0, levels=levels, method="berreman")
    np.testing.assert_array_equal(fit.model_rad[0], table.phase_rad[table.index_of(np.array(levels))])
    uncertainty = table_uncertainty(fit, 532.0, levels=levels)
    assert np.all(uncertainty.amplitude_sigma > 0)  # the interfaces make the amplitude depend on n_e


def test_the_linear_propagation_matches_repeated_noisy_fits(ecb_cell):
    # Monte Carlo: about 68 % of repeated fits lie within one stated sigma of the truth, and the spread of the fitted
    # tables matches the propagated table sigma (a coarse director grid keeps this fast; it is the same in data and fit)
    n_z, sigma, repeats = 32, 0.03, 80
    drive = DriveMap.linear(9, 0.0, 5.0)
    levels = tuple(range(9))
    clean = _curves(ecb_cell, drive, levels, sigma, None, wavelengths=(450.0, 650.0), n_z=n_z)
    truth = np.array([1.68, 0.015, 12.0])
    names = ("ne_a", "ne_b_um2", "k11_pn")
    rng = np.random.default_rng(2026)
    within, mahalanobis, tables, reference = [], [], [], None
    for _ in range(repeats):
        noisy = [dataclasses.replace(c, phase_rad=tuple(np.array(c.phase_rad) + rng.normal(0, sigma, len(levels))))
                 for c in clean]
        fit = fit_cell(ecb_cell, drive, noisy, fit=names, n_z=n_z)
        assert fit.success and not fit.unconstrained
        error = np.array([fit.parameters[n] for n in names]) - truth
        within.append(np.abs(error) <= np.array([fit.sigma[n] for n in names]))
        mahalanobis.append(float(error @ np.linalg.solve(fit.covariance, error)))
        tables.append(lookup_table(fit.cell, drive, 532.0, n_z=n_z).retardance_rad)
        reference = reference or fit
    coverage = np.mean(within, axis=0)
    assert np.all((coverage > 0.55) & (coverage < 0.81)), coverage
    assert abs(np.mean(mahalanobis) - 3) < 3 * math.sqrt(6 / repeats)  # chi2 with 3 degrees of freedom
    uncertainty = table_uncertainty(reference, 532.0)
    spread = np.std(tables, axis=0, ddof=1)
    ratio = spread[1:] / uncertainty.retardance_sigma_rad[1:]
    assert np.all((ratio > 0.8) & (ratio < 1.25)), ratio
    assert np.max(uncertainty.second_order_rad / uncertainty.retardance_sigma_rad) < 0.1
    assert "the linear propagation holds" in uncertainty.statement


def test_the_level0_and_amplitude_uncertainties_follow_the_covariance(ecb_cell, drive64):
    curves = _curves(ecb_cell, drive64, LEVELS, 0.02, np.random.default_rng(13))
    fit = fit_cell(ecb_cell, drive64, curves, fit=("ne_a", "ne_b_um2", "pretilt_deg"))
    u = table_uncertainty(fit, 532.0, levels=LEVELS)
    assert u.level0_sigma_rad[0] == 0
    # the phase relative to level 0 and the retardance differ by a constant at normal incidence, so their
    # covariances differ by the level-0 row and column
    c = u.retardance_covariance
    expected = c - c[0][None, :] - c[:, 0][:, None] + c[0, 0]
    np.testing.assert_allclose(u.level0_covariance, expected, atol=1e-12)
    np.testing.assert_allclose(u.amplitude_sigma, 0.0, atol=1e-12)  # Jones on an ideal mirror: amplitude 1
    assert u.phase_sigma_rad("LEVEL_0") is u.level0_sigma_rad
    with pytest.raises(ValueError, match="reference"):
        u.phase_sigma_rad("MIRROR")


@engine
def test_a_calibrated_engine_table_states_its_uncertainty_in_its_source(ecb_cell, drive64):
    from os_optics_lc.engine import to_calibrated_phase_response, to_phase_response

    curves = _curves(ecb_cell, drive64, LEVELS, 0.02, np.random.default_rng(14))
    fit = fit_cell(_with(ecb_cell, n_e=Cauchy(1.67, 0.014)), drive64, curves, fit=("ne_a", "ne_b_um2"))
    full = DriveMap.linear(128, 0.0, 5.0)
    for reference in ("ORTHOGONAL", "LEVEL_0"):
        payload, uncertainty = to_calibrated_phase_response(fit, 532.0, drive=full, reference=reference)
        plain = to_phase_response(fit.cell, full, 532.0, reference=reference)
        assert payload["phase_rad"] == plain["phase_rad"] and payload["amplitude"] == plain["amplitude"]
        assert payload["data_kind"] == "INDEPENDENTLY_COMPUTED"
        assert payload["source"] == plain["source"] + uncertainty.source_note(reference)
        assert f"calibrated to {fit.data_count} measured phases" in payload["source"]
        assert f"{float(np.max(uncertainty.phase_sigma_rad(reference))):.2g} rad" in payload["source"]
        assert len(uncertainty.levels) == 128
    # a note that would take the source past the contract's 500 characters gives way to the compact one
    from os_optics_lc.engine import SOURCE_MAX_CHARS, _phase_response

    common = dict(reference="ORTHOGONAL", method="jones", n_z=64, tol=1e-10, validate=True, polar_deg=0.0,
                  azimuth_deg=0.0, amplitude_overshoot="refuse", thermal=None, temperature_c=None, coupling="omit")
    compact = uncertainty.source_note(compact=True)
    long = _phase_response(fit.cell, full, 532.0, note=("; " + "x" * SOURCE_MAX_CHARS, compact), **common)
    assert long["source"].endswith(compact) and len(long["source"]) <= SOURCE_MAX_CHARS
    assert compact.startswith(f"; fit_cell, {fit.data_count} phases: phase 1-sigma <= ")


def _thermal_curves(cell, drive, thermal, temperatures, sigma, rng):
    curves = []
    for t in temperatures:
        curves += _curves(at_temperature(cell, thermal, t), drive, LEVELS, sigma, rng, wavelengths=(532.0,),
                          temperature_c=t)
    return curves


def test_permittivity_slopes_across_temperatures_fix_the_scale_only_through_the_slopes(ecb_cell, drive64):
    # The K-and-eps scaling is exact at one temperature and under shifts in proportion to the permittivities; a Thermal
    # shifts them by fixed amounts per kelvin, so curves at two temperatures constrain the fourth combination too, but
    # only through the declared (unpropagated) slopes, and the statement says so.
    names = ("k11_pn", "k33_pn", "eps_par", "eps_perp")
    sloped = Thermal(30.0, deps_par_dt=-0.05, deps_perp_dt=-0.005, valid_c=(0.0, 60.0))
    fit = fit_cell(ecb_cell, drive64, _thermal_curves(ecb_cell, drive64, sloped, (5.0, 55.0), 0.005,
                                                      np.random.default_rng(2)), fit=names, thermal=sloped)
    assert len(fit.constrained) == 4 and all(math.isfinite(fit.sigma[n]) for n in names)
    assert len(fit.thermal_slope_combinations) == 1
    # the slope-fixed combination is the common scaling of (K11, K33, eps_par, eps_perp)
    terms = re.findall(r"([+-][0-9.]+) x \((\w+) /", fit.thermal_slope_combinations[0])
    assert [n for _, n in terms] == list(names)
    direction = np.array([float(v) for v, _ in terms])
    expected = np.array([12.0 / 1, 18.0 / 1, 15.0 / 0.5, 5.0 / 0.5]) / 30.0
    np.testing.assert_allclose(np.abs(direction), expected, atol=0.01)
    assert "at most 3 combination(s) of the 4 fitted among these could be constrained" in fit.statement
    assert "reached only through the declared permittivity slopes" in fit.statement
    assert "fixed by the declared slopes alone" in fit.statement
    assert "can be constrained" not in fit.statement
    uncertainty = table_uncertainty(fit, 633.0, levels=LEVELS)
    assert uncertainty.thermal_slopes and "declared permittivity slopes" in uncertainty.statement
    assert "fixed only by the declared thermal slopes" in uncertainty.source_note()
    # without permittivity slopes the degeneracy is exact across temperatures (the K slopes are relative) ...
    relative = Thermal(30.0, dk11_rel_dt=-0.01, dk33_rel_dt=-0.008, valid_c=(0.0, 60.0))
    fit = fit_cell(ecb_cell, drive64, _thermal_curves(ecb_cell, drive64, relative, (5.0, 55.0), 0.005,
                                                      np.random.default_rng(2)), fit=names, thermal=relative)
    assert len(fit.constrained) == 3 and fit.thermal_slope_combinations == ()
    assert "at most 3 combination(s) of the 4 fitted among these can be constrained" in fit.statement
    assert "an exact degeneracy of the director" in fit.statement
    assert "degrees of freedom left: 29." in fit.statement  # no weakly constrained combination to caveat
    # ... and so it is at one temperature with them
    fit = fit_cell(ecb_cell, drive64, _thermal_curves(ecb_cell, drive64, sloped, (55.0,), 0.005,
                                                      np.random.default_rng(2)), fit=names, thermal=sloped)
    assert len(fit.constrained) == 3 and fit.thermal_slope_combinations == ()
    assert not table_uncertainty(fit, 633.0, levels=LEVELS, temperature_c=55.0).thermal_slopes


def test_a_fit_on_a_limit_of_the_model_says_so(ecb_cell, va_cell):
    # the drive's 0 V: a fitted offset with a 0 V level cannot go below 0
    drive = DriveMap.linear(32, 0.0, 6.0)
    levels = tuple(range(0, 32, 2)) + (31,)
    curves = _curves(va_cell, drive, levels, 0.01, np.random.default_rng(5), wavelengths=(532.0, 650.0))
    fit = fit_cell(va_cell, drive, curves, fit=("drive_scale", "drive_offset_v", "ne_a"))
    assert "(drive_scale * V + drive_offset_v)^2 * eps_perp / K11" in fit.statement
    assert "limit of the model" in fit.statement and "the drive's 0 V" in fit.statement
    # a pretilt fitted to a cell without pretilt sits on its bound of 0
    flat = _with(ecb_cell, pretilt_deg=0.0)
    curves = _curves(flat, DriveMap.linear(64, 0.0, 5.0), LEVELS, 0.01, np.random.default_rng(7),
                     wavelengths=(532.0,))
    fit = fit_cell(_with(ecb_cell, pretilt_deg=1.0), DriveMap.linear(64, 0.0, 5.0), curves,
                   fit=("pretilt_deg", "ne_a"))
    assert "the pretilt at" in fit.statement and "its lower bound 0" in fit.statement


def test_a_linearisation_that_cannot_be_checked_is_not_stated_as_holding(ecb_cell):
    # a stroke near zero puts n_e = n_o within one sigma: the only constrained combination is one-sided
    drive = DriveMap.linear(2, 0.0, 5.0)
    fit = fit_cell(ecb_cell, drive, [PhaseCurve(450.0, (0, 1), (0.0, -0.001), 0.02)], fit=("ne_a",))
    uncertainty = table_uncertainty(fit, 450.0)
    assert uncertainty.one_sided == 1
    assert np.all(np.isnan(uncertainty.second_order_rad))
    assert "not checked" in uncertainty.statement and "linear propagation holds" not in uncertainty.statement


def test_the_level0_sigma_is_that_of_the_written_level0_column_at_oblique_incidence(ecb_cell):
    # Off the director's plane at oblique incidence, with a cover layer, the orthogonal axis' phase depends on the
    # level, so the engine's LEVEL_0 column (the retardance relative to level 0) is not the modulated-axis phase
    # relative to level 0. The stated sigma is that of the written column: a direct central difference of the column at
    # the sigma points of the fit's covariance.
    from os_optics_lc.calibrate import CALIBRATION_SCALES
    from os_optics_lc.engine import _incidence, to_calibrated_phase_response, to_phase_response

    cell = dataclasses.replace(ecb_cell, cover_layers=(Layer(1.52, 0.5),), incident_index=1.52)
    drive = DriveMap.linear(9, 0.0, 5.0)
    levels = tuple(range(9))
    curves = _curves(cell, drive, levels, 0.01, np.random.default_rng(3), wavelengths=(532.0, 650.0), n_z=48,
                     method="berreman")
    fit = fit_cell(_with(cell, n_e=Cauchy(1.675, 0.015), pretilt_deg=3.0), drive, curves,
                   fit=("ne_a", "pretilt_deg"), method="berreman", n_z=48)
    assert not fit.unconstrained
    angles = dict(polar_deg=20.0, azimuth_deg=45.0, amplitude_overshoot="clip", validate=False)
    table_drive = DriveMap.linear(33, 0.0, 5.0)  # fine enough that neighbouring rows stay within pi
    payload, uncertainty = to_calibrated_phase_response(fit, 532.0, drive=table_drive, reference="LEVEL_0", **angles)
    np.testing.assert_allclose(np.array(payload["phase_rad"], dtype=float),
                               uncertainty.table.retardance_rad - uncertainty.table.retardance_rad[0], atol=1e-9)
    model, scales = fit._model, np.array([CALIBRATION_SCALES[n] for n in fit.names])
    columns, phases = [], []
    for i in range(len(fit.names)):
        step = fit.uncertainties[i] * fit.directions[i] * scales
        written, phase = [], []
        for sign in (1.0, -1.0):
            values = model.values(fit._x() + sign * step)
            c = model.cell_of(values)
            written.append(np.array(to_phase_response(c, table_drive, 532.0, reference="LEVEL_0", method="berreman",
                                                      n_z=48, **angles)["phase_rad"], dtype=float))
            table = lookup_table(c, table_drive, 532.0, method="berreman", n_z=48,
                                 incident=_incidence(c, 20.0, 45.0))
            phase.append(table.phase_rad - table.phase_rad[0])
        columns.append((written[0] - written[1]) / 2)
        phases.append((phase[0] - phase[1]) / 2)
    direct = np.sqrt(np.sum(np.array(columns) ** 2, axis=0))
    np.testing.assert_allclose(uncertainty.level0_sigma_rad, direct, rtol=1e-5, atol=1e-8)
    assert uncertainty.phase_sigma_rad("LEVEL_0") is uncertainty.level0_sigma_rad
    # the modulated-axis phase relative to level 0 has another sigma there: the test tells the two apart
    other = np.sqrt(np.sum(np.array(phases) ** 2, axis=0))
    assert np.max(np.abs(other[1:] / direct[1:] - 1)) > 0.02


@engine
def test_the_amplitude_sigma_is_that_of_the_written_clipped_amplitude(va_cell):
    # Over a lossy mirror the Berreman amplitude overshoots sqrt(mirror_reflectance) at every level; "clip" writes 1
    # there, so the engine table's amplitude carries no uncertainty, while the unclipped amplitude has one.
    from os_optics_lc.engine import to_calibrated_phase_response

    cell = dataclasses.replace(va_cell, mirror_reflectance=0.9)
    drive = DriveMap.linear(16, 0.0, 6.0)
    curves = _curves(cell, drive, tuple(range(16)), 0.02, np.random.default_rng(1), wavelengths=(532.0,),
                     method="berreman", n_z=48)
    fit = fit_cell(_with(cell, n_e=Cauchy(1.597, cell.material.n_e.b_um2)), drive, curves, fit=("ne_a",),
                   method="berreman", n_z=48)
    unclipped = table_uncertainty(fit, 532.0)
    assert np.all(unclipped.amplitude_sigma > 0)
    payload, written = to_calibrated_phase_response(fit, 532.0, amplitude_overshoot="clip", validate=False)
    assert payload["amplitude"] == ["1"] * 16 and "amplitude clipped to 1 at 16 levels" in payload["source"]
    assert np.all(written.amplitude_sigma == 0) and "amplitude 1-sigma up to 0" in payload["source"]
    np.testing.assert_array_equal(written.retardance_sigma_rad, unclipped.retardance_sigma_rad)


# ------------------------------------------------------------------------------------------- follow-ups of #75 / #76


def test_exact_degeneracies_are_projected_out_before_the_split_at_any_declared_sigma(ecb_cell, drive64):
    # #77: eps_par, eps_perp and the drive scale from noiseless curves at one wavelength have one exact degeneracy of
    # the director (eps / s^2). Its finite-difference singular value is not 0, and at a declared sigma of 1e-7 rad it
    # came out above one, so the degeneracy was counted as constrained. Projected out first, it has singular value 0
    # and stays unconstrained at every sigma.
    from os_optics_lc.calibrate import CALIBRATION_SCALES, _exact_null_space

    for sigma in (1e-2, 1e-7):
        curves = _curves(ecb_cell, drive64, LEVELS, sigma, wavelengths=(532.0,))
        fit = fit_cell(ecb_cell, drive64, curves, fit=("eps_par", "eps_perp", "drive_scale"))
        assert len(fit.constrained) == 2 and len(fit.unconstrained) == 1
        assert fit.singular_values[-1] == 0.0 and math.isinf(fit.uncertainties[-1])
        assert fit.singular_values[1] > 1.0
        scales = np.array([CALIBRATION_SCALES[n] for n in fit.names])
        (null,) = dict(_exact_null_space(fit._model, fit._x(), scales))["director"]
        assert abs(float(fit.directions[-1] @ null)) == pytest.approx(1.0, abs=1e-12)
        assert np.max(np.abs(fit.directions[:2] @ null)) < 1e-12
        assert "an exact degeneracy of the director" in fit.statement


def test_a_source_with_every_flag_falls_back_to_the_minimal_note(ecb_cell, drive64):
    # #77: the compact note can reach about 310 characters; with Berreman at oblique incidence and a temperature the
    # source then passed 500 and validation raised. The minimal note keeps it within the contract.
    from os_optics_lc.engine import SOURCE_MAX_CHARS, _phase_response

    curves = _curves(ecb_cell, drive64, LEVELS, 0.01, np.random.default_rng(3), wavelengths=(532.0,))
    fit = fit_cell(ecb_cell, drive64, curves, fit=("eps_par", "eps_perp", "drive_scale"))
    base = table_uncertainty(fit, 532.0, levels=LEVELS)
    every = dataclasses.replace(
        base, covariance_scale=12.3, thermal_slopes=True,
        unconstrained=(("a", 0.5, 0.1, 0.1), ("b", math.inf, 0.1, 0.1), ("c", math.inf, 1e-9, 1e-9),
                       ("d", math.inf, 0.1, 0.1), ("e", math.inf, math.nan, math.nan)),
        exact_degeneracies=(False, False, True, True, False))
    notes = tuple(every.source_note("LEVEL_0", **kw) for kw in ({}, {"compact": True}, {"minimal": True}))
    assert len(notes[1]) > 300 and len(notes[2]) <= 130
    assert notes[2].startswith("; fit_cell: phase 1-sigma <= ") and notes[2].endswith(", 3 comb. unbounded")
    assert "cov x12.3" in notes[2] and "weak ~" in notes[2]
    thermal = Thermal(25.0, dn_e_dt=-3e-4, valid_c=(0.0, 60.0))
    kw = {"reference": "LEVEL_0", "method": "berreman", "n_z": 32, "tol": 1e-10, "validate": False,
          "polar_deg": 12.345678, "azimuth_deg": 180.0, "amplitude_overshoot": "clip", "thermal": thermal,
          "temperature_c": 31.123456, "coupling": "omit"}
    plain = _phase_response(fit.cell, DriveMap.linear(8, 0.0, 5.0), 532.0, **kw)["source"]
    assert len(plain) + len(notes[1]) > SOURCE_MAX_CHARS
    source = _phase_response(fit.cell, DriveMap.linear(8, 0.0, 5.0), 532.0, note=notes, **kw)["source"]
    assert source == plain + notes[2] and len(source) <= SOURCE_MAX_CHARS


def test_a_cell_refused_away_from_the_measured_wavelength_says_why(ecb_cell, drive64):
    # #77: two Cauchy terms of n_e from curves at one wavelength fix n_e only there; along that exact degeneracy the
    # birefringence can close at another wavelength, and the refusal says so.
    curves = _curves(ecb_cell, drive64, LEVELS, 0.01, np.random.default_rng(3), wavelengths=(532.0,))
    fit = fit_cell(ecb_cell, drive64, curves, fit=("ne_a", "ne_b_um2"))
    a, b = fit.parameters["ne_a"], fit.parameters["ne_b_um2"]
    shift = -0.1 - b  # along the valley: n_e at 532 nm kept
    moved = dataclasses.replace(fit, parameters={"ne_a": a - shift / 0.532**2, "ne_b_um2": b + shift})
    n_e = fit._model.cell_of(moved.parameters).material.n_e
    assert n_e.index(532.0) == pytest.approx(fit.cell.material.n_e.index(532.0), abs=1e-12)
    assert n_e.index(400.0) < 1.5
    with pytest.raises(ValueError, match="does not exceed n_o .* at 400") as error:
        table_uncertainty(moved, 400.0, levels=LEVELS)
    assert "2 Cauchy terms of n_e for 1 measured wavelength(s) (532 nm)" in str(error.value)
    assert "fit fewer Cauchy terms, or add curves at more wavelengths" in str(error.value)


def test_every_refusal_at_another_wavelength_says_why(va_cell, monkeypatch):
    # #88: a calibrated cell refused because a fitted value lies outside its bounds or because the fitted drive is
    # not a drive map got no reason text (only the cell, temperature and indices were checked again); and the
    # dispersion hint, which runs inside the error path, could hide the refusal if it failed itself.
    from os_optics_lc import calibrate

    declared = DriveMap.linear(32, 0.0, 6.0)
    levels = tuple(range(0, 32, 4)) + (31,)
    true_drive = DriveMap(tuple(0.95 * v + 0.2 for v in declared.voltages_v), declared.kind)
    curves = _curves(va_cell, true_drive, levels, 0.01, wavelengths=(532.0, 650.0))
    fit = fit_cell(va_cell, declared, curves, fit=("drive_scale", "drive_offset_v", "ne_a"))
    below = dataclasses.replace(fit, parameters={**fit.parameters, "drive_scale": -0.1})
    with pytest.raises(ValueError, match=r"not admitted at 600 nm \(drive_scale -0\.1 outside \[1e-06, inf\]\)"):
        table_uncertainty(below, 600.0, levels=levels)
    negative = dataclasses.replace(fit, parameters={**fit.parameters, "drive_offset_v": -0.5})
    with pytest.raises(ValueError, match=r"not admitted at 600 nm \(drive voltages are RMS values: not negative\)"):
        table_uncertainty(negative, 600.0, levels=levels)

    def broken(*args, **kwargs):
        raise RuntimeError("the hint failed")

    monkeypatch.setattr(calibrate, "_exact_null_space", broken)
    with pytest.raises(ValueError, match=r"not admitted at 600 nm \(drive voltages are RMS values: not negative\)$"):
        table_uncertainty(negative, 600.0, levels=levels)
