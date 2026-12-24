"""Cell specification search and fabrication tolerance (os_optics_lc.design, #16)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from conftest import negative_material, positive_material

from os_optics_lc import Cell, DriveMap, Thermal, at_temperature, lookup_table, reflect, relaxation_time_s
from os_optics_lc.design import (PARAMETERS, Targets, Tolerances, _perturbed, candidate_cells, evaluate_cell,
                                 search_cells, tolerance_analysis)

WAVELENGTH = 633.0


def _ecb(gap_um: float = 3.0, **changes) -> Cell:
    return Cell(positive_material(**changes.pop("material", {})), gap_um=gap_um, mode="ECB",
                pretilt_deg=changes.pop("pretilt_deg", 2.0), **changes)


def _va(gap_um: float = 3.0, **changes) -> Cell:
    return Cell(negative_material(**changes.pop("material", {})), gap_um=gap_um, mode="VA",
                pretilt_deg=changes.pop("pretilt_deg", 88.0), **changes)


def _jones_stroke(cell: Cell, v_max: float, wavelength: float = WAVELENGTH) -> float:
    return abs(lookup_table(cell, DriveMap.table([0.0, v_max]), wavelength).stroke_rad)


def test_the_search_finds_the_gap_of_exactly_the_target_stroke():
    # Jones at normal incidence: the reduced director does not depend on the gap and the round trip is 2 k0 int n_eff,
    # so the stroke at v_max is exactly proportional to the gap and the gap of a 2 pi stroke is d0 2 pi / stroke(d0).
    v_max, d0 = 5.0, 3.0
    exact = d0 * 2 * math.pi / _jones_stroke(_ecb(d0), v_max)
    result = search_cells([_ecb()], Targets((WAVELENGTH,), v_max=v_max), gaps_um=[1.0, 1.5, 2.0, 2.5],
                          voltage_steps=9, gap_tol_um=1e-7)
    (window,) = result.windows
    assert window.low_edge == "refined" and window.high_edge == "range"
    assert window.low.feasible and abs(window.low.gap_um - exact) <= 1e-7
    assert window.low.stroke_rad[0] == pytest.approx(2 * math.pi, abs=1e-6)
    assert window.low.drive_v == pytest.approx(v_max, abs=1e-5)  # the stroke is reached at the budget's end
    assert window.high.gap_um == 2.5
    # the drive falls as the gap grows, so the lowest drive is the thickest feasible gap
    assert result.best is window.high
    drives = [p.drive_v for p in result.feasible]
    assert drives == sorted(drives)
    assert "optimizes nothing beyond feasibility" in result.statement


def test_the_gap_tends_to_half_a_wave_of_full_birefringence_as_the_voltage_grows():
    # A fully switched cell (n_eff from n_e to n_o, zero pretilt) gives 2 pi at d delta_n = lambda / 2. The anchored
    # boundary layers (of width ~ d V_th / (pi V)) keep part of the gap unswitched, so the gap of the search lies
    # above that limit by an amount that falls as 1 / V.
    material = positive_material()
    limit = WAVELENGTH * 1e-3 / (2 * material.birefringence(WAVELENGTH))
    excess = []
    for v_max in (20.0, 40.0):
        result = search_cells([_ecb(pretilt_deg=0.0)], Targets((WAVELENGTH,), v_max=v_max), gaps_um=[1.4, 2.0],
                              voltage_steps=3, n_z=512, gap_tol_um=1e-7)
        excess.append(result.windows[0].low.gap_um / limit - 1)
    assert 0 < excess[1] < excess[0] < 0.06
    assert 1.8 < excess[0] / excess[1] < 2.2


def test_a_va_search_reports_the_feasible_gap_and_voltage_windows():
    targets = Targets((532.0, WAVELENGTH), v_max=6.0)
    cells = candidate_cells([negative_material()], [86.0, 88.0, 30.0])  # 30 deg is no VA pretilt: skipped
    assert [c.pretilt_deg for c in cells] == [86.0, 88.0] and {c.mode for c in cells} == {"VA"}
    result = search_cells(cells, targets, gaps_um=[2.0, 2.5, 3.0, 3.5, 4.0], voltage_steps=17, gap_tol_um=1e-5)
    assert result.found and len(result.windows) == 2
    for window in result.windows:
        assert window.low_edge == "refined"
        low, high = window.low, window.high
        # at the refined edge the longer wavelength's stroke is the one just reached, at the end of the budget
        assert low.margins["stroke@633nm"] == pytest.approx(0.0, abs=1e-4)
        assert low.margins["stroke@532nm"] > 0.1
        assert low.drive_v == pytest.approx(6.0, abs=1e-2) and high.drive_v < low.drive_v
        assert all(p.drive_v <= 6.0 for p in result.evaluated[window.candidate] if p.feasible)
        drive = high.drive(16)
        assert drive.voltages_v[0] == 0.0 and drive.voltages_v[-1] == high.drive_v
    # the stroke at the stroke voltage, solved again directly, is the target
    best = result.best
    for w, v in zip(best.wavelengths_nm, best.stroke_voltage_v):
        change = abs(reflect(best.cell, w, voltage_v=v).retardance_rad - reflect(best.cell, w, voltage_v=0.0)
                     .retardance_rad)
        assert change == pytest.approx(2 * math.pi, abs=1e-8)
    assert result.evidence["windows"][0]["edges"] == ["refined", "range"]


def test_an_infeasible_target_says_no_feasible_cell_instead_of_the_closest_one():
    # below the Freedericksz threshold nothing reorients: no gap of the range reaches the stroke
    targets = Targets((WAVELENGTH,), v_max=0.5 * _va().threshold_v)
    result = search_cells([_va()], targets, gaps_um=[2.0, 3.0, 4.0], voltage_steps=5)
    assert not result.found and result.best is None and result.windows == ()
    assert "No feasible cell in the declared range" in result.statement
    assert all(not p.feasible and math.isnan(p.drive_v) for p in result.evaluated[0])


def test_a_relaxation_time_limit_closes_the_window_at_its_analytic_gap():
    # tau = gamma_1 d^2 / (K pi^2) caps the gap at d = pi sqrt(tau_max K / gamma_1)
    cell = _ecb(material={"gamma1_pa_s": 0.1})
    tau_max = 0.01
    d_max = math.pi * math.sqrt(tau_max * cell.material.k11_pn * 1e-12 / 0.1) * 1e6
    result = search_cells([cell], Targets((WAVELENGTH,), v_max=5.0, max_relaxation_time_s=tau_max),
                          gaps_um=[2.5, 3.0, 3.5, 4.0], voltage_steps=9, gap_tol_um=1e-6, rank="relaxation_time_s")
    (window,) = result.windows
    assert window.high_edge == "refined" and window.high.feasible
    assert abs(window.high.gap_um - d_max) <= 1e-6
    assert window.high.relaxation_time_s == pytest.approx(relaxation_time_s(window.high.cell))
    assert result.best.gap_um == window.low.gap_um  # the fastest feasible design is the thinnest


def test_the_stroke_voltage_is_solved_between_the_grid_voltages():
    coarse = evaluate_cell(_ecb(), Targets((WAVELENGTH,), v_max=5.0), voltage_steps=3)
    fine = evaluate_cell(_ecb(), Targets((WAVELENGTH,), v_max=5.0), voltage_steps=65)
    assert coarse.stroke_voltage_v[0] == pytest.approx(fine.stroke_voltage_v[0], abs=1e-8)
    assert 1.0 < coarse.drive_v < 3.0 and coarse.feasible
    assert coarse.conversion[0] == pytest.approx(0.0, abs=1e-15)  # normal incidence along the axis: no leakage


def _evaluate_at(cell: Cell, deviation: dict, targets: Targets, thermal=None, temperature_c=0.0) -> dict:
    """An independent perturbation of a cell (not the module's), evaluated."""

    material = cell.material
    if "ne_a" in deviation:
        material = dataclasses.replace(material, n_e=dataclasses.replace(material.n_e, a=material.n_e.a
                                                                         + deviation["ne_a"]))
    out = dataclasses.replace(cell, material=material, gap_um=cell.gap_um + deviation.get("gap_um", 0.0),
                              pretilt_deg=cell.pretilt_deg + deviation.get("pretilt_deg", 0.0))
    if thermal is not None:
        out = at_temperature(out, thermal, temperature_c + deviation.get("temperature_c", 0.0))
    return evaluate_cell(out, targets, voltage_steps=17).metrics()


def test_linear_sensitivities_match_finite_differences():
    cell = _va(material={"gamma1_pa_s": 0.1})
    thermal = Thermal(25.0, dn_o_dt=-1e-4, dn_e_dt=-6e-4, dk33_rel_dt=-0.01, gap_expansion_dt=2e-5)
    targets = Targets((532.0, WAVELENGTH), v_max=6.0)
    tolerances = Tolerances(gap_um=0.05, pretilt_deg=0.5, ne_a=0.002, temperature_c=1.0)
    result = tolerance_analysis(cell, targets, tolerances, samples=0, thermal=thermal, temperature_c=27.0,
                                voltage_steps=17)
    assert result.parameters == ("gap_um", "pretilt_deg", "ne_a", "temperature_c")
    for parameter in result.parameters:
        h = 2 * result.steps[parameter]
        up = _evaluate_at(cell, {parameter: h}, targets, thermal, 27.0)
        down = _evaluate_at(cell, {parameter: -h}, targets, thermal, 27.0)
        for metric in ("stroke_rad@532nm", "stroke_rad@633nm", "stroke_voltage_v@633nm", "relaxation_time_s"):
            expected = (up[metric] - down[metric]) / (2 * h)
            assert result.sensitivity(metric, parameter) == pytest.approx(expected, rel=2e-3, abs=1e-9), \
                (metric, parameter)
    # exact limits: the Jones stroke is proportional to the gap (at 27 C the gap has expanded), tau to its square
    nominal = result.nominal
    gap = nominal.cell.gap_um
    expansion = 1 + thermal.gap_expansion_dt * 2.0
    assert gap == pytest.approx(3.0 * expansion)
    assert result.sensitivity("stroke_rad@633nm", "gap_um") == pytest.approx(
        nominal.stroke_rad[1] / gap * expansion, rel=1e-6)
    assert result.sensitivity("relaxation_time_s", "gap_um") == pytest.approx(
        2 * nominal.relaxation_time_s / gap * expansion, rel=1e-6)
    assert result.dominant("stroke_rad@633nm")[0] in result.parameters
    assert "is dominated by" in result.statement


def test_alignment_leakage_is_quadratic_and_exact_for_a_jones_retarder():
    # A retarder of retardance G turned by d from the incident polarization converts sin^2(2 d) sin^2(G / 2) of the
    # power: its slope at d = 0 is 0 and its curvature 8 sin^2(G / 2) per rad^2.
    cell = _ecb()
    targets = Targets((WAVELENGTH,), v_max=5.0)
    result = tolerance_analysis(cell, targets, Tolerances(alignment_azimuth_deg=1.0), samples=24, seed=3,
                                voltage_steps=17)
    peak = float(np.max(np.sin(result.nominal.tables[0].retardance_rad / 2) ** 2))
    metric = "conversion@633nm"
    assert result.sensitivity(metric, "alignment_azimuth_deg") == pytest.approx(0.0, abs=1e-9)
    curvature = result.curvatures[result.metrics.index(metric), 0]
    assert curvature == pytest.approx(8 * peak * math.radians(1) ** 2, rel=1e-5)
    assert result.dominant(metric) == ("alignment_azimuth_deg", 1.0)
    turned = np.radians(result.deviations[:, 0])
    np.testing.assert_allclose(result.values[:, result.metrics.index(metric)], np.sin(2 * turned) ** 2 * peak,
                               rtol=1e-9, atol=1e-15)
    # the predicted spread of a quadratic response (sigma^2 c / sqrt(2) for a normal error) is that of the samples
    assert result.predicted_std[result.metrics.index(metric)] == pytest.approx(
        8 * peak * math.radians(1) ** 2 / math.sqrt(2), rel=1e-4)
    # the stroke does not depend on the turn (the cell's own axes turn with it)
    np.testing.assert_allclose(result.values[:, result.metrics.index("stroke_rad@633nm")], result.nominal.stroke_rad[0],
                               rtol=1e-12)


def _yield_problem(samples: int, seed: int = 11):
    # Gap only, Jones: the stroke at v_max is exactly proportional to the gap, so a cell passes exactly when its gap
    # is at least d* = d0 * target / stroke(d0): the yield is Phi((d0 - d*) / sigma).
    d0, sigma, v_max = 3.0, 0.1, 5.0
    d_star = d0 - 0.4 * sigma
    target = _jones_stroke(_ecb(d0), v_max) * d_star / d0
    result = tolerance_analysis(_ecb(d0), Targets((WAVELENGTH,), v_max=v_max, stroke_rad=target),
                                Tolerances(gap_um=sigma), samples=samples, seed=seed, voltage_steps=5)
    return result, d_star, 0.5 * (1 + math.erf(0.4 / math.sqrt(2)))


def test_the_monte_carlo_yield_converges_and_is_reproducible_with_its_seed():
    result, d_star, exact = _yield_problem(240)
    gaps = 3.0 + result.deviations[:, 0]
    clear = np.abs(gaps - d_star) > 1e-9
    np.testing.assert_array_equal(result.passed[clear], (gaps >= d_star)[clear])
    for n in (30, 60, 120, 240):
        assert abs(result.yield_at(n) - exact) <= 4 * math.sqrt(exact * (1 - exact) / n)
    assert result.yield_fraction == result.yield_at(240)
    assert result.standard_error == pytest.approx(math.sqrt(result.yield_fraction * (1 - result.yield_fraction) / 240))
    low, high = result.wilson_interval()
    assert low < exact < high
    assert result.evidence["seed"] == 11 and result.evidence["samples"] == 240
    # the same seed reproduces every number; the first samples of a longer run are those of a shorter one
    again, _, _ = _yield_problem(240)
    np.testing.assert_array_equal(again.values, result.values)
    np.testing.assert_array_equal(again.passed, result.passed)
    assert again.statement == result.statement
    short, _, _ = _yield_problem(30)
    np.testing.assert_array_equal(short.deviations, result.deviations[:30])
    np.testing.assert_array_equal(short.values, result.values[:30])
    other, _, _ = _yield_problem(30, seed=12)
    assert not np.array_equal(other.deviations, short.deviations)


def test_a_pretilt_across_the_substrate_is_the_mirrored_tilt():
    cell = _ecb(pretilt_deg=0.5)
    folded = _perturbed(cell, {"pretilt_deg": -1.0}, None, 0.0)
    assert folded.pretilt_deg == 0.5 and folded.alignment_azimuth_deg == 180.0
    drive = DriveMap.linear(5, 0.0, 4.0)
    np.testing.assert_allclose(lookup_table(folded, drive, WAVELENGTH).jones,
                               lookup_table(cell, drive, WAVELENGTH).jones, atol=1e-12)
    va = _perturbed(_va(pretilt_deg=89.5), {"pretilt_deg": 1.0}, None, 0.0)
    assert va.pretilt_deg == 89.5 and va.alignment_azimuth_deg == 180.0


def test_cells_the_model_refuses_are_invalid_samples_that_fail():
    thermal = Thermal(25.0, dn_e_dt=-3e-4)  # valid 15 .. 35 C
    result = tolerance_analysis(_ecb(), Targets((WAVELENGTH,), v_max=5.0), Tolerances(temperature_c=20.0,
                                distribution="uniform"), samples=12, seed=0, thermal=thermal, voltage_steps=5)
    outside = np.abs(result.deviations[:, 0]) > 10.0
    assert outside.any() and not outside.all()
    np.testing.assert_array_equal(result.invalid, outside)
    assert not result.passed[outside].any() and np.all(np.isnan(result.values[outside]))
    assert result.evidence["invalid"] == int(outside.sum())
    assert "the model refuses" in result.statement


def test_the_phase_error_is_the_uncalibrated_table_error_against_the_nominal_cell():
    targets = Targets((WAVELENGTH,), v_max=5.0, max_phase_error_rad=0.2)
    result = tolerance_analysis(_ecb(), targets, Tolerances(gap_um=0.05), samples=8, seed=1, voltage_steps=9)
    nominal = result.nominal
    used = nominal.tables[0].voltages_v <= nominal.drive_v
    reference = nominal.tables[0].retardance_rad - nominal.tables[0].retardance_rad[0]
    metric = result.metrics.index("phase_error_rad@633nm")
    for i in range(result.samples):
        sample = evaluate_cell(_ecb(3.0 + result.deviations[i, 0]), targets, voltage_steps=9).tables[0]
        own = sample.retardance_rad - sample.retardance_rad[0]
        assert result.values[i, metric] == pytest.approx(float(np.max(np.abs(own - reference)[used])), abs=1e-12)
        assert result.target_passed["max_phase_error_rad"][i] == (result.values[i, metric] <= 0.2)
    # its rate per micrometre: the phase is proportional to the gap, so the largest change over the used levels / d
    rate = result.sensitivity("phase_error_rad@633nm", "gap_um")
    assert rate == pytest.approx(float(np.max(np.abs(reference[used]))) / 3.0, rel=1e-6)


def test_declarations_are_validated():
    with pytest.raises(ValueError, match="voltage budget"):
        Targets((WAVELENGTH,), v_max=1.0, v_min=2.0)
    with pytest.raises(ValueError, match="one per wavelength"):
        Targets((532.0, WAVELENGTH), v_max=5.0, stroke_rad=(6.0, 6.0, 6.0))
    with pytest.raises(ValueError, match="positive"):
        Targets((WAVELENGTH,), v_max=5.0, max_conversion=0.0)
    assert Targets((532.0, WAVELENGTH), v_max=5.0, stroke_rad=(7.0, 6.0)).strokes_rad == (7.0, 6.0)
    with pytest.raises(ValueError, match="at least one nonzero"):
        tolerance_analysis(_ecb(), Targets((WAVELENGTH,), v_max=5.0), Tolerances())
    with pytest.raises(ValueError, match="Thermal"):
        tolerance_analysis(_ecb(), Targets((WAVELENGTH,), v_max=5.0), Tolerances(temperature_c=1.0))
    with pytest.raises(ValueError, match="rank"):
        search_cells([_ecb()], Targets((WAVELENGTH,), v_max=5.0), gaps_um=[3.0], rank="cost")
    with pytest.raises(ValueError, match="no declared pretilt"):
        candidate_cells([positive_material()], [60.0])
    assert PARAMETERS == ("gap_um", "pretilt_deg", "alignment_azimuth_deg", "ne_a", "temperature_c")


# ------------------------------------------------------------------------------------------------ follow-ups of #75


def test_a_sample_whose_evaluation_the_model_refuses_is_invalid_and_fails(monkeypatch):
    # #77: a ValueError from a Monte Carlo sample's evaluation counts that sample as invalid instead of aborting.
    from os_optics_lc import design

    real, calls = design._evaluate, []

    def refuse_one(cell, targets, settings, **kw):
        calls.append(1)
        if len(calls) == 6:  # nominal, reference, two sensitivities, then the second sample
            raise ValueError("refused for the test")
        return real(cell, targets, settings, **kw)

    monkeypatch.setattr(design, "_evaluate", refuse_one)
    result = tolerance_analysis(_ecb(), Targets((WAVELENGTH,), v_max=5.0), Tolerances(gap_um=0.02), samples=4,
                                seed=1, voltage_steps=5)
    np.testing.assert_array_equal(result.invalid, [False, True, False, False])
    assert not result.passed[1] and np.all(np.isnan(result.values[1])) and result.passed[[0, 2, 3]].all()
    assert result.evidence["invalid"] == 1 and "refused for the test" in result.statement
    assert len(calls) == 2 + 2 * 1 + 4  # 2 + 2 P + samples evaluations: each sensitivity side evaluated once


def test_limits_over_the_operating_range():
    # #77: with limits_over="drive" the leakage and the other limits are taken over [v_min, drive_v] (the cell's own
    # table there), not the whole budget; a small stroke reached early leaks less over its operating range.
    from os_optics_lc import Incident, phase_only_fidelity

    cell = _ecb()
    a = math.radians(5.0)
    incident = Incident((math.cos(a), math.sin(a)))  # 5 deg off the modulated axis: leakage
    budget = Targets((WAVELENGTH,), v_max=5.0, stroke_rad=1.0, max_conversion=0.02)
    drive = dataclasses.replace(budget, limits_over="drive")
    whole = evaluate_cell(cell, budget, incident=incident, voltage_steps=9)
    operating = evaluate_cell(cell, drive, incident=incident, voltage_steps=9)
    assert whole.sampling["limits_over"] == "budget" and operating.sampling["limits_over"] == "drive"
    assert operating.drive_v == whole.drive_v < 5.0
    np.testing.assert_array_equal(operating.stroke_rad, whole.stroke_rad)
    voltages = np.linspace(0.0, 5.0, 9)
    table = lookup_table(cell, DriveMap.table(np.append(voltages[voltages < whole.drive_v], whole.drive_v)),
                         WAVELENGTH, incident=incident)
    expected = float(np.max(phase_only_fidelity(cell, table).conversion))
    assert operating.conversion[0] == pytest.approx(expected, abs=1e-12)
    assert operating.conversion[0] < 0.02 < whole.conversion[0]
    assert operating.feasible and not whole.feasible
    assert operating.margins["max_conversion"] == pytest.approx((0.02 - expected) / 0.02, abs=1e-10)
    # a cell that does not reach the stroke keeps the budget's values
    short = dataclasses.replace(drive, stroke_rad=100.0)
    np.testing.assert_array_equal(evaluate_cell(cell, short, incident=incident, voltage_steps=9).conversion,
                                  evaluate_cell(cell, dataclasses.replace(short, limits_over="budget"),
                                                incident=incident, voltage_steps=9).conversion)
    with pytest.raises(ValueError, match="limits_over"):
        Targets((WAVELENGTH,), v_max=5.0, limits_over="levels")
