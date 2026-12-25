"""Multi-wavelength stroke fit on synthetic numbers."""

import dataclasses
import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from os_optics_lc import (Cauchy, Cell, DriveMap, Layer, PhaseBranchWarning, fit_stroke, lookup_table, reflect,
                          solve_director)

from conftest import positive_material

WAVELENGTHS = (450.0, 532.0, 808.0)


def _strokes_at(cell, drive, wavelengths):
    return [(w, abs(lookup_table(cell, drive, w, levels=[0, drive.levels - 1]).stroke_rad)) for w in wavelengths]


def _strokes(cell, drive):
    return _strokes_at(cell, drive, WAVELENGTHS)


@pytest.fixture
def full_drive():
    return DriveMap.linear(256, 0.0, 5.0)


def test_dispersion_fit_recovers_the_synthetic_birefringence(ecb_cell, full_drive):
    data = _strokes(ecb_cell, full_drive)
    start = dataclasses.replace(ecb_cell, material=dataclasses.replace(ecb_cell.material, n_e=Cauchy(1.64, 0.008)))
    fit = fit_stroke(start, full_drive, data, fit=("ne_a", "ne_b_um2"))
    assert fit.success
    assert fit.parameters["ne_a"] == pytest.approx(1.68, abs=1e-8)
    assert fit.parameters["ne_b_um2"] == pytest.approx(0.015, abs=1e-8)
    assert fit.rms_rad < 1e-10
    assert len(fit.constrained) == 2 and not fit.unconstrained and fit.degrees_of_freedom == 1
    assert fit.cell.material.n_e == Cauchy(fit.parameters["ne_a"], fit.parameters["ne_b_um2"])
    assert "d * delta_n" in fit.statement


@pytest.mark.parametrize("start_gap", [2.0, 4.5])
def test_gap_fit_recovers_the_synthetic_gap(va_cell, full_drive, start_gap):
    data = _strokes(va_cell, full_drive)
    fit = fit_stroke(dataclasses.replace(va_cell, gap_um=start_gap), full_drive, data, fit=("gap_um",))
    assert fit.parameters["gap_um"] == pytest.approx(3.0, abs=1e-9)
    assert fit.degrees_of_freedom == 2


def test_gap_and_birefringence_together_are_reported_unconstrained(ecb_cell, full_drive):
    data = _strokes(ecb_cell, full_drive)
    fit = fit_stroke(ecb_cell, full_drive, data, fit=("gap_um", "ne_a", "ne_b_um2"))
    # The strokes fix d * delta_n(lambda): one combination of (gap, a, b) is left free.
    assert len(fit.unconstrained) == 1 and "gap_um" in fit.unconstrained[0]
    assert fit.uncertainties[-1] > 100
    assert "Not constrained" in fit.statement and "second-order" in fit.statement


def test_fit_arguments(ecb_cell, full_drive):
    with pytest.raises(ValueError, match="parameters"):
        fit_stroke(ecb_cell, full_drive, [(532.0, 10.0)], fit=("k11",))
    with pytest.raises(ValueError, match="pairs"):
        fit_stroke(ecb_cell, full_drive, [(532.0, -1.0)])


def test_a_step_that_closes_the_birefringence_is_rejected_not_fatal(ecb_cell):
    # Near-zero strokes the declared dispersion cannot meet at both wavelengths: the best n_e Cauchy a closes the
    # birefringence at 650 nm, and the solver's trial steps cross n_e = n_o. They used to abort the fit with
    # Material.indices' ValueError; they are rejected and the fit ends at the limit.
    drive = DriveMap.linear(2, 0.0, 5.0)
    fit = fit_stroke(ecb_cell, drive, [(450.0, 0.02), (650.0, 0.01)], fit=("ne_a",))
    assert fit.success
    birefringence = [fit.cell.material.birefringence(w) for w in (450.0, 650.0)]
    assert 0 < birefringence[1] < 1e-9  # at the limit, still a valid cell
    assert "trial step(s) that closed the birefringence" in fit.statement
    # the constrained optimum: a larger n_e Cauchy a (the admissible side) raises both strokes and fits worse
    for shift in (1e-6, 1e-4):
        worse = dataclasses.replace(ecb_cell, material=dataclasses.replace(
            ecb_cell.material, n_e=Cauchy(fit.parameters["ne_a"] + shift, ecb_cell.material.n_e.b_um2)))
        residuals = [s - d for (_, s), d in zip(_strokes_at(worse, drive, (450.0, 650.0)), (0.02, 0.01))]
        assert math.sqrt(sum(r * r for r in residuals) / 2) > fit.rms_rad
    # a fit that never meets the limit says nothing about it
    clean = fit_stroke(ecb_cell, drive, _strokes(ecb_cell, drive), fit=("ne_a",))
    assert "closed the birefringence" not in clean.statement


def test_a_starting_cell_refused_at_a_data_wavelength_is_refused_up_front(ecb_cell):
    closed = dataclasses.replace(ecb_cell, material=dataclasses.replace(ecb_cell.material, n_e=Cauchy(1.50, 0.005)))
    with pytest.raises(ValueError, match="does not exceed n_o"):
        fit_stroke(closed, DriveMap.linear(2, 0.0, 5.0), [(532.0, 1.0)], fit=("ne_a",))


# Strokes near zero at the short wavelength: the best fit closes the birefringence at 450 nm with a negative fitted
# n_e Cauchy b (or c), where the finite-difference step along sign(x) points across n_e = n_o.
LIMIT_DATA = {
    "visible": [(450.0, 0.01), (532.0, 0.5), (650.0, 1.0)],
    "near infrared": [(450.0, 0.05), (532.0, 1.0), (808.0, 2.0)],
}


def _with_ne(cell, a, b, c=None):
    c = cell.material.n_e.c_um4 if c is None else c
    return dataclasses.replace(cell, material=dataclasses.replace(cell.material, n_e=Cauchy(a, b, c)))


def _rms(cell, drive, data):
    model = _strokes_at(cell, drive, [w for w, _ in data])
    return math.sqrt(sum((m - s) ** 2 for (_, m), (_, s) in zip(model, data)) / len(data))


def _one_sided_svd(cell, drive, data, names, stroke_uncertainty=0.02):
    # The scaled Jacobian by forward differences towards more birefringence (+a, +b, +c all raise n_e), independent
    # of fit_stroke's: its singular values and one-sigma uncertainties.
    scales = {"ne_a": 0.01, "ne_b_um2": 0.001, "ne_c_um4": 0.0001}
    base = [m for _, m in _strokes_at(cell, drive, [w for w, _ in data])]
    columns = []
    for name in names:
        n_e = cell.material.n_e
        values = {"ne_a": n_e.a, "ne_b_um2": n_e.b_um2, "ne_c_um4": n_e.c_um4}
        h = 1e-6 * scales[name]
        values[name] += h
        moved = _with_ne(cell, values["ne_a"], values["ne_b_um2"], values["ne_c_um4"])
        columns.append([(m - b) / h * scales[name] for (_, m), b in zip(_strokes_at(moved, drive, [w for w, _ in data]),
                                                                          base)])
    sing = np.linalg.svd(np.array(columns).T, compute_uv=False)
    return sing, stroke_uncertainty / sing


def _limit_optimum(cell, drive, data):
    # The constrained optimum of the (a, b) fit, independently: on n_e(450 nm) = n_o(450 nm) a follows from b, and the
    # rms is minimized over b alone.
    u = (450.0 * 1e-3) ** -2
    n_o, c = cell.material.n_o.index(450.0), cell.material.n_e.c_um4

    def on_limit(b):
        return _with_ne(cell, n_o + 1e-12 - b * u - c * u * u, b)

    best = minimize_scalar(lambda b: _rms(on_limit(b), drive, data), bounds=(-0.02, 0.0049), method="bounded",
                           options={"xatol": 1e-12})
    return on_limit(best.x), best.fun


@pytest.mark.parametrize("data", LIMIT_DATA.values(), ids=LIMIT_DATA.keys())
def test_a_fit_on_the_limit_reaches_the_constrained_optimum_with_one_sided_uncertainties(ecb_cell, data):
    drive = DriveMap.linear(2, 0.0, 5.0)
    fit = fit_stroke(ecb_cell, drive, data)
    assert fit.success
    assert fit.parameters["ne_b_um2"] < 0
    birefringence = fit.cell.material.birefringence(450.0)
    assert 0 < birefringence < 1e-9  # on the limit, still a valid cell
    # the true constrained optimum (it used to stop short: rms 0.08066 against 0.08053 for the visible data)
    optimum, optimum_rms = _limit_optimum(ecb_cell, drive, data)
    assert fit.rms_rad == pytest.approx(optimum_rms, abs=1e-9)
    assert fit.parameters["ne_b_um2"] == pytest.approx(optimum.material.n_e.b_um2, abs=1e-6)
    assert fit.parameters["ne_a"] == pytest.approx(optimum.material.n_e.a, abs=1e-6)
    # the Jacobian never differences into the rejected-step residual (it gave singular values near 1e11)
    sing, uncertainties = _one_sided_svd(fit.cell, drive, data, ("ne_a", "ne_b_um2"))
    np.testing.assert_allclose(fit.singular_values, sing, rtol=1e-4)
    np.testing.assert_allclose(fit.uncertainties, uncertainties, rtol=1e-4)
    assert len(fit.constrained) == 2 and fit.degrees_of_freedom == 1
    assert "trial step(s) that closed the birefringence" in fit.statement
    assert "within its linearized one-sigma uncertainty of the limit n_e = n_o at 450 nm" in fit.statement
    assert "one-sided" in fit.statement


@pytest.mark.parametrize(("name", "start", "limit"), [
    ("ne_b_um2", 0.015, 0.005 - 0.18 * 0.45**2),  # n_e(450) = n_o(450): 0.18 + (b - 0.005) / 0.45^2 = 0
    ("ne_b_um2", -0.002, 0.005 - 0.18 * 0.45**2),
    ("ne_c_um4", 0.0, -(0.18 + 0.01 / 0.45**2) * 0.45**4),  # 0.18 + 0.01 / 0.45^2 + c / 0.45^4 = 0
    ("ne_c_um4", -0.001, -(0.18 + 0.01 / 0.45**2) * 0.45**4),
])
def test_a_single_coefficient_fit_on_the_limit(ecb_cell, name, start, limit):
    drive = DriveMap.linear(2, 0.0, 5.0)
    data = LIMIT_DATA["visible"]
    n_e = ecb_cell.material.n_e
    values = {"ne_a": n_e.a, "ne_b_um2": n_e.b_um2, "ne_c_um4": n_e.c_um4, name: start}
    fit = fit_stroke(_with_ne(ecb_cell, values["ne_a"], values["ne_b_um2"], values["ne_c_um4"]), drive, data,
                     fit=(name,))
    assert fit.success
    assert fit.parameters[name] == pytest.approx(limit, abs=1e-9)
    assert 0 < fit.cell.material.birefringence(450.0) < 1e-9
    sing, uncertainties = _one_sided_svd(fit.cell, drive, data, (name,))
    np.testing.assert_allclose(fit.singular_values, sing, rtol=1e-4)
    np.testing.assert_allclose(fit.uncertainties, uncertainties, rtol=1e-4)
    assert "one-sided" in fit.statement
    # a step to the admissible side fits worse: the limit is the constrained optimum
    for shift in (1e-7, 1e-5):
        values[name] = fit.parameters[name] + shift
        assert _rms(_with_ne(ecb_cell, values["ne_a"], values["ne_b_um2"], values["ne_c_um4"]), drive, data) > \
            fit.rms_rad


def test_a_fit_away_from_the_limit_says_nothing_of_one_sided_uncertainties(ecb_cell, full_drive):
    fit = fit_stroke(ecb_cell, full_drive, _strokes(ecb_cell, full_drive))
    assert "one-sided" not in fit.statement and "closed the birefringence" not in fit.statement


@pytest.mark.parametrize(("start", "data", "fit"), [
    ((1.64, 0.008, 0.0), [(450.0, 1.3), (532.0, 1.0), (808.0, 0.55)], ("ne_a", "ne_b_um2")),
    ((1.70, -0.004, 0.0), [(450.0, 1.0), (532.0, 0.8), (650.0, 0.6)], ("ne_a", "ne_b_um2")),
    ((1.68, 0.015, -0.0004), [(450.0, 1.2), (532.0, 0.9), (650.0, 0.7), (808.0, 0.5)],
     ("ne_a", "ne_b_um2", "ne_c_um4")),
    ((1.68, 0.015, 0.0), [(532.0, 0.05)], ("gap_um",)),
])
def test_away_from_the_limit_the_jacobian_is_scipys_own(ecb_cell, monkeypatch, start, data, fit):
    # Where scipy's forward-difference step is admissible, fit_stroke's Jacobian is scipy's "2-point" one bit for bit
    # (#58: checked on the locked scipy 1.17.1, Python 3.11, and 1.18.1): the same solve with jac="2-point" ends at
    # the same point after the same evaluations. Positive and negative coefficients (the step goes along sign(x)),
    # and a gap fit that moves far towards its bound.
    from os_optics_lc import fit as module

    drive = DriveMap.linear(2, 0.0, 5.0)
    cell = dataclasses.replace(ecb_cell, material=dataclasses.replace(ecb_cell.material, n_e=Cauchy(*start)))
    if fit == ("gap_um",):
        cell = dataclasses.replace(cell, gap_um=0.5)
    own = fit_stroke(cell, drive, data, fit=fit)
    real = module.least_squares
    monkeypatch.setattr(module, "least_squares", lambda fun, x0, jac, **kw: real(fun, x0, jac="2-point", **kw))
    theirs = fit_stroke(cell, drive, data, fit=fit)
    assert "closed the birefringence" not in own.statement
    assert own.parameters == theirs.parameters and own.rms_rad == theirs.rms_rad
    assert own.evaluations == theirs.evaluations
    assert np.array_equal(own.singular_values, theirs.singular_values)


@pytest.mark.parametrize(("x", "lower", "upper"), [
    ((45.0 - 1e-7, 0.5), (0.0, -np.inf), (math.nextafter(45.0, 0.0), np.inf)),  # an ECB pretilt at its upper bound
    ((-0.5, 2.0), (-0.5 - 1e-9, -np.inf), (np.inf, np.inf)),  # a negative coefficient at its lower bound
    ((-0.5, 45.0 - 1e-7), (-0.5 - 1e-9, 0.0), (np.inf, math.nextafter(45.0, 0.0))),  # both at once
])
def test_at_a_bound_the_jacobians_flipped_step_is_scipys(x, lower, upper):
    # #74: no fit reaches a bound within one forward step, so the Jacobian's flip there was never compared with scipy's.
    # Where scipy's "2-point" step would cross a bound (and the box has room on the other side), both take it the other
    # way: fit_stroke's / fit_cell's Jacobian is scipy's, bit for bit.
    from scipy.optimize._numdiff import approx_derivative

    from os_optics_lc.fit import _FORWARD_STEP, _Solver

    def residuals(v):
        return np.array([math.sin(3 * v[0]) + v[1] ** 2, math.exp(0.01 * v[0] * v[1]), v[0] ** 3 - math.cos(v[1])])

    x, lower, upper = (np.array(v, dtype=float) for v in (x, lower, upper))
    step = _FORWARD_STEP * np.where(x >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(x))
    assert np.any((x + step < lower) | (x + step > upper))  # some coordinate's unflipped step crosses its bound
    solver = _Solver(residuals, 3, np.ones(2), lower, upper, lambda v: None, np.zeros((3, 2)), None)
    theirs = approx_derivative(residuals, x, method="2-point", bounds=(lower, upper))
    assert np.array_equal(solver.jacobian(x), theirs)


# #66: with method="berreman" each end level's own reflect() phase can be whole turns off behind a strong absorber
# (the modulated element follows its front reflection, "centre"): a stroke of 0.33 rad read as about 18.5. The fit now
# takes each stroke on the branch of a two-level lookup_table, which is continuous in voltage.
def _absorbed():
    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0,
                cover_layers=(Layer(1.52, 0.5, "glass"), Layer(1.9, 0.3, "absorber", extinction=0.3)),
                incident_index=1.0)


def test_a_berreman_stroke_behind_a_strong_absorber_is_on_the_tables_branch():
    cell, drive = _absorbed(), DriveMap.linear(2, 0.0, 5.0)
    tables = {w: lookup_table(cell, drive, w, method="berreman") for w in (532.0, 633.0, 780.0)}
    assert [t.sampling["phase_branch"]["modulated"] for t in tables.values()] == ["centre", "round_trip", "centre"]
    per_level = {w: reflect(cell, w, director=t.directors[1], method="berreman").phase_rad
                 - reflect(cell, w, director=t.directors[0], method="berreman").phase_rad for w, t in tables.items()}
    assert abs(per_level[532.0] - tables[532.0].stroke_rad) > 6  # reflect()'s per-level branches: whole turns off
    data = [(w, abs(t.stroke_rad)) for w, t in tables.items()]
    start = dataclasses.replace(cell, material=dataclasses.replace(cell.material, n_e=Cauchy(1.675, 0.015)))
    fit = fit_stroke(start, drive, data, fit=("ne_a",), method="berreman")
    assert fit.parameters["ne_a"] == pytest.approx(1.68, abs=1e-6) and fit.rms_rad < 1e-6
    assert "not resolved" not in fit.statement
    # the starting cell's own strokes are its tables' (the same end directors, so whole turns of reflect()'s phases)
    same = fit_stroke(cell, drive, data, fit=("ne_a",), method="berreman")
    np.testing.assert_allclose(same.model_rad, [d for _, d in data], rtol=0, atol=1e-9)


def test_a_berreman_fit_reuses_the_sampled_directors_bit_for_bit(monkeypatch):
    # #91: the Berreman stroke's branch sampling solves directors at voltages between the end levels; their reduced
    # profile depends on neither the gap nor the indices, which are all a fit changes, so one fit solves each (voltage,
    # seed) once. The fit is the one without the reuse bit for bit, with fewer solves.
    from os_optics_lc import device
    from os_optics_lc import fit as fit_module

    cell, drive = _absorbed(), DriveMap.linear(2, 0.0, 5.0)
    stroke = abs(lookup_table(cell, drive, 532.0, method="berreman", n_z=48).stroke_rad)
    start = dataclasses.replace(cell, gap_um=3.04)
    solves = []
    real = device.solve_director
    monkeypatch.setattr(device, "solve_director", lambda *a, **k: solves.append(1) or real(*a, **k))
    reused = fit_stroke(start, drive, [(532.0, stroke)], fit=("gap_um",), method="berreman", n_z=48)
    with_reuse = len(solves)
    branch_stroke = fit_module._branch_stroke
    monkeypatch.setattr(fit_module, "_branch_stroke", lambda c, w, first, last, n_z, tol, directors=None:
                        branch_stroke(c, w, first, last, n_z, tol, None))
    solves.clear()
    fresh = fit_stroke(start, drive, [(532.0, stroke)], fit=("gap_um",), method="berreman", n_z=48)
    assert len(solves) > 2 * with_reuse > 0
    assert reused.parameters == fresh.parameters and np.array_equal(reused.model_rad, fresh.model_rad)
    for name in ("rms_rad", "statement", "evaluations"):
        assert getattr(reused, name) == getattr(fresh, name)
    for name in ("residuals_rad", "singular_values", "uncertainties"):
        assert np.array_equal(getattr(reused, name), getattr(fresh, name))


def test_a_berreman_stroke_whose_branch_needs_no_turn_is_unchanged(ecb_cell):
    # No absorber: the table's branch is each level's own, so the modelled strokes are |reflect(hi) - reflect(lo)| bit
    # for bit, as before.
    drive = DriveMap.linear(2, 0.0, 5.0)
    data = [(w, 10.0) for w in (532.0, 633.0)]
    fit = fit_stroke(ecb_cell, drive, data, fit=("ne_a",), method="berreman", n_z=64)
    fitted = fit.cell
    lo = solve_director(ecb_cell, 0.0, n_z=64).with_gap(fitted.gap_um)
    hi = solve_director(ecb_cell, 5.0, n_z=64).with_gap(fitted.gap_um)
    expected = [abs(reflect(fitted, w, director=hi, method="berreman").phase_rad
                    - reflect(fitted, w, director=lo, method="berreman").phase_rad) for w, _ in data]
    assert list(fit.model_rad) == expected


def test_a_berreman_stroke_with_no_regime_keeps_reflects_branches_and_says_so():
    # The 25 nm silver front near critical coupling (test_layers.REGIME_DIPS): a table of its end levels has no regime
    # between them, so the ends keep reflect()'s per-level branches (as before), and the statement says so.
    from test_layers import REGIME_DIPS

    cell, drive = REGIME_DIPS["silver-25"][0], DriveMap.linear(2, 0.0, 5.0)
    with pytest.warns(PhaseBranchWarning):
        stroke = abs(lookup_table(cell, drive, 633.0, method="berreman").stroke_rad)
    fit = fit_stroke(cell, drive, [(633.0, stroke)], fit=("ne_a",), method="berreman")
    assert fit.model_rad[0] == pytest.approx(stroke, abs=1e-9)
    assert "phase branch was not resolved at 633 nm" in fit.statement
