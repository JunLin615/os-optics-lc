"""Multi-wavelength stroke fit on synthetic numbers."""

import dataclasses
import math

import pytest

from os_optics_lc import Cauchy, DriveMap, fit_stroke, lookup_table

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
