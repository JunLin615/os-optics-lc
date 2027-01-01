"""Derived answers of the 2D row solver (issue #10): a step's cross-talk kernel and smoothing length, and a periodic
pattern's diffraction efficiency against a target.

Checks: the edge reader recovers an exact error-function step; at large pitch against the cell gap the solved answers
converge to the local 1D ones (a step's width settles to a pitch-independent length while its plateaus reach the 1D
phases, and a blaze's efficiency deficit falls about as ``1 / pitch``); the orders of a lossless cell on an ideal
mirror at normal incidence sum to one (to the mean reflectance for a lossy mirror); the efficiencies equal a direct
FFT of the sub-pixel field and of its engine export. Small grids keep the runtime modest."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import erf

from os_optics_lc import (Cell, Director2D, DriveMap, pattern_efficiency, row_response, solve_director_row,
                          step_crosstalk, subpixel_field, voltage_step_crosstalk)
from os_optics_lc.crosstalk import GAUSSIAN_10_90, _edge, default_run_pixels, levels_for_phase
from os_optics_lc.engine import subpixel_samples

from conftest import negative_material, positive_material

WAVELENGTH = 633.0
#: The test grid: about 0.47 um between node columns (pitch / nodes_per_pixel), 16 intervals across the gap.
N_Z = 16


def _va(**changes) -> Cell:
    return Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, **changes)


def _ecb(**changes) -> Cell:
    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, **changes)


def _grid(nodes: int, **changes) -> Director2D:
    return Director2D(nodes_per_pixel=nodes, n_z=N_Z, **changes)


@pytest.fixture(scope="module")
def drive() -> DriveMap:
    return DriveMap.linear(32, 0.0, 6.0)


BLAZE = 2 * np.pi * np.arange(4) / 4


# ------------------------------------------------------------------------------------------------ 1. the edge reader


def test_an_error_function_step_is_read_back():
    # An ideal step smoothed by a Gaussian (sigma 0.8 um, centred 0.3 um off the boundary), sampled finely as a phase
    # rising by 2 rad: the fitted sigma and centre, the 10-90 % width (2.563 sigma), a unit-area kernel whose RMS width
    # is sigma, monotonic.
    s = np.linspace(-8.0, 8.0, 1601)
    share = 0.5 * (1 + erf((s - 0.3) / (math.sqrt(2) * 0.8)))
    share = (share - share[0]) / (share[-1] - share[0])
    edge = _edge(s, np.exp(2j * share), rising=True)
    assert edge.smoothing_um == pytest.approx(0.8, rel=1e-6) and edge.fit_centre_um == pytest.approx(0.3, abs=1e-6)
    assert edge.width_10_90_um == pytest.approx(GAUSSIAN_10_90 * 0.8, rel=1e-4)
    assert edge.centre_um == pytest.approx(0.3, abs=1e-4) and edge.fit_rms < 1e-6
    assert np.sum(edge.kernel_per_um * np.diff(s)) == pytest.approx(1.0, abs=1e-12)
    assert edge.kernel_rms_um == pytest.approx(0.8, rel=1e-3)
    assert edge.monotonic and edge.overshoot == 0.0


# ------------------------------------------------------------------------------------------------ 2. the local 1D limit


@pytest.mark.parametrize("cell, volts", [(_va(), (1.0, 5.0)), (_ecb(), (1.5, 3.5))], ids=["VA", "ECB"])
def test_a_steps_width_settles_and_its_plateaus_reach_the_local_1d_phases(cell, volts):
    # The same step on pitches of 3.75, 7.5 and 15 um (3 um cell gap, 0.2 um electrode gaps, the same 0.47 um column
    # spacing): the edge is a property of the step, so its width in micrometres settles (within 0.01 um) while the pitch
    # grows, and so its share of the pitch falls toward the ideal step of the local 1D model; the plateaus and the lone
    # pixel reach the local 1D phases. The transition is a few micrometres wide (issue #10's acceptance).
    results = [voltage_step_crosstalk(cell, *volts, WAVELENGTH, pitch_um=p, electrode_gap_um=0.2,
                                      director_2d=_grid(k)) for p, k in ((3.75, 8), (7.5, 16), (15.0, 32))]
    widths = np.array([[r.rising.width_10_90_um, r.falling.width_10_90_um] for r in results])
    assert np.all((widths > 0.5) & (widths < 4.0))
    assert np.max(np.abs(widths[2] - widths[1])) < 0.01
    sigmas = np.array([[r.rising.smoothing_um, r.falling.smoothing_um] for r in results])
    assert np.max(np.abs(sigmas[2] - sigmas[1])) < 0.01 and np.all(sigmas > 0.2) and np.all(sigmas < 1.5)
    share_of_pitch = np.max(widths, axis=1) / np.array([3.75, 7.5, 15.0])
    assert np.all(np.diff(share_of_pitch) < 0) and share_of_pitch[-1] < 0.2
    errors = [r.plateau_error_rad for r in results]
    assert errors[2] < errors[0] and errors[2] < 1e-4
    last = results[2]
    assert abs(last.step_rad - last.local_step_rad) < 1e-4
    assert abs(last.lone_pixel_share - 1) < 1e-3
    # the pretilt breaks the s -> -s symmetry: the rising and the falling edge differ
    assert abs(last.rising.width_10_90_um - last.falling.width_10_90_um) > 0.2
    assert last.smoothing_um == max(last.rising.smoothing_um, last.falling.smoothing_um)


@pytest.mark.parametrize("cell, nodes", [(_va(), 8), (_ecb(), 20)], ids=["VA", "ECB"])
def test_a_blazes_efficiency_converges_to_the_local_1d_answer_as_the_pitch_grows(cell, nodes, drive):
    # A P = 4 blaze (levels chosen for 0, pi/2, pi, 3 pi/2) on pitches of 6, 12 and 24 um at the same column spacing
    # (0.75 um for VA; 0.3 um for ECB, whose 0 -> 6 V reset turns the round trip by up to a whole turn between 0.75 um
    # columns, which pattern_efficiency refuses): the solved first order is below the local 1D one and the deficit falls
    # about as 1 / pitch (by 1.6 to 3.5 per doubling), as does the shortfall of the overlap with the target; the local 1D
    # answer does not depend on the pitch.
    deficits, shortfalls, local = [], [], []
    levels = None
    for pitch, k in ((6.0, nodes), (12.0, 2 * nodes), (24.0, 4 * nodes)):
        result = pattern_efficiency(cell, drive, WAVELENGTH, pitch_um=pitch, target_phase_rad=BLAZE, levels=levels,
                                    fill_factor=1.0, director_2d=_grid(k))
        levels = result.levels
        assert result.target_order == 1
        deficits.append(result.local_target_efficiency - result.target_efficiency)
        shortfalls.append(result.local_target_overlap - result.target_overlap)
        local.append(result.local_target_efficiency)
    deficits, shortfalls = np.array(deficits), np.array(shortfalls)
    assert np.all(deficits > 0) and np.all(shortfalls > 0)
    for values in (deficits, shortfalls):
        ratios = values[:-1] / values[1:]
        assert np.all((ratios > 1.6) & (ratios < 3.5))
    # Use gapless rows throughout (#92). The old ECB limit of 0.1 relied on resolving a gap only at larger pitches.
    assert deficits[-1] < (0.13 if cell.mode == "ECB" else 0.03)
    # the column-sampled ideal step (module docstring): a little below sinc^2(1/4) = 0.8106 for a quantized blaze
    assert np.max(np.abs(np.diff(local))) < 3e-3 and 0.78 < local[-1] < 0.8106


def test_columns_too_coarse_for_a_transition_are_refused(drive):
    # #88: the ECB blaze's 0 -> 6 V reset at 6 um pitch on 0.5 um columns (12 per pixel) turns the liquid crystal's
    # round trip by about 4.2 rad between two columns, while the sampled field's phase there moves by only about 2.7
    # rad (the rest of the turn is lost between the samples): the orders alias. Refused, as the step functions refuse
    # such columns; 0.3 um columns (the convergence test above) are accepted.
    with pytest.raises(ValueError, match="too coarse .* orders alias; raise nodes_per_pixel"):
        pattern_efficiency(_ecb(), drive, WAVELENGTH, pitch_um=6.0, target_phase_rad=BLAZE, fill_factor=0.95,
                           director_2d=_grid(12))



def test_row_wrappers_forward_saddle_escapes(drive, monkeypatch):
    from os_optics_lc import crosstalk

    class ReachedSolver(Exception):
        pass

    def check(*args, **kwargs):
        assert kwargs["escapes"] == "both"
        raise ReachedSolver

    monkeypatch.setattr(crosstalk, "solve_director_row", check)
    options = dict(pitch_um=4.0, director_2d=_grid(8, escapes="both"))
    with pytest.raises(ReachedSolver):
        voltage_step_crosstalk(_ecb(), 0.0, 6.0, WAVELENGTH, **options)
    with pytest.raises(ReachedSolver):
        step_crosstalk(_ecb(), drive, WAVELENGTH, [(0, 31)], **options)
    with pytest.raises(ReachedSolver):
        pattern_efficiency(_ecb(), drive, WAVELENGTH, levels=[14, 20], **options)


def test_even_row_ranks_the_nyquist_bin_once():
    result = pattern_efficiency(_ecb(), DriveMap.linear(32, 0.0, 5.0), WAVELENGTH, pitch_um=4.0,
                                levels=[14, 20], director_2d=Director2D(nodes_per_pixel=2, n_z=8))
    assert result.orders.tolist() == [-1, 0, 1, 2]
    assert result.efficiency(2) == result.efficiency(-2) > 0.05
    assert {m for m, _, _ in result.parasitic} == {-1, 0, 2}
    assert sum(result.solved) == pytest.approx(result.reflectance)


def test_a_zero_amplitude_column_is_skipped_and_a_non_finite_field_is_refused(drive):
    # #91: between columns of zero amplitude angle(0 / 0) is nan, and the field-phase test passed it silently (and next
    # to one, angle(-0 / x) can read as a whole pi). Such columns
    # (below AMPLITUDE_FLOOR of the largest) are now left out of that test, the round-trip test still covering them; a
    # field that is not finite raises; a real jump elsewhere is still refused.
    from os_optics_lc.crosstalk import AMPLITUDE_FLOOR, _resolved

    row = solve_director_row(_va(), [3.0, 3.5, 4.0, 3.5], pitch_um=6.0, nodes_per_pixel=6, n_z=N_Z)
    field = row_response(row, WAVELENGTH).amplitude * np.exp(1j * row_response(row, WAVELENGTH).phase_rad)
    _resolved(row, WAVELENGTH, field)
    zero = field.copy()
    zero[5] = zero[6] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        old = np.abs(np.angle(np.roll(zero, -1) / zero))
    assert np.isnan(old).any() and not float(np.max(old)) > math.pi  # the old test's nan, which passed any limit
    _resolved(row, WAVELENGTH, zero)
    faint = field.copy()
    faint[5] *= 0.5 * AMPLITUDE_FLOOR
    faint[6] *= -1.0  # a sign flip next to the faint column only: its pair is skipped, the other neighbour is not
    with pytest.raises(ValueError, match="too coarse"):
        _resolved(row, WAVELENGTH, faint)
    broken = field.copy()
    broken[2] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        _resolved(row, WAVELENGTH, broken)


# ------------------------------------------------------------------------------------------------ 3. energy


@pytest.mark.parametrize("method", ["jones", "berreman"])
def test_the_orders_of_a_lossless_cell_sum_to_one(drive, method):
    # A lossless cell on an ideal mirror at normal incidence: the n_s distinct orders of the solved and of the local 1D
    # field sum to one; the efficiencies are RowResponse.order_efficiency's (Jones: the orthogonal phase is uniform).
    result = pattern_efficiency(_va(), drive, WAVELENGTH, pitch_um=3.74, target_phase_rad=BLAZE,
                                director_2d=_grid(8, electrode_gap_um=0.2), method=method)
    assert result.total == pytest.approx(1.0, abs=1e-12) and result.local_total == pytest.approx(1.0, abs=1e-12)
    assert result.reflectance == pytest.approx(1.0, abs=1e-12)
    assert sum(result.efficiency(m) for m in range(-16, 16)) == pytest.approx(1.0, abs=1e-12)
    # fringing moves light from the first order into the others (issue #10's acceptance: a loss for short periods)
    assert result.target_efficiency < result.local_target_efficiency - 0.2
    assert result.efficiency(0) > result.local_efficiency(0) and result.efficiency(-1) > result.local_efficiency(-1)
    if method == "jones":
        response = row_response(result.row, WAVELENGTH)
        for m in range(-8, 9):
            assert result.efficiency(m) == pytest.approx(response.order_efficiency(m), abs=1e-12)


def test_the_orders_of_a_lossy_mirror_sum_to_its_reflectance(drive):
    result = pattern_efficiency(_va(mirror_reflectance=0.81), drive, WAVELENGTH, pitch_um=3.74, levels=[0, 13, 15, 19],
                                director_2d=_grid(8))
    assert result.total == pytest.approx(0.81, abs=1e-12) and result.reflectance == pytest.approx(0.81, abs=1e-12)
    assert result.local_total == pytest.approx(0.81, abs=1e-12)


# ----------------------------------------------------------------------------------------------- 4. the sub-pixel field


def test_the_efficiencies_are_a_direct_fft_of_the_exported_subpixel_field(drive):
    # One period of the blaze through subpixel_field and the engine export (Director2D, periodic, fill factor 1 so the
    # samples are equally spaced, one sample per node column): the FFT of the samples gives the same orders. Three
    # periods give the same orders at multiples of 3 and nothing between.
    options = _grid(8, electrode_gap_um=0.2, boundary="periodic")
    result = pattern_efficiency(_va(), drive, WAVELENGTH, pitch_um=4.0, target_phase_rad=BLAZE, director_2d=options)
    n = 4 * 8
    orders = np.arange(-n // 2, n // 2)
    expected = np.array([result.efficiency(m) for m in orders])
    kw = dict(pitch_mm=(0.004, 0.004), fill_factor=1.0, oversampling=(8, 1), fringing_um=0.0, n_z=N_Z,
              director_2d=options)
    for periods in (1, 3):
        pattern = np.tile(result.levels, (2, periods))
        field = subpixel_field(_va(), drive, pattern, WAVELENGTH, **kw)
        samples = subpixel_samples(_va(), drive, pattern, WAVELENGTH, **kw)
        for values, tol in ((field.jones()[0, :, 0, 0], 1e-12), (samples.values[0], 1e-9)):
            spectrum = np.abs(np.fft.fft(values) / values.size) ** 2
            assert np.max(np.abs(spectrum[(periods * orders) % values.size] - expected)) < tol
            if periods > 1:
                between = np.ones(values.size, bool)
                between[::periods] = False
                assert np.max(spectrum[between]) < 1e-12


# ------------------------------------------------------------------------------------------------ 5. targets and levels


def test_a_binary_target_picks_its_levels_and_names_its_orders(drive):
    # A 0 / pi grating, P = 2: the levels nearest the target phases, the target's own orders (+-1 equal), the first
    # positive one as the target order, the parasitic orders strongest first; the local 1D field nearly the target.
    # At this pitch (3.74 um on a 3 um gap) the solved grating is nearly washed out (first order about 0.02 against
    # 0.41, zero order about 0.9): the pi level (about 2.9 V) is under 1.4 times the VA threshold (2.1 V), and in a
    # pixel about one cell gap wide the lateral elasticity and the fringing field hold its mid-plane tilt near 64 deg
    # (36 deg in 1D) while its 0 V neighbours tilt past 90 deg.
    cell = _va()
    target = np.array([0.0, math.pi])
    result = pattern_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, target_phase_rad=target, director_2d=_grid(8))
    assert np.array_equal(result.levels, levels_for_phase(cell, drive, WAVELENGTH, target, n_z=N_Z))
    assert result.target_order == 1
    i, j = (int(np.nonzero(result.orders == m)[0][0]) for m in (1, -1))
    assert result.target[i] == pytest.approx(result.target[j], rel=1e-12)
    # the held pixel's sinc^2 on 16 columns: (2 / pi)^2 times ((pi / 16) / sin(pi / 16))^2 (module docstring)
    sampled = ((math.pi / 16) / math.sin(math.pi / 16)) ** 2
    assert result.target[i] == pytest.approx(4 / math.pi**2 * sampled, rel=1e-12)
    assert len(result.parasitic) == 4 and -1 in [m for m, _, _ in result.parasitic]
    assert [p[1] for p in result.parasitic] == sorted((p[1] for p in result.parasitic), reverse=True)
    assert result.efficiency(0) > 0.5 and result.efficiency(1) < 0.1 < result.local_efficiency(1)
    assert result.local_target_overlap > 0.98 and result.target_overlap < result.local_target_overlap
    # levels alone: order 1, no overlap
    plain = pattern_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, levels=result.levels, director_2d=_grid(8))
    assert plain.target_order == 1 and plain.target is None and math.isnan(plain.target_overlap)
    assert plain.efficiency(1) == pytest.approx(result.efficiency(1), abs=1e-12)


@pytest.mark.parametrize("pair", [(0, 1.75), (-0.1, 2)])
def test_step_rejects_fractional_drive_levels(drive, pair):
    with pytest.raises(ValueError, match="level"):
        step_crosstalk(_va(), drive, WAVELENGTH, [pair], pitch_um=8.0, director_2d=_grid(8))


def test_step_crosstalk_reads_levels_and_the_gap_from_the_fill_factor(drive):
    cell = _va()
    (result,) = step_crosstalk(cell, drive, WAVELENGTH, [(5.0, 26)], pitch_um=3.74, fill_factor=0.9,
                               director_2d=_grid(8), lone_pixel=False)
    assert (result.from_level, result.to_level) == (5, 26)
    assert result.from_v == pytest.approx(drive.voltage(5)) and result.to_v == pytest.approx(drive.voltage(26))
    assert result.electrode_gap_um == pytest.approx(3.74 * (1 - math.sqrt(0.9)))
    assert result.run_pixels == default_run_pixels(cell, 3.74) == 5
    assert math.isnan(result.lone_pixel_share) and result.lone_row is None


def test_discrete_inputs_are_validated_before_solving(drive, monkeypatch):
    from os_optics_lc import crosstalk

    def not_reached(*args, **kwargs):
        raise AssertionError("a discrete-input check reached the physics")

    monkeypatch.setattr(crosstalk, "lookup_table", not_reached)
    monkeypatch.setattr(crosstalk, "solve_director_row", not_reached)
    cell = _va()
    kw = dict(pitch_um=3.74, director_2d=_grid(2))
    for levels in ([-0.25, 0.9], [0, 1.75], [0, math.nan], [0, math.inf], [0, 1 + 2j],
                   [0, np.complex128(1 + 2j)], [0, 10**100], [0, 2**53 + 1]):
        with pytest.raises(ValueError, match="levels holds"):
            pattern_efficiency(cell, drive, WAVELENGTH, levels=levels, **kw)
    for target_order in (0.99, math.nan, math.inf, np.complex128(1 + 2j), True):
        with pytest.raises(ValueError, match="target_order"):
            pattern_efficiency(cell, drive, WAVELENGTH, levels=[0, 1], target_order=target_order, **kw)
    for max_order in (-1, 0.99, math.nan, math.inf, np.complex128(1 + 2j), True):
        with pytest.raises(ValueError, match="max_order"):
            pattern_efficiency(cell, drive, WAVELENGTH, levels=[0, 1], max_order=max_order, **kw)
    for target in ([0.0, math.nan], [0.0, math.inf], [], [0.0, np.complex128(1 + 2j)], [[0.0, 1.0]]):
        with pytest.raises(ValueError, match="target_phase_rad holds"):
            levels_for_phase(cell, drive, WAVELENGTH, target, n_z=N_Z)
        with pytest.raises(ValueError, match="target_phase_rad holds"):
            pattern_efficiency(cell, drive, WAVELENGTH, target_phase_rad=target, **kw)


def test_exact_large_order(drive):
    result = pattern_efficiency(
        _va(),
        drive,
        WAVELENGTH,
        pitch_um=4.0,
        levels=[0., 1.],
        target_order=2**53 + 1,
        max_order=0,
        director_2d=_grid(2),
    )

    assert result.target_order == 2**53 + 1
    assert result.orders.tolist() == [0]
    assert result.target_efficiency == result.efficiency(1)


def test_integer_levels_keep_signed_orders_and_the_positive_nyquist(drive):
    # Integer-valued levels, an explicit negative order and an even grid's positive Nyquist order remain valid.
    result = pattern_efficiency(_va(), drive, WAVELENGTH, pitch_um=4.0, levels=[0, 1], target_order=-1,
                                max_order=2, director_2d=_grid(2))
    assert result.levels.tolist() == [0, 1]
    assert result.voltages_v.tolist() == [drive.voltage(0), drive.voltage(1)]
    assert result.target_order == -1
    assert result.orders.tolist() == [-1, 0, 1, 2]
    assert result.efficiency(2) == result.efficiency(-2)


def test_arguments_are_checked(drive):
    cell = _va()
    with pytest.raises(ValueError, match="levels"):
        pattern_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74)
    with pytest.raises(ValueError, match="one value per pixel"):
        pattern_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, levels=[0, 1, 2], target_phase_rad=[0.0, 1.0])
    with pytest.raises(ValueError, match="levels holds"):
        pattern_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, levels=[0, 32])
    with pytest.raises(ValueError, match="fill_factor"):
        pattern_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, levels=[0, 1], fill_factor=0.0)
    with pytest.raises(ValueError, match="Director2D"):
        pattern_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, levels=[0, 1], director_2d=object())
    with pytest.raises(ValueError, match="run_pixels"):
        voltage_step_crosstalk(cell, 1.0, 5.0, WAVELENGTH, pitch_um=3.74, run_pixels=1)
    with pytest.raises(ValueError, match="raise nodes_per_pixel"):  # columns too coarse to carry a 6.5 rad step
        voltage_step_crosstalk(cell, 0.0, 6.0, WAVELENGTH, pitch_um=3.75, electrode_gap_um=0.2, director_2d=_grid(4),
                               lone_pixel=False)
    with pytest.raises(ValueError, match="no step"):
        voltage_step_crosstalk(cell, 3.0, 3.0, WAVELENGTH, pitch_um=3.74, director_2d=_grid(4), run_pixels=2,
                               lone_pixel=False)
