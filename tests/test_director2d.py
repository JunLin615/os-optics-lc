"""The 2D (x-z) director of a row of pixels (issue #10): lateral elasticity and the fringing field.

Physics checks: a uniform row is the 1D solver's cell (director, field and phase); grid convergence; the fringing
field and lateral elasticity lower the phase step between neighbouring pixels at high contrast, more as the pitch
shrinks against the cell gap; the solution is a minimum of the discrete functional with the potential solving Gauss's
law. Then the solved transition through :func:`subpixel_field` and the engine export."""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics_lc import (Cell, Director2D, DriveMap, lookup_table, reflect, row_response, solve_director,
                          solve_director_row, subpixel_field)
from os_optics_lc import director2d
from os_optics_lc.director2d import _Row, bottom_potential
from os_optics_lc.engine import subpixel_samples

from conftest import negative_material, positive_material

WAVELENGTH = 633.0
#: How closely a uniform row reproduces the 1D solver (rad of tilt, rad of phase): both solvers' tolerances.
UNIFORM_TOL = 1e-8


def _va(**changes) -> Cell:
    return Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, **changes)


def _ecb(**changes) -> Cell:
    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, **changes)


def _retardance(cell: Cell, director) -> float:
    result = reflect(cell, WAVELENGTH, director=director)
    return result.phase_rad - result.orthogonal_phase_rad


def _wrapped(x: np.ndarray) -> np.ndarray:
    return (x + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------------------------------------ 1. the uniform limit


@pytest.mark.parametrize("cell, k22", [(_va(), None), (_ecb(), None), (_ecb(alignment_azimuth_deg=30.0), 7.0)],
                         ids=["VA", "ECB", "ECB-off-axis"])
def test_a_uniform_row_reproduces_the_1d_director_field_and_phase(cell, k22):
    # Every pixel at 3 V, electrodes with gaps (the ramp across a gap between equal voltages is flat), started from a
    # laterally modulated tilt: the 2D solve returns the 1D solver's profile on the same n_z in every column.
    n_z, nodes = 32, 8
    reference = solve_director(cell, 3.0, n_z=n_z)
    n_s = 3 * nodes
    wobble = 0.1 * np.sin(2 * math.pi * np.arange(n_s) / n_s)[:, None] * np.sin(math.pi * reference.u)[None, :]
    row = solve_director_row(cell, [3.0, 3.0, 3.0], pitch_um=3.74, electrode_gap_um=0.3, nodes_per_pixel=nodes,
                             n_z=n_z, k22_pn=k22, initial=reference.tilt_rad[None, :] + wobble)
    assert row.converged and row.residual < 1e-9 and row.min_eigenvalue > 0
    assert np.max(np.abs(row.tilt_rad - reference.tilt_rad[None, :])) < UNIFORM_TOL
    for i in (0, 5, n_s - 1):
        column = row.column(i)
        assert column.voltage_v == pytest.approx(3.0, abs=1e-12)
        scale = np.max(reference.field_v_per_um)
        assert np.max(np.abs(column.field_v_per_um - reference.field_v_per_um)) < 1e-8 * scale
    e_s, _ = row.field_v_per_um()
    assert np.max(np.abs(e_s)) < 1e-9  # no lateral field
    response = row_response(row, WAVELENGTH)
    expected = _retardance(cell, reference)
    assert np.max(np.abs(response.retardance_rad - expected)) < UNIFORM_TOL
    # a uniform row diffracts nothing out of the zero order
    assert response.order_efficiency(1) < 1e-16 and response.order_efficiency(0) == pytest.approx(1.0, abs=1e-9)


# ------------------------------------------------------------------------------------------------ 2. grid convergence


@pytest.mark.parametrize("cell, volts", [(_va(), (1.0, 5.0)), (_ecb(), (1.5, 3.5))], ids=["VA", "ECB"])
def test_the_row_converges_with_the_grid(cell, volts):
    # A two-pixel grating (pitch 4 um on a 3 um gap, 0.5 um electrode gaps) on three grids, each twice as fine as the
    # last in both directions: the phase and the mid-gap tilt at 16 fixed points converge, the change shrinking by more
    # than half per refinement (about second order: the electrode edges' corners slow it on coarse grids).
    points = np.linspace(-4.0, 4.0, 16, endpoint=False)
    phase, tilt = [], []
    for nodes, n_z in ((8, 12), (16, 24), (32, 48)):
        row = solve_director_row(cell, volts, pitch_um=4.0, electrode_gap_um=0.5, nodes_per_pixel=nodes, n_z=n_z)
        profiles = [row.profile_at(s) for s in points]
        phase.append(np.array([_retardance(cell, p) for p in profiles]))
        tilt.append(np.array([p.tilt_rad[n_z // 2] for p in profiles]))

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    for values, finest in ((phase, 0.07), (tilt, 0.015)):
        coarse, fine = rms(_wrapped(values[1] - values[0])), rms(_wrapped(values[2] - values[1]))
        assert fine < coarse / 2 and fine < finest


# ------------------------------------------------------------------------------------------------ 3. fringing


@pytest.mark.parametrize("cell, volts", [(_va(), (1.0, 5.0)), (_ecb(), (1.5, 3.5))], ids=["VA", "ECB"])
def test_fringing_lowers_the_phase_step_and_more_as_the_pitch_shrinks(cell, volts):
    # A binary grating at high contrast: the retardance step between the two pixel centres against the local 1D one, at
    # pitch / gap 4, 2, 1 and 0.75 (electrode gaps 5 % of the pitch; at 1 and 0.75 narrower than the column spacing,
    # so those two rows are gapless: UnresolvedGapWarning). Below 1 at every pitch, falling monotonically,
    # within 1 % of the 1D step at 4 gaps and well below it at one gap.
    low, high = (reflect(cell, WAVELENGTH, voltage_v=v, n_z=24) for v in volts)
    local = (high.phase_rad - high.orthogonal_phase_rad) - (low.phase_rad - low.orthogonal_phase_rad)
    ratios = []
    for ratio in (4.0, 2.0, 1.0, 0.75):
        pitch = ratio * cell.gap_um
        row = solve_director_row(cell, volts, pitch_um=pitch, electrode_gap_um=0.05 * pitch,
                                 nodes_per_pixel=max(8, round(8 * ratio)), n_z=24)
        a, b = (row.profile_at(c) for c in row.pixel_centres_um)
        ratios.append((_retardance(cell, b) - _retardance(cell, a)) / local)
    ratios = np.array(ratios)
    assert np.all(ratios < 1) and np.all(np.diff(ratios) < 0)
    assert ratios[0] > 0.99 and ratios[2] < 0.8


def test_a_steps_transition_is_a_few_micrometres_wide():
    # Four pixels at 1 V beside four at 5 V (VA, 4 um pitch, 3 um gap): the retardance rises from 10 % to 90 % of the
    # step over a few micrometres, centred near the electrodes' boundary.
    cell = _va()
    row = solve_director_row(cell, [1.0] * 4 + [5.0] * 4, pitch_um=4.0, electrode_gap_um=0.2, nodes_per_pixel=12,
                             n_z=24)
    response = row_response(row, WAVELENGTH)
    s, phase = response.s_um, response.retardance_rad
    inside = (s > -8) & (s < 8)
    low, high = phase[np.argmin(np.abs(s + 8))], phase[np.argmin(np.abs(s - 8))]
    share = (phase[inside] - low) / (high - low)
    assert np.all(np.diff(share) > -1e-9)  # monotonic across the step
    x10, x90 = np.interp([0.1, 0.9], share, s[inside])
    assert 1.5 < x90 - x10 < 4.5 and abs(0.5 * (x10 + x90)) < 1.0


def test_fringing_moves_light_from_a_blazes_first_order():
    # A P = 4 staircase of the VA cell's 2 pi phase (pitch 3.74 um, 3 um gap): the solved row's first order is weaker
    # and its zero order stronger than the local 1D row's (each pixel its uniform cell); a lossless cell: the orders
    # sum to one.
    cell = _va()
    drive = DriveMap.linear(64, 0.0, 6.0)
    table = lookup_table(cell, drive, WAVELENGTH, n_z=24)
    retardance = table.retardance_rad - table.retardance_rad[0]
    targets = np.arange(4) * math.pi / 2
    levels = [int(np.argmin(np.abs(retardance - t))) for t in targets]
    volts = [drive.voltage(g) for g in levels]
    row = solve_director_row(cell, volts, pitch_um=3.74, electrode_gap_um=0.2, nodes_per_pixel=12,
                             n_z=24)
    solved = row_response(row, WAVELENGTH)
    local = np.exp(1j * table.retardance_rad[levels])
    local_first = abs(np.mean(local * np.exp(-2j * math.pi * np.arange(4) / 4))) ** 2
    assert solved.order_efficiency(1) < local_first - 0.05
    assert solved.order_efficiency(0) > abs(np.mean(local)) ** 2 + 0.01
    assert sum(solved.order_efficiency(m) for m in range(-24, 24)) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------------------------------------ 4. a minimum


def test_the_solution_is_a_minimum_with_the_potential_solving_gauss():
    cell = _va(alignment_azimuth_deg=20.0)
    nodes, n_z, pitch, gap = 8, 16, 3.0, 0.3
    row = solve_director_row(cell, [1.5, 4.5, 3.0], pitch_um=pitch, electrode_gap_um=gap, nodes_per_pixel=nodes,
                             n_z=n_z, k22_pn=8.0)
    n_s = row.s_um.size
    energy = _Row(cell, n_s, n_z, pitch / nodes / cell.gap_um, row.relative_azimuth_deg, 8.0)
    bottom = bottom_potential(row.s_um, row.pixel_centres_um, row.pixel_voltages_v, pitch, gap)
    x = row.tilt_rad.ravel()[energy.inner]
    state = energy.state(x, bottom)
    # stationary, and the stated energy and potential are this state's
    assert energy.residual(state["grad"]) < 1e-9 and row.residual < 1e-9
    assert state["value"] == pytest.approx(row.energy, rel=1e-12)
    assert np.allclose(state["phi"].reshape(n_s, n_z + 1), row.potential_v, rtol=0, atol=1e-12)
    # the potential solves the discrete Gauss law and minimizes the electrostatic energy
    _, _, _, _, a = energy.electric(state["theta"], state["phi"])
    assert np.max(np.abs((a @ state["phi"])[energy.inner])) < 1e-10 * float(np.max(np.abs(a @ state["phi"])))
    rng = np.random.default_rng(1)
    q0 = energy.electric(state["theta"], state["phi"], hessian=False)[0]
    for _ in range(3):
        dphi = np.zeros(energy.size)
        dphi[energy.inner] = 1e-3 * rng.standard_normal(energy.inner.size)
        assert energy.electric(state["theta"], state["phi"] + dphi, hessian=False)[0] > q0
    # every direction raises G, quadratically (no linear term): halving the step quarters the rise
    for _ in range(4):
        v = rng.standard_normal(x.size)
        v /= np.max(np.abs(v))
        rise = [energy.state(x + eps * v, bottom, hessian=False)["value"] - state["value"] for eps in (2e-3, 1e-3)]
        assert rise[0] > 0 and rise[1] > 0
        assert rise[0] / rise[1] == pytest.approx(4.0, rel=0.02)
    # the stated stability is the reduced Hessian's smallest eigenvalue (dense here: 360 unknowns)
    reduced = director2d._reduced_hessian(state, energy.beta) @ np.eye(x.size)
    smallest = float(np.linalg.eigvalsh(0.5 * (reduced + reduced.T))[0]) / (energy.hs * energy.hz)
    assert row.min_eigenvalue > 0 and smallest == pytest.approx(row.min_eigenvalue, rel=1e-6)
    # the analytic gradient of the reduced functional (the potential re-solved) against central differences
    trial = x + 0.05 * np.sin(np.arange(x.size))
    grad = energy.state(trial, bottom, hessian=False)["grad"]
    for i in (3, x.size // 2, x.size - 4):
        step = np.zeros(x.size)
        step[i] = 1e-6
        plus = energy.state(trial + step, bottom, hessian=False)["value"]
        minus = energy.state(trial - step, bottom, hessian=False)["value"]
        assert (plus - minus) / 2e-6 == pytest.approx(grad[i], rel=1e-5, abs=1e-9)


def _dense_spectrum(cell: Cell, row) -> np.ndarray:
    """The reduced Hessian's eigenvalues of a returned row over ``h_s h_z`` (a dense eigensolve)."""

    energy = _Row(cell, row.s_um.size, row.n_z, row.pitch_um / row.nodes_per_pixel / cell.gap_um,
                  row.relative_azimuth_deg, row.k22_pn)
    bottom = bottom_potential(row.s_um, row.pixel_centres_um, row.pixel_voltages_v, row.pitch_um,
                              row.electrode_gap_um)
    state = energy.state(row.tilt_rad.ravel()[energy.inner], bottom)
    return np.linalg.eigvalsh(director2d._dense_hessian(state, energy.beta)) / (energy.hs * energy.hz)


#: A high-contrast ECB grating at the default grid whose Newton iteration from the 1D seed ends on a saddle (one
#: eigenvalue near -1440 against positive ones from about +20; the eigenvalues nearest zero are all positive).
SADDLE_CASE = {"voltages_v": [1.0, 5.0], "pitch_um": 3.74, "electrode_gap_um": 3.74 * (1 - math.sqrt(0.9))}


def test_a_saddle_is_left_for_a_minimum_and_the_smallest_eigenvalue_is_reported():
    cell = _ecb()
    row = solve_director_row(cell, **SADDLE_CASE)
    spectrum = _dense_spectrum(cell, row)
    assert spectrum[0] > 0 and row.min_eigenvalue == pytest.approx(spectrum[0], rel=1e-6)
    assert row.residual < 1e-9


def test_the_minimum_check_finds_a_negative_eigenvalue_far_from_zero(monkeypatch):
    # Accept the first stationary point (what a check of the eigenvalues nearest zero did): it is a saddle, and the
    # check reports its count of negative eigenvalues and its true smallest eigenvalue.
    cell = _ecb()
    real = director2d._stability
    monkeypatch.setattr(director2d, "_stability", lambda st, beta, scale: (1.0, None, 0))
    saddle = solve_director_row(cell, **SADDLE_CASE)
    spectrum = _dense_spectrum(cell, saddle)
    assert spectrum[0] < -1000 and np.sum(spectrum < 0) == 1 and np.min(np.abs(spectrum)) > 10
    energy = _Row(cell, saddle.s_um.size, saddle.n_z, saddle.pitch_um / saddle.nodes_per_pixel / cell.gap_um, 0.0,
                  None)
    bottom = bottom_potential(saddle.s_um, saddle.pixel_centres_um, saddle.pixel_voltages_v, saddle.pitch_um,
                              saddle.electrode_gap_um)
    x = saddle.tilt_rad.ravel()[energy.inner]
    state = energy.state(x, bottom)
    value, mode, negatives = real(state, energy.beta, energy.hs * energy.hz)
    assert negatives == 1 and value == pytest.approx(spectrum[0], rel=1e-6)
    # the mode lowers G on both sides (negative curvature)
    push = 1e-3 * mode / np.max(np.abs(mode))
    for sign in (1.0, -1.0):
        assert energy.state(x + sign * push, bottom, hessian=False)["value"] < state["value"]
    # where Lanczos does not return the smallest eigenvalue, bisection on the inertia finds it
    nearest = director2d._nearest

    def missing(op, factor, n, shift, lanczos=True):
        value, vector = nearest(op, factor, n, shift, lanczos)
        return (value + 500.0 * energy.hs * energy.hz, vector) if lanczos else (value, vector)

    monkeypatch.setattr(director2d, "_nearest", missing)
    value, _, negatives = real(state, energy.beta, energy.hs * energy.hz)
    assert negatives == 1 and value == pytest.approx(spectrum[0], rel=1e-6)
    # where the inertia cannot be read, a dense eigensolve stands in, and a row too large for it raises
    monkeypatch.setattr(director2d, "_inertia", lambda st, beta, shift: (None, None))
    value, _, negatives = real(state, energy.beta, energy.hs * energy.hz)
    assert negatives == 1 and value == pytest.approx(spectrum[0], rel=1e-9)
    monkeypatch.setattr(director2d, "DENSE_STABILITY_LIMIT", 10)
    with pytest.raises(RuntimeError, match="inertia"):
        real(state, energy.beta, energy.hs * energy.hz)


def test_a_row_left_at_a_saddle_raises(monkeypatch):
    monkeypatch.setattr(director2d, "MAX_SADDLE_RESTARTS", 0)
    with pytest.raises(RuntimeError, match="did not converge to a minimum"):
        solve_director_row(_ecb(), **SADDLE_CASE)


def test_the_exported_solved_transition_is_a_minimum():
    # The binary ECB grating through subpixel_field at the default Director2D grid: the recorded smallest eigenvalue
    # is the reduced Hessian's (dense, periodic: one period of 2 pixels; edge: Lanczos on the smallest algebraic
    # eigenvalue, an independent method, on the padded row of 4960 tilts).
    from scipy.sparse.linalg import eigsh

    cell = _ecb()
    drive = DriveMap.linear(5, 1.0, 5.0)
    kw = {"pitch_mm": (0.00374, 0.00374), "fill_factor": 0.9, "oversampling": (4, 1), "fringing_um": 0.0, "n_z": 32}
    periodic = subpixel_field(cell, drive, np.array([[0, 4] * 4]), WAVELENGTH,
                              director_2d=Director2D(boundary="periodic"), **kw)
    recorded = periodic.table.sampling["director_2d"]["min_eigenvalue"]
    spectrum = _dense_spectrum(cell, periodic.director_2d)
    assert spectrum[0] > 0 and recorded == pytest.approx(spectrum[0], rel=1e-6)
    edge = subpixel_field(cell, drive, np.array([[0, 0, 4, 4]]), WAVELENGTH, director_2d=Director2D(), **kw)
    row = edge.director_2d
    energy = _Row(cell, row.s_um.size, row.n_z, row.pitch_um / row.nodes_per_pixel / cell.gap_um, 0.0, None)
    bottom = bottom_potential(row.s_um, row.pixel_centres_um, row.pixel_voltages_v, row.pitch_um,
                              row.electrode_gap_um)
    state = energy.state(row.tilt_rad.ravel()[energy.inner], bottom)
    op = director2d._reduced_hessian(state, energy.beta)
    smallest = eigsh(op, k=1, which="SA", tol=1e-10, v0=np.linspace(1.0, 2.0, op.shape[0]))[0][0]
    recorded = edge.table.sampling["director_2d"]["min_eigenvalue"]
    assert recorded > 0 and recorded == pytest.approx(smallest / (energy.hs * energy.hz), rel=1e-6)


def test_a_row_that_does_not_converge_raises(monkeypatch):
    monkeypatch.setattr(director2d, "MAX_ITERATIONS", 1)
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_director_row(_va(), [1.0, 5.0], pitch_um=3.0, nodes_per_pixel=8, n_z=12)


def test_a_cap_reached_after_a_saddle_push_says_the_iterate_is_not_stationary(monkeypatch):
    # #84: the first stationary point is taken as a saddle (one negative eigenvalue), left along a mode, and the
    # iteration cap falls before the next stationary point: the error is the plain non-convergence, not the saddle's.
    cell = _va()
    kw = {"pitch_um": 3.0, "nodes_per_pixel": 8, "n_z": 12}
    iterations = solve_director_row(cell, [1.0, 5.0], **kw).iterations
    real, calls = director2d._stability, []

    def first_a_saddle(st, beta, scale):
        calls.append(1)
        if len(calls) == 1:
            return -1.0, np.ones(st["B"].shape[0]), 1
        return real(st, beta, scale)

    monkeypatch.setattr(director2d, "_stability", first_a_saddle)
    monkeypatch.setattr(director2d, "MAX_ITERATIONS", iterations + 1)
    with pytest.raises(RuntimeError) as error:
        solve_director_row(cell, [1.0, 5.0], **kw)
    message = str(error.value)
    assert "negative eigenvalue" not in message and "did not converge (residual" in message
    assert f"after {iterations + 1} iterations and 1 push(es) along an unstable mode" in message


def test_the_inertia_is_read_only_where_both_probes_pass(monkeypatch):
    # #84: a factor accurate on the first probe but not on the second is not read (the dense fallback stands in).
    cell = _va()
    row = solve_director_row(cell, [1.0, 5.0], pitch_um=3.0, nodes_per_pixel=4, n_z=8)
    energy = _Row(cell, row.s_um.size, row.n_z, row.pitch_um / row.nodes_per_pixel / cell.gap_um, 0.0, None)
    bottom = bottom_potential(row.s_um, row.pixel_centres_um, row.pixel_voltages_v, row.pitch_um, 0.0)
    state = energy.state(row.tilt_rad.ravel()[energy.inner], bottom)
    count, factor = director2d._inertia(state, energy.beta, 0.0)
    assert count == 0 and factor is not None
    real = director2d.splu

    class FirstSolveOnly:
        def __init__(self, lu):
            self.lu, self.solves = lu, 0

        def __getattr__(self, name):
            return getattr(self.lu, name)

        def solve(self, rhs):
            self.solves += 1
            out = self.lu.solve(rhs)
            return out if self.solves == 1 else out * (1 + 1e-6)

    def splu(matrix, **kw):
        lu = real(matrix, **kw)
        return FirstSolveOnly(lu) if kw.get("diag_pivot_thresh") == 0.0 else lu

    monkeypatch.setattr(director2d, "splu", splu)
    assert director2d._inertia(state, energy.beta, 0.0) == (None, None)


def test_a_polish_that_raises_the_residual_is_not_taken(monkeypatch):
    # #84: where the last Newton step would leave the residual above tol (and above the converged state's), the
    # converged state is returned, with step_rad 0.
    cell = _va()
    kw = {"pitch_um": 3.0, "nodes_per_pixel": 8, "n_z": 12}
    hs, hz = 3.0 / 8 / cell.gap_um, 1.0 / 12
    real = director2d._newton_solve

    def noisy_near_convergence(factor, rhs):
        out = real(factor, rhs)
        return out + 1e-3 if np.max(np.abs(rhs)) < director2d.DEFAULT_TOL_2D * hs * hz else out

    monkeypatch.setattr(director2d, "_newton_solve", noisy_near_convergence)
    row = solve_director_row(cell, [1.0, 5.0], **kw)
    assert row.residual < director2d.DEFAULT_TOL_2D and row.step_rad == 0.0 and row.min_eigenvalue > 0


def test_both_escapes_return_the_lower_minimum():
    # #84: the saddle case escapes to G / K11 = -254.778 on its lower side at the push; the other side leads to a
    # lower minimum (-254.857), which escapes="both" returns, checked to be a minimum.
    cell = _ecb()
    lower = solve_director_row(cell, **SADDLE_CASE)
    both = solve_director_row(cell, escapes="both", **SADDLE_CASE)
    assert lower.energy == pytest.approx(-254.778, abs=1e-3) and both.energy == pytest.approx(-254.857, abs=1e-3)
    spectrum = _dense_spectrum(cell, both)
    assert spectrum[0] > 0 and both.min_eigenvalue == pytest.approx(spectrum[0], rel=1e-6)
    assert both.residual < 1e-9 and both.pixels == lower.pixels
    # a row with no saddle is the same either way
    plain = solve_director_row(_va(), [1.0, 5.0], pitch_um=3.0, nodes_per_pixel=8, n_z=12)
    again = solve_director_row(_va(), [1.0, 5.0], pitch_um=3.0, nodes_per_pixel=8, n_z=12, escapes="both")
    assert np.array_equal(plain.tilt_rad, again.tilt_rad)
    with pytest.raises(ValueError, match="escapes"):
        solve_director_row(_va(), [1.0, 5.0], pitch_um=3.0, escapes="lowest")
    with pytest.raises(ValueError, match="escapes"):
        Director2D(escapes="lowest")


def test_both_escapes_say_when_every_side_fails(monkeypatch):
    # #88: with escapes="both", where the first path and the other side of every saddle it met all fail, the error
    # says so (not only the first path's error).
    calls = []

    def failing(row, x, bottom, tol, iterations, restarts, alternatives):
        calls.append(restarts)
        if alternatives is not None and not restarts:
            alternatives.extend([(x, 1, 1), (x, 2, 2)])
        raise RuntimeError("the 2D director solve did not converge (stub)")

    monkeypatch.setattr(director2d, "_minimize", failing)
    with pytest.raises(RuntimeError, match=r"\(stub\) \(the first path\); the other side of each of the 2 saddle\(s\) "
                                           r"met did not reach a minimum either \(2 of 2 failed\)"):
        solve_director_row(_va(), [1.0, 5.0], pitch_um=3.0, nodes_per_pixel=4, n_z=8, escapes="both")
    assert calls == [0, 1, 2]
    with pytest.raises(RuntimeError, match=r"^the 2D director solve did not converge \(stub\)$"):
        solve_director_row(_va(), [1.0, 5.0], pitch_um=3.0, nodes_per_pixel=4, n_z=8)


def test_a_gap_no_wider_than_the_columns_warns_and_has_no_effect():
    # #88: the bottom potential is sampled at the node columns only, half a spacing from each pixel edge; a gap no
    # wider than the spacing (0.375 um here) holds no column, so the row is exactly the gapless one, and the call says
    # so. A wider gap is resolved and changes the row.
    import warnings

    from os_optics_lc import UnresolvedGapWarning

    kw = {"pitch_um": 3.0, "nodes_per_pixel": 8, "n_z": 12}
    plain = solve_director_row(_va(), [1.0, 5.0], **kw)
    for gap in (0.2, 0.375):
        with pytest.warns(UnresolvedGapWarning, match="no wider than the node columns' spacing"):
            narrow = solve_director_row(_va(), [1.0, 5.0], electrode_gap_um=gap, **kw)
        assert np.array_equal(narrow.bottom_v, plain.bottom_v) and np.array_equal(narrow.tilt_rad, plain.tilt_rad)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnresolvedGapWarning)
        wide = solve_director_row(_va(), [1.0, 5.0], electrode_gap_um=0.5, **kw)
    assert not np.array_equal(wide.bottom_v, plain.bottom_v)
    assert np.max(np.abs(wide.tilt_rad - plain.tilt_rad)) > 1e-3


def test_arguments_are_checked():
    cell = _va(alignment_azimuth_deg=45.0)
    with pytest.raises(ValueError, match="k22_pn"):
        solve_director_row(cell, [1.0, 2.0], pitch_um=3.0)
    with pytest.raises(ValueError, match="electrode_gap_um"):
        solve_director_row(_va(), [1.0, 2.0], pitch_um=3.0, electrode_gap_um=3.0)
    with pytest.raises(ValueError, match="voltages_v"):
        solve_director_row(_va(), [], pitch_um=3.0)
    with pytest.raises(ValueError, match="initial"):
        solve_director_row(_va(), [1.0, 2.0], pitch_um=3.0, nodes_per_pixel=4, n_z=8, initial=np.zeros((3, 9)))
    with pytest.raises(ValueError, match="boundary"):
        Director2D(boundary="open")
    # the pattern axis along the alignment (the director's plane contains it) needs no K22
    assert solve_director_row(cell, [2.5, 2.5], pitch_um=3.0, nodes_per_pixel=4, n_z=8, axis_azimuth_deg=45.0).converged


def test_the_bottom_potential_ramps_across_the_gaps():
    centres = np.array([-1.5, 1.5])
    s = np.array([-3.0, -2.95, -1.5, -0.1, 0.0, 0.1, 1.5, 2.95])
    v = bottom_potential(s, centres, np.array([1.0, 5.0]), 3.0, 0.4)
    # the gap at s = 0 spans [-0.2, 0.2]; the one at the period boundary s = +-3 wraps
    assert v[2] == 1.0 and v[6] == 5.0
    assert v[4] == pytest.approx(3.0) and v[3] == pytest.approx(2.0) and v[5] == pytest.approx(4.0)
    assert v[0] == pytest.approx(3.0) and v[1] == pytest.approx(2.5) and v[7] == pytest.approx(3.5)


# ------------------------------------------------------------------------------------------------ the sub-pixel field


@pytest.fixture(scope="module")
def drive() -> DriveMap:
    return DriveMap.linear(16, 0.0, 5.0)


OPTIONS = Director2D(nodes_per_pixel=8, n_z=16)


def test_a_uniform_pattern_keeps_the_per_pixel_field(drive):
    cell = _va()
    pattern = np.full((2, 3), 11)
    field = subpixel_field(cell, drive, pattern, WAVELENGTH, pitch_mm=(0.004, 0.004), fill_factor=0.9,
                           oversampling=(3, 2), fringing_um=0.0, n_z=16, director_2d=OPTIONS)
    assert field.director_2d is not None and field.fringing_um == 0.0
    level = field.table.jones[11]
    assert np.max(np.abs(field.jones() - level)) < 1e-8
    assert field.table.sampling["director_2d"]["axis"] == "X"
    assert field.table.sampling["director_2d"]["escapes"] == "lower"


def test_a_uniform_pattern_at_the_default_grids_differs_by_the_1d_discretization(drive):
    # #84: the documented figure (table n_z 128, Director2D n_z 32): up to about 0.023 in the Jones elements, at the
    # worst level of the 16 (ECB level 13; VA's worst, level 15, about 0.012).
    for cell, level, expected in ((_ecb(), 13, 0.0229), (_va(), 15, 0.0124)):
        field = subpixel_field(cell, drive, np.full((1, 2), level), WAVELENGTH, pitch_mm=(0.004, 0.004),
                               fill_factor=0.9, oversampling=(2, 1), fringing_um=0.0,
                               director_2d=Director2D(boundary="periodic"))
        assert np.max(np.abs(field.jones() - field.table.jones[level])) == pytest.approx(expected, abs=5e-4)


def test_the_solved_transition_follows_the_pattern_axis(drive):
    # The same row of levels along +X (alignment along X) and along +Y (alignment along Y): the same samples, the Y
    # pattern's rows listed from +Y down (os-optics indexing).
    line = np.array([2, 2, 14, 14, 6])
    along_x = subpixel_field(_va(), drive, np.tile(line, (2, 1)), WAVELENGTH, pitch_mm=(0.004, 0.004),
                             oversampling=(4, 1), fringing_um=0.0, n_z=16, director_2d=OPTIONS)
    along_y = subpixel_field(_va(alignment_azimuth_deg=90.0), drive, np.tile(line[::-1, None], (1, 3)), WAVELENGTH,
                             pitch_mm=(0.004, 0.004), oversampling=(1, 4), fringing_um=0.0, n_z=16,
                             director_2d=OPTIONS)
    assert along_y.table.sampling["director_2d"]["axis"] == "Y"
    x_phase = along_x.table.retardance_rad[along_x.index[0, :]]
    y_phase = along_y.table.retardance_rad[along_y.index[::-1, 0]]
    assert np.max(np.abs(x_phase - y_phase)) < 1e-9
    # the solved samples differ from the per-pixel ones across each step, and move monotonically across the big one
    held = np.repeat(lookup_table(_va(), drive, WAVELENGTH, n_z=16).retardance_rad[line], 4)
    assert np.max(np.abs(x_phase - held)) > 0.3
    step = x_phase[6:10]
    assert np.all(np.diff(step) * np.sign(held[8] - held[7]) > 0)


def test_a_repeating_periodic_row_solves_one_period(drive):
    period = np.array([0, 5, 10, 15])
    pattern = np.tile(period, (1, 3))
    options = Director2D(nodes_per_pixel=8, n_z=16, boundary="periodic")
    three = subpixel_field(_va(), drive, pattern, WAVELENGTH, pitch_mm=(0.004, 0.004), oversampling=(2, 1),
                           fringing_um=0.0, n_z=16, director_2d=options)
    one = subpixel_field(_va(), drive, period[None, :], WAVELENGTH, pitch_mm=(0.004, 0.004), oversampling=(2, 1),
                         fringing_um=0.0, n_z=16, director_2d=options)
    assert three.director_2d.pixel_voltages_v.size == 4
    assert np.max(np.abs(three.jones()[0] - np.tile(one.jones()[0], (3, 1, 1)))) < 1e-12


def test_edge_and_periodic_rows_agree_away_from_the_ends(drive):
    pattern = np.tile(np.array([3, 3, 3, 12, 12, 12, 3, 3, 3, 12, 12, 12]), (1, 1))
    kw = dict(pitch_mm=(0.004, 0.004), oversampling=(2, 1), fringing_um=0.0, n_z=16)
    edge = subpixel_field(_va(), drive, pattern, WAVELENGTH, director_2d=OPTIONS, **kw)
    periodic = subpixel_field(_va(), drive, pattern, WAVELENGTH,
                              director_2d=Director2D(nodes_per_pixel=8, n_z=16, boundary="periodic"), **kw)
    assert edge.director_2d.pixels.start == 3  # three cell gaps of padding on a 4 um pitch: ceil(9 / 4)
    middle = slice(8, 16)  # pixels 4 .. 7: the step at the array's middle, a whole 3-pixel run from either end
    difference = np.abs(edge.table.retardance_rad[edge.index[0, middle]]
                        - periodic.table.retardance_rad[periodic.index[0, middle]])
    assert np.max(difference) < 1e-3


def test_the_solved_transition_refuses_what_it_does_not_model(drive):
    kw = dict(pitch_mm=(0.004, 0.004), oversampling=(2, 2), director_2d=OPTIONS)
    with pytest.raises(ValueError, match="one axis only"):
        subpixel_field(_va(), drive, np.array([[1, 2], [3, 4]]), WAVELENGTH, fringing_um=0.0, **kw)
    with pytest.raises(ValueError, match="fringing_um"):
        subpixel_field(_va(), drive, np.array([[1, 2]]), WAVELENGTH, fringing_um=1.0, **kw)
    with pytest.raises(ValueError, match="voltage_step_v"):
        subpixel_field(_va(), drive, np.array([[1, 2]]), WAVELENGTH, fringing_um=0.0, voltage_step_v=0.1, **kw)


def test_the_engine_samples_carry_the_solved_transition(drive):
    pattern = np.tile(np.array([0, 4, 8, 12]), (2, 2))
    samples = subpixel_samples(_va(), drive, pattern, WAVELENGTH, pitch_mm=(0.004, 0.004), fill_factor=0.9,
                               oversampling=(4, 2), fringing_um=0.0, n_z=16, director_2d=OPTIONS)
    assert samples.values.shape == (4, 32) and samples.form == "AA"
    assert "2D x-z Frank-Oseen director" in samples.source and len(samples.source) <= 500
    assert "saddles left to both sides" not in samples.source
    both = subpixel_samples(_va(), drive, pattern, WAVELENGTH, pitch_mm=(0.004, 0.004), fill_factor=0.9,
                            oversampling=(4, 2), fringing_um=0.0, n_z=16,
                            director_2d=Director2D(nodes_per_pixel=8, n_z=16, escapes="both"))
    assert "saddles left to both sides" in both.source and len(both.source) <= 500
    assert np.all(np.abs(samples.values) <= 1 + 1e-9)
    field = subpixel_field(_va(), drive, pattern, WAVELENGTH, pitch_mm=(0.004, 0.004), fill_factor=0.9,
                           oversampling=(4, 2), fringing_um=0.0, n_z=16, director_2d=OPTIONS)
    aa = field.jones("ORTHOGONAL")[..., 0, 0]  # the modulated axis is X (alignment azimuth 0)
    assert np.max(np.abs(samples.values - aa)) < 1e-9
