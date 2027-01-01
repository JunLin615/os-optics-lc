"""The temporal drive model (issue #13): waveforms, director dynamics, periodic steady state, phase flicker and the
frame-mean table for the engine."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from conftest import engine, engine_jones, negative_material, positive_material
from os_optics_lc import (
    Cell,
    DriveMap,
    Layer,
    Thermal,
    Waveform,
    WaveformDrive,
    at_temperature,
    director_dynamics,
    lookup_table,
    reflect,
    relaxation_time_s,
    solve_director,
    temporal_response,
    temporal_table,
)
from os_optics_lc.director import _Energy
from os_optics_lc.temporal import _Dynamics

WAVELENGTH = 633.0
GAMMA1 = 0.1  # Pa s: tau = 7.6 ms for the 3 um ECB cell below


def ecb(gamma1: float = GAMMA1, **changes) -> Cell:
    values = dict(gap_um=3.0, mode="ECB", pretilt_deg=2.0)
    values.update(changes)
    return Cell(positive_material(gamma1_pa_s=gamma1), **values)


def va(gamma1: float = GAMMA1, **changes) -> Cell:
    values = dict(gap_um=3.0, mode="VA", pretilt_deg=88.0)
    values.update(changes)
    return Cell(negative_material(gamma1_pa_s=gamma1), **values)


# --- declared inputs ------------------------------------------------------------------------------------------------


def test_material_viscosity_is_optional_validated_and_kept_by_the_thermal_model():
    assert positive_material().gamma1_pa_s is None
    assert positive_material(gamma1_pa_s=0.12).gamma1_pa_s == 0.12
    for bad in (0.0, -0.1, math.inf, math.nan):
        with pytest.raises(ValueError, match="gamma1_pa_s"):
            positive_material(gamma1_pa_s=bad)
    cell = ecb(0.12)
    warm = at_temperature(cell, Thermal(reference_c=25.0, dn_e_dt=-1e-3), 35.0)
    assert warm.material.gamma1_pa_s == 0.12  # no viscosity coefficient: declared at the temperature of use
    no_viscosity = Cell(positive_material(), gap_um=3.0)
    with pytest.raises(ValueError, match="gamma1_pa_s"):
        temporal_response(no_viscosity, Waveform.constant(2.0, 1e-3), WAVELENGTH)


def test_waveforms():
    w = Waveform.pwm(0.25, 1e-3, 4.0, 1.0, pulses=2)
    assert w.durations_s == pytest.approx((1.25e-4, 3.75e-4, 1.25e-4, 3.75e-4))
    assert w.voltages_v == (4.0, 1.0, 4.0, 1.0)
    assert w.period_s == pytest.approx(1e-3)
    assert w.mean_square_v2 == pytest.approx(0.25 * 16 + 0.75 * 1)
    assert Waveform.pwm(0.0, 1e-3, 4.0, 1.0) == Waveform.constant(1.0, 1e-3)
    assert Waveform.pwm(1.0, 1e-3, 4.0, 1.0) == Waveform.constant(4.0, 1e-3)
    for code in range(16):
        b = Waveform.bit_planes(code, 4, 2e-3, 5.0, 0.5, repeats=2)
        assert b.period_s == pytest.approx(2e-3)
        assert b.mean_square_v2 == pytest.approx(0.25 + (25 - 0.25) * code / 15)
        assert all(x != y for x, y in zip(b.voltages_v, b.voltages_v[1:]))  # neighbouring planes merged
    msb = Waveform.bit_planes(0b1010, 4, 15e-3, 5.0)
    assert msb.durations_s == pytest.approx((8e-3, 4e-3, 2e-3, 1e-3))
    assert msb.voltages_v == (5.0, 0.0, 5.0, 0.0)
    lsb = Waveform.bit_planes(0b1010, 4, 15e-3, 5.0, order="lsb_first")
    assert lsb.durations_s == pytest.approx((1e-3, 2e-3, 4e-3, 8e-3))
    assert lsb.voltages_v == (0.0, 5.0, 0.0, 5.0)
    merged = Waveform.bit_planes(0b1001, 4, 15e-3, 5.0, order="lsb_first")
    assert merged.durations_s == pytest.approx((1e-3 + 8e-3, 2e-3 + 4e-3))  # periodic: last plane joins the first
    assert merged.voltages_v == (5.0, 0.0)
    drive = WaveformDrive.bit_planes(3, 1e-3, 5.0)
    assert drive.levels == 8
    assert drive.rms_drive().voltages_v == pytest.approx([5.0 * math.sqrt(g / 7) for g in range(8)])
    assert WaveformDrive.pwm(5, 1e-3, 4.0).waveform(2) == Waveform.pwm(0.5, 1e-3, 4.0)
    for make in (lambda: Waveform((), ()), lambda: Waveform((1.0,), (1.0, 2.0)), lambda: Waveform((0.0,), (1.0,)),
                 lambda: Waveform.pwm(1.5, 1e-3, 1.0), lambda: Waveform.bit_planes(16, 4, 1e-3, 1.0),
                 lambda: WaveformDrive((Waveform.constant(1.0, 1e-3),)), lambda: drive.waveform(8)):
        with pytest.raises(ValueError):
            make()


def test_banded_hessian_is_the_dense_one():
    cell = ecb()
    profile = solve_director(cell, 2.5)
    x = profile.tilt_rad[1:-1] + 0.01 * np.sin(np.arange(profile.n_z - 1))
    energy = _Energy(cell, 2.5, profile.n_z)
    value, grad, hess, _, _ = energy.all(x)
    b_value, b_grad, diag, off, u, w = energy.banded(x)
    rebuilt = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1) - w * np.outer(u, u)
    assert b_value == value
    np.testing.assert_array_equal(b_grad, grad)
    np.testing.assert_allclose(rebuilt, hess, rtol=0, atol=1e-12 * np.max(np.abs(hess)))


# --- dynamics -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("make, rest_deg", [(lambda: ecb(pretilt_deg=0.0), 0.0), (lambda: va(pretilt_deg=90.0), 90.0)])
def test_small_angle_relaxation_time_is_analytic(make, rest_deg):
    """A small half-sine tilt about a zero pretilt relaxes at 0 V as exp(-t / tau), tau = gamma1 d^2 / (K pi^2)."""

    cell = make()
    tau = relaxation_time_s(cell)
    k = cell.material.k11_pn if cell.mode == "ECB" else cell.material.k33_pn
    assert tau == pytest.approx(GAMMA1 * 9e-12 / (k * 1e-12 * math.pi**2), rel=1e-14)
    u = np.linspace(0.0, 1.0, 129)
    amplitude = 1e-3
    initial = math.radians(rest_deg) + amplitude * np.sin(math.pi * u) * (1 if cell.mode == "ECB" else -1)
    path = director_dynamics(cell, Waveform.constant(0.0, tau), 1.5 * tau, initial=initial, step_tol=1e-9)
    mid = np.abs(path.tilt_rad[:, 64] - math.radians(rest_deg))
    late = path.times_s > 0.3 * tau
    slope = np.polyfit(path.times_s[late], np.log(mid[late]), 1)[0]
    # O(h^2) of the discrete Laplacian (5e-5 at n_z 128), O(amplitude^2) of the nonlinearity
    assert -1.0 / slope == pytest.approx(tau, rel=2e-4)


def test_small_angle_growth_above_threshold_is_analytic():
    """Above the Freedericksz threshold a small deformation of a zero-pretilt ECB cell grows as exp(t / tau_on),
    1 / tau_on = ((V / V_th)^2 - 1) / tau."""

    cell = ecb(pretilt_deg=0.0)
    tau, v_th = relaxation_time_s(cell), cell.threshold_v
    v = 1.5 * v_th
    tau_on = tau / ((v / v_th) ** 2 - 1)
    u = np.linspace(0.0, 1.0, 129)
    path = director_dynamics(cell, Waveform.constant(v, tau), 2 * tau_on, initial=1e-5 * np.sin(math.pi * u),
                             step_tol=1e-10)
    late = path.times_s > 0.5 * tau_on
    slope = np.polyfit(path.times_s[late], np.log(path.tilt_rad[late, 64]), 1)[0]
    assert 1.0 / slope == pytest.approx(tau_on, rel=1e-3)


def test_energy_falls_at_the_dissipation_rate():
    """At a constant voltage the free energy (Frank minus the co-energy) is a Lyapunov function: it falls at every
    step, and by the time integral of gamma1 integral (dt/dt)^2 dz."""

    cell = ecb()
    start = solve_director(cell, 1.5)
    path = director_dynamics(cell, Waveform.constant(3.0, 1e-3), 15e-3, initial=start, step_tol=1e-6)
    energy, power, times = path.free_energy_j_per_m2, path.dissipation_w_per_m2, path.times_s
    assert np.all(np.diff(energy) <= 1e-12 * abs(energy[0]))
    dissipated = float(np.sum(np.diff(times) * 0.5 * (power[1:] + power[:-1])))
    assert energy[0] - energy[-1] == pytest.approx(dissipated, rel=1e-5)
    # it ends at the static state of the voltage (about 11 slowest relaxation times on)
    np.testing.assert_allclose(path.tilt_rad[-1], solve_director(cell, 3.0).tilt_rad, rtol=0, atol=2e-4)


def test_a_constant_waveform_is_the_static_level():
    """0 % and 100 % duty: the periodic state is the static director of that voltage, without flicker."""

    cell = ecb()
    for duty in (0.0, 1.0):
        w = Waveform.pwm(duty, 2e-3, 3.0, 1.2)
        response = temporal_response(cell, w, WAVELENGTH)
        static = reflect(cell, WAVELENGTH, voltage_v=w.rms_v)
        assert response.flicker_pp_rad < 1e-9 and response.flicker_rms_rad < 1e-9
        assert response.mean_phase_rad == pytest.approx(static.phase_rad, abs=1e-9)
        assert response.mean_phase_rad == pytest.approx(response.quasi_static_phase_rad, abs=1e-9)
        assert response.mean_amplitude == pytest.approx(static.amplitude, abs=1e-12)
        assert response.coherent_fraction == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(response.mean_jones, static.jones_matrix, rtol=0, atol=1e-9)


def test_the_periodic_state_returns_after_one_period():
    cell = ecb()
    response = temporal_response(cell, Waveform.pwm(0.3, 1 / 240, 3.0), WAVELENGTH)
    assert response.sampling["periodic_residual_rad"] <= 1e-10
    np.testing.assert_allclose(response.tilt_rad[-1], response.tilt_rad[0], rtol=0, atol=1e-10)
    assert response.times_s[-1] == pytest.approx(1 / 240, rel=1e-12)
    assert response.phase_rad[-1] == pytest.approx(response.phase_rad[0], abs=1e-8)


def _small_ripple_prediction(cell: Cell, duty: float, period: float, v_on: float) -> float:
    """The first-order phase ripple of a fast two-level drive about the RMS director: during the on part the tilt moves
    by D (1 - D) T (f_on - f_off), the difference of the on and off rates at that director."""

    w = Waveform.pwm(duty, period, v_on)
    static = solve_director(cell, w.rms_v)
    dyn = _Dynamics(cell, static.n_z, static.tolerance)
    x = static.tilt_rad[1:-1]
    rate = [-dyn.kappa * _Energy(cell, v, static.n_z).banded(x)[1] for v in (v_on, 0.0)]
    move = duty * (1 - duty) * period * (rate[0] - rate[1])
    phases = []
    for sign in (-0.5, 0.5):
        tilt = static.tilt_rad.copy()
        tilt[1:-1] += sign * move
        phases.append(reflect(cell, WAVELENGTH, director=dataclasses.replace(static, tilt_rad=tilt)).phase_rad)
    return abs(phases[1] - phases[0])


def test_slow_response_limit_recovers_the_rms_director():
    """T << tau: the director cannot follow the ripple and settles at the equilibrium of the mean V^2 (the torque is
    linear in V^2), the RMS director; the mean phase tends to the quasi-static phase as T^2 and the ripple to its
    first-order prediction as T."""

    cell = ecb()
    static = solve_director(cell, Waveform.pwm(0.4, 1.0, 3.0).rms_v)
    previous = None
    for frequency in (4e3, 8e3, 16e3):
        response = temporal_response(cell, Waveform.pwm(0.4, 1 / frequency, 3.0), WAVELENGTH)
        tilt_error = float(np.max(np.abs(response.mean_tilt_rad - static.tilt_rad)))
        phase_error = abs(response.mean_phase_rad - response.quasi_static_phase_rad)
        predicted = _small_ripple_prediction(cell, 0.4, 1 / frequency, 3.0)
        assert response.flicker_pp_rad == pytest.approx(predicted, rel=0.003 * 4e3 / frequency)
        if previous is not None:
            assert tilt_error < previous[0] / 3.3  # second order in T
            assert phase_error < previous[1] / 3.3
        previous = (tilt_error, phase_error)
    assert previous[0] < 5e-5 and previous[1] < 5e-4


def test_fast_response_limit_is_the_two_level_switch():
    """tau << T: the phase switches between the two static phases, so its time mean is the duty-weighted mean, its RMS
    ripple |dphi| sqrt(D (1 - D)) and the mean field D exp(i phi_on) + (1 - D) exp(i phi_off)."""

    cell = ecb(gamma1=1e-4)  # tau = 7.6 us
    duty, period, v_on = 0.3, 0.05, 3.0
    response = temporal_response(cell, Waveform.pwm(duty, period, v_on), WAVELENGTH)
    on, off = (reflect(cell, WAVELENGTH, voltage_v=v).phase_rad for v in (v_on, 0.0))
    transient = 20 * relaxation_time_s(cell) / period  # the share of the period spent switching (generous)
    assert response.time_mean_phase_rad == pytest.approx(duty * on + (1 - duty) * off, abs=transient * abs(on - off))
    assert response.flicker_pp_rad == pytest.approx(abs(on - off), rel=1e-6)
    assert response.flicker_rms_rad == pytest.approx(abs(on - off) * math.sqrt(duty * (1 - duty)), rel=transient)
    mean_field = duty * np.exp(1j * on) + (1 - duty) * np.exp(1j * off)
    assert response.mean_amplitude == pytest.approx(abs(mean_field), abs=transient)
    assert response.coherent_fraction == pytest.approx(abs(mean_field) ** 2, abs=2 * transient)


def test_flicker_shrinks_as_the_frame_rate_rises():
    cell = ecb()
    responses = [temporal_response(cell, Waveform.pwm(0.5, 1 / f, 3.0), WAVELENGTH) for f in (120, 480, 1920, 7680)]
    pp = [r.flicker_pp_rad for r in responses]
    rms = [r.flicker_rms_rad for r in responses]
    coherent = [r.coherent_fraction for r in responses]
    assert all(a > b for a, b in zip(pp, pp[1:])) and all(a > b for a, b in zip(rms, rms[1:]))
    assert all(a < b for a, b in zip(coherent, coherent[1:]))
    assert pp[-2] / pp[-1] == pytest.approx(4.0, rel=0.05)  # the slow limit: ripple proportional to T
    # the same pulse energy split into four pulses per frame ripples like a four times higher frame rate
    split = temporal_response(cell, Waveform.pwm(0.5, 1 / 480, 3.0, pulses=4), WAVELENGTH)
    assert split.flicker_pp_rad == pytest.approx(pp[2], rel=1e-3)


def test_passivity_and_time_averages():
    """A frame mean of passive reflections is passive; the coherent fraction is at most 1 and equals |<R>|^2 / R_m
    where the modulus is constant (Jones)."""

    lossy = ecb(mirror_reflectance=0.8)
    jones = temporal_response(lossy, Waveform.pwm(0.5, 1 / 480, 3.0), WAVELENGTH)
    assert np.allclose(jones.amplitude, math.sqrt(0.8), rtol=0, atol=1e-14)
    assert jones.mean_amplitude <= math.sqrt(0.8)
    assert jones.coherent_fraction == pytest.approx(jones.mean_amplitude**2 / 0.8, rel=1e-12)
    covered = ecb(mirror_reflectance=0.9, cover_layers=(Layer(1.9, 0.05, "ito", extinction=0.01),), incident_index=1.52)
    berreman = temporal_response(covered, Waveform.pwm(0.5, 1 / 480, 3.0), WAVELENGTH, method="berreman")
    for r in (jones, berreman):
        assert 0 < r.coherent_fraction <= 1
        singular = np.linalg.svd(r.jones, compute_uv=False)[:, 0]
        assert np.all(singular <= 1 + 1e-12)
        assert np.linalg.svd(r.mean_jones, compute_uv=False)[0] <= float(np.max(singular)) + 1e-12


def test_the_coherent_fraction_is_at_most_one():
    """#69: the numerator is the exact mean of the log-linear element and the trapezoidal mean of its squared modulus
    bounds that element's own from above, so the ratio is at most 1 (Cauchy-Schwarz) but by rounding, which is
    clipped: a modulus that varies strongly within the steps, with or without a moving phase, cannot lift it above 1."""

    from os_optics_lc.temporal import _coherent_fraction, _log_linear_mean, _time_mean

    rng = np.random.default_rng(69)
    worst = 0.0
    for _ in range(3000):
        n = int(rng.integers(2, 12))
        times = np.concatenate([[0.0], np.cumsum(rng.uniform(0.01, 1.0, n - 1))])
        modulus = np.exp(rng.normal(0.0, float(rng.choice([1e-9, 1e-3, 0.3, 2.0])), n))
        phase = np.cumsum(rng.uniform(-1.5, 1.5, n)) * float(rng.choice([0.0, 1e-8, 1.0]))
        values = modulus * np.exp(1j * phase)
        mean, power = _log_linear_mean(times, values, phase), float(_time_mean(times, modulus**2))
        assert abs(mean) ** 2 / power <= 1 + 4e-15  # the bound itself, before the clip
        cf = _coherent_fraction(mean, power)
        assert 0 <= cf <= 1
        worst = max(worst, abs(mean) ** 2 / power)
    assert worst > 1 - 1e-9  # the near-constant cases reach the bound
    # constant level: exactly 1 at most, also where rounding would give 1 + 1e-16
    assert _coherent_fraction(complex(0.6, 0.8) * (1 + 1e-16), 1.0) == 1.0
    # a strongly absorbing cover over a lossy mirror at 60 Hz: the modulus moves within the frame
    covered = ecb(mirror_reflectance=0.5, cover_layers=(Layer(1.9, 0.3, "absorber", extinction=0.2),),
                  incident_index=1.52)
    r = temporal_response(covered, Waveform.pwm(0.5, 1 / 60, 3.0), WAVELENGTH, method="berreman")
    assert np.ptp(r.amplitude) > 0.01 * float(np.max(r.amplitude))
    assert 0 < r.coherent_fraction <= 1


def test_step_tolerance_converges():
    cell = ecb()
    w = Waveform.pwm(0.3, 1 / 240, 3.0)
    coarse, fine = (temporal_response(cell, w, WAVELENGTH, step_tol=t) for t in (1e-5, 1e-6))
    assert fine.sampling["steps"] > coarse.sampling["steps"]
    for name in ("mean_phase_rad", "flicker_pp_rad", "flicker_rms_rad", "time_mean_phase_rad"):
        assert getattr(coarse, name) == pytest.approx(getattr(fine, name), abs=5e-5)
    assert coarse.coherent_fraction == pytest.approx(fine.coherent_fraction, abs=5e-5)
    assert coarse.sampling["max_error_estimate"] <= 1e-5


def test_a_temporal_table_warns_of_a_declared_mirror_once_per_call_at_the_caller():
    # #74: temporal_table reflected through reflect() once per sample and level, and each warned. One check per call
    # now, at the caller, for temporal_response too.
    import warnings

    from os_optics_lc import Mirror, MirrorDispersionWarning

    cell = va(mirror=Mirror(substrate_index=1.37, substrate_extinction=7.62, wavelength_nm=WAVELENGTH))
    drive = WaveformDrive.bit_planes(3, 1 / 2000, 4.0, repeats=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MirrorDispersionWarning)  # at the declared wavelength nothing warns
        temporal_table(cell, drive, WAVELENGTH, levels=[0, 3])
    for call in (lambda: temporal_table(cell, drive, 532.0, levels=[0, 3, 7]),
                 lambda: temporal_response(cell, drive.waveform(3), 532.0)):
        with pytest.warns(MirrorDispersionWarning, match="used at 532 nm") as caught:
            call()
        assert [w.filename for w in caught] == [__file__]


@pytest.mark.parametrize("bad", [1.75, -0.1, np.nextafter(2.0, 0.0)])
def test_tables_reject_fractional_drive_levels(bad):
    drive = WaveformDrive.bit_planes(3, 1 / 2000, 4.0, repeats=4)
    with pytest.raises(ValueError, match="level"):
        lookup_table(va(), drive.rms_drive(), WAVELENGTH, levels=[0, bad], n_z=16)
    with pytest.raises(ValueError, match="level"):
        temporal_table(va(), drive, WAVELENGTH, levels=np.array([0, bad]), n_z=16)


def test_temporal_table_shares_the_quasi_static_branch():
    cell = va()
    drive = WaveformDrive.bit_planes(3, 1 / 2000, 4.0, repeats=4)
    table = temporal_table(cell, drive, WAVELENGTH, levels=[7.0, 0, 3, 3.0])
    static = lookup_table(cell, drive.rms_drive(), WAVELENGTH, levels=[0, 3, 7])
    np.testing.assert_array_equal(table.levels, [0, 3, 7])
    np.testing.assert_allclose(table.quasi_static.phase_rad, static.phase_rad, rtol=0, atol=0)
    # levels 0 and 7 are constant: exactly static; level 3 flickers and moves off the RMS value, on the same branch
    for row in (0, 2):
        assert table.flicker_pp_rad[row] < 1e-9
        assert table.phase_rad[row] == pytest.approx(static.phase_rad[row], abs=1e-9)
    assert 0 < table.flicker_pp_rad[1] < 0.5
    assert abs(table.phase_rad[1] - static.phase_rad[1]) < 0.2
    np.testing.assert_allclose(table.retardance_rad, table.phase_rad - table.orthogonal_phase_rad)
    assert table.sampling["cell"] is cell
    assert len(table.responses) == 3


def test_defaults_are_unchanged_by_the_temporal_model():
    """A material's viscosity enters no static result."""

    drive = DriveMap.linear(8, 0.0, 5.0)
    plain = Cell(positive_material(), gap_um=3.0)
    viscous = ecb()
    a, b = (lookup_table(c, drive, WAVELENGTH) for c in (plain, viscous))
    np.testing.assert_array_equal(a.phase_rad, b.phase_rad)
    np.testing.assert_array_equal(a.jones, b.jones)


# --- the engine handoff ---------------------------------------------------------------------------------------------


def test_subframes_preserve_flicker_power_and_average_intensities():
    from os_optics_lc.engine import iter_subframe_phase_responses

    cell = ecb()
    drive = WaveformDrive.pwm(3, 1 / 120, 3.0)
    table = temporal_table(cell, drive, WAVELENGTH, n_z=16)
    assert table.coherent_fraction[1] < 0.9
    frames = list(iter_subframe_phase_responses(cell, drive, WAVELENGTH, n_z=16, validate=False))
    times = np.array([f.time_s for f in frames])
    weights = np.array([f.weight for f in frames])
    assert 0 < times[0] < times[-1] < 1 / 120 and np.all(np.diff(times) > 0)
    assert np.all(weights > 0) and weights.sum() == pytest.approx(1.0)
    fields = np.array([[float(a) * np.exp(1j * float(p)) for a, p in
                        zip(f.response["amplitude"], f.response["phase_rad"])] for f in frames])
    # A uniform level with a flickering piston retains unit power. For [0, 1] the two diffraction orders
    # average to (1 +/- Re(conj(E_0) <E_1>)) / 2 since level 0 is constant and |E_0| = |E_1| = 1.
    assert weights @ np.abs(fields[:, 1]) ** 2 == pytest.approx(1.0, abs=1e-10)
    mean = table.amplitude * np.exp(1j * table.retardance_rad)
    np.testing.assert_allclose(weights @ fields, mean, atol=2e-9, rtol=0)
    intensity = np.abs(np.fft.fft(fields[:, :2], axis=1) / 2) ** 2
    expected = (1 + np.array([1, -1]) * (mean[0].conjugate() * mean[1]).real) / 2
    np.testing.assert_allclose(weights @ intensity, expected, atol=2e-9, rtol=0)


def test_subframes_constant_drive_and_period_guard():
    from os_optics_lc.engine import iter_subframe_phase_responses, to_frame_mean_phase_response

    drive = WaveformDrive((Waveform.constant(0.0, 1e-3), Waveform.constant(3.0, 1e-3)))
    mean = to_frame_mean_phase_response(ecb(), drive, WAVELENGTH, n_z=16, validate=False)
    for frame in iter_subframe_phase_responses(ecb(), drive, WAVELENGTH, n_z=16, validate=False):
        for key in ("amplitude", "phase_rad"):
            assert frame.response[key] == mean[key]
        assert "weight" not in frame.response and "time_s" not in frame.response
    mixed = WaveformDrive((drive.waveforms[0], Waveform.constant(3.0, 2e-3)))
    with pytest.raises(ValueError, match="common waveform period"):
        next(iter_subframe_phase_responses(ecb(), mixed, WAVELENGTH, validate=False))


@engine
def test_engine_focal_plane_keeps_flickering_piston_power():
    """A phase piston changes the coherent field but leaves the entire irradiance map unchanged (#83)."""
    from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1
    from os_optics.results.modulator_field import IncidentBeam, modulator_field
    from os_optics_lc.engine import iter_subframe_phase_responses, to_frame_mean_phase_response, to_modulator_model

    cell = ecb()
    drive = WaveformDrive.pwm(3, 1 / 480, 3.0)
    model = to_modulator_model(cell, DriveMap.linear(3, 0.0, 3.0), [WAVELENGTH], pixel_count=(1, 1),
                               pitch_mm=(0.008, 0.008), fill_factor=1.0, n_z=16)
    beam = IncidentBeam(position_mm=(0, 0), direction=(0, 0, -1), radius_mm=(1.0, 1.0),
                        axis_x=(1, 0, 0), wavelength_nm=WAVELENGTH, jones=(1, 0), power_w=0.001)
    request = {"output": {"kind": "FOURIER_LENS", "focal_length_mm": 10, "half_extent_mm": 0.5, "samples": 3}}

    def irradiance(response, level):
        device = ModulatorModelV1.model_validate(dict(model, phase_responses=[response]))
        result = modulator_field(device, level, "LEVELS", [beam], request)
        return result.arrays["relative_irradiance_per_mm2"]

    # The zero-drive level is static. The middle level switches at 50% duty.
    mean = to_frame_mean_phase_response(cell, drive, WAVELENGTH, n_z=16)
    reference = irradiance(mean, 0)
    assert 0 < irradiance(mean, 1)[1, 1] < 0.99 * reference[1, 1]
    averaged = sum(frame.weight * irradiance(frame.response, 1)
                   for frame in iter_subframe_phase_responses(cell, drive, WAVELENGTH, n_z=16))
    np.testing.assert_allclose(averaged, reference, rtol=1e-9, atol=0)


@engine
def test_subframe_uses_an_ordinary_engine_table():
    from os_optics_lc.engine import iter_subframe_phase_responses

    frame = next(iter_subframe_phase_responses(ecb(), WaveformDrive.pwm(3, 1 / 120, 3.0), WAVELENGTH, n_z=16))
    assert frame.response["kind"] == "TABLE" and len(frame.response["phase_rad"]) == 3


@engine
def test_frame_mean_response_of_constant_waveforms_is_the_static_table():
    from os_optics_lc.engine import to_frame_mean_phase_response, to_phase_response

    cell = ecb()
    rms = DriveMap.table([0.0, 1.5, 3.0, 5.0])
    drive = WaveformDrive(tuple(Waveform.constant(v, 1e-3) for v in rms.voltages_v))
    frame = to_frame_mean_phase_response(cell, drive, WAVELENGTH)
    static = to_phase_response(cell, rms, WAVELENGTH)
    assert frame["phase_rad"] == static["phase_rad"]
    assert frame["amplitude"] == static["amplitude"]
    assert "frame-mean field" in frame["source"] and "gamma1 0.1 Pa s" in frame["source"]
    with pytest.raises(ValueError, match="WaveformDrive"):
        to_frame_mean_phase_response(cell, rms, WAVELENGTH)


@engine
def test_frame_mean_response_carries_the_flicker_loss():
    from os_optics_lc.engine import to_frame_mean_phase_response

    cell = ecb()
    drive = WaveformDrive.pwm(3, 1 / 120, 3.0)
    payload = to_frame_mean_phase_response(cell, drive, WAVELENGTH)
    table = temporal_table(cell, drive, WAVELENGTH)
    amplitude = [float(a) for a in payload["amplitude"]]
    np.testing.assert_allclose(amplitude, table.amplitude, rtol=0, atol=1e-9)
    np.testing.assert_allclose([float(p) for p in payload["phase_rad"]], table.retardance_rad, rtol=0, atol=1e-9)
    assert amplitude[0] == pytest.approx(1.0) and amplitude[-1] == pytest.approx(1.0)
    assert min(amplitude[1:-1]) < 0.9  # 120 Hz single-pulse PWM flickers by radians
    assert "flicker up to" in payload["source"] and len(payload["source"]) <= 500


@engine_jones
def test_frame_mean_response_with_coupling():
    from os_optics_lc.engine import to_frame_mean_phase_response

    cell = ecb(mirror_reflectance=0.9)
    drive = WaveformDrive.pwm(3, 1 / 960, 3.0)
    payload = to_frame_mean_phase_response(cell, drive, WAVELENGTH, coupling="include")
    assert len(payload["orthogonal_amplitude"]) == 3
    omit = to_frame_mean_phase_response(cell, drive, WAVELENGTH)
    assert payload["phase_rad"] == omit["phase_rad"]
