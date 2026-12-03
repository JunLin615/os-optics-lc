"""Director solver: Freedericksz threshold, the exact one-constant solution, field self-consistency."""

import math

import numpy as np
import pytest
from scipy.special import ellipk

from os_optics_lc import EPSILON_0, Cell, discrete_threshold_v, solve_director

from conftest import negative_material, positive_material


@pytest.mark.parametrize(
    "cell",
    [
        Cell(positive_material(), 3.0, "ECB", 0.0),
        Cell(negative_material(), 3.0, "VA", 90.0),
    ],
    ids=["ECB-K11", "VA-K33"],
)
def test_discrete_threshold_is_the_analytic_freedericksz_threshold(cell):
    # Vth = pi sqrt(K / (eps0 |delta_eps|)), K = K11 (ECB splay) or K33 (VA bend); second-order grid error.
    assert discrete_threshold_v(cell) == pytest.approx(cell.threshold_v, rel=2e-4)
    assert discrete_threshold_v(cell, n_z=512) == pytest.approx(cell.threshold_v, rel=1e-5)


@pytest.mark.parametrize(
    "cell", [Cell(positive_material(), 3.0, "ECB", 0.0), Cell(negative_material(), 3.0, "VA", 90.0)],
    ids=["ECB", "VA"],
)
def test_nonlinear_solution_deforms_only_above_the_threshold(cell):
    below = solve_director(cell, 0.98 * cell.threshold_v)
    above = solve_director(cell, 1.02 * cell.threshold_v)
    assert below.max_deviation_rad < 1e-8
    assert above.max_deviation_rad > 0.05
    for profile in (below, above):
        assert profile.converged and profile.residual < profile.tolerance


def test_one_constant_weak_anisotropy_matches_the_elliptic_integral():
    # K11 = K33 and delta_eps << eps_perp (uniform field): V / Vth = (2 / pi) K(m = sin^2 theta_max).
    cell = Cell(positive_material(k11_pn=10.0, k33_pn=10.0, eps_par=10.001, eps_perp=10.0), 4.0, "ECB", 0.0)
    for ratio in (1.1, 1.5, 3.0):
        profile = solve_director(cell, ratio * cell.threshold_v, n_z=256)
        theta_max = float(np.max(profile.tilt_rad))
        assert 2 / math.pi * ellipk(math.sin(theta_max) ** 2) == pytest.approx(ratio, rel=2e-4)


def test_field_is_self_consistent(ecb_cell):
    profile = solve_director(ecb_cell, 3.0)
    h = ecb_cell.gap_um / profile.n_z
    # The field integrates to the applied voltage and D = eps0 eps_zz E is uniform (no free charge).
    assert float(np.sum(profile.field_v_per_um) * h) == pytest.approx(3.0, rel=1e-12)
    mat = ecb_cell.material
    eps_zz = mat.eps_perp + mat.delta_eps * np.sin(profile.tilt_mid_rad) ** 2
    displacement = EPSILON_0 * eps_zz * profile.field_v_per_um
    assert np.ptp(displacement) < 1e-12 * np.max(displacement)
    # The field is weakest where the permittivity is largest (the reoriented middle of a positive cell).
    assert profile.field_v_per_um[profile.n_z // 2] < profile.field_v_per_um[0]


def test_profiles_are_symmetric_and_pinned(ecb_cell, va_cell):
    for cell, sign in ((ecb_cell, 1), (va_cell, -1)):
        profile = solve_director(cell, 4.0)
        pretilt = math.radians(cell.pretilt_deg)
        assert profile.tilt_rad[0] == profile.tilt_rad[-1] == pretilt
        assert np.allclose(profile.tilt_rad, profile.tilt_rad[::-1], atol=1e-9)
        mid = profile.tilt_rad[profile.n_z // 2]
        assert sign * (mid - pretilt) > 0.5  # ECB tilts up, VA tilts down
        assert 0 <= mid <= math.pi / 2


def test_profile_in_reduced_coordinate_is_gap_independent(ecb_cell):
    import dataclasses

    thick = dataclasses.replace(ecb_cell, gap_um=6.0)
    a, b = solve_director(ecb_cell, 2.5), solve_director(thick, 2.5)
    assert np.allclose(a.tilt_rad, b.tilt_rad, atol=1e-10)
    assert np.allclose(a.with_gap(6.0).field_v_per_um, b.field_v_per_um, rtol=1e-9)


def test_continuation_seed_gives_the_same_state(ecb_cell):
    low = solve_director(ecb_cell, 2.0)
    seeded = solve_director(ecb_cell, 2.2, initial=low)
    fresh = solve_director(ecb_cell, 2.2)
    assert np.allclose(seeded.tilt_rad, fresh.tilt_rad, atol=1e-9)
    with pytest.raises(ValueError):
        solve_director(ecb_cell, 2.2, initial=np.zeros(5))
    with pytest.raises(ValueError):
        solve_director(ecb_cell, -1.0)


#: A stiff material: large bend constant and dielectric anisotropy (strong gradients, a high roundoff floor).
STIFF = positive_material(k33_pn=40.0, eps_par=30.0)


@pytest.mark.parametrize(
    "cell",
    [Cell(positive_material(), 3.0, "ECB", 2.0), Cell(STIFF, 3.0, "ECB", 1.0), Cell(negative_material(), 3.0, "VA", 88.0)],
    ids=["ECB", "ECB-stiff", "VA"],
)
def test_fine_grids_converge_and_refine_at_second_order(cell):
    # The residual's roundoff floor grows as eps n_z^2 (1.5e-10 at n_z = 512, above the default tol); the Newton-step
    # test still converges, and the solutions are accurate: the grid error falls as 1 / n_z^2. With the n_z = 1024 solve
    # as reference, e(n) = C (1/n^2 - 1/1024^2) gives the ratios e(128)/e(256) = 63/15 and e(256)/e(512) = 15/3.
    profiles = {n: solve_director(cell, 3.0, n_z=n) for n in (128, 256, 512, 1024)}
    for profile in profiles.values():
        assert profile.converged and profile.step_rad <= 1e-10
    reference = profiles[1024].tilt_rad[::8]
    error = {n: float(np.max(np.abs(profiles[n].tilt_rad[:: n // 128] - reference))) for n in (128, 256, 512)}
    assert error[128] / error[256] == pytest.approx(63 / 15, rel=0.05)
    assert error[256] / error[512] == pytest.approx(15 / 3, rel=0.05)


@pytest.mark.parametrize("n_z", [384, 512])
def test_a_stiff_material_converges_on_fine_grids_at_every_voltage(n_z):
    cell = Cell(STIFF, 3.0, "ECB", 1.0)
    previous = None
    for voltage in (1.01 * cell.threshold_v, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0):
        profile = solve_director(cell, voltage, n_z=n_z)
        assert profile.converged and profile.step_rad <= 1e-10
        assert 0 <= float(np.min(profile.tilt_rad)) and float(np.max(profile.tilt_rad)) <= math.pi / 2
        # the polished state is the discrete minimizer to roundoff, whatever the seed
        seeded = solve_director(cell, voltage, n_z=n_z, initial=previous)
        assert np.max(np.abs(seeded.tilt_rad - profile.tilt_rad)) < 1e-12
        previous = seeded


def test_the_reported_scenario_converges_at_n_z_512(ecb_cell):
    # Formerly: RuntimeError, residual 1.485e-10 > tol 1.0e-10 after 400 iterations.
    profile = solve_director(ecb_cell, 3.0, n_z=512)
    assert profile.converged and profile.iterations < 40
    assert profile.step_rad <= profile.tolerance / 8 or profile.residual < 1e-9
    assert profile.with_gap(6.0).step_rad == profile.step_rad


def test_an_unreachable_tolerance_still_raises(ecb_cell):
    with pytest.raises(RuntimeError, match="Newton step"):
        solve_director(ecb_cell, 3.0, n_z=512, tol=1e-30)
