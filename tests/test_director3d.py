"""The 3D (x-y-z) director of a doubly periodic tile of pixels (issue #10): x-y patterns.

Physics and numerics checks: a pattern uniform along y is the 2D row (the same discrete functional, with the azimuth
held or, where the row's fixed azimuth is not exact, freed); a uniform tile is the 1D cell; a pattern rotated by 90 deg
with its alignment gives the rotated solution; the solution converges with the grid; the analytic gradient and Hessian
are the functional's; the minimum check agrees with a dense eigensolve and every direction raises the functional. The
twisted-column optics, then the solved x-y transition through :func:`subpixel_field` and the engine export."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from conftest import negative_material, positive_material

from os_optics_lc import (
    Cell,
    Director2D,
    Director3D,
    DriveMap,
    director3d,
    lookup_table,
    reflect,
    solve_director,
    solve_director_row,
    solve_director_tile,
    subpixel_field,
    tile_response,
)
from os_optics_lc.director import DirectorProfile
from os_optics_lc.director2d import _dense_hessian, _reduced_hessian, _stability
from os_optics_lc.director3d import _Tile
from os_optics_lc.engine import subpixel_samples

#: Several grids here are coarser than an electrode gap on purpose (the 2D row's, or the defaults' fill factor): the
#: gap then has no effect, as the warning says.
pytestmark = pytest.mark.filterwarnings("ignore::os_optics_lc.UnresolvedGapWarning")

WAVELENGTH = 633.0
PITCH = 3.74
K22 = 7.0
#: How closely the tile reproduces the row and the 1D cell (rad): both solvers' tolerances.
MATCH_TOL = 1e-8


def _va(**changes) -> Cell:
    return Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, **changes)


def _ecb(**changes) -> Cell:
    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, **changes)


def _row_and_tile(cell, volts, azimuth, **grid):
    row = solve_director_row(cell, volts, pitch_um=PITCH, electrode_gap_um=0.8, k22_pn=K22, **grid)
    tile = solve_director_tile(cell, np.array([volts]), pitch_um=PITCH, electrode_gap_um=0.8, k22_pn=K22,
                               azimuth=azimuth, **grid)
    width = len(tile.y_um) * (PITCH / grid["nodes_per_pixel"]) / cell.gap_um  # reduced, the row's energy is per length
    return row, tile, width


GRID = {"nodes_per_pixel": 6, "n_z": 12}
ROW = [1.5, 3.5, 2.5]


# ----------------------------------------------------------------------------------- 1. a pattern uniform along y


@pytest.mark.parametrize("cell, azimuth", [(_ecb(), "free"), (_ecb(), "fixed"), (_ecb(alignment_azimuth_deg=30.0),
                                                                                    "fixed"), (_va(), "fixed")],
                         ids=["ECB-along-axis-free", "ECB-fixed", "ECB-off-axis-fixed", "VA-fixed"])
def test_a_pattern_uniform_along_y_is_the_row(cell, azimuth):
    # The same grid: for phi = 0 the tile's discrete functional is the row's times the tile's width, column by column,
    # so the tile returns the row's tilt, potential and energy. Along the axis (alignment azimuth 0) phi = 0 is an
    # exact equilibrium of the full director (y -> -y maps the problem to itself) and, for this ECB row, a minimum:
    # the free solve keeps it. Held fixed, an off-axis alignment gives the row's constrained answer as well.
    row, tile, width = _row_and_tile(cell, ROW, azimuth, **GRID)
    assert tile.converged and tile.min_eigenvalue > 0
    assert np.max(np.abs(tile.phi_rad)) < MATCH_TOL
    assert np.max(np.abs(tile.theta_rad - row.tilt_rad[:, None, :])) < MATCH_TOL
    assert np.max(np.abs(tile.potential_v - row.potential_v[:, None, :])) < MATCH_TOL
    assert tile.energy / width == pytest.approx(row.energy, rel=1e-10)
    for s in (-4.0, -0.3, 2.9):  # the local-column optics: the same profile, the same reflection
        a = reflect(cell, WAVELENGTH, director=tile.profile_at(s, 1.1))
        b = reflect(cell, WAVELENGTH, director=row.profile_at(s))
        assert np.max(np.abs(a.jones_matrix - b.jones_matrix)) < MATCH_TOL


def test_off_axis_the_free_azimuth_twists_below_the_rows_constrained_answer():
    # Alignment 30 deg off the pattern axis: the row holds phi = 0, which is not an equilibrium of the full director
    # (the tilt's lateral gradient and the fringing field E_x both torque the azimuth: the phi-gradient of the
    # functional at the row's state is not zero). The free tile relaxes it: still uniform along y, twisted (phi up to
    # 37.5 deg in this row), lower in energy by the twist the row cannot represent (G / (K11 d) per unit length: 0.813
    # of 90.6). The expected difference is therefore not a tolerance: it is this relaxation.
    cell = _ecb(alignment_azimuth_deg=30.0)
    row, tile, width = _row_and_tile(cell, ROW, "free", **GRID)
    functional = _Tile(cell, len(tile.x_um), len(tile.y_um), tile.n_z, PITCH / 6 / 3.0, PITCH / 6 / 3.0, K22, "free")
    at_row = np.stack([np.broadcast_to(row.tilt_rad[:, None, :], tile.theta_rad.shape).ravel(),
                       np.zeros(tile.theta_rad.size)], axis=1).ravel()
    grad = functional.state(at_row[functional.free], tile.bottom_v.ravel(), hessian=False)["grad"]
    on_phi = functional.free % 2 == 1
    assert functional.residual(grad[~on_phi]) < 1e-6  # stationary in the tilt (the row's own equilibrium)
    assert functional.residual(grad[on_phi]) > 1.0  # but not in the azimuth
    assert tile.min_eigenvalue > 0
    assert np.ptp(tile.theta_rad, axis=1).max() < MATCH_TOL and np.ptp(tile.phi_rad, axis=1).max() < MATCH_TOL
    assert np.degrees(np.max(np.abs(tile.phi_rad))) == pytest.approx(37.47, abs=0.05)
    assert row.energy - tile.energy / width == pytest.approx(0.813, abs=0.002)


def test_along_the_axis_a_va_rows_fixed_azimuth_can_be_a_saddle_of_the_full_director():
    # VA, alignment along the axis, 1 / 3 / 2 V: phi = 0 is an exact equilibrium, and the row's minimum within it, but
    # the full director's Hessian there has a negative eigenvalue (the negative-anisotropy director escapes the field
    # by turning out of the x-z plane). The free tile leaves that saddle for a twisted minimum, uniform along y (phi up
    # to 46.4 deg) and lower in energy (0.321 of 26.7 per unit length).
    cell = _va()
    volts = [1.0, 3.0, 2.0]
    row, tile, width = _row_and_tile(cell, volts, "free", **GRID)
    functional = _Tile(cell, len(tile.x_um), len(tile.y_um), tile.n_z, PITCH / 6 / 3.0, PITCH / 6 / 3.0, K22, "free")
    at_row = np.stack([np.broadcast_to(row.tilt_rad[:, None, :], tile.theta_rad.shape).ravel(),
                       np.zeros(tile.theta_rad.size)], axis=1).ravel()
    st = functional.state(at_row[functional.free], tile.bottom_v.ravel())
    assert functional.residual(st["grad"]) < 1e-6
    smallest, _, negatives = _stability(st, functional.beta, functional.eigen_scale)
    assert negatives >= 1 and smallest < 0 and row.min_eigenvalue > 0
    assert tile.min_eigenvalue > 0 and np.max(np.abs(tile.phi_rad)) > 0.5
    assert np.ptp(tile.phi_rad, axis=1).max() < MATCH_TOL
    assert row.energy - tile.energy / width == pytest.approx(0.321, abs=0.002)


# ------------------------------------------------------------------------------------------------ 2. a uniform tile


@pytest.mark.parametrize("cell", [_va(), _ecb(alignment_azimuth_deg=30.0)], ids=["VA", "ECB-off-axis"])
def test_a_uniform_tile_is_the_1d_cell(cell):
    # Every pixel at 3 V, gaps in both axes, started from a tilt and an azimuth modulated along x and y: the tile
    # returns the 1D solver's profile on the same n_z in every column, with no twist, and its reflection.
    n_z, nodes = 8, 3
    reference = solve_director(cell, 3.0, n_z=n_z)
    n = 2 * nodes
    sx = np.sin(2 * math.pi * np.arange(n) / n)
    bump = np.sin(math.pi * reference.u)
    theta = reference.tilt_rad[None, None, :] + 0.1 * sx[:, None, None] * sx[None, :, None] * bump
    phi = 0.2 * sx[:, None, None] * np.cos(2 * math.pi * np.arange(n) / n)[None, :, None] * bump
    tile = solve_director_tile(cell, np.full((2, 2), 3.0), pitch_um=PITCH, k22_pn=K22, electrode_gap_um=(1.0, 0.8),
                               nodes_per_pixel=nodes, n_z=n_z, initial=(theta, phi))
    assert tile.converged and tile.residual < 1e-9 and tile.min_eigenvalue > 0
    assert np.max(np.abs(tile.theta_rad - reference.tilt_rad)) < MATCH_TOL
    assert np.max(np.abs(tile.phi_rad)) < MATCH_TOL
    a = reflect(cell, WAVELENGTH, director=tile.profile_at(0.4, -1.3))
    b = reflect(cell, WAVELENGTH, director=reference)
    assert abs(a.retardance_rad - b.retardance_rad) < MATCH_TOL


# ------------------------------------------------------------------------------------------------ 3. symmetry


def test_a_pattern_rotated_by_90_deg_with_its_alignment_gives_the_rotated_solution():
    # Square pixels, equal gaps: rotating the pattern and the alignment by +90 deg about +Z maps the discrete problem
    # to itself, node (ix, iy) to (n - 1 - iy, ix); (theta, phi) are taken in the alignment's frame, so they move
    # unchanged. An asymmetric 3 x 3 pattern and an alignment at 20 deg (no other symmetry to hide behind).
    volts = np.array([[1.0, 2.5, 4.0], [3.0, 1.5, 2.0], [4.5, 2.0, 3.5]])
    grid = {"pitch_um": PITCH, "k22_pn": K22, "electrode_gap_um": 0.8, "nodes_per_pixel": 3, "n_z": 8}
    tile = solve_director_tile(_ecb(alignment_azimuth_deg=20.0), volts, **grid)
    turned = solve_director_tile(_ecb(alignment_azimuth_deg=110.0), np.rot90(volts), **grid)
    assert np.max(np.abs(turned.theta_rad - np.rot90(tile.theta_rad, 1, axes=(0, 1)))) < MATCH_TOL
    assert np.max(np.abs(turned.phi_rad - np.rot90(tile.phi_rad, 1, axes=(0, 1)))) < MATCH_TOL
    assert turned.energy == pytest.approx(tile.energy, rel=1e-12)
    assert np.max(np.abs(tile.phi_rad)) > 0.05  # the director does twist in this pattern
    # the director vector itself rotates: n'(R r) = R n(r)
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.max(np.abs(turned.director() - np.rot90(tile.director() @ rot.T, 1, axes=(0, 1)))) < MATCH_TOL


# ------------------------------------------------------------------------------------------------ 4. grid convergence


def test_the_tile_converges_with_the_grid():
    # A checkerboard tile (2.0 / 2.8 V ECB, alignment 20 deg, a 1.3 um gap that every grid resolves): the retardance
    # at four points (a pixel centre, the corner where four pixels meet, an edge centre, between them) changes less
    # with each refinement (3, 4, 6 nodes per pixel with n_z 6, 8, 12): RMS 0.165 rad, then 0.043.
    cell = _ecb(alignment_azimuth_deg=20.0)
    points = [(-1.87, 1.87), (0.0, 0.0), (0.0, 1.87), (-0.9, 0.9)]
    values = []
    for nodes, n_z in ((3, 6), (4, 8), (6, 12)):
        tile = solve_director_tile(cell, np.array([[2.0, 2.8], [2.8, 2.0]]), pitch_um=PITCH, k22_pn=K22,
                                   electrode_gap_um=1.3, nodes_per_pixel=nodes, n_z=n_z)
        values.append([reflect(cell, WAVELENGTH, director=tile.profile_at(x, y)).retardance_rad for x, y in points])
    values = np.array(values)
    first, second = (float(np.sqrt(np.mean(np.diff(values, axis=0)[i] ** 2))) for i in range(2))
    assert second < 0.5 * first
    assert second < 0.06


# ------------------------------------------------------------------------------------------------ 5. the minimum check


def test_the_minimum_check_agrees_with_a_dense_eigensolve_and_every_direction_raises_the_functional():
    cell = _ecb(alignment_azimuth_deg=20.0)
    volts = np.array([[1.5, 3.5], [2.5, 1.0]])
    tile = solve_director_tile(cell, volts, pitch_um=PITCH, k22_pn=K22, electrode_gap_um=0.5, nodes_per_pixel=2, n_z=6)
    functional = _Tile(cell, len(tile.x_um), len(tile.y_um), tile.n_z, PITCH / 2 / 3.0, PITCH / 2 / 3.0, K22, "free")
    angles = np.stack([tile.theta_rad.ravel(), tile.phi_rad.ravel()], axis=1).ravel()[functional.free]
    st = functional.state(angles, tile.bottom_v.ravel())
    dense = np.linalg.eigvalsh(_dense_hessian(st, functional.beta))
    assert tile.min_eigenvalue == pytest.approx(dense[0] / functional.eigen_scale, rel=1e-6)
    assert dense[0] > 0
    # the potential solves the discrete Gauss law, and random directions raise G quadratically (0.5 v^T H v)
    a = st["A"]
    assert np.max(np.abs(a @ st["phi"][functional.inner] + _boundary_rhs(functional, st))) < 1e-9
    rng = np.random.default_rng(10)
    hessian = _reduced_hessian(st, functional.beta)
    for _ in range(5):
        v = rng.standard_normal(angles.size)
        v /= np.linalg.norm(v)
        for eps in (1e-3, 1e-4):
            rise = functional.state(angles + eps * v, tile.bottom_v.ravel(), hessian=False)["value"] - st["value"]
            assert rise > 0
            assert rise == pytest.approx(0.5 * eps**2 * float(v @ (hessian @ v)), rel=2e-2)


def _boundary_rhs(functional: _Tile, st: dict) -> np.ndarray:
    a_full = functional.electric(st["theta"], np.zeros(functional.size), hessian=False, only_matrix=True)[4].tocsr()
    return a_full[functional.inner][:, functional.outer] @ st["phi"][functional.outer]


def test_a_saddle_is_left_and_a_state_at_the_charts_singular_direction_raises(monkeypatch):
    # The VA row's fixed-azimuth state is a saddle of the full director (above): started there, the solve leaves it
    # along its unstable mode for a minimum. A state that comes within CHART_MARGIN_DEG of n = +-b raises.
    cell = _va()
    row = solve_director_row(cell, [1.0, 3.0, 2.0], pitch_um=PITCH, electrode_gap_um=0.5, k22_pn=K22, **GRID)
    theta = np.broadcast_to(row.tilt_rad[:, None, :], (18, 6, 13))
    tile = solve_director_tile(cell, np.array([[1.0, 3.0, 2.0]]), pitch_um=PITCH, electrode_gap_um=0.5, k22_pn=K22,
                               initial=(theta, np.zeros_like(theta)), **GRID)
    assert tile.min_eigenvalue > 0 and np.max(np.abs(tile.phi_rad)) > 0.5
    monkeypatch.setattr(director3d, "CHART_MARGIN_DEG", 89.0)
    with pytest.raises(RuntimeError, match="chart is singular"):
        solve_director_tile(cell, np.array([[1.0, 3.0, 2.0]]), pitch_um=PITCH, electrode_gap_um=0.5, k22_pn=K22,
                            initial=(theta, np.zeros_like(theta)), **GRID)


def test_an_exactly_singular_newton_system_is_left_to_the_damping():
    # Where GMRES does not converge and the fresh factor is exactly singular, the Krylov solver gives None, as the
    # exact factor does, so the Newton loop damps the step instead of raising.
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    from os_optics_lc.director2d import _newton_solve
    from os_optics_lc.director3d import _Krylov

    class Stub:
        _preconditioner = splu(sp.identity(3, format="csc"))

        def _factor(self, kkt):
            return None

    singular = sp.csc_matrix(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    solver = _Krylov(singular, Stub())
    assert solver.solve(np.array([1.0, 1.0, 1.0])) is None
    assert _newton_solve(solver, np.array([1.0, 1.0])) is None


# ------------------------------------------------------------------------------------------------ 6. derivatives


@pytest.mark.parametrize("azimuth", ["free", "fixed"])
def test_the_analytic_gradient_and_hessian_are_the_functionals(azimuth):
    # A random state on a small tile (alignment 30 deg, every K term and the off-diagonal blocks active): central
    # differences of G against the gradient, and of the gradient against the reduced Hessian (B + beta C A^-1 C^T).
    cell = _ecb(alignment_azimuth_deg=30.0)
    functional = _Tile(cell, 4, 3, 6, 0.4, 0.5, K22, azimuth)
    rng = np.random.default_rng(1)
    x = functional.boundary[functional.free] + 0.3 * rng.standard_normal(functional.free.size)
    x += np.where(functional.free % 2 == 0, 0.5, 0.0)
    bottom = rng.uniform(0.0, 4.0, 12)
    st = functional.state(x, bottom)
    eps = 1e-6
    for i in rng.choice(x.size, 12, replace=False):
        e = np.zeros_like(x)
        e[i] = eps
        difference = (functional.state(x + e, bottom, hessian=False)["value"]
                      - functional.state(x - e, bottom, hessian=False)["value"]) / (2 * eps)
        assert difference == pytest.approx(st["grad"][i], rel=1e-6, abs=1e-9)
    v = rng.standard_normal(x.size)
    hv = _reduced_hessian(st, functional.beta) @ v
    difference = (functional.state(x + eps * v, bottom, hessian=False)["grad"]
                  - functional.state(x - eps * v, bottom, hessian=False)["grad"]) / (2 * eps)
    assert np.max(np.abs(hv - difference)) < 1e-7 * np.max(np.abs(hv))


def test_arguments_are_checked():
    kw = {"pitch_um": PITCH, "k22_pn": K22}
    with pytest.raises(ValueError, match="row.*column"):
        solve_director_tile(_va(), [1.0, 2.0], **kw)
    with pytest.raises(ValueError, match="k22_pn"):
        solve_director_tile(_va(), [[1.0]], pitch_um=PITCH, k22_pn=None)
    with pytest.raises(ValueError, match="electrode_gap_um"):
        solve_director_tile(_va(), [[1.0]], electrode_gap_um=(0.1, 4.0), **kw)
    with pytest.raises(ValueError, match="azimuth"):
        solve_director_tile(_va(), [[1.0]], azimuth="twist", **kw)
    with pytest.raises(ValueError, match="k22_pn"):
        Director3D(k22_pn=-1.0)
    with pytest.raises(ValueError, match="boundary"):
        Director3D(k22_pn=K22, boundary="open")


# ------------------------------------------------------------------------------------------------ optics


def test_a_twisted_column_reflects_through_both_methods():
    cell = _ecb(alignment_azimuth_deg=10.0)
    base = solve_director(cell, 2.5, n_z=64)
    # a constant azimuth profile is the untwisted column
    flat = dataclasses.replace(base, azimuth_profile_deg=np.full(base.u.size, 10.0))
    for method in ("jones", "berreman"):
        a, b = reflect(cell, WAVELENGTH, director=flat, method=method), reflect(cell, WAVELENGTH, director=base,
                                                                                method=method)
        assert np.max(np.abs(a.jones_matrix - b.jones_matrix)) < 1e-12
    # A twist of 40 deg across the gap: the Jones round trip (no internal reflections) and the Berreman one differ by
    # the interface ripple only, as for untwisted columns, which a weakly birefringent nematic makes small (n_e - n_o
    # = 0.005: the extraordinary index step at the n_o-matched top reflects r = 0.0017) while the twist still turns
    # light into the orthogonal polarization (a cross term of 0.029, 18 r). The twisted Jones matrix is symmetric
    # (reciprocity) and unitary (lossless).
    weak = Cell(positive_material(n_e=dataclasses.replace(positive_material().n_o, a=1.505)), gap_um=3.0, mode="ECB",
                pretilt_deg=2.0, alignment_azimuth_deg=10.0)
    for material_cell in (weak, cell):
        profile = solve_director(material_cell, 2.5, n_z=64)
        twisted = dataclasses.replace(profile, azimuth_profile_deg=10.0 + 40.0 * profile.u)
        j = reflect(material_cell, WAVELENGTH, director=twisted, method="jones")
        b = reflect(material_cell, WAVELENGTH, director=twisted, method="berreman")
        n_o, n_e = material_cell.material.indices(WAVELENGTH)
        r = (n_e - n_o) / (n_e + n_o)
        assert np.max(np.abs(j.jones_matrix - b.jones_matrix)) <= 1.5 * r
        assert abs(j.cross_amplitude - b.cross_amplitude) <= 1.5 * r
        assert j.cross_amplitude > (10 * r if material_cell is weak else 0.3)
        assert np.max(np.abs(j.jones_matrix - j.jones_matrix.T)) < 1e-12
        assert np.allclose(j.jones_matrix.conj().T @ j.jones_matrix, np.eye(2), atol=1e-12)
    assert twisted.with_gap(4.0).azimuth_profile_deg is twisted.azimuth_profile_deg


def _alignment_frame(jones: np.ndarray, alignment_azimuth_deg: float) -> np.ndarray:
    a = math.radians(alignment_azimuth_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return rot.T @ jones @ rot


def _fourier_power(element: np.ndarray, x_um, y_um, period_um, mx: int, my: int) -> float:
    kx = np.exp(-2j * math.pi * mx * (x_um - x_um[0]) / period_um[0])
    ky = np.exp(-2j * math.pi * my * (y_um - y_um[0]) / period_um[1])
    return float(abs(np.mean(element * kx[:, None] * ky[None, :])) ** 2)


def test_the_tiles_orders_hold_its_power():
    # A lossless cell on an ideal mirror: the doubly periodic orders of the a->a element sum to its mean power
    # (Parseval), below 1 where the twist converts light to the orthogonal polarization, and with the a->b orders they
    # hold all of it.
    tile = solve_director_tile(_ecb(alignment_azimuth_deg=20.0), np.array([[1.5, 3.5], [3.0, 2.0]]), pitch_um=PITCH,
                               k22_pn=K22, electrode_gap_um=0.8, nodes_per_pixel=3, n_z=8)
    response = tile_response(tile, WAVELENGTH)
    n_x, n_y = response.amplitude.shape
    total = sum(response.order_efficiency(mx, my) for mx in range(n_x) for my in range(n_y))
    turned = sum(response.order_efficiency(mx, my, output="b") for mx in range(n_x) for my in range(n_y))
    assert total == pytest.approx(float(np.mean(response.amplitude ** 2)), rel=1e-12)
    assert total < 1.0 - 1e-4 and turned > 1e-4
    assert total + turned == pytest.approx(1.0, abs=1e-12)
    cross = np.abs(response.jones[..., 0, 1])
    assert np.max(cross) > 1e-3
    with pytest.raises(ValueError, match="output"):
        response.order_efficiency(0, 0, output="x")


@pytest.mark.parametrize("cell, volts", [(_va(), [[1.0, 4.0], [4.0, 1.0]]),
                                         (_ecb(alignment_azimuth_deg=20.0), [[1.5, 3.5], [3.0, 2.0]])])
def test_a_twisted_tiles_orders_are_those_of_its_a_to_a_element(cell, volts):
    # The orders are the Fourier coefficients of R_aa itself (the alignment frame's a->a element of each column's
    # matrix), summed here independently of TileResponse. A twisted column's b-b phase turns from column to column, so
    # amplitude exp(i retardance) (phase less each column's own b-b phase) is not R_aa up to one constant phase and
    # gives other orders: by up to 0.056 here (VA checkerboard, order (1, 1): 0.100 against 0.044 at 4 nodes per
    # pixel).
    tile = solve_director_tile(cell, np.array(volts), pitch_um=PITCH, k22_pn=K22, electrode_gap_um=0.8,
                               nodes_per_pixel=3, n_z=8)
    response = tile_response(tile, WAVELENGTH)
    axes = _alignment_frame(response.jones, cell.alignment_azimuth_deg)
    assert np.max(np.abs(response.axes_jones - axes)) < 1e-15
    grid = (response.x_um, response.y_um, response.period_um)
    retarded = response.amplitude * np.exp(1j * response.retardance_rad)
    worst = 0.0
    for mx, my in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 1)]:
        assert response.order_efficiency(mx, my) == pytest.approx(_fourier_power(axes[..., 0, 0], *grid, mx, my),
                                                                  rel=1e-12, abs=1e-15)
        assert response.order_efficiency(mx, my, output="b") == pytest.approx(
            _fourier_power(axes[..., 1, 0], *grid, mx, my), rel=1e-12, abs=1e-15)
        worst = max(worst, abs(response.order_efficiency(mx, my) - _fourier_power(retarded, *grid, mx, my)))
    assert worst > 1e-3  # the twist moves the b-b phase: the retardance form is not the a->a element


# ------------------------------------------------------------------------------------------------ 7. sub-pixel field


@pytest.fixture(scope="module")
def drive() -> DriveMap:
    return DriveMap.linear(16, 0.0, 5.0)


OPTIONS = Director3D(k22_pn=K22, nodes_per_pixel=3, n_z=8)


def test_a_uniform_x_y_pattern_keeps_the_per_pixel_field(drive):
    field = subpixel_field(_va(), drive, np.full((2, 3), 11), WAVELENGTH, pitch_mm=(0.004, 0.004), fill_factor=0.9,
                           oversampling=(3, 2), fringing_um=0.0, n_z=8, director_3d=OPTIONS)
    assert field.director_3d is not None and field.director_2d is None and field.fringing_um == 0.0
    assert np.max(np.abs(field.jones() - field.table.jones[11])) < 1e-8
    note = field.table.sampling["director_3d"]
    assert note["tile_pixels"] == [1, 1] and note["azimuth"] == "free" and note["k22_pn"] == K22


def test_an_x_y_pattern_is_solved_as_one_tile_of_a_doubly_periodic_pattern(drive):
    pattern = np.array([[2, 9], [12, 5]])
    kw = {"pitch_mm": (0.004, 0.004), "fill_factor": 0.9, "oversampling": (2, 2), "fringing_um": 0.0, "n_z": 8,
              "director_3d": OPTIONS}
    one = subpixel_field(_va(), drive, pattern, WAVELENGTH, **kw)
    four = subpixel_field(_va(), drive, np.tile(pattern, (2, 3)), WAVELENGTH, **kw)
    assert four.table.sampling["director_3d"]["tile_pixels"] == [2, 2]
    assert np.max(np.abs(four.jones() - np.tile(one.jones(), (2, 3, 1, 1)))) < 1e-12
    # the samples follow the solved tile, not the per-pixel levels
    held = np.repeat(np.repeat(lookup_table(_va(), drive, WAVELENGTH, n_z=8).retardance_rad[pattern], 2, axis=0), 2,
                     axis=1)
    assert np.max(np.abs(one.table.retardance_rad[one.index] - held)) > 0.1
    # the 2D row refuses an x-y pattern; the 3D tile is the path that takes one
    with pytest.raises(ValueError, match="director_3d solves a pattern that varies along both"):
        subpixel_field(_va(), drive, pattern, WAVELENGTH, pitch_mm=(0.004, 0.004), oversampling=(2, 2),
                       fringing_um=0.0, director_2d=Director2D(nodes_per_pixel=4, n_z=8))


def test_a_pattern_uniform_along_y_gives_the_rows_samples(drive):
    # Alignment along the axis, an ECB row whose fixed azimuth is a minimum: the 3D tile and the 2D row give the same
    # samples on the same grid (periodic both).
    pattern = np.tile(np.array([4, 12, 8]), (2, 1))
    kw = {"pitch_mm": (0.00374, 0.00374), "fill_factor": 0.9, "oversampling": (3, 1), "fringing_um": 0.0, "n_z": 12}
    tile = subpixel_field(_ecb(), drive, pattern, WAVELENGTH,
                          director_3d=Director3D(k22_pn=K22, nodes_per_pixel=6, n_z=12, electrode_gap_um=0.5), **kw)
    row = subpixel_field(_ecb(), drive, pattern, WAVELENGTH, director_2d=Director2D(
        nodes_per_pixel=6, n_z=12, electrode_gap_um=0.5, boundary="periodic"), **kw)
    assert np.max(np.abs(tile.jones() - row.jones())) < MATCH_TOL


def test_the_solved_x_y_transition_refuses_what_it_does_not_model(drive):
    kw = {"pitch_mm": (0.004, 0.004), "oversampling": (2, 2), "director_3d": OPTIONS}
    pattern = np.array([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="fringing_um"):
        subpixel_field(_va(), drive, pattern, WAVELENGTH, fringing_um=1.0, **kw)
    with pytest.raises(ValueError, match="voltage_step_v"):
        subpixel_field(_va(), drive, pattern, WAVELENGTH, fringing_um=0.0, voltage_step_v=0.1, **kw)
    with pytest.raises(ValueError, match="not both"):
        subpixel_field(_va(), drive, pattern, WAVELENGTH, fringing_um=0.0, director_2d=Director2D(), **kw)


def test_the_engine_samples_carry_the_solved_x_y_transition(drive):
    # A VA checkerboard-like tile twists, so its samples go to the engine as whole matrices; the a-a form refuses it.
    pattern = np.array([[0, 6], [12, 3]])
    kw = {"pitch_mm": (0.004, 0.004), "fill_factor": 0.9, "oversampling": (2, 2), "fringing_um": 0.0, "n_z": 8,
              "director_3d": OPTIONS}
    samples = subpixel_samples(_va(), drive, np.tile(pattern, (2, 2)), WAVELENGTH, coupling="include", **kw)
    assert samples.values.shape == (8, 8, 2, 2) and samples.form == "MATRIX"
    assert "3D x-y-z Frank-Oseen director" in samples.source and len(samples.source) <= 500
    field = subpixel_field(_va(), drive, np.tile(pattern, (2, 2)), WAVELENGTH, **kw)
    from os_optics_lc.fidelity import engine_reflection_matrix

    assert np.max(np.abs(samples.values - engine_reflection_matrix(field.table, _va())[field.index])) < 1e-9
    assert np.max(np.abs(samples.values[..., 0, 1])) > 0.05
    with pytest.raises(ValueError, match="coupling='include'"):
        subpixel_samples(_va(), drive, pattern, WAVELENGTH, **kw)
    both = subpixel_samples(_va(), drive, pattern, WAVELENGTH, coupling="include", **{
        **kw, "director_3d": dataclasses.replace(OPTIONS, escapes="both")})
    assert "saddles left to both sides" in both.source and len(both.source) <= 500


@pytest.mark.parametrize("cell", [_va(), _ecb(alignment_azimuth_deg=30.0, mirror_reflectance=0.9)])
def test_the_a_a_form_of_a_twisted_tile_keeps_one_reference_and_is_refused(drive, cell, monkeypatch):
    # The a-a form takes each sample's a-a element against one b-b reference (its pixel's level's, one constant at
    # normal incidence), not against the sample's own b-b element, which the twist turns from sample to sample. With
    # the refusal lifted, the written a-a samples are R_aa / sqrt(R_m) up to that one constant phase (to the 1e-9
    # grid), where the phase against each sample's own b-b element is off by far more; as it stands the call refuses.
    from os_optics_lc import engine

    pattern = np.array([[3, 12], [12, 3]])
    kw = {"pitch_mm": (0.004, 0.004), "fill_factor": 0.9, "oversampling": (2, 2), "fringing_um": 0.0, "n_z": 8,
          "director_3d": OPTIONS}
    field = subpixel_field(cell, drive, pattern, WAVELENGTH, **kw)
    axes = _alignment_frame(field.jones(), cell.alignment_azimuth_deg) / math.sqrt(cell.mirror_reflectance)
    levels = field.table.orthogonal_phase_rad[: drive.levels]
    assert np.ptp(levels) == 0.0  # the untwisted levels' b-b phase: one constant
    with pytest.raises(ValueError, match="would drop up to .* coupling='include'"):
        subpixel_samples(cell, drive, pattern, WAVELENGTH, **kw)
    monkeypatch.setattr(engine, "OMIT_TWIST_TOL", math.inf)
    samples = subpixel_samples(cell, drive, pattern, WAVELENGTH, **kw)
    assert samples.form == "AA" and "relative to the b-b element of its own level" in samples.source
    truth = axes[..., 0, 0] * np.exp(-1j * levels[0])
    assert np.max(np.abs(samples.values - truth)) < 2e-9
    own = np.abs(axes[..., 0, 0]) * np.exp(1j * (np.angle(axes[..., 0, 0]) - np.angle(axes[..., 1, 1])))
    assert np.max(np.abs(own - truth)) > 0.1
    # the library's own ORTHOGONAL reference is the same constant on this path
    assert np.max(np.abs(field.jones("ORTHOGONAL") - field.jones() * np.exp(-1j * levels[0]))) < 1e-15


def test_the_a_a_form_of_an_untwisted_tile_is_the_rows(drive):
    # Alignment along the pattern's axis: the tile does not twist, the a-a form passes and its samples are the 2D
    # row's a-a samples on the same grid.
    pattern = np.tile(np.array([4, 12, 8]), (2, 1))
    kw = {"pitch_mm": (0.00374, 0.00374), "fill_factor": 0.9, "oversampling": (3, 1), "fringing_um": 0.0, "n_z": 12}
    tile = subpixel_samples(_ecb(), drive, pattern, WAVELENGTH, director_3d=Director3D(
        k22_pn=K22, nodes_per_pixel=6, n_z=12, electrode_gap_um=0.5), **kw)
    row = subpixel_samples(_ecb(), drive, pattern, WAVELENGTH, director_2d=Director2D(
        nodes_per_pixel=6, n_z=12, electrode_gap_um=0.5, boundary="periodic"), **kw)
    assert tile.form == row.form == "AA"
    assert np.max(np.abs(tile.values - row.values)) < MATCH_TOL


def test_a_twisted_column_profile_is_a_director_profile():
    tile = solve_director_tile(_ecb(alignment_azimuth_deg=20.0), np.array([[1.5, 3.5], [3.0, 2.0]]), pitch_um=PITCH,
                               k22_pn=K22, electrode_gap_um=0.8, nodes_per_pixel=3, n_z=8)
    profile = tile.profile_at(0.3, -0.7)
    assert isinstance(profile, DirectorProfile) and profile.azimuth_profile_deg is not None
    assert profile.azimuth_profile_deg[0] == pytest.approx(20.0) and profile.azimuth_profile_deg[-1] == pytest.approx(20.0)
    n = tile.director()
    assert np.allclose(np.linalg.norm(n, axis=-1), 1.0)
    assert np.allclose(np.arcsin(n[..., 2]), tile.tilt_rad)


def test_an_edge_extended_tile_pads_every_side(drive):
    # boundary="edge": EDGE_PAD_GAPS cell gaps of edge pixels on every side (ceil(3 * 3 / 8) = 2 pixels of 8 um), then
    # periodic; the pattern's own pixels sit in the middle of the solved tile.
    options = Director3D(k22_pn=K22, nodes_per_pixel=2, n_z=6, boundary="edge")
    field = subpixel_field(_va(), drive, np.array([[2, 13, 7]]), WAVELENGTH, pitch_mm=(0.008, 0.008),
                           oversampling=(2, 2), fringing_um=0.0, n_z=6, director_3d=options)
    tile = field.director_3d
    assert field.table.sampling["director_3d"]["pad_pixels"] == [2, 2]
    assert tile.pixel_voltages_v.shape == (5, 7) and (tile.rows, tile.columns) == (slice(2, 3), slice(2, 5))
    assert field.index.shape == (2, 6) and np.all(np.isfinite(field.jones()))


# ------------------------------------------------------------------------- 8. follow-ups of the reviews of #93 (#96)


def test_the_a_a_forms_refusal_names_its_cause(drive):
    # A uniform tile does not twist; at oblique incidence off the alignment's plane its levels' own reflections couple
    # the axes in the engine's tangential frame (the e-o coupling of the incidence), and the refusal says so, not that
    # the tile twists. In the alignment's plane the same tile passes. A twisted checkerboard at normal incidence is
    # refused for its twist.
    kw = {"pitch_mm": (0.004, 0.004), "fill_factor": 0.9, "oversampling": (2, 2), "fringing_um": 0.0, "n_z": 8,
          "director_3d": OPTIONS, "method": "berreman"}
    uniform = np.full((2, 2), 11)
    with pytest.raises(ValueError, match="e-o coupling of oblique incidence") as refused:
        subpixel_samples(_va(), drive, uniform, WAVELENGTH, polar_deg=10.0, azimuth_deg=45.0, **kw)
    assert "twists" not in str(refused.value) and "polar 10 deg, azimuth 45 deg" in str(refused.value)
    assert subpixel_samples(_va(), drive, uniform, WAVELENGTH, polar_deg=10.0, azimuth_deg=0.0, **kw).form == "AA"
    with pytest.raises(ValueError, match="twists .* up to") as twisted:
        subpixel_samples(_va(), drive, np.array([[3, 12], [12, 3]]), WAVELENGTH, **{**kw, "method": "jones"})
    assert "oblique" not in str(twisted.value)


def test_the_engine_source_falls_back_to_a_shorter_description(drive, monkeypatch):
    # The full description of the transition where it fits SOURCE_MAX_CHARS, else a compact one, else a minimal one,
    # on all three paths; an omit tile source with saddles escaped both ways, oblique incidence and a temperature fits
    # the contract's 500 characters.
    from os_optics_lc import Thermal, engine

    options = dataclasses.replace(OPTIONS, escapes="both")
    kw = {"pitch_mm": (0.004, 0.004), "fill_factor": 0.9, "oversampling": (2, 2), "fringing_um": 0.0, "n_z": 8}
    pattern = np.full((2, 2), 11)
    def source():
        return subpixel_samples(_va(), drive, pattern, WAVELENGTH, director_3d=options, method="berreman",
                                polar_deg=10.0, thermal=Thermal(reference_c=25.0, dn_e_dt=-1e-4),
                                temperature_c=30.0, **kw).source

    # The contract's limit holds whatever the package version string's length (a development build's is longer).
    assert len(source()) <= engine.SOURCE_MAX_CHARS == 500
    monkeypatch.setattr(engine, "__version__", "test")
    monkeypatch.setattr(engine, "SOURCE_MAX_CHARS", 10_000)
    full = source()
    assert "saddles left to both sides" in full and "temperature 30 C" in full
    sources = {}
    for limit in (len(full), len(full) - 1, 340):
        monkeypatch.setattr(engine, "SOURCE_MAX_CHARS", limit)
        sources[limit] = source()
    assert sources[len(full)] == full
    compact = sources[len(full) - 1]
    assert "saddles both sides" in compact and "local columns" in compact and len(compact) < len(full)
    assert "3D x-y-z Frank-Oseen director, 1 x 1 tile;" in sources[340]  # a uniform pattern: its 1 x 1 repeat
    assert "temperature 30 C" in sources[340]  # the other notes stay
    monkeypatch.setattr(engine, "SOURCE_MAX_CHARS", len(sources[340]) - 1)
    with pytest.raises(ValueError, match="minimal sub-pixel source exceeds"):
        source()
    monkeypatch.setattr(engine, "SOURCE_MAX_CHARS", 185)
    row = subpixel_samples(_ecb(), drive, np.array([[4, 12, 8]]), WAVELENGTH, director_2d=Director2D(
        nodes_per_pixel=4, n_z=8, boundary="periodic"), **{**kw, "oversampling": (2, 1)}).source
    assert "2D x-z Frank-Oseen director across the row along X;" in row
    gauss = subpixel_samples(_ecb(), drive, np.array([[4, 12, 8]]), WAVELENGTH,
                             **{**kw, "oversampling": (2, 1), "fringing_um": 1.0}).source
    assert "1D director per sample, declared Gaussian sigma 1 um;" in gauss


def test_the_tiles_table_names_each_rows_own_level_reference(drive):
    # A twisted tile's sample rows carry their own b-b phase in orthogonal_phase_rad (which the twist turns): the
    # table's sampling names each row's own level, whose b-b element is the tile's reference, and the a-a phase
    # against it is what SubpixelField.jones("ORTHOGONAL") carries.
    pattern = np.array([[3, 12], [12, 3]])
    field = subpixel_field(_va(), drive, pattern, WAVELENGTH, pitch_mm=(0.004, 0.004), fill_factor=0.9,
                           oversampling=(2, 2), fringing_um=0.0, n_z=8, director_3d=OPTIONS)
    note = field.table.sampling["director_3d"]
    own = np.array(note["own_level"])
    assert note["orthogonal_reference"] == "own_level" and own.size == field.table.levels.size
    assert np.array_equal(own[: drive.levels], np.arange(drive.levels))
    assert np.array_equal(own[field.index], np.repeat(np.repeat(pattern, 2, axis=0), 2, axis=1))
    table = field.table
    against_own_level = table.phase_rad - table.orthogonal_phase_rad[own]
    axes = _alignment_frame(field.jones("ORTHOGONAL"), 0.0)
    assert np.max(np.abs(np.exp(1j * against_own_level[field.index]) - np.exp(1j * np.angle(axes[..., 0, 0])))) < 1e-9
    own_bb = table.phase_rad - table.orthogonal_phase_rad  # each row's own b-b element: not one reference here
    assert np.ptp(table.orthogonal_phase_rad[field.index]) > 0.1 and np.max(np.abs(
        np.angle(np.exp(1j * (own_bb - against_own_level))))) > 0.1
