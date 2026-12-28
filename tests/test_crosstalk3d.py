"""The diffraction efficiency of a doubly periodic tile against a 2D target (issue #10): the tile analogue of
``pattern_efficiency``.

Checks: a tile uniform along y is the row's ``pattern_efficiency`` on the same grid; at large pitch the solved orders
and overlap converge to the local 1D ones (ECB, and VA with the azimuth held; a VA tile with the azimuth free keeps a
twisted state); the orders of both outputs (a->a and the a->b leak) hold the mirror reflectance of a lossless cell;
the efficiencies equal an independent FFT of the exported sub-pixel field (``coupling="include"``); a target chooses
its levels and its order, and a vortex is read by its overlap; columns too coarse for a tile's transitions are
refused. Small grids keep each test to a few seconds single-threaded."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest
from conftest import negative_material, positive_material

from os_optics_lc import (
    Cell,
    Director2D,
    Director3D,
    DriveMap,
    crosstalk3d,
    lookup_table,
    pattern_efficiency,
    tile_efficiency,
)
from os_optics_lc.engine import subpixel_samples

#: Some grids here are coarser than an electrode gap on purpose: the gap then has no effect, as the warning says.
pytestmark = pytest.mark.filterwarnings("ignore::os_optics_lc.UnresolvedGapWarning")

WAVELENGTH = 633.0
K22 = 7.0


def _va(**changes) -> Cell:
    return Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0, **changes)


def _ecb(**changes) -> Cell:
    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, **changes)


def _grid(nodes: int, n_z: int = 8, **changes) -> Director3D:
    return Director3D(k22_pn=K22, nodes_per_pixel=nodes, n_z=n_z, **changes)


# ------------------------------------------------------------------------------------- 1. a y-uniform tile is the row


@pytest.mark.parametrize("shape", [(4, 4), (9, 9), (4, 9), (9, 4)])
def test_distinct_bins_once_per_axis(shape):
    orders = crosstalk3d._grid_orders(*shape, (10, 10))
    assert len(orders) == len(set(map(tuple, orders % shape))) == np.prod(shape)
    assert crosstalk3d._grid_orders(*shape, (1, 0)).tolist() == [[-1, 0], [0, 0], [1, 0]]


def test_even_tile_includes_nyquist_in_both_rankings():
    result = tile_efficiency(_ecb(alignment_azimuth_deg=30.0), DriveMap.linear(32, 0.0, 5.0), WAVELENGTH,
                             pitch_um=(4.0, 6.0), levels=[[14, 14], [20, 20]], director_3d=_grid(2))
    assert result.orders.shape == (16, 2)
    assert result.efficiency(0, 2, "b") == result.efficiency(0, -2, "b") > 0.01
    assert (0, 2) in [m for m, _, _ in result.leak_orders]
    assert (0, 2) in [m for m, _, _ in result.parasitic]
    for ranking, spectrum in ((result.leak_orders, result.leak_spectrum), (result.parasitic, result.spectrum)):
        expected = spectrum.copy()
        if ranking is result.parasitic:
            expected[result.target_order] = -1
        np.testing.assert_allclose([value for _, value, _ in ranking], np.sort(expected.ravel())[:-5:-1])


def test_a_tile_uniform_along_y_is_the_rows_pattern_efficiency():
    # Alignment along the pattern's axis, an ECB row whose fixed azimuth is the minimum: one row of pixels as a tile
    # (6 node columns per pixel along y too) gives the row's orders, local 1D orders and overlaps on the same grid,
    # no a->b leak and no power in orders with m_y != 0.
    cell, drive = _ecb(), DriveMap.linear(16, 0.0, 5.0)
    levels = [4, 12, 8, 6]
    target = np.array([0.0, 0.5, 1.0, 1.5]) * np.pi
    row = pattern_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, levels=levels, target_phase_rad=target,
                             director_2d=Director2D(nodes_per_pixel=6, n_z=12, electrode_gap_um=0.8))
    tile = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, levels=[levels], target_phase_rad=[target],
                           director_3d=_grid(6, n_z=12, electrode_gap_um=0.8))
    n = row.spectrum.size
    assert tile.spectrum.shape == (n, 6)
    assert np.max(np.abs(tile.spectrum[:, 0] - row.spectrum)) < 1e-10
    assert np.max(np.abs(tile.local_spectrum[:, 0] - row.local_spectrum)) < 1e-12
    assert np.max(tile.spectrum[:, 1:]) < 1e-20 and tile.leak < 1e-20 and tile.local_leak < 1e-20
    assert tile.target_order == (row.target_order, 0)
    assert tile.target_efficiency == pytest.approx(row.target_efficiency, abs=1e-10)
    assert tile.target_overlap == pytest.approx(row.target_overlap, abs=1e-10)
    assert tile.local_target_overlap == pytest.approx(row.local_target_overlap, abs=1e-12)
    assert tile.reflectance == pytest.approx(row.reflectance, abs=1e-12)
    assert [m for m, _, _ in tile.parasitic[:3]] == [(m, 0) for m, _, _ in row.parasitic[:3]]
    # the listed orders: -(P + 1) .. P + 1 along x (within the distinct ones), -2 .. 2 along y
    assert tile.orders.shape == (11 * 5, 2) and tuple(tile.orders[0]) == (-5, -2)


# ---------------------------------------------------------------------------- 2. large pitch converges to local 1D


@pytest.mark.parametrize("alignment", [0.0, 30.0])
def test_at_large_pitch_the_tiles_orders_converge_to_the_local_1d_ones(alignment):
    # An ECB 2 x 2 tile of small steps (2.26 / 2.58 V over 3.23 / 2.90 V, 32-level 0-5 V drive), its own retardances as
    # the target, at 4 node columns per pixel from 4 to 32 um pitch: the overlap's shortfall from the local 1D
    # answer's (1: the target is that field), the a->b leak and the largest change of any order fall as the pitch
    # grows (alignment 0 deg: shortfall 0.099, 0.045, 0.015, 0.004; leak 0.075, 0.040, 0.013, 0.004).
    cell, drive = _ecb(alignment_azimuth_deg=alignment), DriveMap.linear(32, 0.0, 5.0)
    levels = np.array([[14, 16], [20, 18]])
    table = lookup_table(cell, drive, WAVELENGTH, n_z=8)
    target = (table.retardance_rad - table.retardance_rad[0])[levels]
    shortfall, leak, change = [], [], []
    for pitch in (4.0, 8.0, 16.0, 32.0):
        result = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=pitch, levels=levels, target_phase_rad=target,
                                 director_3d=_grid(4))
        assert result.local_target_overlap == pytest.approx(1.0, abs=1e-9)
        shortfall.append(result.local_target_overlap - result.target_overlap)
        leak.append(result.leak)
        change.append(float(np.max(np.abs(result.spectrum - result.local_spectrum))))
    assert all(b < a for a, b in pairwise(shortfall)) and shortfall[0] > 0.05 and shortfall[-1] < 0.01
    assert all(b < a for a, b in pairwise(leak)) and leak[-1] < 5e-3
    assert change[-1] < 0.25 * change[0] and change[-1] < 0.01


def test_a_va_tile_converges_with_its_azimuth_held_and_keeps_a_twisted_state_when_free():
    # VA 2.90 / 3.23 V over 3.87 / 3.55 V at 32 um pitch: with the azimuth held, the orders are within 0.01 of local 1D;
    # with it free, the solve keeps a state twisted far out of the alignment's plane (the soft azimuth of a nearly
    # vertical director) whose a->b leak does not vanish at large pitch: about 0.19 here (one minimum of several).
    cell, drive = _va(), DriveMap.linear(32, 0.0, 5.0)
    levels = [[18, 20], [24, 22]]
    held = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=32.0, levels=levels, director_3d=_grid(4, azimuth="fixed"))
    assert held.leak == 0.0 and np.max(np.abs(held.spectrum - held.local_spectrum)) < 0.01
    free = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=32.0, levels=levels, director_3d=_grid(4))
    assert free.leak > 0.1 and np.degrees(np.max(np.abs(free.tile.phi_rad))) > 20.0


# ------------------------------------------------------------------------------------------ 3. power accounting


@pytest.mark.parametrize("method, mirror", [("jones", 0.9), ("berreman", 1.0)])
def test_the_orders_of_both_outputs_hold_the_mirror_reflectance(method, mirror):
    # A twisted ECB tile (alignment 20 deg) on a lossless cell: the a->a orders sum to mean |R_aa|^2 (Parseval), below
    # the mirror's reflectance by the a->b leak, and both together hold all of it (a 0.9 mirror in the Jones round
    # trip; an ideal one in Berreman, whose partial mirror is not a plain scale); the local 1D tile has no leak.
    cell = _ecb(alignment_azimuth_deg=20.0, mirror_reflectance=mirror)
    drive = DriveMap.linear(16, 0.0, 5.0)
    result = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, levels=[[7, 10], [9, 6]], director_3d=_grid(3),
                             method=method)
    assert result.total + result.leak == pytest.approx(mirror, abs=1e-12)
    assert result.reflectance == pytest.approx(mirror, abs=1e-12)
    assert result.total == pytest.approx(float(np.mean(np.abs(result.response.axes_jones[..., 0, 0]) ** 2)), rel=1e-12)
    assert float(np.sum(result.leak_spectrum)) == pytest.approx(result.leak, rel=1e-12)
    assert result.leak > 1e-3
    assert result.local_total == pytest.approx(mirror, abs=1e-12) and result.local_leak < 1e-25
    assert result.efficiency(1, 0) == pytest.approx(result.response.order_efficiency(1, 0), rel=1e-12)
    assert result.efficiency(1, 1, output="b") == pytest.approx(result.response.order_efficiency(1, 1, output="b"),
                                                                 rel=1e-12)


# --------------------------------------------------------------------- 4. an FFT of the exported sub-pixel field


@pytest.mark.parametrize("cell, levels", [(_va(), [[10, 13], [13, 10]]),
                                          (_ecb(alignment_azimuth_deg=30.0, mirror_reflectance=0.9),
                                           [[7, 10], [9, 6]])], ids=["VA-checkerboard", "ECB-off-axis"])
def test_the_efficiencies_are_an_fft_of_the_exported_subpixel_field(cell, levels):
    # One sample per node column (fill factor 1, oversampling = nodes_per_pixel): the engine export with
    # coupling="include" carries each column's whole matrix in the engine's (a_t, b_t) frame, relative to an ideal
    # mirror scaled by sqrt(R_m). At normal incidence a_t = a and b_t = -b, so N_aa = R_aa / sqrt(R_m) and |N_ba| =
    # |R_ba| / sqrt(R_m); a 2D FFT of the written samples gives both outputs' orders.
    drive = DriveMap.linear(16, 0.0, 5.0)
    options = _grid(3)
    result = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=4.0, levels=levels, director_3d=options)
    samples = subpixel_samples(cell, drive, np.array(levels), WAVELENGTH, pitch_mm=(0.004, 0.004), fill_factor=1.0,
                               oversampling=(3, 3), fringing_um=0.0, coupling="include", n_z=8, director_3d=options)
    assert samples.values.shape == (6, 6, 2, 2)
    xy = np.transpose(samples.values[::-1], (1, 0, 2, 3))  # [ix, iy], x and y increasing
    scale = cell.mirror_reflectance
    a = np.abs(np.fft.fft2(xy[..., 0, 0]) / xy[..., 0, 0].size) ** 2 * scale
    b = np.abs(np.fft.fft2(xy[..., 1, 0]) / xy[..., 1, 0].size) ** 2 * scale
    assert np.max(np.abs(a - result.spectrum)) < 1e-9
    assert np.max(np.abs(b - result.leak_spectrum)) < 1e-9
    assert np.max(b) > 1e-4  # the leak is there to compare


# ----------------------------------------------------------------------------------- 5. targets, orders, overlap


def test_a_checkerboard_target_picks_its_levels_and_its_diagonal_order():
    # A 0 / pi checkerboard: levels_for_phase on the tile's n_z picks 0 V and the level nearest pi; the target field's
    # strongest orders are the four (+-1, +-1), and the tie goes to (1, 1). The solved field puts most of its power in
    # the zero order (pitch / gap 1.25: the opposite neighbours on every side wash the contrast out), where local 1D
    # puts 0.18 into (1, 1).
    cell, drive = _va(), DriveMap.linear(64, 0.0, 6.0)
    checker = np.array([[0.0, 1.0], [1.0, 0.0]]) * np.pi
    result = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, target_phase_rad=checker, director_3d=_grid(4))
    assert result.levels.tolist() == [[0, 31], [31, 0]]
    assert result.target_order == (1, 1)
    four = [result.target[np.all(result.orders == m, axis=1)][0] for m in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
    assert np.ptp(four) < 1e-15 and four[0] > 0.1
    assert result.local_target_efficiency > 0.15 and result.target_efficiency < 0.5 * result.local_target_efficiency
    assert result.efficiency(0, 0) > 0.5 > result.local_efficiency(0, 0)
    assert result.local_target_overlap > 0.99 and result.target_overlap < 0.2
    assert result.parasitic[0][0] == (0, 0)


def test_a_vortex_is_read_by_its_overlap():
    # A charge-1 vortex on a 2 x 2 tile (quadrants 0, pi / 2, pi, 3 pi / 2 counter-clockwise from +x +y): local 1D
    # reaches the target field (overlap 0.999, the levels' nearest phases), the solved VA tile about half of it, with
    # an a->b leak of about 0.18.
    cell, drive = _va(), DriveMap.linear(64, 0.0, 6.0)
    vortex = np.array([[0.5, 0.0], [1.0, 1.5]]) * np.pi
    result = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, target_phase_rad=vortex, director_3d=_grid(6))
    assert result.local_target_overlap > 0.99
    assert 0.3 < result.target_overlap < 0.7 and result.leak > 0.1
    assert result.target_overlap <= result.total / result.reflectance + 1e-12


def test_a_2d_blaze_names_its_order_by_the_os_optics_axes():
    # A shallow 3 x 3 staircase rising along +x by columns and along +y by rows (row 0 at +Y: the phase falls with the
    # row index; ECB 1.94 to 3.23 V, about 0.8 pi in all): its strongest first order is (1, 1) of exp(+2 pi i (m_x x /
    # P_x + m_y y / P_y)), not (-1, -1), for the target, local 1D and the solved tile at 20 um pitch.
    cell, drive = _ecb(), DriveMap.linear(32, 0.0, 5.0)
    table = lookup_table(cell, drive, WAVELENGTH, n_z=8)
    columns, rows = np.meshgrid(np.arange(3), np.arange(3))
    levels = 20 - 2 * columns - 2 * (2 - rows)
    target = (table.retardance_rad - table.retardance_rad[0])[levels]
    result = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=20.0, levels=levels, target_phase_rad=target,
                             director_3d=_grid(4))
    assert np.all(np.diff(target, axis=1) > 0) and np.all(np.diff(target, axis=0) < 0)
    assert result.target_order == (0, 0)  # a shallow staircase: most of the target's power stays in the zero order
    first = {m: result.local_efficiency(*m) for m in ((1, 1), (-1, -1), (1, -1), (-1, 1))}
    assert first[(1, 1)] == max(first.values()) and first[(1, 1)] > 2 * first[(-1, -1)]
    assert result.efficiency(1, 1) > 2 * result.efficiency(-1, -1)
    assert result.target[np.all(result.orders == (1, 1), axis=1)][0] > 2 * result.target[
        np.all(result.orders == (-1, -1), axis=1)][0]


# ---------------------------------------------------------------------------------------------- 6. the guard, args


def test_columns_too_coarse_for_a_tiles_transitions_are_refused():
    # An ECB 0 / pi checkerboard at 4 node columns per pixel: its round trip turns by more than 0.9 pi between two
    # columns, so its orders would alias.
    cell, drive = _ecb(), DriveMap.linear(64, 0.0, 6.0)
    checker = np.array([[0.0, 1.0], [1.0, 0.0]]) * np.pi
    with pytest.raises(ValueError, match="too coarse for the tile's transitions"):
        tile_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, target_phase_rad=checker, director_3d=_grid(4))


def test_the_guard_reads_the_reflected_vector_and_refuses_a_non_finite_field(monkeypatch):
    # The guard on the field compares the reflected Jones vector (R_aa, R_ba) of neighbouring columns with the tile's
    # RMS field: a column whose R_aa passes near zero while its light goes to b passes, a sign flip of the whole vector
    # between two columns does not; a non-finite field raises instead of passing silently.
    cell, drive = _ecb(), DriveMap.linear(16, 0.0, 5.0)
    result = tile_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, levels=[[6, 7]], director_3d=_grid(3))
    tile = result.tile
    vectors = np.array(result.response.axes_jones[..., :, 0])
    turned = vectors.copy()
    turned[0, 0] = [1e-9, 1.0]  # all of a column's light in b: no phase step
    crosstalk3d._tile_resolved(tile, WAVELENGTH, turned)
    flipped = vectors.copy()
    flipped[0] = -flipped[0]
    with pytest.raises(ValueError, match="as much as a phase step of"):
        crosstalk3d._tile_resolved(tile, WAVELENGTH, flipped)
    broken = vectors.copy()
    broken[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        crosstalk3d._tile_resolved(tile, WAVELENGTH, broken)


def test_arguments_are_checked():
    cell, drive = _ecb(), DriveMap.linear(16, 0.0, 5.0)
    kw = {"pitch_um": 3.74, "director_3d": _grid(3)}
    with pytest.raises(ValueError, match="Director3D"):
        tile_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, director_3d=Director2D(), levels=[[1]])
    with pytest.raises(ValueError, match="boundary='periodic'"):
        tile_efficiency(cell, drive, WAVELENGTH, pitch_um=3.74, director_3d=_grid(3, boundary="edge"), levels=[[1]])
    with pytest.raises(ValueError, match="give the tile's levels"):
        tile_efficiency(cell, drive, WAVELENGTH, **kw)
    for bad in ([1, 2], [[1, 16]], [[-1, 2]], [[1.5, 2]]):
        with pytest.raises(ValueError, match="levels holds"):
            tile_efficiency(cell, drive, WAVELENGTH, levels=bad, **kw)
    with pytest.raises(ValueError, match="target_phase_rad holds"):
        tile_efficiency(cell, drive, WAVELENGTH, target_phase_rad=[0.0, 1.0], **kw)
    with pytest.raises(ValueError, match="target_phase_rad holds"):
        tile_efficiency(cell, drive, WAVELENGTH, target_phase_rad=[[0.0, math.nan]], **kw)
    with pytest.raises(ValueError, match="the same shape"):
        tile_efficiency(cell, drive, WAVELENGTH, levels=[[1, 2]], target_phase_rad=[[0.0], [1.0]], **kw)
    with pytest.raises(ValueError, match="pitch_um"):
        tile_efficiency(cell, drive, WAVELENGTH, pitch_um=(3.74, 0.0), director_3d=_grid(3), levels=[[1]])
    with pytest.raises(ValueError, match="fill_factor"):
        tile_efficiency(cell, drive, WAVELENGTH, levels=[[1]], fill_factor=1.5, **kw)
    with pytest.raises(ValueError, match="target_order"):
        tile_efficiency(cell, drive, WAVELENGTH, levels=[[6, 7]], target_order=(1,), **kw)
    with pytest.raises(ValueError, match="max_order"):
        tile_efficiency(cell, drive, WAVELENGTH, levels=[[6, 7]], max_order=-1, **kw)
    result = tile_efficiency(cell, drive, WAVELENGTH, levels=[[6], [7]], max_order=(0, 1), **kw)
    assert result.target_order == (0, 1) and result.tile_pixels == (1, 2)  # one column: the y order by default
    assert result.orders.tolist() == [[0, -1], [0, 0], [0, 1]]
    assert math.isnan(result.target_overlap) and result.target is None
    with pytest.raises(ValueError, match="output"):
        result.efficiency(0, 0, output="c")
