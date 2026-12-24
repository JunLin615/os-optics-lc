"""The sub-pixel field of a pattern (issue #10, LC side): the declared inter-pixel transition, its exact limits (no
transition, a uniform pattern, one sample per pixel), passivity, the efficiency a smoothed blaze loses, the ``.npy``
layout and SHA-256 the engine binds, and the adapter's opt-in on an engine contract with or without sub-pixel fields.
The engine run itself is in ``tests/test_engine_equivalence.py``."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import math
import types

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import erf

from os_optics_lc import Cell, DriveMap, Layer, lookup_table, pattern_field, reflect
from os_optics_lc import engine as adapter
from os_optics_lc.engine import (
    EngineSupportError,
    SubpixelSamples,
    device_plane_field,
    subpixel_samples,
    to_modulator_model,
    to_phase_response,
    to_subpixel_field,
    with_subpixel_fields,
)
from os_optics_lc.subpixel import local_voltages, sample_centres_mm, subpixel_field

from conftest import engine, engine_subpixel, has_subpixel_contract, positive_material

WAVELENGTH = 532.0
PITCH = (0.004, 0.005)


@pytest.fixture(scope="module")
def cell() -> Cell:
    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0,
                mirror_reflectance=0.9)


@pytest.fixture(scope="module")
def drive() -> DriveMap:
    return DriveMap.linear(16, 0.0, 5.0)


def _grating(columns: int = 24, rows: int = 4, period: int = 8) -> np.ndarray:
    return np.tile((np.arange(columns) % period) * 2, (rows, 1)).astype(np.int64)


def _held(values: np.ndarray, oversampling: tuple[int, int]) -> np.ndarray:
    return np.repeat(np.repeat(values, oversampling[1], axis=0), oversampling[0], axis=1)


# ------------------------------------------------------------------------------------------------ layout and transition


def test_samples_follow_the_engine_layout():
    # Sample (i, j) of pixel (r, c) is entry [r s_y + i][c s_x + j], at x_c + ((j + 1/2) / s_x - 1/2) a_x and
    # y_r + (1/2 - (i + 1/2) / s_y) a_y with a = pitch sqrt(fill) (the os-optics SubpixelFieldV1 docstring).
    x, y = sample_centres_mm((5, 3), PITCH, 0.64, (4, 2))
    a = (PITCH[0] * 0.8, PITCH[1] * 0.8)
    for c in range(5):
        for j in range(4):
            assert x[c * 4 + j] == pytest.approx((c - 2) * PITCH[0] + ((j + 0.5) / 4 - 0.5) * a[0], abs=1e-15)
    for r in range(3):
        for i in range(2):
            assert y[r * 2 + i] == pytest.approx((1 - r) * PITCH[1] + (0.5 - (i + 0.5) / 2) * a[1], abs=1e-15)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_the_local_voltage_across_a_step_is_the_gaussian_edge(drive, axis):
    # A straight step between levels 0 and 15, far from the array's edges: V = V_0 + (V_15 - V_0) Phi(s / sigma), s the
    # distance from the boundary toward the level-15 side, at every sample (fill factor 0.81: the active apertures).
    sigma_um, fill = 2.0, 0.81
    pattern = np.zeros((40, 40), dtype=np.int64)
    if axis == "x":
        pattern[:, 20:] = 15  # level 15 toward +X
    else:
        pattern[20:, :] = 15  # level 15 on rows 20.., toward -Y
    v = local_voltages(drive, pattern, pitch_mm=PITCH, fill_factor=fill, oversampling=(4, 3), fringing_um=sigma_um)
    x, y = sample_centres_mm((40, 40), PITCH, fill, (4, 3))
    distance = (x - 0.0)[None, :] if axis == "x" else (-(y - 0.0))[:, None]  # (the boundary is at x = 0 / y = 0)
    analytic = 5.0 * 0.5 * (1.0 + erf(distance / (math.sqrt(2.0) * sigma_um * 1e-3)))
    assert v.shape == (120, 160)
    assert np.max(np.abs(v - np.broadcast_to(analytic, v.shape))) <= 1e-14


def test_no_transition_and_a_uniform_pattern_are_exact(cell, drive):
    pattern = _grating()
    for oversampling in ((1, 1), (3, 2)):
        held = local_voltages(drive, pattern, pitch_mm=PITCH, oversampling=oversampling, fringing_um=0.0)
        assert np.array_equal(held, _held(np.asarray(drive.voltages_v)[pattern], oversampling))
    uniform = np.full((5, 7), 9)
    voltages = local_voltages(drive, uniform, pitch_mm=PITCH, oversampling=(4, 4), fringing_um=3.0)
    assert np.all(voltages == drive.voltages_v[9])  # bit for bit: no transition without a step
    stripes = np.tile(np.arange(7) % 2 * 15, (5, 1))  # uniform along Y: no transition along Y
    voltages = local_voltages(drive, stripes, pitch_mm=PITCH, oversampling=(2, 3), fringing_um=1.0)
    assert np.all(voltages == voltages[:1])


def test_without_a_transition_each_sample_is_its_pixels_per_pixel_response(cell, drive):
    pattern = _grating()
    table = lookup_table(cell, drive, WAVELENGTH)  # the per-pixel tables' own call
    for oversampling in ((1, 1), (3, 2)):
        field = subpixel_field(cell, drive, pattern, WAVELENGTH, pitch_mm=PITCH, oversampling=oversampling, fringing_um=0.0)
        assert field.table.levels.size == drive.levels  # no off-level voltage
        assert np.array_equal(field.jones(), _held(table.jones[pattern], oversampling))
    # at one sample per pixel it is pattern_field's field (its own solves of the used levels: within the solver noise)
    rng = np.random.default_rng(10)
    incident = rng.normal(size=(*pattern.shape, 2)) + 1j * rng.normal(size=(*pattern.shape, 2))
    field = subpixel_field(cell, drive, pattern, WAVELENGTH, pitch_mm=PITCH, oversampling=(1, 1), fringing_um=0.0)
    for reference in ("MIRROR", "ORTHOGONAL"):
        direct = pattern_field(cell, drive, pattern, incident, WAVELENGTH, phase_reference=reference).field
        assert np.max(np.abs(field.reflected(incident, reference) - direct)) <= 1e-9 * float(np.max(np.abs(direct)))


def test_a_uniform_pattern_has_no_fringing(cell, drive):
    field = subpixel_field(cell, drive, np.full((4, 6), 11), WAVELENGTH, pitch_mm=PITCH, fill_factor=0.9,
                           oversampling=(4, 4), fringing_um=2.5)
    table = lookup_table(cell, drive, WAVELENGTH)
    assert np.all(field.index == 11) and np.all(field.voltages_v == drive.voltages_v[11])
    assert np.array_equal(field.jones(), np.broadcast_to(table.jones[11], (16, 24, 2, 2)))


def test_a_step_takes_a_monotonic_phase_transition_that_widens_with_the_fringing_width(cell, drive):
    # Levels 2 and 6 lie on a monotonic stretch of the retardance curve: the transition across the boundary is monotonic
    # between the two levels' values, and its 10-90 % width grows with the declared width (0 at sigma 0).
    levels = lookup_table(cell, drive, WAVELENGTH, levels=[2, 6]).retardance_rad
    pattern = np.zeros((2, 24), dtype=np.int64) + 2
    pattern[:, 12:] = 6
    widths = []
    for sigma in (0.0, 0.5, 1.0, 2.0):
        field = subpixel_field(cell, drive, pattern, WAVELENGTH, pitch_mm=PITCH, oversampling=(16, 1), fringing_um=sigma)
        phase = field.table.retardance_rad[field.index[0]]
        step = np.diff(phase)
        assert np.all(step * np.sign(levels[1] - levels[0]) >= -1e-12)
        assert phase[0] == pytest.approx(levels[0], abs=1e-9) and phase[-1] == pytest.approx(levels[1], abs=1e-9)
        share = (phase - levels[0]) / (levels[1] - levels[0])
        x = field.x_mm * 1e3
        widths.append(float(np.interp(0.9, share, x) - np.interp(0.1, share, x)))
    assert widths[0] <= PITCH[0] * 1e3 / 16  # within one sample spacing: the ideal step
    assert widths[1] < widths[2] < widths[3]
    assert widths[3] > 2.0  # a few micrometres for sigma 2 um


def test_the_samples_are_passive_and_overshoot_follows_the_tables(cell, drive):
    pattern = _grating()
    samples = subpixel_samples(cell, drive, pattern, WAVELENGTH, pitch_mm=PITCH, fill_factor=1.0, oversampling=(4, 2),
                               fringing_um=1.5)
    assert np.max(np.abs(samples.values)) <= 1.0 + 1e-9  # (lossless round trip: |aa| = 1 to the 1e-9 grid)
    absorbing = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0,
                     cover_layers=(Layer(1.6, 0.3, extinction=0.005),))
    matrix = subpixel_samples(absorbing, drive, pattern, WAVELENGTH, pitch_mm=PITCH, fill_factor=1.0, oversampling=(4, 2),
                              fringing_um=1.5, method="berreman", coupling="include")
    assert matrix.form == "MATRIX" and matrix.values.shape == (8, 96, 2, 2)
    gains = np.linalg.svd(matrix.values, compute_uv=False)
    assert np.max(gains) <= 1.0 + 1e-8 and np.min(gains) > 0.5  # passive (the contract's 1e-8), absorbing
    # A lossy mirror under a mismatched cover overshoots sqrt(R_m) (Berreman): refused or clipped as the table is.
    lossy = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0,
                 mirror_reflectance=0.5, cover_layers=(Layer(1.9, 0.08),))
    with pytest.raises(ValueError, match="modulated-axis amplitude reaches"):
        to_phase_response(lossy, drive, WAVELENGTH, method="berreman", validate=False)
    with pytest.raises(ValueError, match="modulated-axis amplitude reaches"):
        subpixel_samples(lossy, drive, pattern, WAVELENGTH, pitch_mm=PITCH, fill_factor=1.0, oversampling=(2, 1),
                         fringing_um=1.0, method="berreman")
    clipped = subpixel_samples(lossy, drive, pattern, WAVELENGTH, pitch_mm=PITCH, fill_factor=1.0, oversampling=(2, 1),
                               fringing_um=1.0, method="berreman", amplitude_overshoot="clip")
    assert np.max(np.abs(clipped.values)) <= 1.0 + 1e-9 and "amplitude clipped to 1 at" in clipped.source


# ------------------------------------------------------------------------------------------------ what it predicts


def _linear_phase_drive(cell: Cell, levels: int) -> DriveMap:
    """A drive table whose retardance falls by ``2 pi / levels`` per level from just above the threshold."""

    def retardance(voltage: float) -> float:
        return reflect(cell, WAVELENGTH, voltage_v=voltage).retardance_rad

    voltages = [1.2 * cell.threshold_v]
    start = retardance(voltages[0])
    for g in range(1, levels):
        voltages.append(brentq(lambda v: retardance(v) - (start - 2 * math.pi * g / levels), voltages[-1], 20.0,
                               xtol=1e-12))
    return DriveMap.table(voltages)


def _orders(period_samples: np.ndarray) -> dict[int, float]:
    """Share of the reflected power in each order ``|m| <= 40`` of an infinite grating whose period holds the
    piecewise-constant samples (scalar, normal incidence, the obliquity ignored): ``|c_m|^2 = |mean(t_n exp(-2 pi i m
    (n + 1/2) / N))|^2 sinc^2(m / N)`` over ``mean |t_n|^2``, the sum over every order (Parseval)."""

    n = period_samples.size
    m = np.arange(-40, 41)
    c = np.array([np.mean(period_samples * np.exp(-2j * np.pi * k * (np.arange(n) + 0.5) / n)) for k in m])
    power = np.abs(c) ** 2 * np.sinc(m / n) ** 2
    return dict(zip(m.tolist(), (power / np.mean(np.abs(period_samples) ** 2)).tolist()))


def test_a_smoothed_blaze_loses_first_order_light_to_the_zero_order_and_others():
    # An 8-pixel blaze of 4 um pixels (phase falling 2 pi / 8 per pixel): the ideal staircase sends sinc^2(1/8) = 0.950
    # to its first order. Smoothing the flyback and the steps lowers it and feeds the zero order, more for a wider
    # transition: the "why is the efficiency not 100 % and where does the zero order come from" of issue #10.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0)
    drive = _linear_phase_drive(cell, 8)
    pattern = np.tile(np.arange(8), (1, 6))  # six periods: the middle ones are away from the extended edges
    efficiency = {}
    for sigma in (0.0, 0.5, 1.0, 2.0):
        samples = subpixel_samples(cell, drive, pattern, WAVELENGTH, pitch_mm=(0.004, 0.004), fill_factor=1.0,
                                   oversampling=(16, 1), fringing_um=sigma)
        period = samples.values[0, 2 * 8 * 16:3 * 8 * 16]
        efficiency[sigma] = _orders(period)
    assert efficiency[0.0][-1] == pytest.approx(np.sinc(1 / 8) ** 2, abs=1e-6)  # (phase falling along +X: order -1)
    first = [efficiency[s][-1] for s in (0.0, 0.5, 1.0, 2.0)]
    zero = [efficiency[s][0] for s in (0.0, 0.5, 1.0, 2.0)]
    assert first[0] > first[1] > first[2] > first[3]
    assert zero[0] < 1e-6 < zero[1] < zero[2] < zero[3]
    assert first[3] < 0.9  # a 2 um transition on 4 um pixels costs several percent


def test_a_voltage_step_bounds_the_solves_and_leaves_level_samples_exact(cell, drive):
    rng = np.random.default_rng(3)
    pattern = rng.integers(0, 16, size=(6, 8))
    exact = subpixel_field(cell, drive, pattern, WAVELENGTH, pitch_mm=PITCH, oversampling=(4, 4), fringing_um=1.5)
    coarse = subpixel_field(cell, drive, pattern, WAVELENGTH, pitch_mm=PITCH, oversampling=(4, 4), fringing_um=1.5,
                            voltage_step_v=0.01)
    assert coarse.table.levels.size - drive.levels <= 5.0 / 0.01 + 1 < exact.table.levels.size - drive.levels
    at_level = exact.index < drive.levels
    assert np.array_equal(coarse.index[at_level], exact.index[at_level])
    assert np.max(np.abs(coarse.voltages_v - exact.voltages_v)) <= 0.005 + 1e-12


def test_arguments_are_checked(cell, drive):
    pattern = _grating()
    kwargs = dict(pitch_mm=PITCH, oversampling=(2, 2), fringing_um=1.0)
    for bad, message in ((dict(oversampling=(0, 2)), "oversampling"), (dict(oversampling=(2, 17)), "oversampling"),
                         (dict(fringing_um=-1.0), "fringing_um"), (dict(pitch_mm=(0.0, 0.004)), "pitch_mm"),
                         (dict(fill_factor=0.0), "fill_factor"), (dict(voltage_step_v=0.0), "voltage_step_v")):
        with pytest.raises(ValueError, match=message):
            subpixel_field(cell, drive, pattern, WAVELENGTH, **{**kwargs, **bad})
    with pytest.raises(ValueError, match="level 16"):
        subpixel_field(cell, drive, pattern + 2, WAVELENGTH, **kwargs)
    with pytest.raises(ValueError, match="integer drive levels"):
        subpixel_field(cell, drive, pattern + 0.5, WAVELENGTH, **kwargs)


# ------------------------------------------------------------------------------------------------ the engine's file


def test_the_samples_file_is_a_reproducible_npy_bound_by_its_sha256(cell, drive, tmp_path):
    pattern = _grating()
    kwargs = dict(pitch_mm=(0.008, 0.008), fill_factor=0.93, oversampling=(4, 2), fringing_um=1.5)
    samples = subpixel_samples(cell, drive, pattern, WAVELENGTH, **kwargs)
    data = samples.npy_bytes()
    array = np.load(io.BytesIO(data), allow_pickle=False)
    assert array.dtype == np.dtype("<c16") and array.shape == (8, 96) and np.array_equal(array, samples.values)
    assert samples.sha256 == hashlib.sha256(data).hexdigest()
    assert samples.write(tmp_path / "field.npy") == samples.sha256 and (tmp_path / "field.npy").read_bytes() == data
    assert subpixel_samples(cell, drive, pattern, WAVELENGTH, **kwargs).npy_bytes() == data  # deterministic
    # every value on the 1e-9 grid, no negative zero
    for part in (array.real, array.imag):
        assert np.array_equal(np.rint(part * 1e9) / 1e9, part) and not np.any(np.signbit(part) & (part == 0))
    assert samples.source.isascii() and len(samples.source) <= 500 and "sigma 1.5 um" in samples.source
    assert (samples.pixel_count, samples.oversampling, samples.form) == ((24, 4), (4, 2), "AA")


def test_the_npy_header_is_written_here_not_by_numpy():
    # The bytes, and so the SHA-256 the field entry binds, do not depend on NumPy's writer: format 1.0, the dict text,
    # room for the first axis to grow to 21 digits, padding to 64 bytes (what NumPy 1.26 to 2.5 write too).
    data = adapter.npy_v1_bytes(np.array([[1 + 2j, -0.5j, 3.0]]))
    header = b"{'descr': '<c16', 'fortran_order': False, 'shape': (1, 3), }" + b" " * 20
    header += b" " * (64 - (10 + len(header) + 1) % 64) + b"\n"
    assert data[:10] == b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little")
    assert data[10:10 + len(header)] == header and (10 + len(header)) % 64 == 0
    assert data[10 + len(header):] == np.array([1 + 2j, -0.5j, 3.0], dtype="<c16").tobytes()
    four = np.arange(24, dtype=float).reshape(2, 3, 2, 2) * (1 - 1j)
    for values in (four, np.zeros((128, 4096))):
        written = adapter.npy_v1_bytes(values)
        assert np.array_equal(np.load(io.BytesIO(written), allow_pickle=False), values)
        start = len(written) - values.size * 16  # the data follow the header's newline, on a 64-byte boundary
        assert written.index(b"\n") + 1 == start and start % 64 == 0


def test_the_samples_carry_the_per_pixel_tables_response(cell, drive):
    # No transition, one sample per pixel: the a-a samples are amplitude exp(i phase_rad) of to_phase_response's
    # table (within the 1e-9 grid of both); "include" states the whole matrix, whose a-a element is that times the b-b
    # element's phase.
    pattern = _grating()
    kwargs = dict(pitch_mm=(0.008, 0.008), fill_factor=1.0, oversampling=(1, 1), fringing_um=0.0)
    table = to_phase_response(cell, drive, WAVELENGTH, validate=False)
    aa = np.array([float(a) * np.exp(1j * float(p)) for a, p in zip(table["amplitude"], table["phase_rad"])])
    samples = subpixel_samples(cell, drive, pattern, WAVELENGTH, **kwargs)
    assert np.max(np.abs(samples.values - aa[pattern])) <= 2e-9
    berreman = dict(kwargs, method="berreman", fringing_um=1.0, oversampling=(2, 2))
    mirror = dataclasses.replace(cell, mirror_reflectance=1.0)  # (over a lossy mirror the Berreman a-a overshoots)
    a = subpixel_samples(mirror, drive, pattern, WAVELENGTH, **berreman)
    m = subpixel_samples(mirror, drive, pattern, WAVELENGTH, coupling="include", **berreman)
    bb_phase = np.exp(-1j * np.angle(m.values[..., 1, 1]))
    assert np.max(np.abs(m.values[..., 0, 0] * bb_phase - a.values)) <= 3e-9


# ------------------------------------------------------------------------------------------------ the adapter's opt-in


def test_subpixel_entries_are_refused_by_a_contract_without_them(cell, drive, monkeypatch):
    # A contract like 0.18.0's: no SubpixelFieldV1 and patterns without subpixel_fields (no os-optics needed).
    pattern_fields = {name: None for name in ("kind", "content", "file_name", "sha256")}
    fake = types.SimpleNamespace(UniformPatternV1=types.SimpleNamespace(model_fields=pattern_fields),
                                 FilePatternV1=types.SimpleNamespace(model_fields=pattern_fields))
    monkeypatch.setattr(adapter, "_contract", lambda: fake)
    assert adapter.missing_subpixel_support() == adapter.SUBPIXEL_CONTRACT
    samples = subpixel_samples(cell, drive, _grating(), WAVELENGTH, pitch_mm=PITCH, fill_factor=1.0, oversampling=(2, 2),
                               fringing_um=1.0)
    pattern = {"kind": "FILE", "content": "LEVELS", "file_name": "pattern.npy", "sha256": "a" * 64}
    for call in (lambda: to_subpixel_field(samples, "field.npy", validate=False),
                 lambda: with_subpixel_fields(pattern, [{"file_name": "field.npy"}], validate=False)):
        with pytest.raises(EngineSupportError, match="SubpixelFieldV1.*FilePatternV1.subpixel_fields.*#237") as info:
            call()
        assert isinstance(info.value, ImportError)


@engine
def test_subpixel_entries_follow_the_installed_contract(cell, drive):
    # Without them: refused, naming what is missing, validated or not. An engine with sub-pixel fields: the entry and the
    # pattern validate, and the pattern without them is unchanged.
    samples = subpixel_samples(cell, drive, _grating(), WAVELENGTH, pitch_mm=PITCH, fill_factor=1.0, oversampling=(2, 2),
                               fringing_um=1.0)
    pattern = {"kind": "FILE", "content": "LEVELS", "file_name": "pattern.npy", "sha256": "a" * 64}
    if not has_subpixel_contract():
        for validate in (True, False):
            with pytest.raises(EngineSupportError, match="has no SubpixelFieldV1"):
                to_subpixel_field(samples, "field.npy", validate=validate)
            with pytest.raises(EngineSupportError, match="has no SubpixelFieldV1"):
                with_subpixel_fields(pattern, [{}], validate=validate)
        return
    entry = to_subpixel_field(samples, "field.npy")
    assert with_subpixel_fields(pattern, [entry])["subpixel_fields"] == [entry]


@engine
def test_device_plane_field_takes_the_samples_in_place_of_the_pixels(cell, drive):
    # Any engine: the adapter's own evaluation. No transition at one sample per pixel is the per-pixel field
    # (the tables' and the samples' 1e-9 grids); with a transition the field sits at the sample centres, and a
    # uniform pattern's field is its pixels' on every sample.
    pattern = _grating()
    grid = dict(pitch_mm=(0.008, 0.008), fill_factor=0.93)
    model = to_modulator_model(cell, drive, [WAVELENGTH], pixel_count=(24, 4), **grid)
    rng = np.random.default_rng(5)
    incident = rng.normal(size=(4, 24, 2)) + 1j * rng.normal(size=(4, 24, 2))
    per_pixel = device_plane_field(model, pattern, incident, WAVELENGTH)
    one = subpixel_samples(cell, drive, pattern, WAVELENGTH, oversampling=(1, 1), fringing_um=0.0, **grid)
    field = device_plane_field(model, pattern, incident, WAVELENGTH, subpixel=one)
    assert field.oversampling == (1, 1) and per_pixel.oversampling is None
    assert np.max(np.abs(field.field - per_pixel.field)) <= 2e-9 * float(np.max(np.abs(per_pixel.field)))
    fine = subpixel_samples(cell, drive, pattern, WAVELENGTH, oversampling=(4, 2), fringing_um=1.5, **grid)
    smooth = device_plane_field(model, pattern, lambda x, y: np.stack([np.ones_like(x), 0j * x], axis=-1), WAVELENGTH,
                                subpixel=fine)
    assert smooth.field.shape == (8, 96, 2)
    x, y = sample_centres_mm((24, 4), (0.008, 0.008), 0.93, (4, 2))
    assert np.array_equal(smooth.x_mm, x) and np.array_equal(smooth.y_mm, y)
    assert smooth.reflected_power_ratio == pytest.approx(0.93 * 0.9, rel=1e-8)  # lossless cell: R_m times the fill
    uniform = np.full((4, 24), 11)
    flat = subpixel_samples(cell, drive, uniform, WAVELENGTH, oversampling=(3, 3), fringing_um=2.0, **grid)
    held = device_plane_field(model, uniform, (1, 0), WAVELENGTH).field
    assert np.max(np.abs(device_plane_field(model, uniform, (1, 0), WAVELENGTH, subpixel=flat).field
                         - _held(held, (3, 3)))) <= 2e-9
    # the samples must belong to this grid and wavelength, and an a-a field beside a matrix response is refused
    other = subpixel_samples(cell, drive, pattern, WAVELENGTH, pitch_mm=(0.008, 0.008), fill_factor=0.9,
                             oversampling=(2, 2), fringing_um=1.0)
    with pytest.raises(ValueError, match="fill factor"):
        device_plane_field(model, pattern, (1, 0), WAVELENGTH, subpixel=other)
    with pytest.raises(ValueError, match="shape"):
        device_plane_field(model, pattern, np.zeros((4, 24, 2)), WAVELENGTH, subpixel=fine)


@engine
def test_device_plane_field_compares_the_geometry_as_numbers_and_checks_the_pattern(cell, drive):
    # A hand-written model may spell the pitch and fill factor differently ("0.0080", "8e-3", "0.930"): equal numbers
    # are the same geometry. Samples of another level pattern are refused (the engine's entry binds only the bytes).
    pattern = _grating()
    grid = dict(pitch_mm=(0.008, 0.008), fill_factor=0.93)
    model = to_modulator_model(cell, drive, [WAVELENGTH], pixel_count=(24, 4), **grid)
    samples = subpixel_samples(cell, drive, pattern, WAVELENGTH, oversampling=(2, 2), fringing_um=1.0, **grid)
    assert np.array_equal(samples.levels, pattern)
    expected = device_plane_field(model, pattern, (1, 0), WAVELENGTH, subpixel=samples).field
    respelled = dict(model, pitch_mm=["0.0080", "8e-3"], fill_factor="0.930")
    assert np.array_equal(device_plane_field(respelled, pattern, (1, 0), WAVELENGTH, subpixel=samples).field, expected)
    with pytest.raises(ValueError, match="fill factor"):
        device_plane_field(dict(model, fill_factor="0.9300001"), pattern, (1, 0), WAVELENGTH, subpixel=samples)
    with pytest.raises(ValueError, match="another level pattern"):
        device_plane_field(model, np.roll(pattern, 1, axis=1), (1, 0), WAVELENGTH, subpixel=samples)
    # samples for another pixel count name the count, not the pattern (whose shape differs as well)
    narrow = subpixel_samples(cell, drive, pattern[:, :12], WAVELENGTH, oversampling=(2, 2), fringing_um=1.0, **grid)
    with pytest.raises(ValueError, match=r"is for \[12, 4\] pixels, the model has \[24, 4\]"):
        device_plane_field(model, pattern, (1, 0), WAVELENGTH, subpixel=narrow)
    unstated = dataclasses.replace(samples, levels=None)  # a hand-built SubpixelSamples states no pattern
    assert np.array_equal(device_plane_field(model, np.roll(pattern, 1, axis=1), (1, 0), WAVELENGTH,
                                             subpixel=unstated).field, expected)


@engine_subpixel
def test_the_entry_and_the_pattern_round_trip_through_the_engine_contract(cell, drive):
    contract = adapter._contract()
    samples = subpixel_samples(cell, drive, _grating(), WAVELENGTH, pitch_mm=(0.008, 0.008), fill_factor=0.93,
                               oversampling=(4, 2), fringing_um=1.5)
    entry = to_subpixel_field(samples, "field.npy")
    assert entry == {"wavelength_nm": "532", "oversampling": [4, 2], "file_name": "field.npy", "sha256": samples.sha256,
                     "data_kind": "INDEPENDENTLY_COMPUTED", "source": samples.source}
    assert contract.SubpixelFieldV1.model_validate(entry).model_dump(mode="json") == entry
    for pattern in ({"kind": "FILE", "content": "LEVELS", "file_name": "pattern.npy", "sha256": "a" * 64},
                    {"kind": "UNIFORM", "content": "LEVELS", "value": "3"}):
        stated = with_subpixel_fields(pattern, [entry])
        model = {"FILE": contract.FilePatternV1, "UNIFORM": contract.UniformPatternV1}[pattern["kind"]]
        assert model.model_validate(stated).model_dump(mode="json") == stated
        assert {k: v for k, v in stated.items() if k != "subpixel_fields"} == model.model_validate(pattern).model_dump(mode="json")
    # the engine's own array check takes the file's array (shape, finite values, passivity)
    from os_optics.optics.modulator import subpixel_problem

    array = np.load(io.BytesIO(samples.npy_bytes()), allow_pickle=False)
    assert subpixel_problem(array, (4, 2), (24, 4), 1e-8) is None
    with pytest.raises(ValueError, match="oversampling|1 to 16"):
        contract.SubpixelFieldV1.model_validate({**entry, "oversampling": [17, 1]})
    with pytest.raises(ValueError, match="at least one"):
        with_subpixel_fields({"kind": "UNIFORM", "content": "LEVELS", "value": "3"}, [])


def test_samples_dataclass_is_exported():
    assert SubpixelSamples.__name__ in adapter.__all__
