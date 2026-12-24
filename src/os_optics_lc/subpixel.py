"""Reflected field of a pixel pattern finer than one pixel, with a declared inter-pixel transition (issue #10, LC side).

:func:`pattern_field` holds each pixel's field constant across the pixel (the local 1D approximation, ``device.py``).
:func:`subpixel_field` samples the field ``s_x x s_y`` times per pixel and lets the phase step between two pixels take a
width, with the simplest model that uses this library's own cell physics:

1. **Drive.** Each pixel electrode, taken over its whole pitch cell, carries its level's RMS voltage (the
   :class:`DriveMap`). Every pixel is driven with the same waveform shape and polarity (frame inversion), so the RMS of
   a linear combination of pixel potentials is the same combination of their RMS voltages. PWM or bit-plane drive
   breaks this: each level then has its own waveform, and the RMS of the combination is below the combination of the
   RMS values wherever the shapes differ, so the transition's voltages come out too high.
2. **Transition (declared, not solved).** The RMS voltage that acts on the liquid crystal at a lateral point is that
   pixel voltage map convolved with an isotropic Gaussian of standard deviation ``fringing_um``. Outside the array the
   edge pixels are extended. The Gaussian stands in for the fringing field between electrodes and the lateral elastic
   coupling of the director together: its width is an input (to be calibrated, e.g. against a measured grating
   efficiency, or taken from a 2D cell solution), not a result of this library. ``fringing_um = 0`` is the local 1D
   model.
3. **Local 1D response.** Each sample reflects as an infinite uniform cell at its local voltage: the 1D Frank-Oseen
   director (:func:`solve_director`) and the round trip (:func:`reflect`, Jones or Berreman), exactly as a pixel of
   :func:`pattern_field` does at its level voltage.

Sampling (the os-optics ``SubpixelFieldV1`` layout). The samples tile each pixel's active aperture, ``a = pitch
sqrt(fill_factor)`` per axis, in ``s_x x s_y`` equal parts. Sample ``(i, j)`` of pixel ``(r, c)`` is entry ``[r s_y +
i][c s_x + j]``, centred at ``x = x_c + ((j + 1/2) / s_x - 1/2) a_x`` and ``y = y_r + (1/2 - (i + 1/2) / s_y) a_y``
(``x_c = (c - (N_x - 1) / 2) pitch_x``, ``y_r = ((N_y - 1) / 2 - r) pitch_y``: sample columns along +X, sample rows along
-Y, as the pixels). The local voltage is taken at the sample centre.

What this does not model: the true shape of the transition (a 2D director solution is not Gaussian in general, and it is
asymmetric about a boundary when the pretilt has a lateral component: reverse-tilt domains, disclinations); any
dependence of the width on the levels on either side (beyond what the nonlinear voltage-to-phase curve gives); twist and
in-plane director rotation; polarity-inverted neighbours (column or pixel inversion); PWM or bit-plane drive (step 1);
electrostatic weights that follow the liquid crystal's dielectric state rather than a fixed kernel; the gaps' own field
and light reflected from the gaps; the field's variation within one sample. The local-voltage step is accurate where the
voltage varies slowly on the scale of the cell gap, which a transition of a few micrometres only marginally does: read
the result as a defensible estimate of the smoothing, not as a fringing-field solution (``docs/MODEL_BOUNDARIES.md``).

Uniform patterns and ``fringing_um = 0`` are exact limits: every sample then takes its own pixel's level entry,
computed by the same :func:`lookup_table` call as the per-pixel tables (``lookup_table(cell, drive, wavelength_nm)``,
every level of the drive), so the sub-pixel field equals the per-pixel field bit for bit.

Cost: one director solve per distinct local voltage (about 1 ms with the Jones method, ``n_z`` 128), plus one per drive
level. A periodic pattern has few distinct voltages; a random one up to one per sample, which ``voltage_step_v``
bounds by rounding the off-level local voltages to a grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import erf

from .cell import Cell, DriveMap, _one_warning_per_call
from .device import LookupTable, PhaseReference, _lookup_table, _Point, _solve_voltages
from .director import DEFAULT_N_Z, DEFAULT_TOL
from .optics import Incident, Method, _reflect

#: The most samples per pixel along either axis (the os-optics contract's ``MAX_SUBPIXEL_OVERSAMPLING``).
MAX_OVERSAMPLING = 16
#: The Gaussian is truncated where its two tails hold less than ``erfc(TRUNCATION_SIGMAS / sqrt 2)`` (about ``1e-15``).
TRUNCATION_SIGMAS = 8.0


def _oversampling(oversampling: Sequence[int]) -> tuple[int, int]:
    values = tuple(oversampling)
    if len(values) != 2 or not all(int(s) == s and 1 <= s <= MAX_OVERSAMPLING for s in values):
        raise ValueError(f"oversampling is (s_x, s_y), each an integer 1 .. {MAX_OVERSAMPLING}")
    return int(values[0]), int(values[1])


def _levels(gray_pattern: np.ndarray, drive: DriveMap) -> np.ndarray:
    pattern = np.asarray(gray_pattern)
    if pattern.ndim != 2 or pattern.size == 0:
        raise ValueError("gray_pattern is a non-empty [row][column] array")
    if not np.issubdtype(pattern.dtype, np.integer):
        if not np.all(np.isfinite(pattern)) or not np.all(pattern == np.round(pattern)):
            raise ValueError("gray_pattern holds integer drive levels")
    pattern = pattern.astype(np.int64)
    for level in (int(pattern.min()), int(pattern.max())):
        drive.voltage(level)
    return pattern


def _geometry(pitch_mm: Sequence[float], fill_factor: float, fringing_um: float) -> tuple[float, float, float, float]:
    px, py = (float(p) for p in pitch_mm)
    fill = float(fill_factor)
    sigma = float(fringing_um)
    if not (math.isfinite(px) and math.isfinite(py) and px > 0 and py > 0):
        raise ValueError("pitch_mm is (x, y), both positive")
    if not (math.isfinite(fill) and 0 < fill <= 1):
        raise ValueError("fill_factor is in (0, 1]")
    if not (math.isfinite(sigma) and sigma >= 0):
        raise ValueError("fringing_um is a finite width >= 0 (0: the local 1D model)")
    return px, py, fill, sigma


def sample_offsets_mm(pitch_mm: Sequence[float], fill_factor: float, oversampling: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """``(dx[j], dy[i])``: the centre of sample ``(i, j)`` relative to its pixel's centre (module docstring)."""

    px, py, fill, _ = _geometry(pitch_mm, fill_factor, 0.0)
    sx, sy = _oversampling(oversampling)
    root = math.sqrt(fill)
    return ((np.arange(sx) + 0.5) / sx - 0.5) * px * root, (0.5 - (np.arange(sy) + 0.5) / sy) * py * root


def sample_centres_mm(pixel_count: Sequence[int], pitch_mm: Sequence[float], fill_factor: float,
                      oversampling: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """``(x_mm[sample column], y_mm[sample row])`` of the samples of a ``pixel_count`` = ``[columns, rows]`` array, with
    the os-optics pixel indexing (column 0 at -X, row 0 at +Y; module docstring)."""

    nx, ny = int(pixel_count[0]), int(pixel_count[1])
    px, py = (float(p) for p in pitch_mm)
    dx, dy = sample_offsets_mm(pitch_mm, fill_factor, oversampling)
    x_c = (np.arange(nx) - (nx - 1) / 2) * px
    y_r = ((ny - 1) / 2 - np.arange(ny)) * py
    return (x_c[:, None] + dx[None, :]).ravel(), (y_r[:, None] + dy[None, :]).ravel()


def _axis_weights(offsets_mm: np.ndarray, pitch: float, sigma_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """``(n, w)``: ``w[k, m]`` is the share of the Gaussian about sample offset ``offsets_mm[k]`` that falls on the pitch
    cell ``n[m]`` pitches away along the axis (``n = 0``: the sample's own pixel)."""

    reach = int(math.ceil((TRUNCATION_SIGMAS * sigma_mm + pitch) / pitch))
    n = np.arange(-reach, reach + 1)
    scale = math.sqrt(2.0) * sigma_mm
    upper = (n[None, :] * pitch + pitch / 2 - offsets_mm[:, None]) / scale
    lower = (n[None, :] * pitch - pitch / 2 - offsets_mm[:, None]) / scale
    return n, 0.5 * (erf(upper) - erf(lower))


def local_voltages(
    drive: DriveMap,
    gray_pattern: np.ndarray,
    *,
    pitch_mm: Sequence[float],
    fill_factor: float = 1.0,
    oversampling: Sequence[int],
    fringing_um: float,
) -> np.ndarray:
    """The local RMS voltage at every sample (module docstring, steps 1 and 2): shape ``(rows s_y, columns s_x)``.

    Computed as each sample's own pixel voltage plus the Gaussian-weighted differences to its neighbours, separably
    (along the rows, then across them; the Gaussian truncated at :data:`TRUNCATION_SIGMAS` and its weights taken to
    sum to 1 per axis), so a pattern that is uniform, or uniform along an axis, has no transition along it to the last
    bit, and ``fringing_um = 0`` returns each pixel's voltage on all of its samples."""

    pattern = _levels(gray_pattern, drive)
    px, py, fill, sigma = _geometry(pitch_mm, fill_factor, fringing_um)
    sx, sy = _oversampling(oversampling)
    volts = np.asarray(drive.voltages_v, dtype=float)[pattern]
    own = np.repeat(np.repeat(volts, sy, axis=0), sx, axis=1)
    if sigma == 0.0:
        return own
    sigma_mm = sigma * 1e-3
    dx, dy = sample_offsets_mm((px, py), fill, (sx, sy))
    nx, wx = _axis_weights(dx, px, sigma_mm)
    ny, wy = _axis_weights(dy, py, sigma_mm)
    rx, ry = int(nx[-1]), int(ny[-1])
    rows, columns = volts.shape
    padded = np.pad(volts, ((ry, ry), (rx, rx)), mode="edge")
    centre = padded[:, rx:rx + columns]  # (rows + 2 ry, columns): each padded row at the sample's own column
    out = np.empty_like(own)
    for j in range(sx):
        # along the row: D[r', c] = sum_m wx[j, m] (V[r', c + m] - V[r', c])
        along = np.zeros_like(centre)
        for m, n in enumerate(nx):
            if n != 0 and wx[j, m] != 0.0:
                along += wx[j, m] * (padded[:, rx + n:rx + n + columns] - centre)
        mine = along[ry:ry + rows]
        for i in range(sy):
            # across the rows (the neighbour n pitches toward +Y is row r - n), the kernel normalized to 1 per axis:
            # V = V_own + D[r] + sum_n wy[i, n] ((D[r - n] - D[r]) + (V[r - n, c] - V[r, c]))
            delta = mine.copy()
            for k, n in enumerate(ny):
                if n != 0 and wy[i, k] != 0.0:
                    band = slice(ry - n, ry - n + rows)
                    delta += wy[i, k] * ((along[band] - mine) + (centre[band] - volts))
            out[i::sy, j::sx] = volts + delta
    return np.maximum(out, 0.0)


@dataclass(frozen=True)
class SubpixelField:
    """The per-sample reflection of a pattern (module docstring). ``table`` holds every distinct response: its first
    ``drive_levels`` rows are ``lookup_table(cell, drive, wavelength_nm, incident=...)`` (every level of the drive, in
    order), the rest the off-level local voltages in increasing order; ``table.levels`` numbers its rows. ``index[row,
    column]`` (shape ``(rows s_y, columns s_x)``) is each sample's row of ``table``, ``voltages_v`` its local voltage,
    ``levels`` the pattern. ``x_mm`` / ``y_mm``: the sample centres (os-optics indexing, module docstring)."""

    table: LookupTable
    drive_levels: int
    index: np.ndarray
    voltages_v: np.ndarray
    levels: np.ndarray
    oversampling: tuple[int, int]
    pitch_mm: tuple[float, float]
    fill_factor: float
    fringing_um: float
    x_mm: np.ndarray
    y_mm: np.ndarray
    scope: str = ("local 1D per sample at a Gaussian-smoothed RMS voltage (a declared inter-pixel transition, not a "
                  "fringing-field solution)")

    def jones(self, phase_reference: PhaseReference = "MIRROR") -> np.ndarray:
        """Each sample's reflection matrix (device frame, relative to an ideal mirror, ``sqrt(mirror_reflectance)``
        included), shape ``(rows s_y, columns s_x, 2, 2)``; ``"ORTHOGONAL"`` divides each by ``exp(i
        orthogonal_phase_rad)`` of its response, as :func:`pattern_field` does."""

        if phase_reference not in ("MIRROR", "ORTHOGONAL"):
            raise ValueError("phase_reference is 'MIRROR' or 'ORTHOGONAL'")
        matrices = self.table.jones[self.index]
        if phase_reference == "ORTHOGONAL":
            matrices = matrices * np.exp(-1j * self.table.orthogonal_phase_rad[self.index])[..., None, None]
        return matrices

    def reflected(self, incident, phase_reference: PhaseReference = "MIRROR") -> np.ndarray:
        """The reflected tangential ``(E_x, E_y)`` at every sample for ``incident``: a Jones vector (uniform) or an
        array ``(rows s_y, columns s_x, 2)`` sampled at the sample centres."""

        shape = self.index.shape
        jones_in = np.asarray(incident, dtype=complex)
        if jones_in.shape == (2,):
            jones_in = np.broadcast_to(jones_in, (*shape, 2))
        if jones_in.shape != (*shape, 2):
            raise ValueError(f"incident is a Jones vector (2,) or an array of shape {(*shape, 2)}")
        return np.einsum("rcij,rcj->rci", self.jones(phase_reference), jones_in)


@_one_warning_per_call
def subpixel_field(
    cell: Cell,
    drive: DriveMap,
    gray_pattern: np.ndarray,
    wavelength_nm: float,
    *,
    pitch_mm: Sequence[float],
    fill_factor: float = 1.0,
    oversampling: Sequence[int],
    fringing_um: float,
    incident: Incident | None = None,
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    voltage_step_v: float | None = None,
) -> SubpixelField:
    """The per-sample reflection of the ``[row][column]`` level array ``gray_pattern`` at ``wavelength_nm`` (module
    docstring): ``oversampling`` ``(s_x, s_y)`` samples per pixel on the active apertures of a ``pitch_mm`` = ``(x, y)``
    grid with ``fill_factor``, the transition a Gaussian of standard deviation ``fringing_um`` (um) of the RMS voltage.
    ``incident`` sets the incidence direction (default: normal incidence, polarized along the modulated axis, as
    :func:`lookup_table`). ``voltage_step_v``: round each local voltage that is not its own pixel's level voltage to
    this grid (V), so a non-periodic pattern needs at most ``(V_max - V_min) / voltage_step_v`` extra director solves;
    samples at their level voltage stay exact."""

    pattern = _levels(gray_pattern, drive)
    px, py, fill, sigma = _geometry(pitch_mm, fill_factor, fringing_um)
    sx, sy = _oversampling(oversampling)
    voltages = local_voltages(drive, pattern, pitch_mm=(px, py), fill_factor=fill, oversampling=(sx, sy), fringing_um=sigma)
    own_level = np.repeat(np.repeat(pattern, sy, axis=0), sx, axis=1)
    level_voltage = np.asarray(drive.voltages_v, dtype=float)[own_level]
    off = voltages != level_voltage
    if voltage_step_v is not None:
        step = float(voltage_step_v)
        if not (math.isfinite(step) and step > 0):
            raise ValueError("voltage_step_v is a positive voltage step (or None: exact local voltages)")
        voltages = np.where(off, np.round(voltages / step) * step, voltages)
        off = voltages != level_voltage

    if incident is None:
        a = math.radians(cell.alignment_azimuth_deg)
        incident = Incident((math.cos(a), math.sin(a)))
    levels_table, branch, level_points = _lookup_table(cell, drive, wavelength_nm, levels=None, incident=incident,
                                                     method=method, n_z=n_z, tol=tol)
    extra = np.unique(voltages[off])
    index = own_level.copy()
    table = levels_table
    if extra.size:
        profiles = _solve_voltages(cell, extra.tolist(), n_z, tol)
        rows = [_reflect(cell, wavelength_nm, director=profiles[float(v)], incident=incident, method=method)
                for v in extra]
        results = [r for r, _ in rows]
        # the extra voltages' phases on the levels' branch (LookupTable, *Branch*)
        turns = branch.added_turns(level_points, [_Point.of(v, profiles[float(v)], row) for v, row in zip(extra, rows)])
        phase = np.array([r.phase_rad for r in results]) + 2 * math.pi * turns
        ortho = np.array([r.orthogonal_phase_rad for r in results])
        index[off] = drive.levels + np.searchsorted(extra, voltages[off])
        table = _extend(levels_table, extra, results, tuple(profiles[float(v)] for v in extra), phase, ortho,
                        branch.note())
        branch.finish(table.voltages_v, table.phase_rad, table.orthogonal_phase_rad)
    x_mm, y_mm = sample_centres_mm((pattern.shape[1], pattern.shape[0]), (px, py), fill, (sx, sy))
    return SubpixelField(table=table, drive_levels=drive.levels, index=index, voltages_v=voltages, levels=pattern,
                         oversampling=(sx, sy), pitch_mm=(px, py), fill_factor=fill, fringing_um=sigma, x_mm=x_mm, y_mm=y_mm)


def _extend(table: LookupTable, voltages: np.ndarray, results, directors, phase: np.ndarray,
            ortho: np.ndarray, branch: dict) -> LookupTable:
    """``table`` with the responses at ``voltages`` appended as rows ``len(table.levels) ..``, their two phases
    ``phase`` and ``ortho`` (on the table's branch), and ``branch`` as its ``sampling["phase_branch"]``."""

    def stack(name: str, extra) -> np.ndarray:
        return np.concatenate([getattr(table, name), np.array(extra)])

    sampling = dict(table.sampling)
    sampling["director_max_residual"] = max(sampling.get("director_max_residual", 0.0), max(d.residual for d in directors))
    sampling["director_max_step_rad"] = max(sampling.get("director_max_step_rad", 0.0), max(d.step_rad for d in directors))
    sampling["phase_branch"] = branch
    return LookupTable(
        wavelength_nm=table.wavelength_nm,
        levels=np.arange(len(table.levels) + len(voltages)),
        voltages_v=stack("voltages_v", voltages),
        jones=stack("jones", [r.jones_matrix for r in results]),
        phase_rad=stack("phase_rad", phase),
        orthogonal_phase_rad=stack("orthogonal_phase_rad", ortho),
        retardance_rad=stack("retardance_rad", phase - ortho),
        amplitude=stack("amplitude", [r.amplitude for r in results]),
        orthogonal_amplitude=stack("orthogonal_amplitude", [r.orthogonal_amplitude for r in results]),
        cross_amplitude=stack("cross_amplitude", [r.cross_amplitude for r in results]),
        power_ratio=stack("power_ratio", [r.power_ratio for r in results]),
        incident=table.incident,
        directors=table.directors + tuple(directors),
        sampling=sampling,
    )


__all__ = [
    "MAX_OVERSAMPLING",
    "SubpixelField",
    "local_voltages",
    "sample_centres_mm",
    "sample_offsets_mm",
    "subpixel_field",
]
