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

Solved transition (opt-in, ``director_2d=``, a :class:`~os_optics_lc.Director2D`). In place of the declared Gaussian,
:func:`~os_optics_lc.solve_director_row` solves the 2D x-z director and the self-consistent potential of the
pattern's row of pixels (``director2d.py``: lateral splay-bend elasticity, the director-dependent dielectric tensor,
electrodes with gaps, a common counter electrode), and each sample reflects as the uniform cell of its own column's
tilt profile (linear between the solver's node columns): the local-column optical approximation, no lateral
propagation inside the cell. The pattern must vary along one axis only (every row, or every column, the same); the
row is extended at its ends (``boundary="edge"``) or taken as one period (``"periodic"``, which solves one repeat of
a row that repeats itself). ``fringing_um`` is then 0 and ``voltage_step_v`` ``None``. The level rows of ``table``
are as for the Gaussian; the solved samples follow as one row per sample along the axis, each with its column's
bottom potential as its voltage and its modulated phase put within ``pi`` of its own pixel's level phase. A uniform
pattern reproduces the per-pixel field within ``1e-8`` where the table and the row use the same ``n_z``; at the
defaults (table ``n_z`` 128, :class:`~os_optics_lc.Director2D` ``n_z`` 32) they differ by the 1D discretization, up
to about 0.023 in the Jones elements for the test suite's synthetic VA and ECB cells (0.012 VA, 0.023 ECB). What this
does not model: patterns that vary along both axes, twist and in-plane rotation of the azimuth (held at the
alignment's; exact only where the pattern axis lies in the director's plane), weak anchoring, disclinations (the tilt
is a smooth field, so a reverse-tilt wall is smoothed over the grid), the gaps' own reflection, lateral optics inside
the cell (``docs/MODEL_BOUNDARIES.md``).

Solved transition of an x-y pattern (opt-in, ``director_3d=``, a :class:`~os_optics_lc.Director3D`). The pattern
taken as one tile of a doubly periodic pattern (``boundary="periodic"``, default: its smallest repeat is solved) or
extended by edge pixels on every side (``"edge"``), :func:`~os_optics_lc.solve_director_tile` solves the 3D x-y-z
director (tilt and azimuth free; ``K11``, ``K22``, ``K33``) and the self-consistent potential (``director3d.py``),
and each sample reflects as the uniform cell of its own column's profile, bilinear between the solver's node columns,
with the azimuth of each node where the column twists: the local-column optical approximation. This is the only path
that takes a pattern varying along both axes. ``fringing_um`` is then 0 and ``voltage_step_v`` ``None``; the table and
the samples' phases are as for ``director_2d`` (one row per distinct sample position, its phase within ``pi`` of its own
pixel's level phase). A twisted column turns its own b-b element, so the sample rows' ``orthogonal_phase_rad`` and
``retardance_rad`` (``phase_rad`` less it), each against the row's own b-b element, are not the a-a phase against one
reference: the tile's reference is the b-b element of each row's own pixel's level, ``table.sampling["director_3d"]
["own_level"]`` (one level per row of the table; ``SubpixelField.jones("ORTHOGONAL")`` and the engine's a-a form take
it), so ``phase_rad - orthogonal_phase_rad[own_level]`` is a sample's a-a phase against it. A uniform pattern
reproduces the per-pixel field within ``1e-8`` where the table and the tile use the same ``n_z``. What this does not model: weak anchoring, disclinations and defect cores (the director is one smooth
field of two angles; a state within ``CHART_MARGIN_DEG`` of the in-plane direction across the alignment, where the
chart is singular, raises), the gaps' own reflection, lateral optics inside the cell (``docs/MODEL_BOUNDARIES.md``).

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
from .director2d import Director2D, RowDirector, solve_director_row
from .director3d import Director3D, TileDirector, solve_director_tile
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
    ``levels`` the pattern. ``x_mm`` / ``y_mm``: the sample centres (os-optics indexing, module docstring).
    ``director_2d``: the solved row of a :class:`~os_optics_lc.Director2D` field (module docstring, *Solved
    transition*; ``None`` for the Gaussian one); ``director_3d``: the solved tile of a :class:`~os_optics_lc.Director3D`
    field (``None`` otherwise)."""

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
    director_2d: RowDirector | None = None
    director_3d: TileDirector | None = None

    def jones(self, phase_reference: PhaseReference = "MIRROR") -> np.ndarray:
        """Each sample's reflection matrix (device frame, relative to an ideal mirror, ``sqrt(mirror_reflectance)``
        included), shape ``(rows s_y, columns s_x, 2, 2)``; ``"ORTHOGONAL"`` divides each by ``exp(i
        orthogonal_phase_rad)`` of its response, as :func:`pattern_field` does. On the ``director_3d`` path it divides
        each by that of its own pixel's level instead (one constant at normal incidence): a twisted column's own b-b
        phase turns from sample to sample, and dividing by it would change the field's phase sample by sample."""

        if phase_reference not in ("MIRROR", "ORTHOGONAL"):
            raise ValueError("phase_reference is 'MIRROR' or 'ORTHOGONAL'")
        matrices = self.table.jones[self.index]
        if phase_reference == "ORTHOGONAL":
            rows = self.index
            if self.director_3d is not None:
                sx, sy = self.oversampling
                rows = np.repeat(np.repeat(self.levels, sy, axis=0), sx, axis=1)
            matrices = matrices * np.exp(-1j * self.table.orthogonal_phase_rad[rows])[..., None, None]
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
    director_2d: Director2D | None = None,
    director_3d: Director3D | None = None,
) -> SubpixelField:
    """The per-sample reflection of the ``[row][column]`` level array ``gray_pattern`` at ``wavelength_nm`` (module
    docstring): ``oversampling`` ``(s_x, s_y)`` samples per pixel on the active apertures of a ``pitch_mm`` = ``(x, y)``
    grid with ``fill_factor``, the transition a Gaussian of standard deviation ``fringing_um`` (um) of the RMS voltage.
    ``incident`` sets the incidence direction (default: normal incidence, polarized along the modulated axis, as
    :func:`lookup_table`). ``voltage_step_v``: round each local voltage that is not its own pixel's level voltage to
    this grid (V), so a non-periodic pattern needs at most ``(V_max - V_min) / voltage_step_v`` extra director solves;
    samples at their level voltage stay exact. ``director_2d``: solve the transition instead (module docstring,
    *Solved transition*; ``fringing_um`` is then 0 and ``voltage_step_v`` ``None``); ``director_3d``: solve it in 3D,
    for a pattern that may vary along both axes (module docstring, *Solved transition of an x-y pattern*)."""

    pattern = _levels(gray_pattern, drive)
    px, py, fill, sigma = _geometry(pitch_mm, fill_factor, fringing_um)
    sx, sy = _oversampling(oversampling)
    if director_3d is not None:
        if director_2d is not None:
            raise ValueError("give director_2d or director_3d, not both")
        return _solved_tile_field(cell, drive, pattern, wavelength_nm, (px, py), fill, (sx, sy), sigma, incident,
                                  method, n_z, tol, voltage_step_v, director_3d)
    if director_2d is not None:
        return _solved_field(cell, drive, pattern, wavelength_nm, (px, py), fill, (sx, sy), sigma, incident, method,
                             n_z, tol, voltage_step_v, director_2d)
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
        phase = np.array([r.phase_rad for r in results]) + 2 * math.pi * turns[:, 0]
        ortho = np.array([r.orthogonal_phase_rad for r in results]) + 2 * math.pi * turns[:, 1]
        index[off] = drive.levels + np.searchsorted(extra, voltages[off])
        table = _extend(levels_table, extra, results, tuple(profiles[float(v)] for v in extra), phase, ortho,
                        branch.note())
        branch.finish(table.voltages_v, table.phase_rad, table.orthogonal_phase_rad)
    x_mm, y_mm = sample_centres_mm((pattern.shape[1], pattern.shape[0]), (px, py), fill, (sx, sy))
    return SubpixelField(table=table, drive_levels=drive.levels, index=index, voltages_v=voltages, levels=pattern,
                         oversampling=(sx, sy), pitch_mm=(px, py), fill_factor=fill, fringing_um=sigma, x_mm=x_mm, y_mm=y_mm)


def pattern_axis(gray_pattern: np.ndarray) -> str | None:
    """``"X"`` where every row of the ``[row][column]`` pattern is the same (it varies along +X, or nowhere), ``"Y"``
    where every column is (it varies along Y only), ``None`` where it varies along both."""

    pattern = np.asarray(gray_pattern)
    if np.all(pattern == pattern[:1, :]):
        return "X"
    if np.all(pattern == pattern[:, :1]):
        return "Y"
    return None


def _solved_field(cell, drive, pattern, wavelength_nm, pitch, fill, oversampling, sigma, incident, method, n_z, tol,
                  voltage_step_v, options: Director2D) -> SubpixelField:
    """:func:`subpixel_field` with the transition solved by :func:`solve_director_row` (module docstring, *Solved
    transition*)."""

    if not isinstance(options, Director2D):
        raise ValueError("director_2d is a Director2D")
    if sigma != 0.0:
        raise ValueError("director_2d solves the transition: leave fringing_um at 0 (no declared Gaussian)")
    if voltage_step_v is not None:
        raise ValueError("director_2d solves each sample's column: voltage_step_v does not apply")
    axis = pattern_axis(pattern)
    if axis is None:
        raise ValueError("director_2d solves a row of pixels: the pattern must vary along one axis only (all its rows, "
                         "or all its columns, the same); director_3d solves a pattern that varies along both")
    (px, py), (sx, sy) = pitch, oversampling
    pitch_um = 1e3 * (px if axis == "X" else py)
    gap = pitch_um * (1 - math.sqrt(fill)) if options.electrode_gap_um is None else float(options.electrode_gap_um)
    # the row's pixels in increasing coordinate along the axis (os-optics: column 0 at -X, row 0 at +Y)
    line = pattern[0, :] if axis == "X" else pattern[::-1, 0]
    shift_um = 0.0
    if options.boundary == "periodic":  # solve one period of a row that repeats itself
        period = next(k for k in range(1, line.size + 1)
                      if line.size % k == 0 and np.array_equal(line, np.roll(line, k)))
        shift_um = 0.5 * (line.size - period) * pitch_um  # the full row's coordinate to the period's
        line = line[:period]
    voltages = np.asarray(drive.voltages_v, dtype=float)[line]
    row = solve_director_row(cell, voltages, pitch_um=pitch_um, electrode_gap_um=gap,
                             nodes_per_pixel=options.nodes_per_pixel, n_z=options.n_z, tol=options.tol,
                             axis_azimuth_deg=0.0 if axis == "X" else 90.0, k22_pn=options.k22_pn,
                             pad_pixels=options.pad_pixels(cell, pitch_um), escapes=options.escapes)

    if incident is None:
        a = math.radians(cell.alignment_azimuth_deg)
        incident = Incident((math.cos(a), math.sin(a)))
    levels_table, _, _ = _lookup_table(cell, drive, wavelength_nm, levels=None, incident=incident, method=method,
                                       n_z=n_z, tol=tol)
    rows, columns = pattern.shape
    x_mm, y_mm = sample_centres_mm((columns, rows), (px, py), fill, (sx, sy))
    along = x_mm if axis == "X" else y_mm  # one distinct response per sample along the axis
    own = (pattern[0, np.arange(along.size) // sx] if axis == "X" else pattern[np.arange(along.size) // sy, 0])
    profiles = [row.profile_at(1e3 * s + shift_um) for s in along]
    results = [_reflect(cell, wavelength_nm, director=p, incident=incident, method=method)[0] for p in profiles]
    raw = np.array([r.phase_rad for r in results])
    # each row's modulated phase within pi of its own pixel's level (the 2D rows have no voltage to carry a branch in)
    phase = raw + 2 * math.pi * np.round((levels_table.phase_rad[own] - raw) / (2 * math.pi))
    ortho = np.array([r.orthogonal_phase_rad for r in results])
    bottom = np.array([p.voltage_v for p in profiles])
    branch = {**levels_table.sampling["phase_branch"], "director_2d": "within pi of the own pixel's level"}
    table = _extend(levels_table, bottom, results, tuple(profiles), phase, ortho, branch)
    table.sampling["director_2d"] = {
        "axis": axis, "boundary": options.boundary, "pad_pixels": row.pixels.start, "electrode_gap_um": gap,
        "nodes_per_pixel": row.nodes_per_pixel, "n_z": row.n_z, "tolerance": row.tolerance, "residual": row.residual,
        "iterations": row.iterations, "min_eigenvalue": row.min_eigenvalue, "seconds": row.seconds,
        "escapes": options.escapes,
    }
    k = drive.levels + np.arange(along.size)
    index = np.broadcast_to(k[None, :], (rows * sy, columns * sx)) if axis == "X" else \
        np.broadcast_to(k[:, None], (rows * sy, columns * sx))
    voltages_v = bottom[None, :] if axis == "X" else bottom[:, None]
    return SubpixelField(
        table=table, drive_levels=drive.levels, index=np.array(index), voltages_v=np.array(
            np.broadcast_to(voltages_v, (rows * sy, columns * sx))), levels=pattern, oversampling=(sx, sy),
        pitch_mm=(px, py), fill_factor=fill, fringing_um=0.0, x_mm=x_mm, y_mm=y_mm,
        scope=("2D x-z director with the self-consistent field across a row of pixels (lateral elasticity and "
               "fringing solved), local-column optics per sample"),
        director_2d=row,
    )


def _smallest_period(pattern: np.ndarray, axis: int) -> int:
    n = pattern.shape[axis]
    return next(k for k in range(1, n + 1) if n % k == 0 and np.array_equal(pattern, np.roll(pattern, k, axis=axis)))


def _solved_tile_field(cell, drive, pattern, wavelength_nm, pitch, fill, oversampling, sigma, incident, method, n_z,
                       tol, voltage_step_v, options: Director3D) -> SubpixelField:
    """:func:`subpixel_field` with the transition solved by :func:`solve_director_tile` (module docstring, *Solved
    transition of an x-y pattern*)."""

    if not isinstance(options, Director3D):
        raise ValueError("director_3d is a Director3D")
    if sigma != 0.0:
        raise ValueError("director_3d solves the transition: leave fringing_um at 0 (no declared Gaussian)")
    if voltage_step_v is not None:
        raise ValueError("director_3d solves each sample's column: voltage_step_v does not apply")
    (px, py), (sx, sy) = pitch, oversampling
    pitch_um = (1e3 * px, 1e3 * py)
    gaps = options.gaps(pitch_um, fill)
    rows, columns = pattern.shape
    tile = pattern
    if options.boundary == "periodic":  # solve the smallest repeat of a pattern that repeats itself
        tile = pattern[:_smallest_period(pattern, 0), :_smallest_period(pattern, 1)]
    # the full pattern's coordinates to the tile's (both centred on their own middle; os-optics: row 0 at +Y)
    shift_x = 0.5 * (columns - tile.shape[1]) * pitch_um[0]
    shift_y = -0.5 * (rows - tile.shape[0]) * pitch_um[1]
    voltages = np.asarray(drive.voltages_v, dtype=float)[tile]
    solved = solve_director_tile(cell, voltages, pitch_um=pitch_um, k22_pn=options.k22_pn, electrode_gap_um=gaps,
                                 nodes_per_pixel=options.nodes_per_pixel, n_z=options.n_z, tol=options.tol,
                                 pad_pixels=options.pad_pixels(cell, pitch_um), escapes=options.escapes,
                                 azimuth=options.azimuth)

    if incident is None:
        a = math.radians(cell.alignment_azimuth_deg)
        incident = Incident((math.cos(a), math.sin(a)))
    levels_table, _, _ = _lookup_table(cell, drive, wavelength_nm, levels=None, incident=incident, method=method,
                                       n_z=n_z, tol=tol)
    x_mm, y_mm = sample_centres_mm((columns, rows), (px, py), fill, (sx, sy))
    period_x, period_y = solved.period_um
    own = np.repeat(np.repeat(pattern, sy, axis=0), sx, axis=1)
    tx = np.broadcast_to(1e3 * x_mm[None, :] + shift_x, own.shape)
    ty = np.broadcast_to(1e3 * y_mm[:, None] + shift_y, own.shape)
    # one response per distinct position in the tile (and own level: its phase branch), on a 1e-6 um grid
    kx = np.rint(((tx - solved.x_um[0]) % period_x) * 1e6).astype(np.int64) % round(period_x * 1e6)
    ky = np.rint(((ty - solved.y_um[0]) % period_y) * 1e6).astype(np.int64) % round(period_y * 1e6)
    _, first, inverse = np.unique(np.stack([kx.ravel(), ky.ravel(), own.ravel()], axis=1), axis=0,
                                  return_index=True, return_inverse=True)
    index = drive.levels + inverse.reshape(own.shape)
    positions = list(zip(tx.ravel()[first].tolist(), ty.ravel()[first].tolist()))
    owners = own.ravel()[first].tolist()
    profiles = [solved.profile_at(tx, ty) for tx, ty in positions]
    results = [_reflect(cell, wavelength_nm, director=p, incident=incident, method=method)[0] for p in profiles]
    raw = np.array([r.phase_rad for r in results])
    owner = np.array(owners)
    phase = raw + 2 * math.pi * np.round((levels_table.phase_rad[owner] - raw) / (2 * math.pi))
    ortho = np.array([r.orthogonal_phase_rad for r in results])
    bottom = np.array([p.voltage_v for p in profiles])
    branch = {**levels_table.sampling["phase_branch"], "director_3d": "within pi of the own pixel's level"}
    table = _extend(levels_table, bottom, results, tuple(profiles), phase, ortho, branch)
    table.sampling["director_3d"] = {
        "boundary": options.boundary, "tile_pixels": [int(tile.shape[1]), int(tile.shape[0])],
        "pad_pixels": [solved.columns.start, solved.rows.start], "electrode_gap_um": list(gaps),
        "k22_pn": solved.k22_pn, "azimuth": solved.azimuth, "nodes_per_pixel": solved.nodes_per_pixel,
        "n_z": solved.n_z, "tolerance": solved.tolerance, "residual": solved.residual,
        "iterations": solved.iterations, "min_eigenvalue": solved.min_eigenvalue, "seconds": solved.seconds,
        "escapes": options.escapes,
        # each row's own pixel's level: the reference of the tile's samples (module docstring, *Solved transition of an
        # x-y pattern*), where the rows' own orthogonal_phase_rad and retardance_rad are against their own b-b element
        "own_level": list(range(drive.levels)) + [int(g) for g in owners],
        "orthogonal_reference": "own_level",
    }
    return SubpixelField(
        table=table, drive_levels=drive.levels, index=index, voltages_v=bottom[index - drive.levels], levels=pattern,
        oversampling=(sx, sy), pitch_mm=(px, py), fill_factor=fill, fringing_um=0.0, x_mm=x_mm, y_mm=y_mm,
        scope=("3D x-y-z director with the self-consistent field on a doubly periodic tile of pixels (lateral "
               "elasticity, twist and fringing solved), local-column optics per sample"),
        director_3d=solved,
    )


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
    "pattern_axis",
    "local_voltages",
    "sample_centres_mm",
    "sample_offsets_mm",
    "subpixel_field",
]
