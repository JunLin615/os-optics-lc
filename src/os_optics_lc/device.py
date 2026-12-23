"""Drive look-up tables and pixel-pattern fields.

Fit scope of :func:`pattern_field`: the *local one-dimensional* approximation. Each pixel is an infinite uniform cell
driven at its own level: its reflected field is the per-level table entry times the incident field at that pixel. No
fringing field between neighbouring pixels, no lateral director elasticity, no pixel gap or diffraction inside the
cell. Phase steps between pixels are therefore ideal; real devices smooth them over a few micrometres (the cross-talk
that lowers the efficiency of short-period gratings), which this model does not predict.
:func:`os_optics_lc.subpixel_field` samples a pattern finer than one pixel with a declared transition width instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

from .cell import Cell, DriveMap
from .director import DEFAULT_N_Z, DEFAULT_TOL, DirectorProfile, solve_director
from .optics import Incident, Method, reflect

PhaseReference = Literal["MIRROR", "ORTHOGONAL"]


@dataclass(frozen=True)
class LookupTable:
    """Per-level reflection of a cell at one wavelength (see :class:`~os_optics_lc.optics.ReflectionResult` for the
    meaning of each quantity). Arrays are indexed like ``levels``. ``stroke_rad`` is ``phase_rad[-1] - phase_rad[0]``
    (signed: negative when the phase falls with level, as in an ECB cell). ``sampling`` holds the method, grid and
    convergence metadata, and ``sampling["cell"]`` the :class:`Cell` the table was computed for."""

    wavelength_nm: float
    levels: np.ndarray
    voltages_v: np.ndarray
    jones: np.ndarray
    phase_rad: np.ndarray
    orthogonal_phase_rad: np.ndarray
    retardance_rad: np.ndarray
    amplitude: np.ndarray
    orthogonal_amplitude: np.ndarray
    cross_amplitude: np.ndarray
    power_ratio: np.ndarray
    incident: Incident
    directors: tuple[DirectorProfile, ...]
    sampling: dict = field(default_factory=dict)

    @property
    def stroke_rad(self) -> float:
        return float(self.phase_rad[-1] - self.phase_rad[0])

    def index_of(self, levels: np.ndarray) -> np.ndarray:
        """Row of each requested level in this table (``ValueError`` for a level the table does not hold)."""

        levels = np.asarray(levels)
        pos = np.searchsorted(self.levels, levels)
        pos = np.clip(pos, 0, len(self.levels) - 1)
        if not np.all(self.levels[pos] == levels):
            missing = sorted(set(np.unique(levels).tolist()) - set(self.levels.tolist()))
            raise ValueError(f"the table holds no entry for levels {missing[:8]}")
        return pos


def _solve_voltages(cell: Cell, voltages: Sequence[float], n_z: int, tol: float) -> dict[float, DirectorProfile]:
    profiles: dict[float, DirectorProfile] = {}
    previous = None
    for voltage in sorted(set(float(v) for v in voltages)):
        previous = solve_director(cell, voltage, n_z=n_z, tol=tol, initial=previous)
        profiles[voltage] = previous
    return profiles


def lookup_table(
    cell: Cell,
    drive: DriveMap,
    wavelength_nm: float,
    *,
    levels: Sequence[int] | np.ndarray | None = None,
    incident: Incident | None = None,
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> LookupTable:
    """Reflection of every requested drive level (default: all of ``drive``) at ``wavelength_nm``. Director states are
    solved once per distinct voltage, in increasing voltage, each seeded with the previous one. ``incident`` sets the
    incidence direction and the Jones vector used for ``power_ratio`` (default: normal incidence, polarized along the
    modulated axis)."""

    if levels is None:
        level_array = np.arange(drive.levels)
    else:
        level_array = np.unique(np.asarray(levels, dtype=np.int64))
        if level_array.size == 0:
            raise ValueError("levels is not empty")
    for level in (level_array[0], level_array[-1]):
        drive.voltage(int(level))
    if incident is None:
        a = math.radians(cell.alignment_azimuth_deg)
        incident = Incident((math.cos(a), math.sin(a)))
    voltages = [drive.voltage(int(g)) for g in level_array]
    profiles = _solve_voltages(cell, voltages, n_z, tol)
    results = [reflect(cell, wavelength_nm, director=profiles[v], incident=incident, method=method) for v in voltages]
    return LookupTable(
        wavelength_nm=float(wavelength_nm),
        levels=level_array,
        voltages_v=np.array(voltages),
        jones=np.array([r.jones_matrix for r in results]),
        phase_rad=np.array([r.phase_rad for r in results]),
        orthogonal_phase_rad=np.array([r.orthogonal_phase_rad for r in results]),
        retardance_rad=np.array([r.retardance_rad for r in results]),
        amplitude=np.array([r.amplitude for r in results]),
        orthogonal_amplitude=np.array([r.orthogonal_amplitude for r in results]),
        cross_amplitude=np.array([r.cross_amplitude for r in results]),
        power_ratio=np.array([r.power_ratio for r in results]),
        incident=incident,
        directors=tuple(profiles[v] for v in voltages),
        sampling={
            **results[0].sampling,
            "cell": cell,
            "director_max_residual": max(p.residual for p in profiles.values()),
            "director_max_step_rad": max(p.step_rad for p in profiles.values()),
        },
    )


@dataclass(frozen=True)
class PatternField:
    """Reflected field of a pixel pattern: ``field[row, column]`` is the tangential ``(E_x, E_y)`` of that pixel (device
    frame, normalized to an ideal mirror at the reference plane). ``phase_reference`` ``"ORTHOGONAL"`` divides each
    pixel by ``exp(i orthogonal_phase_rad)`` of its level (the os-optics convention: the orthogonal axis is reflected
    unmodulated). ``table`` holds the levels the pattern uses; its per-level ``power_ratio`` (and ``table.incident``) is
    for the uniform incident field when one was given, and for a per-pixel incident array for a plane wave at normal
    incidence polarized along the modulated axis (the :func:`lookup_table` default), not for the given field. The power
    the pattern reflects is :attr:`power_ratio`."""

    field: np.ndarray
    levels: np.ndarray
    table: LookupTable
    phase_reference: PhaseReference
    scope: str = "local 1D: each pixel is an infinite uniform cell at its level (no fringing, no pixel gaps)"
    incident: np.ndarray | None = None

    @property
    def power_ratio(self) -> float:
        """Reflected over incident power of the pattern, ``sum |field|^2 / sum |incident|^2`` over the pixels (the
        pixels' field samples; at normal incidence, where the tangential field carries the flux; no fill factor)."""

        if self.incident is None:
            raise ValueError("the incident field was not recorded")
        if self.table.incident.polar_deg != 0.0:
            raise ValueError("power_ratio sums the tangential field: normal incidence only (see table.power_ratio)")
        incident = float(np.sum(np.abs(self.incident) ** 2))
        if incident == 0.0:
            raise ValueError("no light is incident on the pattern")
        return float(np.sum(np.abs(self.field) ** 2)) / incident


def _incident_array(incident, shape: tuple[int, int]) -> tuple[np.ndarray, Incident | None]:
    """The per-pixel incident Jones array and the uniform :class:`Incident` it came from (``None`` for a per-pixel
    array: the table then uses the :func:`lookup_table` default)."""

    if isinstance(incident, Incident):
        return np.broadcast_to(np.array(incident.jones, dtype=complex), (*shape, 2)), incident
    array = np.asarray(incident, dtype=complex)
    if array.shape == (2,):
        return np.broadcast_to(array, (*shape, 2)), Incident(tuple(array))
    if array.shape != (*shape, 2):
        raise ValueError(f"incident is a Jones vector (2,), an Incident or an array of shape {(*shape, 2)}")
    return array, None


def pattern_field(
    cell: Cell,
    drive: DriveMap,
    gray_pattern: np.ndarray,
    incident,
    wavelength_nm: float,
    *,
    phase_reference: PhaseReference = "MIRROR",
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> PatternField:
    """Field of a ``[row][column]`` array of drive levels in the local 1D approximation (module docstring).
    ``incident``: a Jones vector (uniform), an :class:`~os_optics_lc.optics.Incident` (uniform, sets the incidence
    angle) or a complex array ``(rows, columns, 2)`` sampled at the pixel centres (normal incidence; the returned
    ``table.power_ratio`` is then that of a plane wave along the modulated axis, see :class:`PatternField`)."""

    pattern = np.asarray(gray_pattern)
    if pattern.ndim != 2 or pattern.size == 0:
        raise ValueError("gray_pattern is a non-empty [row][column] array")
    if not np.issubdtype(pattern.dtype, np.integer):
        if not np.all(np.isfinite(pattern)) or not np.all(pattern == np.round(pattern)):
            raise ValueError("gray_pattern holds integer drive levels")
        pattern = pattern.astype(np.int64)
    if phase_reference not in ("MIRROR", "ORTHOGONAL"):
        raise ValueError("phase_reference is 'MIRROR' or 'ORTHOGONAL'")
    jones_in, inc = _incident_array(incident, pattern.shape)
    table = lookup_table(cell, drive, wavelength_nm, levels=np.unique(pattern), incident=inc, method=method, n_z=n_z,
                         tol=tol)
    rows = table.index_of(pattern)
    matrices = table.jones[rows]
    if phase_reference == "ORTHOGONAL":
        matrices = matrices * np.exp(-1j * table.orthogonal_phase_rad[rows])[..., None, None]
    out = np.einsum("rcij,rcj->rci", matrices, jones_in)
    return PatternField(field=out, levels=table.levels, table=table, phase_reference=phase_reference,
                        incident=np.array(jones_in))
