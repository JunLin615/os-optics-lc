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
from .optics import Incident, Method, _reflect

PhaseReference = Literal["MIRROR", "ORTHOGONAL"]


@dataclass(frozen=True)
class LookupTable:
    """Per-level reflection of a cell at one wavelength (see :class:`~os_optics_lc.optics.ReflectionResult` for the
    meaning of each quantity). Arrays are indexed like ``levels``. ``stroke_rad`` is ``phase_rad[-1] - phase_rad[0]``
    (signed: negative when the phase falls with level, as in an ECB cell). ``sampling`` holds the method, grid and
    convergence metadata, and ``sampling["cell"]`` the :class:`Cell` the table was computed for.

    Branch. ``phase_rad`` and ``orthogonal_phase_rad`` are continuous in voltage. :func:`~os_optics_lc.reflect` puts
    a phase on the branch of its round-trip estimate (the WKB phase through the liquid crystal plus the cover
    layers'); the table keeps that branch for its lowest voltage and carries each phase's departure from its estimate
    continuously up the voltages, solving voltages in between where two neighbours' departures differ by more than
    ``BRANCH_STEP_RAD``. Where the stack reflects mostly through the liquid crystal (a lossless or weakly absorbing
    one, as an ITO film) that departure is a small Fabry-Perot ripple, every level keeps its own
    :func:`~os_optics_lc.reflect` branch and nothing more is solved. Behind a strongly absorbing cover layer the front
    reflection can dominate: the reflected phase then stops following the estimate, and per-level branches would jump
    by ``2 pi`` between neighbouring voltages; the table's phases differ from :func:`~os_optics_lc.reflect`'s by whole
    turns instead. Tables of the same cell agree level by level when they share their lowest voltage."""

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


#: The largest change (rad) of either phase's round-trip estimate, and of its departure from it, between two voltages
#: that a table takes as continuous without solving a voltage between them; and the most halvings of a voltage step it
#: makes to get there.
BRANCH_STEP_RAD = math.pi / 2
BRANCH_MAX_HALVINGS = 8


def _wrap(x: np.ndarray) -> np.ndarray:
    return x - 2 * math.pi * np.round(x / (2 * math.pi))


@dataclass(frozen=True)
class _Point:
    """One voltage of a table: its director, the two phases' round-trip estimates (``phase_rad``,
    ``orthogonal_phase_rad``) and their departures from them (each within ``pi`` as :func:`reflect` gives them, or
    carried continuously)."""

    voltage: float
    director: DirectorProfile
    estimate: np.ndarray
    departure: np.ndarray

    @classmethod
    def of(cls, voltage: float, director: DirectorProfile, reflected) -> _Point:
        result, a_est, b_est = reflected
        estimate = np.array([a_est, b_est])
        return cls(float(voltage), director, estimate,
                   np.array([result.phase_rad, result.orthogonal_phase_rad]) - estimate)

    def moved(self, turns: np.ndarray) -> _Point:
        return _Point(self.voltage, self.director, self.estimate, self.departure + 2 * math.pi * turns)


@dataclass(frozen=True)
class _Branch:
    """Carries the two phases' departures from their round-trip estimates continuously in voltage (:class:`LookupTable`,
    *Branch*), solving voltages in between where two are too far apart to tell a whole turn."""

    cell: Cell
    wavelength_nm: float
    incident: Incident
    method: Method
    n_z: int
    tol: float

    def point(self, voltage: float, director: DirectorProfile) -> _Point:
        return _Point.of(voltage, director, _reflect(self.cell, self.wavelength_nm, director=director,
                                                     incident=self.incident, method=self.method))

    def change(self, lo: _Point, hi: _Point, halvings: int = 0) -> np.ndarray:
        """The continuous change of the two departures from ``lo`` to ``hi``: the wrapped difference once it and the
        change of the estimates are at most ``BRANCH_STEP_RAD``, else the sum over the two halves of the voltage step
        (up to ``BRANCH_MAX_HALVINGS``). The Jones round trip's phases are their estimates: no turn to find."""

        step = _wrap(hi.departure - lo.departure)
        if (self.method == "jones" or halvings >= BRANCH_MAX_HALVINGS or lo.voltage == hi.voltage
                or max(np.max(np.abs(step)), np.max(np.abs(hi.estimate - lo.estimate))) <= BRANCH_STEP_RAD):
            return step
        voltage = 0.5 * (lo.voltage + hi.voltage)
        mid = self.point(voltage, solve_director(self.cell, voltage, n_z=self.n_z, tol=self.tol, initial=lo.director))
        return self.change(lo, mid, halvings + 1) + self.change(mid, hi, halvings + 1)

    def turns(self, points: Sequence[_Point]) -> np.ndarray:
        """Whole turns, shape ``(rows, 2)``, that put the two phases of ``points`` on one branch continuous in voltage,
        the point of lowest voltage keeping its own."""

        order = np.argsort([p.voltage for p in points], kind="stable")
        smooth = np.empty((len(points), 2))
        smooth[order[0]] = points[order[0]].departure
        for prev, row in zip(order[:-1], order[1:]):
            smooth[row] = smooth[prev] + self.change(points[prev], points[row])
        departures = np.array([p.departure for p in points])
        return np.round((smooth - departures) / (2 * math.pi))

    def added_turns(self, known: Sequence[_Point], added: Sequence[_Point]) -> np.ndarray:
        """Whole turns, shape ``(rows, 2)``, that put the phases of the ``added`` points on the branch of the ``known``
        ones (already continuous): in increasing voltage, each added point continues from the nearest point below it,
        known or added (from the lowest known point when it lies below them all)."""

        known = sorted(known, key=lambda p: p.voltage)
        turns = np.zeros((len(added), 2))
        last, k = None, 0
        for row in np.argsort([p.voltage for p in added], kind="stable"):
            point = added[row]
            while k < len(known) and known[k].voltage <= point.voltage:
                k += 1
            start = known[k - 1] if k else known[0]
            if last is not None and last.voltage >= start.voltage:
                start = last
            smooth = start.departure + self.change(start, point)
            turns[row] = np.round((smooth - point.departure) / (2 * math.pi))
            last = point.moved(turns[row])
        return turns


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
    modulated axis). The phases are continuous in voltage (:class:`LookupTable`, *Branch*)."""

    return _lookup_table(cell, drive, wavelength_nm, levels=levels, incident=incident, method=method, n_z=n_z,
                         tol=tol)[0]


def _lookup_table(cell: Cell, drive: DriveMap, wavelength_nm: float, *, levels, incident, method, n_z, tol):
    """:func:`lookup_table`, its :class:`_Branch` and its rows as :class:`_Point` (on the table's branch)."""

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
    rows = [_reflect(cell, wavelength_nm, director=profiles[v], incident=incident, method=method) for v in voltages]
    results = [r for r, _, _ in rows]
    amplitude = np.array([r.amplitude for r in results])
    orthogonal_amplitude = np.array([r.orthogonal_amplitude for r in results])
    voltage_array = np.array(voltages)
    branch = _Branch(cell, float(wavelength_nm), incident, method, n_z, tol)
    points = [_Point.of(v, profiles[v], row) for v, row in zip(voltages, rows)]
    turns = branch.turns(points)
    # an entry that needs no turn keeps its reflect() value bit for bit
    phase = np.array([r.phase_rad for r in results]) + 2 * math.pi * turns[:, 0]
    ortho = np.array([r.orthogonal_phase_rad for r in results]) + 2 * math.pi * turns[:, 1]
    table = LookupTable(
        wavelength_nm=float(wavelength_nm),
        levels=level_array,
        voltages_v=voltage_array,
        jones=np.array([r.jones_matrix for r in results]),
        phase_rad=phase,
        orthogonal_phase_rad=ortho,
        retardance_rad=phase - ortho,
        amplitude=amplitude,
        orthogonal_amplitude=orthogonal_amplitude,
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
    return table, branch, [p.moved(t) for p, t in zip(points, turns)]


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
