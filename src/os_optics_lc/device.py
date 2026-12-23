"""Drive look-up tables and pixel-pattern fields.

Fit scope of :func:`pattern_field`: the *local one-dimensional* approximation. Each pixel is an infinite uniform cell
driven at its own level: its reflected field is the per-level table entry times the incident field at that pixel. No
fringing field between neighbouring pixels, no lateral director elasticity, no pixel gap or diffraction inside the
cell. Phase steps between pixels are therefore ideal; real devices smooth them over a few micrometres (the cross-talk
that lowers the efficiency of short-period gratings), which this model does not predict.
:func:`os_optics_lc.subpixel_field` samples a pattern finer than one pixel with a declared transition width instead.
"""

from __future__ import annotations

import dataclasses
import math
import os
import sys
import warnings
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

    Branch. :func:`~os_optics_lc.reflect` puts each phase on the branch of its round-trip estimate (the WKB phase
    through the liquid crystal plus the cover layers'). That is the right branch for an element that turns once about 0
    while the extraordinary round trip turns once, as the modulated element of a stack that reflects through the liquid
    crystal does: the table then keeps every level's :func:`~os_optics_lc.reflect` phase bit for bit and solves nothing
    more, however narrow the stack's resonances (a high-finesse Gires-Tournois stack, whose phase winds by ``2 pi``
    inside a resonance between two levels, keeps :func:`~os_optics_lc.reflect`'s stroke at any level count).

    The test, per level: with the mirror's reflection of the extraordinary wave multiplied by ``w``, an element is a
    Moebius map of ``w`` (exactly: the change is of rank one), and it turns about 0 over ``|w| = 1`` as many times as it
    has zeros in ``|w| < 1`` (no poles there: the stack is passive). In a scalar stack (cover reflection ``r`` from
    above, ``r'`` from below, transmissions ``t``, ``t'``, round-trip reflection ``z`` at the foot of the cover) that is
    one zero when ``|z| |t t' - r r'| > |r|``: the attenuated round trip outweighs the front reflection. A lossless
    cover has ``|t t' - r r'| = 1``, so on a perfect mirror (``|z| = 1 > |r|``) the modulated element always turns where
    it is an eigenpolarization (normal incidence, or a plane of incidence along or across the director).

    Where the modulated element has no zero inside, it stays on a circle that excludes 0 whatever the round trip: the
    front reflection outweighs the attenuated round trip (behind a strongly absorbing cover, or a strong front
    reflection on a weak mirror), or, at oblique incidence off the director's plane, the ordinary path dominates the
    element. Its phase then does not follow the estimate, and behind a strong absorber per-level branches jump by
    ``2 pi`` between neighbouring voltages. The table gives it the argument of that circle's centre plus its offset
    about it (less than ``pi / 2`` by the geometry of the circle), the centre's argument carried continuously up the
    voltages from the lowest one (which keeps :func:`~os_optics_lc.reflect`'s value), solving voltages in between where
    two neighbours' differ by more than ``BRANCH_STEP_RAD`` (at most ``BRANCH_MAX_HALVINGS`` halvings of a step;
    running out is warned). The circle does not depend on the extraordinary round trip's phase, nor the ordinary round
    trip on the voltage, so no Fabry-Perot resonance can wind the centre between levels (at normal incidence on a
    lossless liquid crystal it does not move with the voltage at all), and tables of the same cell agree level by level
    when they share their lowest voltage. The table's phases differ from :func:`~os_optics_lc.reflect`'s by whole turns
    there (by none where those are continuous already).

    The orthogonal element, which does not turn with the extraordinary round trip, keeps
    :func:`~os_optics_lc.reflect`'s branch, as does every Jones table. Where the test gives no branch continuous in
    voltage, an element keeps :func:`~os_optics_lc.reflect`'s per-level branches, unverified (``"unresolved"``): the
    modulated element turns at some voltages and not at others (near critical coupling, or where strong polarization
    conversion at oblique incidence hands it between the extraordinary and the ordinary path), or the orthogonal element
    turns at some. Those branches are often continuous still; a :class:`PhaseBranchWarning` is issued where two rows
    neighbouring in voltage then differ by more than ``pi``. ``sampling["phase_branch"]`` records the choice per element
    (``"reflect"``, ``"centre"`` or ``"unresolved"``) and whether the halvings ran out."""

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


class PhaseBranchWarning(UserWarning):
    """A :func:`lookup_table` (or :func:`~os_optics_lc.subpixel_field`) kept unverified per-level phase branches that
    jump by more than ``pi`` between rows neighbouring in voltage, or stopped halving a voltage step at
    ``BRANCH_MAX_HALVINGS`` (:class:`LookupTable`, *Branch*)."""


#: Where the modulated element does not turn with the round trip (:class:`LookupTable`, *Branch*): the largest change
#: (rad) of the argument of its circle centre between two voltages that a table takes as continuous without solving a
#: voltage between them, and the most halvings of a voltage step it makes to get there.
BRANCH_STEP_RAD = math.pi / 4
BRANCH_MAX_HALVINGS = 8

#: The windings (:class:`~os_optics_lc.optics._Branching`) that the branches of reflect()'s estimates assume: ``R_aa``
#: turns once with the extraordinary round trip, ``R_bb`` not at all.
_FOLLOWS_ESTIMATE = (1, 0)


def _wrap(x: float) -> float:
    return x - 2 * math.pi * round(x / (2 * math.pi))


class _Unresolved(Exception):
    """A voltage solved between two of a table's turns with the extraordinary round trip where they do not."""


@dataclass(frozen=True)
class _Point:
    """One voltage of a table: its director, :func:`reflect`'s modulated phase, the two elements' windings, the
    modulated element's circle centre and its offset about it (:class:`~os_optics_lc.optics._Branching`), and
    ``track``, the centre's argument carried continuously in voltage (tables on the centre's branch, once on it)."""

    voltage: float
    director: DirectorProfile
    phase: float
    winding: tuple[int | None, int | None]
    centre: complex
    offset: float
    track: float = math.nan

    @classmethod
    def of(cls, voltage: float, director: DirectorProfile, reflected) -> _Point:
        result, branching = reflected
        if branching.winding is None:
            return cls(float(voltage), director, result.phase_rad, (None, None), complex("nan"), math.nan)
        return cls(float(voltage), director, result.phase_rad, branching.winding, branching.centre[0],
                   branching.offset[0])

    def tracked(self, track: float) -> _Point:
        return dataclasses.replace(self, track=track)


@dataclass
class _Branch:
    """Chooses the branch of a table's modulated phase (:class:`LookupTable`, *Branch*): :func:`reflect`'s, or, where
    the element does not turn with the extraordinary round trip (``centred``), the one continuous in voltage: the
    argument of the element's circle centre carried continuously up the voltages (solving voltages in between where two
    neighbours' differ by more than ``BRANCH_STEP_RAD``) plus its offset about it."""

    cell: Cell
    wavelength_nm: float
    incident: Incident
    method: Method
    n_z: int
    tol: float
    centred: bool = False
    modulated: str = "reflect"
    orthogonal: str = "reflect"
    exhausted: bool = False
    _warned: set = field(default_factory=set)

    def point(self, voltage: float, director: DirectorProfile) -> _Point:
        return _Point.of(voltage, director, _reflect(self.cell, self.wavelength_nm, director=director,
                                                     incident=self.incident, method=self.method))

    def note(self) -> dict:
        return {"modulated": self.modulated, "orthogonal": self.orthogonal, "halvings_exhausted": self.exhausted}

    def _warn(self, message: str) -> None:
        # attributed to the first caller outside this package
        frame, level = sys._getframe(0), 1
        while frame is not None and os.path.dirname(frame.f_code.co_filename) == os.path.dirname(__file__):
            frame, level = frame.f_back, level + 1
        warnings.warn(message, PhaseBranchWarning, stacklevel=level)

    def plan(self, points: Sequence[_Point]) -> None:
        """Sets ``centred`` from the windings of the table's points, and which element's branch is left unresolved."""

        modulated = {p.winding[0] for p in points}
        if {p.winding[1] for p in points} - {_FOLLOWS_ESTIMATE[1], None}:
            self.orthogonal = "unresolved"
        if modulated <= {_FOLLOWS_ESTIMATE[0], None}:
            return
        if modulated == {0} and all(math.isfinite(p.offset) for p in points):
            self.centred, self.modulated = True, "centre"
            return
        self.centred, self.modulated = False, "unresolved"

    def change(self, lo: _Point, hi: _Point, halvings: int = 0) -> float:
        """The continuous change of the circle centre's argument from ``lo`` to ``hi``: the wrapped difference once it
        is at most ``BRANCH_STEP_RAD``, else the sum over the two halves of the voltage step (up to
        ``BRANCH_MAX_HALVINGS``)."""

        step = _wrap(float(np.angle(hi.centre)) - float(np.angle(lo.centre)))
        if lo.voltage == hi.voltage or abs(step) <= BRANCH_STEP_RAD:
            return step
        if halvings >= BRANCH_MAX_HALVINGS:
            self.exhausted = True
            return step
        voltage = 0.5 * (lo.voltage + hi.voltage)
        mid = self.point(voltage, solve_director(self.cell, voltage, n_z=self.n_z, tol=self.tol, initial=lo.director))
        if mid.winding[0] != 0 or not math.isfinite(mid.offset):
            raise _Unresolved
        return self.change(lo, mid, halvings + 1) + self.change(mid, hi, halvings + 1)

    def _turns(self, start: _Point, point: _Point) -> tuple[float, float]:
        track = start.track + self.change(start, point)
        return track, round((track + point.offset - point.phase) / (2 * math.pi))

    def turns(self, points: Sequence[_Point]) -> tuple[np.ndarray, list[_Point]]:
        """Whole turns of the modulated phase that put ``points`` on the table's branch (the point of lowest voltage
        keeping :func:`reflect`'s), and the points with their ``track``."""

        self.plan(points)
        turns = np.zeros(len(points))
        if not self.centred:
            return turns, list(points)
        order = np.argsort([p.voltage for p in points], kind="stable")
        out = list(points)
        first = points[order[0]]
        out[order[0]] = first.tracked(first.phase - first.offset)
        try:
            for prev, row in zip(order[:-1], order[1:]):
                track, turns[row] = self._turns(out[prev], points[row])
                out[row] = points[row].tracked(track)
        except _Unresolved:
            self.centred, self.modulated = False, "unresolved"
            return np.zeros(len(points)), list(points)
        return turns, out

    def added_turns(self, known: Sequence[_Point], added: Sequence[_Point]) -> np.ndarray:
        """Whole turns of the modulated phase that put the ``added`` points on the branch of the ``known`` ones (a
        table's, from :meth:`turns`): in increasing voltage, each added point continues from the nearest point below
        it, known or added (from the lowest known point when it lies below them all)."""

        turns = np.zeros(len(added))
        windings = {p.winding[0] for p in added}
        if {p.winding[1] for p in added} - {_FOLLOWS_ESTIMATE[1], None}:
            self.orthogonal = "unresolved"
        if not self.centred:
            if not windings <= {_FOLLOWS_ESTIMATE[0], None}:
                self.modulated = "unresolved"
            return turns
        if windings != {0} or not all(math.isfinite(p.offset) for p in added):
            self.modulated = "unresolved"  # those rows keep reflect()'s branches; the levels keep the centre's
            return turns
        known = sorted(known, key=lambda p: p.voltage)
        last, k = None, 0
        try:
            for row in np.argsort([p.voltage for p in added], kind="stable"):
                point = added[row]
                while k < len(known) and known[k].voltage <= point.voltage:
                    k += 1
                start = known[k - 1] if k else known[0]
                if last is not None and last.voltage >= start.voltage:
                    start = last
                track, turns[row] = self._turns(start, point)
                last = point.tracked(track)
        except _Unresolved:
            self.modulated = "unresolved"
            return np.zeros(len(added))
        return turns

    def finish(self, voltages: np.ndarray, phase: np.ndarray, ortho: np.ndarray) -> None:
        """Warns (once per kind) where the halvings ran out, and where an element left unresolved has two rows
        neighbouring in voltage whose phases differ by more than ``pi`` (a whole turn's jump, or a phase sampled too
        coarsely to tell)."""

        order = np.argsort(voltages, kind="stable")
        if self.exhausted:
            self._warn_once("halvings", f"a voltage step was halved BRANCH_MAX_HALVINGS ({BRANCH_MAX_HALVINGS}) times "
                            "and the phase branch between its ends is taken from a step larger than BRANCH_STEP_RAD")
        for name, element, values, why in (
                ("modulated", self.modulated, phase, "it turns with the extraordinary round trip at some voltages and "
                 "not at others (the front reflection or, off the director's plane, the ordinary path takes it over)"),
                ("orthogonal", self.orthogonal, ortho, "it turns with the extraordinary round trip at some voltages "
                 "(strong polarization conversion)")):
            if element == "unresolved" and len(order) > 1 and np.max(np.abs(np.diff(values[order]))) > math.pi:
                self._warn_once(name, f"the {name} element's phase branch is not resolved: {why}, so its rows keep "
                                "reflect()'s per-level branches, and two rows neighbouring in voltage differ by more "
                                "than pi (a whole-turn jump, or a phase sampled too coarsely)")

    def _warn_once(self, kind: str, message: str) -> None:
        if kind not in self._warned:
            self._warned.add(kind)
            self._warn(message)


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
    modulated axis). The branch of the phases: :class:`LookupTable`, *Branch*."""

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
    results = [r for r, _ in rows]
    amplitude = np.array([r.amplitude for r in results])
    orthogonal_amplitude = np.array([r.orthogonal_amplitude for r in results])
    voltage_array = np.array(voltages)
    branch = _Branch(cell, float(wavelength_nm), incident, method, n_z, tol)
    turns, points = branch.turns([_Point.of(v, profiles[v], row) for v, row in zip(voltages, rows)])
    # an entry that needs no turn keeps its reflect() value bit for bit; the orthogonal phase always does
    phase = np.array([r.phase_rad for r in results]) + 2 * math.pi * turns
    ortho = np.array([r.orthogonal_phase_rad for r in results])
    branch.finish(voltage_array, phase, ortho)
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
            "phase_branch": branch.note(),
        },
    )
    return table, branch, points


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
