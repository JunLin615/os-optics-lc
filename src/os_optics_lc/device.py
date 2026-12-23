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
from .optics import Incident, Method, _decoupled, _reflect

PhaseReference = Literal["MIRROR", "ORTHOGONAL"]


@dataclass(frozen=True)
class LookupTable:
    """Per-level reflection of a cell at one wavelength (see :class:`~os_optics_lc.optics.ReflectionResult` for the
    meaning of each quantity). Arrays are indexed like ``levels``. ``stroke_rad`` is ``phase_rad[-1] - phase_rad[0]``
    (signed: negative when the phase falls with level, as in an ECB cell). ``sampling`` holds the method, grid and
    convergence metadata, and ``sampling["cell"]`` the :class:`Cell` the table was computed for.

    Branch. :func:`~os_optics_lc.reflect` puts each phase on the branch of its round-trip estimate (the WKB phase
    through the liquid crystal plus the cover layers'), level by level. Where the extraordinary and the ordinary wave
    are decoupled, a Berreman table puts its modulated phases on one branch continuous in voltage instead: the lowest
    voltage keeps :func:`~os_optics_lc.reflect`'s value, and every level differs from its
    :func:`~os_optics_lc.reflect` value by whole turns, by none (bit for bit) wherever those are continuous already.
    Where they couple, every level keeps :func:`~os_optics_lc.reflect`'s value bit for bit (``"unresolved"``, below).

    Decoupling, per level (and per voltage the table solves in between): the stack splits into the two probe channels,
    ``a`` (the alignment axis) carrying the extraordinary wave alone and ``b`` the ordinary one, when every layer's
    Berreman matrix, written in the probe frame, has no entry coupling ``(E_a, eta_b)`` with ``(E_b, eta_a)``, and the
    mirror's extraordinary mode lies on ``a``. That holds exactly at normal incidence (the director has no twist), and
    at oblique incidence in the director's plane; across it only for an untilted director, which a voltage tilts;
    anywhere else a tilted director couples e and o, and so do the isotropic layers when ``a`` is neither s nor p. The
    table measures both couplings directly and takes the waves as decoupled within ``optics.DECOUPLED_TOL`` (``1e-12``
    for the layers, rounding being below ``1e-14`` where they decouple; ``1e-6`` for the mode's impurity, which the
    eigenvector of a nearly degenerate mirror sublayer carries by rounding; the tolerance's note gives the bound on what
    such a coupling could do). Under coupling the extraordinary phase also enters ``a0``, ``a1``, ``b0`` and ``b1``
    through e-o conversion, so the anchors below (the round-trip factor and the circle's centre) can themselves wind by
    about ``2 pi`` between neighbouring levels, and the wrapped rest the table carries would alias that winding: no
    regime is claimed there.

    The test, per level: with the mirror's reflection of the extraordinary wave multiplied by ``w``, an element is the
    Moebius map ``R(w) = (a0 + a1 w) / (b0 + b1 w)`` (exactly: the change is of rank one), with no pole in ``|w| < 1``
    (the stack is passive), so it turns about 0 over ``|w| = 1`` as many times as it has zeros there. In a scalar
    stack (cover reflection ``r`` from above, ``r'`` from below, transmissions ``t``, ``t'``, round-trip reflection
    ``z`` at the foot of the cover) ``R = (r + (t t' - r r') z w) / (1 - r' z w)``: one zero when
    ``|z| |t t' - r r'| > |r|``, the attenuated round trip outweighing the front reflection. A lossless cover has
    ``|t t' - r r'| = 1``, so on a perfect mirror (``|z| = 1 > |r|``) the decoupled modulated element always turns.

    Where the waves are decoupled and the modulated element turns once at every level (``"round_trip"``), its zero
    ``z0`` lies in ``|w| < 1`` and ``|b1| < |b0|``, so ``R(1) = (a1 / b0) (1 - z0) / (1 + b1 / b0)`` and each of the two
    last factors has a positive real part: the phase is the argument of the round-trip factor ``a1 / b0`` (in the scalar
    stack ``(t t' - r r') z``) plus an offset within ``(-pi, pi)``, ``angle(R / (a1 / b0))``, which is continuous in
    voltage while the regime holds. The round-trip factor carries the liquid crystal's round trip but none of the
    stack's resonances (those are in ``z0`` and ``b1 / b0``: a high-finesse Gires-Tournois stack, whose phase winds by
    ``2 pi`` inside a resonance between two levels, gets that winding from each level's own offset). The table carries
    the factor's argument up the voltages, each step the change of the round-trip estimate plus the wrapped rest (what
    the estimate leaves out: the covers' own phase and that of the interfaces, which vary slowly with voltage), solving
    voltages in between where that rest exceeds ``BRANCH_STEP_RAD`` (at most ``BRANCH_MAX_HALVINGS`` halvings of a step;
    running out is warned). :func:`~os_optics_lc.reflect` rounds the phase to the estimate alone, which can sit far from
    the factor's argument (behind a thin metal front, whose own phase is not the estimate's ``2 k0 t Re q``): its offset
    about the estimate then crosses ``pi`` at some levels and puts them a whole turn off, which the table corrects.

    Where the waves are decoupled and the modulated element has no zero inside at every level (``"centre"``), it stays
    on a circle that excludes 0 whatever the round trip: the front reflection outweighs the attenuated round trip
    (behind a strongly absorbing cover, or a strong front reflection on a weak mirror). Its phase then does not follow
    the estimate, and behind a strong absorber per-level branches jump by ``2 pi`` between neighbouring voltages. The
    table gives it the argument of that circle's centre plus its offset about it (less than ``pi / 2`` by the geometry
    of the circle), the centre's argument carried continuously up the voltages in the same way with no prediction
    (decoupled, the circle does not depend on the extraordinary round trip's phase, and the ordinary wave does not enter
    the element, so no Fabry-Perot resonance can wind the centre between levels; on a lossless liquid crystal it hardly
    moves with the voltage, not at all at normal incidence). Coupled, the centre takes the extraordinary phase through
    e-o conversion and can wind.

    Both regimes are exact, in the decoupled stack, up to the sampling of the carried argument: a level can be a whole
    turn off only if that argument's rest moves by nearly a whole turn (at least ``2 pi - BRANCH_STEP_RAD``) between two
    voltages the table takes as neighbours. The table also solves a voltage between two neighbours where the zero's or
    the pole's margin (``log`` of its distance ratio to ``|w| = 1``, positive within the regime) is no larger than its
    change between them, so the regime could change in between, and checks the regime and the decoupling there (within
    the halvings); finding another regime, or a coupling, there leaves the element unresolved. Tables of the same cell
    agree level by level when they share their lowest voltage.

    The orthogonal element, which does not turn with the extraordinary round trip, keeps :func:`~os_optics_lc.reflect`'s
    branch, as does every Jones table (``"reflect"``, as for a Berreman table whose mirror sublayer has degenerate modes
    at every level). Where the test gives no regime for the whole table, an element keeps
    :func:`~os_optics_lc.reflect`'s per-level branches bit for bit, unverified (``"unresolved"``): e and o couple at
    some level (oblique incidence off the director's plane), the modulated element turns at some voltages and not at
    others (near critical coupling), or the orthogonal element turns at some. Each such row is the value a table had
    before this branch rule (but where the cover-phase estimate of an absorbing layer at oblique incidence, now
    ``Re q``, rounds differently), and those branches are often continuous still; a :class:`PhaseBranchWarning` is
    issued where two rows neighbouring in voltage then differ by more than ``pi`` (a whole turn's jump, or a phase
    sampled too coarsely to tell). ``sampling["phase_branch"]`` records the choice per element (``"reflect"``,
    ``"round_trip"``, ``"centre"`` or ``"unresolved"``) and whether the halvings ran out."""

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


#: The largest change (rad) of the argument a table carries continuously in voltage (:class:`LookupTable`, *Branch*:
#: the modulated element's round-trip factor beyond what its round-trip estimate predicts, or its circle centre) that it
#: takes between two voltages without solving a voltage between them, and the most halvings of a voltage step it makes
#: to get there.
BRANCH_STEP_RAD = math.pi / 4
BRANCH_MAX_HALVINGS = 8

#: The winding (:class:`~os_optics_lc.optics._Branching`) that the branch of reflect()'s orthogonal estimate assumes:
#: ``R_bb`` does not turn with the extraordinary round trip.
_ORTHOGONAL_WINDING = 0

#: The modulated element's regimes (:class:`LookupTable`, *Branch*) by its winding: what is carried in voltage.
_ROUND_TRIP, _CENTRE = "round_trip", "centre"
_REGIME_WINDING = {_ROUND_TRIP: 1, _CENTRE: 0}


def _wrap(x: float) -> float:
    return x - 2 * math.pi * round(x / (2 * math.pi))


class _Unresolved(Exception):
    """A voltage solved between two of a table's points in another regime than theirs."""


_NAN = complex("nan")


@dataclass(frozen=True)
class _Point:
    """One voltage of a table: its director, :func:`reflect`'s modulated phase and round-trip estimate, the two
    elements' windings, and the modulated element's circle centre, round-trip factor ``a1 / b0``, its phase about each
    and its zero and pole margins (:class:`~os_optics_lc.optics._Branching`); ``track``, the argument carried
    continuously in voltage (the regime's ``anchor``), once on the table's branch."""

    voltage: float
    director: DirectorProfile
    phase: float
    winding: tuple[int | None, int | None]
    centre: complex = _NAN
    offset: float = math.nan
    slope: complex = _NAN
    slope_offset: float = math.nan
    estimate: float = math.nan
    margin: tuple[float, float] = (math.nan, math.nan)
    coupling: tuple[float, float] = (math.nan, math.nan)
    track: float = math.nan

    @classmethod
    def of(cls, voltage: float, director: DirectorProfile, reflected) -> _Point:
        result, branching = reflected
        if branching.winding is None:
            return cls(float(voltage), director, result.phase_rad, (None, None))
        return cls(float(voltage), director, result.phase_rad, branching.winding, branching.centre[0],
                   branching.offset[0], branching.slope[0], branching.slope_offset[0], branching.estimate[0],
                   branching.margin[0], branching.coupling)

    def tracked(self, track: float) -> _Point:
        return dataclasses.replace(self, track=track)

    def anchor(self, regime: str) -> complex:
        return self.slope if regime == _ROUND_TRIP else self.centre

    def about(self, regime: str) -> float:
        """The phase about the regime's anchor: ``angle(R / anchor)``."""

        return self.slope_offset if regime == _ROUND_TRIP else self.offset

    def holds(self, regime: str) -> bool:
        """Whether the point is in ``regime``: the extraordinary and the ordinary wave decoupled (``coupling`` within
        ``optics.DECOUPLED_TOL``, so that the modulated element is the extraordinary wave's own), its modulated
        winding, and an anchor to carry."""

        values = (self.slope_offset, self.estimate) if regime == _ROUND_TRIP else (self.offset,)
        return (_decoupled(self.coupling) and self.winding[0] == _REGIME_WINDING[regime]
                and all(math.isfinite(v) for v in values))

    def coupled(self) -> bool:
        """Whether e and o couple at this point beyond ``optics.DECOUPLED_TOL`` (a point with windings only)."""

        return self.winding[0] is not None and not _decoupled(self.coupling)

    def spare(self, regime: str) -> float:
        """How far (in ``log|.|``) the zero and the pole of the modulated element's Moebius map are from crossing
        ``|w| = 1`` and changing its winding: positive within ``regime``."""

        zero, pole = self.margin
        return min(zero if regime == _ROUND_TRIP else -zero, pole)


@dataclass
class _Branch:
    """Chooses the branch of a table's modulated phase (:class:`LookupTable`, *Branch*): in a regime (``regime``), the
    argument of the regime's anchor carried continuously up the voltages (solving voltages in between where it moves
    too far, or where the regime could change) plus the bounded phase about it; otherwise :func:`reflect`'s."""

    cell: Cell
    wavelength_nm: float
    incident: Incident
    method: Method
    n_z: int
    tol: float
    regime: str | None = None
    modulated: str = "reflect"
    orthogonal: str = "reflect"
    exhausted: bool = False
    coupled: bool = False  # whether some point left unresolved has e and o coupled (for the warning's reason)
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

    def _check_orthogonal(self, points: Sequence[_Point]) -> None:
        if {p.winding[1] for p in points} - {_ORTHOGONAL_WINDING, None}:
            self.orthogonal = "unresolved"

    def plan(self, points: Sequence[_Point]) -> None:
        """Sets ``regime`` from the windings of the table's points, and which element's branch is left unresolved."""

        self._check_orthogonal(points)
        self.coupled = any(p.coupled() for p in points)
        for regime in (_ROUND_TRIP, _CENTRE):
            if all(p.holds(regime) for p in points):
                self.regime, self.modulated = regime, regime
                return
        if {p.winding[0] for p in points} != {None}:  # windings in more than one regime, or no anchor
            self.modulated = "unresolved"

    def change(self, lo: _Point, hi: _Point, halvings: int = 0) -> float:
        """The continuous change of the anchor's argument from ``lo`` to ``hi``: the change its round-trip estimate
        predicts (none for the centre) plus the wrapped rest, once that rest is at most ``BRANCH_STEP_RAD`` and the
        zero and pole margins leave no room for a change of regime in between; else the sum over the two halves of the
        voltage step (up to ``BRANCH_MAX_HALVINGS``), each midpoint checked to be in the regime."""

        regime = self.regime
        predicted = hi.estimate - lo.estimate if regime == _ROUND_TRIP else 0.0
        rest = _wrap(float(np.angle(hi.anchor(regime))) - float(np.angle(lo.anchor(regime))) - predicted)
        if lo.voltage == hi.voltage:
            return predicted + rest
        spare = (lo.spare(regime), hi.spare(regime))
        doubt = all(math.isfinite(m) for m in spare) and min(spare) <= abs(spare[1] - spare[0])
        if abs(rest) <= BRANCH_STEP_RAD and not doubt:
            return predicted + rest
        if halvings >= BRANCH_MAX_HALVINGS:
            self.exhausted = self.exhausted or abs(rest) > BRANCH_STEP_RAD
            return predicted + rest
        voltage = 0.5 * (lo.voltage + hi.voltage)
        mid = self.point(voltage, solve_director(self.cell, voltage, n_z=self.n_z, tol=self.tol, initial=lo.director))
        if not mid.holds(regime):
            self.coupled = self.coupled or mid.coupled()
            raise _Unresolved
        return self.change(lo, mid, halvings + 1) + self.change(mid, hi, halvings + 1)

    def _turns(self, start: _Point, point: _Point) -> tuple[float, float]:
        track = start.track + self.change(start, point)
        return track, round((track + point.about(self.regime) - point.phase) / (2 * math.pi))

    def turns(self, points: Sequence[_Point]) -> tuple[np.ndarray, list[_Point]]:
        """Whole turns of the modulated phase that put ``points`` on the table's branch (the point of lowest voltage
        keeping :func:`reflect`'s), and the points with their ``track``."""

        self.plan(points)
        turns = np.zeros(len(points))
        if self.regime is None:
            return turns, list(points)
        order = np.argsort([p.voltage for p in points], kind="stable")
        out = list(points)
        first = points[order[0]]
        out[order[0]] = first.tracked(first.phase - first.about(self.regime))
        try:
            for prev, row in zip(order[:-1], order[1:]):
                track, turns[row] = self._turns(out[prev], points[row])
                out[row] = points[row].tracked(track)
        except _Unresolved:
            self.regime, self.modulated = None, "unresolved"
            return np.zeros(len(points)), list(points)
        return turns, out

    def added_turns(self, known: Sequence[_Point], added: Sequence[_Point]) -> np.ndarray:
        """Whole turns of the modulated phase that put the ``added`` points on the branch of the ``known`` ones (a
        table's, from :meth:`turns`): in increasing voltage, each added point continues from the nearest point below
        it, known or added (from the lowest known point when it lies below them all)."""

        turns = np.zeros(len(added))
        self._check_orthogonal(added)
        if self.regime is None:
            if self.modulated == "reflect" and {p.winding[0] for p in added} != {None}:
                self.modulated = "unresolved"  # the levels had no windings (Jones), these rows have
            return turns
        if not all(p.holds(self.regime) for p in added):
            self.coupled = self.coupled or any(p.coupled() for p in added)
            self.modulated = "unresolved"  # those rows keep reflect()'s branches; the levels keep the regime's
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
                ("modulated", self.modulated, phase, "e and o couple (oblique incidence off the director's plane), so "
                 "the extraordinary phase also enters through their conversion" if self.coupled else "it turns with "
                 "the extraordinary round trip at some voltages and not at others (the front reflection takes it "
                 "over)"),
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
