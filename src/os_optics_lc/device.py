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

from .cell import Cell, DriveMap, _one_warning_per_call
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
    Under coupling or across changes of winding, the table instead checks the boundary determinants
    (``"continuation"``, below).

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
    through e-o conversion, so the anchors below (the round-trip factor and the front reflection) can themselves wind by
    about ``2 pi`` between neighbouring levels, and the wrapped rest the table carries would alias that winding: no
    regime is claimed there.

    A declared multilayer mirror (``Cell.mirror``, :class:`~os_optics_lc.Mirror`) is part of the test: its layers' and
    its substrate's Berreman matrices are among those checked (isotropic, they keep ``a`` and ``b`` apart only where
    ``a`` is s or p, or at normal incidence), and ``w`` below multiplies its reflection into the bottom sublayer's
    upgoing extraordinary mode. Decoupled, the stack reflects the extraordinary wave into itself alone, so ``w`` is an
    extra phase on the extraordinary round trip exactly as on the scalar mirror, and everything below holds with the
    scalar stack's ``z`` carrying the mirror's own complex reflection (a metal's or a dielectric stack's phase, and
    ``|z| < 1`` where it absorbs or transmits). The round-trip estimate then includes the mirror's phase
    (:class:`~os_optics_lc.ReflectionResult`), which follows the bottom tilt continuously; were the extraordinary
    wave's mirror phase to come a half turn from the ordinary one's, the estimate would jump a turn between two
    voltages, no step would resolve it and the element is left unresolved (warned).

    The test, per level: with the mirror's reflection of the extraordinary wave multiplied by ``w``, an element is the
    Moebius map ``R(w) = (a0 + a1 w) / (b0 + b1 w)`` (exactly: the change is of rank one), with no pole in ``|w| < 1``
    (the stack is passive), so it turns about 0 over ``|w| = 1`` as many times as it has zeros there. In a scalar
    stack (cover reflection ``r`` from above, ``r'`` from below, transmissions ``t``, ``t'``, round-trip reflection
    ``z`` at the foot of the cover) ``R = (r + (t t' - r r') z w) / (1 - r' z w)``: one zero when
    ``|z| |t t' - r r'| > |r|``, the attenuated round trip outweighing the front reflection. A lossless cover has
    ``|t t' - r r'| = 1``, so on a perfect mirror (``|z| = 1 > |r|``) the decoupled modulated element always turns.

    Where the waves are decoupled and the modulated element turns once at every level (``"round_trip"``), its zero
    ``z0 = -a0 / a1`` lies in ``|w| < 1`` and ``|b1| < |b0|``, so ``R(1) = (a1 / b0) (1 - z0) / (1 + b1 / b0)`` and each
    of the two last factors has a positive real part: the phase is the argument of the round-trip factor ``a1 / b0``
    (in the scalar stack ``(t t' - r r') z``) plus an offset within ``(-pi, pi)``, ``angle(R / (a1 / b0))``. The
    round-trip factor carries the liquid crystal's round trip but none of the stack's resonances (those are in ``z0``
    and ``b1 / b0``: a high-finesse Gires-Tournois stack, whose phase winds by ``2 pi`` inside a resonance between two
    levels, gets that winding from each level's own offset). The table carries the factor's argument up the voltages,
    each step the change of the round-trip estimate plus the wrapped rest (what the estimate leaves out: the covers'
    own phase and that of the interfaces, which vary slowly with voltage), solving voltages in between where that rest
    exceeds ``BRANCH_STEP_RAD`` (at most ``BRANCH_MAX_HALVINGS`` halvings of a step; running out leaves the element
    unresolved, warned).
    :func:`~os_optics_lc.reflect` rounds the phase to the estimate alone, which can sit far from the factor's argument
    (behind a thin metal front, whose own phase is not the estimate's ``2 k0 t Re q``): its offset about the estimate
    then crosses ``pi`` at some levels and puts them a whole turn off, which the table corrects.

    Where the waves are decoupled and the modulated element has no zero inside at every level (``"centre"``), the
    front reflection outweighs the attenuated round trip (behind a strongly absorbing cover, or a strong front
    reflection on a weak mirror): ``R(1) = (a0 / b0) (1 + a1 / a0) / (1 + b1 / b0)`` with ``|a1 / a0| < 1``, and the
    phase is the argument of ``a0 / b0`` plus an offset within ``(-pi, pi)``. ``a0 / b0 = R(0)`` is the element with
    the mirror's extraordinary reflection removed: decoupled, the ordinary wave does not enter it, but besides the
    covers' reflection it carries the liquid crystal's own (its surfaces' and its director gradient's), which move with
    the voltage and can wind it: behind a front matched to the liquid crystal's surface index, where those are nearly
    all of it, it winds by 11 to 39 rad over 0 to 5 V (gaps of 3 to 10 um). Its phase does not follow the estimate,
    and behind a strong absorber per-level branches jump by ``2 pi`` between neighbouring voltages. The table carries
    the argument of ``a0 / b0`` up the voltages in the same way, with no prediction (so it solves voltages in between
    wherever it winds). Coupled, it also takes the extraordinary phase through e-o conversion.

    The regime between levels. Along a voltage path the carried argument plus each end's offset is the continuous
    phase unless the zero crosses the positive real axis on the wrong side of ``|w| = 1`` in between (outside it for
    ``"round_trip"``, where ``1 - z0`` then turns about 0; inside it for ``"centre"``, where ``1 + a1 / a0`` does): the
    phase then differs by ``2 pi`` per net crossing. The pole term never turns (``|b1 / b0| < 1`` at every voltage of
    a passive stack, and checked at every voltage the table solves). So the zero's modulus matters only where its
    argument is a multiple of ``2 pi``. The table checks this between every two voltages it takes as neighbours, in
    both regimes, at the voltages it samples:

    * every step is at most ``1 / BRANCH_MIN_STEPS`` of the table's voltage range (a 2-level table is sampled inside
      however little its estimate moves), the anchor's rest is at most ``BRANCH_STEP_RAD`` (above), and the round-trip
      estimate and the zero's argument each change by at most a quarter turn (``BRANCH_EST_TURN_RAD``,
      ``BRANCH_ZERO_TURN_RAD``), with voltages solved in between (halving the step) where any of these fails; every
      solved voltage must be decoupled and in the regime (its zero on the regime's side of ``|w| = 1``, its pole
      outside);
    * wherever the zero's argument comes within ``BRANCH_REACH_RAD`` (or its own change across the step) of a multiple
      of ``2 pi``, the step's midpoint is solved and the step is taken only if the zero's argument moves the same way in
      both halves, neither half more than three times the other (the parabola through the three samples has no
      extremum inside), and the halves' changes of the zero's argument and of the anchor's argument sum to the whole
      step's (which is also checked at the midpoint of every step whose anchor's rest exceeds half of
      ``BRANCH_STEP_RAD``: only a whole turn of the anchor aliased in a step could put it off, not its turning back);
      otherwise each half is checked in the same way, with the turn-back the halves showed as its reach. A
      smooth extremum of the zero's argument near the positive real axis (a turning point of the round trip) is so
      refined until a sample lies beyond the axis, which makes its two crossings visible, or until it is too far from
      the axis to reach it;
    * wherever the zero's argument passes a multiple of ``2 pi`` within such a step, the table solves the voltage of the
      crossing (regula falsi to ``BRANCH_CROSSING_TOL_RAD``) and requires the zero there on the regime's side of
      ``|w| = 1`` by at least ``BRANCH_CROSSING_SPARE``. The modulus that decides a turn is thus evaluated where it
      decides it, never interpolated or bounded from the step's ends: the zero's distance to ``|w| = 1`` can change
      by any amount between two levels (an index-matched front puts it inside ``|w| < 1`` between two levels both well
      outside, and near critical coupling the margin oscillates with the voltage by about ``1e-4`` to ``1e-3``), and
      that matters only where the zero crosses the positive real axis.

    Turn-backs. A step can evade the endpoint reach and rest tests if the argument goes farther than the reach
    beyond both ends and returns. A pair of crossings costs a turn only when the zero lies on opposite sides
    of the unit circle at those crossings. Let ``d`` be the angular gap between the nearer end and the axis and
    ``u`` the absolute wrapped change. Reaching the axis and returning then takes at least ``u + 2 d`` of travel.
    The table also checks the midpoint when an optical estimate of the travel reaches this much. It uses the mean
    absolute change in sublayer tilt times the round-trip birefringent phase scale ``2 k0 gap |ne-no| / cos(theta_o)``
    (ordinary propagation angle). This extra test uses the existing directors. The estimate is a heuristic. A
    near-zero reflection can wind even over small director changes.

    Determinant continuation. When coupling or a change of winding defeats the scalar test, the table follows both
    diagonal elements through the Berreman boundary system. With its determinant ``D`` in a fixed basis of the
    mirror fields, the numerators are ``D R_aa`` and ``D R_bb``. Following all three phases separately exposes
    narrow resonances where the numerator and denominator each move by about a half turn in opposite directions
    and the ratio wraps back close to its starting value. Each step is at most the base voltage step above.
    The director motion estimate and the change in the round-trip estimate must be at most a quarter turn.
    Each determinant's wrapped phase changes by at most a quarter turn over the step and each half, with the
    halves adding to the whole. Otherwise the table bisects, up to ``CONTINUATION_MAX_HALVINGS`` levels. It rejects
    missing or non-finite factors and sampled diagonal amplitudes below ``CONTINUATION_MIN_AMPLITUDE``. This
    continuation can cost more than the scalar check, particularly close to a field zero. For reference, the
    scalar check on 2- to 4-level tables has measured about 10 to 16 times the cost of the levels alone.

    Labels in ``sampling["phase_branch"]``. A successful scalar check gives ``"round_trip"`` or ``"centre"``.
    A successful determinant check gives ``"continuation"`` for the modulated element and, under coupling, also
    the orthogonal one. The decoupled orthogonal element, Jones tables and tables with degenerate mirror modes at
    every level use ``"reflect"``. An unsafe crossing, exhausted refinement (``halvings_exhausted``) or failed
    continuation leaves the affected phase ``"unresolved"``, with the original per-level branches. A
    :class:`PhaseBranchWarning` flags exhaustion and unresolved jumps over ``pi`` between voltage neighbours.
    The per-level Moebius test is exact. Every continuation between samples is numerical and can miss a turn
    finer than the sampling resolves. Near critical coupling check a coarse table against a finer one."""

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
    a refinement limit (:class:`LookupTable`, *Branch*)."""


#: The largest change (rad) of the argument a table carries continuously in voltage (:class:`LookupTable`, *Branch*:
#: the modulated element's round-trip factor beyond what its round-trip estimate predicts, or its front reflection) that
#: it takes between two voltages without solving a voltage between them, and the most halvings of a voltage step it
#: makes to get there or to check the step (running out leaves the element unresolved).
BRANCH_STEP_RAD = math.pi / 4
BRANCH_MAX_HALVINGS = 8

#: The check of a table's regime between levels (:class:`LookupTable`, *Branch*), made at the voltages it samples (a
#: strong but not absolute indication: it can miss a turn-back finer than it resolves). ``BRANCH_EST_TURN_RAD`` and
#: ``BRANCH_ZERO_TURN_RAD``: the most the round-trip estimate and the zero's argument may each change within a step
#: (a quarter turn; steps are halved until both hold). ``BRANCH_MIN_STEPS``: the fewest steps a table's voltage range is
#: sampled in (these halvings do not count towards ``BRANCH_MAX_HALVINGS``). ``BRANCH_REACH_RAD``: how close (or, if
#: more, the step's own change) the zero's argument may come to a multiple of ``2 pi`` before the step is checked at its
#: midpoint to move monotonically. ``BRANCH_CROSSING_TOL_RAD``: how closely the voltage where the zero's argument
#: crosses a multiple of ``2 pi`` is solved, in at most ``BRANCH_CROSSING_MAX_STEPS`` steps; ``BRANCH_CROSSING_SPARE``:
#: the distance to ``|w| = 1`` the zero must keep there (in ``log``), the regime being taken only beyond the
#: director's convergence.
BRANCH_EST_TURN_RAD = math.pi / 2
BRANCH_ZERO_TURN_RAD = math.pi / 2
BRANCH_CROSSING_TOL_RAD = 1e-9
BRANCH_CROSSING_MAX_STEPS = 100
BRANCH_CROSSING_SPARE = 1e-6
BRANCH_MIN_STEPS = 8
BRANCH_REACH_RAD = math.pi / 8

# Separate determinant continuation can resolve very narrow but nonzero minima. It never
# continues a sample within this field amplitude of a null.
CONTINUATION_MIN_AMPLITUDE = 1e-6
CONTINUATION_MAX_HALVINGS = 22
_CONTINUATION = "continuation"

#: The winding (:class:`~os_optics_lc.optics._Branching`) that the branch of reflect()'s orthogonal estimate assumes:
#: ``R_bb`` does not turn with the extraordinary round trip.
_ORTHOGONAL_WINDING = 0

#: The modulated element's regimes (:class:`LookupTable`, *Branch*) by its winding: what is carried in voltage.
_ROUND_TRIP, _CENTRE = "round_trip", "centre"
_REGIME_WINDING = {_ROUND_TRIP: 1, _CENTRE: 0}


def _wrap(x: float) -> float:
    return x - 2 * math.pi * round(x / (2 * math.pi))


class _Unresolved(Exception):
    """The regime of a table's points cannot be checked between them (:class:`LookupTable`, *Branch*)."""


class _UnsafeCrossing(_Unresolved):
    """Do not overrule an observed near-null with a differently sampled path."""


_NAN = complex("nan")


@dataclass(frozen=True)
class _Point:
    """One voltage of a table: its director, :func:`reflect`'s modulated phase and round-trip estimate, the two
    elements' windings, and the modulated element's round-trip factor ``a1 / b0`` and front reflection ``a0 / b0``, its
    phase about each, its zero ``-a0 / a1`` and its zero and pole margins (:class:`~os_optics_lc.optics._Branching`);
    ``track``, the carried argument (the anchor or the continued modulated phase) once on the table's branch."""

    voltage: float
    director: DirectorProfile
    phase: float
    winding: tuple[int | None, int | None]
    front: complex = _NAN
    front_offset: float = math.nan
    slope: complex = _NAN
    slope_offset: float = math.nan
    zero: complex = _NAN
    estimate: float = math.nan
    margin: tuple[float, float] = (math.nan, math.nan)
    coupling: tuple[float, float] = (math.nan, math.nan)
    track: float = math.nan
    denominator: float = math.nan
    amplitude: float = math.nan
    orthogonal: float = math.nan
    orthogonal_amplitude: float = math.nan
    orthogonal_turns: int = 0

    @classmethod
    def of(cls, voltage: float, director: DirectorProfile, reflected) -> _Point:
        result, branching = reflected
        if branching.winding is None:
            return cls(float(voltage), director, result.phase_rad, (None, None))
        return cls(float(voltage), director, result.phase_rad, branching.winding, branching.front[0],
                   branching.front_offset[0], branching.slope[0], branching.slope_offset[0], branching.zero[0],
                   branching.estimate[0], branching.margin[0], branching.coupling,
                   denominator=branching.denominator_phase, amplitude=result.amplitude,
                   orthogonal=result.orthogonal_phase_rad, orthogonal_amplitude=result.orthogonal_amplitude)

    def factors(self) -> tuple[float, float, float]:
        """Arguments of the two Cramer numerators and their common denominator."""
        if (not all(map(math.isfinite, (self.phase, self.orthogonal, self.denominator, self.amplitude,
                                        self.orthogonal_amplitude, self.estimate)))
                or min(self.amplitude, self.orthogonal_amplitude) < CONTINUATION_MIN_AMPLITUDE):
            raise _Unresolved
        return self.phase + self.denominator, self.orthogonal + self.denominator, self.denominator

    def anchor(self, regime: str) -> complex:
        return self.slope if regime == _ROUND_TRIP else self.front

    def about(self, regime: str) -> float:
        """The phase about the regime's anchor: ``angle(R / anchor)``."""

        return self.slope_offset if regime == _ROUND_TRIP else self.front_offset

    def holds(self, regime: str) -> bool:
        """Whether the point is in ``regime``: the extraordinary and the ordinary wave decoupled (``coupling`` within
        ``optics.DECOUPLED_TOL``, so that the modulated element is the extraordinary wave's own), its modulated
        winding, the pole outside ``|w| <= 1`` and an anchor to carry."""

        return (_decoupled(self.coupling) and self.winding[0] == _REGIME_WINDING[regime]
                and all(math.isfinite(v) for v in (self.about(regime), self.estimate)) and self.margin[1] > 0)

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
    carried argument of its anchor plus the bounded phase about it. Otherwise try the determinant phases before
    falling back to :func:`reflect`'s per-level values."""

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
    base_step: float = math.inf  # the longest voltage step taken unhalved: the table's range / BRANCH_MIN_STEPS
    coupled: bool = False  # whether some point left unresolved has e and o coupled (for the warning's reason)
    #: Directors the sampling solved, shared between branches of cells whose director is the same (``fit_stroke``: only
    #: the gap and the optical indices change, and the reduced profile depends on neither), keyed by the voltage and the
    #: seed's node tilts bit for bit, so a hit is the profile ``solve_director`` returns for that call; ``None``: none.
    directors: dict | None = None
    _warned: set = field(default_factory=set)
    _continuing: bool = False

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

    def _measure(self, lo: _Point, hi: _Point) -> tuple[float, float, float, float]:
        """The step from ``lo`` to ``hi``: the change of the anchor's argument the round-trip estimate predicts, the
        wrapped rest beyond it, the estimate's change and the wrapped change of the zero's argument."""

        regime = self.regime
        moved = hi.estimate - lo.estimate
        predicted = moved if regime == _ROUND_TRIP else 0.0
        rest = _wrap(float(np.angle(hi.anchor(regime))) - float(np.angle(lo.anchor(regime))) - predicted)
        return predicted, rest, moved, _wrap(float(np.angle(hi.zero / lo.zero)))

    def _motion(self, lo: _Point, hi: _Point) -> float:
        """Optical scale of the director change, before signed phase changes can cancel.

        Use the round-trip birefringence times the mean absolute tilt change, scaled by
        the oblique path length in the ordinary medium. A refinement indicator, not a bound.
        """
        no, ne = self.cell.material.indices(self.wavelength_nm)
        polar = self.incident.polar_deg if isinstance(self.incident, Incident) else 0.0
        xi = self.cell.incident_index_at(self.wavelength_nm) * math.sin(math.radians(polar))
        path = self.cell.gap_um / math.sqrt(1 - (xi / no) ** 2)
        tilt = np.mean(np.abs(hi.director.tilt_mid_rad - lo.director.tilt_mid_rad))
        return 4 * math.pi * abs(ne - no) * path * float(tilt) / (self.wavelength_nm * 1e-3)

    def change(self, lo: _Point, hi: _Point, halvings: int = 0, reach: float | None = None) -> float:
        """The continuous change of the anchor's argument from ``lo`` to ``hi`` (:class:`LookupTable`, *Branch*): the
        change its round-trip estimate predicts (none for the front reflection) plus the wrapped rest, once the step is
        short enough (at most ``1 / BRANCH_MIN_STEPS`` of the table's voltage range), resolved (that rest at most
        ``BRANCH_STEP_RAD``), the zero followed (the estimate and the zero's argument each moving by at most a quarter
        turn) and, where the zero's argument comes within ``reach`` of a multiple of ``2 pi`` (by default
        ``BRANCH_REACH_RAD`` or its change across the step), the director motion suggests an excursion or the rest
        exceeds half its bound, checked at the step's
        midpoint (the halves consistent with the whole step and the zero's argument, where it comes near, moving
        monotonically across it); every crossing of that argument through a multiple of ``2 pi`` is then solved and
        must be in the regime. Else the sum over the two halves of the voltage step, each midpoint checked to be in the
        regime. Raises
        :class:`_Unresolved` where the regime cannot be checked, or where ``BRANCH_MAX_HALVINGS`` halvings (beyond
        those that make a step short enough) do not get there."""

        predicted, rest, moved, turned = self._measure(lo, hi)
        if lo.voltage == hi.voltage:
            return predicted + rest
        long = hi.voltage - lo.voltage > self.base_step
        followed = abs(moved) <= BRANCH_EST_TURN_RAD and abs(turned) <= BRANCH_ZERO_TURN_RAD
        if long or not (followed and abs(rest) <= BRANCH_STEP_RAD):
            mid = self._midpoint(lo, hi, halvings if long else halvings + 1)
            if not long:
                halvings += 1
            return self.change(lo, mid, halvings) + self.change(mid, hi, halvings)
        if reach is None:
            reach = max(BRANCH_REACH_RAD, abs(turned))
        start = float(np.angle(lo.zero))
        low, high = min(start, start + turned) - reach, max(start, start + turned) + reach
        near = math.floor(high / (2 * math.pi)) >= math.ceil(low / (2 * math.pi))  # the zero's argument near 2 pi k
        if not near:
            # Reaching the nearest axis and returning requires at least the end-to-end
            # travel plus twice the distance beyond the nearer end. No extra director solve.
            distance = min(abs(start), abs(_wrap(start + turned)))
            near = self._motion(lo, hi) >= abs(turned) + 2 * distance
            if not near and abs(rest) <= BRANCH_STEP_RAD / 2:
                return predicted + rest
        # checked at the midpoint: the anchor's rest and the zero's argument consistent, the latter, where it comes
        # near the positive real axis, also monotone
        mid = self._midpoint(lo, hi, halvings + 1)
        whole, first, second = (predicted, rest, moved, turned), self._measure(lo, mid), self._measure(mid, hi)
        consistent = self._consistent(whole, first, second)
        if consistent and (not near or self._monotone(first[3], second[3])):
            self._crossings(lo, mid, first[3])
            self._crossings(mid, hi, second[3])
            return first[0] + first[1] + second[0] + second[1]
        # the zero's argument may turn back within the step: each half with that excursion as its reach
        reach = abs(first[3]) + abs(second[3]) if consistent else None
        return self.change(lo, mid, halvings + 1, reach) + self.change(mid, hi, halvings + 1, reach)

    @staticmethod
    def _consistent(whole, first, second) -> bool:
        """Whether the two halves of a step, each ``(predicted, rest, moved, turned)`` as is the whole step, are each
        resolved and followed, and their changes of the anchor's argument and of the zero's argument sum to the whole
        step's (no turn aliased in the step's own wrapped changes)."""

        for predicted, rest, moved, turned in (first, second):
            if not (abs(rest) <= BRANCH_STEP_RAD and abs(moved) <= BRANCH_EST_TURN_RAD
                    and abs(turned) <= BRANCH_ZERO_TURN_RAD):
                return False
        return (abs(first[0] + first[1] + second[0] + second[1] - whole[0] - whole[1]) <= BRANCH_STEP_RAD
                and abs(first[3] + second[3] - whole[3]) <= BRANCH_ZERO_TURN_RAD)

    @staticmethod
    def _monotone(first: float, second: float) -> bool:
        """Whether the zero's argument, changing by ``first`` and ``second`` over the two halves of a step, moves
        monotonically at that resolution: the same way in both, neither more than three times the other (the parabola
        through the three samples then has no extremum inside the step)."""

        return first * second > 0 and max(abs(first), abs(second)) <= 3 * min(abs(first), abs(second))

    def _midpoint(self, lo: _Point, hi: _Point, halvings: int) -> _Point:
        """The point halfway between ``lo`` and ``hi``, once ``halvings`` is within ``BRANCH_MAX_HALVINGS`` (else the
        halvings are exhausted: :class:`_Unresolved`)."""

        if halvings > BRANCH_MAX_HALVINGS:
            self.exhausted = True
            raise _Unresolved
        return self._solve(0.5 * (lo.voltage + hi.voltage), lo)

    def _solve(self, voltage: float, seed: _Point) -> _Point:
        """The point at ``voltage`` (its director seeded with ``seed``'s), checked to be in the regime."""

        point = self.point(voltage, self._director(voltage, seed.director))
        if not point.holds(self.regime):
            self.coupled = self.coupled or point.coupled()
            if point.amplitude < CONTINUATION_MIN_AMPLITUDE:
                raise _UnsafeCrossing
            raise _Unresolved
        return point

    def _director(self, voltage: float, seed: DirectorProfile) -> DirectorProfile:
        """``solve_director`` at ``voltage`` seeded with ``seed``, from ``directors`` where it holds that call."""

        if self.directors is None:
            return solve_director(self.cell, voltage, n_z=self.n_z, tol=self.tol, initial=seed)
        key = (float(voltage), seed.tilt_rad.tobytes())
        solved = self.directors.get(key)
        if solved is None:
            solved = self.directors[key] = solve_director(self.cell, voltage, n_z=self.n_z, tol=self.tol, initial=seed)
        return solved if solved.gap_um == self.cell.gap_um else solved.with_gap(self.cell.gap_um)

    def _crossings(self, lo: _Point, hi: _Point, turned: float) -> None:
        """Checks the regime between ``lo`` and ``hi``, whose zero's argument changes continuously by ``turned``: at
        every voltage where that argument crosses a multiple of ``2 pi`` (the zero on the positive real axis, where
        it decides whether ``R(1) = (a1 / b0) (1 - z0) / (1 + b1 / b0)`` turns), solved to within
        ``BRANCH_CROSSING_TOL_RAD`` by regula falsi (Illinois), the zero must lie on the regime's side of ``|w| = 1`` by
        at least ``BRANCH_CROSSING_SPARE``. Raises :class:`_Unresolved` otherwise."""

        start = float(np.angle(lo.zero))
        low, high = sorted((start, start + turned))
        for k in range(math.ceil(low / (2 * math.pi)), math.floor(high / (2 * math.pi)) + 1):
            self._crossing(lo, hi, 2 * math.pi * k - start, turned)

    def _crossing(self, lo: _Point, hi: _Point, target: float, turned: float) -> None:
        regime = self.regime

        def check(point: _Point) -> None:
            if not point.spare(regime) >= BRANCH_CROSSING_SPARE:
                raise _UnsafeCrossing

        def offset(point: _Point) -> float:  # the zero's argument from lo's, continuous, less target
            return _wrap(float(np.angle(point.zero / lo.zero))) - target

        (a, fa), (b, fb) = (lo, -target), (hi, turned - target)
        if fa == 0 or fb == 0:
            check(a if fa == 0 else b)
            return
        side = 0
        for _ in range(BRANCH_CROSSING_MAX_STEPS):
            voltage = (a.voltage * fb - b.voltage * fa) / (fb - fa)
            if not min(a.voltage, b.voltage) < voltage < max(a.voltage, b.voltage):
                voltage = 0.5 * (a.voltage + b.voltage)
            if not min(a.voltage, b.voltage) < voltage < max(a.voltage, b.voltage):  # adjacent floats
                check(a)
                check(b)
                return
            point = self._solve(voltage, a)
            f = offset(point)
            if abs(f) <= BRANCH_CROSSING_TOL_RAD:
                check(point)
                return
            if (f < 0) == (fa < 0):
                a, fa = point, f
                if side < 0:
                    fb *= 0.5
                side = -1
            else:
                b, fb = point, f
                if side > 0:
                    fa *= 0.5
                side = 1
        raise _Unresolved

    def _continue(self, lo: _Point, hi: _Point, depth: int = 0) -> tuple[float, float]:
        """Follow both diagonal elements across a change of winding or coupled modes.

        Track the numerator and denominator separately so a narrow resonance, with
        opposite half turns that cancel in the wrapped ratio, is visible in each factor.
        """
        left, right = lo.factors(), hi.factors()
        if lo.voltage == hi.voltage:
            return 0.0, 0.0
        voltage = 0.5 * (lo.voltage + hi.voltage)
        if depth >= CONTINUATION_MAX_HALVINGS or voltage in (lo.voltage, hi.voltage):
            self.exhausted = True
            raise _Unresolved
        mid = self.point(voltage, self._director(voltage, lo.director))
        self.coupled |= mid.coupled()
        middle = mid.factors()
        if (abs(hi.voltage - lo.voltage) <= self.base_step and self._motion(lo, hi) <= BRANCH_EST_TURN_RAD
                and abs(hi.estimate - lo.estimate) <= BRANCH_EST_TURN_RAD):
            changes = []
            for a, b, c in zip(left, middle, right):
                first, second, whole = _wrap(b - a), _wrap(c - b), _wrap(c - a)
                if (max(abs(first), abs(second), abs(whole)) > BRANCH_EST_TURN_RAD
                        or abs(first + second - whole) > 1e-8):
                    break
                changes.append(whole)
            else:
                return changes[0] - changes[2], changes[1] - changes[2]
        a, b = self._continue(lo, mid, depth + 1)
        c, d = self._continue(mid, hi, depth + 1)
        return a + c, b + d

    def _turns(self, start: _Point, point: _Point) -> tuple[_Point, int]:
        if self.regime == _CONTINUATION:
            da, db = self._continue(start, point)
            track = start.track + da
            ortho = start.orthogonal_turns + round((start.orthogonal + db - point.orthogonal) / math.tau)
            return dataclasses.replace(point, track=track, orthogonal_turns=ortho), round((track - point.phase) / math.tau)
        track = start.track + self.change(start, point)
        return dataclasses.replace(point, track=track), round((track + point.about(self.regime) - point.phase) / math.tau)

    def turns(self, points: Sequence[_Point]) -> tuple[np.ndarray, list[_Point]]:
        """Whole turns of the modulated phase that put ``points`` on the table's branch (the point of lowest voltage
        keeping :func:`reflect`'s), and the points with their ``track``."""

        self.plan(points)
        if self.modulated == "reflect":
            return np.zeros(len(points)), list(points)
        order = np.argsort([p.voltage for p in points], kind="stable")
        span = points[order[-1]].voltage - points[order[0]].voltage
        self.base_step = span / BRANCH_MIN_STEPS if span > 0 else math.inf
        first = points[order[0]]
        for regime in (self.regime, _CONTINUATION):
            if regime is None or self.exhausted:
                continue
            self.regime = regime
            self._continuing = regime == _CONTINUATION
            turns, out = np.zeros(len(points)), list(points)
            try:
                if regime == _CONTINUATION:
                    first.factors()
                    initial = first.phase
                else:
                    initial = first.phase - first.about(regime)
                out[order[0]] = dataclasses.replace(first, track=initial)
                for prev, row in zip(order[:-1], order[1:]):
                    out[row], turns[row] = self._turns(out[prev], points[row])
            except _UnsafeCrossing:
                break
            except _Unresolved:
                continue
            self.modulated = regime
            if self.coupled:
                self.orthogonal = regime
            return turns, out
        self.regime, self.modulated = None, "unresolved"
        if self.coupled:
            self.orthogonal = "unresolved"
        return np.zeros(len(points)), list(points)

    def added_turns(self, known: Sequence[_Point], added: Sequence[_Point]) -> np.ndarray:
        """Whole turns (columns a and b) that put the ``added`` points on the branch of the ``known`` ones (a
        table's, from :meth:`turns`): in increasing voltage, each added point continues from the nearest point below
        it, known or added (from the lowest known point when it lies below them all)."""

        turns = np.zeros((len(added), 2))
        self._check_orthogonal(added)
        self.coupled |= any(p.coupled() for p in added)
        if self.regime is None:
            if self.modulated == "reflect" and {p.winding[0] for p in added} != {None}:
                self.modulated = "unresolved"  # the levels had no windings (Jones), these rows have
            return turns
        if self.regime != _CONTINUATION and not all(p.holds(self.regime) for p in added):
            if self.coupled:
                self.orthogonal = "unresolved"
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
                last, turns[row, 0] = self._turns(start, point)
                turns[row, 1] = last.orthogonal_turns
        except _Unresolved:
            self.modulated = "unresolved"
            if self.coupled:
                self.orthogonal = "unresolved"
            return np.zeros_like(turns)
        if self.regime == _CONTINUATION and self.coupled:
            self.orthogonal = _CONTINUATION
        return turns

    def finish(self, voltages: np.ndarray, phase: np.ndarray, ortho: np.ndarray) -> None:
        """Warns (once per kind) where the halvings ran out, and where an element left unresolved has two rows
        neighbouring in voltage whose phases differ by more than ``pi`` (a whole turn's jump, or a phase sampled too
        coarsely to tell)."""

        order = np.argsort(voltages, kind="stable")
        if self.exhausted:
            limit = (f"CONTINUATION_MAX_HALVINGS ({CONTINUATION_MAX_HALVINGS})" if self._continuing
                     else f"BRANCH_MAX_HALVINGS ({BRANCH_MAX_HALVINGS})")
            self._warn_once("halvings", f"a voltage step reached the refinement limit {limit} "
                            "without resolving the phase branch between its ends, so the modulated element is left "
                            "unresolved: its rows keep reflect()'s per-level branches")
        for name, element, values, why in (
                ("modulated", self.modulated, phase, "e and o couple (oblique incidence off the director's plane), so "
                 "the extraordinary phase also enters through their conversion" if self.coupled else "it turns with "
                 "the extraordinary round trip at some voltages and not at others, or could between them (near "
                 "critical coupling: the front reflection takes it over)"),
                ("orthogonal", self.orthogonal, ortho, "the coupled phase continuation could not be verified")):
            if element == "unresolved" and len(order) > 1 and np.max(np.abs(np.diff(values[order]))) > math.pi:
                self._warn_once(name, f"the {name} element's phase branch is not resolved: {why}, so its rows keep "
                                "reflect()'s per-level branches, and two rows neighbouring in voltage differ by more "
                                "than pi (a whole-turn jump, or a phase sampled too coarsely)")

    def _warn_once(self, kind: str, message: str) -> None:
        if kind not in self._warned:
            self._warned.add(kind)
            self._warn(message)


@_one_warning_per_call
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
    # an entry that needs no turn keeps its reflect() value bit for bit
    phase = np.array([r.phase_rad for r in results]) + 2 * math.pi * turns
    ortho = np.array([r.orthogonal_phase_rad + math.tau * p.orthogonal_turns for p, r in zip(points, results)])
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
