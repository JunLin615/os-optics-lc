"""Cell specification search and fabrication tolerance (#16), opt-in: ``from os_optics_lc.design import ...``.

The rest of the library answers "given this cell, what is its response?". This module asks the forward question: which
declared cell reaches a phase stroke at given wavelengths within a voltage budget, with limits on polarization leakage,
the engine's phase-only error, amplitude ripple and response time, and how far does the answer move under fabrication
errors of the gap, the pretilt, the alignment, the birefringence and the temperature? It adds no physics: every number
comes from :func:`~os_optics_lc.lookup_table` (the declared method), :func:`~os_optics_lc.phase_only_fidelity`,
:func:`~os_optics_lc.solve_director` / :func:`~os_optics_lc.reflect` (to refine a voltage),
:func:`~os_optics_lc.at_temperature` and :func:`~os_optics_lc.relaxation_time_s`. The results are engineering targets
of the declared model, not a vendor guarantee.

Evaluation (:func:`evaluate_cell`, :class:`CellPerformance`). The cell's table at each target wavelength on
``voltage_steps`` voltages evenly spaced over the budget ``[v_min, v_max]`` (:class:`Targets`), for a declared incident
field (default: normal incidence, polarized along the cell's modulated axis). Per wavelength:

* ``stroke_rad``: the largest change of the engine table's phase (the retardance, ``reference="ORTHOGONAL"``) from
  ``v_min`` over the budget's voltages. A calibrated look-up table can use any phase in that range, so this, not the
  phase at a particular level, is what a stroke target asks of the cell.
* ``stroke_voltage_v``: the lowest voltage at which that change reaches the target stroke, bracketed on the grid and
  then solved (Brent) with the director and the round trip at the voltage itself; ``nan`` where the budget does not
  reach it. ``drive_v`` is the largest over the wavelengths: a drive from ``v_min`` to ``drive_v`` reaches the stroke at
  every wavelength (:meth:`CellPerformance.drive`).
* ``conversion`` (the device's polarization leakage: the share of the reflected power in the polarization orthogonal to
  the incident one), ``coupling`` (``max(|R_ab|, |R_ba|)`` over ``sqrt(R_m)``, the axis coupling the engine's
  phase-only model drops), ``field_error`` (that model's relative field error for the incident polarization) and
  ``amplitude_ripple``: the largest of :func:`~os_optics_lc.phase_only_fidelity`'s per-level values over the whole
  budget (conservative at the grid's voltages: a cell driven only to ``drive_v`` does no worse there; between them,
  at ``drive_v`` itself say, the grid can miss a larger value), or with ``Targets(limits_over="drive")`` over the
  operating range ``[v_min, drive_v]`` (a table of the budget's voltages below ``drive_v`` and ``drive_v`` itself: one
  more table per wavelength), which the limits, feasibility and ranks then follow. ``field_error`` is that of the
  cell's own phase-only table; what the nominal cell's table gets wrong for a fabricated cell is its
  ``phase_error_rad`` and its ``conversion`` (*Tolerance*).
* ``relaxation_time_s``: :func:`~os_optics_lc.relaxation_time_s`, ``gamma_1 d^2 / (K pi^2)`` (needs
  ``Material.gamma1_pa_s``; ``None`` without it): the small-angle response time, a proxy for the switching speed.

Each declared target gives a relative margin, positive where it is met: ``(stroke - target) / target`` per wavelength
and ``(limit - value) / limit`` for every limit. A cell is feasible when its smallest margin, ``margin``, is not
negative.

Search (:func:`search_cells`). An enumeration, not an optimizer: every declared candidate cell (material and so mode,
pretilt, alignment azimuth, cover layers, incident medium, mirror; :func:`candidate_cells` builds the product) at every
gap of a declared grid is evaluated, and every edge of a run of feasible gaps between a feasible and an infeasible grid
gap is refined (regula falsi, Illinois, on the smallest margin, which is continuous in the gap) to ``gap_tol_um``. The
result lists the feasible gap windows of each candidate (with the drive voltages at their edges), every feasible design
(grid gaps and refined edges) ranked by a declared key (default ``"drive_v"``: the lowest drive voltage that reaches
every stroke target), and says plainly when no cell of the declared range is feasible rather than returning the
closest-looking one. A key that is monotone in the gap, as the drive voltage is (it falls as the gap grows), is best at
a window edge, which is refined; for any other key the best gap is known to the grid's resolution.

What the search ignores: anything not declared as a candidate (the elastic constants, permittivities and indices are
those of the declared materials; the pretilts, azimuths and stacks those listed), the drive curve between levels (a
calibrated look-up table is assumed, so only the reachable stroke counts), the temporal flicker of a PWM or bit-plane
drive (only the small-angle relaxation time; evaluate finalists with :func:`~os_optics_lc.temporal_table`), fringing
between pixels (:func:`~os_optics_lc.subpixel_field`), and every limit of the underlying model
(docs/MODEL_BOUNDARIES.md).

Tolerance (:func:`tolerance_analysis`). Declared independent fabrication errors (:class:`Tolerances`: normal standard
deviations or uniform half widths) of the gap, the pretilt, the alignment azimuth, the extraordinary index (the Cauchy
``a`` of ``n_e``: a birefringence offset at every wavelength) and the operating temperature (with a declared
:class:`~os_optics_lc.Thermal` model). The incident field stays the nominal cell's (the system's polarizer does not
follow a misaligned cell), so an alignment error appears as polarization leakage. A pretilt error that crosses the
substrate plane (ECB) or the normal (VA) gives the same director with the opposite tilt direction, so it is applied as
the mirrored tilt with the alignment azimuth turned by 180 deg (an identity of the director field, not an
approximation); any other perturbed cell the model refuses (a gap not positive, a pretilt outside its mode's range, a
temperature outside the thermal model's range, a birefringence that closes) is counted as invalid and as failing.

* Sensitivities: central differences of every metric over each parameter with a declared step (``DEFAULT_STEPS``):
  ``slopes`` (per unit of the parameter) and ``curvatures`` (second differences). Polarization leakage from an alignment
  error is quadratic in the error (its slope at the nominal cell is 0), so the predicted spread
  ``predicted_std`` keeps the curvature term (``s^2 var(x) + c^2 var(x^2) / 4`` per parameter, no cross terms);
  ``dominant`` names the parameter with the largest share of it. The phase error (below) is 0 at the nominal cell and
  not differentiable there (a largest modulus): its "slope" is its rate, ``(e(+h) + e(-h)) / 2h``, and its curvature
  is not taken (0), so its ``predicted_std`` is a typical size, not a spread.
* Monte Carlo: ``samples`` cells drawn with ``numpy.random.default_rng(seed)`` (one row of five draws per sample, in the
  order of ``PARAMETERS``, whatever is declared, so the first ``n`` samples of a run are the samples of a run of ``n``
  with the same seed), each evaluated as above, and against the nominal cell's table also the ``phase_error_rad`` at
  each wavelength: the largest change of the uncalibrated table phase (each level relative to ``v_min``, over the
  levels up to the nominal drive voltage) from the nominal cell's, what the table the engine holds gets wrong for that
  device. The yield is the share of samples that meet every target, with its binomial standard error and Wilson
  interval; ``yield_at(n)`` gives it over the first ``n`` samples. A sample the model refuses, in its cell or in its
  evaluation (a ``ValueError``), is invalid and fails. A yield over the stroke targets and ``max_phase_error_rad``
  together mixes two scenarios: the stroke is what each device's own calibrated look-up table can use, the phase error
  what the nominal table gets wrong uncalibrated; ``target_yield`` gives each target's share on its own.

Costs. One evaluation is, per wavelength, one :func:`~os_optics_lc.lookup_table` of ``voltage_steps`` levels, a Brent
solve of the stroke voltage (about 5 director solves of about 1 ms, after a finer 9-level table of the bracket where the
grid's step changes the phase by more than a quarter turn) and :func:`~os_optics_lc.phase_only_fidelity` (well under
1 ms). With the defaults (33 voltages, ``n_z`` 128) that is about 50 ms per wavelength with the Jones method and 80 to
160 ms with the Berreman method on one core (the synthetic ECB and VA cells of the tests, 0 to 6 V). A search costs one
evaluation per candidate and grid gap plus about 2 to 15 per refined window edge (``evidence["evaluations"]``); a
tolerance analysis ``2 + 2 P + samples`` evaluations for ``P`` declared parameters (200 samples of a cell at two
wavelengths: about 25 s with the Jones method).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq

from ._version import __version__
from .cell import Cauchy, Cell, DriveMap, Material, _one_warning_per_call
from .device import LookupTable, lookup_table
from .director import DEFAULT_N_Z, DEFAULT_TOL, solve_director
from .fidelity import phase_only_fidelity
from .optics import Incident, Method, reflect
from .temporal import relaxation_time_s
from .thermal import Thermal, at_temperature

#: Default number of voltages a design's tables sample the voltage budget at.
DEFAULT_VOLTAGE_STEPS = 33
#: Default gap tolerance (um) to which a search refines the edges of a feasible gap window.
DEFAULT_GAP_TOL_UM = 1e-4
#: How closely (V) the stroke voltage is solved.
STROKE_VOLTAGE_TOL_V = 1e-9
#: A stroke-voltage bracket whose retardance changes by more than a quarter turn is narrowed on a finer table of this
#: many voltages, at most ``MAX_SUBDIVISIONS`` times.
SUBDIVISION_STEPS = 9
MAX_SUBDIVISIONS = 8
#: The most regula-falsi steps a window edge takes (a bisection is forced whenever two steps did not halve the bracket).
MAX_EDGE_STEPS = 100
#: The fabrication parameters of :class:`Tolerances`, in the order a Monte Carlo sample draws them.
PARAMETERS = ("gap_um", "pretilt_deg", "alignment_azimuth_deg", "ne_a", "temperature_c")
#: Units of :data:`PARAMETERS` (for statements).
UNITS = {"gap_um": "um", "pretilt_deg": "deg", "alignment_azimuth_deg": "deg", "ne_a": "(index)", "temperature_c": "K"}
#: Default central-difference steps of :func:`tolerance_analysis`'s sensitivities.
DEFAULT_STEPS = {"gap_um": 0.01, "pretilt_deg": 0.05, "alignment_azimuth_deg": 0.05, "ne_a": 1e-4,
                 "temperature_c": 0.25}
#: The keys :func:`search_cells` ranks feasible designs by (lower is better, but ``"margin"``: higher is better).
RANK_KEYS = ("drive_v", "margin", "relaxation_time_s", "conversion", "field_error")
#: The limits of :class:`Targets` and the per-wavelength metric of :class:`CellPerformance` each bounds.
LIMITS = {"max_conversion": "conversion", "max_coupling": "coupling", "max_field_error": "field_error",
          "max_amplitude_ripple": "amplitude_ripple", "max_phase_error_rad": "phase_error_rad"}

Distribution = Literal["normal", "uniform"]
LimitRange = Literal["budget", "drive"]


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _nm(wavelength_nm: float) -> str:
    return f"{wavelength_nm:g}nm"


@dataclass(frozen=True)
class Targets:
    """What a design must reach (module docstring).

    * ``wavelengths_nm``: the target wavelengths (at least one, distinct).
    * ``v_max`` / ``v_min``: the voltage budget, RMS volts across the liquid crystal (``0 <= v_min < v_max``).
    * ``stroke_rad``: the phase stroke to reach from ``v_min`` within the budget, one value for every wavelength or one
      per wavelength (default ``2 pi``).
    * ``max_conversion``, ``max_coupling``, ``max_field_error``, ``max_amplitude_ripple``: optional limits on the
      largest polarization leakage, axis coupling, phase-only field error and amplitude ripple over the budget's
      voltages, at every wavelength (:class:`CellPerformance`).
    * ``max_relaxation_time_s``: optional limit on the small-angle relaxation time (the material must declare
      ``gamma1_pa_s``).
    * ``max_phase_error_rad``: optional limit on the uncalibrated phase error against a nominal cell; only
      :func:`tolerance_analysis` evaluates it (a nominal cell has none). A yield that combines it with the stroke
      targets mixes two scenarios: the stroke counts what a calibrated look-up table of each device can use, the phase
      error what the nominal cell's table, used uncalibrated, gets wrong (module docstring, *Tolerance*).
    * ``limits_over``: the voltages the leakage, coupling, field error and ripple limits (and the metrics) are taken
      over: ``"budget"`` (default) the whole budget ``[v_min, v_max]``, conservative; ``"drive"`` the operating range
      ``[v_min, drive_v]`` of a cell that reaches every stroke (its own table on the budget's voltages below
      ``drive_v`` and at ``drive_v``; a cell that does not reach one keeps the budget's), so feasibility and the
      ``"conversion"`` and ``"field_error"`` ranks follow the operating range.

    Every limit is positive; ``None`` (default) does not constrain."""

    wavelengths_nm: tuple[float, ...]
    v_max: float
    v_min: float = 0.0
    stroke_rad: float | tuple[float, ...] = 2 * math.pi
    max_conversion: float | None = None
    max_coupling: float | None = None
    max_field_error: float | None = None
    max_amplitude_ripple: float | None = None
    max_relaxation_time_s: float | None = None
    max_phase_error_rad: float | None = None
    limits_over: LimitRange = "budget"

    def __post_init__(self) -> None:
        if self.limits_over not in ("budget", "drive"):
            raise ValueError("limits_over is 'budget' or 'drive'")
        waves = tuple(_finite("wavelengths_nm", w) for w in np.atleast_1d(self.wavelengths_nm))
        if not waves or any(w <= 0 for w in waves) or len(set(waves)) != len(waves):
            raise ValueError("wavelengths_nm holds at least one wavelength, each positive and distinct")
        object.__setattr__(self, "wavelengths_nm", waves)
        v_min, v_max = _finite("v_min", self.v_min), _finite("v_max", self.v_max)
        if not 0 <= v_min < v_max:
            raise ValueError("the voltage budget is 0 <= v_min < v_max")
        object.__setattr__(self, "v_min", v_min)
        object.__setattr__(self, "v_max", v_max)
        strokes = tuple(_finite("stroke_rad", s) for s in np.atleast_1d(self.stroke_rad))
        if len(strokes) == 1:
            strokes = strokes * len(waves)
        if len(strokes) != len(waves) or any(s <= 0 for s in strokes):
            raise ValueError("stroke_rad is one positive stroke, or one per wavelength")
        object.__setattr__(self, "stroke_rad", strokes if len(set(strokes)) > 1 else strokes[0])
        for name in (*LIMITS, "max_relaxation_time_s"):
            value = getattr(self, name)
            if value is not None:
                if _finite(name, value) <= 0:
                    raise ValueError(f"{name} is positive (or None: not constrained)")
                object.__setattr__(self, name, float(value))

    @property
    def strokes_rad(self) -> tuple[float, ...]:
        """The stroke target of each wavelength."""

        s = self.stroke_rad
        return tuple(s) if isinstance(s, tuple) else (float(s),) * len(self.wavelengths_nm)


@dataclass(frozen=True)
class _Settings:
    incident: Incident | None
    method: Method
    voltage_steps: int
    n_z: int
    tol: float

    @classmethod
    def of(cls, incident, method, voltage_steps, n_z, tol) -> _Settings:
        if int(voltage_steps) != voltage_steps or voltage_steps < 2:
            raise ValueError("voltage_steps is an integer >= 2")
        if incident is not None and not isinstance(incident, Incident):
            incident = Incident(tuple(incident))
        return cls(incident, method, int(voltage_steps), int(n_z), float(tol))

    def incident_for(self, cell: Cell) -> Incident:
        if self.incident is not None:
            return self.incident
        a = math.radians(cell.alignment_azimuth_deg)
        return Incident((math.cos(a), math.sin(a)))

    def note(self) -> dict:
        inc = self.incident
        return {"method": self.method, "voltage_steps": self.voltage_steps, "n_z": self.n_z, "tol": self.tol,
                "incident": None if inc is None else {"jones": [[v.real, v.imag] for v in inc.jones],
                                                      "polar_deg": inc.polar_deg, "azimuth_deg": inc.azimuth_deg}}


@dataclass(frozen=True)
class CellPerformance:
    """A cell's evaluation against :class:`Targets` (module docstring). Per-wavelength arrays are indexed like
    ``wavelengths_nm``; ``tables`` holds the :class:`~os_optics_lc.LookupTable` of each wavelength over the budget;
    ``phase_error_rad`` is ``None`` unless the cell was evaluated against a nominal one (:func:`tolerance_analysis`);
    ``margins`` maps each declared target (``"stroke@<wavelength>nm"`` and the names of the limits) to its relative
    margin."""

    cell: Cell
    targets: Targets
    wavelengths_nm: np.ndarray
    stroke_rad: np.ndarray
    stroke_voltage_v: np.ndarray
    conversion: np.ndarray
    coupling: np.ndarray
    field_error: np.ndarray
    amplitude_ripple: np.ndarray
    phase_error_rad: np.ndarray | None
    relaxation_time_s: float | None
    margins: dict
    tables: tuple[LookupTable, ...]
    sampling: dict = field(default_factory=dict)

    @property
    def drive_v(self) -> float:
        """The voltage that reaches the stroke target at every wavelength (``nan`` where the budget does not)."""

        v = self.stroke_voltage_v
        return float("nan") if np.any(np.isnan(v)) else float(np.max(v))

    @property
    def margin(self) -> float:
        """The smallest relative margin: not negative where every target is met."""

        return float(min(self.margins.values()))

    @property
    def feasible(self) -> bool:
        return self.margin >= 0

    @property
    def gap_um(self) -> float:
        return self.cell.gap_um

    def drive(self, levels: int = 256) -> DriveMap:
        """A linear drive from ``v_min`` to :attr:`drive_v`, which reaches the stroke at every wavelength: the drive to
        give :func:`os_optics_lc.engine.to_modulator_model` with :attr:`cell`. ``ValueError`` where a stroke is not
        reached."""

        if math.isnan(self.drive_v):
            raise ValueError("the voltage budget does not reach the stroke target at every wavelength")
        return DriveMap.linear(levels, self.targets.v_min, self.drive_v)

    def metrics(self) -> dict:
        """Every metric as a name -> float mapping (per-wavelength ones named ``"<metric>@<wavelength>nm"``)."""

        out = {}
        for i, w in enumerate(self.wavelengths_nm):
            for name in ("stroke_rad", "stroke_voltage_v", "conversion", "coupling", "field_error",
                         "amplitude_ripple"):
                out[f"{name}@{_nm(w)}"] = float(getattr(self, name)[i])
            if self.phase_error_rad is not None:
                out[f"phase_error_rad@{_nm(w)}"] = float(self.phase_error_rad[i])
        out["drive_v"] = self.drive_v
        if self.relaxation_time_s is not None:
            out["relaxation_time_s"] = float(self.relaxation_time_s)
        return out


def _stroke_voltage(cell: Cell, table: LookupTable, k: int, target: float, incident: Incident,
                    settings: _Settings) -> float:
    """The voltage in ``(V[k-1], V[k]]`` at which the retardance's change from the first level reaches ``target``. A
    bracket whose retardance changes by more than a quarter turn is first narrowed on finer tables of the bracket
    (:func:`~os_optics_lc.lookup_table` of ``SUBDIVISION_STEPS`` voltages, put on the table's branch at its lower end);
    then Brent on the director and round trip solved at the voltage itself, each retardance put on the branch nearest
    the linear interpolation of the bracket's."""

    wavelength = table.wavelength_nm
    base = float(table.retardance_rad[0])
    volts, ret, directors = table.voltages_v, table.retardance_rad, table.directors
    for _ in range(MAX_SUBDIVISIONS + 1):
        va, vb, ra, rb = float(volts[k - 1]), float(volts[k]), float(ret[k - 1]), float(ret[k])
        fa, fb = abs(ra - base) - target, abs(rb - base) - target
        seed = directors[k - 1]
        if fb <= 0.0:
            return vb
        if abs(rb - ra) <= math.pi / 2:
            break
        sub = lookup_table(cell, DriveMap.table(np.linspace(va, vb, SUBDIVISION_STEPS)), wavelength,
                           incident=incident, method=settings.method, n_z=settings.n_z, tol=settings.tol)
        volts, directors = sub.voltages_v, sub.directors
        ret = sub.retardance_rad + (ra - sub.retardance_rad[0])
        reached = np.nonzero(np.abs(ret - base) >= target)[0]
        # never the first voltage, where the change is ra's own (short of the target): rounding cannot wrap k to -1
        k = max(1, int(reached[0])) if reached.size else len(volts) - 1
    else:
        raise ValueError(f"the retardance changes by {abs(rb - ra):.3g} rad between {va:.10g} and {vb:.10g} V after "
                         f"{MAX_SUBDIVISIONS} subdivisions: the stroke voltage cannot be bracketed")

    def f(v: float) -> float:
        if v == va:
            return fa
        if v == vb:
            return fb
        director = solve_director(cell, v, n_z=settings.n_z, tol=settings.tol, initial=seed)
        raw = reflect(cell, wavelength, director=director, incident=incident, method=settings.method).retardance_rad
        guess = ra + (rb - ra) * (v - va) / (vb - va)
        value = raw + 2 * math.pi * round((guess - raw) / (2 * math.pi))
        return abs(value - base) - target

    if fa >= 0.0:  # a finer table met the target at its lower end (rounding): that voltage
        return va
    return float(brentq(f, va, vb, xtol=STROKE_VOLTAGE_TOL_V, rtol=4 * np.finfo(float).eps))


def _relative(limit: float, value: float) -> float:
    return (limit - value) / limit


def _evaluate(cell: Cell, targets: Targets, settings: _Settings, *, incident: Incident | None = None,
              reference: CellPerformance | None = None) -> CellPerformance:
    incident = settings.incident_for(cell) if incident is None else incident
    voltages = np.linspace(targets.v_min, targets.v_max, settings.voltage_steps)
    drive = DriveMap.table(voltages)
    tables, rows = [], []
    for i, (w, target) in enumerate(zip(targets.wavelengths_nm, targets.strokes_rad)):
        table = lookup_table(cell, drive, w, incident=incident, method=settings.method, n_z=settings.n_z,
                             tol=settings.tol)
        change = np.abs(table.retardance_rad - table.retardance_rad[0])
        reached = np.nonzero(change >= target)[0]
        voltage = float("nan") if reached.size == 0 else _stroke_voltage(cell, table, int(reached[0]), target,
                                                                           incident, settings)
        fid = phase_only_fidelity(cell, table)
        error = None
        if reference is not None:
            ref = reference.tables[i]
            if not np.array_equal(ref.voltages_v, table.voltages_v):
                raise ValueError("the reference was evaluated on other voltages")
            used = voltages <= (reference.drive_v if not math.isnan(reference.drive_v) else targets.v_max)
            own = table.retardance_rad - table.retardance_rad[0]
            nominal = ref.retardance_rad - ref.retardance_rad[0]
            error = float(np.max(np.abs(own - nominal)[used]))
        tables.append(table)
        rows.append((float(np.max(change)), voltage, float(np.max(fid.conversion)),
                     float(max(np.max(fid.cross_ab), np.max(fid.cross_ba))), fid.max_field_error,
                     float(np.max(fid.amplitude_ripple)), error))
    stroke, volts, conversion, coupling, field_error, ripple = (np.array(c, dtype=float) for c in list(zip(*rows))[:6])
    drive_v = float("nan") if np.any(np.isnan(volts)) else float(np.max(volts))
    if targets.limits_over == "drive" and not math.isnan(drive_v):
        # the operating range [v_min, drive_v]: its own table (the ripple is relative to that table's peak)
        operating = DriveMap.table(np.append(voltages[voltages < drive_v], drive_v))
        for i, w in enumerate(targets.wavelengths_nm):
            fid = phase_only_fidelity(cell, lookup_table(cell, operating, w, incident=incident,
                                                         method=settings.method, n_z=settings.n_z, tol=settings.tol))
            conversion[i] = float(np.max(fid.conversion))
            coupling[i] = float(max(np.max(fid.cross_ab), np.max(fid.cross_ba)))
            field_error[i] = fid.max_field_error
            ripple[i] = float(np.max(fid.amplitude_ripple))
    errors = None if reference is None else np.array([r[6] for r in rows], dtype=float)
    has_gamma = cell.material.gamma1_pa_s is not None
    tau = relaxation_time_s(cell) if (has_gamma or targets.max_relaxation_time_s is not None) else None
    margins = {f"stroke@{_nm(w)}": float((s - t) / t)
               for w, s, t in zip(targets.wavelengths_nm, stroke, targets.strokes_rad)}
    values = {"conversion": conversion, "coupling": coupling, "field_error": field_error,
              "amplitude_ripple": ripple, "phase_error_rad": errors}
    for name, metric in LIMITS.items():
        limit = getattr(targets, name)
        if limit is not None and values[metric] is not None:
            margins[name] = _relative(limit, float(np.max(values[metric])))
    if targets.max_relaxation_time_s is not None:
        margins["max_relaxation_time_s"] = _relative(targets.max_relaxation_time_s, tau)
    return CellPerformance(
        cell=cell, targets=targets, wavelengths_nm=np.array(targets.wavelengths_nm), stroke_rad=stroke,
        stroke_voltage_v=volts, conversion=conversion, coupling=coupling, field_error=field_error,
        amplitude_ripple=ripple, phase_error_rad=errors, relaxation_time_s=tau, margins=margins,
        tables=tuple(tables), sampling={**settings.note(), "limits_over": targets.limits_over, "incident_used": {
            "jones": [[v.real, v.imag] for v in incident.jones], "polar_deg": incident.polar_deg,
            "azimuth_deg": incident.azimuth_deg}},
    )


@_one_warning_per_call
def evaluate_cell(
    cell: Cell,
    targets: Targets,
    *,
    incident: Incident | None = None,
    method: Method = "jones",
    voltage_steps: int = DEFAULT_VOLTAGE_STEPS,
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> CellPerformance:
    """``cell`` against ``targets`` (module docstring, *Evaluation*). ``incident``: the incident field (default: normal
    incidence along the cell's modulated axis); ``method``, ``n_z``, ``tol``: as :func:`~os_optics_lc.lookup_table`;
    ``voltage_steps``: the voltages the budget is sampled at (the stroke voltage is then solved between them)."""

    return _evaluate(cell, targets, _Settings.of(incident, method, voltage_steps, n_z, tol))


def candidate_cells(
    materials: Sequence[Material],
    pretilts_deg: Sequence[float],
    *,
    alignment_azimuths_deg: Sequence[float] = (0.0,),
    stacks: Sequence[Mapping] = ({},),
    gap_um: float = 1.0,
) -> tuple[Cell, ...]:
    """Every combination of the declared choices as a :class:`~os_optics_lc.Cell`: each material in the mode its
    dielectric anisotropy allows (positive: ECB, negative: VA), each pretilt valid for that mode (ECB ``[0, 45)``, VA
    ``(45, 90]``; the others are skipped), each alignment azimuth, and each stack, a mapping of further ``Cell`` fields
    (``cover_layers``, ``incident_index``, ``mirror``, ``mirror_reflectance``). ``gap_um`` is a placeholder:
    :func:`search_cells` sets the gap. ``ValueError`` when no combination is valid."""

    cells = []
    for material in materials:
        mode = "ECB" if material.delta_eps > 0 else "VA"
        for pretilt in pretilts_deg:
            if not (0 <= pretilt < 45 if mode == "ECB" else 45 < pretilt <= 90):
                continue
            for azimuth in alignment_azimuths_deg:
                for stack in stacks:
                    cells.append(Cell(material, gap_um=gap_um, mode=mode, pretilt_deg=pretilt,
                                      alignment_azimuth_deg=azimuth, **dict(stack)))
    if not cells:
        raise ValueError("no declared pretilt is valid for the mode of any declared material")
    return tuple(cells)


@dataclass(frozen=True)
class GapWindow:
    """A run of feasible gaps of one candidate (``candidate``: its index in :attr:`CellSearch.candidates`). ``low`` /
    ``high``: the designs at its edges, feasible; an edge is ``"refined"`` (to the search's ``gap_tol_um`` of an
    infeasible gap) or ``"range"`` (the end of the declared gap grid: the window may extend beyond it)."""

    candidate: int
    low: CellPerformance
    high: CellPerformance
    low_edge: Literal["refined", "range"]
    high_edge: Literal["refined", "range"]

    @property
    def gaps_um(self) -> tuple[float, float]:
        return self.low.gap_um, self.high.gap_um

    @property
    def drive_v(self) -> tuple[float, float]:
        """The drive voltages at the two edges, ``(low gap, high gap)``."""

        return self.low.drive_v, self.high.drive_v


@dataclass(frozen=True)
class CellSearch:
    """The result of :func:`search_cells` (module docstring, *Search*). ``evaluated[i][j]``: candidate ``i`` at
    ``gaps_um[j]``; ``windows``: every feasible gap window; ``feasible``: every feasible design (grid gaps and refined
    edges), best first by ``rank``; ``best``: the first, or ``None`` when no cell of the declared range is feasible;
    ``statement``: what was searched, optimized and ignored; ``evidence``: the grid, settings and counts."""

    targets: Targets
    candidates: tuple[Cell, ...]
    gaps_um: np.ndarray
    evaluated: tuple[tuple[CellPerformance, ...], ...]
    windows: tuple[GapWindow, ...]
    feasible: tuple[CellPerformance, ...]
    rank: str
    statement: str
    evidence: dict

    @property
    def best(self) -> CellPerformance | None:
        return self.feasible[0] if self.feasible else None

    @property
    def found(self) -> bool:
        return bool(self.feasible)


def _rank_value(perf: CellPerformance, rank: str) -> float:
    if rank == "drive_v":
        return perf.drive_v
    if rank == "margin":
        return -perf.margin
    if rank == "relaxation_time_s":
        if perf.relaxation_time_s is None:
            raise ValueError("rank 'relaxation_time_s' needs gamma1_pa_s on every candidate's material")
        return perf.relaxation_time_s
    return float(np.max(getattr(perf, rank)))


def _edge(evaluate, inside: CellPerformance, outside: CellPerformance, gap_tol: float):
    """Refines the feasibility edge between a feasible and an infeasible gap: Illinois regula falsi on the smallest
    margin, with a bisection whenever two steps did not halve the bracket, and every point at least ``0.9 gap_tol`` from
    the bracket's ends. Returns the feasible end of the final
    bracket, its infeasible end and the steps taken."""

    a, b = inside, outside
    fa, fb = a.margin, b.margin
    side, steps, width = 0, 0, abs(b.gap_um - a.gap_um)
    since = 0
    while abs(b.gap_um - a.gap_um) > gap_tol and steps < MAX_EDGE_STEPS:
        ga, gb = a.gap_um, b.gap_um
        if since >= 2:
            gap = 0.5 * (ga + gb)
        else:
            gap = (ga * fb - gb * fa) / (fb - fa)
            if not min(ga, gb) < gap < max(ga, gb):
                gap = 0.5 * (ga + gb)
        # at least nearly gap_tol from both ends (Brent's minimum step), so a step that lands on the edge is closed
        # by the next one instead of by bisections of the far end
        room, toward = 0.9 * gap_tol, math.copysign(1.0, gb - ga)
        if abs(gb - ga) <= 2 * room:
            gap = 0.5 * (ga + gb)
        elif abs(gap - ga) < room:
            gap = ga + toward * room
        elif abs(gb - gap) < room:
            gap = gb - toward * room
        if not min(ga, gb) < gap < max(ga, gb):  # adjacent floats
            break
        p = evaluate(gap)
        steps += 1
        if p.margin >= 0:
            a, fa = p, p.margin
            if side > 0:
                fb *= 0.5
            side = 1
        else:
            b, fb = p, p.margin
            if side < 0:
                fa *= 0.5
            side = -1
        now = abs(b.gap_um - a.gap_um)
        since = 0 if now <= 0.5 * width else since + 1
        if since == 0:
            width = now
    return a, b, steps


@_one_warning_per_call
def search_cells(
    candidates: Sequence[Cell],
    targets: Targets,
    *,
    gaps_um: Sequence[float],
    gap_tol_um: float = DEFAULT_GAP_TOL_UM,
    rank: str = "drive_v",
    incident: Incident | None = None,
    method: Method = "jones",
    voltage_steps: int = DEFAULT_VOLTAGE_STEPS,
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> CellSearch:
    """Every candidate cell (its own gap is replaced) at every gap of ``gaps_um`` evaluated against ``targets``
    (:func:`evaluate_cell`), the edges of every feasible gap window refined to ``gap_tol_um``, and the feasible designs
    ranked by ``rank`` (one of ``RANK_KEYS``; module docstring, *Search*). ``incident`` (default: each candidate's own
    modulated axis at normal incidence), ``method``, ``voltage_steps``, ``n_z``, ``tol``: as :func:`evaluate_cell`."""

    candidates = tuple(candidates)
    if not candidates or not all(isinstance(c, Cell) for c in candidates):
        raise ValueError("candidates holds at least one Cell")
    gaps = np.unique(np.array([_finite("gaps_um", g) for g in gaps_um], dtype=float))
    if gaps.size == 0 or gaps[0] <= 0:
        raise ValueError("gaps_um holds at least one positive gap")
    if not (_finite("gap_tol_um", gap_tol_um) > 0):
        raise ValueError("gap_tol_um is positive")
    if rank not in RANK_KEYS:
        raise ValueError(f"rank is one of {RANK_KEYS}")
    settings = _Settings.of(incident, method, voltage_steps, n_z, tol)
    evaluated, windows, feasible, refinements = [], [], [], 0
    for index, candidate in enumerate(candidates):
        def evaluate(gap: float, candidate=candidate) -> CellPerformance:
            return _evaluate(dataclasses.replace(candidate, gap_um=float(gap)), targets, settings)

        row = tuple(evaluate(g) for g in gaps)
        evaluated.append(row)
        ok = [p.feasible for p in row]
        j = 0
        while j < len(row):
            if not ok[j]:
                j += 1
                continue
            start = j
            while j + 1 < len(row) and ok[j + 1]:
                j += 1
            low, high, low_edge, high_edge = row[start], row[j], "range", "range"
            if start > 0:
                low, _, steps = _edge(evaluate, row[start], row[start - 1], gap_tol_um)
                low_edge, refinements = "refined", refinements + steps
            if j + 1 < len(row):
                high, _, steps = _edge(evaluate, row[j], row[j + 1], gap_tol_um)
                high_edge, refinements = "refined", refinements + steps
            windows.append(GapWindow(index, low, high, low_edge, high_edge))
            for p in {id(q): q for q in (*row[start:j + 1], low, high)}.values():
                feasible.append((index, p))
            j += 1
    ordered = sorted(feasible, key=lambda item: (_rank_value(item[1], rank), item[0], item[1].gap_um))
    ranked = tuple(p for _, p in ordered)
    statement = _search_statement(candidates, targets, gaps, gap_tol_um, rank, settings, windows, ranked, evaluated)
    evidence = {
        "kind": "CELL_SEARCH", "source": f"os-optics-lc {__version__}", "candidates": len(candidates),
        "gaps_um": [float(g) for g in gaps], "gap_tol_um": float(gap_tol_um), "rank": rank,
        "settings": settings.note(), "evaluations": len(candidates) * len(gaps) + refinements,
        "windows": [{"candidate": w.candidate, "gaps_um": list(w.gaps_um), "drive_v": list(w.drive_v),
                     "edges": [w.low_edge, w.high_edge]} for w in windows],
        "feasible_designs": len(ranked),
    }
    return CellSearch(targets, candidates, gaps, tuple(evaluated), tuple(windows), ranked, rank, statement, evidence)


def _describe(cell: Cell) -> str:
    extras = []
    if cell.cover_layers:
        extras.append(f"{len(cell.cover_layers)} cover layer(s)")
    if cell.mirror is not None:
        extras.append(f"mirror {cell.mirror.name!r}")
    elif cell.mirror_reflectance != 1:
        extras.append(f"mirror reflectance {cell.mirror_reflectance:g}")
    if cell.incident_index is not None:
        extras.append(f"incident index {cell.incident_index:g}")
    return (f"{cell.material.name} {cell.mode}, pretilt {cell.pretilt_deg:g} deg, alignment "
            f"{cell.alignment_azimuth_deg:g} deg" + "".join(f", {e}" for e in extras))


def _targets_text(targets: Targets) -> str:
    strokes = ", ".join(f"{s:.4g} rad at {w:g} nm" for w, s in zip(targets.wavelengths_nm, targets.strokes_rad))
    parts = [f"a stroke of {strokes} within {targets.v_min:g} to {targets.v_max:g} V"]
    for name in (*LIMITS, "max_relaxation_time_s"):
        value = getattr(targets, name)
        if value is not None:
            parts.append(f"{name} {value:g}")
    if targets.limits_over == "drive":
        parts.append("limits over v_min to each cell's drive_v")
    return "; ".join(parts)


def _search_statement(candidates, targets, gaps, gap_tol, rank, settings, windows, ranked, evaluated) -> str:
    lines = [
        f"Searched {len(candidates)} declared candidate cell(s) at {len(gaps)} gap(s) from {gaps[0]:g} to "
        f"{gaps[-1]:g} um for {_targets_text(targets)}, with lookup_table ({settings.method}, n_z {settings.n_z}) on "
        f"{settings.voltage_steps} voltages over the budget and phase_only_fidelity for the incident polarization.",
    ]
    if not ranked:
        best = max((p for row in evaluated for p in row), key=lambda p: p.margin)
        worst = min(best.margins, key=best.margins.get)
        lines.append(
            "No feasible cell in the declared range: no candidate meets every target at any gap of the grid. The "
            f"largest smallest margin is {best.margin:.3g} ({worst}), for {_describe(best.cell)} at {best.gap_um:g} um "
            "(not a design: widen the declared range or relax a target).")
    else:
        best = ranked[0]
        lines.append(f"{len(windows)} feasible gap window(s), {len(ranked)} feasible design(s).")
        for w in windows:
            lines.append(
                f"Candidate {w.candidate} ({_describe(candidates[w.candidate])}): gaps {w.gaps_um[0]:.6g} "
                f"({w.low_edge}) to {w.gaps_um[1]:.6g} um ({w.high_edge}), drive {w.drive_v[1]:.4g} to "
                f"{w.drive_v[0]:.4g} V.")
        lines.append(
            f"Best by {rank}: {_describe(best.cell)} at {best.gap_um:.6g} um, drive {best.drive_v:.4g} V, smallest "
            f"margin {best.margin:.3g}.")
    lines.append(
        f"The search optimizes nothing beyond feasibility: it enumerates the declared candidates and gaps, refines the "
        f"edges of each feasible gap window to {gap_tol:g} um, and ranks the feasible designs by {rank}; a key that is "
        "not monotone in the gap is ranked at the grid's resolution. Leakage, coupling, field error and ripple are "
        "maxima over the whole voltage budget. Ignored: anything not declared as a candidate (material constants, "
        "pretilts, azimuths, stacks), the drive curve between levels (a calibrated look-up table is assumed), the "
        "temporal flicker of a PWM or bit-plane drive (only the small-angle relaxation time), fringing between pixels, "
        "and fabrication errors (tolerance_analysis). The numbers are engineering targets of the declared model, not a "
        "vendor guarantee.")
    return " ".join(lines)


@dataclass(frozen=True)
class Tolerances:
    """Declared independent fabrication errors (module docstring, *Tolerance*): ``distribution`` ``"normal"`` (each
    value a standard deviation) or ``"uniform"`` (each a half width) of the gap (um), the pretilt (deg), the alignment
    azimuth (deg), the extraordinary index's Cauchy ``a`` (a birefringence offset, the same at every wavelength) and
    the operating temperature (K, needs a ``Thermal`` model). Zero (default) holds a parameter at its nominal value."""

    gap_um: float = 0.0
    pretilt_deg: float = 0.0
    alignment_azimuth_deg: float = 0.0
    ne_a: float = 0.0
    temperature_c: float = 0.0
    distribution: Distribution = "normal"

    def __post_init__(self) -> None:
        for name in PARAMETERS:
            value = _finite(name, getattr(self, name))
            if value < 0:
                raise ValueError(f"the tolerance {name} is not negative")
            object.__setattr__(self, name, value)
        if self.distribution not in ("normal", "uniform"):
            raise ValueError("distribution is 'normal' or 'uniform'")

    @property
    def declared(self) -> tuple[str, ...]:
        return tuple(name for name in PARAMETERS if getattr(self, name) > 0)

    def variance(self, name: str) -> tuple[float, float]:
        """``(var(x), var(x^2))`` of the parameter's deviation ``x``."""

        s = getattr(self, name)
        if self.distribution == "normal":
            return s * s, 2 * s**4
        return s * s / 3, 4 * s**4 / 45


def _perturbed(cell: Cell, deviations: Mapping[str, float], thermal: Thermal | None, temperature_c: float) -> Cell:
    """``cell`` with the deviations applied (module docstring, *Tolerance*); ``ValueError`` where the model refuses
    it."""

    pretilt = cell.pretilt_deg + deviations.get("pretilt_deg", 0.0)
    azimuth = cell.alignment_azimuth_deg + deviations.get("alignment_azimuth_deg", 0.0)
    # the opposite tilt direction is the same director with the azimuth turned by 180 deg (n and -n are one director)
    if cell.mode == "ECB" and pretilt < 0:
        pretilt, azimuth = -pretilt, azimuth + 180.0
    elif cell.mode == "VA" and pretilt > 90:
        pretilt, azimuth = 180.0 - pretilt, azimuth + 180.0
    material = cell.material
    if deviations.get("ne_a", 0.0):
        n_e = material.n_e
        material = dataclasses.replace(material, n_e=Cauchy(n_e.a + deviations["ne_a"], n_e.b_um2, n_e.c_um4))
    out = dataclasses.replace(cell, material=material, gap_um=cell.gap_um + deviations.get("gap_um", 0.0),
                              pretilt_deg=pretilt, alignment_azimuth_deg=azimuth)
    if thermal is not None:
        out = at_temperature(out, thermal, temperature_c + deviations.get("temperature_c", 0.0))
    return out


@dataclass(frozen=True)
class ToleranceAnalysis:
    """The result of :func:`tolerance_analysis` (module docstring, *Tolerance*).

    * ``nominal``: the nominal cell's :class:`CellPerformance` (at the operating temperature; its ``phase_error_rad``
      is 0).
    * ``parameters``: the declared parameters (nonzero tolerance), ``steps`` their central-difference steps;
      ``metrics``: the metric names (:meth:`CellPerformance.metrics`, with ``phase_error_rad`` per wavelength),
      ``nominal_values`` theirs.
    * ``slopes`` / ``curvatures``: ``(metrics, parameters)``, per unit of each parameter (and per unit squared);
      ``linear_std``: ``sqrt(sum (slope sigma)^2)``; ``predicted_std``: with the curvature term (no cross terms);
      ``contributions``: each parameter's share of ``predicted_std ** 2``.
    * Monte Carlo: ``deviations`` ``(samples, parameters)``, ``values`` ``(samples, metrics)`` (``nan`` for an invalid
      sample, and for a stroke voltage a sample does not reach), ``invalid``, ``passed`` (every target met) and
      ``target_passed`` (per target), ``seed``.
    * ``statement``: what was varied, the yield and its error, the dominant parameters; ``evidence``: the settings,
      seed, sample count and pass fractions."""

    nominal: CellPerformance
    tolerances: Tolerances
    parameters: tuple[str, ...]
    steps: dict
    metrics: tuple[str, ...]
    nominal_values: np.ndarray
    slopes: np.ndarray
    curvatures: np.ndarray
    linear_std: np.ndarray
    predicted_std: np.ndarray
    contributions: np.ndarray
    seed: int
    deviations: np.ndarray
    values: np.ndarray
    invalid: np.ndarray
    passed: np.ndarray
    target_passed: dict
    statement: str
    evidence: dict

    @property
    def samples(self) -> int:
        return int(self.passed.size)

    @property
    def yield_fraction(self) -> float:
        """The share of samples that meet every target (invalid samples fail)."""

        return float(np.mean(self.passed)) if self.passed.size else float("nan")

    @property
    def standard_error(self) -> float:
        """The binomial standard error of :attr:`yield_fraction`, ``sqrt(p (1 - p) / n)``."""

        p, n = self.yield_fraction, self.samples
        return math.sqrt(p * (1 - p) / n) if n else float("nan")

    def wilson_interval(self, z: float = 1.96) -> tuple[float, float]:
        """The Wilson score interval of the yield (``z = 1.96``: 95 %), which stays inside ``[0, 1]`` and is not empty
        at a yield of 0 or 1."""

        n, p = self.samples, self.yield_fraction
        if n == 0:
            return float("nan"), float("nan")
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return max(0.0, centre - half), min(1.0, centre + half)

    def yield_at(self, n: int) -> float:
        """The yield over the first ``n`` samples (the samples of a run of ``n`` with the same seed)."""

        if not 1 <= n <= self.samples:
            raise ValueError(f"n lies in 1 .. {self.samples}")
        return float(np.mean(self.passed[:n]))

    def target_yield(self, name: str) -> float:
        return float(np.mean(self.target_passed[name]))

    def _index(self, metric: str, parameter: str | None = None):
        if metric not in self.metrics:
            raise ValueError(f"metric is one of {self.metrics}")
        if parameter is None:
            return self.metrics.index(metric)
        if parameter not in self.parameters:
            raise ValueError(f"parameter is one of the declared {self.parameters}")
        return self.metrics.index(metric), self.parameters.index(parameter)

    def sensitivity(self, metric: str, parameter: str) -> float:
        """The slope of ``metric`` per unit of ``parameter`` (central difference)."""

        return float(self.slopes[self._index(metric, parameter)])

    def dominant(self, metric: str) -> tuple[str, float]:
        """The parameter with the largest share of ``metric``'s predicted variance, and that share (``nan`` where the
        metric does not vary)."""

        shares = self.contributions[self._index(metric)]
        if not np.any(np.isfinite(shares)):
            return self.parameters[0], float("nan")
        k = int(np.nanargmax(shares))
        return self.parameters[k], float(shares[k])

    @property
    def sampled_std(self) -> np.ndarray:
        """The standard deviation of each metric over the valid samples (``nan`` values left out)."""

        valid = self.values[~self.invalid]
        with np.errstate(invalid="ignore"):
            counts = np.sum(np.isfinite(valid), axis=0)
            return np.array([float(np.nanstd(valid[:, m], ddof=1)) if counts[m] > 1 else float("nan")
                             for m in range(valid.shape[1])])


@_one_warning_per_call
def tolerance_analysis(
    cell: Cell,
    targets: Targets,
    tolerances: Tolerances,
    *,
    samples: int = 200,
    seed: int = 0,
    thermal: Thermal | None = None,
    temperature_c: float | None = None,
    steps: Mapping[str, float] | None = None,
    incident: Incident | None = None,
    method: Method = "jones",
    voltage_steps: int = DEFAULT_VOLTAGE_STEPS,
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> ToleranceAnalysis:
    """The sensitivity of ``cell``'s metrics to the declared ``tolerances`` and its Monte Carlo yield against
    ``targets`` (module docstring, *Tolerance*). ``cell`` holds at ``thermal.reference_c`` when ``thermal`` is given and
    is operated at ``temperature_c`` (default: that reference); without ``thermal`` the temperature tolerance must be 0.
    ``samples`` cells are drawn with ``numpy.random.default_rng(seed)`` (``samples=0``: sensitivities only). ``steps``
    overrides ``DEFAULT_STEPS``. ``incident`` (default: the nominal cell's modulated axis at normal incidence) is held
    for every sample. ``method``, ``voltage_steps``, ``n_z``, ``tol``: as :func:`evaluate_cell`."""

    if not isinstance(tolerances, Tolerances):
        raise ValueError("tolerances is a Tolerances")
    if int(samples) != samples or samples < 0:
        raise ValueError("samples is a non-negative integer")
    samples, seed = int(samples), int(seed)
    parameters = tolerances.declared
    if not parameters:
        raise ValueError("declare at least one nonzero tolerance")
    if thermal is None:
        if tolerances.temperature_c > 0:
            raise ValueError("a temperature tolerance needs a Thermal model (thermal=)")
        if temperature_c is not None:
            raise ValueError("temperature_c needs a Thermal model (thermal=)")
        t_op = 0.0
    else:
        t_op = thermal.reference_c if temperature_c is None else _finite("temperature_c", temperature_c)
    chosen = {**DEFAULT_STEPS, **(steps or {})}
    for name in parameters:
        if not _finite(f"steps[{name}]", chosen[name]) > 0:
            raise ValueError(f"steps[{name}] is positive")
    settings = _Settings.of(incident, method, voltage_steps, n_z, tol)
    nominal_cell = _perturbed(cell, {}, thermal, t_op)
    fixed = settings.incident_for(nominal_cell)
    nominal = _evaluate(nominal_cell, targets, settings, incident=fixed)

    def run(deviations: Mapping[str, float]) -> CellPerformance:
        return _evaluate(_perturbed(cell, deviations, thermal, t_op), targets, settings, incident=fixed,
                         reference=nominal)

    reference = run({})  # the nominal cell with its phase error (zero) in its metrics
    names = tuple(reference.metrics())
    m0 = np.array([reference.metrics()[n] for n in names])
    # the phase error is a largest modulus, 0 at the nominal cell and not differentiable there: its "slope" is its rate
    kinked = np.array([n.startswith("phase_error_rad@") for n in names])
    slopes = np.zeros((len(names), len(parameters)))
    curvatures = np.zeros_like(slopes)
    for k, name in enumerate(parameters):
        h = chosen[name]
        up, down = (np.array([m[n] for n in names]) for m in (run({name: s * h}).metrics() for s in (1.0, -1.0)))
        slopes[:, k] = np.where(kinked, (up + down) / (2 * h), (up - down) / (2 * h))
        curvatures[:, k] = np.where(kinked, 0.0, (up - 2 * m0 + down) / (h * h))
    var1 = np.array([tolerances.variance(n)[0] for n in parameters])
    var2 = np.array([tolerances.variance(n)[1] for n in parameters])
    linear = slopes**2 * var1
    parts = linear + curvatures**2 * var2 / 4
    total = parts.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        contributions = np.where(total[:, None] > 0, parts / np.where(total > 0, total, 1.0)[:, None], np.nan)

    rng = np.random.default_rng(seed)
    if tolerances.distribution == "normal":
        draws = rng.standard_normal((samples, len(PARAMETERS)))
    else:
        draws = 2.0 * rng.random((samples, len(PARAMETERS))) - 1.0
    columns = [PARAMETERS.index(n) for n in parameters]
    deviations = draws[:, columns] * np.array([getattr(tolerances, n) for n in parameters])
    target_names = tuple(reference.margins)
    values = np.full((samples, len(names)), np.nan)
    invalid = np.zeros(samples, dtype=bool)
    target_passed = {t: np.zeros(samples, dtype=bool) for t in target_names}
    refusals: list[str] = []
    for i in range(samples):
        try:
            sample = _perturbed(cell, dict(zip(parameters, deviations[i])), thermal, t_op)
            for w in targets.wavelengths_nm:
                sample.material.indices(w)
            perf = _evaluate(sample, targets, settings, incident=fixed, reference=nominal)
        except ValueError as error:  # the model refuses the sample's cell or its evaluation: invalid, and failing
            invalid[i] = True
            if len(refusals) < 3:
                refusals.append(str(error))
            continue
        metrics = perf.metrics()
        values[i] = [metrics[n] for n in names]
        for t in target_names:
            target_passed[t][i] = perf.margins[t] >= 0
    passed = np.all(np.array([target_passed[t] for t in target_names]), axis=0) if samples else np.zeros(0, bool)
    result = ToleranceAnalysis(
        nominal=reference, tolerances=tolerances, parameters=parameters,
        steps={n: float(chosen[n]) for n in parameters}, metrics=names, nominal_values=m0, slopes=slopes,
        curvatures=curvatures, linear_std=np.sqrt(linear.sum(axis=1)), predicted_std=np.sqrt(total),
        contributions=contributions, seed=seed, deviations=deviations, values=values, invalid=invalid, passed=passed,
        target_passed=target_passed, statement="", evidence={},
    )
    evidence = {
        "kind": "CELL_TOLERANCE", "source": f"os-optics-lc {__version__}", "samples": samples, "seed": seed,
        "distribution": tolerances.distribution,
        "tolerances": {n: getattr(tolerances, n) for n in parameters}, "steps": result.steps,
        "settings": settings.note(), "operating_temperature_c": t_op if thermal is not None else None,
        "invalid": int(np.sum(invalid)),
        "yield": result.yield_fraction if samples else None,
        "standard_error": result.standard_error if samples else None,
        "wilson_95": list(result.wilson_interval()) if samples else None,
        "target_yield": {t: result.target_yield(t) for t in target_names} if samples else {},
    }
    statement = _tolerance_statement(result, targets, refusals)
    return dataclasses.replace(result, statement=statement, evidence=evidence)


def _tolerance_statement(result: ToleranceAnalysis, targets: Targets, refusals: Sequence[str]) -> str:
    tol = result.tolerances
    kind = "standard deviation" if tol.distribution == "normal" else "half width"
    declared = ", ".join(f"{n} {getattr(tol, n):g} {UNITS[n]}" for n in result.parameters)
    lines = [f"Fabrication tolerances ({tol.distribution}, each a {kind}, independent): {declared}; targets: "
             f"{_targets_text(targets)}."]
    for w in targets.wavelengths_nm:
        metric = f"stroke_rad@{_nm(w)}"
        name, share = result.dominant(metric)
        slope = result.sensitivity(metric, name)
        lines.append(f"The stroke at {w:g} nm ({result.nominal_values[result.metrics.index(metric)]:.4g} rad, "
                     f"predicted spread {result.predicted_std[result.metrics.index(metric)]:.3g} rad) is dominated by "
                     f"{name} ({slope:.4g} rad per {UNITS[name]}, {share:.1%} of the variance).")
    if result.samples:
        lo, hi = result.wilson_interval()
        lines.append(f"Monte Carlo: {result.samples} samples (seed {result.seed}): yield {result.yield_fraction:.4g} "
                     f"+- {result.standard_error:.2g} (binomial standard error; Wilson 95 % interval {lo:.3g} to "
                     f"{hi:.3g}).")
        lines.append("Per target: " + ", ".join(f"{t} {result.target_yield(t):.3g}" for t in result.target_passed)
                     + ".")
        count = int(np.sum(result.invalid))
        if count:
            lines.append(f"{count} sample(s) are cells the model refuses, counted as failing (for example: "
                         f"{refusals[0]}).")
    lines.append("Sensitivities are central differences (steps " + ", ".join(
        f"{n} {result.steps[n]:g}" for n in result.parameters) + "); the predicted spread keeps each parameter's "
        "curvature but no cross terms. The parameters vary independently (no correlations are modelled). The numbers "
        "are engineering targets of the declared model, not a vendor guarantee.")
    return " ".join(lines)
