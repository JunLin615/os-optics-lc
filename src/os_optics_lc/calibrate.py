"""Calibrate a cell from measured level curves, and carry the fit's uncertainty to the tables (issue #15).

:func:`fit_cell` fits declared cell, material and drive parameters so that the computed phase of measured drive levels
matches measured phase curves (:class:`PhaseCurve`) at one or more wavelengths, and at one or more temperatures under a
declared :class:`~os_optics_lc.Thermal` model. :func:`table_uncertainty` then propagates the fit's covariance to the
per-level phase and amplitude of a :func:`~os_optics_lc.lookup_table` at any wavelength, temperature and level set;
:func:`os_optics_lc.engine.to_calibrated_phase_response` writes that table for the engine and states its uncertainty
in the table's ``source``.

Measurements. A :class:`PhaseCurve` holds measured phases at drive levels of the declared :class:`DriveMap` (a curve
against voltage is a curve against the levels of ``DriveMap.table(voltages)``), each with its one-sigma uncertainty
(independent, Gaussian), in the library's conventions (``exp(-i omega t)``: a longer optical path is a positive phase,
so an ECB cell's phase falls with voltage and a VA cell's rises). Its ``reference`` says what was measured:

* ``"RELATIVE"`` (default): the modulated-axis phase up to one unknown constant per curve (an interferometer against a
  reference arm, a fringe shift, phases relative to one level). The constant is fitted with the curve (profiled out
  of the least squares exactly: each curve's residuals have their weighted mean removed), so a curve needs two levels
  at least and costs one degree of freedom.
* ``"ORTHOGONAL"``: the modulated-axis phase relative to the orthogonal axis (the round-trip retardance a polarimeter
  between crossed polarizers measures; the phase of the engine's ``reference="ORTHOGONAL"`` tables), absolute.

``wrapped=True`` declares phases known modulo ``2 pi`` (each in any interval). The residual of such a point is then the
wrapped difference ``(model - data)`` in ``(-pi, pi]`` (about the curve's circular mean for a ``"RELATIVE"`` curve), so
the data need not be unwrapped. Whole turns are not measured: the fit takes them from the model, and they rest on the
model and on the sampling. The fit states, per curve, the levels between which the fitted model moves by more than
``pi`` (there the data cannot tell the branch), and returns each wrapped curve put on the fitted model's branch
(``unwrapped_rad``). The least squares of wrapped residuals has a minimum per whole-turn assignment: start within half a
turn of the stroke, or check the chi-square statement. An unwrapped curve (``wrapped=False``) is fitted as given, so a
whole-turn error in its unwrapping shows as a misfit.

Parameters (``CALIBRATION_SCALES``, the unit step of each in the identifiability statement). The cell's values are the
starting point and every parameter not in ``fit`` stays as declared.

* ``gap_um`` and ``ne_a``, ``ne_b_um2``, ``ne_c_um4`` (the Cauchy coefficients of ``n_e``) as in
  :func:`~os_optics_lc.fit_stroke`;
* ``pretilt_deg``, ``k11_pn``, ``k33_pn``, ``eps_par``, ``eps_perp``: the parameters of the voltage curve;
* ``drive_scale`` and ``drive_offset_v``: the voltage across the liquid crystal is ``drive_scale * V + drive_offset_v``
  for the declared level voltage ``V`` (a voltage drop across the alignment layers, an electronics offset).

What the data constrain. The fit reports the singular values of the Jacobian of the weighted residuals with columns in
scale steps, and names each right singular vector (a parameter combination) with its one-sigma uncertainty in scale
steps: constrained where that is at most one step (as :func:`~os_optics_lc.fit_stroke`), unconstrained otherwise
(along such a combination the fitted values are one point of a valley of nearly equal fits, not a measurement). Exact
degeneracies of the model show up there, so a fit may name more parameters than the data can carry:

* the reduced director profile does not depend on the gap, so the gap enters the phase only through ``d * delta_n``
  (as for strokes): the gap and ``n_e`` separate only through second-order effects;
* at one temperature the director depends on the elastic constants, the permittivities and the drive only through
  ``K33 / K11``, ``eps_par / eps_perp`` and ``(drive_scale * V + drive_offset_v)^2 * eps_perp / K11`` for every level
  voltage ``V`` (the Frank-Oseen energy over ``K11``; ``drive_scale^2 * eps_perp / K11`` without a fitted offset,
  ``eps_perp / K11`` without either; the fit statement names the form for the fitted parameters):
  scaling ``K11``, ``K33``, ``eps_par`` and ``eps_perp`` together, or the permittivities by ``1 / s^2`` and the drive
  scale and offset by ``s``, changes no phase. This stays exact across temperatures when the thermal model shifts the
  permittivities in proportion to their values (no ``deps_par_dt`` / ``deps_perp_dt``; the elastic constants'
  slopes are relative). A :class:`~os_optics_lc.Thermal` with permittivity slopes shifts them by fixed amounts
  (``eps + deps_dt * dT``), so curves at several temperatures then depend on the absolute permittivities: the data can
  fix these combinations too, but only through the declared slopes, whose uncertainty is not propagated. The fit finds
  such combinations (``thermal_slope_combinations``) and says that the absolute scale of the elastic constants and
  permittivities then rests on the declared slopes;
* the phases depend on the Cauchy coefficients of ``n_e`` only through ``n_e`` at the curves' wavelengths (a
  temperature shifts ``n_e`` by an amount they do not change): with more fitted Cauchy terms than measured wavelengths
  (``ne_a`` and ``ne_b_um2`` from curves at one wavelength, say), the combinations that hold ``n_e`` there are an exact
  degeneracy of the dispersion, which a table at another wavelength does not share;
* ``n_o`` is never fitted: the phases depend on it mostly through the birefringence ``n_e - n_o``, so it is nearly
  degenerate with ``ne_a`` (declare it from a separate measurement). Nothing constrains the cell beyond the measured
  levels, wavelengths and temperatures but the model's form (the Cauchy dispersion, the declared thermal model).

In the finite-difference Jacobian the singular values of exact degeneracies are not 0 but at the finite-difference
or solver level (sigma of about ``1e4`` to ``1e7`` scale steps), and larger where the model is not smooth; their
singular vectors can mix with each other (the director's and the dispersion's, say) and with constrained
combinations, and at a very small declared sigma such a singular value can even exceed one. The fit therefore projects
the model's analytic exact null space (each kind: the director's at the curves' temperatures, the dispersion's at
their wavelengths) out of the Jacobian before it splits the parameter space: the SVD is taken on the null space's
orthogonal complement, and the exact degeneracies are unconstrained with singular value 0 (sigma ``inf``). The span of
the unconstrained directions is then classified as a whole: the principal angles between it and each kind of exact
null space give the exact degeneracies within it, named in the null space's own basis (no information); the rest of
the span holds the weakly constrained combinations, rediagonalized on the Gauss-Newton matrix restricted to it.

A fit that ends on or within one sigma of a limit of the model (a parameter's bound in the solver, such as a pretilt
of 0, or the drive's 0 V for a fitted scale or offset) is stated: the uncertainties there are cut off, not symmetric.

Statistics. The fit minimises ``chi2 = sum ((model - data - offset) / sigma)^2`` (the trust-region least squares and the
limit handling of :func:`~os_optics_lc.fit_stroke`: a trial step the library refuses, ``n_e <= n_o`` at a measured
wavelength and temperature or a cell it does not admit, is rejected, and a fit that ends on ``n_e = n_o`` is continued
on the limit). The covariance of the fitted parameters is the inverse of the Gauss-Newton matrix ``J^T J`` restricted to
the constrained combinations, at the declared sigma (not scaled by the misfit). The fit states ``chi2``, the degrees of
freedom (data less fitted offsets less constrained combinations; a weakly constrained fitted combination, one of the
unconstrained ones with a finite sigma, is fitted too and can take up to one more, which the statement says) and the
chi-square probability of a misfit at least as large; below ``CONSISTENCY_P`` the data are not consistent with the model
at the declared sigma (``consistent=False``), and :func:`table_uncertainty` refuses the fit unless asked to scale the
covariance by ``chi2 / dof`` (``inconsistent="scale"``).

Propagation (:func:`table_uncertainty`). The table is evaluated at the fit and at plus and minus one sigma along each
constrained combination (sigma points on the principal axes of the covariance): half their difference is that
combination's one-sigma change of every table entry, and the table covariance is the sum of their outer products (the
linear propagation ``J_T C J_T^T`` with central differences at the one-sigma scale). Half their sum less the fit's value
is the second-order term along it, stated as a check of the linearisation (``second_order_rad``; the linear sigma holds
where it is small against the sigma; ``nan``, and stated as not checked, where every constrained combination reaches a
limit of the model on one side). The propagated quantities are exactly the engine table's columns: the retardance
(``reference="ORTHOGONAL"``), the retardance relative to level 0 (``"LEVEL_0"``) and the amplitude. Along each
unconstrained combination (in the basis of the unconstrained span of *What the data constrain*) the table is evaluated
one scale step either way: a table that does not move (a degeneracy the table shares, as at a measured wavelength) is
unaffected, one that moves is not bounded by the data along it (``bounded=False``; the stated sigma leaves that
combination out), and the statement says by how much it moves per scale step and, for a weak combination with a finite
sigma, about how much at that sigma (a linear extrapolation; the engine table's ``source`` carries that figure too).
An exact degeneracy of the model at the curves' conditions carries no information at all (projected out of the
Jacobian: sigma ``inf``, never extrapolated), and its valley can be curved (``eps / s^2`` against
``s``, say), so a step along the straight combination would leave it at second order and a linear probe would take that
curvature for a change of the table. Such a combination is probed along its exact valley instead (the step moved back,
by Newton iterations, onto the parameters where every invariant the curves depend on keeps its value: the director's
at the curves' temperatures, ``n_e`` at their wavelengths): a table at those conditions does not depend on it
(unchanged to rounding: the statement says it shares that exact degeneracy, ``bounded`` holds), while a table at
another wavelength (the dispersion's), or at another temperature under permittivity slopes or under another thermal
model (the director's), can, and then the statement gives the real change along the valley per scale step and
``bounded`` is false. A combination along which no step either way is admitted (or converges onto the valley) could
not be followed: the statement says so and ``bounded`` is false, with no figure for the change.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from scipy.stats import chi2 as _chi2

from .cell import Cauchy, Cell, DriveMap, _one_warning_per_call
from .device import LookupTable, _solve_voltages, lookup_table
from .director import DEFAULT_N_Z, DEFAULT_TOL
from .fit import _BIREFRINGENCE, PARAMETER_SCALES, _cauchy_slopes, _combination, _Solver
from .optics import Incident, Method, reflect
from .thermal import Thermal, at_temperature

CurveReference = Literal["RELATIVE", "ORTHOGONAL"]

#: Fittable parameters of :func:`fit_cell` and the scale a unit step of each means (identifiability and solver).
CALIBRATION_SCALES = {
    **PARAMETER_SCALES,
    "pretilt_deg": 1.0,
    "k11_pn": 1.0,
    "k33_pn": 1.0,
    "eps_par": 0.5,
    "eps_perp": 0.5,
    "drive_scale": 0.01,
    "drive_offset_v": 0.05,
}
#: Below this chi-square probability the data are not consistent with the model at the declared sigma.
CONSISTENCY_P = 1e-3
#: A table that moves by at most this (rad, or amplitude) per scale step along an unconstrained combination shares that
#: degeneracy: the combination does not bound it, and needs not.
DEGENERATE_TABLE_CHANGE = 1e-6
#: Halvings of a sigma point's step tried before a side of a combination is taken as out of the model's reach.
SIGMA_POINT_HALVINGS = 10

_LABELS = {
    "gap_um": "the cell gap", "ne_a": "n_e Cauchy a", "ne_b_um2": "n_e Cauchy b", "ne_c_um4": "n_e Cauchy c",
    "pretilt_deg": "the pretilt", "k11_pn": "K11", "k33_pn": "K33", "eps_par": "eps_par", "eps_perp": "eps_perp",
    "drive_scale": "the drive scale", "drive_offset_v": "the drive offset",
}


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _wrap(x: np.ndarray) -> np.ndarray:
    """``x`` wrapped into ``(-pi, pi]``."""

    return np.pi - np.mod(np.pi - np.asarray(x, dtype=float), 2 * np.pi)


@dataclass(frozen=True)
class PhaseCurve:
    """Measured phases of drive ``levels`` (of the :class:`DriveMap` given to :func:`fit_cell`) at ``wavelength_nm``.

    * ``phase_rad``: one measured phase per level (rad, library conventions: module docstring, *Measurements*);
    * ``sigma_rad``: the one-sigma uncertainty of each phase, one value for all or one per level (independent);
    * ``reference``: ``"RELATIVE"`` (up to a fitted constant) or ``"ORTHOGONAL"`` (relative to the orthogonal axis);
    * ``wrapped``: the phases are known modulo ``2 pi``;
    * ``temperature_c``: the cell's temperature (deg C) under the ``thermal`` model given to :func:`fit_cell`;
      ``None``: the declared cell's own temperature (``thermal.reference_c`` when a model is given).

    A level may repeat (repeated measurements)."""

    wavelength_nm: float
    levels: tuple[int, ...]
    phase_rad: tuple[float, ...]
    sigma_rad: float | tuple[float, ...]
    reference: CurveReference = "RELATIVE"
    wrapped: bool = False
    temperature_c: float | None = None

    def __post_init__(self) -> None:
        if _finite("wavelength_nm", self.wavelength_nm) <= 0:
            raise ValueError("a curve's wavelength_nm must be positive")
        object.__setattr__(self, "wavelength_nm", float(self.wavelength_nm))
        levels = tuple(self.levels)
        if any(int(v) != v or v < 0 for v in levels):
            raise ValueError("a curve's levels are drive levels (integers >= 0)")
        object.__setattr__(self, "levels", tuple(int(v) for v in levels))
        phases = tuple(_finite("phase_rad", v) for v in self.phase_rad)
        if len(phases) != len(levels) or not phases:
            raise ValueError("a curve has one measured phase per level, and at least one")
        object.__setattr__(self, "phase_rad", phases)
        sigma = self.sigma_rad
        sigmas = (tuple(_finite("sigma_rad", v) for v in sigma) if np.ndim(sigma)
                  else (_finite("sigma_rad", sigma),) * len(levels))
        if len(sigmas) != len(levels) or any(v <= 0 for v in sigmas):
            raise ValueError("a curve's sigma_rad is positive: one value, or one per level")
        object.__setattr__(self, "sigma_rad", sigmas)
        if self.reference not in ("RELATIVE", "ORTHOGONAL"):
            raise ValueError("a curve's reference is 'RELATIVE' or 'ORTHOGONAL'")
        if self.reference == "RELATIVE" and len(levels) < 2:
            raise ValueError("a RELATIVE curve (phases up to a constant) needs two levels at least")
        object.__setattr__(self, "wrapped", bool(self.wrapped))
        if self.temperature_c is not None:
            object.__setattr__(self, "temperature_c", _finite("temperature_c", self.temperature_c))

    @property
    def sigmas(self) -> np.ndarray:
        return np.array(self.sigma_rad)


@dataclass(frozen=True)
class CellCalibration:
    """Result of :func:`fit_cell`.

    * ``names``: the fitted parameters, in order; ``parameters`` / ``initial``: fitted and starting values;
    * ``cell`` (at the declared cell's own temperature) and ``drive`` (the declared drive map with the fitted drive scale
      and offset applied; the declared one when neither is fitted): the calibrated device;
    * ``covariance``: the fitted parameters' covariance (``names`` order, parameter units), over the constrained
      combinations; ``sigma``: each parameter's one-sigma uncertainty (``inf`` where it takes part in an unconstrained
      combination);
    * ``singular_values``, ``uncertainties`` (one sigma of each combination, in scale steps; ``inf`` for one the data do
      not reach), ``directions`` (the combinations, rows of unit vectors in scale steps), ``constrained`` /
      ``unconstrained`` (their readable forms; the statement gives the unconstrained span in the basis of the model's
      exact degeneracies and the rest, module docstring, *What the data constrain*);
    * per curve: ``model_rad`` (the fitted model at the curve's levels), ``offsets_rad`` (the fitted constant of a
      ``"RELATIVE"`` curve, ``0`` otherwise; wrapped curves modulo ``2 pi``), ``residuals_rad`` (model less data less
      offset, wrapped for a wrapped curve), ``normalized_residuals`` (over sigma), ``unwrapped_rad`` (each measured
      phase moved by the whole turns that put it on the model's branch; the data for an unwrapped curve) and
      ``unresolved_branch`` (for a wrapped curve, the pairs of levels neighbouring in voltage between which the model
      moves by more than ``pi``, where its data cannot tell the branch; an unwrapped curve's branch is the data's);
    * ``chi2``, ``degrees_of_freedom``, ``p_value`` (``nan`` without degrees of freedom) and ``consistent``;
    * ``rejected``: trial steps the solver rejected, by reason; ``success``, ``evaluations``, ``statement``;
    * ``thermal_slope_combinations``: constrained parameter combinations that are exact degeneracies of the director
      at one temperature, which the data fix only through the declared thermal model's additive permittivity slopes
      (curves at several temperatures with ``deps_par_dt`` or ``deps_perp_dt`` nonzero; module docstring, *What the
      data constrain*): their sigma takes the slopes as exact. Empty otherwise.

    ``thermal``, ``method``, ``n_z`` and ``tol`` are those of the fit, and :func:`table_uncertainty` uses them."""

    names: tuple[str, ...]
    parameters: dict
    initial: dict
    cell: Cell
    drive: DriveMap
    declared_drive: DriveMap
    curves: tuple[PhaseCurve, ...]
    covariance: np.ndarray
    sigma: dict
    singular_values: np.ndarray
    uncertainties: np.ndarray
    directions: np.ndarray
    constrained: tuple[str, ...]
    unconstrained: tuple[str, ...]
    model_rad: tuple[np.ndarray, ...]
    offsets_rad: tuple[float, ...]
    residuals_rad: tuple[np.ndarray, ...]
    normalized_residuals: tuple[np.ndarray, ...]
    unwrapped_rad: tuple[np.ndarray, ...]
    unresolved_branch: tuple[tuple[tuple[int, int], ...], ...]
    chi2: float
    degrees_of_freedom: int
    p_value: float
    consistent: bool
    rejected: dict
    success: bool
    evaluations: int
    statement: str
    thermal: Thermal | None = None
    method: Method = "jones"
    n_z: int = DEFAULT_N_Z
    tol: float = DEFAULT_TOL
    thermal_slope_combinations: tuple[str, ...] = ()
    _model: object = field(default=None, repr=False, compare=False)

    @property
    def data_count(self) -> int:
        return sum(len(c.levels) for c in self.curves)

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.degrees_of_freedom if self.degrees_of_freedom > 0 else math.nan

    def calibrated_drive(self, drive: DriveMap) -> DriveMap:
        """``drive`` (declared level voltages) with the fitted drive scale and offset applied."""

        return self._model.drive_of(self._model.values(self._x()), drive)

    def _x(self) -> np.ndarray:
        return np.array([self.parameters[n] for n in self.names])


class _Model:
    """The calibration's forward model: parameters -> cell, drive, the curves' modelled quantities and residuals."""

    def __init__(self, cell: Cell, drive: DriveMap, curves: Sequence[PhaseCurve], names: Sequence[str],
                 thermal: Thermal | None, method: Method, n_z: int, tol: float) -> None:
        self.cell, self.drive, self.curves, self.names = cell, drive, tuple(curves), tuple(names)
        self.thermal, self.method, self.n_z, self.tol = thermal, method, n_z, tol
        self._directors: dict = {}
        a = math.radians(cell.alignment_azimuth_deg)
        self.incident = Incident((math.cos(a), math.sin(a)))  # lookup_table's default incidence
        # the distinct (wavelength, temperature) pairs the birefringence must stay positive at
        self.limits = tuple(dict.fromkeys((c.wavelength_nm, c.temperature_c) for c in self.curves))

    def values(self, x: np.ndarray) -> dict:
        return dict(zip(self.names, (float(v) for v in x)))

    def cell_of(self, values: dict) -> Cell:
        cell, m = self.cell, self.cell.material
        n_e = Cauchy(values.get("ne_a", m.n_e.a), values.get("ne_b_um2", m.n_e.b_um2),
                     values.get("ne_c_um4", m.n_e.c_um4))
        material = dataclasses.replace(m, n_e=n_e, k11_pn=values.get("k11_pn", m.k11_pn),
                                       k33_pn=values.get("k33_pn", m.k33_pn), eps_par=values.get("eps_par", m.eps_par),
                                       eps_perp=values.get("eps_perp", m.eps_perp))
        return dataclasses.replace(cell, material=material, gap_um=values.get("gap_um", cell.gap_um),
                                   pretilt_deg=values.get("pretilt_deg", cell.pretilt_deg))

    def drive_of(self, values: dict, drive: DriveMap | None = None) -> DriveMap:
        drive = self.drive if drive is None else drive
        if "drive_scale" not in values and "drive_offset_v" not in values:
            return drive
        scale, offset = values.get("drive_scale", 1.0), values.get("drive_offset_v", 0.0)
        return DriveMap(tuple(scale * v + offset for v in drive.voltages_v), drive.kind)

    def at(self, cell: Cell, temperature_c: float | None) -> Cell:
        if temperature_c is None:
            return cell
        return at_temperature(cell, self.thermal, temperature_c)

    def check(self, x: np.ndarray) -> str | None:
        """Why the library refuses the trial point ``x`` (``None`` where it admits it)."""

        try:
            values = self.values(x)
            cell = self.cell_of(values)
            self.drive_of(values)
            cells = {t: self.at(cell, t) for t in dict.fromkeys(t for _, t in self.limits)}
        except ValueError as exc:
            return str(exc)
        for w, t in self.limits:
            n_o, n_e = cells[t].material.n_o.index(w), cells[t].material.n_e.index(w)
            if n_o <= 0 or n_e <= 0:
                return "an index is not positive"
            if n_e <= n_o:
                return _BIREFRINGENCE
        return None

    def birefringence(self, x: np.ndarray) -> np.ndarray:
        cell = self.cell_of(self.values(x))
        out = []
        for w, t in self.limits:
            material = self.at(cell, t).material
            out.append(material.n_e.index(w) - material.n_o.index(w))
        return np.array(out)

    def _profiles(self, cell: Cell, voltages: tuple[float, ...]) -> dict:
        m = cell.material
        key = (cell.mode, cell.pretilt_deg, cell.alignment_azimuth_deg, m.k11_pn, m.k33_pn, m.eps_par, m.eps_perp,
               voltages)
        profiles = self._directors.get(key)
        if profiles is None:
            if len(self._directors) > 256:
                self._directors.clear()
            profiles = self._directors[key] = _solve_voltages(cell, voltages, self.n_z, self.tol)
        return profiles

    def quantities(self, x: np.ndarray) -> list[np.ndarray]:
        """Per curve, the modelled quantity at its levels: the modulated-axis phase (``"RELATIVE"``) or the retardance
        (``"ORTHOGONAL"``), as :func:`lookup_table` gives them for the trial cell and drive."""

        values = self.values(x)
        cell, drive = self.cell_of(values), self.drive_of(values)
        out = []
        for curve in self.curves:
            trial = self.at(cell, curve.temperature_c)
            levels = np.unique(curve.levels)
            if self.method == "jones":
                # lookup_table's rows (a Jones table keeps reflect()'s branch), with the director states shared between
                # trial points that differ only in the gap or the optical indices
                voltages = [drive.voltage(int(g)) for g in levels]
                profiles = self._profiles(trial, tuple(sorted(set(voltages))))
                rows = [reflect(trial, curve.wavelength_nm, director=profiles[v].with_gap(trial.gap_um),
                                incident=self.incident, method="jones", n_z=self.n_z, tol=self.tol) for v in voltages]
                phase = np.array([r.phase_rad for r in rows])
                retardance = phase - np.array([r.orthogonal_phase_rad for r in rows])
            else:
                table = lookup_table(trial, drive, curve.wavelength_nm, levels=levels, method=self.method,
                                     n_z=self.n_z, tol=self.tol)
                phase, retardance = table.phase_rad, table.retardance_rad
            q = phase if curve.reference == "RELATIVE" else retardance
            out.append(q[np.searchsorted(levels, curve.levels)])
        return out

    def fit_terms(self, quantities: list[np.ndarray]):
        """Per curve: the weighted residuals, the residuals (rad), the offset and the whole turns of each datum."""

        weighted, residuals, offsets, turns = [], [], [], []
        for curve, q in zip(self.curves, quantities):
            data, sigma = np.array(curve.phase_rad), curve.sigmas
            w = 1.0 / sigma**2
            raw = q - data
            c0 = 0.0
            if curve.wrapped:
                if curve.reference == "RELATIVE":
                    c0 = float(np.angle(np.sum(w * np.exp(1j * raw))))
                u = _wrap(raw - c0)
            else:
                u = raw
            mean = float(np.sum(w * u) / np.sum(w)) if curve.reference == "RELATIVE" else 0.0
            r = u - mean
            weighted.append(r / sigma)
            residuals.append(r)
            offsets.append(c0 + mean)
            turns.append(np.round((raw - c0 - u) / (2 * math.pi)))
        return weighted, residuals, offsets, turns

    def residuals(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate(self.fit_terms(self.quantities(x))[0])


def _bounds(cell: Cell, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    lower = {"gap_um": 1e-3, "k11_pn": 1e-3, "k33_pn": 1e-3, "eps_par": 1e-3, "eps_perp": 1e-3, "drive_scale": 1e-6}
    upper: dict = {}
    if cell.mode == "ECB":
        lower["pretilt_deg"], upper["pretilt_deg"] = 0.0, math.nextafter(45.0, 0.0)
    else:
        lower["pretilt_deg"], upper["pretilt_deg"] = math.nextafter(45.0, 90.0), 90.0
    return (np.array([lower.get(n, -np.inf) for n in names]), np.array([upper.get(n, np.inf) for n in names]))


#: The parameters the director depends on only through the combinations of :func:`_degenerate_directions`.
_DIRECTOR = ("k11_pn", "k33_pn", "eps_par", "eps_perp", "drive_scale", "drive_offset_v")
#: A singular value of the combinations' Jacobian below this fraction of the largest is an exact degeneracy.
_DEGENERACY_RTOL = 1e-9


def _degenerate_directions(model: _Model, x: np.ndarray, scales: np.ndarray, temperatures,
                           proportional: bool = False) -> np.ndarray:
    """Rows: an orthonormal basis (in scale steps) of the parameter directions along which nothing the director depends
    on changes to first order at ``x``: the exact degeneracies of the director at ``temperatures``.

    The director depends on the fitted parameters other than its own (passed through) and, per temperature, on
    ``K33 / K11``, ``eps_par / eps_perp``, ``s * sqrt(eps_perp / K11)`` and ``o * sqrt(eps_perp / K11)`` of the voltage
    ``s * V + o`` (the Frank-Oseen energy over ``K11``), at the temperature's elastic constants and permittivities
    (:func:`~os_optics_lc.at_temperature`: the elastic constants shift in proportion, the permittivities by fixed
    amounts). ``proportional``: the permittivities' thermal shift taken as a factor (that of the model at ``x``)
    instead, as for shifts in proportion to their values. The Jacobian is analytic."""

    values = model.values(x)
    m = model.cell_of(values).material
    s, o = values.get("drive_scale", 1.0), values.get("drive_offset_v", 0.0)
    index = {n: j for j, n in enumerate(model.names)}
    rows = []
    for n in model.names:
        if n not in _DIRECTOR:
            row = np.zeros(len(x))
            row[index[n]] = 1.0
            rows.append(row)
    thermal = model.thermal
    for t in temperatures:
        dt = 0.0 if t is None else t - thermal.reference_c
        k11 = m.k11_pn * (1 + (thermal.dk11_rel_dt * dt if dt else 0.0))
        eps_par = m.eps_par + (thermal.deps_par_dt * dt if dt else 0.0)
        eps_perp = m.eps_perp + (thermal.deps_perp_dt * dt if dt else 0.0)
        # d eps(T) / d eps: 1 for the additive shift, eps(T) / eps for a shift in proportion
        g_par, g_perp = (eps_par / m.eps_par, eps_perp / m.eps_perp) if proportional else (1.0, 1.0)
        root = math.sqrt(eps_perp / k11)
        derivatives = [  # per combination: {parameter: derivative}
            {"k33_pn": 1 / m.k33_pn, "k11_pn": -1 / m.k11_pn},
            {"eps_par": g_par / eps_par, "eps_perp": -g_perp / eps_perp},
            {"drive_scale": root, "eps_perp": 0.5 * s * root * g_perp / eps_perp, "k11_pn": -0.5 * s * root / m.k11_pn},
            {"drive_offset_v": root, "eps_perp": 0.5 * o * root * g_perp / eps_perp,
             "k11_pn": -0.5 * o * root / m.k11_pn},
        ]
        for d in derivatives:
            row = np.zeros(len(x))
            for n, v in d.items():
                if n in index:
                    row[index[n]] = v
            rows.append(row)
    jac = np.array(rows).reshape(len(rows), len(x)) * scales
    _, sing, vt = np.linalg.svd(jac, full_matrices=True)
    largest = float(sing[0]) if len(sing) and sing[0] > 0 else 1.0
    rank = int(np.count_nonzero(sing > _DEGENERACY_RTOL * largest))
    return vt[rank:]


def _thermal_degeneracy(model: _Model, x: np.ndarray, scales: np.ndarray):
    """``(exact, at_one_temperature, broken)``: the director's exact degeneracies at the curves' temperatures under the
    declared thermal model, those it has at one temperature or under permittivity shifts in proportion to the
    permittivities, and an orthonormal basis (rows, scale steps) of the directions in the second set the first lacks:
    combinations the data reach only through the declared permittivity slopes."""

    temperatures = tuple(dict.fromkeys(c.temperature_c for c in model.curves))
    exact = _degenerate_directions(model, x, scales, temperatures)
    ratio = _degenerate_directions(model, x, scales, temperatures, proportional=True)
    if len(ratio) <= len(exact):
        return exact, ratio, np.zeros((0, len(x)))
    rest = ratio - (ratio @ exact.T) @ exact if len(exact) else ratio
    _, _, vt = np.linalg.svd(rest, full_matrices=False)
    return exact, ratio, vt[: len(ratio) - len(exact)]


#: The fittable Cauchy coefficients of ``n_e``.
_CAUCHY = ("ne_a", "ne_b_um2", "ne_c_um4")


def _dispersion_directions(model: _Model, scales: np.ndarray, wavelengths) -> np.ndarray:
    """Rows: an orthonormal basis (in scale steps) of the directions of the fitted Cauchy coefficients of ``n_e`` that
    leave ``n_e`` unchanged at every one of ``wavelengths`` (every other fitted parameter held): the exact degeneracy of
    the dispersion where the curves cover fewer wavelengths than the fit has Cauchy terms. The phases depend on the
    Cauchy coefficients only through ``n_e`` at the curves' wavelengths (a temperature shifts ``n_e`` by an amount that
    does not depend on them), and ``n_e`` there is linear in them, so the basis is exact."""

    rows = [np.eye(len(model.names))[j] for j, n in enumerate(model.names) if n not in _CAUCHY]
    rows += list(_cauchy_slopes(model.names, list(wavelengths)))
    jac = np.array(rows).reshape(len(rows), len(model.names)) * scales
    _, sing, vt = np.linalg.svd(jac, full_matrices=True)
    largest = float(sing[0]) if len(sing) and sing[0] > 0 else 1.0
    rank = int(np.count_nonzero(sing > _DEGENERACY_RTOL * largest))
    return vt[rank:]


def _data_conditions(model: _Model):
    """The curves' conditions: ``((thermal, temperature_c), ...)`` and their distinct wavelengths."""

    temperatures = tuple(dict.fromkeys(c.temperature_c for c in model.curves))
    return (tuple((model.thermal, t) for t in temperatures),
            tuple(dict.fromkeys(c.wavelength_nm for c in model.curves)))


def _exact_null_space(model: _Model, x: np.ndarray, scales: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The model's exact degeneracies at the curves' conditions, by kind: ``[("director", rows), ("dispersion",
    rows)]`` (orthonormal rows in scale steps; the two sets are orthogonal, on disjoint parameters). ``"director"``:
    :func:`_degenerate_directions` at the curves' temperatures; ``"dispersion"``: :func:`_dispersion_directions` at
    the curves' wavelengths. Along either no curve's quantity changes (to rounding, along the exact valley of
    :func:`_valley_point`)."""

    conditions, wavelengths = _data_conditions(model)
    width = len(model.names)
    director = (_degenerate_directions(model, x, scales, tuple(t for _, t in conditions))
                if any(n in _DIRECTOR for n in model.names) else np.zeros((0, width)))
    dispersion = (_dispersion_directions(model, scales, wavelengths) if any(n in _CAUCHY for n in model.names)
                  else np.zeros((0, width)))
    return [("director", director), ("dispersion", dispersion)]


#: A free direction whose principal angle with an exact degeneracy has a cosine above this lies along it.
_IN_FREE_SPAN = 0.999


def _canonical(vector: np.ndarray) -> np.ndarray:
    """``vector`` with the sign that makes its largest component positive (a stable readable form)."""

    return vector if vector[int(np.argmax(np.abs(vector)))] >= 0 else -vector


def _free_basis(model: _Model, x: np.ndarray, scales: np.ndarray, directions: np.ndarray,
                singular_values: np.ndarray, uncertainties: np.ndarray, free) -> list[tuple[np.ndarray, str | None,
                                                                                            float]]:
    """A basis of the span of the unconstrained singular vectors ``directions[free]``: ``[(unit vector in scale steps,
    kind, one sigma in scale steps)]``, the genuinely weak combinations first, then the model's exact degeneracies.

    Small singular values (0 for the exact degeneracies :func:`_split` projected out, the finite-difference or solver
    level for a direction near one) are not separated by the SVD: their singular vectors are arbitrary mixtures of the
    directions they span (the director's and the dispersion's exact degeneracies, say), so no single one need lie
    along either. The span is therefore classified as a whole: the principal angles between it and each kind of exact
    null space (:func:`_exact_null_space`) give the exact degeneracies within it, in the null space's own basis (kind
    ``"director"`` or ``"dispersion"``, sigma ``inf``: the data carry no information along them), and its complement
    within the span holds the weak combinations, rediagonalized on the
    Gauss-Newton matrix restricted to it (kind ``None``; their sigma is that matrix's, ``inf`` where it vanishes). With
    no exact degeneracy in the span, the singular vectors themselves, with their sigma."""

    if not len(free):
        return []
    span = directions[list(free)]
    exact = []
    for kind, null in _exact_null_space(model, x, scales):
        if not len(null):
            continue
        u, cosines, _ = np.linalg.svd(null @ span.T, full_matrices=True)
        exact += [(_canonical(u[:, k] @ null), kind) for k, c in enumerate(cosines) if c > _IN_FREE_SPAN]
    if not exact:
        return [(directions[i], None, float(uncertainties[i])) for i in free]
    exact = exact[: len(free)]
    # the complement within the span of the exact degeneracies' projections onto it
    _, _, w = np.linalg.svd(np.array([v for v, _ in exact]) @ span.T, full_matrices=True)
    complement = w[len(exact):] @ span
    weak = []
    if len(complement):
        gauss_newton = (directions.T * singular_values**2) @ directions  # J^T J in scale steps
        curvature, axes = np.linalg.eigh(complement @ gauss_newton @ complement.T)
        for k in np.argsort(-curvature, kind="stable"):
            sigma = 1.0 / math.sqrt(curvature[k]) if curvature[k] > 0 else math.inf
            weak.append((_canonical(axes[:, k] @ complement), None, float(sigma)))
    return weak + [(v, kind, math.inf) for v, kind in exact]


def _invariants(model: _Model, x: np.ndarray, conditions, wavelengths=None) -> np.ndarray:
    """What the curves' and tables' quantities depend on through the fitted parameters, at each ``(thermal,
    temperature_c)`` of ``conditions`` (``temperature_c`` ``None``: the cell as declared) and, with ``wavelengths``,
    at those wavelengths: the fitted parameters that are neither the director's nor (with ``wavelengths``) Cauchy
    coefficients of ``n_e``; with ``wavelengths``, ``n_e`` at each of them (at the declared temperature: a temperature
    shifts it by an amount the Cauchy coefficients do not change), else the fitted Cauchy coefficients themselves; then
    per condition ``log(K33 / K11)``, ``log(eps_par / eps_perp)``, ``s * sqrt(eps_perp / K11)`` and ``o * sqrt(eps_perp
    / K11)`` at that temperature (:func:`_degenerate_directions`). Two points with the same invariants give the same
    director and the same indices there, and so the same table, at those conditions (to rounding)."""

    values = model.values(x)
    cell = model.cell_of(values)
    s, o = values.get("drive_scale", 1.0), values.get("drive_offset_v", 0.0)
    dispersion = wavelengths is not None and any(n in _CAUCHY for n in model.names)
    out = [values[n] for n in model.names if n not in _DIRECTOR and not (dispersion and n in _CAUCHY)]
    if dispersion:
        out += [cell.material.n_e.index(w) for w in wavelengths]
    for thermal, t in conditions:
        m = (cell if t is None else at_temperature(cell, thermal, t)).material
        if min(m.k11_pn, m.k33_pn, m.eps_par, m.eps_perp) <= 0:
            raise ValueError("an elastic constant or permittivity is not positive")
        root = math.sqrt(m.eps_perp / m.k11_pn)
        out += [math.log(m.k33_pn / m.k11_pn), math.log(m.eps_par / m.eps_perp), s * root, o * root]
    return np.array(out, dtype=float)


#: Newton iterations that put a step back on an exact degeneracy's (curved) valley, and the invariants' tolerance there.
_VALLEY_ITERATIONS = 30
_VALLEY_RTOL = 1e-13


def _valley_point(model: _Model, x: np.ndarray, step: np.ndarray, scales: np.ndarray, conditions,
                  wavelengths=None) -> np.ndarray | None:
    """``x + step`` moved back onto the exact valley through ``x`` along which the invariants of :func:`_invariants`
    at ``conditions`` (and ``wavelengths``) keep their values at ``x`` (the smallest correction in scale steps, by
    Newton iterations): a point of the model's exact degeneracy, not of its linearisation. ``None`` where the
    iterations leave the model or do not converge."""

    try:
        target = _invariants(model, x, conditions, wavelengths)
        y = x + step
        tolerance = _VALLEY_RTOL * (1.0 + np.abs(target))
        for _ in range(_VALLEY_ITERATIONS):
            r = _invariants(model, y, conditions, wavelengths) - target
            if np.all(np.abs(r) <= tolerance):
                return y
            h = 1e-6
            jac = np.empty((len(r), len(y)))
            for j in range(len(y)):
                e = np.zeros(len(y))
                e[j] = h * scales[j]
                jac[:, j] = (_invariants(model, y + e, conditions, wavelengths)
                             - _invariants(model, y - e, conditions, wavelengths)) / (2 * h)
            delta = np.linalg.lstsq(jac, -r, rcond=None)[0]
            y = y + delta * scales
    except ValueError:
        return None
    return None


@_one_warning_per_call
def fit_cell(
    cell: Cell,
    drive: DriveMap,
    curves: Sequence[PhaseCurve],
    *,
    fit: Sequence[str] = ("ne_a", "ne_b_um2"),
    thermal: Thermal | None = None,
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> CellCalibration:
    """Least-squares calibration of the parameters ``fit`` (names in ``CALIBRATION_SCALES``) of ``cell`` and ``drive``
    to the measured ``curves`` (module docstring). The cell's and drive's values are the starting point. ``thermal``
    is needed by curves that state a ``temperature_c``; the fitted cell then holds at the declared cell's own
    temperature (the model's ``reference_c``). Normal incidence; ``method`` as for :func:`lookup_table`.

    Raises ``ValueError`` for data that carry no information on the fit (no curve, fewer independent data than one),
    for a level the drive does not have, a temperature without a thermal model, or a starting point the library
    refuses."""

    names = tuple(dict.fromkeys(fit))
    if not names or any(n not in CALIBRATION_SCALES for n in names):
        raise ValueError(f"fit names parameters among {sorted(CALIBRATION_SCALES)}")
    curves = tuple(curves)
    if not curves or not all(isinstance(c, PhaseCurve) for c in curves):
        raise ValueError("curves holds PhaseCurve measurements, at least one")
    if method not in ("jones", "berreman"):
        raise ValueError("method is 'jones' or 'berreman'")
    for curve in curves:
        for level in curve.levels:
            drive.voltage(level)  # ValueError for a level the drive does not have
        if curve.temperature_c is not None and thermal is None:
            raise ValueError("a curve states temperature_c: give the thermal model (thermal=)")
    offsets = sum(c.reference == "RELATIVE" for c in curves)
    data_count = sum(len(c.levels) for c in curves)
    if data_count - offsets < 1:
        raise ValueError("the curves hold no independent datum once their constants are fitted")
    model = _Model(cell, drive, curves, names, thermal, method, n_z, tol)
    initial = {n: _initial_value(cell, n) for n in names}
    x0 = np.array([initial[n] for n in names])
    scales = np.array([CALIBRATION_SCALES[n] for n in names])
    lower, upper = _bounds(cell, names)
    reason = model.check(x0)
    if reason is not None or not (np.all(x0 >= lower) and np.all(x0 <= upper)):
        raise ValueError(f"the starting point is not a cell the library admits at the curves' wavelengths and "
                         f"temperatures: {reason or 'a parameter outside its bounds'}")
    solver = _Solver(model.residuals, data_count, scales, lower, upper, model.check,
                     _cauchy_slopes(names, [w for w, _ in model.limits]), model.birefringence)
    result, x_fit, evaluations = solver.run(x0)
    return _calibration(model, solver, names, initial, x_fit, result, evaluations, offsets)


def _initial_value(cell: Cell, name: str) -> float:
    m = cell.material
    return {"gap_um": cell.gap_um, "ne_a": m.n_e.a, "ne_b_um2": m.n_e.b_um2, "ne_c_um4": m.n_e.c_um4,
            "pretilt_deg": cell.pretilt_deg, "k11_pn": m.k11_pn, "k33_pn": m.k33_pn, "eps_par": m.eps_par,
            "eps_perp": m.eps_perp, "drive_scale": 1.0, "drive_offset_v": 0.0}[name]


def _split(jac: np.ndarray, null_space: list[tuple[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """The singular values (one per parameter, descending) and right singular vectors (rows, scale steps) of the
    finite-difference Jacobian ``jac`` (in scale steps) with the model's exact null space projected out first
    (module docstring, *What the data constrain*): the SVD is taken on its orthogonal complement, and the exact
    degeneracies follow as the last rows with singular value 0. In ``jac`` itself they are not exactly 0 but at the
    finite-difference or solver level (and where the model is not smooth, larger), so they could mix with, or at a
    small declared sigma pass for, constrained combinations."""

    width = jac.shape[1]
    rows = [r for _, r in null_space if len(r)]
    null = np.vstack(rows) if rows else np.zeros((0, width))
    if len(null):
        _, _, basis = np.linalg.svd(null, full_matrices=True)
        complement = basis[len(null):]
    else:
        complement = np.eye(width)
    sing = np.zeros(width)
    if len(complement):
        _, values, w = np.linalg.svd(jac @ complement.T, full_matrices=True)
        sing[: len(values)] = values
        directions = w @ complement
    else:
        directions = np.zeros((0, width))
    return sing, np.vstack([directions, null])


def _calibration(model: _Model, solver: _Solver, names, initial, x_fit, result, evaluations, offsets) -> CellCalibration:
    scales = solver.scales
    values = model.values(x_fit)
    quantities = model.quantities(x_fit)
    weighted, residuals, fitted_offsets, turns = model.fit_terms(quantities)
    chi2 = float(sum(np.sum(r**2) for r in weighted))
    jac = solver.jacobian(x_fit) * scales
    sing_all, vt = _split(jac, _exact_null_space(model, x_fit, scales))
    with np.errstate(divide="ignore"):
        uncertainties = np.where(sing_all > 0, 1.0 / np.where(sing_all > 0, sing_all, 1.0), np.inf)
    determined = [i for i in range(len(names)) if uncertainties[i] <= 1.0]
    free = [i for i in range(len(names)) if i not in determined]
    covariance_steps = sum((uncertainties[i] ** 2 * np.outer(vt[i], vt[i]) for i in determined),
                           np.zeros((len(names), len(names))))
    covariance = covariance_steps * np.outer(scales, scales)
    sigma = {}
    for j, n in enumerate(names):
        loose = any(abs(vt[i][j]) > 1e-3 for i in free)
        sigma[n] = math.inf if loose else float(math.sqrt(covariance[j, j]))
    data_count = sum(len(c.levels) for c in model.curves)
    dof = data_count - offsets - len(determined)
    p_value = float(_chi2.sf(chi2, dof)) if dof > 0 else math.nan
    consistent = not (dof > 0 and p_value < CONSISTENCY_P)
    unwrapped, unresolved, normalized = [], [], []
    for curve, q, n_turns, w in zip(model.curves, quantities, turns, weighted):
        data = np.array(curve.phase_rad)
        unwrapped.append(data + 2 * math.pi * n_turns)
        normalized.append(w)
        pairs = []
        if curve.wrapped:  # an unwrapped curve's branch is the data's own
            order = np.argsort([model.drive_of(values).voltage(g) for g in curve.levels], kind="stable")
            for a, b in zip(order[:-1], order[1:]):
                if curve.levels[a] != curve.levels[b] and abs(q[b] - q[a]) > math.pi:
                    pairs.append((curve.levels[a], curve.levels[b]))
        unresolved.append(tuple(pairs))
    constrained = tuple(_combination(vt[i], names, CALIBRATION_SCALES) for i in determined)
    unconstrained = tuple(_combination(vt[i], names, CALIBRATION_SCALES) for i in free)
    cell = model.cell_of(values)
    drive = model.drive_of(values)
    exact, at_one, broken = _thermal_degeneracy(model, x_fit, scales)
    slope_combinations = []
    for b in broken:
        loose = float(np.linalg.norm(vt[free] @ b)) > 1e-3 if free else False
        slope_combinations.append((_combination(b, names, CALIBRATION_SCALES),
                                   math.inf if loose else float(math.sqrt(max(b @ covariance_steps @ b, 0.0)))))
    limits = _limits(model, names, values, x_fit, sigma, covariance)
    basis = _free_basis(model, x_fit, scales, vt, sing_all, uncertainties, free)
    statement = _statement(model, names, values, cell, solver, uncertainties, vt, determined, basis, chi2, dof,
                           p_value, consistent, normalized, unresolved, offsets, x_fit, exact, len(at_one),
                           slope_combinations, limits)
    return CellCalibration(
        names=names, parameters=values, initial=initial, cell=cell, drive=drive, declared_drive=model.drive,
        curves=model.curves, covariance=covariance, sigma=sigma, singular_values=sing_all, uncertainties=uncertainties,
        directions=vt, constrained=constrained, unconstrained=unconstrained, model_rad=tuple(quantities),
        offsets_rad=tuple(fitted_offsets), residuals_rad=tuple(residuals), normalized_residuals=tuple(normalized),
        unwrapped_rad=tuple(unwrapped), unresolved_branch=tuple(unresolved), chi2=chi2, degrees_of_freedom=dof,
        p_value=p_value, consistent=consistent, rejected=dict(solver.rejected_by), success=bool(result.success),
        evaluations=evaluations, statement=statement, thermal=model.thermal, method=model.method, n_z=model.n_z,
        tol=model.tol, thermal_slope_combinations=tuple(c for c, u in slope_combinations if math.isfinite(u)),
        _model=model,
    )


def _limits(model: _Model, names, values: dict, x_fit: np.ndarray, sigma: dict, covariance: np.ndarray) -> list[str]:
    """The limits of the model the fit ends on or within one sigma of: a parameter's bound (``_bounds``), and the
    drive's 0 V (RMS voltages are not negative) for a fitted drive scale or offset."""

    lower, upper = _bounds(model.cell, names)
    out = []
    for j, n in enumerate(names):
        width = max(1e-6 * CALIBRATION_SCALES[n], sigma[n] if math.isfinite(sigma[n]) else 0.0)
        for bound, which in ((lower[j], "lower"), (upper[j], "upper")):
            distance = abs(x_fit[j] - bound)
            if math.isfinite(bound) and distance <= width:
                where = "on" if distance <= 1e-6 * CALIBRATION_SCALES[n] else "within one sigma of"
                out.append(f"{_LABELS[n]} at {x_fit[j]:.6g} ({where} its {which} bound {bound:.6g})")
    if "drive_scale" in names or "drive_offset_v" in names:
        declared = model.drive.voltages_v
        calibrated = model.drive_of(values).voltages_v
        g = int(np.argmin(calibrated))
        gradient = np.array([declared[g] if n == "drive_scale" else 1.0 if n == "drive_offset_v" else 0.0
                             for n in names])
        reach = float(math.sqrt(max(gradient @ covariance @ gradient, 0.0)))
        on = 1e-6 * CALIBRATION_SCALES["drive_offset_v"]
        if calibrated[g] <= max(on, reach):
            out.append(f"the voltage of level {g} at {calibrated[g]:.3g} V ("
                       + ("on" if calibrated[g] <= on else "within one sigma of")
                       + " the drive's 0 V: RMS voltages are not negative)")
    return out


def _statement(model, names, values, cell, solver, uncertainties, vt, determined, basis, chi2, dof, p_value,
               consistent, normalized, unresolved, offsets, x_fit, exact, n_at_one, slope_combinations,
               limits) -> str:
    curves = model.curves
    data_count = sum(len(c.levels) for c in curves)
    wavelengths = sorted({c.wavelength_nm for c in curves})
    temperatures = sorted({c.temperature_c for c in curves if c.temperature_c is not None})
    n_exact = len(exact)
    # the free span in a basis of the model's exact degeneracies (no information: projected out of the Jacobian)
    # and the weakly constrained rest (fitted, so each takes up to one degree of freedom too)
    weak = sum(1 for _, kind, u in basis if kind is None and math.isfinite(u))
    lines = [
        f"Fitted {', '.join(_LABELS[n] for n in names)} to {data_count} measured phase(s) in {len(curves)} curve(s) "
        f"at {', '.join(f'{w:g}' for w in wavelengths)} nm"
        + (f" and {', '.join(f'{t:g}' for t in temperatures)} C" if temperatures else "")
        + f" ({model.method}, normal incidence)"
        + (f"; {offsets} RELATIVE curve(s) each carry a fitted constant." if offsets else "."),
        f"The data constrain {len(determined)} parameter combination(s) to one scale step (CALIBRATION_SCALES) at "
        f"the declared sigma; degrees of freedom left: {dof}"
        + (f" (data less fitted constants less constrained combinations; the {weak} weakly constrained "
           "combination(s) below are fitted too and can each take up to one more, so the chi-square test is "
           "approximate)." if weak else "."),
    ]
    if determined:
        lines.append("Constrained (one sigma in scale steps): " + "; ".join(
            f"[{k + 1}] {_combination(vt[i], names, CALIBRATION_SCALES)} ({uncertainties[i]:.3g})"
            for k, i in enumerate(determined)) + ".")
    if basis:
        kinds = {"director": "an exact degeneracy of the director",
                 "dispersion": "an exact degeneracy of the n_e dispersion at the measured wavelength(s)"}
        lines.append("Not constrained (the fitted values are one point of a valley of nearly equal fits along these"
                     + ("; the span of the unconstrained singular vectors, in a basis of the model's exact "
                        "degeneracies and the rest" if any(kind for _, kind, _ in basis) else "") + "): "
                     + "; ".join(f"[{k + 1}] {_combination(v, names, CALIBRATION_SCALES)} ("
                                 + (kinds[kind] if kind else "no information" if math.isinf(u) else f"{u:.3g}")
                                 + ")" for k, (v, kind, u) in enumerate(basis, start=len(determined))) + ".")
    optical = [n for n in names if n in _CAUCHY]
    if len(optical) > len(wavelengths):
        lines.append(f"The phases depend on the {len(optical)} fitted Cauchy coefficient(s) of n_e only through n_e at "
                     f"the {len(wavelengths)} measured wavelength(s): {len(optical) - len(wavelengths)} combination(s) "
                     "of them are an exact degeneracy of the dispersion, which a table at another wavelength does not "
                     "share.")
    if "gap_um" in names and optical:
        lines.append("The reduced director profile does not depend on the gap, so the gap and n_e separate only "
                     "through second-order effects (the dispersion shape, n_eff nonlinearity, interface ripple).")
    director = [n for n in names if n in _DIRECTOR]
    if director:
        drive_form = {  # the drive's form for the fitted drive parameters (V: each level's declared voltage)
            (True, True): "(drive_scale * V + drive_offset_v)^2 * eps_perp / K11",
            (True, False): "drive_scale^2 * eps_perp / K11",
            (False, True): "(V + drive_offset_v)^2 * eps_perp / K11",
            (False, False): "eps_perp / K11 (the level voltages as declared)",
        }["drive_scale" in names, "drive_offset_v" in names]
        if "drive_offset_v" in names:
            drive_form += " for each level's declared voltage V"
        line = ("The director depends on K11, K33, eps_par, eps_perp and the drive only through K33 / K11, "
                f"eps_par / eps_perp and {drive_form} at each temperature: ")
        if not slope_combinations:
            line += (f"at most {len(director) - n_exact} combination(s) of the {len(director)} fitted among these can "
                     "be constrained.")
        else:
            a, b = model.thermal.deps_par_dt, model.thermal.deps_perp_dt
            line += (f"at one temperature, or with the permittivities shifted in proportion to their values, at most "
                     f"{len(director) - n_at_one} combination(s) of the {len(director)} fitted among these could be "
                     f"constrained. The curves span several temperatures and the thermal model shifts the "
                     f"permittivities by fixed amounts (deps_par_dt {a:g}, deps_perp_dt {b:g} per K), so the director "
                     f"there depends on their absolute values: {len(slope_combinations)} more combination(s) are "
                     "reached only through the declared permittivity slopes, whose uncertainty is not propagated: "
                     + "; ".join(f"{c} (" + ("not constrained by the data either" if math.isinf(u) else
                                             f"one sigma {u:.3g} scale steps, taking the slopes as exact") + ")"
                                 for c, u in slope_combinations) + ".")
            if any(math.isfinite(u) for _, u in slope_combinations):
                drive_part = (" (and of the drive)" if "drive_scale" in names or "drive_offset_v" in names else "")
                line += (f" The absolute scale of the elastic constants and permittivities{drive_part} is then "
                         "fixed by the declared slopes alone: an error of a slope biases it, and the stated sigma "
                         "does not include that.")
        lines.append(line)
    if limits:
        lines.append("The fit ends on or within one sigma of a limit of the model: " + "; ".join(limits)
                     + ". The model admits nothing beyond it, so the uncertainties of the combinations that move it "
                     "are cut off there, one-sided where the fit ends on it, not symmetric one-sigma intervals.")
    birefringence = solver.rejected_by.get(_BIREFRINGENCE, 0)
    fitted = model.birefringence(x_fit)
    if birefringence:
        lines.append(f"{birefringence} trial step(s) that closed the birefringence (n_e <= n_o at a measured wavelength "
                     f"and temperature) were rejected; the fitted birefringence is {float(np.min(fitted)):.3g} at its "
                     "smallest there.")
    # the linearized one-sigma reach of the birefringence at each limit (constrained combinations only)
    slopes = solver.slopes * solver.scales
    reach = np.sqrt(sum(((uncertainties[i] * slopes @ vt[i]) ** 2 for i in determined), np.zeros(len(fitted))))
    near = [k for k in range(len(fitted)) if fitted[k] <= reach[k]]
    if near:
        where = ", ".join(f"{model.limits[k][0]:g} nm" + ("" if model.limits[k][1] is None else
                                                         f" and {model.limits[k][1]:g} C")
                          + f" ({fitted[k]:.3g}, one sigma {reach[k]:.2g})" for k in near)
        lines.append("The fitted birefringence is within its linearized one-sigma uncertainty of the limit n_e = n_o at "
                     f"{where}: the model admits no less birefringence there, so the uncertainties of the combinations "
                     "that change it are cut off by the limit, one-sided where the fit ends on it, not symmetric "
                     "one-sigma intervals.")
    other = solver.rejected - birefringence
    if other:
        lines.append(f"{other} trial step(s) the library refuses for another reason were rejected ("
                     + "; ".join(sorted(k for k in solver.rejected_by if k != _BIREFRINGENCE)) + ").")
    within = int(sum(np.count_nonzero(np.abs(r) <= 1.0) for r in normalized))
    lines.append(f"chi2 {chi2:.4g} for {dof} degree(s) of freedom"
                 + (f" (probability of a larger misfit {p_value:.3g})" if dof > 0 else " (no consistency test)")
                 + f"; {within} of {data_count} residuals lie within their declared one sigma.")
    if not consistent:
        lines.append(f"The data are not consistent with the model at the declared sigma (probability below "
                     f"{CONSISTENCY_P:g}): the stated uncertainties do not hold. Look at the mode, a parameter left "
                     "fixed, the branch of a wrapped curve, the levels' voltages or the declared sigma; "
                     "table_uncertainty refuses this fit unless asked to scale the covariance (inconsistent='scale').")
    gaps = [(k, pairs) for k, pairs in enumerate(unresolved) if pairs]
    if gaps:
        lines.append("The fitted phase moves by more than pi between wrapped measured levels neighbouring in voltage, "
                     "so the data do not tell the branch there and its whole turns rest on the model: " + "; ".join(
                         f"curve {k + 1} between levels " + ", ".join(f"{a}-{b}" for a, b in pairs)
                         for k, pairs in gaps) + ".")
    lines.append("Parameters not fitted are taken as declared; n_o is never fitted (nearly degenerate with n_e "
                 "Cauchy a: the phases depend on it mostly through n_e - n_o), and the cell beyond the measured "
                 "levels, wavelengths and temperatures follows the model's form (Cauchy dispersion, thermal model).")
    return " ".join(lines)


@dataclass(frozen=True)
class TableUncertainty:
    """Result of :func:`table_uncertainty`: one-sigma uncertainties of a calibrated table's entries (module docstring,
    *Propagation*). Arrays are indexed like ``levels``.

    * ``table``: the calibrated :class:`LookupTable` (at the fit);
    * ``retardance_sigma_rad``: of ``retardance_rad`` (the engine table's ``phase_rad`` with ``reference="ORTHOGONAL"``);
      ``level0_sigma_rad``: of ``retardance_rad - retardance_rad[0]`` (the engine table's ``phase_rad`` with
      ``reference="LEVEL_0"``; at normal incidence, or in the planes of the two axes, also of ``phase_rad -
      phase_rad[0]``, since the orthogonal axis' phase then does not depend on the level); ``amplitude_sigma``: of
      ``amplitude / sqrt(mirror_reflectance)`` (the engine's amplitude, before any clip; the uncertainty that
      :func:`os_optics_lc.engine.to_calibrated_phase_response` returns is that of the columns it writes, after its
      clip or scaling);
    * ``retardance_covariance``, ``level0_covariance``, ``amplitude_covariance``: the levels x levels covariances (the
      entries are correlated: they share the fitted parameters);
    * ``second_order_rad`` (of the retardance): per level, the root sum square over the constrained combinations of
      the second-order term at one sigma (the linearisation holds where it is small against the sigma), over the
      combinations whose two sigma points were both taken (``one_sided`` counts the others; ``nan`` where none
      was);
    * ``unconstrained``: per combination of the unconstrained span, in the basis of the model's exact degeneracies and
      the weak rest (module docstring, *What the data constrain*), ``(combination, one sigma in scale steps, largest
      change of the retardance per scale step, largest change of the amplitude per scale step)`` (the changes ``nan``
      where the table could not be followed along it); ``exact_degeneracies``: per such combination, whether it is an
      exact degeneracy of the model at the curves' conditions (of the director at their temperatures, or of the
      dispersion at their wavelengths; its sigma is then ``inf``, the data carry no information along it, and the
      changes are measured along its exact valley); ``bounded``: whether every one of them leaves the table within
      ``DEGENERATE_TABLE_CHANGE`` per scale step;
    * ``covariance_scale``: 1, or the ``chi2 / dof`` the covariance was scaled by (``inconsistent="scale"``);
    * ``one_sided``: how many constrained combinations reached the model's limit on one side;
    * ``thermal_slopes``: the calibration fixes a combination only through the declared permittivity slopes
      (``CellCalibration.thermal_slope_combinations``), whose uncertainty these sigmas leave out;
    * ``statement``."""

    wavelength_nm: float
    levels: np.ndarray
    table: LookupTable
    retardance_sigma_rad: np.ndarray
    level0_sigma_rad: np.ndarray
    amplitude_sigma: np.ndarray
    retardance_covariance: np.ndarray
    level0_covariance: np.ndarray
    amplitude_covariance: np.ndarray
    second_order_rad: np.ndarray
    unconstrained: tuple[tuple[str, float, float, float], ...]
    bounded: bool
    covariance_scale: float
    one_sided: int
    data_count: int
    statement: str
    thermal_slopes: bool = False
    exact_degeneracies: tuple[bool, ...] = ()

    def phase_sigma_rad(self, reference: str = "ORTHOGONAL") -> np.ndarray:
        """The one-sigma uncertainty of the engine table's ``phase_rad`` for ``reference``."""

        if reference == "ORTHOGONAL":
            return self.retardance_sigma_rad
        if reference == "LEVEL_0":
            return self.level0_sigma_rad
        raise ValueError("reference is 'ORTHOGONAL' or 'LEVEL_0'")

    def source_note(self, reference: str = "ORTHOGONAL", *, compact: bool = False, minimal: bool = False) -> str:
        """A short statement of the uncertainty for an engine table's ``source`` (printable ASCII); ``compact``: the
        same figures in fewer words (:func:`os_optics_lc.engine.to_calibrated_phase_response` uses it where the full
        note would take the ``source`` past the contract's 500 characters; it can reach about 310 characters with
        every flag); ``minimal``: where even that would, the largest phase and amplitude sigma, a scaled covariance,
        the weak combinations' extrapolated change and how many combinations leave the table unbounded, in at most
        about 130 characters."""

        phase = self.phase_sigma_rad(reference)
        flags = self.exact_degeneracies or (False,) * len(self.unconstrained)
        # an exact degeneracy (infinite sigma: no extrapolation) is shared by the table or broken by its conditions;
        # a combination whose probe could not be followed is not bounded, by an amount not known
        entries = list(zip(self.unconstrained, flags))
        unfollowed = sum(1 for u, _ in entries if not _followed(u))
        shared = sum(1 for u, e in entries if e and _flat(u))
        broken = [u for u, e in entries if e and _followed(u) and not _flat(u)]
        moving = [u for u, e in entries if not e and _followed(u) and not _flat(u)]
        weak = [u for u in moving if math.isfinite(u[1])]
        extrapolated = _figure(max(u[1] * u[2] for u in weak)) if weak else ""
        unbounded = len(moving) - len(weak)
        per_step = _figure(max(u[2] for u in broken)) if broken else ""
        if minimal:
            note = (f"; fit_cell: phase 1-sigma <= {_figure(np.max(phase))} rad, amplitude <= "
                    f"{_figure(np.max(self.amplitude_sigma))}")
            if self.covariance_scale != 1:
                note += f", cov x{self.covariance_scale:.3g}"
            if weak:
                note += f", weak ~{extrapolated} rad"
            if unbounded + len(broken) + unfollowed:
                note += f", {unbounded + len(broken) + unfollowed} comb. unbounded"
            return note
        if compact:
            note = (f"; fit_cell, {self.data_count} phases: phase 1-sigma <= {_figure(np.max(phase))} rad (median "
                    f"{_figure(np.median(phase))}), amplitude <= {_figure(np.max(self.amplitude_sigma))}")
            if self.covariance_scale != 1:
                note += f", cov x{self.covariance_scale:.3g}"
            if weak:
                note += f", {len(weak)} weak comb. ~{extrapolated} rad at 1-sigma"
            if unbounded:
                note += f", {unbounded} unbounded comb."
            if shared:
                note += f", {shared} exact degen. table does not depend on"
            if broken:
                note += f", {len(broken)} exact degen. broken here, unbounded, ~{per_step} rad/step"
            if unfollowed:
                note += f", {unfollowed} comb. not followable, unbounded"
            if self.thermal_slopes:
                note += ", K/eps scale from thermal slopes"
            return note
        note = (f"; calibrated to {self.data_count} measured phases (os-optics-lc fit_cell): phase 1-sigma up to "
                f"{_figure(np.max(phase))} rad (median {_figure(np.median(phase))}), amplitude 1-sigma up to "
                f"{_figure(np.max(self.amplitude_sigma))}")
        if self.covariance_scale != 1:
            note += f", covariance scaled by chi2/dof {self.covariance_scale:.3g}"
        if weak:
            note += (f"; weakly bounded along {len(weak)} parameter combination(s): about {extrapolated} rad more "
                     "at their 1-sigma (extrapolated, not in the figures above)")
        if unbounded:
            note += f"; not bounded by the data along {unbounded} unconstrained parameter combination(s)"
        if shared:
            note += (f"; {shared} exact degeneracy(ies) of the model, unconstrained by the data, that the table does "
                     "not depend on")
        if broken:
            note += (f"; not bounded by the data along {len(broken)} exact degeneracy(ies) of the curves that the "
                     f"table's wavelength, temperature or thermal model breaks (up to {per_step} rad per scale step "
                     "along them)")
        if unfollowed:
            note += (f"; not bounded by the data along {unfollowed} unconstrained parameter combination(s) the table "
                     "could not be followed along (by an amount not known)")
        if self.thermal_slopes:
            note += "; K and eps scale fixed only by the declared thermal slopes"
        return note

def _figure(value: float) -> str:
    """Two significant digits; ``0`` for a value at the rounding of the table's arithmetic (below ``1e-12``)."""

    return "0" if float(value) < 1e-12 else f"{float(value):.2g}"


def _flat(entry: tuple[str, float, float, float]) -> bool:
    return entry[2] <= DEGENERATE_TABLE_CHANGE and entry[3] <= DEGENERATE_TABLE_CHANGE


def _followed(entry: tuple[str, float, float, float]) -> bool:
    """Whether the table could be followed along the combination (a ``nan`` change: no step was admitted)."""

    return math.isfinite(entry[2]) and math.isfinite(entry[3])


@_one_warning_per_call
def table_uncertainty(
    calibration: CellCalibration,
    wavelength_nm: float,
    *,
    drive: DriveMap | None = None,
    levels: Sequence[int] | np.ndarray | None = None,
    incident: Incident | None = None,
    thermal: Thermal | None = None,
    temperature_c: float | None = None,
    inconsistent: Literal["refuse", "scale"] = "refuse",
) -> TableUncertainty:
    """The calibrated table of ``calibration`` at ``wavelength_nm`` and the one-sigma uncertainty of its entries
    (module docstring, *Propagation*). ``drive``: declared level voltages (default: the calibration's declared drive),
    with the fitted drive scale and offset applied; ``levels`` and ``incident`` as for :func:`lookup_table` (the
    calibration's ``method``, ``n_z`` and ``tol``). ``temperature_c`` (with ``thermal``, by default the calibration's
    model) computes the table at that temperature (:func:`~os_optics_lc.at_temperature`); the thermal coefficients' own
    uncertainty is not included. The cost is ``1 + 2 * (number of fitted parameters)`` tables.

    A calibration whose data are not consistent with the model (``consistent=False``) is refused (``ValueError``)
    unless ``inconsistent="scale"``, which multiplies the covariance by ``chi2 / dof`` and says so."""

    return _table_uncertainty(calibration, wavelength_nm, drive=drive, levels=levels, incident=incident,
                              thermal=thermal, temperature_c=temperature_c, inconsistent=inconsistent)


def _dispersion_hint(model: _Model, x: np.ndarray, scales: np.ndarray, wavelength_nm: float) -> str:
    """Why a calibrated cell can be refused away from the curves' wavelengths: with more fitted Cauchy terms of ``n_e``
    than measured wavelengths, the data leave ``n_e`` free elsewhere (``""`` otherwise)."""

    _, wavelengths = _data_conditions(model)
    dispersion = dict(_exact_null_space(model, x, scales))["dispersion"]
    if not len(dispersion) or wavelength_nm in wavelengths:
        return ""
    terms = sum(1 for n in model.names if n in _CAUCHY)
    measured = ", ".join(f"{w:g}" for w in wavelengths)
    return (f"; the fit has {terms} Cauchy terms of n_e for {len(wavelengths)} measured wavelength(s) ({measured} "
            "nm), so the data fix n_e only there and the fitted dispersion can end anywhere along that exact "
            "degeneracy: fit fewer Cauchy terms, or add curves at more wavelengths")


def _table_uncertainty(calibration, wavelength_nm, *, drive, levels, incident, thermal, temperature_c, inconsistent,
                       written=None) -> TableUncertainty:
    """:func:`table_uncertainty`; ``written``: a function of a table giving the columns as written, ``(phase relative
    to the orthogonal axis, amplitude)`` (:func:`os_optics_lc.engine.to_calibrated_phase_response`: after its clip or
    scaling), in place of the table's retardance and ``amplitude / sqrt(mirror_reflectance)``."""

    if inconsistent not in ("refuse", "scale"):
        raise ValueError("inconsistent is 'refuse' or 'scale'")
    scale = 1.0
    if not calibration.consistent:
        if inconsistent == "refuse":
            raise ValueError("the calibration's data are not consistent with the model at the declared sigma (chi2 "
                             f"{calibration.chi2:.4g} for {calibration.degrees_of_freedom} degrees of freedom, "
                             f"probability {calibration.p_value:.3g}): its covariance does not hold "
                             "(inconsistent='scale' scales it by chi2 / dof)")
        scale = calibration.reduced_chi2
    thermal = calibration.thermal if thermal is None else thermal
    if temperature_c is not None and thermal is None:
        raise ValueError("temperature_c needs a thermal model (thermal=, or a calibration fitted with one)")
    model: _Model = calibration._model
    declared = model.drive if drive is None else drive
    names = calibration.names
    scales = np.array([CALIBRATION_SCALES[n] for n in names])
    lower, upper = _bounds(model.cell, names)
    x_fit = calibration._x()

    def admissible(x: np.ndarray) -> bool:
        if not (np.all(x >= lower) and np.all(x <= upper)):
            return False
        try:
            values = model.values(x)
            cell = model.cell_of(values)
            model.drive_of(values, declared)
            if temperature_c is not None:
                cell = at_temperature(cell, thermal, temperature_c)
            cell.material.indices(wavelength_nm)
        except ValueError:
            return False
        return True

    def table_at(x: np.ndarray) -> LookupTable:
        values = model.values(x)
        cell = model.cell_of(values)
        if temperature_c is not None:
            cell = at_temperature(cell, thermal, temperature_c)
        return lookup_table(cell, model.drive_of(values, declared), wavelength_nm, levels=levels, incident=incident,
                            method=calibration.method, n_z=calibration.n_z, tol=calibration.tol)

    def entries(table: LookupTable) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if written is not None:
            phase, amplitude = written(table)
            return phase, phase - phase[0], amplitude
        reflectance = math.sqrt(table.sampling["cell"].mirror_reflectance)
        # exactly the engine's columns (os_optics_lc.engine._scalar_values): the retardance, and the retardance
        # relative to level 0 (not the modulated-axis phase relative to level 0: the orthogonal axis' phase depends on
        # the level at oblique incidence off the director's plane)
        return (table.retardance_rad, table.retardance_rad - table.retardance_rad[0], table.amplitude / reflectance)

    if not admissible(x_fit):
        reason = ""
        outside = [f"{n} {v:.6g} outside [{lo:.6g}, {hi:.6g}]"
                   for n, v, lo, hi in zip(names, x_fit, lower, upper) if not lo <= v <= hi]
        if outside:  # the same checks as admissible(), in its order, for the first that fails
            reason = f" ({'; '.join(outside)})"
        else:
            try:
                values = model.values(x_fit)
                cell = model.cell_of(values)
                model.drive_of(values, declared)
                if temperature_c is not None:
                    cell = at_temperature(cell, thermal, temperature_c)
                cell.material.indices(wavelength_nm)
            except ValueError as error:
                reason = f" ({error})"
        try:  # a hint only: a failure here must not hide the refusal
            hint = _dispersion_hint(model, x_fit, scales, wavelength_nm)
        except Exception:  # noqa: BLE001 - any failure of the hint, which must not hide the refusal
            hint = ""
        raise ValueError(f"the calibrated cell is not admitted at {wavelength_nm:g} nm"
                         + ("" if temperature_c is None else f" and {temperature_c:g} C") + reason + hint)
    centre = table_at(x_fit)
    t0 = entries(centre)
    n = len(t0[0])
    deltas = [[], [], []]
    second = []
    one_sided = 0
    determined = [i for i in range(len(names)) if calibration.uncertainties[i] <= 1.0]
    free = [i for i in range(len(names)) if i not in determined]

    def side(direction: np.ndarray, sign: float, valley=None) -> tuple[float, tuple | None]:
        h = 1.0
        for _ in range(SIGMA_POINT_HALVINGS + 1):
            x = x_fit + sign * h * direction
            if valley is not None:  # back onto the exact valley of a degeneracy
                x = _valley_point(model, x_fit, sign * h * direction, scales, *valley)
            if x is not None and admissible(x):
                return h, entries(table_at(x))
            h *= 0.5
        return 0.0, None

    for i in determined:
        step = calibration.uncertainties[i] * math.sqrt(scale) * calibration.directions[i] * scales
        hp, tp = side(step, 1.0)
        hm, tm = side(step, -1.0)
        if tp is None and tm is None:
            raise ValueError("no sigma point of a constrained combination is admitted: the calibration sits on a limit "
                             "of the model along it")
        for q in range(3):
            if tp is not None and tm is not None:
                d = (tp[q] - tm[q]) / (hp + hm)
            elif tp is not None:
                d = (tp[q] - t0[q]) / hp
            else:
                d = (t0[q] - tm[q]) / hm
            deltas[q].append(d)
        if hp == hm == 1.0:
            second.append(0.5 * (tp[0] + tm[0]) - t0[0])
        else:
            one_sided += 1
            second.append(np.full(n, np.nan))

    def covariance(columns: list[np.ndarray]) -> np.ndarray:
        return sum((np.outer(d, d) for d in columns), np.zeros((n, n)))

    cov = [covariance(deltas[q]) for q in range(3)]
    sigmas = [np.sqrt(np.clip(np.diag(c), 0.0, None)) for c in cov]
    two_sided = [d for d in second if not np.all(np.isnan(d))]
    # nan where it could not be checked: every constrained combination one-sided (no combination: no second order)
    second_order = (np.sqrt(np.sum(np.array(two_sided) ** 2, axis=0)) if two_sided else
                    np.full(n, np.nan) if second else np.zeros(n))
    # The free span in a basis of the model's exact degeneracies at the curves' conditions (the director's at their
    # temperatures, the dispersion's at their wavelengths) and the weak rest (_free_basis): the data carry no
    # information along an exact one (projected out of the Jacobian), so it is probed along its exact (curved)
    # valley, not along the straight direction, whose curvature a linear probe would take for a change of the table;
    # a weak one is probed along the straight direction.
    valley = _data_conditions(model)
    basis = _free_basis(model, x_fit, scales, calibration.directions, calibration.singular_values,
                        calibration.uncertainties, free)
    unconstrained, degenerate, kinds = [], [], []
    for direction, kind, sigma in basis:
        step = direction * scales
        hp, tp = side(step, 1.0, valley if kind else None)
        hm, tm = side(step, -1.0, valley if kind else None)
        if tp is None and tm is None:
            change = (math.nan, math.nan)  # not followed: no step on either side was admitted (or on the valley)
        else:
            parts = [((tp[q] - tm[q]) / (hp + hm) if tp is not None and tm is not None else
                      (tp[q] - t0[q]) / hp if tp is not None else (t0[q] - tm[q]) / hm) for q in (0, 2)]
            change = tuple(float(np.max(np.abs(p))) for p in parts)
        unconstrained.append((_combination(direction, names, CALIBRATION_SCALES), sigma, change[0], change[1]))
        degenerate.append(kind is not None)
        kinds.append(kind)
    bounded = all(_flat(u) for u in unconstrained)
    statement = _table_statement(calibration, wavelength_nm, thermal, temperature_c, sigmas, second_order,
                                 unconstrained, kinds, bounded, scale, one_sided)
    return TableUncertainty(
        wavelength_nm=float(wavelength_nm), levels=centre.levels, table=centre, retardance_sigma_rad=sigmas[0],
        level0_sigma_rad=sigmas[1], amplitude_sigma=sigmas[2], retardance_covariance=cov[0], level0_covariance=cov[1],
        amplitude_covariance=cov[2], second_order_rad=second_order, unconstrained=tuple(unconstrained),
        bounded=bounded, covariance_scale=float(scale), one_sided=one_sided, data_count=calibration.data_count,
        statement=statement, thermal_slopes=bool(calibration.thermal_slope_combinations),
        exact_degeneracies=tuple(degenerate),
    )


def _table_statement(calibration, wavelength_nm, thermal, temperature_c, sigmas, second_order, unconstrained,
                     kinds, bounded, scale, one_sided) -> str:
    retardance, level0, amplitude = sigmas
    lines = [
        f"Table at {wavelength_nm:g} nm" + ("" if temperature_c is None else f" and {temperature_c:g} C")
        + f" from the calibration of {', '.join(_LABELS[n] for n in calibration.names)} to "
        f"{calibration.data_count} measured phase(s): one-sigma retardance (reference ORTHOGONAL) up to "
        f"{float(np.max(retardance)):.3g} rad (median {float(np.median(retardance)):.3g}), retardance relative to the "
        f"first level (LEVEL_0) up to {float(np.max(level0)):.3g} rad, amplitude up to {_figure(np.max(amplitude))}; "
        "the entries are correlated (the covariances).",
    ]
    resolved = retardance > 1e-12  # a sigma at the rounding of the table's arithmetic has no second order to compare
    if np.any(resolved) and np.all(np.isnan(second_order)):
        lines.append("Linearisation: not checked (every constrained combination reaches a limit of the model within "
                     "one sigma, so no second-order term could be formed; the sigma is a first-order figure).")
    elif np.any(resolved):
        ratio = float(np.max(second_order[resolved] / retardance[resolved]))
        lines.append(f"Linearisation: the second-order term at one sigma is at most {ratio:.2g} of the linear sigma"
                     + (" (small: the linear propagation holds)." if ratio <= 0.1 else
                        " (not small: the table is not linear in the parameters over their uncertainty; the sigma is "
                        "a first-order figure)."))
    if one_sided:
        lines.append(f"{one_sided} combination(s) reach a limit of the model within one sigma on one side: their "
                     "contribution is a one-sided difference.")
    curve_temperatures = {c.temperature_c for c in calibration.curves}
    curve_wavelengths = sorted({c.wavelength_nm for c in calibration.curves})
    measured = ", ".join(f"{w:g}" for w in curve_wavelengths)
    other = thermal != calibration.thermal
    for (combination, sigma, change, amp), kind in zip(unconstrained, kinds):
        reach = "no information" if math.isinf(sigma) else f"one sigma {sigma:.3g} scale steps"
        if kind == "director":
            head = (f"The unconstrained combination {combination} is an exact degeneracy of the director at the "
                    "curves' temperatures (the data carry no information along it: it is projected out of the "
                    "finite-difference Jacobian, where its singular value is only at the finite-difference level)")
        elif kind == "dispersion":
            head = (f"The unconstrained combination {combination} is an exact degeneracy of the n_e dispersion at the "
                    f"curves' wavelength(s) ({measured} nm: the phases depend on the fitted Cauchy coefficients only "
                    "through n_e there; the data carry no information along it: it is projected out of the "
                    "finite-difference Jacobian, where its singular value is only at the finite-difference level)")
        if not (math.isfinite(change) and math.isfinite(amp)):
            where = "its exact valley" if kind else "it"
            lines.append((head if kind else f"Along the unconstrained combination {combination} ({reach})")
                         + f", the table could not be followed: no step along {where} either way, down to "
                         f"{0.5 ** SIGMA_POINT_HALVINGS:.2g} scale step, was a point the model admits"
                         + (" or converged onto the valley" if kind else "")
                         + ", so how far the table moves along it is not known and the data do not bound it there; "
                         "the stated sigma leaves it out.")
            continue
        if kind:
            if change <= DEGENERATE_TABLE_CHANGE and amp <= DEGENERATE_TABLE_CHANGE:
                lines.append(f"{head} that the table shares: along its exact valley the table changes by at most "
                             f"{_figure(change)} rad (amplitude {_figure(amp)}) per scale step, solver level, so the "
                             "table does not depend on it.")
                continue
            if kind == "dispersion":
                why = (f"the table's wavelength ({wavelength_nm:g} nm)" if wavelength_nm not in curve_wavelengths
                       else "the table's conditions")
                fix = "fix a Cauchy coefficient of it, or measure at the table's wavelength."
            elif temperature_c in curve_temperatures:
                why = "the table's thermal model (not the fit's)" if other else "the table's conditions"
                fix = "fix a parameter of it, or measure at the table's temperature."
            else:
                t = (f"{temperature_c:g} C" if temperature_c is not None else
                     "the declared cell's own temperature")
                slopes = thermal is not None and (thermal.deps_par_dt or thermal.deps_perp_dt)
                why = (f"the table's temperature ({t}" + (" under a thermal model other than the fit's" if other
                                                         else "")
                       + (", where the permittivity slopes shift the permittivities by fixed amounts" if slopes
                          else "") + ")")
                fix = "fix a parameter of it, or measure at the table's temperature."
            lines.append(f"{head}, which {why} breaks: along its exact valley the table moves by up to "
                         f"{change:.3g} rad (amplitude {_figure(amp)}) per scale step, so the data do not bound it "
                         f"there and the stated sigma leaves it out (no sigma to extrapolate with); {fix}")
            continue
        if change <= DEGENERATE_TABLE_CHANGE and amp <= DEGENERATE_TABLE_CHANGE:
            lines.append(f"The table does not move along the unconstrained combination {combination} ({reach}): it "
                         "shares that degeneracy.")
        else:
            extrapolated = ("" if math.isinf(sigma) else
                            f" (one sigma would move it by about {sigma * change:.3g} rad, a linear extrapolation "
                            "beyond the scale step it was measured over)")
            lines.append(f"The table moves by up to {change:.3g} rad (amplitude {_figure(amp)}) per scale step along "
                         f"the unconstrained combination {combination} ({reach}){extrapolated}: the data do not bound "
                         "it there and the stated sigma leaves it out; fix a parameter of it or measure where it "
                         "shows.")
    if calibration.thermal_slope_combinations:
        lines.append("The calibration fixes the absolute scale of the elastic constants and permittivities only "
                     "through the declared permittivity slopes of its thermal model (fit statement): their uncertainty "
                     "is not in these sigmas.")
    if scale != 1:
        lines.append(f"The data are not consistent with the model at the declared sigma; the covariance is scaled by "
                     f"chi2 / dof = {scale:.3g} (a statement of the misfit, not a model of it).")
    if not bounded:
        lines.append("Not bounded by the data: see above.")
    return " ".join(lines)
