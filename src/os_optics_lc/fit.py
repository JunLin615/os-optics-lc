"""Fit the birefringence dispersion and/or the cell gap to full-stroke phases at several wavelengths.

A *stroke* is the magnitude of the modulated-axis phase change between the first and the last drive level of a
:class:`~os_optics_lc.cell.DriveMap` (``|phase(V_last) - phase(V_first)|``, normal incidence, the declared cover and
incident medium): the "maximum phase depth" a modulator datasheet quotes. The fitted parameters are any of

* ``gap_um``: the cell gap;
* ``ne_a``, ``ne_b_um2``, ``ne_c_um4``: the Cauchy coefficients of the extraordinary index (the ordinary index stays
  as declared, so these set the birefringence dispersion ``n_e(lambda) - n_o(lambda)``).

What strokes constrain. Every stroke is (to a very good approximation) proportional to ``d * delta_n(lambda) / lambda``
times a reorientation factor that depends only on ``V / V_th`` (the reduced director profile is gap independent). The
data therefore fix the *retardance dispersion* ``d * delta_n(lambda)`` at the measured wavelengths; they do not
separate the gap from the birefringence (fix one of them), and they never constrain ``n_o`` (enters weakly), the elastic
constants, the permittivities, the pretilt or the drive curve between its end levels (the declared values are used).
The fit reports the singular values of the scaled Jacobian and names parameter combinations the data leave
undetermined: a combination is *constrained* when its one-sigma uncertainty, for the stated stroke uncertainty
(``stroke_uncertainty_rad``), is at most one step of ``PARAMETER_SCALES``. Along an unconstrained combination the
returned values are one point of a valley of equally good fits, not a measurement.

Admissible steps. The library models a nematic of positive optical anisotropy (``Material.indices``). A trial step of
the solver that makes ``n_e <= n_o`` at a data wavelength (noisy strokes near zero can ask for one) is rejected, so the
trust region shrinks instead of the fit aborting. The finite-difference Jacobian steps towards the admissible side, so
it never meets a rejected step, and its probes are not counted as rejected steps. A trust region cannot slide along
the limit, so a solve that rejected steps is continued from its end point with the birefringence at the nearest data
wavelength as a solver variable bounded below by ``LIMIT_MARGIN`` (and so on while steps are rejected, up to one bound
per fitted Cauchy coefficient); this reaches the constrained optimum on ``n_e = n_o``. A fit that rejects no step is
one plain solve. The statement counts the rejected trial steps and states the smallest fitted birefringence. Where a
fitted birefringence lies within its linearized one-sigma uncertainty of the limit, the statement says that the
uncertainties of the combinations that change it are cut off by the limit there (one-sided where the fit ends on it:
only more birefringence is admissible), not symmetric one-sigma intervals.

The solver (``_Solver``: the trust-region least squares, the rejected steps, the one-sided Jacobian and the continuation
on the limit) is shared with :func:`os_optics_lc.fit_cell`, which fits measured level curves.

Method. The default optical model is the normal-incidence Jones round trip. With ``method="berreman"`` the declared
interfaces add a Fabry-Perot ripple to every stroke that oscillates with the gap; a gap fit can then stop in a ripple
minimum away from the global one.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares

from .cell import Cauchy, Cell, DriveMap, _one_warning_per_call
from .device import _Branch
from .director import DEFAULT_N_Z, DEFAULT_TOL, solve_director
from .optics import Incident, Method, reflect

#: Fittable parameters and the scale a unit step of each means (for the scaled Jacobian and the solver).
PARAMETER_SCALES = {"gap_um": 0.1, "ne_a": 0.01, "ne_b_um2": 0.001, "ne_c_um4": 0.0001}
#: Default one-sigma uncertainty of a stroke (rad): a datasheet stroke quoted to 0.01 pi.
DEFAULT_STROKE_UNCERTAINTY_RAD = 0.02
#: Residual (rad, per datum) the solver is given for a trial step whose indices the library refuses at a data
#: wavelength (``n_e <= n_o``): far above any stroke misfit, so the trust region rejects the step and shrinks.
REJECTED_STEP_RESIDUAL_RAD = 1e6
#: Smallest birefringence (at a data wavelength) a solve that bounds it keeps: far below any measurable birefringence,
#: far above the rounding of ``n_e - n_o``.
LIMIT_MARGIN = 1e-12
#: Forward-difference step relative to ``max(1, |x|)`` (scipy's "2-point" default, ``sqrt(eps)``).
_FORWARD_STEP = float(np.finfo(float).eps) ** 0.5


@dataclass(frozen=True)
class StrokeFit:
    """Result of :func:`fit_stroke`.

    ``parameters`` / ``initial``: fitted and starting values; ``cell``: the fitted cell; ``wavelengths_nm``,
    ``data_rad``, ``model_rad``, ``residuals_rad`` (model - data), ``rms_rad``; ``singular_values`` of the Jacobian
    with columns scaled by ``PARAMETER_SCALES`` (rad per scale step) and ``uncertainties`` = ``stroke_uncertainty_rad
    / singular_values`` (scale steps, ``inf`` for a direction the data do not reach); ``constrained`` /
    ``unconstrained``: the parameter combinations (right singular vectors, in scale steps) on either side of one scale
    step; ``degrees_of_freedom`` = data - constrained combinations; ``statement``: what is and is not fitted."""

    parameters: dict
    initial: dict
    cell: Cell
    wavelengths_nm: np.ndarray
    data_rad: np.ndarray
    model_rad: np.ndarray
    residuals_rad: np.ndarray
    rms_rad: float
    singular_values: np.ndarray
    uncertainties: np.ndarray
    constrained: tuple[str, ...]
    unconstrained: tuple[str, ...]
    degrees_of_freedom: int
    success: bool
    evaluations: int
    statement: str


def _with_parameters(cell: Cell, values: dict) -> Cell:
    n_e = cell.material.n_e
    cauchy = Cauchy(values.get("ne_a", n_e.a), values.get("ne_b_um2", n_e.b_um2), values.get("ne_c_um4", n_e.c_um4))
    material = dataclasses.replace(cell.material, n_e=cauchy)
    return dataclasses.replace(cell, material=material, gap_um=values.get("gap_um", cell.gap_um))


def _admissible(cell: Cell, wavelengths: np.ndarray) -> bool:
    """Whether ``Material.indices`` accepts every wavelength (both indices positive, ``n_e > n_o``)."""

    for w in wavelengths:
        n_o, n_e = cell.material.n_o.index(w), cell.material.n_e.index(w)
        if n_o <= 0 or n_e <= 0 or n_e <= n_o:
            return False
    return True


def _combination(vector: np.ndarray, names: Sequence[str], scales: dict = PARAMETER_SCALES) -> str:
    vector = vector / np.max(np.abs(vector))
    terms = [f"{v:+.3f} x ({n} / {scales[n]:g})" for v, n in zip(vector, names) if abs(v) > 1e-3]
    return " ".join(terms)


#: The reason :class:`_Solver` gives for a trial point that closes the birefringence at a limit wavelength.
_BIREFRINGENCE = "birefringence"
#: Powers of ``1 / lambda^2`` of the fittable Cauchy coefficients of ``n_e`` (``None``: not a Cauchy coefficient).
_CAUCHY_POWERS = {"ne_a": 0, "ne_b_um2": 1, "ne_c_um4": 2}


def _cauchy_slopes(names: Sequence[str], wavelengths: Sequence[float]) -> np.ndarray:
    """``d (n_e - n_o)(lambda_i) / d parameter j`` for the fitted ``names`` (0 for a parameter that is not a Cauchy
    coefficient of ``n_e``): the birefringence at a wavelength is affine in those coefficients, and no other parameter
    (a temperature shift adds a constant) enters it."""

    return np.array([[0.0 if n not in _CAUCHY_POWERS else (w * 1e-3) ** (-2 * _CAUCHY_POWERS[n]) for n in names]
                     for w in wavelengths], dtype=float).reshape(len(wavelengths), len(names))


class _Solver:
    """The least-squares solve of :func:`fit_stroke` and :func:`~os_optics_lc.calibrate.fit_cell` (module docstring,
    *Admissible steps*), in the fitted parameters ``x`` (``scales``: one scale step of each).

    * ``residuals(x)``: the residual vector (``size`` entries), called at admissible points only.
    * ``lower`` / ``upper``: box bounds (the solver's own ``bounds``).
    * ``check(x)``: ``None`` where the model admits ``x`` (within the box), else the reason it does not:
      ``_BIREFRINGENCE`` where ``n_e <= n_o`` at a limit wavelength, any other text for another limit (a cell the
      library refuses). A trial point it refuses gets ``REJECTED_STEP_RESIDUAL_RAD`` and is counted in ``rejected``
      (by reason in ``rejected_by``), so the trust region shrinks instead of the fit aborting.
    * ``slopes`` (limits x parameters) and ``birefringence(x)`` (per limit): the birefringence at each limit, affine in
      the Cauchy coefficients (``slopes``' nonzero columns). After a solve that rejected birefringence steps the limit
      closest to its end point becomes a solver bound of the next solve, and so on (module docstring).

    The Jacobian (:meth:`jacobian`) is scipy's forward difference ("2-point"), its step flipped towards the admissible
    side (and halved if need be) where scipy's leaves the box or the admissible region; where scipy's is admissible
    it is scipy's, bit for bit."""

    def __init__(self, residuals, size, scales, lower, upper, check, slopes, birefringence):
        self.residuals, self.size, self.check, self.birefringence = residuals, int(size), check, birefringence
        self.scales = np.asarray(scales, dtype=float)
        self.lower, self.upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        self.slopes = np.asarray(slopes, dtype=float)
        self.cauchy = np.array([j for j in range(len(self.scales)) if np.any(self.slopes[:, j] != 0)], dtype=int)
        self.rejected = 0
        self.rejected_by: dict[str, int] = {}

    def admissible(self, x: np.ndarray) -> bool:
        return bool(np.all(x >= self.lower) and np.all(x <= self.upper)) and self.check(x) is None

    def trial_residuals(self, x: np.ndarray) -> np.ndarray:
        reason = self.check(x)
        if reason is not None:
            self.rejected += 1
            self.rejected_by[reason] = self.rejected_by.get(reason, 0) + 1
            return np.full(self.size, REJECTED_STEP_RESIDUAL_RAD)
        return self.residuals(x)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        # scipy's forward difference ("2-point": step sqrt(eps) * max(1, |x|) along sign(x), flipped at a bound), with
        # one change: a step that leaves the admissible region (n_e <= n_o at a data wavelength, or another limit) is
        # flipped towards the admissible side (and halved if need be), so no difference meets the rejected-step
        # residual and no probe is counted as a rejected step. Where the scipy step is admissible this is scipy's
        # Jacobian, bit for bit. The solver asks for it only at accepted (admissible) points.
        x = np.asarray(x, dtype=float)
        f0 = self.residuals(x)
        step = _FORWARD_STEP * np.where(x >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(x))
        step = np.where(x + step < self.lower, -step, step)
        step = np.where(x + step > self.upper, -step, step)
        columns = []
        for j in range(len(x)):
            for h in (step[j] * 0.5**k * sign for k in range(64) for sign in (1.0, -1.0)):
                probe = x.copy()
                probe[j] = x[j] + h
                if probe[j] != x[j] and self.admissible(probe):
                    break
            else:  # unreachable: an admissible point has an admissible neighbourhood
                raise RuntimeError("no admissible finite-difference step")
            columns.append((self.residuals(probe) - f0) / (probe[j] - x[j]))
        return np.array(columns).T

    def _rejected_birefringence(self) -> int:
        return self.rejected_by.get(_BIREFRINGENCE, 0)

    def solve(self, start: np.ndarray, bounded: list[int]):
        # A least-squares solve from ``start`` in which the birefringence at the limits ``bounded`` is a solver
        # variable bounded below by ``LIMIT_MARGIN`` (just above n_e = n_o): the fitted Cauchy coefficients, in scale
        # steps, are mapped linearly to those birefringences (per unit of their gradient) and an orthonormal basis of
        # the rest. With nothing bounded this is the solve in the fitted parameters themselves.
        # Conditioning: with one bound ``transform`` is orthogonal (a unit normal and an orthonormal basis of its
        # complement; condition number 1). With two or more its condition number is about 1 / the angle between their
        # normals, large only for data wavelengths a fraction of a nanometre apart (for the three Cauchy coefficients
        # at 450 nm about 8e2 at 1 nm, 8e3 at 0.1 nm, 8e4 at 0.01 nm), where the rounding of ``to_x`` reaches
        # ``LIMIT_MARGIN`` (about 1e-12 in birefringence at 0.01 nm). A point the rounding takes across the limit is a
        # rejected step like any other, and the caller keeps such a solve only if its end point is admissible and fits
        # no worse, so the fit stays admissible either way.
        scales, lower, upper, cauchy, slopes = self.scales, self.lower, self.upper, self.cauchy, self.slopes
        if not bounded:
            result = least_squares(
                self.trial_residuals, start, jac=self.jacobian, x_scale=scales, bounds=(lower, upper), xtol=1e-14,
                ftol=1e-14, gtol=1e-14,
            )
            return result, result.x
        k, s_c = len(bounded), scales[cauchy]
        normals = slopes[np.ix_(bounded, cauchy)] * s_c
        norms = np.linalg.norm(normals, axis=1)
        normals = normals / norms[:, None]
        transform = np.vstack([normals, np.linalg.svd(normals)[2][k:]])
        inverse = np.linalg.inv(transform)
        shift = np.zeros(len(cauchy))
        shift[:k] = (self.birefringence(start)[bounded] - slopes[bounded] @ start) / norms

        def to_x(w: np.ndarray) -> np.ndarray:
            x = np.array(w, dtype=float)
            x[cauchy] = s_c * (inverse @ (w[cauchy] - shift))
            return x

        chain = np.eye(len(scales))
        chain[np.ix_(cauchy, cauchy)] = s_c[:, None] * inverse
        w0 = np.array(start, dtype=float)
        w0[cauchy] = transform @ (start[cauchy] / s_c) + shift
        w_lower, w_upper, w_scale = lower.copy(), upper.copy(), scales.copy()
        w_lower[cauchy] = np.r_[LIMIT_MARGIN / norms, np.full(len(cauchy) - k, -np.inf)]
        w_upper[cauchy] = np.inf
        w_scale[cauchy] = 1.0
        w0 = np.maximum(w0, w_lower)
        result = least_squares(
            lambda w: self.trial_residuals(to_x(w)), w0, jac=lambda w: self.jacobian(to_x(w)) @ chain,
            x_scale=w_scale, bounds=(w_lower, w_upper), xtol=1e-14, ftol=1e-14, gtol=1e-14,
        )
        return result, to_x(result.x)

    def run(self, x0: np.ndarray):
        """The fit from ``x0``: ``(result, x_fit, evaluations)``. A trust-region solve cannot slide along n_e = n_o:
        every step across it is rejected and the trust region shrinks to nothing short of the constrained optimum. When
        a solve rejected birefringence steps, the limit closest to its end point (in scale steps) becomes a bound of
        the next solve, from that point, until a solve rejects none or every independent limit is a bound. A solve
        without such rejected steps (every fit that never meets the limit) is final."""

        bounded: list[int] = []
        before = self._rejected_birefringence()
        result, x_fit = self.solve(x0, [])
        evaluations = int(result.nfev)
        cauchy = self.cauchy
        rows = self.slopes[:, cauchy] * self.scales[cauchy]  # birefringence per scale step of each Cauchy coefficient
        while self._rejected_birefringence() > before and len(bounded) < len(cauchy):
            distance = self.birefringence(x_fit) / np.linalg.norm(rows, axis=1)
            candidates = [i for i in np.argsort(distance, kind="stable") if i not in bounded
                          and np.linalg.matrix_rank(rows[bounded + [i]]) == len(bounded) + 1]
            if not candidates:
                break
            bounded = bounded + [int(candidates[0])]
            before = self._rejected_birefringence()
            trial, x_trial = self.solve(x_fit, bounded)
            evaluations += int(trial.nfev)
            if not (self.admissible(x_trial) and trial.cost <= result.cost):
                break
            result, x_fit = trial, x_trial
        return result, x_fit, evaluations


def _branch_stroke(cell: Cell, wavelength_nm: float, first, last, n_z: int, tol: float,
                   directors: dict | None = None) -> tuple[float, bool]:
    """The Berreman stroke from the first to the last drive level (each ``(voltage, director)``) on the branch a
    :func:`~os_optics_lc.lookup_table` of those two levels chooses (:class:`~os_optics_lc.LookupTable`, *Branch*): each
    end's :func:`reflect` phase plus the whole turns that put it on one branch continuous in voltage, and whether that
    branch was resolved (``False``: the per-level branches of :func:`reflect`, as before). ``directors``: the
    sampling's solved directors, shared across the evaluations of one fit (``_Branch.directors``)."""

    branch = _Branch(cell, float(wavelength_nm), Incident(), "berreman", n_z, tol, directors=directors)
    points = [branch.point(float(v), d) for v, d in (first, last)]
    turns, _ = branch.turns(points)
    phases = [p.phase + 2 * math.pi * t for p, t in zip(points, turns)]
    return phases[1] - phases[0], branch.modulated != "unresolved"


@_one_warning_per_call
def fit_stroke(
    cell: Cell,
    drive: DriveMap,
    data: Sequence[tuple[float, float]],
    *,
    fit: Sequence[str] = ("ne_a", "ne_b_um2"),
    method: Method = "jones",
    stroke_uncertainty_rad: float = DEFAULT_STROKE_UNCERTAINTY_RAD,
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> StrokeFit:
    """Least-squares fit of ``fit`` (names in ``PARAMETER_SCALES``) so that the strokes of ``cell`` driven by ``drive``
    match ``data`` = ``[(wavelength_nm, stroke_rad), ...]`` (strokes as positive magnitudes). The cell's values are the
    starting point; the director states at the first and last drive voltages are solved once (they depend on neither
    the gap nor the optical indices). ``stroke_uncertainty_rad`` only sets the identifiability statement.

    With ``method="berreman"`` each modelled stroke is taken on the phase branch that a two-level
    :func:`~os_optics_lc.lookup_table` chooses (continuous in voltage where its phase checks succeed), not on each
    end level's own :func:`~os_optics_lc.reflect` branch, which behind a strong absorber or a thin metal front can be
    whole turns off. That reflects, for every evaluated cell and wavelength, the voltages the table's check samples (18
    to 40 per wavelength in the absorber examples, potentially more for determinant continuation). Directors are
    solved once per fit. The reduced profile depends on neither the gap nor the optical indices, so a later
    evaluation reuses a director the sampling met before, bit for bit. In the absorber examples a first evaluation
    costs about 30 to 60 times the two end levels' reflections (31 to 58 times, measured on two
    machines), a later one about two thirds of that (a two-parameter fit at three wavelengths behind the tests' strong
    absorber: 7.4 s, against 14.8 s without the reuse); a small fit takes seconds. Where continuation fails, the ends keep
    :func:`~os_optics_lc.reflect`'s branches and the statement says so. The Jones strokes are unchanged."""

    if not (math.isfinite(stroke_uncertainty_rad) and stroke_uncertainty_rad > 0):
        raise ValueError("stroke_uncertainty_rad is positive")
    names = tuple(dict.fromkeys(fit))
    if not names or any(n not in PARAMETER_SCALES for n in names):
        raise ValueError(f"fit names parameters among {sorted(PARAMETER_SCALES)}")
    pairs = [(float(w), float(s)) for w, s in data]
    if not pairs or any(not (math.isfinite(w) and w > 0 and math.isfinite(s) and s > 0) for w, s in pairs):
        raise ValueError("data holds (wavelength_nm > 0, stroke_rad > 0) pairs")
    wavelengths = np.array([w for w, _ in pairs])
    strokes = np.array([s for _, s in pairs])
    for w in wavelengths:
        cell.material.indices(w)  # the starting point is a valid cell at every data wavelength (ValueError otherwise)
    low = solve_director(cell, drive.voltages_v[0], n_z=n_z, tol=tol)
    high = solve_director(cell, drive.voltages_v[-1], n_z=n_z, tol=tol, initial=None)
    initial = {
        "gap_um": cell.gap_um,
        "ne_a": cell.material.n_e.a,
        "ne_b_um2": cell.material.n_e.b_um2,
        "ne_c_um4": cell.material.n_e.c_um4,
    }
    x0 = np.array([initial[n] for n in names])
    scales = np.array([PARAMETER_SCALES[n] for n in names])

    unresolved: set[float] = set()  # data wavelengths where a Berreman stroke kept reflect()'s per-level branches
    # the directors the Berreman branch sampling solves: the fit changes only the gap and the optical indices, on which
    # the reduced profile does not depend, so each (voltage, seed) is solved once per fit, not once per evaluation
    directors: dict = {}

    def model(x: np.ndarray) -> np.ndarray:
        trial = _with_parameters(cell, dict(zip(names, x)))
        lo, hi = low.with_gap(trial.gap_um), high.with_gap(trial.gap_um)
        out = []
        for w in wavelengths:
            if method == "berreman":
                stroke, resolved = _branch_stroke(trial, w, (drive.voltages_v[0], lo), (drive.voltages_v[-1], hi),
                                                  n_z, tol, directors)
                if not resolved:
                    unresolved.add(float(w))
                out.append(abs(stroke))
                continue
            a = reflect(trial, w, director=lo, method=method).phase_rad
            b = reflect(trial, w, director=hi, method=method).phase_rad
            out.append(abs(b - a))
        return np.array(out)

    def birefringence(x: np.ndarray) -> np.ndarray:
        material = _with_parameters(cell, dict(zip(names, x))).material
        return np.array([material.n_e.index(w) - material.n_o.index(w) for w in wavelengths])

    def check(x: np.ndarray) -> str | None:
        # A trial step that closes the birefringence at a data wavelength (noisy strokes near zero can ask for it) is
        # outside the model: the solver rejects it rather than the fit aborting.
        return None if _admissible(_with_parameters(cell, dict(zip(names, x))), wavelengths) else _BIREFRINGENCE

    lower = np.where(np.array(names) == "gap_um", 1e-3, -np.inf)
    slopes = _cauchy_slopes(names, wavelengths)
    solver = _Solver(lambda x: model(x) - strokes, len(strokes), scales, lower, np.full(len(names), np.inf), check,
                     slopes, birefringence)
    result, x_fit, evaluations = solver.run(x0)
    rejected, jacobian = solver.rejected, solver.jacobian
    fitted = dict(zip(names, (float(v) for v in x_fit)))
    final_cell = _with_parameters(cell, fitted)
    model_strokes = model(x_fit)
    residuals = model_strokes - strokes
    jac = jacobian(x_fit) * scales
    _, sing, vt = np.linalg.svd(jac, full_matrices=True)
    sing_all = np.zeros(len(names))
    sing_all[: len(sing)] = sing
    with np.errstate(divide="ignore"):
        uncertainties = np.where(sing_all > 0, stroke_uncertainty_rad / np.where(sing_all > 0, sing_all, 1.0), np.inf)
    determined = [i for i in range(len(names)) if uncertainties[i] <= 1.0]
    constrained = tuple(_combination(vt[i], names) for i in determined)
    unconstrained = tuple(_combination(vt[i], names) for i in range(len(names)) if i not in determined)
    dof = len(strokes) - len(determined)

    def band(name: str) -> str:
        return {"gap_um": "the cell gap", "ne_a": "n_e Cauchy a", "ne_b_um2": "n_e Cauchy b",
                "ne_c_um4": "n_e Cauchy c"}[name]

    lines = [
        f"Fitted {', '.join(band(n) for n in names)} to {len(strokes)} full-stroke phase(s) between "
        f"{drive.voltages_v[0]:g} V and {drive.voltages_v[-1]:g} V ({method}, normal incidence).",
        f"The data constrain {len(determined)} parameter combination(s); degrees of freedom left: {dof}.",
    ]
    if unconstrained:
        lines.append(
            f"Not constrained to one scale step by strokes known to {stroke_uncertainty_rad:g} rad (the returned "
            "values are one point of a valley of equal fits; fix the gap or the birefringence): "
            + "; ".join(unconstrained) + "."
        )
    if rejected:
        margin = min(final_cell.material.birefringence(w) for w in wavelengths)
        lines.append(
            f"{rejected} trial step(s) that closed the birefringence (n_e <= n_o at a data wavelength) were rejected; "
            f"the fitted birefringence is {margin:.3g} at its smallest over the data wavelengths: near 0, the strokes "
            "ask for less birefringence than a nematic of positive optical anisotropy has there."
        )
    # The linearized one-sigma reach of the birefringence at each data wavelength (constrained combinations only).
    fitted_birefringence = birefringence(x_fit)
    reach = np.sqrt(sum((uncertainties[i] * (slopes * scales) @ vt[i]) ** 2 for i in determined)) \
        if determined else np.zeros(len(wavelengths))
    near = [i for i in range(len(wavelengths)) if fitted_birefringence[i] <= reach[i]]
    if near:
        where = ", ".join(f"{wavelengths[i]:g} nm ({fitted_birefringence[i]:.3g}, one sigma {reach[i]:.2g})"
                          for i in near)
        lines.append(
            "The fitted birefringence is within its linearized one-sigma uncertainty of the limit n_e = n_o at "
            f"{where}: the model (a nematic of positive optical anisotropy) admits no less birefringence there, so the "
            "uncertainties of the combinations that change it are cut off by the limit, one-sided where the fit ends "
            "on it (they reach only towards more birefringence), not symmetric one-sigma intervals."
        )
    if unresolved:
        lines.append(
            "With method='berreman' the stroke's phase branch was not resolved at "
            f"{', '.join(f'{w:g}' for w in sorted(unresolved))} nm for some evaluated cell (lookup_table, *Branch*: "
            "unverified continuation between the end levels, e.g. near critical coupling), so there each end level "
            "kept reflect()'s per-level branch and the stroke can be whole turns off."
        )
    if "gap_um" in names and len(names) > 1:
        lines.append(
            "Fitting the gap together with the birefringence separates them only through second-order effects "
            "(the dispersion shape, n_eff nonlinearity, interface ripple)."
        )
    lines.append(
        "Strokes fix the retardance dispersion d * delta_n(lambda) at the measured wavelengths only. They do not "
        "constrain n_o, K11, K33, eps_par, eps_perp, the pretilt or the drive curve between its end levels (declared "
        "values are used); extrapolation beyond the measured wavelengths follows the Cauchy form."
    )
    return StrokeFit(
        parameters=fitted,
        initial={n: initial[n] for n in names},
        cell=final_cell,
        wavelengths_nm=wavelengths,
        data_rad=strokes,
        model_rad=model_strokes,
        residuals_rad=residuals,
        rms_rad=float(np.sqrt(np.mean(residuals**2))),
        singular_values=sing_all,
        uncertainties=uncertainties,
        constrained=constrained,
        unconstrained=unconstrained,
        degrees_of_freedom=dof,
        success=bool(result.success),
        evaluations=evaluations,
        statement=" ".join(lines),
    )
