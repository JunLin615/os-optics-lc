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
trust region shrinks instead of the fit aborting; the statement then counts the rejected steps and states the smallest
fitted birefringence.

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

from .cell import Cauchy, Cell, DriveMap
from .director import DEFAULT_N_Z, DEFAULT_TOL, solve_director
from .optics import Method, reflect

#: Fittable parameters and the scale a unit step of each means (for the scaled Jacobian and the solver).
PARAMETER_SCALES = {"gap_um": 0.1, "ne_a": 0.01, "ne_b_um2": 0.001, "ne_c_um4": 0.0001}
#: Default one-sigma uncertainty of a stroke (rad): a datasheet stroke quoted to 0.01 pi.
DEFAULT_STROKE_UNCERTAINTY_RAD = 0.02
#: Residual (rad, per datum) the solver is given for a trial step whose indices the library refuses at a data
#: wavelength (``n_e <= n_o``): far above any stroke misfit, so the trust region rejects the step and shrinks.
REJECTED_STEP_RESIDUAL_RAD = 1e6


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


def _combination(vector: np.ndarray, names: Sequence[str]) -> str:
    vector = vector / np.max(np.abs(vector))
    terms = [f"{v:+.3f} x ({n} / {PARAMETER_SCALES[n]:g})" for v, n in zip(vector, names) if abs(v) > 1e-3]
    return " ".join(terms)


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
    the gap nor the optical indices). ``stroke_uncertainty_rad`` only sets the identifiability statement."""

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

    def model(x: np.ndarray) -> np.ndarray:
        trial = _with_parameters(cell, dict(zip(names, x)))
        lo, hi = low.with_gap(trial.gap_um), high.with_gap(trial.gap_um)
        out = []
        for w in wavelengths:
            a = reflect(trial, w, director=lo, method=method).phase_rad
            b = reflect(trial, w, director=hi, method=method).phase_rad
            out.append(abs(b - a))
        return np.array(out)

    rejected = 0

    def residuals(x: np.ndarray) -> np.ndarray:
        # A trial step that closes the birefringence at a data wavelength (noisy strokes near zero can ask for it) is
        # outside the model: the solver rejects it rather than the fit aborting.
        nonlocal rejected
        if not _admissible(_with_parameters(cell, dict(zip(names, x))), wavelengths):
            rejected += 1
            return np.full(len(strokes), REJECTED_STEP_RESIDUAL_RAD)
        return model(x) - strokes

    lower = np.where(np.array(names) == "gap_um", 1e-3, -np.inf)
    result = least_squares(
        residuals, x0, x_scale=scales, bounds=(lower, np.inf), xtol=1e-14, ftol=1e-14, gtol=1e-14,
    )
    fitted = dict(zip(names, (float(v) for v in result.x)))
    final_cell = _with_parameters(cell, fitted)
    model_strokes = model(result.x)
    residuals = model_strokes - strokes
    jac = np.asarray(result.jac) * scales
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
        evaluations=int(result.nfev),
        statement=" ".join(lines),
    )
