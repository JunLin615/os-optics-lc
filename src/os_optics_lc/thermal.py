"""Temperature dependence of a cell: a declared, linearised thermal model and the phase-versus-temperature slope.

A :class:`Cell` is isothermal: its material and gap hold at one temperature. :class:`Thermal` declares how they change
near a reference temperature ``reference_c`` (deg C), to first order:

* indices: ``n_o(T) = n_o(lambda) + dn_o_dt (T - T0)`` and the same for ``n_e`` (a shift of the Cauchy constant term,
  the same at every wavelength);
* elastic constants: ``K(T) = K (1 + dk11_rel_dt (T - T0))`` (relative per kelvin), the same for ``K33``;
* permittivities: ``eps(T) = eps + deps_par_dt (T - T0)`` (absolute per kelvin), the same for ``eps_perp``;
* gap: ``d(T) = d (1 + gap_expansion_dt (T - T0))``.

All coefficients default to 0, so a thermal model changes only what it declares. The model is a linearisation: it
holds only within the declared ``valid_c`` range (default: 10 K either side of the reference), which
:func:`at_temperature` enforces. Far from the clearing point the order parameter, and with it the birefringence, the
elastic constants and the dielectric anisotropy, vary slowly enough for this; near the clearing point they do not, and
a narrower range is needed. There is no heat transport: the whole cell is at one temperature, with no thermal lensing
and no self-heating from absorbed light.

The incident medium. A cell with ``incident_index=None`` (the default) is index-matched to the ordinary index: an
ideal anti-reflection cover. The shifted cell keeps that idealisation, so its incident medium is matched to
``n_o(T)`` and follows the liquid crystal's ``dn_o_dt``: the ordinary wave still meets no interface (so, at normal
incidence, the orthogonal axis; at oblique incidence its wave is in general not purely ordinary), and an oblique
``polar_deg`` is the angle in a medium whose index has moved by ``dn_o_dt (T - T0)``, so the tangential wavenumber
moves by ``dn_o_dt (T - T0) / n_o`` (below ``1e-3`` over 10 K for ``|dn_o_dt|`` up to ``1e-4`` per K). A cell that
declares ``incident_index`` keeps that index at every temperature. Declare it to hold the incident medium fixed, as
for a cover glass, whose index changes with temperature far less than a liquid crystal's.

The optical anisotropy. The library models a nematic of positive optical anisotropy (``n_e > n_o``): an ECB cell's phase
then falls with voltage and a VA cell's rises. A linearised ``dn_e_dt - dn_o_dt`` that closes the
birefringence within ``valid_c`` takes the model past the clearing point, where it does not hold: the indices of such a
cell are refused at the wavelength they are evaluated at (:meth:`~os_optics_lc.cell.Material.indices`), as a declared
material's are, just as a dielectric anisotropy that changes sign is refused by :class:`Cell`.

The os-optics engine evaluates the materials of a native Project at its environment's ``temperature_c`` (air at 20 C
by default, ``PropagationEnvironmentV1``). :func:`os_optics_lc.engine.to_phase_response` and
:func:`~os_optics_lc.engine.to_modulator_model` take ``thermal=`` and ``temperature_c=`` so a modulator table can be
computed at that same temperature; the table's ``source`` states it.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from .cell import Cauchy, Cell, DriveMap, _one_warning_per_call
from .device import lookup_table
from .director import DEFAULT_N_Z, DEFAULT_TOL
from .optics import Incident, Method

#: Default half width (K) of the range a thermal model is valid in, about its reference temperature.
DEFAULT_VALID_HALF_WIDTH_K = 10.0


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class Thermal:
    """A linearised thermal model of a cell about ``reference_c`` (deg C); see the module docstring. ``valid_c`` is the
    ``(low, high)`` temperature range (deg C) the coefficients are declared for (default: ``reference_c`` +- 10 K)."""

    reference_c: float
    dn_o_dt: float = 0.0
    dn_e_dt: float = 0.0
    dk11_rel_dt: float = 0.0
    dk33_rel_dt: float = 0.0
    deps_par_dt: float = 0.0
    deps_perp_dt: float = 0.0
    gap_expansion_dt: float = 0.0
    valid_c: tuple[float, float] | None = None
    name: str = "linear thermal model"

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            if f.name not in ("valid_c", "name"):
                object.__setattr__(self, f.name, _finite(f.name, getattr(self, f.name)))
        if self.valid_c is None:
            half = DEFAULT_VALID_HALF_WIDTH_K
            object.__setattr__(self, "valid_c", (self.reference_c - half, self.reference_c + half))
        low, high = (_finite("valid_c", v) for v in self.valid_c)
        if not low <= self.reference_c <= high:
            raise ValueError("valid_c is a (low, high) range that holds reference_c")
        object.__setattr__(self, "valid_c", (low, high))


def at_temperature(cell: Cell, thermal: Thermal, temperature_c: float) -> Cell:
    """``cell`` at ``temperature_c`` (deg C) under ``thermal``: a plain :class:`Cell` with the shifted indices, elastic
    constants, permittivities and gap. At ``thermal.reference_c`` it equals ``cell`` exactly. A ``thermal`` that is not
    a :class:`Thermal`, a temperature outside ``thermal.valid_c``, or a shifted cell that is not a valid cell of its
    mode (for example a dielectric anisotropy that changes sign) raises ``ValueError``. The indices depend on the
    wavelength, so a birefringence the shift closes (``n_e <= n_o``) is refused where they are evaluated, at that
    wavelength (module docstring). The incident medium keeps the cell's declaration: index-matched to ``n_o(T)`` when
    ``incident_index`` is ``None``, else the declared index."""

    if not isinstance(thermal, Thermal):
        raise ValueError(f"thermal is a Thermal model, not {type(thermal).__name__}")
    t = _finite("temperature_c", temperature_c)
    low, high = thermal.valid_c
    if not low <= t <= high:
        raise ValueError(f"temperature_c {t:g} C lies outside the thermal model's valid range {low:g} .. {high:g} C")
    dt = t - thermal.reference_c
    if dt == 0:
        return cell
    m = cell.material
    material = dataclasses.replace(
        m,
        n_o=Cauchy(m.n_o.a + thermal.dn_o_dt * dt, m.n_o.b_um2, m.n_o.c_um4),
        n_e=Cauchy(m.n_e.a + thermal.dn_e_dt * dt, m.n_e.b_um2, m.n_e.c_um4),
        k11_pn=m.k11_pn * (1 + thermal.dk11_rel_dt * dt),
        k33_pn=m.k33_pn * (1 + thermal.dk33_rel_dt * dt),
        eps_par=m.eps_par + thermal.deps_par_dt * dt,
        eps_perp=m.eps_perp + thermal.deps_perp_dt * dt,
    )
    return dataclasses.replace(cell, material=material, gap_um=cell.gap_um * (1 + thermal.gap_expansion_dt * dt))


@dataclass(frozen=True)
class TemperatureSensitivity:
    """Per-level phases at ``temperature_c`` and their slopes (rad/K), from a central difference of ``step_k`` either
    side. ``retardance_rad`` / ``retardance_slope_rad_per_k`` are the engine table's phase (``reference="ORTHOGONAL"``);
    ``phase_rad`` / ``phase_slope_rad_per_k`` the full round-trip phase of the modulated axis;
    ``amplitude_slope_per_k`` the slope of ``|R_aa|``. Arrays are indexed like ``levels``."""

    temperature_c: float
    step_k: float
    wavelength_nm: float
    levels: np.ndarray
    retardance_rad: np.ndarray
    retardance_slope_rad_per_k: np.ndarray
    phase_rad: np.ndarray
    phase_slope_rad_per_k: np.ndarray
    amplitude_slope_per_k: np.ndarray
    sampling: dict = field(default_factory=dict)

    def pattern_slope_rad_per_k(self, pattern: np.ndarray) -> np.ndarray:
        """The retardance slope (rad/K) of each pixel of a ``[row][column]`` array of drive levels."""

        pattern = np.asarray(pattern)
        if pattern.size and (not np.issubdtype(pattern.dtype, np.integer)):
            raise ValueError("a level pattern holds integers")
        pos = np.searchsorted(self.levels, pattern)
        pos = np.clip(pos, 0, len(self.levels) - 1)
        if not np.all(self.levels[pos] == pattern):
            raise ValueError("the pattern holds levels this sensitivity does not")
        return self.retardance_slope_rad_per_k[pos]


@_one_warning_per_call
def temperature_sensitivity(
    cell: Cell,
    thermal: Thermal,
    drive: DriveMap,
    wavelength_nm: float,
    temperature_c: float,
    *,
    step_k: float = 0.5,
    levels=None,
    incident: Incident | None = None,
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> TemperatureSensitivity:
    """Phases of every requested level of ``drive`` at ``temperature_c`` and their temperature slopes, by a central
    difference at ``temperature_c +- step_k`` (both inside ``thermal.valid_c``). The difference is exact for a phase
    linear in temperature and has an error of order ``step_k**2`` otherwise."""

    h = _finite("step_k", step_k)
    if h <= 0:
        raise ValueError("step_k must be positive")
    kwargs = dict(levels=levels, incident=incident, method=method, n_z=n_z, tol=tol)
    mid = lookup_table(at_temperature(cell, thermal, temperature_c), drive, wavelength_nm, **kwargs)
    low = lookup_table(at_temperature(cell, thermal, temperature_c - h), drive, wavelength_nm, **kwargs)
    high = lookup_table(at_temperature(cell, thermal, temperature_c + h), drive, wavelength_nm, **kwargs)
    return TemperatureSensitivity(
        temperature_c=float(temperature_c),
        step_k=h,
        wavelength_nm=mid.wavelength_nm,
        levels=mid.levels,
        retardance_rad=mid.retardance_rad,
        retardance_slope_rad_per_k=(high.retardance_rad - low.retardance_rad) / (2 * h),
        phase_rad=mid.phase_rad,
        phase_slope_rad_per_k=(high.phase_rad - low.phase_rad) / (2 * h),
        amplitude_slope_per_k=(high.amplitude - low.amplitude) / (2 * h),
        sampling={**mid.sampling, "thermal_model": thermal.name, "reference_c": thermal.reference_c,
                  "difference": "central"},
    )
