"""Materials, cells and drive maps: the declared inputs of every calculation.

Units are in the field names (``_um``, ``_nm``, ``_pn``, ``_deg``, ``_v``); permittivities are relative. Every object is
an immutable dataclass validated on construction, so a bad input is refused where it is declared (``ValueError``).

Geometry (device frame of the os-optics ``MODULATOR`` model): the cell lies below the reference plane ``z = 0`` (the
active face), +Z is the outward normal and light arrives from +Z. The mirror (pixel electrode) is at the bottom of the
liquid-crystal layer, the optional cover layers sit between the liquid crystal and the reference plane, and the
incident medium fills ``z > 0``. The director lies in the plane spanned by +Z and the in-plane alignment direction
(``alignment_azimuth_deg`` from +X toward +Y): no twist. Its tilt is measured from the substrate plane: an ECB
(homogeneous) cell rests near 0 deg, a VA (vertical) cell near 90 deg.
"""

from __future__ import annotations

import cmath
import contextvars
import functools
import math
import os
import sys
import types
import warnings
from dataclasses import dataclass, field, replace
from typing import Literal, Sequence

import numpy as np

#: Vacuum permittivity (F/m), CODATA 2018 exact-ratio value.
EPSILON_0 = 8.8541878128e-12

CellMode = Literal["ECB", "VA"]


def _checked_level(level: int, count: int) -> int:
    try:
        index = int(level)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid level {level!r}") from exc
    if index != level or not 0 <= index < count:
        raise ValueError(f"level {level!r} is not one of 0 .. {count - 1}")
    return index


def _table_levels(levels: Sequence[int] | np.ndarray | None, count: int) -> np.ndarray:
    if levels is None:
        return np.arange(count)
    values = np.asarray(levels, dtype=object)
    if not values.size:
        raise ValueError("levels is not empty")
    return np.unique(np.array([_checked_level(g, count) for g in values.flat], dtype=np.int64))


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class Cauchy:
    """A Cauchy dispersion ``n(lambda) = a + b / lambda^2 + c / lambda^4`` with ``lambda`` in micrometres."""

    a: float
    b_um2: float = 0.0
    c_um4: float = 0.0

    def __post_init__(self) -> None:
        for name in ("a", "b_um2", "c_um4"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))

    def index(self, wavelength_nm: float) -> float:
        lam = _finite("wavelength_nm", wavelength_nm) * 1e-3
        if lam <= 0:
            raise ValueError("wavelength_nm must be positive")
        lam2 = lam * lam
        return self.a + self.b_um2 / lam2 + self.c_um4 / (lam2 * lam2)


@dataclass(frozen=True)
class Material:
    """A nematic liquid crystal: ordinary and extraordinary refractive indices (Cauchy), splay and bend elastic
    constants ``k11_pn`` / ``k33_pn`` (pN; no twist term is needed for an untwisted cell) and the static relative
    permittivities parallel and perpendicular to the director. ``eps_par > eps_perp`` is positive dielectric anisotropy
    (an ECB cell), ``eps_par < eps_perp`` negative (a VA cell). The optical anisotropy is positive (``n_e > n_o``, a
    calamitic nematic) in both: the indices depend on the wavelength, so :meth:`indices` refuses any other at the
    wavelength it is asked for.

    ``gamma1_pa_s`` (optional, default ``None``) is the rotational viscosity ``gamma_1`` (Pa s) at the temperature the
    other values hold for. Only the temporal model (:mod:`os_optics_lc.temporal`) uses it, and it refuses a material
    without it; every static result ignores it. :func:`~os_optics_lc.at_temperature` keeps it unchanged (the
    declared thermal model has no viscosity coefficient), so declare it at the temperature of use."""

    n_o: Cauchy
    n_e: Cauchy
    k11_pn: float
    k33_pn: float
    eps_par: float
    eps_perp: float
    name: str = "nematic"
    gamma1_pa_s: float | None = None

    def __post_init__(self) -> None:
        for name in ("k11_pn", "k33_pn", "eps_par", "eps_perp"):
            value = _finite(name, getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if self.gamma1_pa_s is not None:
            if _finite("gamma1_pa_s", self.gamma1_pa_s) <= 0:
                raise ValueError("gamma1_pa_s must be positive")
            object.__setattr__(self, "gamma1_pa_s", float(self.gamma1_pa_s))
        if self.eps_par == self.eps_perp:
            raise ValueError("a nematic with eps_par == eps_perp does not couple to the field")

    @property
    def delta_eps(self) -> float:
        return self.eps_par - self.eps_perp

    def indices(self, wavelength_nm: float) -> tuple[float, float]:
        """``(n_o, n_e)`` at the wavelength. ``ValueError`` where an index is not positive, or where ``n_e`` does not
        exceed ``n_o`` (no or negative birefringence: the cell would not modulate as its mode declares; a linear thermal
        model taken past the clearing point gives this)."""

        n_o, n_e = self.n_o.index(wavelength_nm), self.n_e.index(wavelength_nm)
        if n_o <= 0 or n_e <= 0:
            raise ValueError(f"the Cauchy indices are not positive at {wavelength_nm} nm")
        if n_e <= n_o:
            raise ValueError(f"n_e {n_e:.9g} does not exceed n_o {n_o:.9g} at {wavelength_nm} nm: the library models a "
                             "nematic of positive optical anisotropy")
        return n_o, n_e

    def birefringence(self, wavelength_nm: float) -> float:
        n_o, n_e = self.indices(wavelength_nm)
        return n_e - n_o


@dataclass(frozen=True)
class Layer:
    """A plain isotropic layer (a cover glass, an ITO film, an alignment layer) of refractive index ``index`` and
    thickness ``thickness_um``. ``extinction`` is its extinction coefficient ``k`` (default 0, lossless): the complex
    index is ``index + i extinction``, which with the time dependence ``exp(-i omega t)`` absorbs (a wave travelling a
    distance ``t`` keeps ``exp(-2 pi k t / lambda)`` of its field). The values hold at every wavelength (no dispersion).
    The layer is optically active only (no voltage drop is modelled across it)."""

    index: float
    thickness_um: float
    name: str = "layer"
    extinction: float = 0.0

    def __post_init__(self) -> None:
        if _finite("index", self.index) <= 0:
            raise ValueError("a layer's index must be positive")
        if _finite("thickness_um", self.thickness_um) < 0:
            raise ValueError("a layer's thickness_um must not be negative")
        if _finite("extinction", self.extinction) < 0:
            raise ValueError("a layer's extinction must not be negative (a negative k would be gain)")
        object.__setattr__(self, "index", float(self.index))
        object.__setattr__(self, "thickness_um", float(self.thickness_um))
        object.__setattr__(self, "extinction", float(self.extinction) + 0.0)  # + 0.0: -0.0 becomes 0.0

    @property
    def complex_index(self) -> float | complex:
        """``index + i extinction``; the real ``index`` itself for a lossless layer."""

        return self.index if self.extinction == 0 else complex(self.index, self.extinction)


class MirrorDispersionWarning(UserWarning):
    """A declared :class:`Mirror` is used at a wavelength other than its ``wavelength_nm``: its indices are not
    dispersive, so the reflection there is that of the declared values."""


#: The (mirror, wavelength) pairs that have warned in the current call of a public function
#: (:func:`_one_warning_per_call`), so a table warns once per call, not once per level or sample. ``None`` outside one.
_WARNED: contextvars.ContextVar[set | None] = contextvars.ContextVar("os_optics_lc_mirror_warned", default=None)
#: The frame of the first caller outside this package of the outermost decorated call in progress, the one a
#: :class:`MirrorDispersionWarning` is attributed to; ``None`` outside one. A reflection in a fit runs inside scipy's
#: callback, so the first frame outside the package seen from the reflection is scipy's, not the user's.
_CALLER: contextvars.ContextVar[types.FrameType | None] = contextvars.ContextVar("os_optics_lc_mirror_caller",
                                                                                 default=None)
_PACKAGE = os.path.dirname(__file__)


def _outside_package(frame: types.FrameType | None) -> tuple[types.FrameType | None, int]:
    """The first frame from ``frame`` back (``frame`` included) whose code is outside this package, and how many frames
    back it is (``0``: ``frame`` itself)."""

    steps = 0
    while frame is not None and os.path.dirname(frame.f_code.co_filename) == _PACKAGE:
        frame, steps = frame.f_back, steps + 1
    return frame, steps


def _one_warning_per_call(function):
    """Decorate a public function that reflects more than once (a table, a fit, a search): within one call, including
    the calls it makes to other decorated functions, a :class:`MirrorDispersionWarning` is given once per mirror and
    wavelength, and attributed to the outermost decorated call's first caller outside this package."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if _WARNED.get() is not None:
            return function(*args, **kwargs)
        token = _WARNED.set(set())
        caller = _CALLER.set(_outside_package(sys._getframe(1))[0])
        try:
            return function(*args, **kwargs)
        finally:
            _CALLER.reset(caller)
            _WARNED.reset(token)

    return wrapper


def _caller_stacklevel() -> int:
    """The ``stacklevel`` (for a ``warnings.warn`` in the function that calls this) of the caller a warning is
    attributed to: within a decorated call (:func:`_one_warning_per_call`), that call's first caller outside this
    package, whatever frames (a scipy optimizer's) lie between; otherwise the first caller outside this package."""

    frame = sys._getframe(1)
    target = _CALLER.get()
    if target is not None:
        level = 1
        while frame is not None and frame is not target:
            frame, level = frame.f_back, level + 1
        if frame is not None:
            return level
        frame = sys._getframe(1)  # not on this thread's stack (a worker thread that copied the context)
    return 1 + _outside_package(frame)[1]


@dataclass(frozen=True)
class Mirror:
    """A multilayer pixel mirror below the liquid crystal, in place of the scalar ``Cell.mirror_reflectance``: plain
    isotropic ``layers`` (:class:`Layer`, lossless or absorbing; dielectric pairs, a protective or enhancing coat, a
    thin metal), listed from the liquid crystal downward, on a semi-infinite substrate.

    * ``substrate_index`` / ``substrate_extinction``: the substrate's complex index ``n + i k`` (the convention of
      :class:`Layer`): a metal pixel electrode (aluminium near 633 nm is about ``1.4 + 7.6i``), a silicon backplane, a
      glass that carries the light away. ``None`` (default): a perfect electric conductor (the tangential electric
      field vanishes on it), so ``Mirror()`` is the ideal mirror of the default cell and ``Mirror(layers)`` the layers
      on it.

    The reflection follows from the stack itself, its phase included (a metal's is not that of a perfect conductor),
    at every incidence and for each polarization. Light the substrate absorbs or carries away is lost from the
    reflection (:attr:`ReflectionResult.loss_ratio <os_optics_lc.ReflectionResult.loss_ratio>`). The values hold at
    every wavelength (no dispersion): declare them at the wavelength of the table.

    * ``wavelength_nm`` (optional): the wavelength the indices were declared at. When it is given, a reflection at
      another wavelength (:func:`~os_optics_lc.reflect`, a table, :meth:`reflection_coefficient`) warns with
      :class:`MirrorDispersionWarning` (once per call and wavelength, at the caller), since the indices are not
      carried to it. ``None`` (default): not checked.

    ``name`` is a label: it does not change the reflection, and :func:`~os_optics_lc.phase_only_fidelity` compares
    mirrors without it."""

    layers: tuple[Layer, ...] = ()
    substrate_index: float | None = None
    substrate_extinction: float = 0.0
    name: str = "mirror"
    wavelength_nm: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(self.layers))
        if not all(isinstance(layer, Layer) for layer in self.layers):
            raise ValueError("a mirror's layers are Layer objects")
        if _finite("substrate_extinction", self.substrate_extinction) < 0:
            raise ValueError("a mirror's substrate_extinction must not be negative (a negative k would be gain)")
        if self.substrate_index is None:
            if self.substrate_extinction != 0:
                raise ValueError("substrate_extinction needs a substrate_index (None is a perfect conductor)")
        else:
            if _finite("substrate_index", self.substrate_index) <= 0:
                raise ValueError("a mirror's substrate_index must be positive")
            object.__setattr__(self, "substrate_index", float(self.substrate_index))
        # + 0.0: a negative zero becomes 0.0, so N^2 - xi^2 never carries Im = -0 into the substrate's square root
        object.__setattr__(self, "substrate_extinction", float(self.substrate_extinction) + 0.0)
        if self.wavelength_nm is not None:
            if _finite("wavelength_nm", self.wavelength_nm) <= 0:
                raise ValueError("a mirror's wavelength_nm must be positive")
            object.__setattr__(self, "wavelength_nm", float(self.wavelength_nm))

    def _check_wavelength(self, wavelength_nm: float) -> None:
        """Warn (:class:`MirrorDispersionWarning`) when the mirror declares its wavelength and ``wavelength_nm`` is
        another (beyond ``1e-9`` relative): at the first caller outside this package, and within a call of a function
        decorated with :func:`_one_warning_per_call` once per mirror and wavelength."""

        if self.wavelength_nm is None or abs(wavelength_nm - self.wavelength_nm) <= 1e-9 * self.wavelength_nm:
            return
        warned = _WARNED.get()
        if warned is not None:
            key = (self, float(wavelength_nm))
            if key in warned:
                return
            warned.add(key)
        warnings.warn(f"the mirror {self.name!r} was declared at {self.wavelength_nm:.10g} nm and is used at "
                      f"{wavelength_nm:.10g} nm: its indices are not dispersive, so they are taken unchanged "
                      "(declare a mirror per wavelength)", MirrorDispersionWarning, stacklevel=_caller_stacklevel())

    def _physical(self) -> Mirror:
        """This mirror with its own and its layers' names (labels) and its declared wavelength cleared: two mirrors
        that reflect alike compare equal."""

        return Mirror(tuple(replace(layer, name="") for layer in self.layers), self.substrate_index,
                      self.substrate_extinction, "")

    @property
    def substrate_complex_index(self) -> complex | None:
        """``substrate_index + i substrate_extinction``; ``None`` for a perfect conductor."""

        if self.substrate_index is None:
            return None
        return complex(self.substrate_index, self.substrate_extinction)

    def reflection_coefficient(self, wavelength_nm: float, medium_index: float) -> complex:
        """The mirror's reflection coefficient at normal incidence for a plane wave arriving from a lossless isotropic
        medium of index ``medium_index``: the reflected over the incident tangential electric field at the mirror's top
        surface (time dependence ``exp(-i omega t)``; ``-1`` for a bare perfect conductor). ``abs(r) ** 2`` is the
        mirror's power reflectance in that medium. The ``"jones"`` method takes it with the liquid crystal's index
        next to the mirror for each of the two waves."""

        lam = _finite("wavelength_nm", wavelength_nm)
        if lam <= 0:
            raise ValueError("wavelength_nm must be positive")
        self._check_wavelength(lam)
        return self._reflection_coefficient(lam, medium_index)

    def _reflection_coefficient(self, lam: float, medium_index: float) -> complex:
        """:meth:`reflection_coefficient` without the wavelength checks (the reflection paths check once)."""

        n_b = _finite("medium_index", medium_index)
        if n_b <= 0:
            raise ValueError("medium_index must be positive")
        k0 = 2 * math.pi / (lam * 1e-3)
        # (E, eta = Z0 H) tangential at the substrate's surface: a downgoing wave (E, -N E), or E = 0 on a conductor
        n_s = self.substrate_complex_index
        e, eta = (0j, 1 + 0j) if n_s is None else (1 + 0j, -n_s)
        for layer in reversed(self.layers):  # up from the substrate: (E, eta) at a layer's top from its bottom
            n_l, phi = layer.complex_index, k0 * layer.complex_index * layer.thickness_um
            try:
                c, s = cmath.cos(phi), cmath.sin(phi)
            except OverflowError:
                raise ValueError(_MIRROR_RANGE) from None
            e, eta = c * e + 1j * s / n_l * eta, 1j * n_l * s * e + c * eta
            scale = max(abs(e), abs(eta))
            if not math.isfinite(scale):
                raise ValueError(_MIRROR_RANGE)
            e, eta = e / scale, eta / scale
        return complex((n_b * e + eta) / (n_b * e - eta))


_MIRROR_RANGE = ("a mirror layer attenuates the field beyond floating-point range (a thick absorbing layer): "
                 "declare it as the mirror's substrate instead")


@dataclass(frozen=True)
class Cell:
    """A reflective nematic cell.

    * ``mode``: ``"ECB"`` (homogeneous alignment, positive dielectric anisotropy, tilt rises with voltage) or ``"VA"``
      (vertical alignment, negative anisotropy, tilt falls with voltage).
    * ``pretilt_deg``: strong-anchoring tilt from the substrate plane at both boundaries (the same value at the mirror
      and at the top electrode: an untwisted, splay-free rest state). ECB: ``[0, 45)``; VA: ``(45, 90]``.
    * ``alignment_azimuth_deg``: in-plane direction of the director's projection, from +X toward +Y of the device frame:
      the modulated polarization axis.
    * ``mirror_reflectance``: power reflectance of the pixel mirror (a perfect electric conductor scaled by
      ``sqrt(mirror_reflectance)``).
    * ``mirror``: a multilayer mirror (:class:`Mirror`: dielectric or metal layers on a substrate) in place of that
      scalar mirror; ``None`` (default) keeps it. A declared mirror sets the reflection itself, so
      ``mirror_reflectance`` then stays 1 (the normalization of the engine's amplitudes: relative to an ideal mirror,
      with the stack's loss in them).
    * ``cover_layers``: plain isotropic layers (lossless or absorbing) between the liquid crystal and the reference
      plane, listed from the
      reference plane downward.
    * ``incident_index``: index of the incident medium above the reference plane; ``None`` (default) is index-matched to
      the ordinary index at each wavelength (an ideal anti-reflection cover: the ordinary wave meets no interface, so
      at normal incidence the orthogonal axis meets none; at oblique incidence its wave is in general not purely
      ordinary).
    """

    material: Material
    gap_um: float
    mode: CellMode = "ECB"
    pretilt_deg: float = 2.0
    alignment_azimuth_deg: float = 0.0
    mirror_reflectance: float = 1.0
    cover_layers: tuple[Layer, ...] = field(default_factory=tuple)
    incident_index: float | None = None
    mirror: Mirror | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("ECB", "VA"):
            raise ValueError("mode is 'ECB' or 'VA'")
        if _finite("gap_um", self.gap_um) <= 0:
            raise ValueError("gap_um must be positive")
        pretilt = _finite("pretilt_deg", self.pretilt_deg)
        if self.mode == "ECB":
            if self.material.delta_eps <= 0:
                raise ValueError("an ECB cell needs positive dielectric anisotropy (eps_par > eps_perp)")
            if not 0 <= pretilt < 45:
                raise ValueError("an ECB cell's pretilt_deg lies in [0, 45)")
        else:
            if self.material.delta_eps >= 0:
                raise ValueError("a VA cell needs negative dielectric anisotropy (eps_par < eps_perp)")
            if not 45 < pretilt <= 90:
                raise ValueError("a VA cell's pretilt_deg lies in (45, 90]")
        if not 0 < _finite("mirror_reflectance", self.mirror_reflectance) <= 1:
            raise ValueError("mirror_reflectance lies in (0, 1]")
        _finite("alignment_azimuth_deg", self.alignment_azimuth_deg)
        object.__setattr__(self, "cover_layers", tuple(self.cover_layers))
        if not all(isinstance(layer, Layer) for layer in self.cover_layers):
            raise ValueError("cover_layers holds Layer objects")
        if self.mirror is not None:
            if not isinstance(self.mirror, Mirror):
                raise ValueError("mirror is a Mirror (or None: the scalar mirror_reflectance)")
            if self.mirror_reflectance != 1:
                raise ValueError("a declared mirror sets the mirror's reflection: leave mirror_reflectance at 1")
        if self.incident_index is not None and _finite("incident_index", self.incident_index) <= 0:
            raise ValueError("incident_index must be positive")
        for name in ("gap_um", "pretilt_deg", "alignment_azimuth_deg", "mirror_reflectance"):
            object.__setattr__(self, name, float(getattr(self, name)))

    def incident_index_at(self, wavelength_nm: float) -> float:
        if self.incident_index is not None:
            return float(self.incident_index)
        return self.material.indices(wavelength_nm)[0]

    @property
    def threshold_v(self) -> float:
        """The analytic Freedericksz threshold of this mode (exact for zero pretilt from the substrate, ECB, or from
        the normal, VA): ``pi * sqrt(K / (eps0 |delta_eps|))`` with ``K = K11`` (splay, ECB) or ``K33`` (bend, VA)."""

        return freedericksz_threshold_v(self.material, self.mode)


def freedericksz_threshold_v(material: Material, mode: CellMode) -> float:
    """``V_th = pi * sqrt(K / (eps0 * |delta_eps|))``: ``K = K11`` for ECB (splay onset), ``K33`` for VA (bend
    onset). Independent of the cell gap."""

    k = (material.k11_pn if mode == "ECB" else material.k33_pn) * 1e-12
    return math.pi * math.sqrt(k / (EPSILON_0 * abs(material.delta_eps)))


@dataclass(frozen=True)
class DriveMap:
    """Gray level -> RMS drive voltage: entry ``g`` of ``voltages_v`` is the voltage of level ``g`` (levels
    ``0 .. len - 1``). Build with :meth:`linear` (``v_min`` at level 0, ``v_max`` at the last level) or :meth:`table`."""

    voltages_v: tuple[float, ...]
    kind: Literal["LINEAR", "TABLE"] = "TABLE"

    def __post_init__(self) -> None:
        values = tuple(_finite("voltage", v) for v in self.voltages_v)
        if len(values) < 2:
            raise ValueError("a drive map has at least two levels")
        if any(v < 0 for v in values):
            raise ValueError("drive voltages are RMS values: not negative")
        object.__setattr__(self, "voltages_v", values)

    @classmethod
    def linear(cls, levels: int, v_min: float, v_max: float) -> DriveMap:
        if int(levels) != levels or levels < 2:
            raise ValueError("levels is an integer >= 2")
        levels = int(levels)
        return cls(tuple(float(v) for v in np.linspace(float(v_min), float(v_max), levels)), "LINEAR")

    @classmethod
    def table(cls, voltages_v: Sequence[float]) -> DriveMap:
        return cls(tuple(float(v) for v in voltages_v), "TABLE")

    @property
    def levels(self) -> int:
        return len(self.voltages_v)

    def voltage(self, level: int) -> float:
        if int(level) != level or not 0 <= level < self.levels:
            raise ValueError(f"level {level!r} is not one of 0 .. {self.levels - 1}")
        return self.voltages_v[int(level)]
