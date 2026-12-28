"""Polarized reflective round trip through a solved liquid-crystal layer on a mirror.

Conventions (those of the os-optics ``MODULATOR`` model):

* Time dependence ``exp(-i omega t)``: a field that travels a longer optical path gains a *positive* phase
  (propagation factor ``exp(+i k z)``).
* Device frame: the reference plane is ``z = 0`` (the active face; the top of the declared stack), +Z its outward
  normal; light arrives from +Z.
* Jones vectors are the tangential field components ``(E_x, E_y)`` in the device frame at the reference plane. At
  normal incidence they are the ordinary transverse Jones vector; at oblique incidence the tangential projection
  (equal to the transverse vector to second order in the angle).
* Reflection matrices are normalized to an ideal mirror (a perfect electric conductor) placed at the reference plane:
  that mirror gives the identity. A reflected field ``R @ J`` therefore multiplies the field the plain reflection
  would give, exactly as the os-optics modulator response does.
* The modulated axis ``a`` is the in-plane alignment direction (``Cell.alignment_azimuth_deg``); ``b`` is
  perpendicular to it (in-plane, ``a`` turned +90 deg toward +Y).

Methods:

* ``"jones"`` (default): the classical Jones round trip at normal incidence (no internal reflections): the
  extraordinary component accumulates ``2 k0 sum n_eff(tilt) h``, the ordinary ``2 k0 n_o d``; plain cover layers add
  ``2 k0 n t`` to both. A declared multilayer mirror (``Cell.mirror``) multiplies each wave by the stack's own
  normal-incidence reflection seen from the liquid crystal next to it (``n_o``, and ``n_eff`` of the bottom sublayer
  for the extraordinary wave), relative to a perfect conductor. This is the usual device-level LCOS model; it refuses
  oblique incidence.
* ``"berreman"``: an own implementation of the Berreman 4x4 transfer-matrix method (Berreman, J. Opt. Soc.
  Am. 62, 502 (1972)) on the director's midpoint sublayers plus the plain cover layers, with the mirror as a perfect
  electric conductor scaled by ``sqrt(mirror_reflectance)`` in the eigenmode basis of the bottom sublayer. Rigorous
  for a stratified medium at polar angles up to ``MAX_POLAR_DEG`` (80 deg), short of total internal reflection in the
  liquid crystal: includes interface and gradient reflections (Fabry-Perot effects) and the coupling of the eigenmodes
  at oblique incidence. A declared multilayer mirror (``Cell.mirror``) replaces the scaled conductor: the fields its
  stack admits at its top (the substrate's downgoing waves, or a conductor's ``E_t = 0``, carried up through its
  layers by their exact transfer matrices) are the boundary condition below the liquid crystal, so its phase, its
  s / p difference and its loss enter at every angle. A cover layer may carry an evanescent or absorbed wave (a
  low-index layer past its critical angle: frustrated total internal reflection; an absorbing one at any angle): its
  transfer matrix is exact for those too. Interface reflections make the phase ripple with gap and voltage (an
  extraordinary wave meets an index step wherever the declared stack is not matched to it).
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.linalg import expm

from .cell import _MIRROR_RANGE, Cell, Mirror
from .director import DEFAULT_N_Z, DEFAULT_TOL, DirectorProfile, solve_director

Method = Literal["berreman", "jones"]
#: Largest polar angle of incidence accepted (deg).
MAX_POLAR_DEG = 80.0


@dataclass(frozen=True)
class Incident:
    """A plane wave arriving from +Z: tangential Jones vector ``jones`` = ``(E_x, E_y)`` at the reference plane, polar
    angle ``polar_deg`` from the normal, and the azimuth ``azimuth_deg`` (from +X toward +Y) of its tangential wave
    vector. The incoming direction is ``(sin p cos a, sin p sin a, -cos p)``; the specular reflection leaves along
    ``(sin p cos a, sin p sin a, +cos p)``."""

    jones: tuple[complex, complex] = (1.0, 0.0)
    polar_deg: float = 0.0
    azimuth_deg: float = 0.0

    def __post_init__(self) -> None:
        jones = tuple(complex(v) for v in self.jones)
        if len(jones) != 2 or not all(math.isfinite(v.real) and math.isfinite(v.imag) for v in jones):
            raise ValueError("jones is two finite complex numbers")
        if abs(jones[0]) == 0 and abs(jones[1]) == 0:
            raise ValueError("the incident Jones vector is not zero")
        if not 0 <= float(self.polar_deg) <= MAX_POLAR_DEG:
            raise ValueError(f"polar_deg lies in [0, {MAX_POLAR_DEG}]")
        object.__setattr__(self, "jones", jones)
        object.__setattr__(self, "polar_deg", float(self.polar_deg))
        object.__setattr__(self, "azimuth_deg", float(self.azimuth_deg))


@dataclass(frozen=True)
class ReflectionResult:
    """The reflected field of one cell state.

    * ``jones_matrix``: 2x2 reflection matrix (device frame, tangential components, normalized to an ideal mirror at
      the reference plane); ``field = jones_matrix @ incident.jones``.
    * ``phase_rad``: phase of the modulated-axis element ``R_aa`` (unwrapped onto the branch of the WKB estimate of
      the round-trip optical path, so it is the full round-trip phase, e.g. ``2 k0 n_e d`` for an undeformed ECB
      cell); ``orthogonal_phase_rad``: the same for ``R_bb``; ``retardance_rad = phase_rad - orthogonal_phase_rad``.
      The estimate adds ``2 k0 t Re q`` for each cover layer, ``q = sqrt((n + i k)^2 - xi^2)`` its normal wavenumber
      over ``k0``, and a declared multilayer mirror's own phase relative to a perfect conductor: the ordinary wave's
      on its principal branch ``(-pi, pi]``, the extraordinary wave's within ``pi`` of it (a whole-turn convention:
      the light a dielectric mirror sends back has not crossed all its layers). Each phase is rounded to its estimate
      on its own, so behind a thin metal front, a strongly absorbing cover or a high-finesse stack the phases of
      neighbouring voltages can be whole turns apart. A Berreman :func:`~os_optics_lc.lookup_table` puts its levels
      on one branch continuous in voltage where its sampled phase checks succeed (:class:`~os_optics_lc.LookupTable`, *Branch*).
    * ``amplitude`` / ``orthogonal_amplitude``: ``|R_aa|`` / ``|R_bb|``; ``cross_amplitude``: ``max(|R_ab|, |R_ba|)``.
    * ``power_ratio``: reflected / incident power (plane-wave flux through the reference plane).
    * ``stokes``: ``(S0, S1, S2, S3)`` of ``field`` in the device frame, ``S3 = 2 Im(conj(E_x) E_y)`` (``S1 > 0``:
      along X; ``S3 > 0``: ``arg(E_y) - arg(E_x) = +90 deg``, so under ``exp(-i omega t)`` ``E_y`` lags ``E_x`` by a
      quarter period: the field turns from +X to +Y, counterclockwise viewed facing the source, left circular, as
      os-optics ``s3 = +1`` for the reflected wave along +Z); ``azimuth_deg`` / ``ellipticity_deg`` of its
      polarization ellipse (``ellipticity_deg > 0`` with ``S3 > 0``).
    * ``sampling``: method, grid and convergence metadata.
    """

    wavelength_nm: float
    voltage_v: float
    incident: Incident
    jones_matrix: np.ndarray
    field: np.ndarray
    phase_rad: float
    orthogonal_phase_rad: float
    retardance_rad: float
    amplitude: float
    orthogonal_amplitude: float
    cross_amplitude: float
    power_ratio: float
    stokes: np.ndarray
    azimuth_deg: float
    ellipticity_deg: float
    director: DirectorProfile
    sampling: dict = field(default_factory=dict)

    @property
    def loss_ratio(self) -> float:
        """``1 - power_ratio``: the share of the incident power the stack absorbs, its absorbing layers and the mirror
        (``1 - mirror_reflectance`` of what reaches it) together, and a declared mirror's
        (:class:`~os_optics_lc.Mirror`) absorption and what its substrate carries away. Zero for a lossless stack on an
        ideal mirror."""

        return 1.0 - self.power_ratio


def _rotation(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s], [s, c]])


def _dielectric(n_o: float, n_e: float, tilt: np.ndarray, azimuth_rad: float | np.ndarray) -> np.ndarray:
    """Relative optical permittivity tensors ``n_o^2 I + (n_e^2 - n_o^2) n n^T`` of the sublayers (shape (L, 3, 3));
    ``azimuth_rad`` one azimuth, or one per sublayer (a twisted column)."""

    ct, st = np.cos(tilt), np.sin(tilt)
    director = np.stack([ct * np.cos(azimuth_rad), ct * np.sin(azimuth_rad), st], axis=-1)
    eps = (n_e * n_e - n_o * n_o) * director[:, :, None] * director[:, None, :]
    eps += n_o * n_o * np.eye(3)
    return eps


def _berreman_matrix(eps: np.ndarray, xi: float) -> np.ndarray:
    """``Delta`` of ``dPsi/dz = i k0 Delta Psi`` for ``Psi = (E_x, E_y, eta_x, eta_y)`` (``eta = Z0 H``), tangential wave
    vector ``k0 xi`` along x and time dependence ``exp(-i omega t)``."""

    exx, exy, exz = eps[:, 0, 0], eps[:, 0, 1], eps[:, 0, 2]
    eyx, eyy, eyz = eps[:, 1, 0], eps[:, 1, 1], eps[:, 1, 2]
    ezx, ezy, ezz = eps[:, 2, 0], eps[:, 2, 1], eps[:, 2, 2]
    a1, a2, a4 = -ezx / ezz, -ezy / ezz, -xi / ezz
    delta = np.zeros((len(eps), 4, 4), dtype=complex)
    delta[:, 0, 0] = xi * a1
    delta[:, 0, 1] = xi * a2
    delta[:, 0, 3] = 1 + xi * a4
    delta[:, 1, 2] = -1
    delta[:, 2, 0] = -(eyx + eyz * a1)
    delta[:, 2, 1] = xi * xi - eyy - eyz * a2
    delta[:, 2, 3] = -eyz * a4
    delta[:, 3, 0] = exx + exz * a1
    delta[:, 3, 1] = exy + exz * a2
    delta[:, 3, 3] = exz * a4
    return delta


def _isotropic_modes(n: float, xi: float) -> tuple[np.ndarray, np.ndarray]:
    """Columns ``(p, s)`` of the downgoing and upgoing plane waves of an isotropic medium, each normalized to a unit
    tangential field (``E_x' = 1`` for p, ``E_y' = 1`` for s)."""

    q = math.sqrt(n * n - xi * xi)
    down = np.array([[1, 0], [0, 1], [0, q], [-n * n / q, 0]], dtype=complex)
    up = np.array([[1, 0], [0, 1], [0, -q], [n * n / q, 0]], dtype=complex)
    return down, up


def _propagation_index(n: float, k: float, xi: float) -> float:
    """``Re q``, ``q = sqrt((n + i k)^2 - xi^2)`` the principal root (``Im q > 0`` for an absorbing layer): the phase a
    plane wave gains per ``k0`` of depth in an isotropic layer, 0 for an evanescent wave in a lossless layer past its
    critical angle. The lossless propagating case is the real square root itself."""

    if k == 0:
        return math.sqrt(n * n - xi * xi) if xi < n else 0.0
    return cmath.sqrt(complex(n, k) ** 2 - xi * xi).real


def _wkb_phases(eigs: np.ndarray, n_o: float, xi: float, k0: float, h: float) -> tuple[float, float]:
    """Round-trip extraordinary and ordinary phases summed over the sublayers (no reflections): ``k0 h (q_up -
    q_down)`` per mode family. The ordinary pair is the one nearest ``+-sqrt(n_o^2 - xi^2)``."""

    q_o = math.sqrt(n_o * n_o - xi * xi)
    q = np.sort(eigs.real, axis=1)  # two down (negative), two up (positive)
    down, up = q[:, :2], q[:, 2:]
    o_down = np.argmin(np.abs(down + q_o), axis=1)
    o_up = np.argmin(np.abs(up - q_o), axis=1)
    rows = np.arange(len(q))
    e_round = up[rows, 1 - o_up] - down[rows, 1 - o_down]
    o_round = up[rows, o_up] - down[rows, o_down]
    return float(k0 * h * np.sum(e_round)), float(k0 * h * np.sum(o_round))


@dataclass(frozen=True)
class _Branching:
    """What a :func:`~os_optics_lc.lookup_table` needs to choose the branch of a level's two phases (``R_aa``,
    ``R_bb``; :class:`~os_optics_lc.LookupTable`, *Branch*).

    ``winding``: per element, how many times it turns about 0 while the extraordinary round trip alone turns once (an
    extra phase factor ``w = exp(i t)`` on the extraordinary wave reflected by the mirror, ``t`` from 0 to ``2 pi``);
    ``None`` where that is not computed (the Jones round trip, whose phases are their estimates, or a mirror sublayer
    whose two modes are degenerate). With the element the Moebius map ``R(w) = (a0 + a1 w) / (b0 + b1 w)``
    (:func:`_e_sweep`): ``centre``, the centre of the circle it traces, and ``offset``, its phase about it,
    ``angle(R / centre)``; ``slope``, ``a1 / b0``, and ``slope_offset``, ``angle(R / slope)`` (at ``w = 1``);
    ``margin``, ``(log|a1 / a0|, log|b0 / b1|)``, positive where the zero, resp. no pole, lies in ``|w| < 1``;
    ``zero``, the zero ``-a0 / a1`` itself; ``front``, ``a0 / b0`` (the element with the mirror's extraordinary
    reflection removed, ``R(0)``), and ``front_offset``, ``angle(R / front)``; ``estimate``: the round-trip estimates of
    the two phases (:func:`reflect` puts each phase on its branch).
    ``coupling`` (:func:`_coupling`): how far the stack is from splitting exactly into the two probe channels, ``a``
    with the mirror's extraordinary wave and ``b`` with the ordinary one, in the layers and in that mode; 0 where it
    splits (normal incidence, or the director in the plane of incidence and the probes along and across it), NaN where
    not computed. ``denominator_phase`` is the argument of the boundary determinant in a fixed mirror basis."""

    winding: tuple[int, int] | None = None
    centre: tuple[complex, complex] | None = None
    offset: tuple[float, float] | None = None
    slope: tuple[complex, complex] | None = None
    slope_offset: tuple[float, float] | None = None
    margin: tuple[tuple[float, float], tuple[float, float]] | None = None
    zero: tuple[complex, complex] | None = None
    front: tuple[complex, complex] | None = None
    front_offset: tuple[float, float] | None = None
    estimate: tuple[float, float] | None = None
    coupling: tuple[float, float] = (math.nan, math.nan)
    denominator_phase: float = math.nan  # phase of the boundary determinant in a fixed mirror basis


#: The largest coupling (:func:`_coupling`) between the two probe channels with which a table takes the extraordinary
#: and the ordinary wave as decoupled (:class:`~os_optics_lc.LookupTable`, *Branch*), in the layers' Berreman matrices
#: and in the mirror's extraordinary mode. The layers: geometries that decouple exactly give rounding only
#: (``cos(pi/2)`` and the turn into the probe frame: below ``1e-14``), while a director or a probe turned out of the
#: plane of incidence by an angle ``x`` gives about ``x`` times the anisotropy (``x xi^2`` for an isotropic layer), so
#: ``1e-12`` admits misalignments of that order only. The mode: an eigenvector of the bottom sublayer is pure to
#: rounding over the gap between its two eigenvalues, which can be as small as ``1e-9 q_o`` before the mirror sublayer
#: counts as degenerate (and the table claims no regime), so ``1e-6`` is far above that rounding; with the layers
#: decoupled, an impure mode moves ``R_aa`` only through the layers' coupling, so by rounding. A coupling within these
#: converts about ``k0 L |Delta| 1e-12`` of the field per pass (``L`` the stack's thickness: of order ``1e-7`` at most
#: for a stack thinner than a millimetre, metal included), and ``R_aa`` changes only by what converts there and back,
#: its square: even a resonance of finesse ``1e6`` keeps that far below the ``2 pi - BRANCH_STEP_RAD`` an anchor would
#: have to move to alias a turn.
DECOUPLED_TOL = (1e-12, 1e-6)


def _coupling(deltas: np.ndarray, probe_angle_rad: float, e_mode: np.ndarray) -> tuple[float, float]:
    """How far the stack is from splitting into the two probe channels (exactly 0 where it does): the largest, over
    the media's Berreman matrices ``deltas`` (incidence frame, shape (M, 4, 4)), of the entries that couple
    ``(E_a, eta_b)`` with ``(E_b, eta_a)`` once the matrix is written in the probe frame (turned by
    ``probe_angle_rad``), each relative to its matrix's largest entry; and the fraction of the mirror's extraordinary
    mode ``e_mode`` (incidence frame) that lies on the ``b`` channel. Where both vanish every layer, the incident
    medium and the mirror keep ``a`` and ``b`` apart, ``a`` carries the extraordinary wave alone, and the modulated
    element ``R_aa`` is exactly the scalar round trip of :class:`~os_optics_lc.LookupTable`, *Branch*."""

    c, s = math.cos(probe_angle_rad), math.sin(probe_angle_rad)
    turn = np.zeros((4, 4))
    turn[:2, :2] = turn[2:, 2:] = [[c, -s], [s, c]]
    probed = turn.T @ deltas @ turn  # Psi = turn @ (E_a, E_b, eta_a, eta_b)
    a, b = [0, 3], [1, 2]
    cross = np.maximum(np.abs(probed[:, a][:, :, b]).max(axis=(1, 2)), np.abs(probed[:, b][:, :, a]).max(axis=(1, 2)))
    mode = turn.T @ e_mode
    return (float(np.max(cross / np.abs(probed).max(axis=(1, 2)))),
            float(np.linalg.norm(mode[b]) / np.linalg.norm(mode)))


def _decoupled(coupling: tuple[float, float]) -> bool:
    """Whether a :func:`_coupling` is within ``DECOUPLED_TOL`` (False for NaN)."""

    return all(c <= tol for c, tol in zip(coupling, DECOUPLED_TOL))


def _log_ratio(x: complex, y: complex) -> float:
    """``log(|x| / |y|)``, infinite where one of them is 0."""

    if x == 0 or y == 0:
        return math.inf if y == 0 and x != 0 else -math.inf if x == 0 and y != 0 else 0.0
    return math.log(abs(x)) - math.log(abs(y))


def _e_sweep(system: np.ndarray, solved: np.ndarray, transfer: np.ndarray, extra_up: np.ndarray, pec_row: np.ndarray,
             probes: np.ndarray, estimate: tuple[float, float], coupling: tuple[float, float],
             denominator_phase: float) -> _Branching:
    """The :class:`_Branching` of the two elements ``R_jj = -p_j^T X[2:] p_j`` (``X = system^-1 down`` = ``solved``,
    ``p_j`` the columns of ``probes``) under the rank-one change ``system(w) = system + (w - 1) u v^T`` that multiplies
    the mirror's extraordinary reflection by ``w`` (``u = transfer @ extra_up``, ``v`` = ``pec_row`` on the first two
    entries). By Sherman-Morrison each element is the Moebius map ``(a0 + a1 w) / (b0 + b1 w)``: its winding about 0
    over ``|w| = 1`` is its zeros minus its poles in ``|w| < 1``, and it traces the circle of centre
    ``(a0 conj(b0) - a1 conj(b1)) / (|b0|^2 - |b1|^2)``."""

    y = np.linalg.solve(system, transfer @ extra_up)
    beta = complex(pec_row @ y[:2])
    windings, centres, offsets, slopes, slope_offsets, margins, zeros, fronts, front_offsets = ([] for _ in range(9))
    for p in probes.T:
        alpha = complex(-p @ (solved[2:] @ p))
        gamma = complex(-p @ y[2:])
        delta = complex(pec_row @ (solved[:2] @ p))
        a1 = alpha * beta - gamma * delta
        a0, b0, b1 = alpha - a1, 1 - beta, beta
        zero_in = a1 != 0 and abs(a0) < abs(a1)
        pole_in = b1 != 0 and abs(b0) < abs(b1)
        windings.append(int(zero_in) - int(pole_in))
        radius2 = abs(b0) ** 2 - abs(b1) ** 2
        centre = (a0 * b0.conjugate() - a1 * b1.conjugate()) / radius2 if radius2 != 0 else complex("nan")
        centres.append(centre)
        offsets.append(float(np.angle(alpha / centre)) if centre != 0 and cmath.isfinite(centre) else math.nan)
        slope = a1 / b0 if b0 != 0 else complex("nan")
        slopes.append(slope)
        slope_offsets.append(float(np.angle(alpha / slope)) if slope != 0 and cmath.isfinite(slope) else math.nan)
        margins.append((_log_ratio(a1, a0), _log_ratio(b0, b1)))
        zeros.append(-a0 / a1 if a1 != 0 else complex("nan"))
        front = a0 / b0 if b0 != 0 else complex("nan")
        fronts.append(front)
        front_offsets.append(float(np.angle(alpha / front)) if front != 0 and cmath.isfinite(front) else math.nan)
    return _Branching(tuple(windings), tuple(centres), tuple(offsets), tuple(slopes), tuple(slope_offsets),
                      tuple(margins), tuple(zeros), tuple(fronts), tuple(front_offsets), estimate, coupling,
                      denominator_phase)


def _berreman(cell: Cell, director: DirectorProfile, wavelength_nm: float, incident: Incident, *,
              branching: bool = False):
    n_o, n_e = cell.material.indices(wavelength_nm)
    n_i = cell.incident_index_at(wavelength_nm)
    k0 = 2 * math.pi / (wavelength_nm * 1e-3)  # 1/um
    psi = math.radians(incident.azimuth_deg)
    xi = n_i * math.sin(math.radians(incident.polar_deg))
    # The liquid crystal's modes must propagate (their order and the phase estimate need it); a cover layer's
    # transfer matrix is exact for an evanescent or absorbed wave as well.
    if xi >= n_o:
        raise ValueError(f"the incidence is beyond total internal reflection in the liquid crystal (n_i sin(polar) "
                         f"{xi:.9g} >= n_o {n_o:.9g}): not modelled")
    h = director.gap_um / director.n_z
    twisted = director.azimuth_mid_rad
    azimuth = math.radians(director.azimuth_deg) if twisted is None else twisted
    eps = _dielectric(n_o, n_e, director.tilt_mid_rad, azimuth - psi)
    delta = _berreman_matrix(eps, xi)
    steps = expm(1j * k0 * h * delta)

    # Mirror: perfect electric conductor (E_t = 0) in the eigenmodes of the bottom sublayer, scaled by sqrt(R); or a
    # declared multilayer mirror, the fields its stack admits written in those eigenmodes (rho: the reflected upgoing
    # modes' amplitudes per downgoing one; sqrt(R) pec for the scalar mirror).
    q0, vec = np.linalg.eig(delta[0])
    order = np.argsort(q0.real)
    v_down, v_up = vec[:, order[:2]], vec[:, order[2:]]
    pec = -np.linalg.solve(v_up[:2], v_down[:2])
    q_o = math.sqrt(n_o * n_o - xi * xi)
    q_up = q0[order[2:]]
    e_col = int(np.argmax(np.abs(q_up - q_o)))
    degenerate = abs(q_up[e_col] - q_up[1 - e_col]) <= 1e-9 * q_o  # no extraordinary wave to tell
    if cell.mirror is None:
        rho = None
        bottom = v_down + math.sqrt(cell.mirror_reflectance) * v_up @ pec
        mirror_deltas, mirror_e, mirror_o = [], 0.0, 0.0
    else:
        admitted, mirror_deltas = _mirror_fields(cell.mirror, k0, xi)
        amplitudes = np.linalg.solve(vec[:, order], admitted)  # (down, up) eigenmode amplitudes of each column
        rho = np.linalg.solve(amplitudes[:2].T, amplitudes[2:].T).T
        bottom = v_down + v_up @ rho
        mirror_e, mirror_o = _mirror_phases(np.linalg.solve(pec, rho), q0[order[:2]], q_o, degenerate)

    transfer = np.eye(4, dtype=complex)
    for step in steps:
        transfer = step @ transfer
    cover_phase = 0.0
    cover_deltas = []
    for layer in reversed(cell.cover_layers):
        n_c = layer.complex_index
        eps_c = np.eye(3)[None] * (n_c * n_c)
        cover_deltas.append(_berreman_matrix(eps_c, xi)[0])
        transfer = expm(1j * k0 * layer.thickness_um * cover_deltas[-1]) @ transfer
        cover_phase += 2 * k0 * layer.thickness_um * _propagation_index(layer.index, layer.extinction, xi)
    if not np.all(np.isfinite(transfer)):
        raise ValueError("the cover layers attenuate the field beyond floating-point range (a thick absorbing or "
                         "evanescent layer): no light reaches the liquid crystal")

    down, up = _isotropic_modes(n_i, xi)
    system = np.concatenate([transfer @ bottom, -up], axis=1)
    reflected = np.linalg.solve(system, down)[2:]  # tangential reflected field per unit tangential incident field
    rot = _rotation(psi)
    matrix = rot @ (-reflected) @ rot.T

    e_phase, o_phase = _wkb_phases(np.linalg.eigvals(delta), n_o, xi, k0, h)
    cos_inc = math.sqrt(1 - (xi / n_i) ** 2)
    a_est, b_est = e_phase + cover_phase, o_phase + cover_phase
    if cell.mirror is not None:
        a_est, b_est = a_est + mirror_e, b_est + mirror_o
    if not branching:
        return matrix, a_est, b_est, cos_inc, rot
    # the extraordinary one of the two modes the mirror reflects into (the bottom sublayer's)
    if degenerate:
        return matrix, a_est, b_est, cos_inc, rot, _Branching()
    probe_angle = math.radians(cell.alignment_azimuth_deg) - psi
    media = np.concatenate([delta, np.array(cover_deltas).reshape(-1, 4, 4),
                            _berreman_matrix(np.eye(3)[None] * (n_i * n_i), xi),
                            np.array(mirror_deltas).reshape(-1, 4, 4)])
    coupling = _coupling(media, probe_angle, v_up[:, e_col])
    axis = _rotation(math.radians(cell.alignment_azimuth_deg))
    # w multiplies the mirror's reflection into the upgoing extraordinary mode: the scalar mirror's sqrt(R) pec[e],
    # a declared mirror's rho[e] (from both downgoing modes; from the extraordinary one alone where decoupled)
    extra_up, mirror_row = ((math.sqrt(cell.mirror_reflectance) * v_up[:, e_col], pec[e_col]) if rho is None
                            else (v_up[:, e_col], rho[e_col]))
    # The first two columns of system use an arbitrary basis (eigenvector signs and order can jump).
    # Normalize to unit downgoing tangential E for the scaled conductor, or to the fixed admitted
    # fields for a stack: bottom @ amplitudes[:2] == admitted. Only the determinant phase is needed.
    def det_phase(m):
        sign, _ = np.linalg.slogdet(m)
        return cmath.phase(sign) if sign else math.nan

    denominator = det_phase(system) + (-det_phase(v_down[:2]) if rho is None else det_phase(amplitudes[:2]))
    return matrix, a_est, b_est, cos_inc, rot, _e_sweep(system, np.linalg.solve(system, down), transfer, extra_up,
                                                        mirror_row, rot.T @ axis, (a_est, b_est), coupling, denominator)


def _mirror_fields(mirror: Mirror, k0: float, xi: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """The two columns ``Psi = (E_x, E_y, eta_x, eta_y)`` (incidence frame) that span the fields a declared mirror
    admits at its top surface (the bottom of the liquid crystal): the substrate's two downgoing waves (transmitted, or
    decaying into an absorbing or a totally reflecting substrate: ``q = sqrt(N^2 - xi^2)``, the root with
    ``Im q >= 0``), or ``E_t = 0`` on a perfect conductor, carried up through the layers by their exact transfer
    matrices; and the Berreman matrices of the substrate and the layers (for :func:`_coupling`)."""

    deltas = []
    n_s = mirror.substrate_complex_index
    if n_s is None:
        fields = np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=complex)
    else:
        q = cmath.sqrt(n_s * n_s - xi * xi)
        if q.imag < 0:  # an Im(N^2) of -0 (a negative zero k) gives the growing root past the critical angle
            q = -q
        if q == 0:
            raise ValueError("the incidence grazes the mirror's substrate (n_i sin(polar) equals its index): not "
                             "modelled")
        fields = np.array([[1, 0], [0, 1], [0, q], [-n_s * n_s / q, 0]], dtype=complex)
        deltas.append(_berreman_matrix(np.eye(3)[None] * (n_s * n_s), xi)[0])
    for layer in reversed(mirror.layers):  # from the substrate upward
        n_l = layer.complex_index
        deltas.append(_berreman_matrix(np.eye(3)[None] * (n_l * n_l), xi)[0])
        fields = expm(1j * k0 * layer.thickness_um * deltas[-1]) @ fields
        scale = np.abs(fields).max(axis=0)  # the span is what matters: keep each column in floating-point range
        if not (np.all(np.isfinite(fields)) and np.all(scale > 0)):
            raise ValueError(_MIRROR_RANGE)
        fields = fields / scale
    return fields, deltas


def _mirror_phases(relative: np.ndarray, q_down: np.ndarray, q_o: float, degenerate: bool) -> tuple[float, float]:
    """The phases a declared mirror adds to the round-trip estimates of the extraordinary and the ordinary wave: the
    arguments of its reflection relative to a perfect conductor's, ``relative = pec^-1 rho`` (bottom-sublayer
    eigenmodes; diagonal where the waves are decoupled), on the ordinary wave's principal branch, ``(-pi, pi]``, and
    the extraordinary wave's within ``pi`` of it (continuous in voltage: only the extraordinary one changes with the
    director). Where the bottom sublayer's two modes are degenerate both take the mean of the two diagonal entries."""

    if degenerate:
        m_e = m_o = complex(np.trace(relative)) / 2
    else:
        e_row = int(np.argmax(np.abs(q_down + q_o)))
        m_e, m_o = complex(relative[e_row, e_row]), complex(relative[1 - e_row, 1 - e_row])
    o_phase = cmath.phase(m_o) if m_o != 0 else 0.0
    e_phase = o_phase + (cmath.phase(m_e / m_o) if m_e != 0 and m_o != 0 else 0.0)
    return e_phase, o_phase


def _jones(cell: Cell, director: DirectorProfile, wavelength_nm: float, incident: Incident):
    if incident.polar_deg != 0:
        raise ValueError("the 'jones' method is a normal-incidence model: use method='berreman' at oblique incidence")
    n_o, n_e = cell.material.indices(wavelength_nm)
    k0 = 2 * math.pi / (wavelength_nm * 1e-3)
    h = director.gap_um / director.n_z
    t = director.tilt_mid_rad
    n_eff = n_o * n_e / np.sqrt(n_e * n_e * np.sin(t) ** 2 + n_o * n_o * np.cos(t) ** 2)
    e_phase = 2 * k0 * h * float(np.sum(n_eff))
    o_phase = 2 * k0 * director.gap_um * n_o
    cover_phase = sum(2 * k0 * layer.index * layer.thickness_um for layer in cell.cover_layers)
    # absorbing layers: the round trip keeps exp(-2 k0 k t) of the field (the phase estimates stay real)
    cover_decay = math.exp(-sum(2 * k0 * layer.extinction * layer.thickness_um for layer in cell.cover_layers))
    twisted = director.azimuth_mid_rad
    rot = _rotation(math.radians(director.azimuth_deg) if twisted is None else float(twisted[0]))
    if cell.mirror is None:
        m_e = m_o = math.sqrt(cell.mirror_reflectance)
        mirror_e = mirror_o = 0.0
        if twisted is None:
            diag = np.diag([np.exp(1j * e_phase), np.exp(1j * o_phase)])
            matrix = math.sqrt(cell.mirror_reflectance) * np.exp(1j * cover_phase) * (rot @ diag @ rot.T)
    else:
        # each wave reflects off the stack as from the liquid crystal next to it: the extraordinary one with the
        # bottom sublayer's n_eff (as the Berreman mirror sees it), relative to a perfect conductor's -1
        m_e = -cell.mirror._reflection_coefficient(wavelength_nm, float(n_eff[0]))
        m_o = -cell.mirror._reflection_coefficient(wavelength_nm, n_o)
        if twisted is None:
            diag = np.diag([m_e * np.exp(1j * e_phase), m_o * np.exp(1j * o_phase)])
            matrix = np.exp(1j * cover_phase) * (rot @ diag @ rot.T)
        mirror_e, mirror_o = _mirror_phases(np.diag([m_e, m_o]), np.array([-n_eff[0], -n_o]), n_o, False)
    if twisted is not None:
        # a twisted column (each sublayer a retarder at its own azimuth): down through the sublayers to the mirror (in
        # the bottom sublayer's axes) and back up through the same symmetric retarders in reverse order,
        # R = F^T M F with F = J_0 J_1 .. J_(n_z - 1) (sublayer 0 at the mirror); a constant azimuth gives the above.
        # The e / o phase estimates returned below stay the untwisted column's: for a twisted one they only choose the
        # branches of arg R_aa and arg R_bb and are approximate (the twist mixes the two waves), so those branches can
        # be whole turns from a continuous one (the sub-pixel path re-branches each sample against its pixel's level)
        forward = np.eye(2, dtype=complex)
        for k in range(director.n_z):
            r = _rotation(float(twisted[k]))
            forward = forward @ (r @ np.diag([np.exp(1j * k0 * h * n_eff[k]), np.exp(1j * k0 * h * n_o)]) @ r.T)
        matrix = np.exp(1j * cover_phase) * (forward.T @ (rot @ np.diag([m_e, m_o]) @ rot.T) @ forward)
    if cover_decay != 1.0:
        matrix = cover_decay * matrix
    return matrix, e_phase + cover_phase + mirror_e, o_phase + cover_phase + mirror_o, 1.0, np.eye(2)


def _on_branch(value: complex, estimate: float) -> float:
    phase = float(np.angle(value))
    return phase + 2 * math.pi * round((estimate - phase) / (2 * math.pi))


def reflect(
    cell: Cell,
    wavelength_nm: float,
    *,
    voltage_v: float | None = None,
    director: DirectorProfile | None = None,
    incident: Incident | tuple[complex, complex] = Incident(),
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> ReflectionResult:
    """Reflect ``incident`` off ``cell`` at ``wavelength_nm`` with the liquid crystal at ``voltage_v`` (solved here) or in
    a given ``director`` state. See the module docstring for conventions and methods."""

    return _reflect(cell, wavelength_nm, voltage_v=voltage_v, director=director, incident=incident, method=method,
                    n_z=n_z, tol=tol)[0]


def _reflect(
    cell: Cell,
    wavelength_nm: float,
    *,
    voltage_v: float | None = None,
    director: DirectorProfile | None = None,
    incident: Incident | tuple[complex, complex] = Incident(),
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
) -> tuple[ReflectionResult, _Branching]:
    """:func:`reflect`, and what a table needs to choose its phases' branch (:class:`_Branching`)."""

    wavelength_nm = float(wavelength_nm)
    if not math.isfinite(wavelength_nm) or wavelength_nm <= 0:
        raise ValueError("wavelength_nm must be positive")
    if (voltage_v is None) == (director is None):
        raise ValueError("give exactly one of voltage_v and director")
    if cell.mirror is not None:
        cell.mirror._check_wavelength(wavelength_nm)  # at the caller outside the package, once per table call
    if director is None:
        director = solve_director(cell, voltage_v, n_z=n_z, tol=tol)
    elif abs(director.gap_um - cell.gap_um) > 1e-12 * cell.gap_um:
        raise ValueError("the director profile belongs to a cell of another gap (use DirectorProfile.with_gap)")
    if not isinstance(incident, Incident):
        incident = Incident(tuple(incident))
    if method == "berreman":
        matrix, a_est, b_est, cos_inc, rot, branching = _berreman(cell, director, wavelength_nm, incident,
                                                                  branching=True)
    elif method == "jones":
        matrix, a_est, b_est, cos_inc, rot = _jones(cell, director, wavelength_nm, incident)
        branching = _Branching()
    else:
        raise ValueError("method is 'berreman' or 'jones'")

    axis = _rotation(math.radians(cell.alignment_azimuth_deg))
    in_axes = axis.T @ matrix @ axis  # [[R_aa, R_ab], [R_ba, R_bb]]
    phase = _on_branch(in_axes[0, 0], a_est)
    ortho = _on_branch(in_axes[1, 1], b_est)

    jones_in = np.array(incident.jones, dtype=complex)
    out = matrix @ jones_in
    local_in, local_out = rot.T @ jones_in, rot.T @ out
    weight = np.array([1 / (cos_inc * cos_inc), 1.0])
    power_ratio = float(np.sum(weight * np.abs(local_out) ** 2) / np.sum(weight * np.abs(local_in) ** 2))
    ex, ey = out
    s0 = abs(ex) ** 2 + abs(ey) ** 2
    stokes = np.array([s0, abs(ex) ** 2 - abs(ey) ** 2, 2 * (np.conj(ex) * ey).real, 2 * (np.conj(ex) * ey).imag])
    azimuth = 0.5 * math.degrees(math.atan2(stokes[2], stokes[1])) if s0 > 0 else 0.0
    ellipticity = 0.5 * math.degrees(math.asin(max(-1.0, min(1.0, stokes[3] / s0)))) if s0 > 0 else 0.0
    result = ReflectionResult(
        wavelength_nm=wavelength_nm,
        voltage_v=director.voltage_v,
        incident=incident,
        jones_matrix=matrix,
        field=out,
        phase_rad=phase,
        orthogonal_phase_rad=ortho,
        retardance_rad=phase - ortho,
        amplitude=float(abs(in_axes[0, 0])),
        orthogonal_amplitude=float(abs(in_axes[1, 1])),
        cross_amplitude=float(max(abs(in_axes[0, 1]), abs(in_axes[1, 0]))),
        power_ratio=power_ratio,
        stokes=stokes,
        azimuth_deg=azimuth,
        ellipticity_deg=ellipticity,
        director=director,
        sampling={
            "method": method,
            "n_z": director.n_z,
            "sublayer_um": director.gap_um / director.n_z,
            "director_residual": director.residual,
            "director_step_rad": director.step_rad,
            "director_tolerance": director.tolerance,
            "director_iterations": director.iterations,
            "incident_index": cell.incident_index_at(wavelength_nm),
            "reference_plane": "z = 0: top of the declared stack (the active face)",
            "normalization": "ideal mirror (perfect conductor) at the reference plane = identity",
            "phase_convention": "exp(-i omega t); field multiplied by exp(+i phase)",
        },
    )
    return result, branching
