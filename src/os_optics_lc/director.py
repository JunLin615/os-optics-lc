"""One-dimensional nematic director solver (untwisted ECB / VA cells, strong anchoring).

Model. The director ``n = (cos t cos a, cos t sin a, sin t)`` has tilt ``t(z)`` from the substrate plane and a fixed
azimuth ``a`` (no twist). The free energy per unit area at a fixed RMS voltage ``V`` across the liquid crystal is the
Frank-Oseen splay-bend energy minus the electrostatic co-energy of the self-consistent field:

    F[t] = integral 1/2 (K11 cos^2 t + K33 sin^2 t) t'^2 dz  -  1/2 eps0 V^2 / integral dz / eps_zz(t)

with ``eps_zz(t) = eps_perp + delta_eps sin^2 t``. The second term is the constant-charge result for a layer of
non-uniform permittivity: the displacement ``D_z`` is uniform (no free charge inside), ``E_z(z) = D_z / (eps0
eps_zz(t(z)))`` and ``integral E_z dz = V``. Its Euler-Lagrange equation is

    d/dz (k(t) t') - 1/2 k'(t) t'^2 + eps0 delta_eps E_z^2 sin t cos t = 0,     k(t) = K11 cos^2 t + K33 sin^2 t.

Discretization. ``n_z`` equal intervals on the reduced coordinate ``u = z / d`` (``z = 0`` at the mirror); the tilt is
sampled at the ``n_z + 1`` nodes and both boundary nodes are pinned to the pretilt (strong anchoring). The energy is
evaluated with midpoint values on each interval (second-order accurate) and minimized exactly in the discrete sense by
a damped Newton method with the analytic gradient and Hessian (the field term adds a dense rank-one part). In reduced
form the energy scales as ``K11 / d`` times a function of ``eps0 V^2 / K11`` only: the director profile in ``u`` does
not depend on the gap.

Convergence. The Euler-Lagrange residual is ``max |dF/dt_i| / (h K11 / d)`` (dimensionless). At a stable point
(positive-definite Hessian) the solve has converged when either

* the residual is below ``tol`` (default ``1e-10``), or
* the full Newton step changes no tilt by more than ``tol / 8`` rad: the tilt change that a residual of ``tol`` drives
  through the elastic operator of unit stiffness (the largest ``|w|`` with ``|w''| = tol``, ``w(0) = w(1) = 0``).

The second test is needed on fine grids: one rounding unit of a node tilt moves the residual by about ``eps n_z^2``
(``eps`` the float64 rounding unit), so the residual of the best representable state is a roundoff floor that passes
``1e-10`` near ``n_z = 384`` (``1.5e-10`` at ``n_z = 512``, ``2e-9`` for a stiff material at ``n_z = 1024``), while the
Newton step, the remaining tilt error, still falls below ``tol / 8`` (its own floor is a few ``1e-12`` rad at ``n_z =
1024``). The converged state then takes that last full Newton step (polish): its tilt differs from the discrete
minimizer by ``O(step^2)`` plus roundoff, whichever iteration passed the test, so the result does not depend on the
rounding noise at the threshold of the test. A converged saddle (the undeformed state above the threshold) is left
along its unstable mode. The profile reports ``residual`` (of the returned state; on fine grids it can sit at the
roundoff floor, above ``tol``), ``step_rad`` (the largest tilt change of the polishing step), ``iterations`` and
``converged``; a solve that does not converge raises ``RuntimeError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, eigh, eigvalsh_tridiagonal
from scipy.optimize import brentq

from .cell import EPSILON_0, Cell

#: Default number of intervals across the liquid-crystal layer.
DEFAULT_N_Z = 128
#: Default convergence tolerance on the dimensionless Euler-Lagrange residual.
DEFAULT_TOL = 1e-10
#: A Newton step below ``STEP_TOL_FACTOR * tol`` rad also counts as converged (module docstring, *Convergence*).
STEP_TOL_FACTOR = 0.125
#: Newton iteration cap.
MAX_ITERATIONS = 400
#: Largest tilt change (rad) of one Newton step.
MAX_STEP_RAD = 0.5
#: Amplitude (rad) of the initial half-sine deformation away from the pretilt.
INITIAL_AMPLITUDE_RAD = 0.1


@dataclass(frozen=True)
class DirectorProfile:
    """A solved tilt profile.

    ``u`` (``n_z + 1`` nodes, 0 at the mirror, 1 at the top electrode) and ``z_um = u * gap_um``; ``tilt_rad`` at the
    nodes (from the substrate plane); ``field_v_per_um`` is ``E_z`` on each interval (``n_z`` midpoints ``z_mid_um``).
    ``azimuth_deg`` is the in-plane director azimuth (device frame). ``residual`` is the Euler-Lagrange residual of the
    returned state and ``step_rad`` the largest tilt change of the final (polishing) Newton step (module docstring,
    *Convergence*). ``azimuth_profile_deg`` (optional, ``None`` here and for every untwisted profile): the azimuth at
    each node (device frame, deg) of a column whose azimuth varies across the gap, such as a column of the opt-in 3D
    tile (:mod:`os_optics_lc.director3d`); the optics then take each sublayer along the normalized mean of its two
    nodes' directors (``n`` and ``-n`` alike: the midpoint tilt where the azimuth is constant), and ``azimuth_deg`` stays
    the alignment's."""

    gap_um: float
    voltage_v: float
    u: np.ndarray
    tilt_rad: np.ndarray
    field_v_per_um: np.ndarray
    azimuth_deg: float
    pretilt_deg: float
    converged: bool
    residual: float
    iterations: int
    tolerance: float
    threshold_v: float
    step_rad: float = 0.0
    azimuth_profile_deg: np.ndarray | None = None

    @property
    def n_z(self) -> int:
        return len(self.u) - 1

    @property
    def z_um(self) -> np.ndarray:
        return self.u * self.gap_um

    @property
    def z_mid_um(self) -> np.ndarray:
        return 0.5 * (self.z_um[:-1] + self.z_um[1:])

    @property
    def tilt_mid_rad(self) -> np.ndarray:
        """Tilt on each interval (the midpoint value the energy and the optics use; of a twisted profile, the tilt of
        the normalized mean of the interval's two node directors)."""

        if self.azimuth_profile_deg is not None:
            return self._sublayers()[0]
        return 0.5 * (self.tilt_rad[:-1] + self.tilt_rad[1:])

    @property
    def azimuth_mid_rad(self) -> np.ndarray | None:
        """The azimuth of each interval (rad, device frame) of a twisted profile: that of the normalized mean of its two
        node directors (``n`` and ``-n`` taken alike); ``None`` for an untwisted one."""

        if self.azimuth_profile_deg is None:
            return None
        return self._sublayers()[1]

    def _sublayers(self) -> tuple[np.ndarray, np.ndarray]:
        t = np.asarray(self.tilt_rad, dtype=float)
        a = np.radians(np.asarray(self.azimuth_profile_deg, dtype=float))
        n = np.stack([np.cos(t) * np.cos(a), np.cos(t) * np.sin(a), np.sin(t)], axis=-1)
        lo, hi = n[:-1], n[1:]
        mean = lo + np.where(np.sum(lo * hi, axis=1) < 0, -1.0, 1.0)[:, None] * hi
        mean /= np.linalg.norm(mean, axis=1)[:, None]
        return np.arcsin(np.clip(mean[:, 2], -1.0, 1.0)), np.arctan2(mean[:, 1], mean[:, 0])

    @property
    def max_deviation_rad(self) -> float:
        return float(np.max(np.abs(self.tilt_rad - math.radians(self.pretilt_deg))))

    def with_gap(self, gap_um: float) -> DirectorProfile:
        """The same reduced profile in a cell of another gap (the profile in ``u`` is gap independent; the field
        scales as ``1 / gap``)."""

        scale = self.gap_um / float(gap_um)
        return DirectorProfile(
            float(gap_um), self.voltage_v, self.u, self.tilt_rad, self.field_v_per_um * scale, self.azimuth_deg,
            self.pretilt_deg, self.converged, self.residual, self.iterations, self.tolerance, self.threshold_v,
            self.step_rad, self.azimuth_profile_deg,
        )


class _Energy:
    """Reduced discrete energy ``F~ = F d / K11`` of the interior nodes, with gradient and Hessian."""

    def __init__(self, cell: Cell, voltage_v: float, n_z: int) -> None:
        mat = cell.material
        self.kappa = mat.k33_pn / mat.k11_pn
        self.eps_perp = mat.eps_perp
        self.deps = mat.delta_eps
        self.beta = EPSILON_0 * voltage_v * voltage_v / (mat.k11_pn * 1e-12)
        self.n = n_z
        self.h = 1.0 / n_z
        self.boundary = math.radians(cell.pretilt_deg)

    def full(self, interior: np.ndarray) -> np.ndarray:
        theta = np.empty(self.n + 1)
        theta[0] = theta[-1] = self.boundary
        theta[1:-1] = interior
        return theta

    def _mid(self, theta: np.ndarray):
        m = 0.5 * (theta[:-1] + theta[1:])
        d = np.diff(theta)
        s2, c2 = np.sin(2 * m), np.cos(2 * m)
        sin2 = 0.5 * (1 - c2)
        k = 1 + (self.kappa - 1) * sin2
        eps = self.eps_perp + self.deps * sin2
        return m, d, s2, c2, k, eps

    def value(self, interior: np.ndarray) -> float:
        theta = self.full(interior)
        _, d, _, _, k, eps = self._mid(theta)
        s_total = float(np.sum(self.h / eps))
        return float(np.sum(k * d * d) / (2 * self.h) - 0.5 * self.beta / s_total)

    def all(self, interior: np.ndarray):
        theta = self.full(interior)
        _, d, s2, c2, k, eps = self._mid(theta)
        a = 1.0 / (2 * self.h)
        kp = (self.kappa - 1) * s2
        kpp = 2 * (self.kappa - 1) * c2
        ep = self.deps * s2
        epp = 2 * self.deps * c2
        s = 1.0 / eps
        sp = -ep / eps**2
        spp = -epp / eps**2 + 2 * ep**2 / eps**3
        s_total = float(np.sum(self.h * s))
        energy = float(a * np.sum(k * d * d) - 0.5 * self.beta / s_total)

        n1 = self.n + 1
        grad = np.zeros(n1)
        grad[:-1] += a * (0.5 * kp * d * d - 2 * k * d)
        grad[1:] += a * (0.5 * kp * d * d + 2 * k * d)
        s_grad = np.zeros(n1)
        s_grad[:-1] += 0.5 * self.h * sp
        s_grad[1:] += 0.5 * self.h * sp
        grad += 0.5 * self.beta / s_total**2 * s_grad

        hess = np.zeros((n1, n1))
        idx = np.arange(self.n)
        diag_l = a * (0.25 * kpp * d * d - 2 * kp * d + 2 * k)
        diag_r = a * (0.25 * kpp * d * d + 2 * kp * d + 2 * k)
        off = a * (0.25 * kpp * d * d - 2 * k)
        coef = 0.5 * self.beta / s_total**2
        s_quarter = 0.25 * self.h * spp
        hess[idx, idx] += diag_l + coef * s_quarter
        hess[idx + 1, idx + 1] += diag_r + coef * s_quarter
        hess[idx, idx + 1] += off + coef * s_quarter
        hess[idx + 1, idx] += off + coef * s_quarter
        hess -= self.beta / s_total**3 * np.outer(s_grad, s_grad)
        inner = slice(1, -1)
        return energy, grad[inner], hess[inner, inner], s_total, eps

    def banded(self, interior: np.ndarray):
        """The energy and gradient of :meth:`all`, with its Hessian as a tridiagonal part less a rank-one part:
        ``hess = tridiag(off, diag, off) - weight * outer(u, u)`` (the same matrix :meth:`all` builds dense), for
        ``O(n_z)`` solves (:mod:`os_optics_lc.temporal`). Returns ``energy, grad, diag, off, u, weight``."""

        theta = self.full(interior)
        _, d, s2, c2, k, eps = self._mid(theta)
        a = 1.0 / (2 * self.h)
        kp = (self.kappa - 1) * s2
        kpp = 2 * (self.kappa - 1) * c2
        ep = self.deps * s2
        epp = 2 * self.deps * c2
        s = 1.0 / eps
        sp = -ep / eps**2
        spp = -epp / eps**2 + 2 * ep**2 / eps**3
        s_total = float(np.sum(self.h * s))
        energy = float(a * np.sum(k * d * d) - 0.5 * self.beta / s_total)

        n1 = self.n + 1
        grad = np.zeros(n1)
        grad[:-1] += a * (0.5 * kp * d * d - 2 * k * d)
        grad[1:] += a * (0.5 * kp * d * d + 2 * k * d)
        s_grad = np.zeros(n1)
        s_grad[:-1] += 0.5 * self.h * sp
        s_grad[1:] += 0.5 * self.h * sp
        grad += 0.5 * self.beta / s_total**2 * s_grad

        coef = 0.5 * self.beta / s_total**2
        s_quarter = 0.25 * self.h * spp
        diag = np.zeros(n1)
        diag[:-1] += a * (0.25 * kpp * d * d - 2 * kp * d + 2 * k) + coef * s_quarter
        diag[1:] += a * (0.25 * kpp * d * d + 2 * kp * d + 2 * k) + coef * s_quarter
        off = a * (0.25 * kpp * d * d - 2 * k) + coef * s_quarter
        inner = slice(1, -1)
        return energy, grad[inner], diag[inner], off[1:-1], s_grad[inner], self.beta / s_total**3


def _residual(grad: np.ndarray, h: float) -> float:
    return float(np.max(np.abs(grad)) / h) if grad.size else 0.0


def solve_director(
    cell: Cell,
    voltage_v: float,
    *,
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    initial: DirectorProfile | np.ndarray | None = None,
) -> DirectorProfile:
    """Solve the equilibrium tilt profile of ``cell`` at RMS voltage ``voltage_v`` (see the module docstring for the
    model, discretization and convergence criterion). ``initial`` (a profile on the same grid or an array of the
    ``n_z + 1`` node tilts) seeds the Newton iteration, e.g. the solution at a neighbouring voltage."""

    voltage_v = float(voltage_v)
    if not math.isfinite(voltage_v) or voltage_v < 0:
        raise ValueError("voltage_v is a finite RMS voltage >= 0")
    if int(n_z) != n_z or n_z < 4:
        raise ValueError("n_z is an integer >= 4")
    n_z = int(n_z)
    energy = _Energy(cell, voltage_v, n_z)
    direction = 1.0 if cell.mode == "ECB" else -1.0
    u = np.linspace(0.0, 1.0, n_z + 1)
    if initial is None:
        x = energy.boundary + direction * INITIAL_AMPLITUDE_RAD * np.sin(math.pi * u[1:-1])
    else:
        seed = initial.tilt_rad if isinstance(initial, DirectorProfile) else np.asarray(initial, dtype=float)
        if seed.shape != (n_z + 1,):
            raise ValueError(f"initial holds the {n_z + 1} node tilts of this grid")
        x = seed[1:-1].copy()

    mu = 0.0
    iterations = 0
    converged = False
    residual = math.inf
    newton_step = math.inf
    step_tol = STEP_TOL_FACTOR * tol
    value, grad, hess, s_total, eps = energy.all(x)
    while True:
        residual = _residual(grad, energy.h)
        try:
            factor = cho_factor(hess)
        except LinAlgError:
            factor = None
        if factor is not None:
            newton = -cho_solve(factor, grad)
            newton_step = float(np.max(np.abs(newton)))
            if residual < tol or newton_step <= step_tol:
                converged = True
                break
        else:
            newton_step = math.inf
            if residual < tol:
                if iterations >= MAX_ITERATIONS:
                    break
                # A saddle (the undeformed state above the threshold): leave it along the unstable mode.
                _, vecs = eigh(hess, subset_by_index=[0, 0])
                mode = vecs[:, 0] * np.sign(vecs[np.argmax(np.abs(vecs[:, 0])), 0])
                x = x + direction * INITIAL_AMPLITUDE_RAD * mode / np.max(np.abs(mode))
                value, grad, hess, s_total, eps = energy.all(x)
                iterations += 1
                continue
        if iterations >= MAX_ITERATIONS:
            break
        scale = float(np.max(np.abs(np.diag(hess))))
        accepted = False
        for _ in range(60):
            if mu == 0.0 and factor is not None:
                step = newton.copy()
            else:
                try:
                    damped = cho_factor(hess + mu * np.eye(len(x)))
                except LinAlgError:
                    mu = max(10.0 * mu, 1e-8 * scale)
                    continue
                step = -cho_solve(damped, grad)
            biggest = float(np.max(np.abs(step)))
            if biggest > MAX_STEP_RAD:
                step *= MAX_STEP_RAD / biggest
            trial = x + step
            t_value, t_grad, t_hess, t_s, t_eps = energy.all(trial)
            if t_value <= value + 1e-14 * abs(value) or _residual(t_grad, energy.h) < residual:
                x, value, grad, hess, s_total, eps = trial, t_value, t_grad, t_hess, t_s, t_eps
                mu = 0.0 if mu < 1e-6 * scale else mu / 10.0
                accepted = True
                break
            mu = max(10.0 * mu, 1e-8 * scale)
        iterations += 1
        if not accepted:
            break
    if not converged:
        raise RuntimeError(
            f"the director solve did not converge at {voltage_v} V (residual {residual:.3e} > tol {tol:.1e} and "
            f"Newton step {newton_step:.3e} rad > {step_tol:.2e} rad after {iterations} iterations)"
        )
    # Polish: the last full Newton step (module docstring, *Convergence*).
    x = x + newton
    value, grad, hess, s_total, eps = energy.all(x)
    residual = _residual(grad, energy.h)
    theta = energy.full(x)
    gap_m = cell.gap_um * 1e-6
    field = voltage_v / (gap_m * s_total * eps) * 1e-6  # V/um on each interval
    return DirectorProfile(
        gap_um=cell.gap_um,
        voltage_v=voltage_v,
        u=u,
        tilt_rad=theta,
        field_v_per_um=field,
        azimuth_deg=cell.alignment_azimuth_deg,
        pretilt_deg=cell.pretilt_deg,
        converged=True,
        residual=residual,
        iterations=iterations,
        tolerance=tol,
        threshold_v=cell.threshold_v,
        step_rad=newton_step,
    )


def discrete_threshold_v(cell: Cell, *, n_z: int = DEFAULT_N_Z) -> float:
    """The voltage at which the undeformed state of the discrete model loses stability (the smallest eigenvalue of the
    interior Hessian crosses zero): the discrete Freedericksz threshold. Needs a pretilt of 0 deg (ECB) or 90 deg (VA),
    where the undeformed state is an equilibrium at every voltage."""

    if cell.pretilt_deg != (0.0 if cell.mode == "ECB" else 90.0):
        raise ValueError("the threshold is defined for zero pretilt: 0 deg (ECB) or 90 deg (VA)")
    interior = np.full(int(n_z) - 1, math.radians(cell.pretilt_deg))

    def smallest(voltage: float) -> float:
        # At the undeformed state the field term's rank-one part vanishes (d eps_zz / d tilt = 0): tridiagonal.
        hess = _Energy(cell, voltage, int(n_z)).all(interior)[2]
        diag, off = np.diag(hess).copy(), np.diag(hess, 1).copy()
        return float(eigvalsh_tridiagonal(diag, off, select="i", select_range=(0, 0))[0])

    v_th = cell.threshold_v
    return float(brentq(smallest, 0.5 * v_th, 2.0 * v_th, xtol=1e-12 * v_th, rtol=1e-14))
