"""Two-dimensional (x-z) nematic director of a row of pixels: lateral elasticity and the fringing field (issue #10).

Opt-in. :func:`solve_director` (``director.py``) solves one infinite uniform cell; :func:`pattern_field` and the
Gaussian transition of :func:`subpixel_field` use it per pixel or per sample (the local 1D approximation). This module
solves the director and the electric potential together across a row of pixels, so the field between neighbouring
electrodes (fringing) and the elastic coupling between neighbouring columns of liquid crystal (lateral elasticity) are
results, not inputs.

Geometry. A row of ``N`` pixels of pitch ``p`` along the pattern axis ``s`` (an in-plane direction of the device frame,
``axis_azimuth_deg`` from +X toward +Y), uniform along the in-plane direction across it, between ``z = 0`` (the pixel
electrodes, which are the mirror) and ``z = d`` (the common counter electrode at 0 V). The row is periodic with period
``N p`` (wrap the pattern, or pad it: :class:`Director2D`, ``boundary``). Pixel ``j`` (centre ``s_j``) drives its
electrode, of width ``p - g``, at RMS voltage ``V_j``; across each gap ``g`` between two electrodes the potential on
``z = 0`` is taken linear between their voltages (the usual LCOS idealisation of the backplane below a gap), and
enters at the node columns only: a gap no wider than their spacing ``p / nodes_per_pixel`` holds no column and has no
effect (the call warns, :class:`UnresolvedGapWarning`; a wider one is resolved only to that spacing). As in
:mod:`os_optics_lc.subpixel`, every pixel is taken to share one waveform shape and polarity (frame inversion), so the
torque follows the RMS field of the RMS potentials; PWM or bit-plane drive breaks this.

Director. Strong anchoring at the cell's pretilt on both boundaries, and the azimuth fixed at the cell's alignment
azimuth (no twist): ``n = (cos t cos a, cos t sin a, sin t)`` in the frame ``(s, s_perp, z)``, with ``a`` the alignment
azimuth less the axis azimuth and ``t(s, z)``. The Frank-Oseen energy per unit length along ``s_perp`` is

    F_el = integral 1/2 [ A(t) t_z^2 + B(t) t_s^2 + 2 C(t) t_s t_z ] ds dz,
    A = K11 cos^2 t + K33 sin^2 t,   B = cos^2 a (K11 sin^2 t + K33 cos^2 t) + K22 sin^2 a,
    C = (K33 - K11) sin t cos t cos a,

the splay ``(cos t t_z - sin t cos a t_s)^2``, bend ``(sin t t_z + cos t cos a t_s)^2`` and twist ``(sin a t_s)^2``
terms of ``n = n(t(s, z))``; the saddle-splay term integrates to the boundary, where strong anchoring and periodicity
make it constant. For ``a = 0`` or ``180`` deg (the director plane contains the pattern axis) this is a pure
splay-bend problem and the fixed azimuth is an exact equilibrium of the full director (``s_perp -> -s_perp`` maps the
problem to itself). Otherwise lateral gradients twist the director, ``K22`` enters (``k22_pn``, required) and the
fringing field also exerts a torque on the azimuth, which this model holds fixed: a constrained approximation, stated.
The electric part is the co-energy of the self-consistent potential ``phi`` at fixed electrode potentials,

    G[t] = F_el[t] - min_phi integral 1/2 eps0 grad(phi) . eps(t) grad(phi) ds dz,
    eps(t) = eps_perp I + delta_eps n n^T,

whose stationary ``phi`` solves Gauss's law ``div(eps grad phi) = 0`` with the director-dependent permittivity
(``eps_ss = eps_perp + delta_eps cos^2 t cos^2 a``, ``eps_zz = eps_perp + delta_eps sin^2 t``, ``eps_sz = delta_eps
sin t cos t cos a``). For a uniform row it is the 1D functional of :mod:`os_optics_lc.director` times the row's length.

Discretization. In reduced coordinates ``(s / d, z / d)`` the solution depends on ``p / d``, ``g / d``, the voltages,
``K33 / K11``, ``K22 / K11`` and the permittivities only (not on ``d``). Nodes: ``n_z + 1`` levels in ``z`` (as the 1D
solver) and ``nodes_per_pixel`` columns per pixel at cell centres ``s = s_j - p / 2 + (q + 1/2) p / nodes_per_pixel``
(so no node sits on a pixel boundary). Tilt and potential live on the nodes. On each rectangle of four nodes the
``t_z^2`` and ``phi_z^2`` terms are evaluated on its two vertical edges (midpoint values, exactly the 1D solver's rule
per column), the ``t_s^2`` and ``phi_s^2`` terms on its two horizontal edges and the cross terms at its centre (the
average of the four nodes and the centred differences). This is second order, has no zero-energy (hourglass) mode,
and for a row that is uniform along ``s`` reproduces the 1D discrete energy column by column: a uniform row solves to
:func:`solve_director`'s profile on the same ``n_z`` up to the two solvers' tolerances.

Solve. The discrete ``G`` is minimized over the interior tilts by damped Newton on the reduced functional: at every
iterate the potential is solved exactly (sparse LU of the Gauss system); the Newton step is the
solution of the symmetric indefinite saddle-point system in (tilt, potential), equivalent to the reduced Hessian
``H = H_el - eps0 Q_tt + eps0 Q_tp A^-1 Q_pt`` (sparse LU), shifted by ``mu I`` and limited to ``MAX_STEP_RAD`` per node
where the full step does not lower ``G``. The seed is each column's 1D solution at its own electrode potential.
Converged: the Euler-Lagrange residual ``max |dG/dt_i| / (h_s h_z K11)`` (dimensionless) below ``tol`` or a full
Newton step below ``tol / 8`` rad, then polished by that step, as :func:`solve_director` does. The polished state is
checked to be a minimum: ``H`` must be positive definite, read from the inertia of the saddle-point matrix (``H`` is
its Schur complement and ``-A / beta`` negative definite, so by Haynsworth's theorem ``H`` is positive definite if and
only if that matrix has exactly as many negative eigenvalues as there are interior potentials; an ``L D L^T``
factorization with diagonal pivots counts them, Sylvester's law). The smallest eigenvalue of ``H`` is then found by
shift-invert Lanczos (at zero for a minimum, below a Gershgorin bound of the spectrum for a saddle) and confirmed by
the inertia just below it. A saddle is left along its most unstable mode (to the side of lower ``G``) and minimized
again, up to ``MAX_SADDLE_RESTARTS`` times along one path; the solve returns a minimum or raises ``RuntimeError``,
as it does when it does not converge. Where more than one minimum exists, it returns the one that its seed and these
escapes lead to: a true minimum, not always the lowest (the high-contrast ECB grating of the tests, 1 V / 5 V at
3.74 um pitch, escapes to ``G / K11 = -254.778`` while a minimum at ``-254.857`` lies on the other side of its unstable
mode). ``escapes="both"`` follows both sides of every saddle and returns the lower minimum found, which is still not
proof of the ground state; it merges no duplicate branches, so it costs one more minimization per saddle met on any
path, up to ``2 ** MAX_SADDLE_RESTARTS`` in the worst case. A converged state is polished by its last Newton step unless that step leaves its residual
above both ``tol`` and the residual before it (then the converged state is checked and returned, ``step_rad`` 0).

Optics. :meth:`RowDirector.profile_at` gives the 1D tilt profile of the column at any ``s`` (linear between node
columns), which :func:`~os_optics_lc.reflect` takes as a uniform cell: the *local-column* optical approximation (each
column reflects as if the liquid crystal were uniform laterally at its own tilt profile; no lateral propagation or
diffraction inside the cell, which a column narrower than the gap does not strictly allow). :func:`row_response` gives
the per-column reflection and phase.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigsh, splu

from .cell import EPSILON_0, Cell, _caller_stacklevel
from .director import DirectorProfile, solve_director
from .optics import Incident, Method, _reflect

#: Default number of node columns per pixel.
DEFAULT_NODES_PER_PIXEL = 16
#: Default number of intervals across the liquid-crystal layer (coarser than the 1D default: the 2D cost grows with it).
DEFAULT_N_Z_2D = 32
#: Default convergence tolerance on the dimensionless Euler-Lagrange residual.
DEFAULT_TOL_2D = 1e-9
#: A Newton step below ``STEP_TOL_FACTOR * tol`` rad also counts as converged.
STEP_TOL_FACTOR = 0.125
#: Newton iteration cap.
MAX_ITERATIONS = 200
#: Largest tilt change (rad) of one damped Newton step.
MAX_STEP_RAD = 0.3
#: How many times a converged saddle is left along an unstable mode before the solve gives up.
MAX_SADDLE_RESTARTS = 8
#: Amplitude (rad) of the push along an unstable mode.
SADDLE_PUSH_RAD = 0.05
#: Inverse iterations that stand in where Lanczos does not converge.
INVERSE_ITERATIONS = 60
#: The smallest eigenvalue is confirmed by the inertia just below it: no eigenvalue lies below ``lambda - delta``,
#: ``delta = EIGENVALUE_BRACKET (|lambda| + 1e-6 max|B_ii|)``.
EIGENVALUE_BRACKET = 1e-3
#: The largest normwise backward error of the factor of the saddle-point matrix whose pivots are read for its inertia.
INERTIA_BACKWARD_ERROR = 1e-10
#: Rows up to this many interior tilts fall back to a dense eigensolve of the reduced Hessian where the inertia cannot
#: be read (an off-diagonal pivot or an inaccurate factor); a larger row then raises.
DENSE_STABILITY_LIMIT = 3000
#: Bisection steps on the inertia where Lanczos does not return the smallest eigenvalue.
BISECTION_STEPS = 60



class UnresolvedGapWarning(UserWarning):
    """A :func:`solve_director_row` electrode gap no wider than the spacing of its node columns: no column lies in the
    gap, so the potential on ``z = 0`` is sampled as if there were none, and the row is the gapless one (module
    docstring, *Geometry*). Raise ``nodes_per_pixel`` above ``pitch / gap`` to resolve the gap."""


Boundary = Literal["periodic", "edge"]
Escapes = Literal["lower", "both"]

#: SuperLU ordering for the symmetric systems (minimum degree on A^T + A, symmetric mode: several times less fill
#: than the default COLAMD here).
_ORDERING = "MMD_AT_PLUS_A"
_SYMMETRIC = {"SymmetricMode": True}
#: SuperLU options of the inertia factor (:func:`_inertia`): symmetric mode without equilibration; with diagonal
#: pivots only (``diag_pivot_thresh=0``) the permutation is symmetric.
_INERTIA = {"SymmetricMode": True, "Equil": False}


@dataclass(frozen=True)
class RowDirector:
    """A solved row (module docstring). ``s_um``: the ``n_s`` node columns along the axis (cell centres, increasing,
    from ``s_start_um``; the row is periodic with period ``period_um``); ``u``: the ``n_z + 1`` reduced heights (0 at
    the mirror); ``tilt_rad`` and ``potential_v``: ``(n_s, n_z + 1)`` on the nodes; ``bottom_v``: the potential imposed
    on ``z = 0`` at each column (its electrode's voltage, or the linear ramp across a gap). ``pixel_voltages_v`` and
    ``pixel_centres_um``: the row's pixels (padding included for ``boundary="edge"``; ``pixels`` selects the
    pattern's own). ``residual`` (of the returned state), ``step_rad`` (the polishing step), ``iterations``,
    ``tolerance``: as :class:`~os_optics_lc.DirectorProfile`. ``energy``: the reduced discrete ``G / K11`` per unit
    length along ``s_perp`` (dimensionless). ``min_eigenvalue``: the smallest eigenvalue of the reduced Hessian, over
    ``h_s h_z`` (positive: a minimum; module docstring, *Solve*). ``seconds``: the wall time of the solve."""

    cell: Cell
    pitch_um: float
    electrode_gap_um: float
    axis_azimuth_deg: float
    k22_pn: float | None
    pixel_voltages_v: np.ndarray
    pixel_centres_um: np.ndarray
    pixels: slice
    s_start_um: float
    s_um: np.ndarray
    u: np.ndarray
    tilt_rad: np.ndarray
    potential_v: np.ndarray
    bottom_v: np.ndarray
    converged: bool
    residual: float
    step_rad: float
    iterations: int
    tolerance: float
    energy: float
    min_eigenvalue: float
    seconds: float

    @property
    def n_z(self) -> int:
        return len(self.u) - 1

    @property
    def nodes_per_pixel(self) -> int:
        return len(self.s_um) // len(self.pixel_voltages_v)

    @property
    def period_um(self) -> float:
        return self.pitch_um * len(self.pixel_voltages_v)

    @property
    def relative_azimuth_deg(self) -> float:
        """The alignment azimuth relative to the pattern axis (``a`` of the module docstring)."""

        return self.cell.alignment_azimuth_deg - self.axis_azimuth_deg

    def field_v_per_um(self) -> tuple[np.ndarray, np.ndarray]:
        """``(E_s, E_z)`` (V/um) at the centres of the node rectangles, shape ``(n_s, n_z)`` (rectangle ``i`` spans
        columns ``i`` and ``i + 1``, periodic)."""

        phi = self.potential_v
        right = np.roll(phi, -1, axis=0)
        hs = self.pitch_um / self.nodes_per_pixel
        hz = self.cell.gap_um / self.n_z
        e_s = -0.5 * ((right[:, :-1] - phi[:, :-1]) + (right[:, 1:] - phi[:, 1:])) / hs
        e_z = -0.5 * ((phi[:, 1:] - phi[:, :-1]) + (right[:, 1:] - right[:, :-1])) / hz
        return e_s, e_z

    def column(self, index: int) -> DirectorProfile:
        """The 1D profile of node column ``index`` (its own potential drop as ``voltage_v``, ``E_z`` along it)."""

        return self._profile(self.tilt_rad[index], self.potential_v[index], float(self.bottom_v[index]))

    def profile_at(self, s_um: float) -> DirectorProfile:
        """The 1D profile of the column at ``s_um`` along the axis (linear between the two node columns about it,
        periodic): what :func:`~os_optics_lc.reflect` takes in the local-column optics. ``voltage_v`` is the
        interpolated bottom potential."""

        n = len(self.s_um)
        hs = self.pitch_um / self.nodes_per_pixel
        x = (float(s_um) - self.s_um[0]) / hs
        i = math.floor(x)
        w = x - i
        lo, hi = i % n, (i + 1) % n
        tilt = (1 - w) * self.tilt_rad[lo] + w * self.tilt_rad[hi]
        phi = (1 - w) * self.potential_v[lo] + w * self.potential_v[hi]
        return self._profile(tilt, phi, float((1 - w) * self.bottom_v[lo] + w * self.bottom_v[hi]))

    def _profile(self, tilt: np.ndarray, phi: np.ndarray, voltage: float) -> DirectorProfile:
        gap = self.cell.gap_um
        field_ = -np.diff(phi) / (gap / self.n_z)
        return DirectorProfile(
            gap_um=gap, voltage_v=voltage, u=self.u, tilt_rad=np.array(tilt, dtype=float), field_v_per_um=field_,
            azimuth_deg=self.cell.alignment_azimuth_deg, pretilt_deg=self.cell.pretilt_deg, converged=self.converged,
            residual=self.residual, iterations=self.iterations, tolerance=self.tolerance,
            threshold_v=self.cell.threshold_v, step_rad=self.step_rad,
        )


class _Row:
    """The reduced discrete energy of a row (module docstring, *Discretization*): node ``(i, k)`` is ``i (n_z + 1) +
    k``; tilts and potentials are full node arrays, the boundary rows ``k = 0`` and ``n_z`` held."""

    #: The solver's name in its messages.
    label = "2D"

    def __init__(self, cell: Cell, n_s: int, n_z: int, hs: float, relative_azimuth_deg: float, k22_pn: float | None):
        mat = cell.material
        self.kappa = mat.k33_pn / mat.k11_pn
        self.kappa22 = 0.0 if k22_pn is None else float(k22_pn) / mat.k11_pn
        self.eps_perp = mat.eps_perp
        self.deps = mat.delta_eps
        self.beta = EPSILON_0 / (mat.k11_pn * 1e-12)  # 1 / V^2
        a = math.radians(relative_azimuth_deg)
        self.ca, self.sa2 = math.cos(a), math.sin(a) ** 2
        self.n_s, self.n_z = n_s, n_z
        self.hs, self.hz = hs, 1.0 / n_z
        self.size = n_s * (n_z + 1)
        self.boundary = math.radians(cell.pretilt_deg)

        def node(i, k):
            return (np.asarray(i) % n_s) * (n_z + 1) + np.asarray(k)

        iv, kv = np.meshgrid(np.arange(n_s), np.arange(n_z), indexing="ij")
        self.v = (node(iv, kv).ravel(), node(iv, kv + 1).ravel())
        self.wv = hs / (2 * self.hz)
        ih, kh = np.meshgrid(np.arange(n_s), np.arange(n_z + 1), indexing="ij")
        self.h = (node(ih, kh).ravel(), node(ih + 1, kh).ravel())
        self.wh = self.hz / (2 * hs) * np.where((kh.ravel() == 0) | (kh.ravel() == n_z), 0.5, 1.0)
        self.c = np.stack([node(iv, kv).ravel(), node(iv + 1, kv).ravel(), node(iv, kv + 1).ravel(),
                           node(iv + 1, kv + 1).ravel()], axis=1)
        self.wc = hs * self.hz
        self.gs = np.array([-1.0, 1.0, -1.0, 1.0]) / (2 * hs)
        self.gz = np.array([-1.0, -1.0, 1.0, 1.0]) / (2 * self.hz)
        k = np.arange(self.size) % (n_z + 1)
        self.inner = np.flatnonzero((k > 0) & (k < n_z))
        self.outer = np.flatnonzero((k == 0) | (k == n_z))
        self.local = np.full(self.size, -1)
        self.local[self.inner] = np.arange(len(self.inner))

    # coefficient functions of the tilt: value, first and second derivative
    def _a(self, t):
        s2, c2 = np.sin(2 * t), np.cos(2 * t)
        km = self.kappa - 1
        return 1 + km * 0.5 * (1 - c2), km * s2, 2 * km * c2

    def _b(self, t):
        s2, c2 = np.sin(2 * t), np.cos(2 * t)
        q = self.ca**2 * (1 - self.kappa)
        return self.ca**2 * self.kappa + q * 0.5 * (1 - c2) + self.kappa22 * self.sa2, q * s2, 2 * q * c2

    def _c(self, t):
        s2, c2 = np.sin(2 * t), np.cos(2 * t)
        q = (self.kappa - 1) * self.ca
        return 0.5 * q * s2, q * c2, -2 * q * s2

    def _ezz(self, t):
        s2, c2 = np.sin(2 * t), np.cos(2 * t)
        return self.eps_perp + self.deps * 0.5 * (1 - c2), self.deps * s2, 2 * self.deps * c2

    def _ess(self, t):
        s2, c2 = np.sin(2 * t), np.cos(2 * t)
        q = self.deps * self.ca**2
        return self.eps_perp + q * 0.5 * (1 + c2), -q * s2, -2 * q * c2

    def _esz(self, t):
        s2, c2 = np.sin(2 * t), np.cos(2 * t)
        q = self.deps * self.ca
        return 0.5 * q * s2, q * c2, -2 * q * s2

    def elastic(self, theta: np.ndarray, hessian: bool = True):
        """``(E, grad, H)`` of the reduced elastic energy over all nodes (``H`` sparse, or ``None``)."""

        grad = np.zeros(self.size)
        rows, cols, vals = [], [], []
        energy = 0.0
        for (p, q), w, coef in ((self.v, self.wv, self._a), (self.h, self.wh, self._b)):
            m, d = 0.5 * (theta[p] + theta[q]), theta[q] - theta[p]
            g, g1, g2 = coef(m)
            energy += float(np.sum(w * g * d * d))
            np.add.at(grad, p, w * (0.5 * g1 * d * d - 2 * g * d))
            np.add.at(grad, q, w * (0.5 * g1 * d * d + 2 * g * d))
            if hessian:
                pp = w * (0.25 * g2 * d * d - 2 * g1 * d + 2 * g)
                qq = w * (0.25 * g2 * d * d + 2 * g1 * d + 2 * g)
                pq = w * (0.25 * g2 * d * d - 2 * g)
                rows += [p, q, p, q]
                cols += [p, q, q, p]
                vals += [pp, qq, pq, pq]
        loc = theta[self.c]
        tc = loc.mean(axis=1)
        xs, xz = loc @ self.gs, loc @ self.gz
        c, c1, c2 = self._c(tc)
        w = self.wc
        energy += float(np.sum(w * c * xs * xz))
        mvec = np.full(4, 0.25)
        svec = xz[:, None] * self.gs[None, :] + xs[:, None] * self.gz[None, :]
        local_grad = w * (c1 * xs * xz)[:, None] * mvec[None, :] + w * c[:, None] * svec
        np.add.at(grad, self.c, local_grad)
        hess = None
        if hessian:
            mm = np.outer(mvec, mvec)
            cross = np.outer(self.gs, self.gz) + np.outer(self.gz, self.gs)
            ms = mvec[None, :, None] * svec[:, None, :]
            local = (w * (c2 * xs * xz)[:, None, None] * mm[None] + w * c1[:, None, None] * (ms + ms.transpose(0, 2, 1))
                     + w * c[:, None, None] * cross[None])
            rows.append(np.repeat(self.c, 4, axis=1).ravel())
            cols.append(np.tile(self.c, (1, 4)).ravel())
            vals.append(local.ravel())
            hess = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(self.size, self.size))
        return energy, grad, hess

    def electric(self, theta: np.ndarray, phi: np.ndarray, hessian: bool = True):
        """``Q = 1/2 phi^T A(theta) phi`` (reduced electrostatic energy over ``eps0``, V^2), ``dQ/dtheta`` and, with
        ``hessian``, ``Q_tt``, ``Q_tp`` and ``A`` (sparse, all nodes); without, ``A`` alone."""

        value = 0.0
        grad = np.zeros(self.size)
        tt, tp, aa = ([], [], []), ([], [], []), ([], [], [])

        def put(store, r, c, v):
            store[0].append(r)
            store[1].append(c)
            store[2].append(v)

        for (p, q), w, coef in ((self.v, self.wv, self._ezz), (self.h, self.wh, self._ess)):
            m, dphi = 0.5 * (theta[p] + theta[q]), phi[q] - phi[p]
            e, e1, e2 = coef(m)
            value += float(np.sum(w * e * dphi * dphi))
            half = 0.5 * w * e1 * dphi * dphi
            np.add.at(grad, p, half)
            np.add.at(grad, q, half)
            two = 2 * w * e
            put(aa, np.concatenate([p, q, p, q]), np.concatenate([p, q, q, p]), np.concatenate([two, two, -two, -two]))
            if hessian:
                quarter = 0.25 * w * e2 * dphi * dphi
                put(tt, np.concatenate([p, q, p, q]), np.concatenate([p, q, q, p]),
                    np.concatenate([quarter] * 4))
                mix = w * e1 * dphi
                put(tp, np.concatenate([p, p, q, q]), np.concatenate([p, q, p, q]),
                    np.concatenate([-mix, mix, -mix, mix]))
        loc_t, loc_p = theta[self.c], phi[self.c]
        tc = loc_t.mean(axis=1)
        ps, pz = loc_p @ self.gs, loc_p @ self.gz
        f, f1, f2 = self._esz(tc)
        w = self.wc
        value += float(np.sum(w * f * ps * pz))
        mvec = np.full(4, 0.25)
        np.add.at(grad, self.c, w * (f1 * ps * pz)[:, None] * mvec[None, :])
        r4, c4 = np.repeat(self.c, 4, axis=1).ravel(), np.tile(self.c, (1, 4)).ravel()
        cross = np.outer(self.gs, self.gz) + np.outer(self.gz, self.gs)
        put(aa, r4, c4, (w * f[:, None, None] * cross[None]).ravel())
        if hessian:
            put(tt, r4, c4, (w * (f2 * ps * pz)[:, None, None] * np.outer(mvec, mvec)[None]).ravel())
            svec = pz[:, None] * self.gs[None, :] + ps[:, None] * self.gz[None, :]
            put(tp, r4, c4, (w * f1[:, None, None] * mvec[None, :, None] * svec[:, None, :]).ravel())

        def build(store):
            return sp.csr_matrix((np.concatenate(store[2]), (np.concatenate(store[0]), np.concatenate(store[1]))),
                                 shape=(self.size, self.size))

        if not hessian:
            return value, grad, None, None, build(aa)
        return value, grad, build(tt), build(tp), build(aa)

    def potential(self, theta: np.ndarray, bottom: np.ndarray) -> tuple[np.ndarray, object, sp.csr_matrix]:
        """The potential that solves Gauss's law for ``theta`` (``bottom`` on ``z = 0``, 0 on ``z = d``), the LU
        factor of its interior block and the whole matrix ``A``."""

        a = self.electric(theta, np.zeros(self.size), hessian=False)[4].tocsc()
        phi = np.zeros(self.size)
        phi[np.arange(self.n_s) * (self.n_z + 1)] = bottom
        a_ii = a[self.inner][:, self.inner]
        rhs = -(a[self.inner][:, self.outer] @ phi[self.outer])
        lu = splu(a_ii.tocsc(), permc_spec=_ORDERING, options=_SYMMETRIC)
        phi[self.inner] = lu.solve(rhs)
        return phi, lu, a

    def full(self, interior: np.ndarray) -> np.ndarray:
        theta = np.full(self.size, self.boundary)
        theta[self.inner] = interior
        return theta

    def state(self, interior: np.ndarray, bottom: np.ndarray, hessian: bool = True):
        """The reduced functional ``G = E - beta Q`` at the solved potential, its gradient over the interior tilts
        and (with ``hessian``) the blocks of the Newton system: ``B = E_tt - beta Q_tt`` and ``C = Q_tp`` on the
        interior, the factor of ``A_ii``."""

        theta = self.full(interior)
        phi, lu, a = self.potential(theta, bottom)
        e, ge, he = self.elastic(theta, hessian)
        q, gq, qtt, qtp, _ = self.electric(theta, phi, hessian)
        value = e - self.beta * q
        grad = (ge - self.beta * gq)[self.inner]
        out = {"value": value, "grad": grad, "phi": phi, "lu": lu, "theta": theta}
        if hessian:
            inner = self.inner
            out["B"] = (he - self.beta * qtt)[inner][:, inner].tocsc()
            out["C"] = qtp[inner][:, inner].tocsc()
            out["A"] = a[inner][:, inner].tocsc()
        return out

    def residual(self, grad: np.ndarray) -> float:
        return float(np.max(np.abs(grad)) / (self.hs * self.hz)) if grad.size else 0.0

    @property
    def eigen_scale(self) -> float:
        """The reduced Hessian's eigenvalues are reported over this (the area of one node's cell)."""

        return self.hs * self.hz


def _saddle_matrix(st: dict, beta: float, shift: float) -> sp.csc_matrix:
    """``K(shift) = [[B - shift I, C], [C^T, -A / beta]]``, whose Schur complement on the tilts is ``H - shift I``."""

    n = st["B"].shape[0]
    top = st["B"] - shift * sp.identity(n, format="csc") if shift else st["B"]
    return sp.bmat([[top, st["C"]], [st["C"].T, -st["A"] / beta]], format="csc")


def _newton_factor(st: dict, beta: float, mu: float):
    """The LU factor of the saddle-point system ``[[B + mu I, C], [C^T, -A / beta]]`` (``None`` where singular)."""

    try:
        return splu(_saddle_matrix(st, beta, -mu), permc_spec=_ORDERING, options=_SYMMETRIC)
    except RuntimeError:  # exactly singular
        return None


def _newton_solve(factor, rhs: np.ndarray) -> np.ndarray | None:
    """``factor``'s solution of the Newton system for ``rhs`` (``None`` where a solver that is not an exact factor, the
    3D tile's, meets an exactly singular system)."""

    n = rhs.size
    x = factor.solve(np.concatenate([rhs, np.zeros(factor.shape[0] - n)]))
    return None if x is None else x[:n]


def _reduced_hessian(st: dict, beta: float) -> LinearOperator:
    lu = st["lu"]
    b, c = st["B"], st["C"]
    n = b.shape[0]

    def matvec(v):
        v = np.ravel(v)
        return b @ v + beta * (c @ lu.solve(np.asarray(c.T @ v)))

    return LinearOperator((n, n), matvec=matvec, dtype=float)


def _dense_hessian(st: dict, beta: float) -> np.ndarray:
    """``H`` as a dense symmetric matrix (small rows only)."""

    dense = _reduced_hessian(st, beta) @ np.eye(st["B"].shape[0])
    return 0.5 * (dense + dense.T)


def _inertia(st: dict, beta: float, shift: float):
    """How many eigenvalues of the reduced Hessian ``H`` lie below ``shift``, and the factor of ``K(shift)``; ``(None,
    None)`` where the factor does not show it.

    ``-A / beta`` is negative definite (``A`` is the discrete Gauss energy's matrix on the interior: positive
    definite), so by Haynsworth's inertia additivity ``K(shift)`` has one negative eigenvalue per interior potential
    plus one for each eigenvalue of ``H`` below ``shift``. The factor takes diagonal pivots only, under a symmetric
    permutation and without equilibration: ``P K P^T = L U`` with ``L`` unit lower triangular, so ``U = D L^T`` and the
    signs of ``U``'s diagonal are ``K``'s inertia (Sylvester's law). It is read only where the permutation is
    symmetric, no pivot is zero and the factor's normwise backward error on each of two probes (:func:`_probes`) is
    below ``INERTIA_BACKWARD_ERROR``."""

    potentials = st["C"].shape[1]
    kkt = _saddle_matrix(st, beta, shift)
    try:
        lu = splu(kkt, permc_spec=_ORDERING, diag_pivot_thresh=0.0, options=_INERTIA)
    except RuntimeError:  # exactly singular: shift is an eigenvalue
        return None, None
    if not np.array_equal(lu.perm_r, lu.perm_c):
        return None, None
    pivots = lu.U.diagonal()
    if not np.all(np.isfinite(pivots)) or np.any(pivots == 0):
        return None, None
    norm = float(np.max(np.asarray(abs(kkt).sum(axis=1))))
    backward = 0.0
    for probe in _probes(kkt.shape[0]):
        rhs = kkt @ probe
        solved = lu.solve(rhs)
        backward = max(backward, float(np.max(np.abs(kkt @ solved - rhs))) / (
            norm * float(np.max(np.abs(solved))) + float(np.max(np.abs(rhs)))))
    below = int(np.count_nonzero(pivots < 0)) - potentials
    if not backward <= INERTIA_BACKWARD_ERROR or below < 0:
        return None, None
    return below, lu


def _probes(size: int) -> tuple[np.ndarray, np.ndarray]:
    """The two probe vectors of the inertia factor's backward-error check: a smooth one (``cos k``) and a fixed
    pseudo-random one, so a factor that happens to be accurate on one probe's subspace is not taken on that alone."""

    return np.cos(np.arange(size)), np.random.default_rng(84).standard_normal(size)


def _spectrum_floor(st: dict) -> float:
    """A lower bound on ``H``'s eigenvalues: ``H = B + beta C A^-1 C^T >= B`` (the second term is positive
    semidefinite), and Gershgorin's bound on ``B``."""

    b = st["B"]
    diag = b.diagonal()
    off = np.asarray(abs(b).sum(axis=1)).ravel() - np.abs(diag)
    return float(np.min(diag - off))


def _nearest(op: LinearOperator, factor, n: int, shift: float, lanczos: bool = True) -> tuple[float, np.ndarray]:
    """The eigenvalue of ``op`` nearest ``shift`` and its unit eigenvector: shift-invert Lanczos with the factor of
    ``K(shift)``, or inverse iteration where Lanczos does not converge (no dense matrix: rows can have 1e4 nodes)."""

    inv = LinearOperator((n, n), matvec=lambda v: _newton_solve(factor, np.ravel(v)), dtype=float)
    v = np.linspace(1.0, 2.0, n)
    if lanczos and n > 1:
        try:
            values, vectors = eigsh(op, k=1, sigma=shift, which="LM", OPinv=inv, tol=1e-10, v0=v)
            return float(values[0]), vectors[:, 0]
        except (ArpackError, ArpackNoConvergence):
            pass
    v /= np.linalg.norm(v)
    for _ in range(INVERSE_ITERATIONS):
        v = inv @ v
        v /= np.linalg.norm(v)
    return float(v @ (op @ v)), v


def _dense_stability(st: dict, beta: float, scale: float) -> tuple[float, np.ndarray, int]:
    n = st["B"].shape[0]
    if n > DENSE_STABILITY_LIMIT:
        raise RuntimeError(
            f"the minimum check of the director solve could not read the inertia of the saddle-point matrix "
            f"({n} interior tilts, above the dense fallback's {DENSE_STABILITY_LIMIT})"
        )
    dense = _dense_hessian(st, beta)
    values, vectors = np.linalg.eigh(dense)
    return float(values[0] / scale), vectors[:, 0], int(np.count_nonzero(values < 0))


def _stability(st: dict, beta: float, scale: float) -> tuple[float, np.ndarray, int]:
    """The reduced Hessian's smallest eigenvalue (over ``scale``), its eigenvector and how many of its eigenvalues are
    negative (0: a minimum).

    The count is the inertia of ``K(0)`` (:func:`_inertia`). With none negative, the eigenvalue nearest zero is the
    smallest; otherwise the shift goes below the whole spectrum (:func:`_spectrum_floor`), where the nearest is again
    the smallest. The value is then confirmed by the inertia just below it (``EIGENVALUE_BRACKET``): where an
    eigenvalue lies below, the smallest is found by bisection on the inertia instead. Where the inertia cannot be
    read, a dense eigensolve stands in (up to ``DENSE_STABILITY_LIMIT`` tilts; a larger row raises)."""

    n = st["B"].shape[0]
    if n == 0:
        return math.inf, np.zeros(0), 0
    negatives, factor = _inertia(st, beta, 0.0)
    if negatives is None:
        return _dense_stability(st, beta, scale)
    floor = 0.0
    if negatives:
        diag = float(np.max(np.abs(st["B"].diagonal()))) or 1.0
        floor = min(_spectrum_floor(st), 0.0) - 1e-6 * diag
        below, factor = _inertia(st, beta, floor)
        if below != 0:
            return _dense_stability(st, beta, scale)
    op = _reduced_hessian(st, beta)
    value, vector = _nearest(op, factor, n, floor)
    delta = EIGENVALUE_BRACKET * (abs(value) + 1e-6 * (float(np.max(np.abs(st["B"].diagonal()))) or 1.0))
    if (value < 0) != (negatives > 0):
        return _dense_stability(st, beta, scale)
    below, _ = _inertia(st, beta, value - delta)
    if below is None:
        return _dense_stability(st, beta, scale)
    if below:  # Lanczos missed the smallest: bisect on the inertia between the floor and value - delta
        low, high = floor, value - delta
        for _ in range(BISECTION_STEPS):
            middle = 0.5 * (low + high)
            count, _ = _inertia(st, beta, middle)
            if count is None:
                return _dense_stability(st, beta, scale)
            low, high = (middle, high) if count == 0 else (low, middle)
            if high - low <= EIGENVALUE_BRACKET * abs(high):
                break
        _, factor = _inertia(st, beta, low)
        if factor is None:
            return _dense_stability(st, beta, scale)
        value, vector = _nearest(op, factor, n, low, lanczos=False)
        value = min(max(value, low), high)
    return float(value / scale), vector, negatives


def bottom_potential(s_um: np.ndarray, centres_um: np.ndarray, voltages_v: np.ndarray, pitch_um: float,
                     gap_um: float) -> np.ndarray:
    """The potential on ``z = 0`` at ``s_um`` (periodic row): each electrode's voltage across its width ``pitch -
    gap``, linear between two neighbours across the gap (module docstring, *Geometry*)."""

    n = len(voltages_v)
    start = centres_um[0] - 0.5 * pitch_um
    x = (np.asarray(s_um, dtype=float) - start) % (n * pitch_um)
    j = np.minimum(np.floor(x / pitch_um).astype(int), n - 1)
    local = x - j * pitch_um  # in [0, pitch)
    v = np.asarray(voltages_v, dtype=float)
    out = v[j].copy()
    if gap_um > 0:
        half = 0.5 * gap_um
        left = local < half
        right = local > pitch_um - half
        t = (local[left] + half) / gap_um
        out[left] = v[(j[left] - 1) % n] + t * (v[j[left]] - v[(j[left] - 1) % n])
        t = (local[right] - (pitch_um - half)) / gap_um
        out[right] = v[j[right]] + t * (v[(j[right] + 1) % n] - v[j[right]])
    return out


def solve_director_row(
    cell: Cell,
    voltages_v: Sequence[float],
    *,
    pitch_um: float,
    electrode_gap_um: float = 0.0,
    nodes_per_pixel: int = DEFAULT_NODES_PER_PIXEL,
    n_z: int = DEFAULT_N_Z_2D,
    tol: float = DEFAULT_TOL_2D,
    axis_azimuth_deg: float = 0.0,
    k22_pn: float | None = None,
    pad_pixels: int = 0,
    initial: np.ndarray | None = None,
    escapes: Escapes = "lower",
) -> RowDirector:
    """Solve the x-z director and potential of a periodic row of pixels driven at the RMS ``voltages_v`` (module
    docstring). ``pitch_um`` and ``electrode_gap_um`` (``0 <= g < pitch``) set the electrodes; ``axis_azimuth_deg`` the
    pattern axis in the device frame (0: along +X); ``k22_pn`` the twist constant, needed where the alignment azimuth is
    not along the axis (mod 180 deg). ``pad_pixels`` copies of the first and of the last pixel are added at the two
    ends (an edge-extended row: the wrap-around then sits that far from the pattern). ``initial``: node tilts ``(n_s,
    n_z + 1)`` to start from (default: each column's 1D solution at its bottom potential). ``escapes``: which side of a
    saddle's unstable mode is followed (module docstring, *Solve*): ``"lower"`` (default) the side of lower ``G`` at
    the push, ``"both"`` both sides of every saddle met, each minimized, the lowest minimum returned (one more
    minimization per saddle met on any path, and the minimization from the other side can meet saddles of its own:
    duplicate branches are not merged, so the worst case is ``2 ** MAX_SADDLE_RESTARTS`` minimizations; a side that
    does not reach a minimum is dropped, and the solve raises only where none does, saying how many sides failed).

    The potential on ``z = 0`` is sampled at the node columns only (``pitch / nodes_per_pixel`` apart, the first half a
    spacing from a pixel's edge): a gap no wider than that spacing holds no column and has no effect, and the call
    warns (:class:`UnresolvedGapWarning`)."""

    started = time.perf_counter()
    volts = np.asarray([float(v) for v in voltages_v], dtype=float)
    if volts.ndim != 1 or volts.size == 0 or not np.all(np.isfinite(volts)) or np.any(volts < 0):
        raise ValueError("voltages_v holds at least one finite RMS voltage >= 0")
    pitch, gap = float(pitch_um), float(electrode_gap_um)
    if not (math.isfinite(pitch) and pitch > 0):
        raise ValueError("pitch_um must be positive")
    if not (math.isfinite(gap) and 0 <= gap < pitch):
        raise ValueError("electrode_gap_um lies in [0, pitch_um)")
    if int(nodes_per_pixel) != nodes_per_pixel or nodes_per_pixel < 2:
        raise ValueError("nodes_per_pixel is an integer >= 2")
    if int(n_z) != n_z or n_z < 4:
        raise ValueError("n_z is an integer >= 4")
    if int(pad_pixels) != pad_pixels or pad_pixels < 0:
        raise ValueError("pad_pixels is an integer >= 0")
    if escapes not in ("lower", "both"):
        raise ValueError("escapes is 'lower' or 'both'")
    nodes_per_pixel, n_z, pad = int(nodes_per_pixel), int(n_z), int(pad_pixels)
    spacing = pitch / nodes_per_pixel
    if 0 < gap <= spacing:
        warnings.warn(f"the electrode gap ({gap:.4g} um) is no wider than the node columns' spacing ({spacing:.4g} um "
                      f"= pitch / nodes_per_pixel): no column lies in the gap, so the row is solved as without one; "
                      f"raise nodes_per_pixel above {pitch / gap:.4g} to resolve it", UnresolvedGapWarning,
                      stacklevel=_caller_stacklevel())
    relative = cell.alignment_azimuth_deg - float(axis_azimuth_deg)
    if abs(math.sin(math.radians(relative))) > 1e-12:
        if k22_pn is None:
            raise ValueError("the alignment azimuth is not along the pattern axis: lateral tilt gradients twist the "
                             "director, so give k22_pn (the azimuth is held fixed: a constrained approximation)")
    if k22_pn is not None and not (math.isfinite(float(k22_pn)) and float(k22_pn) > 0):
        raise ValueError("k22_pn must be positive")
    own = volts.size
    if pad:
        volts = np.concatenate([np.full(pad, volts[0]), volts, np.full(pad, volts[-1])])
    n_pix = volts.size
    centres = (np.arange(n_pix) - (n_pix - 1) / 2) * pitch
    hs_um = pitch / nodes_per_pixel
    s_start = centres[0] - 0.5 * pitch
    s_um = s_start + (np.arange(n_pix * nodes_per_pixel) + 0.5) * hs_um
    bottom = bottom_potential(s_um, centres, volts, pitch, gap)
    n_s = s_um.size
    row = _Row(cell, n_s, n_z, hs_um / cell.gap_um, relative, k22_pn)

    if initial is None:
        seeds: dict[float, DirectorProfile] = {}
        previous = None
        for v in sorted(set(bottom.tolist())):
            previous = solve_director(cell, v, n_z=n_z, tol=min(tol, 1e-10), initial=previous)
            seeds[v] = previous
        theta0 = np.stack([seeds[float(v)].tilt_rad for v in bottom])
    else:
        theta0 = np.array(initial, dtype=float)
        if theta0.shape != (n_s, n_z + 1):
            raise ValueError(f"initial holds the {(n_s, n_z + 1)} node tilts of this row")
    x = theta0.ravel()[row.inner].copy()

    best = _minimize_escaping(row, x, bottom, tol, escapes)
    st = best["st"]
    theta = st["theta"].reshape(n_s, n_z + 1)
    phi = st["phi"].reshape(n_s, n_z + 1)
    return RowDirector(
        cell=cell, pitch_um=pitch, electrode_gap_um=gap, axis_azimuth_deg=float(axis_azimuth_deg), k22_pn=k22_pn,
        pixel_voltages_v=volts, pixel_centres_um=centres, pixels=slice(pad, pad + own), s_start_um=s_start, s_um=s_um,
        u=np.linspace(0.0, 1.0, n_z + 1), tilt_rad=theta, potential_v=phi, bottom_v=bottom, converged=True,
        residual=best["residual"], step_rad=best["polish"], iterations=best["iterations"],
        tolerance=tol, energy=float(st["value"]), min_eigenvalue=best["min_eigenvalue"],
        seconds=time.perf_counter() - started,
    )


def _minimize_escaping(row, x: np.ndarray, bottom: np.ndarray, tol: float, escapes: Escapes) -> dict:
    """:func:`_minimize` from ``x``; with ``escapes="both"`` also from the other side of every saddle met, the lowest
    minimum returned (module docstring, *Solve*). Raises ``RuntimeError`` where no side reaches a minimum."""

    alternatives: list[tuple[np.ndarray, int, int]] = []
    try:
        best = _minimize(row, x, bottom, tol, 0, 0, alternatives if escapes == "both" else None)
        failure = None
    except RuntimeError as error:
        best, failure = None, error
    tried = failed = 0
    while alternatives:  # escapes="both": the other side of every saddle met, minimized in turn; the lowest G wins
        start, done_iterations, done_restarts = alternatives.pop(0)
        tried += 1
        try:
            other = _minimize(row, start, bottom, tol, done_iterations, done_restarts, alternatives)
        except RuntimeError:
            failed += 1
            continue
        if best is None or other["st"]["value"] < best["st"]["value"]:
            best = other
    if best is None:
        if tried:  # escapes="both": every side failed, not only the first path
            raise RuntimeError(f"{failure} (the first path); the other side of each of the {tried} saddle(s) met "
                               f"did not reach a minimum either ({failed} of {tried} failed)") from failure
        raise failure
    return best


def _minimize(row: _Row, x: np.ndarray, bottom: np.ndarray, tol: float, iterations: int, restarts: int,
              alternatives: list | None) -> dict:
    """Damped Newton from the interior tilts ``x`` to a minimum (module docstring, *Solve*), counting on from
    ``iterations`` and ``restarts``. Where ``alternatives`` is a list, the other side of every saddle left is appended
    to it (its start, the iterations and the pushes so far). Raises ``RuntimeError`` where no minimum is reached."""

    beta, step_tol = row.beta, STEP_TOL_FACTOR * tol
    # the Newton systems' solver: the row's own where it has one (the 3D tile reuses factors), else a sparse LU
    newton_factor = getattr(row, "newton_factor", _newton_factor)
    st = row.state(x, bottom)
    mu = 0.0
    converged, newton, newton_step, polish = False, None, math.inf, 0.0
    residual = row.residual(st["grad"])
    # the inertia of the last stationary point checked; -1 once an iterate has moved on from it
    min_eig, negatives = math.nan, -1
    while True:
        residual = row.residual(st["grad"])
        factor = newton_factor(st, beta, 0.0)
        newton = None if factor is None else _newton_solve(factor, st["grad"])
        if newton is not None:
            newton = -newton
            newton_step = float(np.max(np.abs(newton))) if newton.size else 0.0
            descent = float(st["grad"] @ newton) < 0 or newton_step == 0.0
        else:
            newton, newton_step, descent = None, math.inf, False
        if residual < tol or (descent and newton_step <= step_tol):
            polish = 0.0
            if newton is not None:  # polish, as solve_director does; the polished state is checked and returned
                polished = row.state(x + newton, bottom)
                after = row.residual(polished["grad"])
                # kept unless it leaves tol and the converged state's residual both behind (the converged state, which
                # passed the test, is then checked and returned)
                if after <= tol or after <= residual:
                    x, st, residual, polish = x + newton, polished, after, newton_step
            min_eig, mode, negatives = _stability(st, beta, row.eigen_scale)
            if negatives == 0:
                converged = True
                break
            if restarts >= MAX_SADDLE_RESTARTS or iterations >= MAX_ITERATIONS:
                break
            # a saddle: leave it along its most unstable mode, to the side where G is lower, and minimize again
            restarts += 1
            push = SADDLE_PUSH_RAD * mode / np.max(np.abs(mode))
            sides = [row.state(x + sign * push, bottom) for sign in (1.0, -1.0)]
            side = 0 if sides[0]["value"] <= sides[1]["value"] else 1
            iterations += 1
            if alternatives is not None:
                alternatives.append((x + (1.0, -1.0)[1 - side] * push, iterations, restarts))
            x, st = x + (1.0, -1.0)[side] * push, sides[side]
            mu, negatives = 0.0, -1
            continue
        if iterations >= MAX_ITERATIONS:
            break
        scale = float(np.max(np.abs(st["B"].diagonal()))) or 1.0
        accepted = False
        for _ in range(40):
            if mu == 0.0 and descent:
                step = newton.copy()
            else:
                mu = max(mu, 1e-8 * scale)
                damped = newton_factor(st, beta, mu)
                step = None if damped is None else _newton_solve(damped, st["grad"])
                if step is None:
                    mu *= 10.0
                    continue
                step = -step
            biggest = float(np.max(np.abs(step)))
            if biggest > MAX_STEP_RAD:
                step *= MAX_STEP_RAD / biggest
            trial = row.state(x + step, bottom)
            # lower G; within its rounding (near convergence), a lower residual
            slack = 1e-12 * max(abs(st["value"]), 1.0)
            if (trial["value"] < st["value"]
                    or (trial["value"] <= st["value"] + slack and row.residual(trial["grad"]) < residual)):
                x, st = x + step, trial
                mu = 0.0 if mu < 1e-6 * scale else mu / 10.0
                accepted = True
                break
            mu = max(10.0 * mu, 1e-8 * scale)
        iterations += 1
        if not accepted:
            break
    if not converged:
        pushes = f" and {restarts} push(es) along an unstable mode" if restarts else ""
        if negatives > 0:  # the last iterate is a stationary point, and a saddle
            raise RuntimeError(
                f"the {row.label} director solve did not converge to a minimum: the reduced Hessian keeps {negatives} negative "
                f"eigenvalue(s) (smallest {min_eig:.3e}) after {restarts} pushes along an unstable mode and "
                f"{iterations} iterations"
            )
        raise RuntimeError(
            f"the {row.label} director solve did not converge (residual {residual:.3e} > tol {tol:.1e} and Newton step "
            f"{newton_step:.3e} rad > {step_tol:.2e} rad, after {iterations} iterations{pushes})"
        )
    return {"st": st, "residual": residual, "polish": polish, "iterations": iterations, "min_eigenvalue": min_eig}


#: How many cell gaps of edge-extended pixels ``boundary="edge"`` adds at each end of a row (the director's lateral
#: response decays by about ``exp(-pi s / d)``: ``exp(-3 pi)``, about ``1e-4``, at the wrap-around).
EDGE_PAD_GAPS = 3.0


@dataclass(frozen=True)
class Director2D:
    """The options of the solved inter-pixel transition of :func:`~os_optics_lc.subpixel_field` (and
    :func:`os_optics_lc.engine.subpixel_samples`), in place of the declared Gaussian:

    * ``electrode_gap_um``: the gap between neighbouring electrodes along the pattern axis; ``None`` (default):
      ``pitch (1 - sqrt(fill_factor))``, the electrode taken as the active aperture.
    * ``nodes_per_pixel``, ``n_z``, ``tol``: the grid and tolerance of :func:`solve_director_row`. The samples are
      computed on this grid, the per-pixel tables on their own ``n_z`` (128 by default): in a uniform region they
      differ by the 1D discretization (up to about 0.023 rad of retardance at ``n_z`` 32 for the synthetic test
      cells: 0.012 VA, 0.023 ECB).
    * ``k22_pn``: the twist constant, needed where the alignment azimuth is not along the pattern axis.
    * ``escapes``: as :func:`solve_director_row` (``"lower"``, default; ``"both"``: the lower minimum of both sides of
      every saddle).
    * ``boundary``: ``"edge"`` (default) extends the edge pixels beyond the array, as the Gaussian transition does
      (``EDGE_PAD_GAPS`` cell gaps of padding at each end, then periodic); ``"periodic"`` takes the row as one period
      of a pattern that repeats (a grating tiling the panel)."""

    electrode_gap_um: float | None = None
    nodes_per_pixel: int = DEFAULT_NODES_PER_PIXEL
    n_z: int = DEFAULT_N_Z_2D
    tol: float = DEFAULT_TOL_2D
    k22_pn: float | None = None
    boundary: Boundary = "edge"
    escapes: Escapes = "lower"

    def __post_init__(self) -> None:
        if self.boundary not in ("edge", "periodic"):
            raise ValueError("boundary is 'edge' or 'periodic'")
        if self.escapes not in ("lower", "both"):
            raise ValueError("escapes is 'lower' or 'both'")
        if self.electrode_gap_um is not None:
            gap = float(self.electrode_gap_um)
            if not (math.isfinite(gap) and gap >= 0):
                raise ValueError("electrode_gap_um is a finite gap >= 0 (or None: from the fill factor)")

    def pad_pixels(self, cell: Cell, pitch_um: float) -> int:
        return 0 if self.boundary == "periodic" else int(math.ceil(EDGE_PAD_GAPS * cell.gap_um / pitch_um))


@dataclass(frozen=True)
class RowResponse:
    """The local-column reflection of a solved row at every node column (module docstring, *Optics*): ``s_um`` the
    columns, ``jones`` their reflection matrices (device frame, relative to an ideal mirror), ``phase_rad`` the
    modulated phase (continuous along the row from the first column, :func:`numpy.unwrap`), ``retardance_rad`` that
    phase less the orthogonal one, ``amplitude`` the modulated amplitude."""

    s_um: np.ndarray
    jones: np.ndarray
    phase_rad: np.ndarray
    retardance_rad: np.ndarray
    amplitude: np.ndarray
    period_um: float
    wavelength_nm: float
    scope: str = field(default="local-column optics of a 2D x-z director solution")

    def order_efficiency(self, order: int) -> float:
        """The share of the incident power (normal incidence, polarized along the modulated axis, an ideal mirror's
        reflection = 1) diffracted into ``order`` by the periodic row: ``|mean(a e^{-2 pi i order s / P})|^2`` of the
        modulated element ``a = amplitude exp(i retardance)`` over the equally spaced columns (exact for the sampled
        field's Fourier series)."""

        a = self.amplitude * np.exp(1j * self.retardance_rad)
        kernel = np.exp(-2j * math.pi * int(order) * (self.s_um - self.s_um[0]) / self.period_um)
        return float(abs(np.mean(a * kernel)) ** 2)


def row_response(row: RowDirector, wavelength_nm: float, *, method: Method = "jones",
                 incident: Incident | None = None) -> RowResponse:
    """:func:`~os_optics_lc.reflect` of every node column of ``row`` as a uniform cell (the local-column optics)."""

    if incident is None:
        a = math.radians(row.cell.alignment_azimuth_deg)
        incident = Incident((math.cos(a), math.sin(a)))
    results = [_reflect(row.cell, wavelength_nm, director=row.column(i), incident=incident, method=method)[0]
               for i in range(len(row.s_um))]
    phase = np.unwrap(np.array([r.phase_rad for r in results]))
    ortho = np.unwrap(np.array([r.orthogonal_phase_rad for r in results]))
    return RowResponse(
        s_um=row.s_um.copy(), jones=np.array([r.jones_matrix for r in results]), phase_rad=phase,
        retardance_rad=phase - ortho, amplitude=np.array([r.amplitude for r in results]), period_um=row.period_um,
        wavelength_nm=float(wavelength_nm),
    )


__all__ = [
    "DEFAULT_NODES_PER_PIXEL",
    "DEFAULT_N_Z_2D",
    "DEFAULT_TOL_2D",
    "EDGE_PAD_GAPS",
    "Director2D",
    "RowDirector",
    "RowResponse",
    "UnresolvedGapWarning",
    "bottom_potential",
    "row_response",
    "solve_director_row",
]
