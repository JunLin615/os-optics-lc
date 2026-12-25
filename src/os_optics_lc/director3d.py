"""Three-dimensional (x-y-z) nematic director of a doubly periodic tile of pixels (issue #10): x-y patterns.

Opt-in. :func:`~os_optics_lc.solve_director_row` (``director2d.py``) solves a row of pixels, a pattern that varies along
one in-plane axis, with the azimuth held at the alignment's. This module solves the director, tilt and azimuth both
free, and the electric potential together on a tile of pixels that varies along both in-plane axes (a vortex, a lens
or a checkerboard tile), periodic along both: the fringing field and the lateral elasticity of an x-y pattern are
results, not inputs, and the azimuth turns where they turn it.

Geometry. ``N_r x N_c`` pixels (``voltages_v[row][column]``, os-optics indexing: column 0 at -X, row 0 at +Y) of pitch
``(p_x, p_y)`` between ``z = 0`` (the pixel electrodes, which are the mirror) and ``z = d`` (the common counter electrode
at 0 V), periodic with period ``(N_c p_x, N_r p_y)``. Pixel ``(r, c)`` drives its electrode, ``(p_x - g_x) x (p_y -
g_y)`` about its centre, at RMS voltage ``V_rc``. Across a gap the potential on ``z = 0`` is taken linear between the
two electrodes (bilinear between the four at a corner where two gaps cross): the separable extension of the row's
idealisation (``director2d.py``, *Geometry*), so a pattern uniform along one axis has the row's potential. It enters at
the node columns only (a gap no wider than their spacing has no effect, :class:`~os_optics_lc.UnresolvedGapWarning`).
Every pixel shares one waveform shape and polarity (frame inversion), so the RMS potentials combine linearly; PWM or
bit-plane drive breaks this.

Director. A unit vector with two free angles, in the frame ``(a, b, z)`` of the alignment azimuth ``a`` (``b`` the
in-plane direction ``a`` turned +90 deg toward +Y):

    n = cos(theta) cos(phi) a + sin(phi) b + sin(theta) cos(phi) z,

``theta`` the tilt within the plane of ``a`` and +Z (the 1D and 2D solvers' tilt where ``phi = 0``), ``phi`` the
director's angle out of that plane (a twist about +Z for small tilts). The chart is singular only at ``n = +-b`` (the
director in the substrate plane across the alignment), far from every state of an ECB or VA cell; unlike tilt and
azimuth it is regular at ``n = +-z`` (the vertical director of a VA cell). The true tilt from the substrate is
``asin(sin(theta) cos(phi))``, the azimuth ``a + atan2(sin(phi), cos(theta) cos(phi))``. Strong anchoring on both
plates: ``theta`` = the pretilt and ``phi = 0``. The Frank-Oseen energy

    F_el = integral 1/2 [ K11 (div n)^2 + K22 (n . curl n)^2 + K33 |n x curl n|^2 ] dV

(the saddle-splay term integrates to the boundary, where strong anchoring and periodicity make it constant) is
``1/2 g^T M(theta, phi) g`` in the six angle gradients ``g = (grad theta, grad phi)``, with ``M = K11 c c^T + K22 t t^T
+ K33 B^T B``: ``div n = c . g``, ``n . curl n = t . g`` and ``n x curl n = B g`` (``c = (n_theta, n_phi)``, ``t =
(n_theta x n, n_phi x n)``, ``B = -(n_theta n^T, n_phi n^T)``, ``n_theta`` and ``n_phi`` the director's derivatives).
``K22`` is required (``k22_pn``): any x-y pattern twists the director. The electric part is the co-energy of the
self-consistent potential at fixed electrode potentials, ``G[n] = F_el - min_phi integral 1/2 eps0 grad(phi) . eps(n)
grad(phi) dV`` with ``eps = eps_perp I + delta_eps n n^T``, whose stationary potential solves Gauss's law ``div(eps
grad phi) = 0``.

Discretization. In reduced coordinates ``(x / d, y / d, z / d)``; nodes on ``n_z + 1`` levels and ``nodes_per_pixel``
cell-centred columns per pixel along each axis (as the row's). The row's rule, extended: each diagonal block of ``M``
and of ``eps`` (the products of the gradients along one axis) on the node edges along that axis (midpoint angles, the
edge's difference; edges in the two plates' planes at half weight), each off-diagonal block (gradients along two axes)
at the centre of each cell of eight nodes (their mean angles, centred differences). For a pattern uniform along y with
``phi = 0`` this is the row's discrete functional times the tile's width, column by column; for a uniform tile, the 1D
solver's. Second order, no zero-energy (hourglass) mode. ``azimuth="fixed"`` holds ``phi = 0`` (the row's constrained
approximation, on a tile).

Solve. As the row's (``director2d.py``, *Solve*), on the same code: damped Newton on the reduced functional with the
potential re-solved at every iterate (sparse LU), the Newton step from the symmetric indefinite saddle-point system in
(angles, potential), factorized once and then solved by GMRES preconditioned with the last factor (an inexact Newton
step, accepted at a relative residual of ``KRYLOV_ACCEPT``; a fresh factor where GMRES does not get there); converged at
a dimensionless Euler-Lagrange residual ``max |dG/dx_i| / (h_x h_y h_z K11 d)`` below ``tol`` or a full Newton step
below ``tol / 8`` rad, polished; then checked to be a minimum by the inertia of the saddle-point matrix (Haynsworth,
Sylvester: its reduced Hessian over the free angles positive definite), the smallest eigenvalue by shift-invert Lanczos
confirmed by the inertia just below it; a saddle is left along its most unstable mode and minimized again (``escapes``
as the row's). A solve that does not converge to a minimum raises ``RuntimeError``, and so does one whose state comes
within ``CHART_MARGIN_DEG`` of the chart's singular direction (an x-y pattern's lateral field across the alignment can
turn the director far toward it: up to 77 deg out of the alignment's plane for an ECB vortex of 1 to 5 V without
electrode gaps). Where more than one minimum exists, it returns the one its seed (each column's 1D solution at its own
bottom potential, ``phi = 0``) and its escapes lead to: a true minimum, not proof of the ground state.

Optics. :meth:`TileDirector.profile_at` gives the 1D profile of the column at any ``(x, y)`` (bilinear between the
four node columns about it), with the azimuth of each node where it varies across the gap
(:attr:`~os_optics_lc.DirectorProfile.azimuth_profile_deg`), which :func:`~os_optics_lc.reflect` takes as a uniform
cell (each sublayer a retarder at its own azimuth in the Jones round trip, a tensor at its own azimuth in the Berreman
one): the *local-column* optical approximation. No lateral propagation, diffraction or waveguiding inside the cell,
which columns narrower than the gap do not strictly allow: an approximation, stated.

Cost. The saddle-point system has three unknowns per interior node, coupled to 26 neighbours, and its sparse LU fills
quickly with the grid: a 4 x 4 tile of 3.74 um pixels at the defaults (16 x 16 x 13 nodes, about 8.4k unknowns) with a
1.2 um electrode gap, which the 0.94 um columns resolve, takes 8 to 32 s and about 0.8 GB single-threaded; with no gap
(or one the grid does not resolve) 10 to 41 s, and a 1 / 5 V ECB checkerboard reaches the chart's singular direction
after about 100 to 115 s and raises (the range of the machines measured: times scale with the machine;
``docs/MODEL_BOUNDARIES.md``).
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Literal

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres, splu

from .cell import EPSILON_0, Cell, _caller_stacklevel
from .director import DirectorProfile, solve_director
from .director2d import (
    _ORDERING,
    _SYMMETRIC,
    EDGE_PAD_GAPS,
    Boundary,
    Escapes,
    UnresolvedGapWarning,
    _minimize_escaping,
    _saddle_matrix,
)
from .optics import Incident, Method, _reflect, _rotation

#: Default number of node columns per pixel along each in-plane axis.
DEFAULT_NODES_PER_PIXEL_3D = 4
#: Default number of intervals across the liquid-crystal layer.
DEFAULT_N_Z_3D = 12
#: Default convergence tolerance on the dimensionless Euler-Lagrange residual.
DEFAULT_TOL_3D = 1e-9

#: Most preconditioned GMRES iterations a Newton system takes before it is factorized afresh.
KRYLOV_ITERATIONS = 12
#: Relative residual GMRES aims at on a Newton system, and the largest true relative residual accepted (an inexact
#: Newton step: the convergence test reads the gradient itself, and the minimum check uses exact factors).
KRYLOV_TOL = 1e-10
KRYLOV_ACCEPT = 1e-7
#: A solved state whose director comes within this angle (deg) of the chart's singular direction ``n = +-b`` (module
#: docstring, *Director*) raises: the chart is not regular enough there for its minimum check.
CHART_MARGIN_DEG = 5.0

Azimuth = Literal["free", "fixed"]


def _axis_ramp(s: np.ndarray, start: float, pitch: float, gap: float, n: int) -> tuple[np.ndarray, np.ndarray,
                                                                                         np.ndarray]:
    """``(lo, hi, w)`` along one axis of the tile: the potential on ``z = 0`` at ``s`` is ``(1 - w) V[lo] + w V[hi]``
    (its electrode's, ``w = 0``, or linear across a gap between two neighbours; periodic)."""

    x = (np.asarray(s, dtype=float) - start) % (n * pitch)
    j = np.minimum(np.floor(x / pitch).astype(int), n - 1)
    local = x - j * pitch
    lo, hi, w = j.copy(), j.copy(), np.zeros(x.shape)
    if gap > 0:
        half = 0.5 * gap
        left = local < half
        right = local > pitch - half
        lo[left] = (j[left] - 1) % n
        w[left] = (local[left] + half) / gap
        hi[right] = (j[right] + 1) % n
        w[right] = (local[right] - (pitch - half)) / gap
    return lo, hi, w


def tile_bottom_potential(x_um: np.ndarray, y_um: np.ndarray, voltages_xy: np.ndarray, pitch_um: Sequence[float],
                          gap_um: Sequence[float], start_um: Sequence[float]) -> np.ndarray:
    """The potential on ``z = 0`` at the points ``(x_um[i], y_um[j])``, shape ``(len(x_um), len(y_um))``, of a periodic
    tile whose pixel ``[jx, jy]`` (x and y increasing) is at ``voltages_xy[jx, jy]`` and whose first pixel's lower-left
    corner is ``start_um`` (module docstring, *Geometry*)."""

    v = np.asarray(voltages_xy, dtype=float)
    nx, ny = v.shape
    lx, hx, wx = _axis_ramp(x_um, start_um[0], pitch_um[0], gap_um[0], nx)
    ly, hy, wy = _axis_ramp(y_um, start_um[1], pitch_um[1], gap_um[1], ny)
    out = np.zeros((len(lx), len(ly)))
    for ix, fx in ((lx, 1 - wx), (hx, wx)):
        for iy, fy in ((ly, 1 - wy), (hy, wy)):
            out += fx[:, None] * fy[None, :] * v[ix[:, None], iy[None, :]]
    return out


@dataclass(frozen=True)
class TileDirector:
    """A solved tile (module docstring). ``x_um`` / ``y_um``: the node columns along each axis (cell centres,
    increasing; the tile is periodic with period ``period_um``); ``u``: the ``n_z + 1`` reduced heights (0 at the
    mirror); ``theta_rad``, ``phi_rad`` (the chart's angles) and ``potential_v``: ``(n_x, n_y, n_z + 1)`` on the nodes;
    ``bottom_v``: the potential imposed on ``z = 0`` at each column. ``pixel_voltages_v``: the tile's pixels,
    ``[row][column]`` in os-optics indexing (padding included for an edge-extended tile; ``rows`` / ``columns`` select
    the pattern's own), ``pixel_x_um`` / ``pixel_y_um`` their centres. ``residual``, ``step_rad``, ``iterations``,
    ``tolerance``, ``energy`` (the reduced discrete ``G / (K11 d)``, dimensionless), ``min_eigenvalue`` (the reduced
    Hessian's smallest eigenvalue over ``h_x h_y h_z``), ``seconds``: as :class:`~os_optics_lc.RowDirector`."""

    cell: Cell
    pitch_um: tuple[float, float]
    electrode_gap_um: tuple[float, float]
    k22_pn: float
    azimuth: Azimuth
    pixel_voltages_v: np.ndarray
    pixel_x_um: np.ndarray
    pixel_y_um: np.ndarray
    rows: slice
    columns: slice
    x_um: np.ndarray
    y_um: np.ndarray
    u: np.ndarray
    theta_rad: np.ndarray
    phi_rad: np.ndarray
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
        return len(self.x_um) // self.pixel_voltages_v.shape[1]

    @property
    def period_um(self) -> tuple[float, float]:
        rows, columns = self.pixel_voltages_v.shape
        return self.pitch_um[0] * columns, self.pitch_um[1] * rows

    def _vector(self, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        a = math.radians(self.cell.alignment_azimuth_deg)
        na, nb, nz = np.cos(theta) * np.cos(phi), np.sin(phi), np.sin(theta) * np.cos(phi)
        return np.stack([na * math.cos(a) - nb * math.sin(a), na * math.sin(a) + nb * math.cos(a), nz], axis=-1)

    def director(self) -> np.ndarray:
        """The unit director ``(n_x, n_y, n_z)`` (device frame) on the nodes, shape ``(n_x, n_y, n_z + 1, 3)``."""

        return self._vector(self.theta_rad, self.phi_rad)

    @property
    def tilt_rad(self) -> np.ndarray:
        """The tilt from the substrate plane on the nodes, ``asin(sin(theta) cos(phi))``."""

        return np.arcsin(np.clip(np.sin(self.theta_rad) * np.cos(self.phi_rad), -1.0, 1.0))

    def column(self, ix: int, iy: int) -> DirectorProfile:
        """The 1D profile of node column ``(ix, iy)``."""

        return self._profile(self.theta_rad[ix, iy], self.phi_rad[ix, iy], self.potential_v[ix, iy],
                             float(self.bottom_v[ix, iy]))

    def profile_at(self, x_um: float, y_um: float) -> DirectorProfile:
        """The 1D profile of the column at ``(x_um, y_um)`` (bilinear between the four node columns about it,
        periodic): what :func:`~os_optics_lc.reflect` takes in the local-column optics. ``voltage_v`` is the
        interpolated bottom potential."""

        nx, ny = len(self.x_um), len(self.y_um)
        hx, hy = self.pitch_um[0] / self.nodes_per_pixel, self.pitch_um[1] / self.nodes_per_pixel
        fx, fy = (float(x_um) - self.x_um[0]) / hx, (float(y_um) - self.y_um[0]) / hy
        i, j = math.floor(fx), math.floor(fy)
        wx, wy = fx - i, fy - j
        theta = np.zeros(self.n_z + 1)
        phi = np.zeros(self.n_z + 1)
        pot = np.zeros(self.n_z + 1)
        bottom = 0.0
        for di, fi in ((0, 1 - wx), (1, wx)):
            for dj, fj in ((0, 1 - wy), (1, wy)):
                f = fi * fj
                if f == 0.0:
                    continue
                a, b = (i + di) % nx, (j + dj) % ny
                theta = theta + f * self.theta_rad[a, b]
                phi = phi + f * self.phi_rad[a, b]
                pot = pot + f * self.potential_v[a, b]
                bottom += f * float(self.bottom_v[a, b])
        return self._profile(theta, phi, pot, bottom)

    def _profile(self, theta: np.ndarray, phi: np.ndarray, phi_v: np.ndarray, voltage: float) -> DirectorProfile:
        gap = self.cell.gap_um
        field_ = -np.diff(phi_v) / (gap / self.n_z)
        if not np.any(phi):  # in the plane of the alignment: the 1D (and 2D) solvers' profile
            tilt, profile = np.array(theta, dtype=float), None
        else:
            tilt = np.arcsin(np.clip(np.sin(theta) * np.cos(phi), -1.0, 1.0))
            profile = self.cell.alignment_azimuth_deg + np.degrees(np.arctan2(np.sin(phi), np.cos(theta) * np.cos(phi)))
        return DirectorProfile(
            gap_um=gap, voltage_v=voltage, u=self.u, tilt_rad=tilt, field_v_per_um=field_,
            azimuth_deg=self.cell.alignment_azimuth_deg, pretilt_deg=self.cell.pretilt_deg, converged=self.converged,
            residual=self.residual, iterations=self.iterations, tolerance=self.tolerance,
            threshold_v=self.cell.threshold_v, step_rad=self.step_rad, azimuth_profile_deg=profile,
        )


def _splits(order: tuple[int, ...]):
    """Every way to share the angle derivatives ``order`` between two factors (the product rule)."""

    for mask in product((0, 1), repeat=len(order)):
        yield (tuple(a for a, m in zip(order, mask) if m == 0), tuple(a for a, m in zip(order, mask) if m == 1))


class _Points:
    """One kind of evaluation point of the discrete functional (module docstring, *Discretization*): ``nodes`` ``(n,
    P)``, the angles at the point the mean of the nodes' (``mean`` ``(P,)``), the gradient along ``dirs`` from
    ``grad`` ``(len(dirs), P)``, the weight ``volume`` ``(n,)``; ``off_diagonal``: only the products of gradients along
    two different axes (cell centres), else only along the one axis (edges)."""

    def __init__(self, nodes, mean, dirs, grad, volume, off_diagonal):
        self.nodes, self.mean, self.dirs, self.grad = nodes, mean, list(dirs), np.asarray(grad, dtype=float)
        self.volume, self.off_diagonal = volume, off_diagonal
        p = nodes.shape[1]
        nd = len(self.dirs)
        # angles' map: q = (theta, phi, g_(d, alpha)) from the local dofs (p, alpha) -> 2 p + alpha
        jac = np.zeros((2 + 2 * nd, 2 * p))
        for alpha in range(2):
            jac[alpha, alpha::2] = mean
            for d in range(nd):
                jac[2 + 2 * d + alpha, alpha::2] = self.grad[d]
        self.jac = jac
        mask = np.ones((2 * nd, 2 * nd))
        if off_diagonal:
            for d in range(nd):
                mask[2 * d:2 * d + 2, 2 * d:2 * d + 2] = 0.0
        self.mask = mask
        mask_e = np.ones((nd, nd)) - (np.eye(nd) if off_diagonal else 0.0)
        self.mask_e = mask_e
        self.angle_dofs = (2 * nodes[:, :, None] + np.arange(2)[None, None, :]).reshape(len(nodes), 2 * p)


class _Krylov:
    """A Newton system ``K x = b`` solved by GMRES preconditioned with an earlier exact factor of a nearby system; where
    it does not converge in ``KRYLOV_ITERATIONS``, ``K`` is factorized afresh (and becomes the preconditioner); where
    that factor is exactly singular, ``solve`` returns ``None``, as ``director2d._newton_factor`` does for the factor, so
    the Newton loop damps the step instead."""

    def __init__(self, kkt: sp.csc_matrix, tile: _Tile):
        self.kkt, self.tile, self.shape = kkt, tile, kkt.shape

    def solve(self, rhs: np.ndarray) -> np.ndarray | None:
        rhs = np.asarray(rhs, dtype=float)
        lu = self.tile._preconditioner
        scale = float(np.linalg.norm(rhs))
        if scale == 0.0:
            return np.zeros_like(rhs)
        guess = lu.solve(rhs)
        op = LinearOperator(self.shape, matvec=lu.solve, dtype=float)
        x, _ = gmres(self.kkt, rhs, x0=guess, M=op, rtol=KRYLOV_TOL, atol=0.0, restart=KRYLOV_ITERATIONS, maxiter=1)
        if np.all(np.isfinite(x)) and np.linalg.norm(self.kkt @ x - rhs) <= KRYLOV_ACCEPT * scale:
            return x
        lu = self.tile._factor(self.kkt)
        return None if lu is None else lu.solve(rhs)


class _Tile:
    """The reduced discrete functional of a tile (module docstring): node ``(ix, iy, k)`` is ``(ix n_y + iy) (n_z + 1)
    + k``; angle dof ``2 node + alpha`` (``alpha`` 0: theta, 1: phi)."""

    label = "3D"

    def __init__(self, cell: Cell, n_x: int, n_y: int, n_z: int, hx: float, hy: float, k22_pn: float,
                 azimuth: Azimuth):
        mat = cell.material
        self.kappa = (1.0, float(k22_pn) / mat.k11_pn, mat.k33_pn / mat.k11_pn)
        self.eps_perp, self.deps = mat.eps_perp, mat.delta_eps
        self.beta = EPSILON_0 / (mat.k11_pn * 1e-12)  # 1 / V^2
        a = math.radians(cell.alignment_azimuth_deg)
        self.ca, self.sa = math.cos(a), math.sin(a)
        self.n_x, self.n_y, self.n_z = n_x, n_y, n_z
        self.hx, self.hy, self.hz = hx, hy, 1.0 / n_z
        self.size = n_x * n_y * (n_z + 1)
        vol = hx * hy * self.hz

        def node(i, j, k):
            return ((np.asarray(i) % n_x) * n_y + (np.asarray(j) % n_y)) * (n_z + 1) + np.asarray(k)

        pts = []
        i, j, k = (g.ravel() for g in np.meshgrid(np.arange(n_x), np.arange(n_y), np.arange(n_z + 1), indexing="ij"))
        plate = np.where((k == 0) | (k == n_z), 0.5, 1.0)
        for d, (di, dj), h in ((0, (1, 0), hx), (1, (0, 1), hy)):
            pts.append(_Points(np.stack([node(i, j, k), node(i + di, j + dj, k)], axis=1), np.array([0.5, 0.5]), [d],
                               [[-1 / h, 1 / h]], vol * plate, False))
        i, j, k = (g.ravel() for g in np.meshgrid(np.arange(n_x), np.arange(n_y), np.arange(n_z), indexing="ij"))
        pts.append(_Points(np.stack([node(i, j, k), node(i, j, k + 1)], axis=1), np.array([0.5, 0.5]), [2],
                           [[-1 / self.hz, 1 / self.hz]], np.full(i.size, vol), False))
        corners = list(product((0, 1), repeat=3))
        grad = [[(2 * c[d] - 1) / (4 * h) for c in corners] for d, h in enumerate((hx, hy, self.hz))]
        pts.append(_Points(np.stack([node(i + c[0], j + c[1], k + c[2]) for c in corners], axis=1),
                           np.full(8, 0.125), [0, 1, 2], grad, np.full(i.size, vol), True))
        self.points = pts

        kk = np.arange(self.size) % (n_z + 1)
        self.inner = np.flatnonzero((kk > 0) & (kk < n_z))
        self.outer = np.flatnonzero((kk == 0) | (kk == n_z))
        self.bottom_nodes = np.flatnonzero(kk == 0)
        alphas = (0, 1) if azimuth == "free" else (0,)
        self.free = np.sort(np.concatenate([2 * self.inner + alpha for alpha in alphas]))
        self.boundary = np.zeros(2 * self.size)
        self.boundary[0::2] = math.radians(cell.pretilt_deg)
        self._patterns: dict[str, tuple] = {}

    # ----------------------------------------------------------------------------------------------- director algebra
    def _derivatives(self, theta: np.ndarray, phi: np.ndarray) -> dict:
        """``D[(p, q)]``: ``d^(p + q) n / d theta^p d phi^q`` in the device frame, ``(n, 3)``, for ``p + q <= 3``."""

        ct, st, cp, sp_ = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
        cos_t = (ct, -st, -ct, st)
        sin_t = (st, ct, -st, -ct)
        cos_p = (cp, -sp_, -cp, sp_)
        sin_p = (sp_, cp, -sp_, -cp)
        zero = np.zeros_like(theta)
        out = {}
        for p in range(4):
            for q in range(4 - p):
                na = cos_t[p] * cos_p[q]
                nb = sin_p[q] if p == 0 else zero
                nz = sin_t[p] * cos_p[q]
                out[(p, q)] = np.stack([na * self.ca - nb * self.sa, na * self.sa + nb * self.ca, nz], axis=-1)
        return out

    @staticmethod
    def _d(derivs: dict, angles: tuple[int, ...]) -> np.ndarray:
        p = sum(1 for a in angles if a == 0)
        return derivs[(p, len(angles) - p)]

    def _frank(self, theta: np.ndarray, phi: np.ndarray, dirs: list[int], hessian: bool):
        """``M`` ``(n, m, m)``, ``dM/d angle`` ``(n, 2, m, m)`` and (``hessian``) ``d2M`` ``(n, 2, 2, m, m)`` of the
        elastic energy ``1/2 g^T M g`` in the gradients ``g_(d, alpha)`` (``m = 2 len(dirs)``, index ``2 d +
        alpha``)."""

        derivs = self._derivatives(theta, phi)
        d = self._d
        n_pts, nd = theta.size, len(dirs)
        m = 2 * nd

        def l_matrix(term: int, order: tuple[int, ...]) -> np.ndarray:
            rows = 3 if term == 2 else 1
            out = np.zeros((n_pts, rows, m))
            for alpha in range(2):
                if term == 0:  # splay: (d_order n_alpha)_dir
                    vec = d(derivs, (alpha, *order))
                    for j, direction in enumerate(dirs):
                        out[:, 0, 2 * j + alpha] = vec[:, direction]
                elif term == 1:  # twist: d_order (n_alpha x n)
                    vec = sum(np.cross(d(derivs, (alpha, *s1)), d(derivs, s2)) for s1, s2 in _splits(order))
                    for j, direction in enumerate(dirs):
                        out[:, 0, 2 * j + alpha] = vec[:, direction]
                else:  # bend: -d_order (n_alpha n_dir)
                    for s1, s2 in _splits(order):
                        left, right = d(derivs, (alpha, *s1)), d(derivs, s2)
                        for j, direction in enumerate(dirs):
                            out[:, :, 2 * j + alpha] -= left * right[:, direction:direction + 1]
            return out

        mat = np.zeros((n_pts, m, m))
        first = np.zeros((n_pts, 2, m, m))
        second = np.zeros((n_pts, 2, 2, m, m)) if hessian else None
        for term, kappa in enumerate(self.kappa):
            l0 = l_matrix(term, ())
            l1 = [l_matrix(term, (a,)) for a in range(2)]
            mat += kappa * (l0.transpose(0, 2, 1) @ l0)
            for a in range(2):
                x = l1[a].transpose(0, 2, 1) @ l0
                first[:, a] += kappa * (x + x.transpose(0, 2, 1))
            if hessian:
                for a in range(2):
                    for b in range(a, 2):
                        l2 = l_matrix(term, (a, b))
                        x = l2.transpose(0, 2, 1) @ l0 + l1[a].transpose(0, 2, 1) @ l1[b]
                        value = kappa * (x + x.transpose(0, 2, 1))
                        second[:, a, b] += value
                        if b != a:
                            second[:, b, a] += value
        return mat, first, second

    def _dielectric(self, theta: np.ndarray, phi: np.ndarray, dirs: list[int], hessian: bool):
        """``eps`` ``(n, nd, nd)`` restricted to ``dirs``, its angle derivatives ``(n, 2, nd, nd)`` and (``hessian``)
        second derivatives ``(n, 2, 2, nd, nd)``."""

        derivs = self._derivatives(theta, phi)
        d = self._d
        sel = np.array(dirs)
        n = d(derivs, ())[:, sel]
        n1 = [d(derivs, (a,))[:, sel] for a in range(2)]
        eps = self.eps_perp * np.eye(len(dirs))[None] + self.deps * n[:, :, None] * n[:, None, :]
        first = np.stack([self.deps * (n1[a][:, :, None] * n[:, None, :] + n[:, :, None] * n1[a][:, None, :])
                          for a in range(2)], axis=1)
        second = None
        if hessian:
            second = np.zeros((len(n), 2, 2, len(dirs), len(dirs)))
            for a in range(2):
                for b in range(2):
                    n2 = d(derivs, (a, b))[:, sel]
                    x = n2[:, :, None] * n[:, None, :] + n1[a][:, :, None] * n1[b][:, None, :]
                    second[:, a, b] = self.deps * (x + x.transpose(0, 2, 1))
        return eps, first, second

    # --------------------------------------------------------------------------------------------- sparse assembly
    def _assemble(self, key: str, rows: list[np.ndarray], cols: list[np.ndarray], vals: list[np.ndarray],
                  shape: tuple[int, int]) -> sp.csr_matrix:
        """Sum the local entries into a CSR matrix; the sparsity pattern of ``key`` is found once."""

        if key not in self._patterns:
            r, c = np.concatenate([x.ravel() for x in rows]), np.concatenate([x.ravel() for x in cols])
            flat = r.astype(np.int64) * shape[1] + c
            unique, inverse = np.unique(flat, return_inverse=True)
            ur, uc = unique // shape[1], unique % shape[1]
            indptr = np.searchsorted(ur, np.arange(shape[0] + 1))
            self._patterns[key] = (inverse, uc.astype(np.int64), indptr, len(unique))
        inverse, indices, indptr, nnz = self._patterns[key]
        data = np.bincount(inverse, weights=np.concatenate([v.ravel() for v in vals]), minlength=nnz)
        return sp.csr_matrix((data, indices, indptr), shape=shape)

    def _local_angles(self, pts: _Points, x: np.ndarray):
        loc = x[pts.angle_dofs]  # (n, 2 P)
        q = loc @ pts.jac.T  # (n, 2 + m)
        return q[:, 0], q[:, 1], q[:, 2:]

    def elastic(self, x: np.ndarray, hessian: bool = True):
        """``(E, grad, H)`` of the reduced elastic energy over all angle dofs (``H`` sparse, or ``None``)."""

        energy = 0.0
        grad = np.zeros(2 * self.size)
        rows, cols, vals = [], [], []
        for pts in self.points:
            theta, phi, g = self._local_angles(pts, x)
            mat, first, second = self._frank(theta, phi, pts.dirs, hessian)
            mat, first = mat * pts.mask, first * pts.mask
            mg = (mat @ g[:, :, None])[:, :, 0]
            w = pts.volume
            energy += float(np.sum(w * 0.5 * np.einsum("ni,ni->n", g, mg)))
            f_a = 0.5 * np.einsum("nai,ni->na", (first @ g[:, None, :, None])[..., 0], g)
            f_q = np.concatenate([f_a, mg], axis=1) * w[:, None]
            np.add.at(grad, pts.angle_dofs, f_q @ pts.jac)
            if hessian:
                second = second * pts.mask
                n_q = 2 + mg.shape[1]
                f_qq = np.zeros((len(w), n_q, n_q))
                f_qq[:, :2, :2] = 0.5 * np.einsum("nabi,ni->nab", (second @ g[:, None, None, :, None])[..., 0], g)
                cross = (first @ g[:, None, :, None])[..., 0]
                f_qq[:, :2, 2:] = cross
                f_qq[:, 2:, :2] = cross.transpose(0, 2, 1)
                f_qq[:, 2:, 2:] = mat
                local = pts.jac.T @ ((f_qq * w[:, None, None]) @ pts.jac)
                p2 = pts.angle_dofs.shape[1]
                rows.append(np.repeat(pts.angle_dofs, p2, axis=1))
                cols.append(np.tile(pts.angle_dofs, (1, p2)))
                vals.append(local)
        hess = (self._assemble("E", rows, cols, vals, (2 * self.size, 2 * self.size)) if hessian else None)
        return energy, grad, hess

    def electric(self, x: np.ndarray, psi: np.ndarray, hessian: bool = True, only_matrix: bool = False):
        """``Q = 1/2 psi^T A psi`` (reduced electrostatic energy over ``eps0``, V^2), ``dQ/dx`` and, with ``hessian``,
        ``Q_xx``, ``Q_x psi`` and ``A`` (sparse, all dofs); ``only_matrix``: ``A`` alone."""

        value = 0.0
        grad = np.zeros(2 * self.size)
        store = {name: ([], [], []) for name in ("tt", "tp", "aa")}
        for pts in self.points:
            theta, phi, _ = self._local_angles(pts, x)
            eps, first, second = self._dielectric(theta, phi, pts.dirs, hessian and not only_matrix)
            eps = eps * pts.mask_e
            w = pts.volume
            grad_e = pts.grad  # (nd, P)
            nodes = pts.nodes
            p = nodes.shape[1]
            a_local = grad_e.T @ ((eps * w[:, None, None]) @ grad_e)
            store["aa"][0].append(np.repeat(nodes, p, axis=1))
            store["aa"][1].append(np.tile(nodes, (1, p)))
            store["aa"][2].append(a_local)
            if only_matrix:
                continue
            first = first * pts.mask_e
            e = psi[nodes] @ grad_e.T  # (n, nd)
            value += float(np.sum(w * 0.5 * np.einsum("ni,ni->n", (eps @ e[:, :, None])[..., 0], e)))
            f_a = 0.5 * np.einsum("nai,ni->na", (first @ e[:, None, :, None])[..., 0], e) * w[:, None]
            jac_t = pts.jac[:2]  # the angles' rows: (2, 2 P)
            np.add.at(grad, pts.angle_dofs, f_a @ jac_t)
            if hessian:
                second = second * pts.mask_e
                f_aa = 0.5 * np.einsum("nabi,ni->nab", (second @ e[:, None, None, :, None])[..., 0], e) * w[:, None, None]
                store["tt"][0].append(np.repeat(pts.angle_dofs, 2 * p, axis=1))
                store["tt"][1].append(np.tile(pts.angle_dofs, (1, 2 * p)))
                store["tt"][2].append(jac_t.T @ (f_aa @ jac_t))
                f_ae = (first @ e[:, None, :, None])[..., 0] * w[:, None, None]  # (n, 2, nd)
                store["tp"][0].append(np.repeat(pts.angle_dofs, p, axis=1))
                store["tp"][1].append(np.tile(nodes, (1, 2 * p)))
                store["tp"][2].append(jac_t.T @ (f_ae @ grad_e))
        n2, n1 = 2 * self.size, self.size
        a = self._assemble("A", *store["aa"], (n1, n1))
        if only_matrix or not hessian:
            return value, grad, None, None, a
        return value, grad, self._assemble("Qtt", *store["tt"], (n2, n2)), self._assemble("Qtp", *store["tp"], (n2, n1)), a

    # -------------------------------------------------------------------------------------------- the functional
    def potential(self, x: np.ndarray, bottom: np.ndarray):
        """The potential that solves Gauss's law for the angles ``x`` (``bottom`` on ``z = 0``, 0 on ``z = d``), the
        LU factor of its interior block and the whole matrix ``A``."""

        a = self.electric(x, np.zeros(self.size), hessian=False, only_matrix=True)[4].tocsc()
        psi = np.zeros(self.size)
        psi[self.bottom_nodes] = bottom
        a_ii = a[self.inner][:, self.inner]
        rhs = -(a[self.inner][:, self.outer] @ psi[self.outer])
        lu = splu(a_ii.tocsc(), permc_spec=_ORDERING, options=_SYMMETRIC)
        psi[self.inner] = lu.solve(rhs)
        return psi, lu, a

    def full(self, interior: np.ndarray) -> np.ndarray:
        x = self.boundary.copy()
        x[self.free] = interior
        return x

    def state(self, interior: np.ndarray, bottom: np.ndarray, hessian: bool = True) -> dict:
        """``G = E - beta Q`` at the solved potential, its gradient over the free angles and (``hessian``) the blocks
        of the Newton system (the keys of ``director2d._Row.state``)."""

        x = self.full(interior)
        psi, lu, a = self.potential(x, bottom)
        e, ge, he = self.elastic(x, hessian)
        q, gq, qtt, qtp, _ = self.electric(x, psi, hessian)
        out = {"value": e - self.beta * q, "grad": (ge - self.beta * gq)[self.free], "phi": psi, "lu": lu,
               "theta": x}
        if hessian:
            out["B"] = (he - self.beta * qtt)[self.free][:, self.free].tocsc()
            out["C"] = qtp[self.free][:, self.inner].tocsc()
            out["A"] = a[self.inner][:, self.inner].tocsc()
        return out

    def residual(self, grad: np.ndarray) -> float:
        return float(np.max(np.abs(grad)) / self.eigen_scale) if grad.size else 0.0

    @property
    def eigen_scale(self) -> float:
        return self.hx * self.hy * self.hz

    _preconditioner = None

    def _factor(self, kkt: sp.csc_matrix):
        try:
            lu = splu(kkt, permc_spec=_ORDERING, options=_SYMMETRIC)
        except RuntimeError:  # exactly singular
            return None
        self._preconditioner = lu
        return lu

    def newton_factor(self, st: dict, beta: float, mu: float):
        """The solver of the Newton system ``[[B + mu I, C], [C^T, -A / beta]]`` (``director2d._newton_factor``): an
        exact sparse LU the first time, then GMRES preconditioned with the last one (:class:`_Krylov`)."""

        kkt = _saddle_matrix(st, beta, -mu)
        if self._preconditioner is None:
            return self._factor(kkt)
        return _Krylov(kkt, self)


def _pair(value, name: str) -> tuple[float, float]:
    values = (value, value) if np.isscalar(value) else tuple(value)
    if len(values) != 2:
        raise ValueError(f"{name} is one value or an (x, y) pair")
    return float(values[0]), float(values[1])


def solve_director_tile(
    cell: Cell,
    voltages_v,
    *,
    pitch_um: float | Sequence[float],
    k22_pn: float,
    electrode_gap_um: float | Sequence[float] = 0.0,
    nodes_per_pixel: int = DEFAULT_NODES_PER_PIXEL_3D,
    n_z: int = DEFAULT_N_Z_3D,
    tol: float = DEFAULT_TOL_3D,
    pad_pixels: int | Sequence[int] = 0,
    initial: tuple[np.ndarray, np.ndarray] | None = None,
    escapes: Escapes = "lower",
    azimuth: Azimuth = "free",
) -> TileDirector:
    """Solve the x-y-z director and potential of a doubly periodic tile of pixels driven at the RMS ``voltages_v``
    (``[row][column]``, os-optics indexing: row 0 at +Y; module docstring). ``pitch_um`` and ``electrode_gap_um``: one
    value or an ``(x, y)`` pair each (``0 <= g < p``); ``k22_pn``: the twist constant (required); ``nodes_per_pixel``
    node columns per pixel along each axis; ``pad_pixels`` (one or ``(x, y)``): copies of the edge pixels added on every
    side (an edge-extended tile). ``initial``: node angles ``(theta, phi)``, each ``(n_x, n_y, n_z + 1)``, to start from
    (default: each column's 1D solution at its bottom potential, ``phi = 0``). ``escapes``: as
    :func:`~os_optics_lc.solve_director_row`. ``azimuth``: ``"free"`` (default) or ``"fixed"`` (``phi = 0``, the
    row's constrained approximation)."""

    started = time.perf_counter()
    volts = np.array(voltages_v, dtype=float)
    if volts.ndim != 2 or volts.size == 0 or not np.all(np.isfinite(volts)) or np.any(volts < 0):
        raise ValueError("voltages_v is a non-empty [row][column] array of finite RMS voltages >= 0")
    pitch = _pair(pitch_um, "pitch_um")
    gap = _pair(electrode_gap_um, "electrode_gap_um")
    for p, g in zip(pitch, gap):
        if not (math.isfinite(p) and p > 0):
            raise ValueError("pitch_um must be positive")
        if not (math.isfinite(g) and 0 <= g < p):
            raise ValueError("electrode_gap_um lies in [0, pitch_um)")
    if int(nodes_per_pixel) != nodes_per_pixel or nodes_per_pixel < 2:
        raise ValueError("nodes_per_pixel is an integer >= 2")
    if int(n_z) != n_z or n_z < 4:
        raise ValueError("n_z is an integer >= 4")
    pads = (pad_pixels, pad_pixels) if np.isscalar(pad_pixels) else tuple(pad_pixels)
    if len(pads) != 2 or any(int(v) != v or v < 0 for v in pads):
        raise ValueError("pad_pixels is an integer >= 0 or an (x, y) pair of them")
    if escapes not in ("lower", "both"):
        raise ValueError("escapes is 'lower' or 'both'")
    if azimuth not in ("free", "fixed"):
        raise ValueError("azimuth is 'free' or 'fixed'")
    if k22_pn is None or not (math.isfinite(float(k22_pn)) and float(k22_pn) > 0):
        raise ValueError("k22_pn (the twist constant, pN) must be positive: an x-y pattern twists the director")
    nodes, n_z = int(nodes_per_pixel), int(n_z)
    pad_x, pad_y = int(pads[0]), int(pads[1])
    for p, g in zip(pitch, gap):
        if 0 < g <= p / nodes:
            warnings.warn(f"the electrode gap ({g:.4g} um) is no wider than the node columns' spacing ({p / nodes:.4g} "
                          f"um = pitch / nodes_per_pixel): no column lies in the gap, so the tile is solved as without "
                          f"one along that axis; raise nodes_per_pixel above {p / g:.4g} to resolve it",
                          UnresolvedGapWarning, stacklevel=_caller_stacklevel())
    own_rows, own_columns = volts.shape
    if pad_x or pad_y:
        volts = np.pad(volts, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    n_rows, n_columns = volts.shape
    px, py = pitch
    x_centres = (np.arange(n_columns) - (n_columns - 1) / 2) * px
    y_centres = ((n_rows - 1) / 2 - np.arange(n_rows)) * py
    hx_um, hy_um = px / nodes, py / nodes
    start = (x_centres[0] - 0.5 * px, y_centres[-1] - 0.5 * py)
    x_um = start[0] + (np.arange(n_columns * nodes) + 0.5) * hx_um
    y_um = start[1] + (np.arange(n_rows * nodes) + 0.5) * hy_um
    volts_xy = volts[::-1].T  # [jx, jy], both increasing
    bottom = tile_bottom_potential(x_um, y_um, volts_xy, pitch, gap, start)
    n_x, n_y = x_um.size, y_um.size
    tile = _Tile(cell, n_x, n_y, n_z, hx_um / cell.gap_um, hy_um / cell.gap_um, k22_pn, azimuth)

    if initial is None:
        seeds: dict[float, DirectorProfile] = {}
        previous = None
        for v in sorted(set(bottom.ravel().tolist())):
            previous = solve_director(cell, v, n_z=n_z, tol=min(tol, 1e-10), initial=previous)
            seeds[v] = previous
        theta0 = np.stack([seeds[float(v)].tilt_rad for v in bottom.ravel()]).reshape(n_x, n_y, n_z + 1)
        phi0 = np.zeros_like(theta0)
    else:
        theta0, phi0 = (np.array(a, dtype=float) for a in initial)
        if theta0.shape != (n_x, n_y, n_z + 1) or phi0.shape != theta0.shape:
            raise ValueError(f"initial holds the {(n_x, n_y, n_z + 1)} node angles (theta, phi) of this tile")
        if azimuth == "fixed":
            phi0 = np.zeros_like(theta0)
    start_x = np.stack([theta0.ravel(), phi0.ravel()], axis=1).ravel()[tile.free].copy()

    best = _minimize_escaping(tile, start_x, bottom.ravel(), tol, escapes)
    st = best["st"]
    angles = st["theta"].reshape(n_x, n_y, n_z + 1, 2)
    closest = float(np.min(np.abs(np.cos(angles[..., 1]))))
    if closest < math.sin(math.radians(CHART_MARGIN_DEG)):
        raise RuntimeError(f"the 3D director solve reached a state within {math.degrees(math.asin(closest)):.2f} deg of "
                           f"the in-plane direction across the alignment, where its (theta, phi) chart is singular "
                           f"(module docstring, *Director*; limit {CHART_MARGIN_DEG} deg): not resolved")
    return TileDirector(
        cell=cell, pitch_um=pitch, electrode_gap_um=gap, k22_pn=float(k22_pn), azimuth=azimuth,
        pixel_voltages_v=volts, pixel_x_um=x_centres, pixel_y_um=y_centres,
        rows=slice(pad_y, pad_y + own_rows), columns=slice(pad_x, pad_x + own_columns), x_um=x_um, y_um=y_um,
        u=np.linspace(0.0, 1.0, n_z + 1), theta_rad=angles[..., 0].copy(), phi_rad=angles[..., 1].copy(),
        potential_v=st["phi"].reshape(n_x, n_y, n_z + 1), bottom_v=bottom, converged=True,
        residual=best["residual"], step_rad=best["polish"], iterations=best["iterations"], tolerance=tol,
        energy=float(st["value"]), min_eigenvalue=best["min_eigenvalue"], seconds=time.perf_counter() - started,
    )


@dataclass(frozen=True)
class Director3D:
    """The options of the solved transition of an x-y pattern in :func:`~os_optics_lc.subpixel_field` (and
    :func:`os_optics_lc.engine.subpixel_samples`), in place of the declared Gaussian:

    * ``k22_pn``: the twist constant (pN), required (an x-y pattern twists the director).
    * ``electrode_gap_um``: the gap between neighbouring electrodes, one value or an ``(x, y)`` pair; ``None``
      (default): ``pitch (1 - sqrt(fill_factor))`` along each axis.
    * ``nodes_per_pixel``, ``n_z``, ``tol``: the grid and tolerance of :func:`solve_director_tile` (defaults 4, 12,
      ``1e-9``). The samples are computed on this grid, the per-pixel tables on their own ``n_z``: in a uniform
      region they differ by the 1D discretization (larger at ``n_z`` 12 than :class:`~os_optics_lc.Director2D`'s 32).
    * ``boundary``: ``"periodic"`` (default) takes the pattern as one tile of a doubly periodic pattern (its smallest
      repeat is solved); ``"edge"`` extends its edge pixels by ``EDGE_PAD_GAPS`` cell gaps on every side, then
      periodic (much dearer: the node count grows with the padded area).
    * ``escapes``, ``azimuth``: as :func:`solve_director_tile`."""

    k22_pn: float
    electrode_gap_um: float | tuple[float, float] | None = None
    nodes_per_pixel: int = DEFAULT_NODES_PER_PIXEL_3D
    n_z: int = DEFAULT_N_Z_3D
    tol: float = DEFAULT_TOL_3D
    boundary: Boundary = "periodic"
    escapes: Escapes = "lower"
    azimuth: Azimuth = "free"

    def __post_init__(self) -> None:
        if self.k22_pn is None or not (math.isfinite(float(self.k22_pn)) and float(self.k22_pn) > 0):
            raise ValueError("k22_pn (the twist constant, pN) must be positive")
        if self.boundary not in ("edge", "periodic"):
            raise ValueError("boundary is 'edge' or 'periodic'")
        if self.escapes not in ("lower", "both"):
            raise ValueError("escapes is 'lower' or 'both'")
        if self.azimuth not in ("free", "fixed"):
            raise ValueError("azimuth is 'free' or 'fixed'")
        if self.electrode_gap_um is not None:
            for gap in _pair(self.electrode_gap_um, "electrode_gap_um"):
                if not (math.isfinite(gap) and gap >= 0):
                    raise ValueError("electrode_gap_um is a finite gap >= 0 (or None: from the fill factor)")

    def gaps(self, pitch_um: tuple[float, float], fill_factor: float) -> tuple[float, float]:
        if self.electrode_gap_um is None:
            root = math.sqrt(fill_factor)
            return pitch_um[0] * (1 - root), pitch_um[1] * (1 - root)
        return _pair(self.electrode_gap_um, "electrode_gap_um")

    def pad_pixels(self, cell: Cell, pitch_um: tuple[float, float]) -> tuple[int, int]:
        if self.boundary == "periodic":
            return 0, 0
        return tuple(math.ceil(EDGE_PAD_GAPS * cell.gap_um / p) for p in pitch_um)


@dataclass(frozen=True)
class TileResponse:
    """The local-column reflection of a solved tile at every node column (module docstring, *Optics*): ``jones``
    ``(n_x, n_y, 2, 2)`` (device frame, relative to an ideal mirror) and ``axes_jones`` the same in the alignment's
    ``(a, b)`` frame (``[[R_aa, R_ab], [R_ba, R_bb]]``, ``a`` along the alignment azimuth; a Jones vector in, the
    reflected one out); ``phase_rad`` / ``amplitude`` ``(n_x, n_y)`` the argument (on :func:`~os_optics_lc.reflect`'s
    branch per column) and modulus of ``R_aa``; ``retardance_rad`` ``phase_rad`` less each column's own ``arg R_bb``,
    which a twisted column turns too, so it is not the a-a phase against one reference (``order_efficiency`` takes
    ``R_aa`` itself)."""

    x_um: np.ndarray
    y_um: np.ndarray
    jones: np.ndarray
    axes_jones: np.ndarray
    phase_rad: np.ndarray
    retardance_rad: np.ndarray
    amplitude: np.ndarray
    period_um: tuple[float, float]
    wavelength_nm: float
    scope: str = field(default="local-column optics of a 3D x-y-z director solution")

    def order_efficiency(self, order_x: int, order_y: int, output: Literal["a", "b"] = "a") -> float:
        """The share of the incident power (light polarized along the alignment axis ``a``, as :func:`tile_response`'s
        default incidence; an ideal mirror's reflection = 1) diffracted by the doubly periodic tile into order
        ``(order_x, order_y)`` and analysed along ``output``: ``"a"`` (default) the a->a element ``R_aa``, ``"b"`` the
        a->b element ``R_ba`` (light the twist turns into the orthogonal polarization): ``|mean(R exp(-2 pi i (m_x x /
        P_x + m_y y / P_y)))|^2`` over the equally spaced node columns. Over a lossless cell on an ideal mirror the
        orders of both outputs together hold all the power."""

        if output not in ("a", "b"):
            raise ValueError("output is 'a' (the a->a element) or 'b' (a->b)")
        element = self.axes_jones[..., 0, 0] if output == "a" else self.axes_jones[..., 1, 0]
        kx = np.exp(-2j * math.pi * int(order_x) * (self.x_um - self.x_um[0]) / self.period_um[0])
        ky = np.exp(-2j * math.pi * int(order_y) * (self.y_um - self.y_um[0]) / self.period_um[1])
        return float(abs(np.mean(element * kx[:, None] * ky[None, :])) ** 2)


def tile_response(tile: TileDirector, wavelength_nm: float, *, method: Method = "jones",
                  incident: Incident | None = None) -> TileResponse:
    """:func:`~os_optics_lc.reflect` of every node column of ``tile`` as a uniform cell (the local-column optics)."""

    if incident is None:
        a = math.radians(tile.cell.alignment_azimuth_deg)
        incident = Incident((math.cos(a), math.sin(a)))
    n_x, n_y = len(tile.x_um), len(tile.y_um)
    results = [[_reflect(tile.cell, wavelength_nm, director=tile.column(i, j), incident=incident, method=method)[0]
                for j in range(n_y)] for i in range(n_x)]
    phase = np.array([[r.phase_rad for r in row] for row in results])
    ortho = np.array([[r.orthogonal_phase_rad for r in row] for row in results])
    jones = np.array([[r.jones_matrix for r in row] for row in results])
    axis = _rotation(math.radians(tile.cell.alignment_azimuth_deg))
    return TileResponse(
        x_um=tile.x_um.copy(), y_um=tile.y_um.copy(), jones=jones,
        axes_jones=np.einsum("ji,...jk,kl->...il", axis, jones, axis), phase_rad=phase, retardance_rad=phase - ortho,
        amplitude=np.array([[r.amplitude for r in row] for row in results]), period_um=tile.period_um,
        wavelength_nm=float(wavelength_nm),
    )


__all__ = [
    "DEFAULT_NODES_PER_PIXEL_3D",
    "DEFAULT_N_Z_3D",
    "DEFAULT_TOL_3D",
    "Director3D",
    "TileDirector",
    "TileResponse",
    "solve_director_tile",
    "tile_bottom_potential",
    "tile_response",
]
