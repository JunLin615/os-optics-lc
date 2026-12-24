"""Temporal drive: periodic PWM / bit-plane voltage waveforms, the director's dynamic response, and phase flicker.

Every other part of the library is static: a gray level is a steady RMS voltage (:class:`~os_optics_lc.DriveMap`) and
its reflection that of the equilibrium director. A digital LCOS panel instead switches each pixel between a few
voltages within a frame (pulse-width modulation, binary-weighted bit planes), so the director, and with it the phase,
ripples about its mean (phase flicker). This module models that, opt-in; nothing else changes.

Model. The 1D untwisted director of :func:`~os_optics_lc.solve_director` (tilt ``t(z, t)``, strong anchoring, the same
splay-bend energy and self-consistent field) relaxes by the Ericksen-Leslie torque balance without flow:

    gamma_1 dt/dt = d/dz (k(t) t') - 1/2 k'(t) t'^2 + eps0 delta_eps E_z^2 sin t cos t,

the static Euler-Lagrange operator with the rotational viscosity ``gamma_1`` (:attr:`Material.gamma1_pa_s`) on the
left. ``E_z`` follows the instantaneous voltage ``V(t)`` across the liquid crystal (uniform ``D_z``, ``integral E_z dz =
V(t)``): the pixel is held at its drive voltage by a source, as a digital (SRAM) pixel is. The torque depends on
``V(t)^2`` only, so a polarity inversion changes nothing here. With a constant voltage the free energy (Frank minus the
electrostatic co-energy) falls at the rate ``gamma_1 integral (dt/dt)^2 dz``.

Discretization. The nodes and the midpoint energy of :func:`~os_optics_lc.solve_director` (``n_z`` intervals), with the
dissipation lumped on the nodes (mass ``h d`` per interior node): ``dt_j/dt = -(K11 / (gamma_1 d^2)) (1 / h) dF~/dt_j``
with ``F~`` the solver's reduced energy, so a state with no rate is exactly a static solution. A small tilt ``A sin(pi
z / d)`` about a zero pretilt at 0 V relaxes as ``exp(-t / tau)``, ``tau = gamma_1 d^2 / (K pi^2)`` (``K = K11`` for
ECB, ``K33`` for VA; :func:`relaxation_time_s`), to ``O(h^2)``.

Time integration. Alexander's two-stage L-stable SDIRK method (order 2, stiffly accurate, ``gamma = 1 - 1 / sqrt(2)``),
each stage solved by Newton's method with the analytic Hessian (tridiagonal less a rank-one part: ``O(n_z)`` per solve).
Steps end on every voltage switch. Their length is set by a local error estimate, ``gamma dt (f_2 - f_1)`` filtered by
``(I - gamma dt J)^{-1}`` (Hairer and Wanner, *Solving ODEs II*, IV.8), held below ``step_tol`` rad of tilt, with at
least ``MIN_STEPS_PER_PERIOD`` steps per period and ``MIN_STEPS_PER_SEGMENT`` per constant-voltage segment (for the time
averages below).

Periodic steady state (:func:`temporal_response`). Shooting: the state at the start of a period is solved so that one
period of the waveform returns it (a chord-Newton iteration with the period's monodromy matrix from forward
sensitivities, recomputed when the iteration slows), to ``periodic_tol`` rad. It starts from the static director at
the waveform's RMS voltage (the quasi-static state). The time grid is chosen on the first period and then held fixed, so
that the period map is smooth in the state. The response is then that period sampled at every step end.

Optics. Each sample is reflected as a static director would be (:func:`~os_optics_lc.reflect`, Jones or Berreman): the
optical response is instantaneous on the director's time scale. Phases are carried continuously in time from the
quasi-static director's phase (on the branch of :func:`~os_optics_lc.reflect`, or of the RMS
:func:`~os_optics_lc.lookup_table` in :func:`temporal_table`), along the straight path in tilt from that director to the
period's start state and then step by step. A step that moves a phase by more than ``PHASE_STEP_RAD`` is refused.

Results, per waveform: the time-resolved phase and reflection over one period; the frame-mean reflection (the time
average of the reflection matrix, trapezoidal on the samples); the phase of the frame-mean modulated element and its
modulus; the peak-to-peak and RMS phase ripple about the time-mean phase; and the coherent fraction ``|<R_aa>|^2 /
<|R_aa|^2>``, the share of the modulated axis's frame-averaged reflected power that the frame-mean field carries
(``1`` without ripple, about ``1 - sigma^2`` for a small RMS ripple ``sigma``).

What the engine can take. The os-optics ``LCOS_PHASE`` table is static. The frame-mean reflection is the static element
whose field is the time average of the true field: its phase is the phase a frame-integrating measurement of the field
sees and its modulus is lowered by the flicker (:func:`os_optics_lc.engine.to_frame_mean_phase_response` writes it as a
table). The flickering rest (``1 - coherent_fraction`` of the power) is time dependent: a static table cannot carry it,
and its distribution in a diffraction pattern is not modelled (each level's samples are on its own time grid). The
frame mean is a coherent-field model, not a time-averaged intensity model: ``1 - coherent_fraction`` is power outside
the frame-mean field, not lost power. Pixels that flicker in step (a uniform level, whose flicker only moves a piston)
lose no power on an intensity detector, yet the frame-mean amplitude is lowered.

Not modelled: backflow (flow coupling, which speeds switching and gives the optical bounce at turn-off) and inertia;
twist and lateral variation (1D, as the static model); the electrical response of the pixel (the waveform is the
voltage across the liquid crystal, with ideal steps: declare a finer piecewise-constant waveform to approximate a
finite rise), a charge-held (analog) pixel whose voltage droops as the capacitance follows the director, the voltage drop
across alignment layers; the frequency dependence of the permittivities and dielectric relaxation; ions, DC drift and
flexoelectricity (which would make the polarity matter); the temperature dependence of ``gamma_1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from scipy.linalg import get_lapack_funcs, lu_factor, lu_solve

from .cell import Cell, DriveMap, _one_warning_per_call
from .director import DEFAULT_N_Z, DEFAULT_TOL, DirectorProfile, _Energy, _residual, solve_director
from .optics import Incident, Method, reflect

#: The SDIRK parameter (Alexander 1977): L-stable, order 2.
SDIRK_GAMMA = 1.0 - 1.0 / math.sqrt(2.0)
#: Default bound (rad of tilt) on the filtered local error estimate of one time step.
DEFAULT_STEP_TOL = 1e-5
#: Default tolerance (rad of tilt) of the periodic steady state: one period returns the start state to within it.
DEFAULT_PERIODIC_TOL = 1e-10
#: Most periods integrated in the shooting iteration.
MAX_PERIODS = 40
#: Fewest steps per period and per constant-voltage segment (the time averages are trapezoidal on the steps).
MIN_STEPS_PER_PERIOD = 64
MIN_STEPS_PER_SEGMENT = 4
#: Newton tolerance (rad) of a stage solve, its iteration cap and the largest Newton update accepted (rad).
NEWTON_TOL = 1e-13
NEWTON_MAX_ITERATIONS = 30
NEWTON_MAX_UPDATE_RAD = 0.5
#: Most halvings of one time step whose stage solve fails.
MAX_STEP_HALVINGS = 12
#: The largest change of a phase between two samples (or two points of the path from the quasi-static director) that
#: is carried continuously.
PHASE_STEP_RAD = math.pi / 2

BitOrder = Literal["msb_first", "lsb_first"]

# LAPACK's tridiagonal LU factorization and solve (float64)
_GTTRF, _GTTRS = get_lapack_funcs(("gttrf", "gttrs"), dtype=np.float64)


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class Waveform:
    """One period of a periodic, piecewise-constant voltage across the liquid crystal: segment ``i`` lasts
    ``durations_s[i]`` at ``voltages_v[i]`` (signed values are accepted; only ``V^2`` acts on the director). Build with
    :meth:`constant`, :meth:`pwm` or :meth:`bit_planes`, or declare the segments (also to approximate a finite rise)."""

    durations_s: tuple[float, ...]
    voltages_v: tuple[float, ...]

    def __post_init__(self) -> None:
        durations = tuple(_finite("duration", d) for d in self.durations_s)
        voltages = tuple(_finite("voltage", v) for v in self.voltages_v)
        if not durations or len(durations) != len(voltages):
            raise ValueError("a waveform has at least one segment, and one voltage per duration")
        if any(d <= 0 for d in durations):
            raise ValueError("segment durations are positive")
        object.__setattr__(self, "durations_s", durations)
        object.__setattr__(self, "voltages_v", voltages)

    @property
    def period_s(self) -> float:
        return float(math.fsum(self.durations_s))

    @property
    def mean_square_v2(self) -> float:
        """The time mean of ``V^2`` over the period."""

        return math.fsum(d * v * v for d, v in zip(self.durations_s, self.voltages_v)) / self.period_s

    @property
    def rms_v(self) -> float:
        """The RMS voltage: the steady voltage of the quasi-static model (:class:`~os_optics_lc.DriveMap`)."""

        return math.sqrt(self.mean_square_v2)

    @classmethod
    def constant(cls, voltage_v: float, period_s: float) -> Waveform:
        return cls((float(period_s),), (float(voltage_v),))

    @classmethod
    def pwm(cls, duty: float, period_s: float, v_on: float, v_off: float = 0.0, *, pulses: int = 1) -> Waveform:
        """``pulses`` equal sub-periods, each ``v_on`` for ``duty`` of it and then ``v_off``. A duty of 0 or 1 is the
        constant ``v_off`` or ``v_on``."""

        duty, period_s = _finite("duty", duty), _finite("period_s", period_s)
        if not 0 <= duty <= 1:
            raise ValueError("duty lies in [0, 1]")
        if int(pulses) != pulses or pulses < 1:
            raise ValueError("pulses is an integer >= 1")
        if duty in (0.0, 1.0):
            return cls.constant(v_on if duty == 1.0 else v_off, period_s)
        sub = period_s / int(pulses)
        durations, voltages = [], []
        for _ in range(int(pulses)):
            durations += [duty * sub, (1 - duty) * sub]
            voltages += [float(v_on), float(v_off)]
        return cls(tuple(durations), tuple(voltages))

    @classmethod
    def bit_planes(cls, code: int, bits: int, period_s: float, v_on: float, v_off: float = 0.0, *,
                   order: BitOrder = "msb_first", repeats: int = 1) -> Waveform:
        """Binary-weighted bit planes: bit ``k`` of ``code`` (``0 .. 2^bits - 1``) holds ``v_on`` (set) or ``v_off``
        for ``2^k / (2^bits - 1)`` of a sub-frame, the planes in ``order``, the sub-frame repeated ``repeats`` times per
        period. Neighbouring planes at the same voltage are merged. ``mean_square_v2`` is ``v_off^2 + (v_on^2 -
        v_off^2) code / (2^bits - 1)``."""

        if int(bits) != bits or not 1 <= bits <= 16:
            raise ValueError("bits is an integer in 1 .. 16")
        bits = int(bits)
        if int(code) != code or not 0 <= code < 2**bits:
            raise ValueError(f"code is an integer in 0 .. {2**bits - 1}")
        if int(repeats) != repeats or repeats < 1:
            raise ValueError("repeats is an integer >= 1")
        if order not in ("msb_first", "lsb_first"):
            raise ValueError("order is 'msb_first' or 'lsb_first'")
        sub = _finite("period_s", period_s) / int(repeats)
        planes = range(bits - 1, -1, -1) if order == "msb_first" else range(bits)
        durations: list[float] = []
        voltages: list[float] = []
        for _ in range(int(repeats)):
            for k in planes:
                v = float(v_on) if (int(code) >> k) & 1 else float(v_off)
                d = sub * 2**k / (2**bits - 1)
                if voltages and voltages[-1] == v:
                    durations[-1] += d
                else:
                    durations.append(d)
                    voltages.append(v)
        if len(voltages) > 1 and voltages[0] == voltages[-1]:  # periodic: merge the last segment into the first
            durations[0] += durations.pop()
            voltages.pop()
        return cls(tuple(durations), tuple(voltages))


@dataclass(frozen=True)
class WaveformDrive:
    """Gray level -> waveform: entry ``g`` of ``waveforms`` drives level ``g`` (the temporal counterpart of a
    :class:`~os_optics_lc.DriveMap`; :meth:`rms_drive` is its quasi-static one)."""

    waveforms: tuple[Waveform, ...]

    def __post_init__(self) -> None:
        waveforms = tuple(self.waveforms)
        if len(waveforms) < 2 or not all(isinstance(w, Waveform) for w in waveforms):
            raise ValueError("a waveform drive holds at least two Waveform objects")
        object.__setattr__(self, "waveforms", waveforms)

    @classmethod
    def pwm(cls, levels: int, period_s: float, v_on: float, v_off: float = 0.0, *, pulses: int = 1) -> WaveformDrive:
        """Level ``g`` of ``levels``: :meth:`Waveform.pwm` with duty ``g / (levels - 1)``."""

        if int(levels) != levels or levels < 2:
            raise ValueError("levels is an integer >= 2")
        n = int(levels) - 1
        return cls(tuple(Waveform.pwm(g / n, period_s, v_on, v_off, pulses=pulses) for g in range(n + 1)))

    @classmethod
    def bit_planes(cls, bits: int, period_s: float, v_on: float, v_off: float = 0.0, *, order: BitOrder = "msb_first",
                   repeats: int = 1) -> WaveformDrive:
        """``2^bits`` levels, level ``g`` the bit planes of code ``g`` (:meth:`Waveform.bit_planes`)."""

        return cls(tuple(Waveform.bit_planes(g, bits, period_s, v_on, v_off, order=order, repeats=repeats)
                         for g in range(2**int(bits))))

    @property
    def levels(self) -> int:
        return len(self.waveforms)

    def waveform(self, level: int) -> Waveform:
        if int(level) != level or not 0 <= level < self.levels:
            raise ValueError(f"level {level!r} is not one of 0 .. {self.levels - 1}")
        return self.waveforms[int(level)]

    def rms_drive(self) -> DriveMap:
        """The quasi-static drive map: each level at its waveform's RMS voltage."""

        return DriveMap.table([w.rms_v for w in self.waveforms])


def relaxation_time_s(cell: Cell) -> float:
    """``tau = gamma_1 d^2 / (K pi^2)``: the small-angle relaxation time of the director at 0 V about a zero pretilt
    (``K = K11`` for ECB, ``K33`` for VA). The phase of a small deformation relaxes with ``tau / 2`` (it goes with the
    square of the tilt)."""

    mat = cell.material
    k = (mat.k11_pn if cell.mode == "ECB" else mat.k33_pn) * 1e-12
    return _gamma1(cell) * (cell.gap_um * 1e-6) ** 2 / (k * math.pi**2)


def _gamma1(cell: Cell) -> float:
    gamma1 = cell.material.gamma1_pa_s
    if gamma1 is None:
        raise ValueError("the temporal model needs the material's rotational viscosity (Material.gamma1_pa_s)")
    return gamma1


class _NewtonFailure(Exception):
    pass


class _Dynamics:
    """The semi-discrete director dynamics ``x' = -rate / h * grad F~(x; V)`` of the interior nodes and its SDIRK
    step, for one cell and grid."""

    def __init__(self, cell: Cell, n_z: int, tol: float) -> None:
        if int(n_z) != n_z or n_z < 4:
            raise ValueError("n_z is an integer >= 4")
        self.cell, self.n_z, self.tol = cell, int(n_z), float(tol)
        mat = cell.material
        self.gamma1 = _gamma1(cell)
        self.rate = mat.k11_pn * 1e-12 / (self.gamma1 * (cell.gap_um * 1e-6) ** 2)  # 1/s
        self.h = 1.0 / self.n_z
        self.kappa = self.rate / self.h
        self._energies: dict[float, _Energy] = {}

    def energy(self, voltage: float) -> _Energy:
        key = abs(float(voltage))
        if key not in self._energies:
            self._energies[key] = _Energy(self.cell, key, self.n_z)
        return self._energies[key]

    def interior(self, profile: DirectorProfile) -> np.ndarray:
        return profile.tilt_rad[1:-1].copy()

    # --- linear algebra with the banded + rank-one Hessian --------------------------------------------------------

    def _solver(self, parts, scale: float):
        """``y -> (I + scale H)^{-1} y`` for ``H = tridiag(off, diag, off) - w u u^T`` (Sherman-Morrison)."""

        _, _, diag, off, u, w = parts
        band = scale * off
        dl, d, du, du2, ipiv, info = _GTTRF(band, 1.0 + scale * diag, band)
        if info != 0:
            raise _NewtonFailure
        zu, info = _GTTRS(dl, d, du, du2, ipiv, u)
        denom = 1.0 - scale * w * float(u @ zu)
        if info != 0 or not math.isfinite(denom) or abs(denom) < 1e-300:
            raise _NewtonFailure

        def solve(rhs: np.ndarray) -> np.ndarray:
            z, _ = _GTTRS(dl, d, du, du2, ipiv, rhs)
            corr = scale * w * (u @ z) / denom
            return z + (np.multiply.outer(zu, corr) if z.ndim == 2 else zu * corr)

        return solve

    @staticmethod
    def _hess_mul(parts, m: np.ndarray) -> np.ndarray:
        _, _, diag, off, u, w = parts
        out = diag[:, None] * m if m.ndim == 2 else diag * m
        out[:-1] += (off[:, None] if m.ndim == 2 else off) * m[1:]
        out[1:] += (off[:, None] if m.ndim == 2 else off) * m[:-1]
        return out - w * np.multiply.outer(u, u @ m)

    # --- one SDIRK step ---------------------------------------------------------------------------------------------

    def _stage(self, energy: _Energy, base: np.ndarray, a: float, guess: np.ndarray):
        """Solve ``y = base - a kappa grad(y)``; returns ``y``, the parts at ``y`` and the solver of ``I + a kappa H``."""

        y = guess.copy()
        scale = a * self.kappa
        for _ in range(NEWTON_MAX_ITERATIONS):
            parts = energy.banded(y)
            residual = y - base + scale * parts[1]
            solve = self._solver(parts, scale)
            delta = -solve(residual)
            biggest = float(np.max(np.abs(delta))) if delta.size else 0.0
            if not math.isfinite(biggest) or biggest > NEWTON_MAX_UPDATE_RAD:
                raise _NewtonFailure
            y = y + delta
            if biggest <= NEWTON_TOL:
                parts = energy.banded(y)
                return y, parts, self._solver(parts, scale)
        raise _NewtonFailure

    def step(self, x: np.ndarray, voltage: float, dt: float, sens: np.ndarray | None = None):
        """One SDIRK step of length ``dt`` at ``voltage``: the new state, the filtered local error estimate (rad) and
        the propagated sensitivity ``d x_new / d x_0`` (``sens`` is ``d x / d x_0``)."""

        energy = self.energy(voltage)
        g = SDIRK_GAMMA
        y1, p1, s1 = self._stage(energy, x, g * dt, x)
        f1 = -self.kappa * p1[1]
        y2, p2, s2 = self._stage(energy, x + (1 - g) * dt * f1, g * dt, y1)
        f2 = -self.kappa * p2[1]
        error = float(np.max(np.abs(s2(g * dt * (f2 - f1))))) if x.size else 0.0
        new_sens = None
        if sens is not None:
            d1 = s1(sens)
            new_sens = s2(sens - (1 - g) * dt * self.kappa * self._hess_mul(p1, d1))
        return y2, error, new_sens

    def advance(self, x: np.ndarray, voltage: float, dt: float, sens: np.ndarray | None = None, depth: int = 0):
        """:meth:`step`, halving the step (and taking both halves) where a stage solve fails."""

        try:
            return self.step(x, voltage, dt, sens)
        except _NewtonFailure:
            if depth >= MAX_STEP_HALVINGS:
                raise RuntimeError(f"the director's time step did not converge at {voltage} V (step {dt:.3e} s)")
        x, e1, sens = self.advance(x, voltage, 0.5 * dt, sens, depth + 1)
        x, e2, sens = self.advance(x, voltage, 0.5 * dt, sens, depth + 1)
        return x, max(e1, e2), sens

    # --- the grid of one period -------------------------------------------------------------------------------------

    def choose_grid(self, x: np.ndarray, waveform: Waveform, step_tol: float, cap: float) -> list[tuple[float, float]]:
        """Integrate one period from ``x`` with error control; return the accepted steps ``(dt, voltage)``."""

        grid: list[tuple[float, float]] = []
        dt = None
        for duration, voltage in zip(waveform.durations_s, waveform.voltages_v):
            seg_cap = min(cap, duration / MIN_STEPS_PER_SEGMENT)
            dt = seg_cap if dt is None else min(dt, seg_cap)
            elapsed = 0.0
            while duration - elapsed > 1e-12 * duration:
                h = min(dt, duration - elapsed)
                if duration - elapsed - h < 1e-9 * duration:  # land on the switch exactly
                    h = duration - elapsed
                new, error, _ = self.advance(x, voltage, h)
                if error > step_tol and h > 1e-9 * duration:
                    dt = h * max(0.2, 0.9 * math.sqrt(step_tol / error))
                    continue
                x = new
                elapsed += h
                grid.append((h, voltage))
                factor = 2.0 if error == 0 else min(2.0, max(0.2, 0.9 * math.sqrt(step_tol / error)))
                dt = min(seg_cap, h * factor) if h >= dt * 0.999 else min(seg_cap, dt)
        return grid

    def run(self, x: np.ndarray, grid: Sequence[tuple[float, float]], *, sensitivity: bool = False,
            record: bool = False):
        """Integrate the fixed ``grid`` from ``x``: the end state, the monodromy matrix (or ``None``), the states at
        every step end (or ``None``) and the largest error estimate."""

        sens = np.eye(x.size) if sensitivity else None
        states = [x] if record else None
        worst = 0.0
        for dt, voltage in grid:
            x, error, sens = self.advance(x, voltage, dt, sens)
            worst = max(worst, error)
            if record:
                states.append(x)
        return x, sens, states, worst

    # --- reporting --------------------------------------------------------------------------------------------------

    def profile(self, x: np.ndarray, voltage: float) -> DirectorProfile:
        """A (non-equilibrium) state as a :class:`DirectorProfile`: ``field_v_per_um`` at ``voltage``, ``residual`` its
        Euler-Lagrange residual there (the torque that drives it), ``converged`` False."""

        energy = self.energy(voltage)
        theta = energy.full(x)
        _, _, _, _, _, eps = energy._mid(theta)
        s_total = float(np.sum(energy.h / eps))
        field_v = abs(voltage) / (self.cell.gap_um * 1e-6 * s_total * eps) * 1e-6
        grad = energy.banded(x)[1]
        return DirectorProfile(
            gap_um=self.cell.gap_um, voltage_v=abs(float(voltage)), u=np.linspace(0.0, 1.0, self.n_z + 1),
            tilt_rad=theta, field_v_per_um=field_v, azimuth_deg=self.cell.alignment_azimuth_deg,
            pretilt_deg=self.cell.pretilt_deg, converged=False, residual=_residual(grad, energy.h), iterations=0,
            tolerance=self.tol, threshold_v=self.cell.threshold_v,
        )

    def free_energy(self, x: np.ndarray, voltage: float) -> float:
        """Free energy per area (J/m^2) at ``voltage``: Frank minus the electrostatic co-energy."""

        mat = self.cell.material
        return float(self.energy(voltage).value(x)) * mat.k11_pn * 1e-12 / (self.cell.gap_um * 1e-6)

    def dissipation(self, x: np.ndarray, voltage: float) -> float:
        """Dissipated power per area (W/m^2): ``gamma_1 h d sum (dt_j/dt)^2``."""

        rate = -self.kappa * self.energy(voltage).banded(x)[1]
        return float(self.gamma1 * self.h * self.cell.gap_um * 1e-6 * np.sum(rate * rate))


def _check_tols(step_tol: float, periodic_tol: float | None = None) -> None:
    if not (math.isfinite(step_tol) and step_tol > 0):
        raise ValueError("step_tol is a positive tolerance (rad)")
    if periodic_tol is not None and not (math.isfinite(periodic_tol) and periodic_tol > 0):
        raise ValueError("periodic_tol is a positive tolerance (rad)")


def _initial_state(dyn: _Dynamics, cell: Cell, initial, waveform: Waveform, n_z: int, tol: float) -> np.ndarray:
    if initial is None:
        return dyn.interior(solve_director(cell, waveform.rms_v, n_z=n_z, tol=tol))
    seed = initial.tilt_rad if isinstance(initial, DirectorProfile) else np.asarray(initial, dtype=float)
    if seed.shape != (n_z + 1,):
        raise ValueError(f"initial holds the {n_z + 1} node tilts of this grid")
    if isinstance(initial, DirectorProfile) and abs(initial.gap_um - cell.gap_um) > 1e-12 * cell.gap_um:
        raise ValueError("the initial director belongs to a cell of another gap")
    return np.asarray(seed[1:-1], dtype=float).copy()


@dataclass(frozen=True)
class DirectorTrajectory:
    """A transient of the director (:func:`director_dynamics`): sample ``k`` at ``times_s[k]`` (0 and every step end).
    ``tilt_rad[k]`` holds the ``n_z + 1`` node tilts (``u`` as :class:`~os_optics_lc.DirectorProfile`);
    ``voltages_v[k]`` is the voltage of the step that ends at sample ``k`` (sample 0: the first segment's);
    ``free_energy_j_per_m2[k]`` and ``dissipation_w_per_m2[k]`` are the free energy (Frank minus the co-energy) and the
    dissipated power ``gamma_1 integral (dt/dt)^2 dz`` of that state at that voltage."""

    times_s: np.ndarray
    voltages_v: np.ndarray
    u: np.ndarray
    tilt_rad: np.ndarray
    free_energy_j_per_m2: np.ndarray
    dissipation_w_per_m2: np.ndarray
    sampling: dict = field(default_factory=dict)


def director_dynamics(
    cell: Cell,
    waveform: Waveform,
    duration_s: float,
    *,
    initial: DirectorProfile | np.ndarray | None = None,
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    step_tol: float = DEFAULT_STEP_TOL,
) -> DirectorTrajectory:
    """The director's response to ``waveform`` (repeated) over ``duration_s`` from ``initial`` (a profile or the
    ``n_z + 1`` node tilts, the two boundary nodes being held at the pretilt; default: the static director at the
    waveform's RMS voltage). Model, discretization and step control: module docstring. Needs
    :attr:`Material.gamma1_pa_s`."""

    duration_s = _finite("duration_s", duration_s)
    if duration_s <= 0:
        raise ValueError("duration_s is positive")
    _check_tols(step_tol)
    dyn = _Dynamics(cell, n_z, tol)
    x = _initial_state(dyn, cell, initial, waveform, int(n_z), tol)
    # the segments over the duration
    durations, voltages = [], []
    elapsed, i = 0.0, 0
    period = list(zip(waveform.durations_s, waveform.voltages_v))
    while duration_s - elapsed > 1e-12 * duration_s:
        d, v = period[i % len(period)]
        d = min(d, duration_s - elapsed)
        durations.append(d)
        voltages.append(v)
        elapsed += d
        i += 1
    span = Waveform(tuple(durations), tuple(voltages))
    cap = min(duration_s, waveform.period_s) / MIN_STEPS_PER_PERIOD
    grid = dyn.choose_grid(x, span, step_tol, cap)
    _, _, states, worst = dyn.run(x, grid, record=True)
    times = np.concatenate([[0.0], np.cumsum([dt for dt, _ in grid])])
    step_v = np.array([voltages[0]] + [v for _, v in grid])
    return DirectorTrajectory(
        times_s=times,
        voltages_v=step_v,
        u=np.linspace(0.0, 1.0, int(n_z) + 1),
        tilt_rad=np.array([dyn.energy(0.0).full(s) for s in states]),
        free_energy_j_per_m2=np.array([dyn.free_energy(s, v) for s, v in zip(states, step_v)]),
        dissipation_w_per_m2=np.array([dyn.dissipation(s, v) for s, v in zip(states, step_v)]),
        sampling={"n_z": int(n_z), "steps": len(grid), "step_tol": step_tol, "max_error_estimate": worst,
                  "gamma1_pa_s": dyn.gamma1, "relaxation_time_s": relaxation_time_s(cell),
                  "scheme": "SDIRK2 (Alexander, L-stable), Newton stages, filtered error control"},
    )


def _periodic_state(dyn: _Dynamics, x0: np.ndarray, waveform: Waveform, step_tol: float, periodic_tol: float):
    """Shooting for the periodic steady state (module docstring): the start state, the period's grid, the states at
    its step ends, the number of periods integrated, the final periodic residual and the largest error estimate."""

    grid = dyn.choose_grid(x0, waveform, step_tol, waveform.period_s / MIN_STEPS_PER_PERIOD)
    periods = 0
    factor = None
    refresh = True
    previous = math.inf
    while True:
        x1, monodromy, states, worst = dyn.run(x0, grid, sensitivity=refresh, record=True)
        periods += 1
        r = x1 - x0
        residual = float(np.max(np.abs(r))) if r.size else 0.0
        if residual <= periodic_tol:
            return x0, grid, states, periods, residual, worst
        if periods >= MAX_PERIODS:
            raise RuntimeError(f"the periodic steady state did not converge: residual {residual:.3e} rad > "
                               f"{periodic_tol:.1e} rad after {periods} periods")
        if refresh:
            factor = lu_factor(np.eye(x0.size) - monodromy)
        # the chord iteration slowed: refresh the monodromy matrix on the next period
        refresh = residual > 0.01 * previous
        previous = residual
        x0 = x0 + lu_solve(factor, r)


def _carry(values: Sequence[complex], start: float) -> np.ndarray:
    """Arguments of ``values`` carried continuously from ``start`` (the argument of ``values[0]`` on a branch);
    ``ValueError`` where one step changes it by more than ``PHASE_STEP_RAD``."""

    values = np.asarray(values, dtype=complex)
    steps = np.angle(values[1:] / values[:-1])
    if steps.size and float(np.max(np.abs(steps))) > PHASE_STEP_RAD:
        raise ValueError("the phase moves by more than pi/2 between two samples: lower step_tol")
    return start + np.concatenate([[0.0], np.cumsum(steps)])


def _along(cell, wavelength_nm, incident, method, a: DirectorProfile, b_tilt: np.ndarray, start: tuple[float, float]):
    """The modulated and orthogonal phases at the director ``b_tilt``, carried continuously from ``start`` (at ``a``)
    along the straight path in tilt from ``a``."""

    count = 8
    while True:
        jones = []
        for s in np.linspace(0.0, 1.0, count + 1):
            tilt = (1 - s) * a.tilt_rad + s * b_tilt
            profile = DirectorProfile(a.gap_um, a.voltage_v, a.u, tilt, a.field_v_per_um, a.azimuth_deg,
                                      a.pretilt_deg, False, math.nan, 0, a.tolerance, a.threshold_v)
            r = reflect(cell, wavelength_nm, director=profile, incident=incident, method=method)
            jones.append(_in_axes(cell, r.jones_matrix))
        jones = np.array(jones)
        try:
            return (float(_carry(jones[:, 0, 0], start[0])[-1]), float(_carry(jones[:, 1, 1], start[1])[-1]))
        except ValueError:
            if count >= 1024:
                raise
            count *= 2


def _in_axes(cell: Cell, matrix: np.ndarray) -> np.ndarray:
    a = math.radians(cell.alignment_azimuth_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return rot.T @ matrix @ rot


def _from_axes(cell: Cell, matrix: np.ndarray) -> np.ndarray:
    a = math.radians(cell.alignment_azimuth_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return rot @ matrix @ rot.T


def _branch(value: complex, near: float) -> float:
    phase = float(np.angle(value))
    return phase + 2 * math.pi * round((near - phase) / (2 * math.pi))


@dataclass(frozen=True)
class TemporalResponse:
    """The periodic steady state of one waveform (:func:`temporal_response`).

    Time-resolved, over one period (sample ``k`` at ``times_s[k]``, 0 and every step end, so the last sample is the
    first again to ``periodic_tol``): ``voltages_v`` (of the step ending at the sample; sample 0: the last segment's),
    ``tilt_rad`` (node tilts), ``jones`` (the device-frame reflection matrix), ``phase_rad`` / ``orthogonal_phase_rad``
    (the modulated / orthogonal element's phase, continuous in time) and ``amplitude`` (``|R_aa|``).

    Frame means (trapezoidal time averages over the period): ``mean_jones``; ``mean_phase_rad`` / ``mean_amplitude``,
    the phase and modulus of the mean modulated element ``<R_aa>`` (the phase on the branch nearest
    ``time_mean_phase_rad``, the time mean of ``phase_rad``); ``mean_orthogonal_phase_rad`` the same for ``<R_bb>``;
    ``flicker_pp_rad`` (peak to peak of ``phase_rad``) and ``flicker_rms_rad`` (its RMS about its time mean);
    ``coherent_fraction`` ``|<R_aa>|^2 / <|R_aa|^2>``, at most 1 (a share of the field's power, not a loss: module
    docstring).

    Quasi-static comparison: ``rms_voltage_v`` and ``quasi_static_phase_rad`` / ``quasi_static_amplitude``, the static
    director's at the RMS voltage (on the branch the response's phases are carried from)."""

    wavelength_nm: float
    waveform: Waveform
    incident: Incident
    times_s: np.ndarray
    voltages_v: np.ndarray
    tilt_rad: np.ndarray
    jones: np.ndarray
    phase_rad: np.ndarray
    orthogonal_phase_rad: np.ndarray
    amplitude: np.ndarray
    mean_jones: np.ndarray
    mean_phase_rad: float
    mean_orthogonal_phase_rad: float
    mean_amplitude: float
    time_mean_phase_rad: float
    flicker_pp_rad: float
    flicker_rms_rad: float
    coherent_fraction: float
    rms_voltage_v: float
    quasi_static_phase_rad: float
    quasi_static_amplitude: float
    sampling: dict = field(default_factory=dict)

    @property
    def mean_tilt_rad(self) -> np.ndarray:
        """The time mean of the node tilts over the period (trapezoidal)."""

        return _time_mean(self.times_s, self.tilt_rad)


def _log_linear_mean(times: np.ndarray, values: np.ndarray, phase: np.ndarray) -> complex:
    """The time mean of a non-vanishing complex element whose log-modulus and (continuous) phase are taken linear in
    time on each step: exact for a phase that moves linearly within a step (trapezoidal on ``exp(i phase)`` is not)."""

    values = np.asarray(values, dtype=complex)
    z = np.log(np.abs(values[1:]) / np.abs(values[:-1])) + 1j * np.diff(phase)
    small = np.abs(z) < 1e-6
    factor = np.where(small, 1 + z / 2 + z * z / 6, (np.exp(z) - 1) / np.where(small, 1.0, z))
    return complex(np.sum(np.diff(times) * values[:-1] * factor) / float(times[-1] - times[0]))


def _linear_square_mean(times: np.ndarray, values: np.ndarray) -> float:
    """The time mean of the square of a real quantity taken linear in time on each step."""

    a, b = values[:-1], values[1:]
    return float(np.sum(np.diff(times) * (a * a + a * b + b * b) / 3.0) / float(times[-1] - times[0]))


def _coherent_fraction(mean: complex, mean_power: float) -> float:
    """``|<R_aa>|^2 / <|R_aa|^2>``, at most 1. On each step the numerator's mean is the exact integral of the
    log-linear element (:func:`_log_linear_mean`), and the trapezoidal mean of ``|R_aa|^2`` is at least the exact
    integral of the same element's squared modulus (that modulus is an exponential in time, which the trapezoid
    overestimates), so by Cauchy-Schwarz the ratio cannot exceed 1 but by rounding (a few ``1e-16``), which the clip
    removes."""

    return min(1.0, float(abs(mean) ** 2 / mean_power)) if mean_power > 0 else 1.0


def _time_mean(times: np.ndarray, values: np.ndarray):
    dt = np.diff(times)
    values = np.asarray(values)
    mid = 0.5 * (values[1:] + values[:-1])
    return np.tensordot(dt, mid, axes=(0, 0)) / float(times[-1] - times[0])


def _response(cell: Cell, waveform: Waveform, wavelength_nm: float, incident: Incident, method: Method, n_z: int,
              tol: float, step_tol: float, periodic_tol: float, static: DirectorProfile,
              static_phases: tuple[float, float], static_amplitude: float) -> TemporalResponse:
    dyn = _Dynamics(cell, n_z, tol)
    x0, grid, states, periods, residual, worst = _periodic_state(dyn, dyn.interior(static), waveform, step_tol,
                                                                 periodic_tol)
    times = np.concatenate([[0.0], np.cumsum([dt for dt, _ in grid])])
    step_v = np.array([waveform.voltages_v[-1]] + [v for _, v in grid])
    profiles = [dyn.profile(s, v) for s, v in zip(states, step_v)]
    results = [reflect(cell, wavelength_nm, director=p, incident=incident, method=method) for p in profiles]
    jones = np.array([r.jones_matrix for r in results])
    axes = np.array([_in_axes(cell, j) for j in jones])
    start = _along(cell, wavelength_nm, incident, method, static, profiles[0].tilt_rad, static_phases)
    phase = _carry(axes[:, 0, 0], start[0])
    ortho = _carry(axes[:, 1, 1], start[1])
    mean_axes = np.empty((2, 2), dtype=complex)
    mean_axes[0, 0] = _log_linear_mean(times, axes[:, 0, 0], phase)
    mean_axes[1, 1] = _log_linear_mean(times, axes[:, 1, 1], ortho)
    mean_axes[0, 1] = _time_mean(times, axes[:, 0, 1])
    mean_axes[1, 0] = _time_mean(times, axes[:, 1, 0])
    mean_jones = _from_axes(cell, mean_axes)
    time_mean_phase = float(_time_mean(times, phase))
    mean_power = float(_time_mean(times, np.abs(axes[:, 0, 0]) ** 2))
    return TemporalResponse(
        wavelength_nm=float(wavelength_nm),
        waveform=waveform,
        incident=incident,
        times_s=times,
        voltages_v=step_v,
        tilt_rad=np.array([p.tilt_rad for p in profiles]),
        jones=jones,
        phase_rad=phase,
        orthogonal_phase_rad=ortho,
        amplitude=np.abs(axes[:, 0, 0]),
        mean_jones=mean_jones,
        mean_phase_rad=_branch(mean_axes[0, 0], time_mean_phase),
        mean_orthogonal_phase_rad=_branch(mean_axes[1, 1], float(_time_mean(times, ortho))),
        mean_amplitude=float(abs(mean_axes[0, 0])),
        time_mean_phase_rad=time_mean_phase,
        flicker_pp_rad=float(np.max(phase) - np.min(phase)),
        flicker_rms_rad=math.sqrt(max(0.0, _linear_square_mean(times, phase - time_mean_phase))),
        coherent_fraction=_coherent_fraction(mean_axes[0, 0], mean_power),
        rms_voltage_v=waveform.rms_v,
        quasi_static_phase_rad=float(static_phases[0]),
        quasi_static_amplitude=float(static_amplitude),
        sampling={
            "method": method, "n_z": int(n_z), "steps": len(grid), "periods": periods,
            "periodic_residual_rad": residual, "periodic_tol": periodic_tol, "step_tol": step_tol,
            "max_error_estimate": worst, "gamma1_pa_s": dyn.gamma1, "relaxation_time_s": relaxation_time_s(cell),
            "scheme": "SDIRK2 (Alexander, L-stable), Newton stages, filtered error control, shooting",
        },
    )


def _default_incident(cell: Cell, incident: Incident | None) -> Incident:
    if incident is not None:
        return incident if isinstance(incident, Incident) else Incident(tuple(incident))
    a = math.radians(cell.alignment_azimuth_deg)
    return Incident((math.cos(a), math.sin(a)))


@_one_warning_per_call
def temporal_response(
    cell: Cell,
    waveform: Waveform,
    wavelength_nm: float,
    *,
    incident: Incident | None = None,
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    step_tol: float = DEFAULT_STEP_TOL,
    periodic_tol: float = DEFAULT_PERIODIC_TOL,
) -> TemporalResponse:
    """The periodic steady state of ``cell`` driven by ``waveform`` and its reflection at ``wavelength_nm`` over one
    period: time-resolved phase, frame means and phase flicker (:class:`TemporalResponse`; model: module docstring).
    ``incident`` as for :func:`~os_optics_lc.lookup_table` (default: normal incidence along the modulated axis). Needs
    :attr:`Material.gamma1_pa_s`."""

    _check_tols(step_tol, periodic_tol)
    incident = _default_incident(cell, incident)
    static = solve_director(cell, waveform.rms_v, n_z=n_z, tol=tol)
    r = reflect(cell, wavelength_nm, director=static, incident=incident, method=method)
    return _response(cell, waveform, wavelength_nm, incident, method, int(n_z), tol, step_tol, periodic_tol, static,
                     (r.phase_rad, r.orthogonal_phase_rad), r.amplitude)


@dataclass(frozen=True)
class TemporalTable:
    """Per-level frame means of a :class:`WaveformDrive` (:func:`temporal_table`), arrays indexed like ``levels``.

    The fields a :class:`~os_optics_lc.LookupTable` has, for the frame-mean reflection: ``jones`` (``mean_jones`` of
    each level), ``phase_rad`` / ``orthogonal_phase_rad`` (``mean_phase_rad`` / ``mean_orthogonal_phase_rad``),
    ``retardance_rad`` (their difference), ``amplitude`` (``mean_amplitude``), ``orthogonal_amplitude`` (``|<R_bb>|``),
    ``incident`` and ``sampling`` (with ``sampling["cell"]``); so :func:`os_optics_lc.engine_reflection_matrix` and the
    engine adapter take it as they take a table. The flicker: ``flicker_pp_rad``, ``flicker_rms_rad``,
    ``coherent_fraction``, ``time_mean_phase_rad``. ``quasi_static`` is the :func:`~os_optics_lc.lookup_table` of
    :meth:`WaveformDrive.rms_drive` (the static model of the same drive; its branch is the one the levels' phases are
    carried from) and ``responses`` each level's :class:`TemporalResponse`."""

    wavelength_nm: float
    levels: np.ndarray
    jones: np.ndarray
    phase_rad: np.ndarray
    orthogonal_phase_rad: np.ndarray
    retardance_rad: np.ndarray
    amplitude: np.ndarray
    orthogonal_amplitude: np.ndarray
    time_mean_phase_rad: np.ndarray
    flicker_pp_rad: np.ndarray
    flicker_rms_rad: np.ndarray
    coherent_fraction: np.ndarray
    incident: Incident
    quasi_static: object
    responses: tuple[TemporalResponse, ...]
    sampling: dict = field(default_factory=dict)


@_one_warning_per_call
def temporal_table(
    cell: Cell,
    drive: WaveformDrive,
    wavelength_nm: float,
    *,
    levels: Sequence[int] | np.ndarray | None = None,
    incident: Incident | None = None,
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    step_tol: float = DEFAULT_STEP_TOL,
    periodic_tol: float = DEFAULT_PERIODIC_TOL,
) -> TemporalTable:
    """:func:`temporal_response` of every requested level of ``drive`` (default: all), each level's phases carried from
    the quasi-static :func:`~os_optics_lc.lookup_table` of :meth:`WaveformDrive.rms_drive` (so they share its branch).
    About as costly as one temporal response per level."""

    from .device import lookup_table

    _check_tols(step_tol, periodic_tol)
    incident = _default_incident(cell, incident)
    if levels is None:
        level_array = np.arange(drive.levels)
    else:
        level_array = np.unique(np.asarray(levels, dtype=np.int64))
        if level_array.size == 0:
            raise ValueError("levels is not empty")
    waveforms = [drive.waveform(int(g)) for g in level_array]
    static = lookup_table(cell, drive.rms_drive(), wavelength_nm, levels=level_array, incident=incident, method=method,
                          n_z=n_z, tol=tol)
    responses = tuple(
        _response(cell, w, wavelength_nm, incident, method, int(n_z), tol, step_tol, periodic_tol, static.directors[i],
                  (float(static.phase_rad[i]), float(static.orthogonal_phase_rad[i])), float(static.amplitude[i]))
        for i, w in enumerate(waveforms)
    )
    phase = np.array([r.mean_phase_rad for r in responses])
    ortho = np.array([r.mean_orthogonal_phase_rad for r in responses])
    jones = np.array([r.mean_jones for r in responses])
    axes = np.array([_in_axes(cell, j) for j in jones])
    return TemporalTable(
        wavelength_nm=float(wavelength_nm),
        levels=level_array,
        jones=jones,
        phase_rad=phase,
        orthogonal_phase_rad=ortho,
        retardance_rad=phase - ortho,
        amplitude=np.abs(axes[:, 0, 0]),
        orthogonal_amplitude=np.abs(axes[:, 1, 1]),
        time_mean_phase_rad=np.array([r.time_mean_phase_rad for r in responses]),
        flicker_pp_rad=np.array([r.flicker_pp_rad for r in responses]),
        flicker_rms_rad=np.array([r.flicker_rms_rad for r in responses]),
        coherent_fraction=np.array([r.coherent_fraction for r in responses]),
        incident=incident,
        quasi_static=static,
        responses=responses,
        sampling={"method": method, "n_z": int(n_z), "step_tol": step_tol, "periodic_tol": periodic_tol,
                  "gamma1_pa_s": _gamma1(cell), "relaxation_time_s": relaxation_time_s(cell), "cell": cell,
                  "frame_mean": True},
    )
