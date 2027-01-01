"""Derived answers of the 2D row solver for patterns (issue #10): a step's cross-talk kernel and smoothing length, and a
periodic pattern's diffraction efficiency against a target. Opt-in; built on :func:`~os_optics_lc.solve_director_row`
and :func:`~os_optics_lc.row_response`, whose physics it does not change.

Both answers are for **normal incidence**, light polarized along the alignment azimuth (the modulated axis), with the
**local-column optics** of :func:`~os_optics_lc.row_response`: each node column of the solved row reflects as a uniform
cell at its own tilt profile. The field they read is the modulated element ``a(s) = amplitude exp(i phase)`` of each
column (relative to an ideal mirror). With the Jones method the orthogonal (ordinary) phase is the same in every
column, so these are also the answers for the retardance ``phase - orthogonal_phase`` the engine's ``ORTHOGONAL``
reference carries (:meth:`RowResponse.order_efficiency`).

**Step cross-talk** (:func:`step_crosstalk`, :func:`voltage_step_crosstalk`). A periodic row of ``run`` pixels at
``from_v`` followed by ``run`` at ``to_v`` holds a rising step (``from -> to`` along +s) and a falling one (``to ->
from``, at the wrap-around). Across each, between the centres of the two runs, the modulated phase is unwrapped and
normalized to its *share* of the step, 0 at the start run's centre and 1 at the end run's. Read from it
(:class:`EdgeTransition`): the 10-90 % width (from the first rise through 10 % to the last rise through 90 %: the
whole extent of the transition where it is not monotonic), its centre against the electrodes' boundary (the pretilt
breaks the ``s -> -s`` symmetry, so rising and falling steps differ), the cross-talk kernel ``d share / ds`` (unit
area; the phase response of the step to an ideal one is the ideal step convolved with it) and its RMS width, and an
equivalent smoothing length ``sigma``: the standard deviation of the Gaussian whose integral, an error-function step,
fits the share by least squares (an ideal step smoothed by that Gaussian has a 10-90 % width of ``2.563 sigma``). This
``sigma`` smooths the **phase**; ``fringing_um`` of :func:`~os_optics_lc.subpixel_field` smooths the RMS *voltage* and
is a different quantity. A second row, one ``to_v`` pixel inside ``2 run`` pixels at ``from_v``, gives the share of
the local step that a lone pixel reaches at its centre (``lone_pixel_share``). ``run`` defaults to
``ceil(2 EDGE_PAD_GAPS d / p)`` (at least 2), so every run centre lies at least ``EDGE_PAD_GAPS`` cell gaps from the
nearest step, where the lateral response has decayed by about ``exp(-3 pi)``; ``plateau_error_rad`` states how close
the run centres come to the local 1D phases (same ``n_z``). Near or below the Freedericksz threshold the lateral
response decays more slowly (the soft mode) and a longer ``run_pixels`` is needed: raise it until ``plateau_error_rad``
is small.

**Pattern efficiency** (:func:`pattern_efficiency`). One period of a periodic row, ``P`` pixels at gray levels (given,
or chosen as the levels whose retardance relative to level 0 is nearest, modulo ``2 pi``, to a target phase per
pixel), solved with a periodic boundary. Order ``m`` is the Fourier component ``exp(+2 pi i m s / (P p))`` of ``a(s)``
along the pattern axis: its efficiency is ``|mean(a exp(-2 pi i m s / (P p)))|^2`` over the ``n_s = P
nodes_per_pixel`` equally spaced node columns (exact for the sampled field's Fourier series; the orders repeat with
period ``n_s``, and the ``n_s`` distinct ones sum to the mean reflectance ``mean |a|^2`` by Parseval: 1 for a lossless
cell on an ideal mirror). The **local 1D** prediction is the same sum over the same columns with every column at its
own pixel's uniform-cell response (an ideal step at each pixel boundary, the same ``n_z``), so the difference is the
fringing field and the lateral elasticity alone. On these columns it differs from the Fourier series of the
continuous pixelated field by a factor ``((pi m / n_s) / sin(pi m / n_s))^2`` in efficiency (about ``1 + 8e-4`` for
``m = 1`` at 64 columns). Where a target phase is given, the target field ``exp(i target)`` (held per pixel) gives
its own orders and the overlap ``|mean(conj(t) a)|^2 / mean |a|^2`` (1 for a field equal to the target up to a constant
phase) of the solved and the local 1D fields.

What this does not model: everything :mod:`os_optics_lc.director2d` does not (rows only, the azimuth held fixed, no
weak anchoring or disclinations, local-column optics, a declared linear gap potential, RMS drive). Oblique incidence is
not supported (the orders' power would need the obliquity factors and the Berreman columns' cross-coupling). The
efficiencies are those of the reflected field at the reference plane: no aperture, no light from the gaps beyond what
the solved columns carry, no engine propagation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Real
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

from .cell import Cell, DriveMap, _checked_level
from .device import lookup_table
from .director import solve_director
from .director2d import EDGE_PAD_GAPS, Director2D, RowDirector, RowResponse, row_response, solve_director_row
from .optics import Incident, Method, _reflect

#: The 10-90 % width of an ideal step smoothed by a Gaussian of unit standard deviation: ``2 sqrt(2) erfinv(0.8)``.
GAUSSIAN_10_90 = 2.5631031310892007
#: A step whose plateaus differ by less than this (rad) has no transition to read.
MIN_STEP_RAD = 1e-6
#: The largest phase change (rad) between neighbouring node columns that the unwrapped share accepts: beyond it the
#: unwrapping is ambiguous, and the solve asks for more ``nodes_per_pixel``.
MAX_COLUMN_STEP_RAD = 0.9 * math.pi
#: Node columns whose modulated amplitude is below this share of the row's largest are left out of the field-phase test
#: of :func:`pattern_efficiency` (a phase is not defined at a zero, where ``angle(x / 0)`` is ``nan``); the round-trip
#: test still covers them.
AMPLITUDE_FLOOR = 1e-6
#: Voltage steps of the sweep that carries the local 1D step's branch from ``from_v`` to ``to_v`` (doubled until no
#: step of the sweep moves the phase by more than a quarter turn).
LOCAL_SWEEP_STEPS = 64


def _grid(director_2d: Director2D | None) -> Director2D:
    if director_2d is None:
        return Director2D()
    if not isinstance(director_2d, Director2D):
        raise ValueError("director_2d is a Director2D (or None: its defaults)")
    return director_2d


def _gap(options: Director2D, pitch_um: float, fill_factor: float) -> float:
    fill = float(fill_factor)
    if not (math.isfinite(fill) and 0 < fill <= 1):
        raise ValueError("fill_factor lies in (0, 1]")
    if options.electrode_gap_um is not None:
        return float(options.electrode_gap_um)
    return pitch_um * (1 - math.sqrt(fill))


def _incident(cell: Cell) -> Incident:
    a = math.radians(cell.alignment_azimuth_deg)
    return Incident((math.cos(a), math.sin(a)))


def _modulated(response: RowResponse) -> np.ndarray:
    """The modulated element ``amplitude exp(i phase)`` of every column (module docstring)."""

    return response.amplitude * np.exp(1j * response.phase_rad)


def _local(cell: Cell, voltages: Sequence[float], wavelength_nm: float, n_z: int, tol: float,
           method: Method) -> dict[float, complex]:
    """Each distinct voltage's uniform-cell modulated element on the row's ``n_z`` (the local 1D response)."""

    out: dict[float, complex] = {}
    incident = _incident(cell)
    previous = None
    for v in sorted(set(float(x) for x in voltages)):
        previous = solve_director(cell, v, n_z=n_z, tol=min(tol, 1e-10), initial=previous)
        result = _reflect(cell, wavelength_nm, director=previous, incident=incident, method=method)[0]
        out[v] = complex(result.amplitude * np.exp(1j * result.phase_rad))
    return out


def _local_step(cell: Cell, from_v: float, to_v: float, wavelength_nm: float, n_z: int, tol: float,
                method: Method) -> float:
    """The local 1D modulated phase step from ``from_v`` to ``to_v``, its branch carried by a voltage sweep."""

    incident = _incident(cell)
    steps = LOCAL_SWEEP_STEPS
    while True:
        phases, previous = [], None
        for v in np.linspace(from_v, to_v, steps + 1):
            previous = solve_director(cell, float(v), n_z=n_z, tol=min(tol, 1e-10), initial=previous)
            result = _reflect(cell, wavelength_nm, director=previous, incident=incident, method=method)[0]
            phases.append(result.phase_rad)
        jumps = np.abs(np.angle(np.exp(1j * np.diff(phases))))
        if float(np.max(jumps, initial=0.0)) <= 0.5 * math.pi or steps >= 64 * LOCAL_SWEEP_STEPS:
            return float(np.sum(np.angle(np.exp(1j * np.diff(phases)))))
        steps *= 2


@dataclass(frozen=True)
class EdgeTransition:
    """One step of a :class:`StepCrosstalk` (module docstring). ``rising``: ``from_v -> to_v`` along +s (else ``to_v
    -> from_v``). ``s_um``: the node columns between the two run centres, relative to the electrodes' boundary (the
    middle of the gap); ``share``: the unwrapped modulated phase there as a share of the step (0 at the first column, 1
    at the last); ``kernel_s_um`` / ``kernel_per_um``: ``d share / ds`` between neighbouring columns (unit area).
    ``width_10_90_um``: from the first rise through 0.1 to the last rise through 0.9; ``centre_um``: their midpoint
    (relative to the boundary); ``smoothing_um``: the fitted Gaussian ``sigma`` of an error-function step, with its
    centre ``fit_centre_um`` and RMS residual ``fit_rms`` (in share); ``kernel_rms_um``: the kernel's RMS width about
    its mean; ``monotonic``: the share never falls (by more than ``1e-9``); ``overshoot``: how far it leaves ``[0,
    1]``."""

    rising: bool
    s_um: np.ndarray
    share: np.ndarray
    kernel_s_um: np.ndarray
    kernel_per_um: np.ndarray
    width_10_90_um: float
    centre_um: float
    smoothing_um: float
    fit_centre_um: float
    fit_rms: float
    kernel_rms_um: float
    monotonic: bool
    overshoot: float


@dataclass(frozen=True)
class StepCrosstalk:
    """How a phase step between two drive voltages is smoothed by the fringing field and lateral elasticity (module
    docstring). ``from_v`` / ``to_v`` (and ``from_level`` / ``to_level`` where :func:`step_crosstalk` gave levels);
    ``pitch_um``, ``electrode_gap_um``, ``run_pixels``; ``rising`` and ``falling``: the two :class:`EdgeTransition`;
    ``step_rad``: the solved plateaus' modulated phase step (``to - from``, continuous across the rising edge);
    ``local_step_rad``: the local 1D step on the same ``n_z``, its branch carried by a voltage sweep (the solved
    steps must lie within ``pi`` of it, else the columns are too coarse and the call raises); ``plateau_error_rad``:
    the largest difference of a run centre's phase from its local 1D phase (modulo ``2 pi``); ``lone_pixel_share``:
    the share of ``step_rad`` that a lone ``to_v`` pixel inside ``from_v`` reaches at its centre (``nan`` if not
    computed); ``row`` / ``lone_row``: the solved rows."""

    from_v: float
    to_v: float
    from_level: int | None
    to_level: int | None
    pitch_um: float
    electrode_gap_um: float
    run_pixels: int
    wavelength_nm: float
    rising: EdgeTransition
    falling: EdgeTransition
    step_rad: float
    local_step_rad: float
    plateau_error_rad: float
    lone_pixel_share: float
    row: RowDirector
    lone_row: RowDirector | None

    @property
    def smoothing_um(self) -> float:
        """The larger of the two edges' fitted smoothing lengths."""

        return max(self.rising.smoothing_um, self.falling.smoothing_um)

    @property
    def width_10_90_um(self) -> float:
        """The larger of the two edges' 10-90 % widths."""

        return max(self.rising.width_10_90_um, self.falling.width_10_90_um)


def _crossing(s: np.ndarray, share: np.ndarray, level: float, first: bool) -> float:
    """The interpolated ``s`` of the first (or last) upward crossing of ``level``."""

    up = np.nonzero((share[:-1] < level) & (share[1:] >= level))[0]
    if up.size == 0:
        return math.nan
    i = int(up[0] if first else up[-1])
    w = (level - share[i]) / (share[i + 1] - share[i])
    return float(s[i] + w * (s[i + 1] - s[i]))


def _unwrapped(field: np.ndarray) -> np.ndarray:
    """The modulated phase along neighbouring columns, refused where it is ambiguous (``MAX_COLUMN_STEP_RAD``)."""

    jumps = np.abs(np.angle(field[1:] / field[:-1]))
    if jumps.size and float(np.max(jumps)) > MAX_COLUMN_STEP_RAD:
        raise ValueError(f"the phase changes by {float(np.max(jumps)):.2f} rad between neighbouring node columns: "
                         "too much to unwrap; raise nodes_per_pixel")
    return np.unwrap(np.angle(field))


def _resolved(row: RowDirector, wavelength_nm: float, field: np.ndarray) -> None:
    """Refuses a periodic row whose node columns are too coarse for its transitions, as the step functions do: where
    the liquid crystal's round-trip phase (the Jones round trip of each column, continuous in its director, so whole
    turns count) or the solved field's modulated phase changes by more than ``MAX_COLUMN_STEP_RAD`` between
    neighbouring columns (the wrap-around included), the sampled field does not resolve the transition, and its orders
    alias."""

    incident = _incident(row.cell)
    round_trip = np.array([_reflect(row.cell, wavelength_nm, director=row.column(i), incident=incident,
                                    method="jones")[0].phase_rad for i in range(row.s_um.size)])
    if not (np.all(np.isfinite(field)) and np.all(np.isfinite(round_trip))):
        raise ValueError("the row's reflected field is not finite at every node column")
    turned = np.abs(np.diff(np.append(round_trip, round_trip[0])))
    amplitude = np.abs(field)
    floor = AMPLITUDE_FLOOR * float(np.max(amplitude))
    both = (amplitude > floor) & (np.roll(amplitude, -1) > floor)
    jumps = np.abs(np.angle(np.roll(field, -1)[both] / field[both]))
    worst = float(max(np.max(turned), np.max(jumps, initial=0.0)))
    if worst > MAX_COLUMN_STEP_RAD:
        raise ValueError(f"the phase changes by {worst:.2f} rad between neighbouring node columns: the columns are too "
                         "coarse for the pattern's transitions and its orders alias; raise nodes_per_pixel")


def _edge(s: np.ndarray, field: np.ndarray, rising: bool) -> EdgeTransition:
    phase = _unwrapped(field)
    step = phase[-1] - phase[0]
    if abs(step) < MIN_STEP_RAD:
        raise ValueError(f"the two voltages' solved phases differ by {step:.2e} rad: there is no step to read")
    share = (phase - phase[0]) / step
    x10 = _crossing(s, share, 0.1, first=True)
    x90 = _crossing(s, share, 0.9, first=False)
    mid = 0.5 * (s[1:] + s[:-1])
    kernel = np.diff(share) / np.diff(s)
    weights = kernel * np.diff(s)
    mean = float(np.sum(weights * mid))
    rms = float(math.sqrt(max(np.sum(weights * (mid - mean) ** 2), 0.0)))
    width = x90 - x10
    sigma0 = width / GAUSSIAN_10_90 if math.isfinite(width) and width > 0 else rms or (s[1] - s[0])
    centre0 = 0.5 * (x10 + x90) if math.isfinite(width) else mean

    def residual(p):
        return 0.5 * (1 + erf((s - p[0]) / (math.sqrt(2) * abs(p[1])))) - share

    fit = least_squares(residual, [centre0, max(sigma0, 1e-3 * (s[1] - s[0]))])
    return EdgeTransition(
        rising=rising, s_um=s, share=share, kernel_s_um=mid, kernel_per_um=kernel, width_10_90_um=float(width),
        centre_um=float(0.5 * (x10 + x90)), smoothing_um=float(abs(fit.x[1])), fit_centre_um=float(fit.x[0]),
        fit_rms=float(math.sqrt(np.mean(fit.fun**2))), kernel_rms_um=rms,
        monotonic=bool(np.all(np.diff(share) > -1e-9)),
        overshoot=float(max(np.max(share) - 1.0, -np.min(share), 0.0)),
    )


def default_run_pixels(cell: Cell, pitch_um: float) -> int:
    """The run length of :func:`voltage_step_crosstalk` (module docstring): ``ceil(2 EDGE_PAD_GAPS d / p)``, at least
    2."""

    return max(2, int(math.ceil(2 * EDGE_PAD_GAPS * cell.gap_um / pitch_um - 1e-9)))


def voltage_step_crosstalk(
    cell: Cell,
    from_v: float,
    to_v: float,
    wavelength_nm: float,
    *,
    pitch_um: float,
    electrode_gap_um: float = 0.0,
    director_2d: Director2D | None = None,
    run_pixels: int | None = None,
    lone_pixel: bool = True,
    method: Method = "jones",
) -> StepCrosstalk:
    """The cross-talk of a step from ``from_v`` to ``to_v`` (RMS volts) on a row of ``pitch_um`` pixels with
    ``electrode_gap_um`` gaps (module docstring). ``director_2d`` sets the grid and solver options (``nodes_per_pixel``,
    ``n_z``, ``tol``, ``k22_pn``, ``escapes``). The row is periodic by construction and has an explicit gap, so the
    options ``electrode_gap_um`` and ``boundary`` on the director do not apply here. ``run_pixels``: the length of each run (default :func:`default_run_pixels`); ``lone_pixel``: also
    solve the lone-pixel row."""

    options = _grid(director_2d)
    pitch = float(pitch_um)
    if not (math.isfinite(pitch) and pitch > 0):
        raise ValueError("pitch_um must be positive")
    run = default_run_pixels(cell, pitch) if run_pixels is None else run_pixels
    if int(run) != run or run < 2:
        raise ValueError("run_pixels is an integer >= 2")
    run = int(run)
    a, b = float(from_v), float(to_v)
    kw = dict(pitch_um=pitch, electrode_gap_um=float(electrode_gap_um), nodes_per_pixel=options.nodes_per_pixel,
              n_z=options.n_z, tol=options.tol, k22_pn=options.k22_pn, escapes=options.escapes)
    row = solve_director_row(cell, [a] * run + [b] * run, **kw)
    field = _modulated(row_response(row, wavelength_nm, method=method))
    k = options.nodes_per_pixel
    n_s = field.size
    half = run * k // 2  # the column just past the first run's centre
    boundary = row.s_start_um + run * pitch  # the electrodes' boundary of the rising step (middle of the gap)
    rise = np.arange(half, run * k + half + 1)
    fall = np.arange(run * k + half, n_s + half + 1)
    s_rise = row.s_um[rise] - boundary
    s_fall = row.s_um[fall % n_s] + np.where(fall >= n_s, row.period_um, 0.0) - (boundary + run * pitch)
    rising = _edge(s_rise, field[rise], rising=True)
    falling = _edge(s_fall, field[fall % n_s], rising=False)

    local = _local(cell, (a, b), wavelength_nm, options.n_z, options.tol, method)
    phase = _unwrapped(field[rise])
    step = float(phase[-1] - phase[0])
    local_step = _local_step(cell, a, b, wavelength_nm, options.n_z, options.tol, method)
    back_phase = _unwrapped(field[fall % n_s])
    back = float(back_phase[-1] - back_phase[0])
    if abs(step - local_step) > math.pi or abs(back + local_step) > math.pi:
        raise ValueError(f"the solved steps ({step:.3f} and {back:.3f} rad) are not on the local 1D step's branch "
                         f"({local_step:.3f} rad): the phase is ambiguous between node columns; raise nodes_per_pixel")
    plateau = max(abs(float(np.angle(field[i] / local[v]))) for i, v in ((rise[0], a), (rise[-1], b)))

    lone_share, lone_row = math.nan, None
    if lone_pixel:
        lone_row = solve_director_row(cell, [a] * run + [b] + [a] * run, **kw)
        lone = _modulated(row_response(lone_row, wavelength_nm, method=method))
        centre = run * k + k // 2  # the lone pixel's centre column (just past its centre for an even k)
        lone_phase = _unwrapped(lone[: centre + 1])  # from the middle of the from_v region (column 0)
        value = 0.5 * (lone_phase[-1] + lone_phase[-2]) if k % 2 == 0 else lone_phase[-1]
        lone_share = float((value - lone_phase[0]) / step) if abs(step) >= MIN_STEP_RAD else math.nan

    return StepCrosstalk(
        from_v=a, to_v=b, from_level=None, to_level=None, pitch_um=pitch, electrode_gap_um=float(electrode_gap_um),
        run_pixels=run, wavelength_nm=float(wavelength_nm), rising=rising, falling=falling, step_rad=step,
        local_step_rad=float(local_step), plateau_error_rad=float(plateau), lone_pixel_share=lone_share, row=row,
        lone_row=lone_row,
    )


def step_crosstalk(
    cell: Cell,
    drive: DriveMap,
    wavelength_nm: float,
    level_pairs: Sequence[tuple[int, int]],
    *,
    pitch_um: float,
    fill_factor: float = 1.0,
    director_2d: Director2D | None = None,
    run_pixels: int | None = None,
    lone_pixel: bool = True,
    method: Method = "jones",
) -> tuple[StepCrosstalk, ...]:
    """:func:`voltage_step_crosstalk` for each ``(from_level, to_level)`` of ``drive``. The electrode gap is
    ``director_2d.electrode_gap_um``, or (``None``, the default) ``pitch (1 - sqrt(fill_factor))``, as in
    :func:`~os_optics_lc.subpixel_field`."""

    options = _grid(director_2d)
    gap = _gap(options, float(pitch_um), fill_factor)
    out = []
    pairs = [(_checked_level(lo, drive.levels), _checked_level(hi, drive.levels)) for lo, hi in level_pairs]
    for lo, hi in pairs:
        result = voltage_step_crosstalk(cell, drive.voltage(lo), drive.voltage(hi), wavelength_nm, pitch_um=pitch_um,
                                        electrode_gap_um=gap, director_2d=options, run_pixels=run_pixels,
                                        lone_pixel=lone_pixel, method=method)
        out.append(_with_levels(result, lo, hi))
    return tuple(out)


def _with_levels(result: StepCrosstalk, lo: int, hi: int) -> StepCrosstalk:
    return replace(result, from_level=lo, to_level=hi)


@dataclass(frozen=True)
class PatternEfficiency:
    """The diffraction orders of one period of a periodic row (module docstring). ``levels`` / ``voltages_v``: the
    period's pixels; ``target_phase_rad``: the target per pixel (``None`` where levels were given); ``target_order``;
    ``orders``: the listed orders, with ``solved``, ``local_1d`` and ``target`` (the target field's own; ``None``
    without a target) their efficiencies; ``parasitic``: the strongest other orders of the solved field, ``(order,
    solved, local_1d)``, strongest first; ``reflectance`` / ``local_reflectance``: ``mean |a|^2``, which the
    ``n_s`` distinct orders sum to; ``target_overlap`` / ``local_target_overlap``: the overlap with the target field
    (``nan`` without a target); ``response``: the solved columns; ``spectrum`` / ``local_spectrum``: the efficiencies of
    all ``n_s`` distinct orders, order ``m`` at index ``m mod n_s``."""

    levels: np.ndarray
    voltages_v: np.ndarray
    target_phase_rad: np.ndarray | None
    target_order: int
    orders: np.ndarray
    solved: np.ndarray
    local_1d: np.ndarray
    target: np.ndarray | None
    parasitic: tuple[tuple[int, float, float], ...]
    reflectance: float
    local_reflectance: float
    target_overlap: float
    local_target_overlap: float
    pitch_um: float
    electrode_gap_um: float
    wavelength_nm: float
    row: RowDirector
    response: RowResponse
    spectrum: np.ndarray
    local_spectrum: np.ndarray

    @property
    def period_pixels(self) -> int:
        return int(self.levels.size)

    def efficiency(self, order: int) -> float:
        """The solved field's efficiency into ``order`` (any integer; the orders repeat with period ``n_s``)."""

        return float(self.spectrum[int(order) % self.spectrum.size])

    def local_efficiency(self, order: int) -> float:
        """The local 1D (ideal step) efficiency into ``order``."""

        return float(self.local_spectrum[int(order) % self.local_spectrum.size])

    @property
    def target_efficiency(self) -> float:
        return self.efficiency(self.target_order)

    @property
    def local_target_efficiency(self) -> float:
        return self.local_efficiency(self.target_order)

    @property
    def total(self) -> float:
        """The sum over the ``n_s`` distinct orders of the solved field (``reflectance``, Parseval)."""

        return float(np.sum(self.spectrum))

    @property
    def local_total(self) -> float:
        return float(np.sum(self.local_spectrum))


def _spectrum(field: np.ndarray) -> np.ndarray:
    """``|mean(a exp(-2 pi i m q / n))|^2`` for ``m = 0 .. n - 1`` (module docstring)."""

    return np.abs(np.fft.fft(field) / field.size) ** 2


def _orders(n: int, limit: int) -> np.ndarray:
    """Signed orders ``-limit .. limit`` within the ``n`` distinct ones."""

    # Even grids identify both signs of the Nyquist order. Keep the positive sign once.
    return np.arange(-min(limit, (n - 1) // 2), min(limit, n // 2) + 1)


def _integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be an integer")
    try:
        integer = int(value)
        if integer != value:
            raise ValueError(f"{name} must be an integer")
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an integer") from None
    return integer


def _target_phase(value, message: str) -> np.ndarray:
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(message)
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, Real):
            raise ValueError(message)
    try:
        phase = raw.astype(float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
    if not np.isfinite(phase).all():
        raise ValueError(message)
    return phase


def _levels(value, drive: DriveMap, message: str) -> np.ndarray:
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(message)
    integer_levels = []
    for item in raw:
        try:
            integer = _integer(item, message)
        except ValueError:
            raise ValueError(message) from None
        if not 0 <= integer < drive.levels:
            raise ValueError(message)
        integer_levels.append(integer)
    return np.asarray(integer_levels, dtype=int)


def levels_for_phase(cell: Cell, drive: DriveMap, wavelength_nm: float, target_phase_rad: Sequence[float], *,
                     n_z: int, tol: float = 1e-9, method: Method = "jones") -> np.ndarray:
    """The drive level whose retardance relative to level 0 is nearest (modulo ``2 pi``) to each target phase, from a
    :func:`~os_optics_lc.lookup_table` on ``n_z``."""

    target = _target_phase(target_phase_rad, "target_phase_rad holds one finite phase per pixel")
    table = lookup_table(cell, drive, wavelength_nm, n_z=n_z, tol=tol, method=method)
    relative = table.retardance_rad - table.retardance_rad[0]
    distance = np.abs((relative[None, :] - target[:, None] + math.pi) % (2 * math.pi) - math.pi)
    return np.argmin(distance, axis=1)


def pattern_efficiency(
    cell: Cell,
    drive: DriveMap,
    wavelength_nm: float,
    *,
    pitch_um: float,
    levels: Sequence[int] | None = None,
    target_phase_rad: Sequence[float] | None = None,
    target_order: int | None = None,
    fill_factor: float = 1.0,
    director_2d: Director2D | None = None,
    max_order: int | None = None,
    parasitic: int = 4,
    method: Method = "jones",
) -> PatternEfficiency:
    """The diffraction efficiency of one period of a periodic row into its orders, solved and local 1D (module
    docstring). Give the period's gray ``levels``, or ``target_phase_rad`` (one value per pixel; the levels are then
    chosen by :func:`levels_for_phase` on the row's ``n_z``), or both (the levels are used and the target gives the
    overlap and the target's own orders). ``target_order``: default the target field's strongest order (ties: the
    smallest ``|m|``, then the positive one), or 1 without a target. ``max_order``: list the orders ``-max_order ..
    max_order`` (default ``P + 1``, distinct bins only, positive Nyquist). ``parasitic``: how many of the strongest
    other orders to name. The electrode gap and the grid follow :func:`step_crosstalk`. As in the step
    functions, a row whose liquid-crystal round-trip phase (whole turns counted) or solved modulated phase changes by
    more than ``MAX_COLUMN_STEP_RAD`` between neighbouring node columns (the wrap-around included) raises and asks for
    more ``nodes_per_pixel``: the columns are too coarse for the pattern's transitions, and the orders alias (columns
    whose amplitude is below ``AMPLITUDE_FLOOR`` of the row's largest have no phase and are left out of the field's
    test; a field that is not finite raises). Passing this guard does not establish convergence. Refining
    ``nodes_per_pixel`` or ``n_z`` can select a different director minimum or resolve a previously invisible
    electrode gap. Compare the state and gap resolution along with the efficiencies. ``Director2D.escapes``
    selects the saddle escape strategy, as for the step functions."""

    options = _grid(director_2d)
    pitch = float(pitch_um)
    if not (math.isfinite(pitch) and pitch > 0):
        raise ValueError("pitch_um must be positive")
    gap = _gap(options, pitch, fill_factor)
    target = None if target_phase_rad is None else _target_phase(
        target_phase_rad, "target_phase_rad holds one finite phase per pixel of the period")
    if target_order is not None:
        target_order = _integer(target_order, "target_order")
    if max_order is not None:
        max_order = _integer(max_order, "max_order")
        if max_order < 0:
            raise ValueError("max_order is an integer >= 0")
    if levels is None:
        if target is None:
            raise ValueError("give the period's levels, or a target_phase_rad to choose them from")
        chosen = levels_for_phase(cell, drive, wavelength_nm, target, n_z=options.n_z, method=method)
    else:
        chosen = _levels(levels, drive,
                         f"levels holds one integer level in [0, {drive.levels}) per pixel of the period")
        if target is not None and target.size != chosen.size:
            raise ValueError("target_phase_rad and levels give one value per pixel each")
    volts = np.array([drive.voltage(int(g)) for g in chosen], dtype=float)
    row = solve_director_row(cell, volts, pitch_um=pitch, electrode_gap_um=gap, nodes_per_pixel=options.nodes_per_pixel,
                             n_z=options.n_z, tol=options.tol, k22_pn=options.k22_pn, escapes=options.escapes)
    response = row_response(row, wavelength_nm, method=method)
    field = _modulated(response)
    _resolved(row, wavelength_nm, field)
    k = options.nodes_per_pixel
    local = _local(cell, volts, wavelength_nm, options.n_z, options.tol, method)
    local_field = np.repeat(np.array([local[float(v)] for v in volts]), k)
    spectrum, local_spectrum = _spectrum(field), _spectrum(local_field)
    n = field.size

    target_spectrum = None
    overlap = local_overlap = math.nan
    if target is not None:
        t = np.repeat(np.exp(1j * target), k)
        target_spectrum = _spectrum(t)
        overlap = float(abs(np.mean(np.conj(t) * field)) ** 2 / np.mean(np.abs(field) ** 2))
        local_overlap = float(abs(np.mean(np.conj(t) * local_field)) ** 2 / np.mean(np.abs(local_field) ** 2))
    if target_order is None:
        if target_spectrum is None:
            target_order = 1
        else:
            candidates = _orders(n, n // 2)
            strength = target_spectrum[candidates % n]
            best = np.max(strength)
            ties = candidates[strength >= best * (1 - 1e-9)]
            target_order = int(sorted(ties.tolist(), key=lambda m: (abs(m), -m))[0])

    listed = _orders(n, (chosen.size + 1) if max_order is None else max_order)
    others = [m for m in _orders(n, n // 2).tolist() if (m - target_order) % n != 0]
    others.sort(key=lambda m: (-spectrum[m % n], abs(m), -m))
    named = tuple((int(m), float(spectrum[m % n]), float(local_spectrum[m % n]))
                  for m in others[:max(int(parasitic), 0)])
    return PatternEfficiency(
        levels=chosen, voltages_v=volts, target_phase_rad=target, target_order=target_order, orders=listed,
        solved=spectrum[listed % n], local_1d=local_spectrum[listed % n],
        target=None if target_spectrum is None else target_spectrum[listed % n], parasitic=named,
        reflectance=float(np.mean(np.abs(field) ** 2)), local_reflectance=float(np.mean(np.abs(local_field) ** 2)),
        target_overlap=overlap, local_target_overlap=local_overlap, pitch_um=pitch, electrode_gap_um=gap,
        wavelength_nm=float(wavelength_nm), row=row, response=response, spectrum=spectrum,
        local_spectrum=local_spectrum,
    )


__all__ = [
    "AMPLITUDE_FLOOR",
    "GAUSSIAN_10_90",
    "EdgeTransition",
    "PatternEfficiency",
    "StepCrosstalk",
    "default_run_pixels",
    "levels_for_phase",
    "pattern_efficiency",
    "step_crosstalk",
    "voltage_step_crosstalk",
]
