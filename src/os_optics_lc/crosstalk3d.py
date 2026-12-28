"""The diffraction efficiency of a doubly periodic tile of pixels against a 2D target (issue #10): the tile analogue of
:func:`~os_optics_lc.pattern_efficiency`. Opt-in; built on :func:`~os_optics_lc.solve_director_tile` and
:func:`~os_optics_lc.tile_response`, whose physics it does not change.

The answer is for **normal incidence**, light polarized along the alignment azimuth ``a`` (the modulated axis), with
the **local-column optics** of :func:`~os_optics_lc.tile_response`: each node column of the solved tile reflects as a
uniform cell at its own (twisted, where the director twists) profile. The tile's columns twist, so each column's
reflection couples the two axes; in the alignment frame ``(a, b)`` the light that leaves along ``a`` is ``R_aa`` and the
light the twist turns into the orthogonal polarization is ``R_ba`` (the *a->b leak*).

Orders. One tile of ``N_r x N_c`` pixels (``[row][column]``, os-optics indexing: column 0 at -X, row 0 at +Y) of pitch
``(p_x, p_y)``, periodic with period ``(P_x, P_y) = (N_c p_x, N_r p_y)``, solved with ``nodes_per_pixel`` node columns
per pixel along each axis. Order ``(m_x, m_y)`` is the Fourier component ``exp(+2 pi i (m_x x / P_x + m_y y / P_y))``:
its efficiency is ``|mean(R exp(-2 pi i (m_x x / P_x + m_y y / P_y)))|^2`` over the ``n_x x n_y`` equally spaced node
columns, as :meth:`TileResponse.order_efficiency <os_optics_lc.TileResponse.order_efficiency>` (exact for the sampled
field's Fourier series; the orders repeat with period ``(n_x, n_y)``). By Parseval the ``n_x n_y`` distinct orders of
``R_aa`` sum to ``mean |R_aa|^2`` and those of ``R_ba`` to ``mean |R_ba|^2`` (the leak), and the two together to the
mean reflected power: the mirror reflectance for a lossless cell.

**Local 1D.** The same sums over the same columns with every column at its own pixel's uniform-cell response (an ideal
step at each pixel boundary, the same ``n_z``; an untwisted uniform cell at normal incidence has no a->b leak), to
compare the effects of fringing, lateral elasticity and twist on that grid. Relative to the continuous pixelated
field the local orders have a sampling factor ``prod over the axes of ((pi m / n) / sin(pi m / n))^2`` (about 1.053
per axis for first order on two pixels with four nodes each).

**Target.** A target phase per pixel (a vortex ``l atan2(y, x)``, a lens, a blazed 2D grating, a checkerboard; or
none, with the levels given) gives the target field ``t = exp(i target)`` held per pixel, its own orders, and the
overlap (fidelity) ``|mean(conj(t) R_aa)|^2 / mean(|R_aa|^2 + |R_ba|^2)``: the share of the reflected power that is in
the target field and along ``a``, 1 for a field equal to the target up to a constant phase with no leak. For a row
(no leak) it is :func:`~os_optics_lc.pattern_efficiency`'s overlap. A grating target (blaze, checkerboard) is read by
its target order and a vortex or lens by its overlap with the pixel-held target. A repeated vortex tile represents
a vortex/antivortex lattice with zero net charge per period.

**Resolution guard**, as the row's: where, between neighbouring node columns along x or y (the wrap-around included),
the liquid crystal's round-trip phase (each column's extraordinary-wave round-trip estimate, continuous in its
director, so whole turns count) changes by more than ``MAX_COLUMN_STEP_RAD`` (``0.9 pi``), or the reflected Jones
vector ``(R_aa, R_ba)`` changes by more than a phase step of ``MAX_COLUMN_STEP_RAD`` would change it at the tile's RMS
field (``2 sin(0.45 pi)`` of it: for a field of constant amplitude with no leak, as a row's, the row's test of the
modulated phase; where the twist turns light into ``b``, ``R_aa`` alone can pass near zero, where its phase is not
defined, and the vector stays of one length for a lossless cell), the sampled field does not resolve the transition,
its orders alias, and the call raises and asks for more ``nodes_per_pixel``. Passing the guard does not establish
convergence. Compare the result and director state on finer grids (``nodes_per_pixel`` and ``n_z``).

What this does not model: everything :mod:`os_optics_lc.director3d` does not (strong anchoring, one smooth field of
two angles, a declared linear gap potential, RMS drive, local-column optics, a tile is one period of a periodic
pattern: ``Director3D(boundary="edge")`` does not apply). Oblique incidence is not supported. The efficiencies are those
of the reflected field at the reference plane: no aperture, no engine propagation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .cell import Cell, DriveMap
from .crosstalk import MAX_COLUMN_STEP_RAD, _orders, levels_for_phase
from .director import solve_director
from .director3d import (
    Director3D,
    TileDirector,
    TileResponse,
    _pair,
    solve_director_tile,
    tile_response,
)
from .optics import Incident, Method, _jones, _reflect, _rotation

Order = tuple[int, int]


@dataclass(frozen=True)
class TileEfficiency:
    """The 2D diffraction orders of one doubly periodic tile (module docstring). ``levels`` / ``voltages_v``: the
    tile's pixels ``[row][column]``; ``target_phase_rad``: the target per pixel (``None`` where levels were given);
    ``target_order`` ``(m_x, m_y)``; ``orders`` ``(k, 2)``: the listed orders, with ``solved``, ``local_1d`` and
    ``target`` (the target field's own; ``None`` without a target) the efficiencies of ``R_aa`` there; ``parasitic``:
    the strongest other orders of the solved ``R_aa``, ``((m_x, m_y), solved, local_1d)``, strongest first;
    ``leak`` / ``local_leak``: the a->b power ``mean |R_ba|^2`` (all its orders); ``leak_orders``: its strongest orders,
    ``((m_x, m_y), solved, local_1d)``; ``reflectance`` / ``local_reflectance``: ``mean(|R_aa|^2 + |R_ba|^2)``, which
    the distinct orders of both outputs sum to; ``target_overlap`` / ``local_target_overlap``: the overlap with the
    target field (``nan`` without a target); ``tile`` / ``response``: the solved tile and its columns; ``spectrum`` /
    ``local_spectrum`` (``R_aa``) and ``leak_spectrum`` / ``local_leak_spectrum`` (``R_ba``): the efficiencies of all
    ``n_x x n_y`` distinct orders, order ``(m_x, m_y)`` at ``[m_x mod n_x, m_y mod n_y]``."""

    levels: np.ndarray
    voltages_v: np.ndarray
    target_phase_rad: np.ndarray | None
    target_order: Order
    orders: np.ndarray
    solved: np.ndarray
    local_1d: np.ndarray
    target: np.ndarray | None
    parasitic: tuple[tuple[Order, float, float], ...]
    leak: float
    local_leak: float
    leak_orders: tuple[tuple[Order, float, float], ...]
    reflectance: float
    local_reflectance: float
    target_overlap: float
    local_target_overlap: float
    pitch_um: tuple[float, float]
    electrode_gap_um: tuple[float, float]
    wavelength_nm: float
    tile: TileDirector
    response: TileResponse
    spectrum: np.ndarray
    local_spectrum: np.ndarray
    leak_spectrum: np.ndarray
    local_leak_spectrum: np.ndarray

    @property
    def tile_pixels(self) -> tuple[int, int]:
        """``(columns, rows)`` of the tile."""

        return int(self.levels.shape[1]), int(self.levels.shape[0])

    def _pick(self, spectrum: np.ndarray, order_x: int, order_y: int) -> float:
        n_x, n_y = spectrum.shape
        return float(spectrum[int(order_x) % n_x, int(order_y) % n_y])

    def efficiency(self, order_x: int, order_y: int, output: Literal["a", "b"] = "a") -> float:
        """The solved field's efficiency into ``(order_x, order_y)`` (any integers; the orders repeat with period
        ``(n_x, n_y)``), analysed along ``output``: ``"a"`` (``R_aa``, default) or ``"b"`` (``R_ba``, the leak)."""

        return self._pick(_output(self.spectrum, self.leak_spectrum, output), order_x, order_y)

    def local_efficiency(self, order_x: int, order_y: int, output: Literal["a", "b"] = "a") -> float:
        """The local 1D (ideal step) efficiency into ``(order_x, order_y)``."""

        return self._pick(_output(self.local_spectrum, self.local_leak_spectrum, output), order_x, order_y)

    @property
    def target_efficiency(self) -> float:
        return self.efficiency(*self.target_order)

    @property
    def local_target_efficiency(self) -> float:
        return self.local_efficiency(*self.target_order)

    @property
    def total(self) -> float:
        """The sum over the distinct orders of the solved ``R_aa`` (``mean |R_aa|^2``, Parseval)."""

        return float(np.sum(self.spectrum))

    @property
    def local_total(self) -> float:
        return float(np.sum(self.local_spectrum))


def _output(a: np.ndarray, b: np.ndarray, output: str) -> np.ndarray:
    if output not in ("a", "b"):
        raise ValueError("output is 'a' (the a->a element) or 'b' (a->b)")
    return a if output == "a" else b


def _spectrum(field: np.ndarray) -> np.ndarray:
    """``|mean(R exp(-2 pi i (m_x i / n_x + m_y j / n_y)))|^2`` for every distinct ``(m_x, m_y)`` (module docstring)."""

    return np.abs(np.fft.fft2(field) / field.size) ** 2


def _grid_orders(n_x: int, n_y: int, limit: tuple[int, int]) -> np.ndarray:
    mx, my = np.meshgrid(_orders(n_x, limit[0]), _orders(n_y, limit[1]), indexing="ij")
    return np.stack([mx.ravel(), my.ravel()], axis=1)


def _order_key(order: np.ndarray) -> tuple[int, int, int]:
    """Ties between equally strong orders: the smallest ``m_x^2 + m_y^2``, then the larger ``m_x``, then ``m_y``."""

    mx, my = int(order[0]), int(order[1])
    return mx * mx + my * my, -mx, -my


def _strongest(spectrum: np.ndarray, others: np.ndarray, count: int, local: np.ndarray) -> tuple:
    n_x, n_y = spectrum.shape
    ranked = sorted(others, key=lambda m: (-spectrum[m[0] % n_x, m[1] % n_y], *_order_key(m)))
    return tuple(((int(m[0]), int(m[1])), float(spectrum[m[0] % n_x, m[1] % n_y]),
                  float(local[m[0] % n_x, m[1] % n_y])) for m in ranked[:max(int(count), 0)])


def _local_axes(cell: Cell, voltages: np.ndarray, wavelength_nm: float, n_z: int, tol: float,
                method: Method) -> dict[float, np.ndarray]:
    """Each distinct voltage's uniform-cell reflection matrix in the alignment frame ``[[R_aa, R_ab], [R_ba, R_bb]]``
    on the tile's ``n_z`` (the local 1D response)."""

    a = math.radians(cell.alignment_azimuth_deg)
    incident = Incident((math.cos(a), math.sin(a)))
    axis = _rotation(a)
    out: dict[float, np.ndarray] = {}
    previous = None
    for v in sorted({float(x) for x in np.ravel(voltages)}):
        previous = solve_director(cell, v, n_z=n_z, tol=min(tol, 1e-10), initial=previous)
        matrix = _reflect(cell, wavelength_nm, director=previous, incident=incident, method=method)[0].jones_matrix
        out[v] = axis.T @ np.asarray(matrix, dtype=complex) @ axis
    return out


def _tile_resolved(tile: TileDirector, wavelength_nm: float, vectors: np.ndarray) -> None:
    """The resolution guard (module docstring): refuses a tile whose node columns are too coarse for its transitions.
    ``vectors``: each column's reflected Jones vector ``(R_aa, R_ba)`` in the alignment frame, ``(n_x, n_y, 2)``."""

    a = math.radians(tile.cell.alignment_azimuth_deg)
    incident = Incident((math.cos(a), math.sin(a)))
    n_x, n_y = vectors.shape[:2]
    round_trip = np.array([[_jones(tile.cell, tile.column(i, j), wavelength_nm, incident)[1] for j in range(n_y)]
                           for i in range(n_x)])
    if not (np.all(np.isfinite(vectors)) and np.all(np.isfinite(round_trip))):
        raise ValueError("the tile's reflected field is not finite at every node column")
    scale = math.sqrt(float(np.mean(np.sum(np.abs(vectors) ** 2, axis=-1))))
    limit = 2 * math.sin(0.5 * MAX_COLUMN_STEP_RAD)
    for axis in (0, 1):
        turned = float(np.max(np.abs(np.roll(round_trip, -1, axis=axis) - round_trip)))
        if turned > MAX_COLUMN_STEP_RAD:
            raise ValueError(f"the liquid crystal's round-trip phase changes by {turned:.2f} rad between neighbouring "
                             f"node columns along {'xy'[axis]}: the columns are too coarse for the tile's transitions "
                             "and its orders alias; raise nodes_per_pixel")
        moved = float(np.max(np.linalg.norm(np.roll(vectors, -1, axis=axis) - vectors, axis=-1)))
        if scale > 0 and moved > limit * scale:
            change = 2 * math.asin(min(moved / (2 * scale), 1.0))
            raise ValueError(f"the reflected field changes between neighbouring node columns along {'xy'[axis]} as "
                             f"much as a phase step of {change:.2f} rad would: the columns are too coarse for the "
                             "tile's transitions and its orders alias; raise nodes_per_pixel")


def _per_node(per_pixel: np.ndarray, nodes: int) -> np.ndarray:
    """A ``[row][column]`` per-pixel array on the tile's node columns ``[ix, iy]`` (x and y increasing)."""

    xy = np.asarray(per_pixel)[::-1].T
    return np.repeat(np.repeat(xy, nodes, axis=0), nodes, axis=1)


def _limit(value, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default
    pair = (value, value) if np.isscalar(value) else tuple(value)
    if len(pair) != 2 or any(int(v) != v or v < 0 for v in pair):
        raise ValueError("max_order is an integer >= 0 or an (x, y) pair of them")
    return int(pair[0]), int(pair[1])


def tile_efficiency(
    cell: Cell,
    drive: DriveMap,
    wavelength_nm: float,
    *,
    pitch_um: float | Sequence[float],
    director_3d: Director3D,
    levels=None,
    target_phase_rad=None,
    target_order: Sequence[int] | None = None,
    fill_factor: float = 1.0,
    max_order: int | Sequence[int] | None = None,
    parasitic: int = 4,
    method: Method = "jones",
) -> TileEfficiency:
    """The diffraction efficiency of one doubly periodic tile of pixels into its 2D orders, the overlap with a target
    field and the a->b leak, solved and local 1D (module docstring). Give the tile's gray ``levels`` (``[row][column]``),
    or ``target_phase_rad`` (one value per pixel, the same shape; the levels are then chosen by
    :func:`~os_optics_lc.levels_for_phase` on the tile's ``n_z``), or both (the levels are used and the target gives the
    overlap and its own orders). ``pitch_um``: one value or an ``(x, y)`` pair. ``director_3d``: the solve's options
    (``k22_pn`` required; ``boundary`` must be ``"periodic"``); its ``electrode_gap_um``, or (``None``) ``pitch (1 -
    sqrt(fill_factor))`` along each axis, as :func:`~os_optics_lc.subpixel_field`. ``target_order`` ``(m_x, m_y)``:
    default the target field's strongest order (ties: the smallest ``m_x^2 + m_y^2``, then the larger ``m_x``, then
    ``m_y``), or without a target ``(1, 0)`` (``(0, 1)`` for a one-column tile). ``max_order``: list the orders
    ``-max .. max`` along each axis (one value or an ``(x, y)`` pair; default the tile's pixels plus one along each).
    Each axis lists distinct bins only, using the positive Nyquist order on an even grid.
    ``parasitic``: how many of the strongest other orders, and of the leak's orders, to name. A tile too coarse for its
    transitions raises (module docstring, *Resolution guard*)."""

    if not isinstance(director_3d, Director3D):
        raise ValueError("director_3d is a Director3D (k22_pn required)")  # noqa: TRY004 (the package's convention)
    if director_3d.boundary != "periodic":
        raise ValueError("tile_efficiency takes the tile as one period of a periodic pattern: use "
                         "Director3D(boundary='periodic')")
    pitch = _pair(pitch_um, "pitch_um")
    if not all(math.isfinite(p) and p > 0 for p in pitch):
        raise ValueError("pitch_um must be positive")
    fill = float(fill_factor)
    if not (math.isfinite(fill) and 0 < fill <= 1):
        raise ValueError("fill_factor lies in (0, 1]")
    gaps = director_3d.gaps(pitch, fill)
    target = None if target_phase_rad is None else np.asarray(target_phase_rad, dtype=float)
    if target is not None and (target.ndim != 2 or target.size == 0 or not np.all(np.isfinite(target))):
        raise ValueError("target_phase_rad holds one finite phase per pixel of the tile, [row][column]")
    if levels is None:
        if target is None:
            raise ValueError("give the tile's levels, or a target_phase_rad to choose them from")
        chosen = levels_for_phase(cell, drive, wavelength_nm, target.ravel(), n_z=director_3d.n_z,
                                  method=method).reshape(target.shape)
    else:
        raw = np.asarray(levels)
        if raw.ndim != 2 or raw.size == 0 or not np.all(raw == np.round(raw)):
            raise ValueError(f"levels holds one level in [0, {drive.levels}) per pixel of the tile, [row][column]")
        chosen = raw.astype(int)
        if np.any(chosen < 0) or np.any(chosen >= drive.levels):
            raise ValueError(f"levels holds one level in [0, {drive.levels}) per pixel of the tile, [row][column]")
        if target is not None and target.shape != chosen.shape:
            raise ValueError("target_phase_rad and levels give one value per pixel each, the same shape")
    volts = np.asarray(drive.voltages_v, dtype=float)[chosen]
    tile = solve_director_tile(cell, volts, pitch_um=pitch, k22_pn=director_3d.k22_pn, electrode_gap_um=gaps,
                               nodes_per_pixel=director_3d.nodes_per_pixel, n_z=director_3d.n_z, tol=director_3d.tol,
                               escapes=director_3d.escapes, azimuth=director_3d.azimuth)
    response = tile_response(tile, wavelength_nm, method=method)
    field_a = response.axes_jones[..., 0, 0]
    field_b = response.axes_jones[..., 1, 0]
    _tile_resolved(tile, wavelength_nm, response.axes_jones[..., :, 0])
    k = director_3d.nodes_per_pixel
    local = _local_axes(cell, volts, wavelength_nm, director_3d.n_z, director_3d.tol, method)
    local_xy = np.array([[local[float(v)] for v in row] for row in volts])  # [row][column], 2 x 2
    local_a = _per_node(local_xy[..., 0, 0], k)
    local_b = _per_node(local_xy[..., 1, 0], k)
    spectrum, local_spectrum = _spectrum(field_a), _spectrum(local_a)
    leak_spectrum, local_leak_spectrum = _spectrum(field_b), _spectrum(local_b)
    n_x, n_y = field_a.shape
    power = float(np.mean(np.abs(field_a) ** 2 + np.abs(field_b) ** 2))
    local_power = float(np.mean(np.abs(local_a) ** 2 + np.abs(local_b) ** 2))

    target_spectrum = None
    overlap = local_overlap = math.nan
    if target is not None:
        t = _per_node(np.exp(1j * target), k)
        target_spectrum = _spectrum(t)
        overlap = float(abs(np.mean(np.conj(t) * field_a)) ** 2 / power)
        local_overlap = float(abs(np.mean(np.conj(t) * local_a)) ** 2 / local_power)
    every = _grid_orders(n_x, n_y, (n_x // 2, n_y // 2))
    if target_order is None:
        if target_spectrum is None:
            chosen_order = (1, 0) if chosen.shape[1] > 1 else (0, 1)
        else:
            strength = target_spectrum[every[:, 0] % n_x, every[:, 1] % n_y]
            ties = every[strength >= np.max(strength) * (1 - 1e-9)]
            best = min(ties, key=_order_key)
            chosen_order = (int(best[0]), int(best[1]))
    else:
        pair = tuple(target_order)
        if len(pair) != 2 or any(int(v) != v for v in pair):
            raise ValueError("target_order is an (m_x, m_y) pair of integers")
        chosen_order = (int(pair[0]), int(pair[1]))

    rows, columns = chosen.shape
    listed = _grid_orders(n_x, n_y, _limit(max_order, (columns + 1, rows + 1)))
    others = [m for m in every if (m[0] - chosen_order[0]) % n_x or (m[1] - chosen_order[1]) % n_y]

    def at(spec: np.ndarray, orders: np.ndarray) -> np.ndarray:
        return spec[orders[:, 0] % n_x, orders[:, 1] % n_y]

    return TileEfficiency(
        levels=chosen, voltages_v=volts, target_phase_rad=target, target_order=chosen_order, orders=listed,
        solved=at(spectrum, listed), local_1d=at(local_spectrum, listed),
        target=None if target_spectrum is None else at(target_spectrum, listed),
        parasitic=_strongest(spectrum, others, parasitic, local_spectrum),
        leak=float(np.mean(np.abs(field_b) ** 2)), local_leak=float(np.mean(np.abs(local_b) ** 2)),
        leak_orders=_strongest(leak_spectrum, list(every), parasitic, local_leak_spectrum),
        reflectance=power, local_reflectance=local_power, target_overlap=overlap,
        local_target_overlap=local_overlap, pitch_um=pitch, electrode_gap_um=tuple(float(g) for g in gaps),
        wavelength_nm=float(wavelength_nm), tile=tile, response=response, spectrum=spectrum,
        local_spectrum=local_spectrum, leak_spectrum=leak_spectrum, local_leak_spectrum=local_leak_spectrum,
    )


__all__ = [
    "TileEfficiency",
    "tile_efficiency",
]
