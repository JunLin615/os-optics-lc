"""How well the os-optics ``MODULATOR`` model represents a computed cell: the phase-only fidelity report.

The engine's ``LCOS_PHASE`` model is an ideal thin element: in the frame of the modulated axis ``a`` and the orthogonal
axis ``b`` a pixel at level ``g`` reflects with the matrix

    M_g = sqrt(R_m) * diag(A_g exp(i phi_g), 1)

where ``R_m`` is the model's ``reflectance``, and ``A_g`` / ``phi_g`` are the table entries that
:func:`os_optics_lc.engine.to_phase_response` writes with ``reference="ORTHOGONAL"``: ``A_g = |R_aa| / sqrt(R_m)``
(clipped to 1, as the adapter does) and ``phi_g`` the retardance. The library computes the full reflection matrix
``R_g`` of the declared cell. With the common factor ``exp(i orthogonal_phase_rad)`` removed, which the engine never
sees, ``T_g = R_g exp(-i orthogonal_phase_rad)`` (in the ``a`` / ``b`` frame) and the engine's error is

    E_g = T_g - M_g:  E_aa = 0 (up to the clip),  E_bb = |R_bb| - sqrt(R_m),  E_ab = T_ab,  E_ba = T_ba.

So the engine is exact for an untwisted cell at normal incidence with the Jones method (``R_g`` is diagonal and
``|R_bb| = sqrt(R_m)``), and the report says by how much it is not when the cell is computed at oblique incidence or
with interface reflections (``method="berreman"``). All field quantities are relative to an ideal mirror scaled by
``sqrt(R_m)`` and use the tangential Jones vectors of the table (at oblique incidence, the tangential projection; see
the README *Conventions*). At oblique incidence the norms, the error ratios and the conversion are taken in the
plane-wave power metric, which weighs the p tangential component by ``1 / cos^2`` of the angle of incidence, as
``power_ratio`` does; at normal incidence that metric is the plain one. The engine's own model splits the transverse,
not the tangential, field along the modulated axis, so at oblique incidence its comparison here holds to second
order in the angle.

Per level (arrays indexed like ``table.levels``). The formulas are those at normal incidence; at oblique incidence
``matrix_error``, ``field_error`` and the two conversions are taken in the power metric ``W`` (above; the plane-wave
flux of a tangential field ``v`` is ``v^H W v``): the norms are ``|v|_W = sqrt(v^H W v)``, ``matrix_error`` is the
largest ``|E_g v|_W / |v|_W`` over every incident ``v`` (the square root of the largest generalized eigenvalue of
``(E_g^H W E_g, W)``, over ``sqrt(R_m)``), and "orthogonal to ``J``" means ``W``-orthogonal. ``cross_ab``, ``cross_ba``,
``orthogonal_amplitude_error`` and ``amplitude_ripple`` stay plain magnitudes of the tangential matrix elements at every
incidence.

* ``matrix_error``: ``||E_g||_2 / sqrt(R_m)``, the largest relative field error over every incident polarization.
* ``field_error``: ``|E_g J| / |T_g J|`` for the declared incident Jones vector ``J`` (default: the table's).
* ``cross_ab`` / ``cross_ba``: ``|R_ab| / sqrt(R_m)`` and ``|R_ba| / sqrt(R_m)`` (coupling the engine drops).
* ``orthogonal_amplitude_error``: ``|R_bb| / sqrt(R_m) - 1`` (the engine reflects ``b`` with amplitude 1).
* ``amplitude_ripple``: ``1 - A_g / max(A)``, the amplitude modulation the engine's table carries (not an engine
  error).
* ``conversion`` / ``engine_conversion``: the share of reflected power in the polarization orthogonal to ``J``, from
  ``T_g`` and from ``M_g``. A retarder converts polarization physically (a VA cell at 45 deg), and the engine
  represents that; the difference of the two is the conversion the engine gets wrong.

By default ``M_g`` is built from ``table`` itself: the error of the phase-only form at the table's own incidence.
``engine_table`` builds it from another table, such as the normal-incidence one the engine is usually given, or one of
the cell at another temperature (:func:`~os_optics_lc.at_temperature`, its gap expansion included).

The report is a standalone function so :class:`~os_optics_lc.device.LookupTable` stays one-directional. It needs no
os-optics; ``tests/test_fidelity.py`` checks ``M_g`` against the tables the engine contract accepts.

The full reflection matrix in the engine's frame (:func:`engine_reflection_matrix`, issue #27). An os-optics engine
whose ``TabulatedPhaseResponseV1`` states each level's whole reflection matrix (``orthogonal_amplitude``,
``orthogonal_phase_rad``, ``coupling_ab_*``, ``coupling_ba_*``: os-optics 0.19 and later) takes it in
its own frame: across the incident direction ``d``, ``a_t`` is the unit field direction nearest the modulated axis
(``a - (a . d) d``, normalized) and ``b_t = d x a_t``; the reflected components are along the directions an ideal metal
mirror reflects ``a_t`` and ``b_t`` into, relative to that mirror scaled by ``sqrt(R_m)``. With ``Q`` the 2x2 matrix
whose columns are the tangential ``(x, y)`` components of ``a_t`` and ``b_t``, the library's tangential matrix
``R_g`` (normalized to the ideal mirror) gives exactly

    N_g = Q^-1 R_g Q / sqrt(R_m)  =  [[N_aa, N_ab], [N_ba, N_bb]],

with no common phase removed (``arg N_bb`` is the orthogonal axis's phase relative to the ideal mirror). At normal
incidence ``a_t = a`` and ``b_t = -b`` (``d`` is ``-Z``, so ``d x a`` is ``a`` turned -90 deg, the opposite of the
library's ``b``): the diagonal is ``R_aa`` / ``R_bb`` over ``sqrt(R_m)`` and the coupling elements are ``-R_ab`` /
``-R_ba`` over ``sqrt(R_m)``. In this frame the components are orthonormal transverse fields, so the plane-wave power is
the plain norm and ``sqrt(R_m) N_g`` of a passive cell has singular values at most 1 (exactly 1 for a lossless stack on a
perfect mirror, also at oblique incidence off the planes of the two axes, where the tangential ``R_g`` is not unitary).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ._version import __version__
from .cell import Cell, Layer, Mirror
from .device import LookupTable


@dataclass(frozen=True)
class PhaseOnlyFidelity:
    """Per-level fidelity of the engine's phase-only model of a :class:`LookupTable` (see the module docstring)."""

    wavelength_nm: float
    levels: np.ndarray
    voltages_v: np.ndarray
    incident_jones: np.ndarray
    polar_deg: float
    azimuth_deg: float
    method: str
    matrix_error: np.ndarray
    field_error: np.ndarray
    cross_ab: np.ndarray
    cross_ba: np.ndarray
    orthogonal_amplitude_error: np.ndarray
    amplitude_ripple: np.ndarray
    conversion: np.ndarray
    engine_conversion: np.ndarray
    engine_matrix: np.ndarray
    inputs: dict = field(default_factory=dict)

    @property
    def max_matrix_error(self) -> float:
        return float(np.max(self.matrix_error))

    @property
    def max_field_error(self) -> float:
        """The figure of merit: the largest relative field error over the drive range for the declared incidence."""

        return float(np.max(self.field_error))

    @property
    def max_conversion_error(self) -> float:
        return float(np.max(np.abs(self.conversion - self.engine_conversion)))

    def to_dict(self) -> dict:
        """A JSON-serialisable record: provenance (``data_kind INDEPENDENTLY_COMPUTED``, method, resolved inputs),
        the per-level arrays and the summary maxima."""

        def floats(values: np.ndarray) -> list[float]:
            return [float(v) for v in np.asarray(values, dtype=float)]

        return {
            "kind": "PHASE_ONLY_FIDELITY",
            "data_kind": "INDEPENDENTLY_COMPUTED",
            "source": f"os-optics-lc {__version__} {self.method}",
            "engine_model": "MODULATOR LCOS_PHASE: sqrt(reflectance) diag(amplitude exp(i phase), 1), "
            "phase reference ORTHOGONAL",
            "wavelength_nm": float(self.wavelength_nm),
            "incident": {
                "jones": [[float(v.real), float(v.imag)] for v in self.incident_jones],
                "polar_deg": float(self.polar_deg),
                "azimuth_deg": float(self.azimuth_deg),
            },
            "inputs": dict(self.inputs),
            "levels": [int(v) for v in self.levels],
            "voltages_v": floats(self.voltages_v),
            "matrix_error": floats(self.matrix_error),
            "field_error": floats(self.field_error),
            "cross_ab": floats(self.cross_ab),
            "cross_ba": floats(self.cross_ba),
            "orthogonal_amplitude_error": floats(self.orthogonal_amplitude_error),
            "amplitude_ripple": floats(self.amplitude_ripple),
            "conversion": floats(self.conversion),
            "engine_conversion": floats(self.engine_conversion),
            "summary": {
                "max_matrix_error": self.max_matrix_error,
                "max_field_error": self.max_field_error,
                "max_conversion_error": self.max_conversion_error,
            },
        }


def _axes(cell: Cell) -> np.ndarray:
    a = math.radians(cell.alignment_azimuth_deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def engine_frame(alignment_azimuth_deg: float, polar_deg: float = 0.0, azimuth_deg: float = 0.0) -> np.ndarray:
    """``Q``: the columns are the tangential ``(x, y)`` components of the engine's ``a_t`` and ``b_t = d x a_t`` (module
    docstring) for light arriving at ``polar_deg`` in the plane at ``azimuth_deg`` (:class:`~os_optics_lc.Incident`'s
    direction ``(sin p cos az, sin p sin az, -cos p)``), the modulated axis at ``alignment_azimuth_deg``."""

    p, az, al = (math.radians(float(v)) for v in (polar_deg, azimuth_deg, alignment_azimuth_deg))
    d = np.array([math.sin(p) * math.cos(az), math.sin(p) * math.sin(az), -math.cos(p)])
    axis = np.array([math.cos(al), math.sin(al), 0.0])
    a_t = axis - float(axis @ d) * d
    norm = float(np.linalg.norm(a_t))
    if norm < 1e-12:
        raise ValueError("the incident direction runs along the modulated axis: the engine's a_t is undefined")
    a_t = a_t / norm
    b_t = np.cross(d, a_t)
    return np.array([[a_t[0], b_t[0]], [a_t[1], b_t[1]]])


def engine_reflection_matrix(table: LookupTable, cell: Cell | None = None) -> np.ndarray:
    """Per level (indexed like ``table.levels``), the whole reflection matrix ``N_g = [[N_aa, N_ab], [N_ba, N_bb]]`` of
    ``table`` in the engine's ``(a_t, b_t)`` frame, relative to an ideal mirror scaled by ``sqrt(mirror_reflectance)``
    (module docstring): shape ``(levels, 2, 2)``, complex. ``cell`` defaults to the table's own
    (``table.sampling["cell"]``). It needs no os-optics; :func:`os_optics_lc.engine.to_phase_response` with
    ``coupling="include"`` writes it into an engine table that can carry it."""

    own = table.sampling.get("cell")
    if cell is None:
        if own is None:
            raise ValueError("the table records no cell: pass cell")
        cell = own
    elif own is not None and own != cell:
        raise ValueError("the table belongs to another cell (lookup_table records its cell in sampling['cell'])")
    q = engine_frame(cell.alignment_azimuth_deg, table.incident.polar_deg, table.incident.azimuth_deg)
    return np.linalg.solve(q, table.jones @ q) / math.sqrt(cell.mirror_reflectance)


#: The per-level arrays of a :class:`~os_optics_lc.LookupTable` that :func:`_same_table` compares.
_TABLE_ARRAYS = ("levels", "voltages_v", "jones", "phase_rad", "orthogonal_phase_rad", "retardance_rad", "amplitude",
                 "orthogonal_amplitude", "cross_amplitude", "power_ratio")


def _same_table(other: LookupTable, table: LookupTable) -> bool:
    """Whether ``other`` is ``table`` or an equal copy of it: the same wavelength and incidence, and every per-level
    array equal bit for bit (its whole reflection matrices included), so it is a table of the same cell however its
    ``sampling`` reads."""

    return other is table or (
        other.wavelength_nm == table.wavelength_nm and other.incident == table.incident
        and all(np.array_equal(getattr(other, name), getattr(table, name)) for name in _TABLE_ARRAYS))


def _number(value: float) -> str:
    """``value`` at round-trip precision (the shortest text that reads back as it), so two values the checks below
    find unequal never print alike; a whole number without ``.0``."""

    return repr(float(value)).removesuffix(".0")


def _mirror_text(mirror: Mirror | None) -> str:
    return "the scalar mirror" if mirror is None else f"mirror {mirror.name!r}"


def _substrate_text(mirror: Mirror) -> str:
    if mirror.substrate_index is None:
        return "a perfect conductor"
    return f"{_number(mirror.substrate_index)} + {_number(mirror.substrate_extinction)}i"


def _layer_text(layer: Layer) -> str:
    return f"{_number(layer.index)} + {_number(layer.extinction)}i, {_number(layer.thickness_um)} um"


def _mirror_difference(given: Mirror | None, own: Mirror | None) -> str:
    """What differs between ``given`` (the engine table's mirror) and ``own`` (the cell's), which reflect differently:
    the kind of mirror, the number of layers, the first layer that differs or the substrate, with the values (the names
    are labels and may be equal)."""

    if given is None or own is None:
        return f"{_mirror_text(given)}, not {_mirror_text(own)}"
    names = (f"{_mirror_text(given)}, not {_mirror_text(own)}: " if given.name != own.name else "")
    if len(given.layers) != len(own.layers):
        return f"{names}{len(given.layers)} layer(s), not {len(own.layers)}"
    for i, (a, b) in enumerate(zip(given.layers, own.layers)):
        if (a.index, a.extinction, a.thickness_um) != (b.index, b.extinction, b.thickness_um):
            return f"{names}layer {i + 1} from the liquid crystal is {_layer_text(a)}, not {_layer_text(b)}"
    return f"{names}substrate {_substrate_text(given)}, not {_substrate_text(own)}"


def phase_only_fidelity(
    cell: Cell,
    table: LookupTable,
    *,
    incident_jones: Sequence[complex] | None = None,
    engine_table: LookupTable | None = None,
) -> PhaseOnlyFidelity:
    """The fidelity of the engine's phase-only model for ``table``, a :func:`~os_optics_lc.lookup_table` of ``cell``
    (any method and incidence). ``incident_jones`` is the incident tangential Jones vector ``(E_x, E_y)`` of
    ``field_error`` and ``conversion`` (default: the table's incident).

    ``engine_table`` is the table the engine is given, when it is not ``table`` itself: ``M_g`` is then built from its
    amplitude and retardance. With the normal-incidence table (the default of
    :func:`~os_optics_lc.engine.to_phase_response`) and ``table`` computed at the setup's angle, the report states the
    error of using the normal-incidence table there; without it, the error of the phase-only table computed at that
    angle (``polar_deg`` of :func:`~os_optics_lc.engine.to_phase_response`). For light along the modulated axis the
    second is the smaller ``field_error``; off the planes of the two axes, where the phase-only form is already far off,
    either can be.

    ``engine_table`` must hold the same levels at the same wavelength, of a cell with the same alignment azimuth and
    mirror reflectance: those set the engine model's axes and its normalization, so it must record its cell in
    ``sampling["cell"]`` (as :func:`~os_optics_lc.lookup_table` does), and an ``engine_table`` that records none is
    refused, unless it is an equal copy of ``table`` (the same wavelength, incidence and per-level arrays, bit for bit),
    which is ``table`` itself to this report. Its cell may differ otherwise, in material and in gap: ``M_g`` takes only
    the table's amplitude and retardance. So an ``engine_table`` of the cell at another temperature
    (:func:`~os_optics_lc.at_temperature`, also with a nonzero ``gap_expansion_dt``) gives the error of the table the
    engine holds when the device runs at the temperature of ``cell``. ``table`` itself must be of ``cell``: a table that
    records no cell is checked by its gap."""

    own = table.sampling.get("cell")
    if own is not None and own != cell:
        raise ValueError("the table belongs to another cell (lookup_table records its cell in sampling['cell'])")
    if table.directors and abs(table.directors[0].gap_um - cell.gap_um) > 1e-12 * cell.gap_um:
        raise ValueError("the table belongs to a cell of another gap")
    given = None if engine_table is None else engine_table.sampling.get("cell")
    if engine_table is not None and given is None and not _same_table(engine_table, table):
        raise ValueError("engine_table records no cell (sampling['cell'], which lookup_table records): its "
                         "alignment azimuth and mirror reflectance, which set the engine model's axes and "
                         "normalization, cannot be checked")
    if given is not None:
        differ = []
        if given.alignment_azimuth_deg != cell.alignment_azimuth_deg:
            differ.append(f"alignment azimuth ({_number(given.alignment_azimuth_deg)} deg, not "
                          f"{_number(cell.alignment_azimuth_deg)})")
        if given.mirror_reflectance != cell.mirror_reflectance:
            differ.append(f"mirror reflectance ({_number(given.mirror_reflectance)}, not "
                          f"{_number(cell.mirror_reflectance)})")
        # a declared mirror by what it reflects: its name and its layers' names are labels
        mine, theirs = (None if m is None else m._physical() for m in (cell.mirror, given.mirror))
        if mine != theirs:
            differ.append(f"mirror stack ({_mirror_difference(given.mirror, cell.mirror)})")
        if differ:
            raise ValueError("engine_table belongs to a cell of another " + " and ".join(differ) + ": the engine "
                             "model's axes and normalization would differ")
    if engine_table is None or given is None:
        engine_table = table  # an equal copy that records no cell is table itself to this report, its labels included
    elif not (np.array_equal(engine_table.levels, table.levels)
              and abs(engine_table.wavelength_nm - table.wavelength_nm) <= 1e-12 * table.wavelength_nm):
        raise ValueError("engine_table holds other levels or another wavelength than table")
    jones = np.array(table.incident.jones if incident_jones is None else tuple(incident_jones), dtype=complex)
    if jones.shape != (2,) or not np.all(np.isfinite(jones)) or not np.any(jones):
        raise ValueError("incident_jones is two finite complex numbers, not both zero")
    jones = jones / np.linalg.norm(jones)
    s = math.sqrt(cell.mirror_reflectance)
    axes = _axes(cell)
    j_ab = axes.T @ jones  # the incident in the a / b frame
    j_perp = np.array([-np.conj(j_ab[1]), np.conj(j_ab[0])])  # orthogonal polarization (unit, a / b frame)

    t = np.einsum("ij,njk,kl->nil", axes.T, table.jones, axes) * np.exp(-1j * table.orthogonal_phase_rad)[:, None, None]
    amplitude = np.clip(engine_table.amplitude / s, 0.0, 1.0)
    m = np.zeros_like(t)
    m[:, 0, 0] = s * amplitude * np.exp(1j * engine_table.retardance_rad)
    m[:, 1, 1] = s
    e = t - m
    t_w, m_w, e_w, j_w, j_perp_w = t, m, e, j_ab, j_perp
    if table.incident.polar_deg != 0:
        # Power at oblique incidence weighs the p tangential component by 1 / cos^2 (as reflect's power_ratio does):
        # in u = G E, G = W^(1/2), the plane-wave flux is |u|^2, so the norms and the orthogonal polarization are taken
        # there. At normal incidence G is the identity and the computation is the one above.
        psi = math.radians(table.incident.azimuth_deg)
        rot = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])
        g = axes.T @ rot @ np.diag([1 / math.cos(math.radians(table.incident.polar_deg)), 1.0]) @ rot.T @ axes
        g_inv = np.linalg.inv(g)
        t_w, m_w, e_w = (g @ x @ g_inv for x in (t, m, e))
        j_w = g @ j_ab
        j_w = j_w / np.linalg.norm(j_w)
        j_perp_w = np.array([-np.conj(j_w[1]), np.conj(j_w[0])])

    def conversion(matrices: np.ndarray) -> np.ndarray:
        out = matrices @ j_w
        total = np.sum(np.abs(out) ** 2, axis=1)
        return np.abs(out @ np.conj(j_perp_w)) ** 2 / np.where(total > 0, total, 1.0)

    true_out = np.linalg.norm(t_w @ j_w, axis=1)
    peak = float(np.max(amplitude)) if amplitude.size else 1.0
    return PhaseOnlyFidelity(
        wavelength_nm=table.wavelength_nm,
        levels=table.levels.copy(),
        voltages_v=table.voltages_v.copy(),
        incident_jones=jones,
        polar_deg=table.incident.polar_deg,
        azimuth_deg=table.incident.azimuth_deg,
        method=str(table.sampling.get("method", "")),
        matrix_error=np.linalg.norm(e_w, ord=2, axis=(1, 2)) / s,
        field_error=np.linalg.norm(e_w @ j_w, axis=1) / np.where(true_out > 0, true_out, 1.0),
        cross_ab=np.abs(t[:, 0, 1]) / s,
        cross_ba=np.abs(t[:, 1, 0]) / s,
        orthogonal_amplitude_error=table.orthogonal_amplitude / s - 1.0,
        amplitude_ripple=1.0 - amplitude / (peak if peak > 0 else 1.0),
        conversion=conversion(t_w),
        engine_conversion=conversion(m_w),
        engine_matrix=m,
        inputs={
            "material": cell.material.name,
            "mode": cell.mode,
            "gap_um": cell.gap_um,
            "pretilt_deg": cell.pretilt_deg,
            "alignment_azimuth_deg": cell.alignment_azimuth_deg,
            "mirror_reflectance": cell.mirror_reflectance,
            "cover_layers": len(cell.cover_layers),
            "mirror": None if cell.mirror is None else cell.mirror.name,
            "incident_index": cell.incident_index_at(table.wavelength_nm),
            "n_z": table.directors[0].n_z if table.directors else None,
            "engine_table": {
                "method": str(engine_table.sampling.get("method", "")),
                "polar_deg": engine_table.incident.polar_deg,
                "azimuth_deg": engine_table.incident.azimuth_deg,
            },
        },
    )
