"""Optional adapter to the os-optics ``MODULATOR`` device model (needs os-optics >= 0.15, installed separately).

``os_optics`` is imported lazily, inside the functions that need it; importing this module never needs it. A missing
os-optics, or one without the ``MODULATOR`` contract (os-optics < 0.15), raises ``ImportError`` naming what to install.

* :func:`to_phase_response`: a ``TabulatedPhaseResponseV1`` payload (``kind TABLE``, ``data_kind
  INDEPENDENTLY_COMPUTED``) of a cell + drive map at one wavelength, validated with the engine contract.
* :func:`to_modulator_model`: a complete ``LCOS_PHASE`` ``ModulatorModelV1`` payload carrying those tables.
* :func:`device_plane_field`: the reflected field at the pixel centres of an os-optics modulator model for a pattern
  and an incident field, with the engine's conventions (below), and its reflected / incident power on the pixel array
  (``reflected_power_ratio``, the fill factor applied). It is what the engine's ``MODULATOR_FIELD`` ``DEVICE_PLANE``
  output computes, evaluated here independently of the engine's own modulator code (``tests/test_engine_equivalence.py``
  runs both and compares them).

Engine conventions used (the ``ModulatorModelV1`` docstring): pixel arrays are ``[row][column]``; column ``c`` is
centred at ``x = (c - (Nx - 1) / 2) * pitch_x`` (column 0 at -X) and row ``r`` at ``y = ((Ny - 1) / 2 - r) * pitch_y``
(row 0 at +Y); a pixel multiplies the modulated component of the reflected field by ``amplitude * exp(+i phase)``
(``exp(-i omega t)``), the orthogonal component is reflected unmodulated, both scaled by ``sqrt(reflectance)`` when the
model states one. A response that states each level's reflection matrix (*Polarization coupling* below) maps the
``(a_t, b_t)`` components by that matrix instead.

Phase reference of the tables. The engine reflects the orthogonal axis with phase 0, so the table phase of a level is
the modulated-axis phase *relative to the orthogonal axis* (the round-trip retardance, ``reference="ORTHOGONAL"``,
default): a pattern then reproduces the library's field up to the common factor ``exp(i orthogonal_phase_rad)``
(:func:`os_optics_lc.pattern_field` with ``phase_reference="ORTHOGONAL"`` returns exactly that field).
``reference="LEVEL_0"`` subtracts the first level's value instead (phase 0 at level 0, like a ``LINEAR`` response); it
loses the relative phase of the two axes. Amplitudes are ``|R_aa| / sqrt(mirror_reflectance)``, so the table's
amplitude times the model's ``reflectance`` reproduces the reflected power.

Table resolution. ``phase_rad`` (rad) and ``amplitude`` are written on a fixed decimal grid of
:data:`TABLE_QUANTUM` = ``1e-9`` (round half to even of the exact binary value), not to 15 significant digits. The grid
lies well above the computed values' accuracy: converging the director solve further moves a phase by about ``5e-11``
rad (20 times less), and BLAS kernels, thread counts and numpy/scipy versions move it by at most ``3e-14`` rad (measured
on the Python 3.11 and 3.13 locks and with another OpenBLAS core type). So a regenerated table, its model and its
os-optics response digest are byte-identical across environments, except when a value lies within that noise of a
half-quantum rounding boundary: about ``6e-5`` per entry, then the two texts differ in that entry by one quantum. The
rounding moves the field a pixel applies by at most ``5e-10`` of its amplitude.

Polarization coupling (``coupling``, issue #27). By default (``coupling="omit"``) a table states the modulated axis
only, and every payload, model and hash is unchanged. ``coupling="include"`` also writes the rest of each level's
reflection matrix in the engine's ``(a_t, b_t)`` frame (:func:`os_optics_lc.engine_reflection_matrix`):
``orthogonal_amplitude`` / ``orthogonal_phase_rad`` (``|N_bb|`` and ``arg N_bb``, relative to the ideal mirror,
unwrapped onto the library's branch) and ``coupling_ab_amplitude`` / ``coupling_ab_phase_rad`` (``N_ab``: the ``a``
field from the incident ``b``) and ``coupling_ba_...`` (``N_ba``), on the same ``1e-9`` grid. ``phase_rad`` stays the a-a
phase relative to the b-b element, so it needs ``reference="ORTHOGONAL"``; at normal incidence ``phase_rad`` and
``amplitude`` are exactly the ``"omit"`` table's, and at oblique incidence they are ``N_aa``'s (the engine's transverse
frame; they differ from the tangential ``"omit"`` entries at second order in the angle). A coupling element is written
from its real and imaginary parts rounded to the grid (then modulus and phase, phase 0 for a zero element), so a tiny
element's ill-conditioned phase does not make the text depend on roundoff. The engine requires each level's matrix to be
passive (largest singular value at most 1, ``JONES_PASSIVITY_TOL`` = ``1e-8`` for rounding); a level above 1 by more than
:data:`AMPLITUDE_SLACK` is an overshoot, refused or (``amplitude_overshoot="clip"``) scaled to 1 as a whole matrix and
stated in the ``source``. Only an engine contract that has these fields accepts them: they are on os-optics PR #237,
not on engine ``main``. ``"include"`` checks the installed contract's fields and raises :class:`EngineSupportError`
naming the missing ones otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Literal, Sequence

import numpy as np

from ._version import __version__
from .cell import Cell, DriveMap
from .device import lookup_table
from .director import DEFAULT_N_Z, DEFAULT_TOL
from .optics import Incident, Method
from .thermal import Thermal, at_temperature

TableReference = Literal["ORTHOGONAL", "LEVEL_0"]
AmplitudeOvershoot = Literal["refuse", "clip"]
Coupling = Literal["omit", "include"]
#: The optional ``TabulatedPhaseResponseV1`` fields that state the rest of a level's reflection matrix (os-optics PR
#: #237's contract), in that contract's order.
JONES_RESPONSE_FIELDS = ("orthogonal_amplitude", "orthogonal_phase_rad", "coupling_ab_amplitude", "coupling_ab_phase_rad",
                         "coupling_ba_amplitude", "coupling_ba_phase_rad")
#: Significant digits of the decimal strings of declared scalars (wavelength, pitch, fill factor, ...).
DECIMAL_DIGITS = 15
#: Decimal places of the computed table values (``phase_rad``, ``amplitude``): a grid of ``1e-9``.
TABLE_DECIMAL_PLACES = 9
#: The grid of the computed table values (module docstring, *Table resolution*).
TABLE_QUANTUM = 10.0**-TABLE_DECIMAL_PLACES
#: An amplitude above 1 by more than this is refused (an amplifying table is not a passive device).
AMPLITUDE_SLACK = 1e-9


def _contract():
    """The engine's modulator contract module (``ImportError`` with an install hint when unavailable)."""

    try:
        import os_optics
    except ImportError as exc:
        raise ImportError(
            "os_optics_lc.engine needs os-optics >= 0.15 (the MODULATOR contract): install it into this environment"
        ) from exc
    try:
        from os_optics._vendor.shared_contracts.design_catalog import modulator
    except ImportError as exc:
        version = getattr(os_optics, "__version__", "?")
        raise ImportError(
            f"os-optics {version} has no MODULATOR device contract: os_optics_lc.engine needs os-optics >= 0.15"
        ) from exc
    return modulator


class EngineSupportError(ImportError):
    """The installed os-optics cannot carry what was asked for (``coupling="include"`` on an engine contract whose
    ``TabulatedPhaseResponseV1`` has no reflection-matrix fields)."""


def missing_jones_fields() -> tuple[str, ...]:
    """The reflection-matrix fields (:data:`JONES_RESPONSE_FIELDS`) the installed engine contract's
    ``TabulatedPhaseResponseV1`` lacks: empty when it carries them all (``ImportError`` without os-optics)."""

    fields = _contract().TabulatedPhaseResponseV1.model_fields
    return tuple(name for name in JONES_RESPONSE_FIELDS if name not in fields)


def _require_jones_support() -> None:
    missing = missing_jones_fields()
    if missing:
        try:
            from importlib.metadata import version as _dist_version

            version = _dist_version("os-optics")
        except Exception:  # (the version only words the message)
            version = "?"
        raise EngineSupportError(
            f"coupling='include' needs an os-optics engine whose TabulatedPhaseResponseV1 states the reflection matrix; "
            f"the installed os-optics {version} has no {', '.join(missing)} (os-optics PR #237, not on its main yet): "
            "use coupling='omit' or install an engine with that support"
        )


def decimal_text(value: float, digits: int = DECIMAL_DIGITS) -> str:
    """Canonical decimal string (no exponent, no trailing zeros, no negative zero) of ``value`` rounded to ``digits``
    significant digits: the spelling of an os-optics ``OpticalDecimal``."""

    value = float(value)
    if not math.isfinite(value):
        raise ValueError("a decimal payload value must be finite")
    number = Decimal(format(value, f".{digits - 1}e"))
    if number.is_zero():
        return "0"
    text = format(number.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def quantized_text(value: float, places: int = TABLE_DECIMAL_PLACES) -> str:
    """Canonical decimal string of ``value`` on the grid ``10**-places``: the exact binary value rounded half to even,
    then spelled like :func:`decimal_text`. The spelling of the computed table values (module docstring, *Table
    resolution*)."""

    value = float(value)
    if not math.isfinite(value):
        raise ValueError("a decimal payload value must be finite")
    with localcontext() as context:
        context.prec = 400  # exact: a float64 has at most 1074 fractional binary digits, its integer part < 2**1024
        number = Decimal(value).quantize(Decimal(1).scaleb(-int(places)), rounding=ROUND_HALF_EVEN)
    if number.is_zero():
        return "0"
    text = format(number, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def to_phase_response(
    cell: Cell,
    drive: DriveMap,
    wavelength_nm: float,
    *,
    reference: TableReference = "ORTHOGONAL",
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    validate: bool = True,
    polar_deg: float = 0.0,
    azimuth_deg: float = 0.0,
    amplitude_overshoot: AmplitudeOvershoot = "refuse",
    thermal: Thermal | None = None,
    temperature_c: float | None = None,
    coupling: Coupling = "omit",
) -> dict:
    """``TabulatedPhaseResponseV1`` payload of every level of ``drive`` at ``wavelength_nm``: entry ``g`` is the
    modulated-axis phase of level ``g`` (see the module docstring for ``reference``) and its relative amplitude, both on
    the ``1e-9`` grid (module docstring, *Table resolution*). ``validate`` parses it with the engine contract (needs
    os-optics); the returned dict is the contract's JSON payload.

    Incidence. By default the table is for normal incidence. ``polar_deg`` > 0 computes it for light arriving at that
    polar angle in the plane of incidence at ``azimuth_deg`` (from +X toward +Y, :class:`~os_optics_lc.Incident`),
    which needs ``method="berreman"``; the table's ``source`` then states the incidence. The engine contract holds one
    table per wavelength and applies it at whatever angle the light meets the device, so give the angle of the setup
    (the chief ray's), and check with :func:`os_optics_lc.phase_only_fidelity` what the phase-only model drops there.

    Amplitude overshoot. The engine's amplitudes are at most 1 (of ``sqrt(reflectance)``). Over a lossy mirror the
    interface reflections of a Berreman stack can raise ``|R_aa|`` above ``sqrt(mirror_reflectance)``. For generic
    cells at ``mirror_reflectance`` 0.9 it ranges from about ``1e-4`` (a VA cell) to several ``1e-3`` (an ECB cell),
    and it grows as the mirror loses more (several percent for an ECB cell at 0.5). At oblique
    incidence off the planes of the two axes a lossless mirror can overshoot too, since the tangential reflection
    matrix is not unitary there.
    ``amplitude_overshoot="refuse"`` (default) raises ``ValueError`` then; ``"clip"`` writes those entries as 1, so the
    engine's field of such a level is low by the overshoot, and the table's ``source`` states how many levels were
    clipped and the largest amplitude. A table that needs no clip is the same either way. Amplitudes within ``1e-9``
    above 1 (below the table's grid) are written as 1 under either choice and are not counted.
    :func:`os_optics_lc.phase_only_fidelity` reports the clip in ``matrix_error`` and ``field_error``.

    Temperature. With ``thermal`` (a :class:`~os_optics_lc.Thermal`) and ``temperature_c`` (deg C) the table is for
    the cell at that temperature (:func:`~os_optics_lc.at_temperature`), and its ``source`` states the temperature and
    the model's reference. Give the os-optics Project's environment ``temperature_c`` (20 C when it states none), at
    which the engine evaluates its own materials. Give both or neither.

    Coupling. ``coupling="omit"`` (default) writes the modulated axis only, as before. ``"include"`` also writes each
    level's orthogonal element and the two coupling elements in the engine's ``(a_t, b_t)`` frame (module docstring,
    *Polarization coupling*); it needs ``reference="ORTHOGONAL"`` and an installed engine contract with those fields
    (os-optics PR #237, not on engine ``main``), and raises :class:`EngineSupportError` otherwise, also with
    ``validate=False``. Its overshoot test is the level's largest singular value."""

    if reference not in ("ORTHOGONAL", "LEVEL_0"):
        raise ValueError("reference is 'ORTHOGONAL' or 'LEVEL_0'")
    if amplitude_overshoot not in ("refuse", "clip"):
        raise ValueError("amplitude_overshoot is 'refuse' or 'clip'")
    if coupling not in ("omit", "include"):
        raise ValueError("coupling is 'omit' or 'include'")
    if coupling == "include":
        if reference != "ORTHOGONAL":
            raise ValueError("coupling='include' states phase_rad relative to the b-b element: reference='ORTHOGONAL'")
        _require_jones_support()
    if (thermal is None) != (temperature_c is None):
        raise ValueError("give both thermal and temperature_c, or neither")
    temperature = ""
    if thermal is not None:
        cell = at_temperature(cell, thermal, temperature_c)
        temperature = (f"; temperature {decimal_text(temperature_c)} C "
                       f"(linear thermal model about {decimal_text(thermal.reference_c)} C)")
    incident = _incidence(cell, polar_deg, azimuth_deg)
    table = lookup_table(cell, drive, wavelength_nm, incident=incident, method=method, n_z=n_z, tol=tol)
    if coupling == "include":
        columns, clipped = _jones_columns(cell, table, amplitude_overshoot)
    else:
        columns, clipped = _scalar_columns(cell, table, reference, amplitude_overshoot)
    payload = {
        "kind": "TABLE",
        "wavelength_nm": decimal_text(wavelength_nm),
        "phase_rad": columns.pop("phase_rad"),
        "amplitude": columns.pop("amplitude"),
        "data_kind": "INDEPENDENTLY_COMPUTED",
        "source": (
            f"os-optics-lc {__version__} {method}; 1D Frank-Oseen director, n_z {n_z}; "
            f"phase reference {reference}; values on a {TABLE_QUANTUM:.0e} grid"
            + ("" if incident is None else
               f"; incidence polar {decimal_text(incident.polar_deg)} deg, azimuth {decimal_text(incident.azimuth_deg)} deg")
            + temperature
            + ("" if coupling == "omit" else "; full reflection matrix in the (a_t, b_t) frame")
            + clipped
        ),
        **columns,
    }
    if validate:
        payload = _contract().TabulatedPhaseResponseV1.model_validate(payload).model_dump(mode="json")
    return payload


def _scalar_columns(cell: Cell, table, reference: TableReference, amplitude_overshoot: AmplitudeOvershoot):
    """``phase_rad`` / ``amplitude`` texts of the modulated axis (``coupling="omit"``) and the ``source`` clip note."""

    phase = table.retardance_rad.copy()
    if reference == "LEVEL_0":
        phase = phase - phase[0]
    amplitude = table.amplitude / math.sqrt(cell.mirror_reflectance)
    over = amplitude > 1 + AMPLITUDE_SLACK
    if np.any(over) and amplitude_overshoot == "refuse":
        raise ValueError(
            f"the modulated-axis amplitude reaches {float(np.max(amplitude)):.10g} of sqrt(mirror_reflectance): "
            "interface resonances of the declared stack, not a passive table the engine can carry "
            "(amplitude_overshoot='clip' writes them as 1)"
        )
    clipped = "" if not np.any(over) else (
        f"; amplitude clipped to 1 at {int(np.count_nonzero(over))} level{'' if np.count_nonzero(over) == 1 else 's'}"
        f" (largest {float(np.max(amplitude)):.10g})"
    )
    amplitude = np.clip(amplitude, 0.0, 1.0)
    return {"phase_rad": [quantized_text(v) for v in phase],
            "amplitude": [quantized_text(v) for v in amplitude]}, clipped


def _on_branch(values: np.ndarray, estimate: np.ndarray) -> np.ndarray:
    phase = np.angle(values)
    return phase + 2 * math.pi * np.round((estimate - phase) / (2 * math.pi))


def _grid_complex(value: complex) -> tuple[str, str]:
    """Modulus and phase texts of a complex element whose real and imaginary parts are first rounded to the table grid
    (phase 0 for a zero element; module docstring, *Polarization coupling*)."""

    re, im = (float(Decimal(quantized_text(v))) for v in (value.real, value.imag))
    if re == 0.0 and im == 0.0:
        return "0", "0"
    return quantized_text(min(math.hypot(re, im), 1.0)), quantized_text(math.atan2(im, re))


def _jones_columns(cell: Cell, table, amplitude_overshoot: AmplitudeOvershoot):
    """Every reflection-matrix column (``coupling="include"``) and the ``source`` clip note."""

    from .fidelity import engine_reflection_matrix

    matrix = engine_reflection_matrix(table, cell)
    s = math.sqrt(cell.mirror_reflectance)
    psi = _on_branch(matrix[:, 1, 1], table.orthogonal_phase_rad)
    if table.incident.polar_deg == 0:
        # a_t = a: N_aa is R_aa / sqrt(R_m), so these are exactly the coupling="omit" entries
        phase, amplitude = table.retardance_rad.copy(), table.amplitude / s
    else:
        phase = _on_branch(matrix[:, 0, 0], table.phase_rad) - psi
        amplitude = np.abs(matrix[:, 0, 0])
    # the matrix as written (a-a from these entries), and its largest singular value per level
    written = matrix.copy()
    written[:, 0, 0] = amplitude * np.exp(1j * (phase + psi))
    gain = np.linalg.svd(written, compute_uv=False)[:, 0]
    over = gain > 1 + AMPLITUDE_SLACK
    if np.any(over) and amplitude_overshoot == "refuse":
        raise ValueError(
            f"a level's reflection matrix reflects up to {float(np.max(gain)):.10g} of sqrt(mirror_reflectance) in field "
            "(its largest singular value): interface resonances of the declared stack, not a passive matrix the engine "
            "can carry (amplitude_overshoot='clip' scales those levels to 1)"
        )
    clipped = "" if not np.any(over) else (
        f"; matrix scaled to a largest singular value of 1 at {int(np.count_nonzero(over))} "
        f"level{'' if np.count_nonzero(over) == 1 else 's'} (largest {float(np.max(gain)):.10g})"
    )
    scale = np.where(gain > 1.0, 1.0 / np.maximum(gain, 1.0), 1.0)  # (within the slack too: rounding, not counted)
    written = written * scale[:, None, None]
    amplitude = np.clip(amplitude * scale, 0.0, 1.0)
    columns = {
        "phase_rad": [quantized_text(v) for v in phase],
        "amplitude": [quantized_text(v) for v in amplitude],
        "orthogonal_amplitude": [quantized_text(v) for v in np.clip(np.abs(written[:, 1, 1]), 0.0, 1.0)],
        "orthogonal_phase_rad": [quantized_text(v) for v in psi],
    }
    for name, (i, j) in (("coupling_ab", (0, 1)), ("coupling_ba", (1, 0))):
        pairs = [_grid_complex(complex(v)) for v in written[:, i, j]]
        columns[f"{name}_amplitude"] = [m for m, _ in pairs]
        columns[f"{name}_phase_rad"] = [p for _, p in pairs]
    return columns, clipped


def _incidence(cell: Cell, polar_deg: float, azimuth_deg: float) -> Incident | None:
    """The incidence of a table: ``None`` for normal incidence (the default table, unchanged), else an
    :class:`Incident` polarized along the modulated axis (the polarization does not enter the table)."""

    polar, azimuth = float(polar_deg), float(azimuth_deg)
    if not (math.isfinite(polar) and math.isfinite(azimuth)):
        raise ValueError("polar_deg and azimuth_deg are finite")
    if polar == 0:
        return None
    a = math.radians(cell.alignment_azimuth_deg)
    return Incident((math.cos(a), math.sin(a)), polar_deg=polar, azimuth_deg=azimuth)


def to_modulator_model(
    cell: Cell,
    drive: DriveMap,
    wavelengths_nm: Sequence[float],
    *,
    pixel_count: tuple[int, int],
    pitch_mm: tuple[float, float],
    fill_factor: float,
    status: str = "DECLARED",
    reference: TableReference = "ORTHOGONAL",
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    validate: bool = True,
    polar_deg: float = 0.0,
    azimuth_deg: float = 0.0,
    amplitude_overshoot: AmplitudeOvershoot = "refuse",
    thermal: Thermal | None = None,
    temperature_c: float | None = None,
    coupling: Coupling = "omit",
) -> dict:
    """An ``LCOS_PHASE`` ``ModulatorModelV1`` payload: the given grid (``pixel_count`` = ``[columns, rows]``,
    ``pitch_mm`` = ``[x, y]``, ``fill_factor``), the cell's alignment azimuth as the modulated polarization angle, its
    mirror reflectance as ``reflectance`` and one table per wavelength (:func:`to_phase_response`, at the incidence
    ``polar_deg`` / ``azimuth_deg``, with its ``amplitude_overshoot``, at its ``temperature_c`` and with its
    ``coupling``)."""

    responses = [
        to_phase_response(cell, drive, w, reference=reference, method=method, n_z=n_z, tol=tol, validate=False,
                          polar_deg=polar_deg, azimuth_deg=azimuth_deg, amplitude_overshoot=amplitude_overshoot,
                          thermal=thermal, temperature_c=temperature_c, coupling=coupling)
        for w in wavelengths_nm
    ]
    payload = {
        "model_kind": "MODULATOR",
        "model_version": "1",
        "mechanism": "LCOS_PHASE",
        "pixel_count": [int(pixel_count[0]), int(pixel_count[1])],
        "pitch_mm": [decimal_text(pitch_mm[0]), decimal_text(pitch_mm[1])],
        "fill_factor": decimal_text(fill_factor),
        "modulated_polarization_angle_deg": decimal_text(cell.alignment_azimuth_deg),
        "phase_responses": responses,
        "reflectance": decimal_text(cell.mirror_reflectance),
        "status": status,
    }
    if validate:
        payload = _contract().ModulatorModelV1.model_validate(payload).model_dump(mode="json")
    return payload


@dataclass(frozen=True)
class DevicePlaneField:
    """Reflected field at the pixel centres of a modulator: ``field[row, column]`` = ``(E_x, E_y)`` (device frame),
    ``x_mm[column]``, ``y_mm[row]`` the pixel centres, ``phase_rad`` / ``amplitude`` the per-pixel response applied to
    the modulated axis, ``incident[row, column]`` the incident ``(E_x, E_y)`` it was computed for.
    ``reflectance_stated``: the model states a reflectance (otherwise the field is relative to the light the model
    delivers: unit reflectance).

    The fill factor is not applied to the field: the field is the one on each pixel's active aperture (the centred
    ``fill_factor`` share of the pixel area), as in the os-optics ``DEVICE_PLANE`` output; light on the gaps is not
    delivered. :attr:`reflected_power_ratio` applies it.

    ``matrix[row, column]``: the reflection matrix ``[[aa, ab], [ba, bb]]`` (engine ``(a_t, b_t)`` frame, relative to
    ``sqrt(reflectance)``) each pixel applied, when the response states one (``coupling="include"``, an engine with
    os-optics PR #237's contract); ``None`` for the ideal thin element."""

    field: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray
    phase_rad: np.ndarray
    amplitude: np.ndarray
    reflectance: float
    reflectance_stated: bool
    fill_factor: float
    incident: np.ndarray
    matrix: np.ndarray | None = None

    @property
    def reflected_power_ratio(self) -> float:
        """Reflected power over the power incident on the pixel array: ``fill_factor * sum |field|^2 / sum
        |incident|^2`` over the pixels (pixel-sampled powers; at normal incidence). It is the os-optics
        ``delivered_relative_power`` times the model's reflectance (1 when it states none; with a stated reflectance,
        ``delivered_power_W / incident_power_on_array_W``)."""

        incident = float(np.sum(np.abs(self.incident) ** 2))
        if incident == 0.0:
            raise ValueError("no light is incident on the pixel array")
        return self.fill_factor * float(np.sum(np.abs(self.field) ** 2)) / incident


def pixel_centres_mm(pixel_count: Sequence[int], pitch_mm: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """``(x_mm[column], y_mm[row])`` of the engine's pixel indexing: column 0 at -X, row 0 at +Y."""

    nx, ny = int(pixel_count[0]), int(pixel_count[1])
    px, py = float(pitch_mm[0]), float(pitch_mm[1])
    return (np.arange(nx) - (nx - 1) / 2) * px, ((ny - 1) / 2 - np.arange(ny)) * py


def _response_arrays(model, wavelength_nm: float):
    """``(phase, amplitude, matrix)`` per level of the model's response at ``wavelength_nm``; ``matrix`` (levels, 2, 2)
    when the response states the reflection matrix (os-optics PR #237's contract), else ``None``."""

    response = model.response_at(Decimal(decimal_text(wavelength_nm)))
    if response is None:
        stated = [r.wavelength_nm for r in model.phase_responses or ()]
        raise ValueError(f"the model states no phase response at {wavelength_nm} nm (stated: {stated})")
    if response.kind == "LINEAR":
        levels = response.levels
        phase = float(Decimal(response.stroke_rad)) * np.arange(levels) / levels
        return phase, np.ones(levels), None
    phase = np.array([float(Decimal(v)) for v in response.phase_rad])
    amplitude = np.ones(len(phase)) if response.amplitude is None else np.array([float(Decimal(v)) for v in response.amplitude])
    return phase, amplitude, _response_matrix(response, phase, amplitude)


def _response_matrix(response, phase: np.ndarray, amplitude: np.ndarray) -> np.ndarray | None:
    """The stated reflection matrices of a ``TABLE`` response (module docstring of the engine contract: ``aa = A cis(phi
    + psi)``, ``ab = C_ab cis(chi_ab)``, ``ba = C_ba cis(chi_ba)``, ``bb = B cis(psi)``, absent parts ideal), each level
    whose largest singular value exceeds 1 (the contract's rounding tolerance) scaled to 1 as the engine does; ``None``
    when it states none (an engine contract without these fields never does)."""

    stated = {name: getattr(response, name, None) for name in JONES_RESPONSE_FIELDS}
    if all(v is None for v in stated.values()):
        return None
    n = len(phase)

    def column(name: str, default: float) -> np.ndarray:
        values = stated[name]
        return np.full(n, default) if values is None else np.array([float(Decimal(v)) for v in values])

    psi = column("orthogonal_phase_rad", 0.0)
    matrix = np.empty((n, 2, 2), dtype=complex)
    matrix[:, 0, 0] = amplitude * np.exp(1j * (phase + psi))
    matrix[:, 0, 1] = column("coupling_ab_amplitude", 0.0) * np.exp(1j * column("coupling_ab_phase_rad", 0.0))
    matrix[:, 1, 0] = column("coupling_ba_amplitude", 0.0) * np.exp(1j * column("coupling_ba_phase_rad", 0.0))
    matrix[:, 1, 1] = column("orthogonal_amplitude", 1.0) * np.exp(1j * psi)
    gain = np.linalg.svd(matrix, compute_uv=False)[:, 0]
    return matrix * np.where(gain > 1.0, 1.0 / np.maximum(gain, 1.0), 1.0)[:, None, None]


def device_plane_field(
    model,
    gray_pattern: np.ndarray,
    incident,
    wavelength_nm: float,
    *,
    content: Literal["LEVELS", "PHASE_RAD"] = "LEVELS",
) -> DevicePlaneField:
    """The reflected field at the pixel centres of an ``LCOS_PHASE`` ``ModulatorModelV1`` (instance or payload) showing
    ``gray_pattern`` (``[row][column]``, shape ``(rows, columns)`` = ``(pixel_count[1], pixel_count[0])``; drive levels
    for ``content="LEVELS"``, mapped by the model's response at ``wavelength_nm``, or phases in rad for
    ``"PHASE_RAD"``). ``incident``: a Jones vector ``(E_x, E_y)`` (uniform), a complex array ``(rows, columns, 2)`` at
    the pixel centres, or a callable ``f(x_mm, y_mm) -> (..., 2)`` evaluated on the pixel-centre grid."""

    contract = _contract()
    if not isinstance(model, contract.ModulatorModelV1):
        model = contract.ModulatorModelV1.model_validate(model)
    if model.mechanism != "LCOS_PHASE":
        raise ValueError("device_plane_field models a liquid-crystal (LCOS_PHASE) modulator")
    nx, ny = model.pixel_count
    pattern = np.asarray(gray_pattern)
    if pattern.shape != (ny, nx):
        raise ValueError(f"gray_pattern has shape (rows, columns) = {(ny, nx)}, not {pattern.shape}")
    x_mm, y_mm = pixel_centres_mm(model.pixel_count, [float(Decimal(p)) for p in model.pitch_mm])
    if content == "LEVELS":
        if not np.issubdtype(pattern.dtype, np.integer):
            raise ValueError("a LEVELS pattern holds integers")
        table_phase, table_amp, table_matrix = _response_arrays(model, wavelength_nm)
        if pattern.min() < 0 or pattern.max() >= len(table_phase):
            raise ValueError(f"a LEVELS pattern holds levels 0 .. {len(table_phase) - 1}")
        phase, amp = table_phase[pattern], table_amp[pattern]
        matrix = None if table_matrix is None else table_matrix[pattern]
    elif content == "PHASE_RAD":
        phase = pattern.astype(float)
        if not np.all(np.isfinite(phase)):
            raise ValueError("a PHASE_RAD pattern holds finite phases")
        amp = np.ones(pattern.shape)
        matrix = None
    else:
        raise ValueError("content is 'LEVELS' or 'PHASE_RAD'")

    if callable(incident):
        xx, yy = np.meshgrid(x_mm, y_mm)
        jones = np.asarray(incident(xx, yy), dtype=complex)
    else:
        jones = np.asarray(incident, dtype=complex)
    if jones.shape == (2,):
        jones = np.broadcast_to(jones, (ny, nx, 2))
    if jones.shape != (ny, nx, 2):
        raise ValueError(f"the incident field is a Jones vector (2,) or an array of shape {(ny, nx, 2)}")

    angle = math.radians(float(Decimal(model.modulated_polarization_angle_deg)))
    u_a = np.array([math.cos(angle), math.sin(angle)])
    u_b = np.array([-math.sin(angle), math.cos(angle)])
    stated = model.reflectance is not None
    reflectance = float(Decimal(model.reflectance)) if stated else 1.0
    if matrix is None:
        j_a = jones @ u_a
        j_b = jones @ u_b
        response = amp * np.exp(1j * phase)
        out = math.sqrt(reflectance) * ((response * j_a)[..., None] * u_a + j_b[..., None] * u_b)
    else:
        # the engine's frame at normal incidence: a_t = a, b_t = d x a = -b (d = -Z)
        u_bt = -u_b
        e = np.stack([jones @ u_a, jones @ u_bt], axis=-1)
        f = np.einsum("rcij,rcj->rci", matrix, e)
        out = math.sqrt(reflectance) * (f[..., 0:1] * u_a + f[..., 1:2] * u_bt)
    return DevicePlaneField(
        field=out,
        x_mm=x_mm,
        y_mm=y_mm,
        phase_rad=phase,
        amplitude=amp,
        reflectance=reflectance,
        reflectance_stated=stated,
        fill_factor=float(Decimal(model.fill_factor)),
        incident=np.array(jones),
        matrix=matrix,
    )


__all__ = [
    "DevicePlaneField",
    "EngineSupportError",
    "JONES_RESPONSE_FIELDS",
    "decimal_text",
    "device_plane_field",
    "missing_jones_fields",
    "pixel_centres_mm",
    "quantized_text",
    "to_modulator_model",
    "to_phase_response",
]
