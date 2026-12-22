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
model states one.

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
    which the engine evaluates its own materials. Give both or neither."""

    if reference not in ("ORTHOGONAL", "LEVEL_0"):
        raise ValueError("reference is 'ORTHOGONAL' or 'LEVEL_0'")
    if amplitude_overshoot not in ("refuse", "clip"):
        raise ValueError("amplitude_overshoot is 'refuse' or 'clip'")
    if (thermal is None) != (temperature_c is None):
        raise ValueError("give both thermal and temperature_c, or neither")
    temperature = ""
    if thermal is not None:
        cell = at_temperature(cell, thermal, temperature_c)
        temperature = (f"; temperature {decimal_text(temperature_c)} C "
                       f"(linear thermal model about {decimal_text(thermal.reference_c)} C)")
    incident = _incidence(cell, polar_deg, azimuth_deg)
    table = lookup_table(cell, drive, wavelength_nm, incident=incident, method=method, n_z=n_z, tol=tol)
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
    payload = {
        "kind": "TABLE",
        "wavelength_nm": decimal_text(wavelength_nm),
        "phase_rad": [quantized_text(v) for v in phase],
        "amplitude": [quantized_text(v) for v in amplitude],
        "data_kind": "INDEPENDENTLY_COMPUTED",
        "source": (
            f"os-optics-lc {__version__} {method}; 1D Frank-Oseen director, n_z {n_z}; "
            f"phase reference {reference}; values on a {TABLE_QUANTUM:.0e} grid"
            + ("" if incident is None else
               f"; incidence polar {decimal_text(incident.polar_deg)} deg, azimuth {decimal_text(incident.azimuth_deg)} deg")
            + temperature
            + clipped
        ),
    }
    if validate:
        payload = _contract().TabulatedPhaseResponseV1.model_validate(payload).model_dump(mode="json")
    return payload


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
) -> dict:
    """An ``LCOS_PHASE`` ``ModulatorModelV1`` payload: the given grid (``pixel_count`` = ``[columns, rows]``,
    ``pitch_mm`` = ``[x, y]``, ``fill_factor``), the cell's alignment azimuth as the modulated polarization angle, its
    mirror reflectance as ``reflectance`` and one table per wavelength (:func:`to_phase_response`, at the incidence
    ``polar_deg`` / ``azimuth_deg``, with its ``amplitude_overshoot`` and at its ``temperature_c``)."""

    responses = [
        to_phase_response(cell, drive, w, reference=reference, method=method, n_z=n_z, tol=tol, validate=False,
                          polar_deg=polar_deg, azimuth_deg=azimuth_deg, amplitude_overshoot=amplitude_overshoot,
                          thermal=thermal, temperature_c=temperature_c)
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
    delivered. :attr:`reflected_power_ratio` applies it."""

    field: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray
    phase_rad: np.ndarray
    amplitude: np.ndarray
    reflectance: float
    reflectance_stated: bool
    fill_factor: float
    incident: np.ndarray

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
    response = model.response_at(Decimal(decimal_text(wavelength_nm)))
    if response is None:
        stated = [r.wavelength_nm for r in model.phase_responses or ()]
        raise ValueError(f"the model states no phase response at {wavelength_nm} nm (stated: {stated})")
    if response.kind == "LINEAR":
        levels = response.levels
        phase = float(Decimal(response.stroke_rad)) * np.arange(levels) / levels
        return phase, np.ones(levels)
    phase = np.array([float(Decimal(v)) for v in response.phase_rad])
    if response.amplitude is None:
        return phase, np.ones(len(phase))
    return phase, np.array([float(Decimal(v)) for v in response.amplitude])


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
        table_phase, table_amp = _response_arrays(model, wavelength_nm)
        if pattern.min() < 0 or pattern.max() >= len(table_phase):
            raise ValueError(f"a LEVELS pattern holds levels 0 .. {len(table_phase) - 1}")
        phase, amp = table_phase[pattern], table_amp[pattern]
    elif content == "PHASE_RAD":
        phase = pattern.astype(float)
        if not np.all(np.isfinite(phase)):
            raise ValueError("a PHASE_RAD pattern holds finite phases")
        amp = np.ones(pattern.shape)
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
    j_a = jones @ u_a
    j_b = jones @ u_b
    response = amp * np.exp(1j * phase)
    out = math.sqrt(reflectance) * ((response * j_a)[..., None] * u_a + j_b[..., None] * u_b)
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
    )


__all__ = [
    "DevicePlaneField",
    "decimal_text",
    "device_plane_field",
    "pixel_centres_mm",
    "quantized_text",
    "to_modulator_model",
    "to_phase_response",
]
