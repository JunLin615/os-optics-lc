"""Optional adapter to the os-optics ``MODULATOR`` device model (needs os-optics >= 0.15, installed separately).

``os_optics`` is imported lazily, inside the functions that need it; importing this module never needs it. A missing
os-optics, or one without the ``MODULATOR`` contract (os-optics < 0.15), raises ``ImportError`` naming what to install.

* :func:`to_phase_response`: a ``TabulatedPhaseResponseV1`` payload (``kind TABLE``, ``data_kind
  INDEPENDENTLY_COMPUTED``) of a cell + drive map at one wavelength, validated with the engine contract.
* :func:`to_calibrated_phase_response`: that payload for a cell calibrated to measured curves
  (:func:`os_optics_lc.fit_cell`), its uncertainty stated in the ``source`` and returned beside it (the contract has no
  uncertainty field; *Calibrated table* below).
* :func:`to_modulator_model`: a complete ``LCOS_PHASE`` ``ModulatorModelV1`` payload carrying those tables.
* :func:`subpixel_samples`, :func:`to_subpixel_field`, :func:`with_subpixel_fields`: a pattern's sub-pixel field
  (*Sub-pixel field* below), opt-in.
* :func:`to_frame_mean_phase_response`: the table of a temporal (PWM / bit-plane) drive's frame-mean reflection
  (*Frame-mean field* below), opt-in.
* :func:`iter_subframe_phase_responses`: synchronized static tables and weights for averaging intensities across
  a frame, one propagation per instant.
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
amplitude times the model's ``reflectance`` reproduces the reflected power. A cell with a declared multilayer mirror
(``Cell.mirror``) keeps ``mirror_reflectance`` at 1: the model's ``reflectance`` is 1 and each table's amplitudes carry
the stack's reflection at its own wavelength (the phase-only model then reflects the orthogonal axis without the
mirror's loss: :func:`os_optics_lc.phase_only_fidelity` reports it, ``coupling="include"`` writes it).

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
phase relative to the b-b element, so it needs ``reference="ORTHOGONAL"``. At normal incidence ``phase_rad`` is
exactly the ``"omit"`` table's. So is ``amplitude``, except at a level whose matrix overshoots (below): ``"include"``
tests each level's largest singular value, which ``|N_bb|`` alone can lift above 1 (an orthogonal axis under a
reflecting cover over a lossy mirror), and scales the whole matrix by it, while ``"omit"`` tests and clips the a-a
amplitude only. With ``amplitude_overshoot="refuse"`` a level whose a-a amplitude is within 1 but whose matrix is not
is refused by ``"include"`` and accepted by ``"omit"``; with ``"clip"`` ``"include"`` writes ``|N_aa| / s_max``, at
most ``"omit"``'s ``min(|N_aa|, 1)``. At oblique incidence ``phase_rad`` and ``amplitude`` are ``N_aa``'s (the engine's
transverse frame; they differ from the tangential ``"omit"`` entries at second order in the angle). A coupling element
is written from its real and imaginary parts rounded to the grid (then modulus and phase, phase 0 for a zero element),
so a tiny element's ill-conditioned phase does not make the text depend on roundoff. The engine requires each level's
matrix to be passive (largest singular value at most 1, ``JONES_PASSIVITY_TOL`` = ``1e-8`` for rounding); a level above
1 by more than :data:`AMPLITUDE_SLACK` is an overshoot, refused or (``amplitude_overshoot="clip"``) scaled to 1 as a
whole matrix and stated in the ``source``. Only an engine contract that has these fields accepts them: os-optics
0.19 and later (os-optics PR #237). ``"include"`` checks the installed contract's fields and raises
:class:`EngineSupportError` naming the missing ones otherwise.

Sub-pixel field (issue #10). :func:`subpixel_samples` computes the field of a level pattern ``s_x x s_y`` times per
pixel (1 to 16 per axis) with the declared inter-pixel transition of :mod:`os_optics_lc.subpixel`: the pixel RMS
voltages smoothed by a Gaussian of standard deviation ``fringing_um``, then each sample the local 1D cell at its
voltage. It needs no os-optics. Its ``values`` are in the layout of the engine's ``SubpixelFieldV1`` (os-optics PR
#237): ``(rows s_y, columns s_x)`` a-a elements (``coupling="omit"``: ``amplitude exp(i phase_rad)`` of the per-pixel
table's convention, the b axis unmodulated) or ``(rows s_y, columns s_x, 2, 2)`` whole matrices (``"include"``),
relative to ``sqrt(mirror_reflectance)``, tiling each pixel's active aperture; real and imaginary parts are on the same
``1e-9`` grid as the tables (each moves by at most ``5e-10``, a modulus by ``7.1e-10``, within the contract's passivity
tolerance ``1e-8``), so the ``.npy`` bytes (:meth:`SubpixelSamples.npy_bytes`, little-endian ``complex128``, with a
format 1.0 header written by :func:`npy_v1_bytes` rather than NumPy) and their SHA-256 reproduce across environments and
NumPy versions as the tables' texts do. :func:`to_subpixel_field` writes the ``SubpixelFieldV1`` entry (wavelength,
oversampling, file name, SHA-256, ``data_kind``, ``source``) and :func:`with_subpixel_fields` adds entries to a
``modulator_pattern`` payload. Only an engine contract with sub-pixel fields accepts either (os-optics 0.19
and later): both check the installed contract (:func:`missing_subpixel_support`) and raise
:class:`EngineSupportError` otherwise. A pattern given neither, and every model and table, is exactly as before.
:func:`device_plane_field` takes ``subpixel=`` and then evaluates the field at the sample centres as the engine's
``MODULATOR_FIELD`` ``DEVICE_PLANE`` output does with such a field.

Calibrated table (issue #15). ``TabulatedPhaseResponseV1`` has a ``source`` text but no uncertainty field, and this
adapter does not change the contract. :func:`to_calibrated_phase_response` writes :func:`to_phase_response`'s table of
the calibrated cell and drive (the same columns, bit for bit) and appends to the ``source`` the number of measured
phases, the largest and the median one-sigma uncertainty of the written ``phase_rad`` (the retardance for
``reference="ORTHOGONAL"``, the retardance relative to level 0 for ``"LEVEL_0"``), the largest one-sigma uncertainty of
the written amplitude (after any clip), a covariance scaled by the misfit, the extrapolated change along weakly bounded
parameter combinations, how many leave the table unbounded (and, for an exact degeneracy of the curves that the table's
wavelength or temperature breaks, its change per scale step; a combination it could not be followed along, without a
figure), how many exact degeneracies the table does not depend on and whether a scale rests only on declared thermal
slopes
(:func:`os_optics_lc.table_uncertainty`); where that would take the ``source`` past the contract's 500 characters, the
same figures in fewer words, and where even that would (Berreman at oblique incidence, a temperature, a clip and every
flag), the largest sigmas and how many combinations leave the table unbounded. The per-level sigmas and the
covariances between levels are returned beside the payload.
The engine applies the table as exact.

Frame-mean field (issue #13). The engine's tables are static. :func:`to_frame_mean_phase_response` writes, for a
:class:`~os_optics_lc.temporal.WaveformDrive`, each level's frame-mean reflection (:func:`os_optics_lc.temporal_table`:
the time average over one period of the periodic steady state of the director under the level's waveform) as an
ordinary ``TabulatedPhaseResponseV1``: the phase of the mean modulated element relative to the mean orthogonal one, and
the mean element's modulus, which the flicker lowers. The engine then applies the field whose value is the frame average
of the true field; the time-dependent rest of the power (``1 - coherent_fraction``) is not carried, and the ``source``
states the largest flicker and the smallest coherent fraction. The payload has the same fields, grid and contract as
:func:`to_phase_response`'s, so an engine of any supported version takes it; nothing else changes.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from types import SimpleNamespace
from typing import Literal, Sequence

import numpy as np

from ._version import __version__
from .cell import Cell, DriveMap, _one_warning_per_call
from .device import lookup_table
from .director import DEFAULT_N_Z, DEFAULT_TOL
from .optics import Incident, Method
from .director2d import Director2D
from .director3d import Director3D
from .subpixel import sample_centres_mm, subpixel_field
from .thermal import Thermal, at_temperature

TableReference = Literal["ORTHOGONAL", "LEVEL_0"]
#: The engine contract's limit on a table's ``source`` (``ModulatorSourceText``: printable ASCII, at most 500).
SOURCE_MAX_CHARS = 500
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
    ``TabulatedPhaseResponseV1`` has no reflection-matrix fields; a sub-pixel field on one whose patterns have no
    ``subpixel_fields``)."""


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
            f"the installed os-optics {version} has no {', '.join(missing)} (os-optics PR #237): use "
            "coupling='omit' or install os-optics 0.19 or newer"
        )


#: What a sub-pixel field needs of the engine contract (os-optics PR #237): the ``SubpixelFieldV1`` model, and the
#: ``subpixel_fields`` field on both pattern models.
SUBPIXEL_CONTRACT = ("SubpixelFieldV1", "UniformPatternV1.subpixel_fields", "FilePatternV1.subpixel_fields")


def missing_subpixel_support() -> tuple[str, ...]:
    """The parts of :data:`SUBPIXEL_CONTRACT` the installed engine contract lacks: empty when it can carry a sub-pixel
    field (``ImportError`` without os-optics)."""

    contract = _contract()
    missing = []
    if not hasattr(contract, "SubpixelFieldV1"):
        missing.append("SubpixelFieldV1")
    for name in ("UniformPatternV1", "FilePatternV1"):
        if "subpixel_fields" not in getattr(contract, name).model_fields:
            missing.append(f"{name}.subpixel_fields")
    return tuple(missing)


def _require_subpixel_support() -> None:
    missing = missing_subpixel_support()
    if missing:
        raise EngineSupportError(
            f"a sub-pixel field needs an os-optics engine whose pattern contract states subpixel_fields; the installed "
            f"os-optics {_engine_version()} has no {', '.join(missing)} (os-optics PR #237): "
            "leave the pattern without subpixel_fields (the per-pixel model) or install os-optics 0.19 or newer"
        )


def _engine_version() -> str:
    try:
        from importlib.metadata import version as _dist_version

        return _dist_version("os-optics")
    except Exception:  # (the version only words a message)
        return "?"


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


@_one_warning_per_call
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
    and it grows as the mirror loses more (at 0.5 up to about ``1e-3`` for a VA cell, several percent for an ECB
    cell). At oblique incidence off the planes of the two axes a lossless mirror can overshoot too, since the modulated
    axis is neither s nor p there and the tangential reflection matrix is not unitary; in those planes it cannot. The
    refusal names the causes that apply to the table.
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
    (os-optics 0.19 and later), and raises :class:`EngineSupportError` otherwise, also with ``validate=False``. Its
    overshoot test is the level's largest singular value."""

    return _phase_response(cell, drive, wavelength_nm, reference=reference, method=method, n_z=n_z, tol=tol,
                           validate=validate, polar_deg=polar_deg, azimuth_deg=azimuth_deg,
                           amplitude_overshoot=amplitude_overshoot, thermal=thermal, temperature_c=temperature_c,
                           coupling=coupling)


def _check_columns(reference: TableReference, amplitude_overshoot: AmplitudeOvershoot, coupling: Coupling) -> None:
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


def _phase_response(cell: Cell, drive: DriveMap, wavelength_nm: float, *, reference, method, n_z, tol, validate,
                    polar_deg, azimuth_deg, amplitude_overshoot, thermal, temperature_c, coupling,
                    note: str | tuple[str, ...] = "") -> dict:
    """:func:`to_phase_response`, with ``note`` appended to the ``source`` (several notes: the first with which the
    ``source`` stays within ``SOURCE_MAX_CHARS``, else the last)."""

    _check_columns(reference, amplitude_overshoot, coupling)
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
    source = (
        f"os-optics-lc {__version__} {method}; 1D Frank-Oseen director, n_z {n_z}; "
        f"phase reference {reference}; values on a {TABLE_QUANTUM:.0e} grid"
        + ("" if incident is None else
           f"; incidence polar {decimal_text(incident.polar_deg)} deg, azimuth {decimal_text(incident.azimuth_deg)} deg")
        + temperature
        + ("" if coupling == "omit" else "; full reflection matrix in the (a_t, b_t) frame")
        + clipped
    )
    notes = (note,) if isinstance(note, str) else tuple(note)
    source += next((n for n in notes if len(source) + len(n) <= SOURCE_MAX_CHARS), notes[-1])
    payload = {
        "kind": "TABLE",
        "wavelength_nm": decimal_text(wavelength_nm),
        "phase_rad": columns.pop("phase_rad"),
        "amplitude": columns.pop("amplitude"),
        "data_kind": "INDEPENDENTLY_COMPUTED",
        "source": source,
        **columns,
    }
    if validate:
        payload = _contract().TabulatedPhaseResponseV1.model_validate(payload).model_dump(mode="json")
    return payload


@_one_warning_per_call
def to_calibrated_phase_response(
    calibration,
    wavelength_nm: float,
    *,
    drive: DriveMap | None = None,
    reference: TableReference = "ORTHOGONAL",
    validate: bool = True,
    polar_deg: float = 0.0,
    azimuth_deg: float = 0.0,
    amplitude_overshoot: AmplitudeOvershoot = "refuse",
    thermal: Thermal | None = None,
    temperature_c: float | None = None,
    coupling: Coupling = "omit",
    inconsistent: Literal["refuse", "scale"] = "refuse",
):
    """The ``TabulatedPhaseResponseV1`` payload of a calibrated cell (:func:`os_optics_lc.fit_cell`) at
    ``wavelength_nm``, and the uncertainty of its entries (:func:`os_optics_lc.table_uncertainty`): ``(payload,
    uncertainty)``.

    The table is :func:`to_phase_response`'s for the calibrated cell and drive (``drive``: declared level voltages, by
    default the calibration's, with the fitted drive scale and offset applied) with the calibration's ``method``,
    ``n_z`` and ``tol``; every other argument is :func:`to_phase_response`'s (``thermal`` defaults to the
    calibration's model when ``temperature_c`` is given). The engine contract has no uncertainty field, so the
    ``source`` states the largest and the median one-sigma phase uncertainty of the written ``phase_rad`` (for
    ``reference``), the largest amplitude uncertainty, a covariance scaled by the misfit and, where the data do not
    bound the table, how many parameter combinations leave it unbounded; the returned
    :class:`~os_optics_lc.calibrate.TableUncertainty` carries the per-level sigmas and covariances. ``data_kind`` stays
    ``INDEPENDENTLY_COMPUTED``: the entries are the model's, calibrated to measurements, not measured values. The
    uncertainty is that of the written columns, the modulated axis' retardance (or retardance relative to level 0) and
    amplitude as written (after an ``amplitude_overshoot="clip"`` clip of the amplitude, or with ``coupling="include"``
    the scaling of an overshooting matrix, at the fit and at every sigma point, so a level clipped at all of them
    carries no amplitude uncertainty; at oblique incidence with ``coupling="include"`` the written ``phase_rad`` is
    ``N_aa``'s, relative to the b-b element); with ``coupling="include"`` the other matrix elements carry none.
    ``inconsistent``: as for :func:`~os_optics_lc.table_uncertainty`."""

    from .calibrate import CellCalibration, _table_uncertainty

    if not isinstance(calibration, CellCalibration):
        raise ValueError("calibration is the CellCalibration of os_optics_lc.fit_cell")
    _check_columns(reference, amplitude_overshoot, coupling)
    if temperature_c is not None and thermal is None:
        thermal = calibration.thermal
    if (thermal is None) != (temperature_c is None):
        raise ValueError("give both thermal and temperature_c, or neither (thermal defaults to the calibration's model)")
    cell = calibration.cell

    def written(table):
        # the phase and amplitude columns exactly as written (at every sigma point too): after the clip of an
        # overshooting amplitude, or the scaling of an overshooting matrix (as "clip"; a "refuse" table that is
        # written at all has none to clip, beyond the slack, and writes the same values)
        if coupling == "include":
            _, phase, amplitude, _, _ = _jones_values(table.sampling["cell"], table, "clip")
        else:
            phase, amplitude, _ = _scalar_values(table.sampling["cell"], table, "ORTHOGONAL", "clip")
        return phase, amplitude

    uncertainty = _table_uncertainty(calibration, wavelength_nm, drive=drive, levels=None,
                                     incident=_incidence(cell, polar_deg, azimuth_deg), thermal=thermal,
                                     temperature_c=temperature_c, inconsistent=inconsistent, written=written)
    table_drive = calibration.drive if drive is None else calibration.calibrated_drive(drive)
    payload = _phase_response(cell, table_drive, wavelength_nm, reference=reference, method=calibration.method,
                              n_z=calibration.n_z, tol=calibration.tol, validate=validate, polar_deg=polar_deg,
                              azimuth_deg=azimuth_deg, amplitude_overshoot=amplitude_overshoot, thermal=thermal,
                              temperature_c=temperature_c, coupling=coupling,
                              note=(uncertainty.source_note(reference),
                                    uncertainty.source_note(reference, compact=True),
                                    uncertainty.source_note(reference, minimal=True)))
    return payload, uncertainty


def _scalar_columns(cell: Cell, table, reference: TableReference, amplitude_overshoot: AmplitudeOvershoot):
    """``phase_rad`` / ``amplitude`` texts of the modulated axis (``coupling="omit"``) and the ``source`` clip note."""

    phase, amplitude, clipped = _scalar_values(cell, table, reference, amplitude_overshoot)
    return {"phase_rad": [quantized_text(v) for v in phase],
            "amplitude": [quantized_text(v) for v in amplitude]}, clipped


def _scalar_values(cell: Cell, table, reference: TableReference, amplitude_overshoot: AmplitudeOvershoot):
    """The modulated-axis phase and amplitude per row of ``table`` (amplitude clipped to 1 when allowed) and the
    ``source`` clip note."""

    phase = table.retardance_rad.copy()
    if reference == "LEVEL_0":
        phase = phase - phase[0]
    amplitude = table.amplitude / math.sqrt(cell.mirror_reflectance)
    over = amplitude > 1 + AMPLITUDE_SLACK
    if np.any(over) and amplitude_overshoot == "refuse":
        raise ValueError(
            f"the modulated-axis amplitude reaches {float(np.max(amplitude)):.10g} of sqrt(mirror_reflectance): "
            f"{_overshoot_causes(cell, table)}, not a table the engine can carry "
            "(amplitude_overshoot='clip' writes them as 1)"
        )
    clipped = "" if not np.any(over) else (
        f"; amplitude clipped to 1 at {int(np.count_nonzero(over))} level{'' if np.count_nonzero(over) == 1 else 's'}"
        f" (largest {float(np.max(amplitude)):.10g})"
    )
    return phase, np.clip(amplitude, 0.0, 1.0), clipped


def _overshoot_causes(cell: Cell, table) -> str:
    """What can lift a modulated-axis amplitude of ``table`` above ``sqrt(mirror_reflectance)``: interface resonances
    over a lossy mirror, and oblique incidence off the planes of the two axes, also over a lossless mirror. In those
    planes (the incidence azimuth at ``alignment_azimuth_deg`` or 90 deg from it, either way round) ``a`` is s or p, so
    ``R_aa`` is a diagonal element of the s / p reflection matrix, at most 1 over a lossless mirror, even across the
    director's plane, where a tilted director couples s and p and the tangential matrix is not unitary. Off them ``a``
    mixes s and p, and the tangential matrix, not unitary, can lift ``|R_aa|`` above 1."""

    causes = []
    if cell.mirror_reflectance < 1:
        causes.append("interface resonances of the declared stack over a lossy mirror")
    if table.incident.polar_deg != 0 and not _in_axis_plane(table.incident.azimuth_deg, cell.alignment_azimuth_deg):
        causes.append("oblique incidence off the planes of the two axes, where the modulated axis is neither s nor p "
                      "and the tangential reflection matrix is not unitary")
    return " or ".join(causes) or "interface resonances of the declared stack"


#: How close (deg) an incidence azimuth must be to an axis plane to count as in it (:func:`_in_axis_plane`): about
#: ``2e-11`` rad, which mixes s and p into ``a`` far too little to lift ``|R_aa|`` by ``AMPLITUDE_SLACK``.
AXIS_PLANE_TOL_DEG = 1e-9


def _in_axis_plane(azimuth_deg: float, alignment_azimuth_deg: float) -> bool:
    """Whether the plane of incidence at ``azimuth_deg`` contains a cell axis: the azimuth is the alignment azimuth or
    90 deg from it, either way round (within ``AXIS_PLANE_TOL_DEG``)."""

    offset = math.fmod(float(azimuth_deg) - float(alignment_azimuth_deg), 90.0) % 90.0
    return min(offset, 90.0 - offset) <= AXIS_PLANE_TOL_DEG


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

    written, phase, amplitude, psi, clipped = _jones_values(cell, table, amplitude_overshoot)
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


def _matrix_overshoot_cause(cell: Cell) -> str:
    """What can lift a level's matrix in the engine frame above ``sqrt(mirror_reflectance)`` (``coupling="include"``):
    interface resonances over a lossy mirror alone. In that frame a lossless stack's matrix is unitary at any angle
    (:mod:`os_optics_lc.fidelity`), so oblique incidence lifts nothing."""

    lossy = cell.mirror_reflectance < 1
    return "interface resonances of the declared stack" + (" over a lossy mirror" if lossy else "")


def _jones_values(cell: Cell, table, amplitude_overshoot: AmplitudeOvershoot):
    """Per row of ``table``: the reflection matrix as written (engine ``(a_t, b_t)`` frame, each row whose largest
    singular value exceeds 1 scaled to 1 when allowed), its a-a phase relative to the b-b element and amplitude, the
    b-b phase, and the ``source`` clip note."""

    from .fidelity import engine_reflection_matrix

    matrix = engine_reflection_matrix(table, cell)
    s = math.sqrt(cell.mirror_reflectance)
    psi = _on_branch(matrix[:, 1, 1], table.orthogonal_phase_rad)
    if table.incident.polar_deg == 0:
        # a_t = a: N_aa is R_aa / sqrt(R_m), so these are the coupling="omit" entries before any scaling below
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
            f"(its largest singular value): {_matrix_overshoot_cause(cell)}, not a matrix the engine can carry "
            "(amplitude_overshoot='clip' scales those levels to 1)"
        )
    clipped = "" if not np.any(over) else (
        f"; matrix scaled to a largest singular value of 1 at {int(np.count_nonzero(over))} "
        f"level{'' if np.count_nonzero(over) == 1 else 's'} (largest {float(np.max(gain)):.10g})"
    )
    scale = np.where(gain > 1.0, 1.0 / np.maximum(gain, 1.0), 1.0)  # (within the slack too: rounding, not counted)
    written = written * scale[:, None, None]
    amplitude = np.clip(amplitude * scale, 0.0, 1.0)
    return written, phase, amplitude, psi, clipped


#: The most of each sample's reflection (field, relative to ``sqrt(mirror_reflectance)``) that
#: ``subpixel_samples(..., coupling="omit")`` may drop on the ``director_3d`` path: the largest of ``|N_ab|``,
#: ``|N_ba|`` and the change of ``N_bb`` from the b-b element of the sample's own pixel's level (:func:`_tile_aa_values`).
#: Past it the twist of the solved columns makes the a-a form wrong and the call refuses (``coupling="include"``).
OMIT_TWIST_TOL = 1e-3
#: A solved tile whose director turns out of the alignment's plane by no more than this (deg) is untwisted: the solve
#: keeps ``phi = 0`` to rounding there (about ``1e-14`` deg).
UNTWISTED_DEG = 1e-6


def _tile_aa_values(cell: Cell, field, amplitude_overshoot: AmplitudeOvershoot):
    """``coupling="omit"`` samples of a ``director_3d`` field (:func:`subpixel_samples`): each sample's a-a element in
    the alignment's ``(a, b)`` frame, relative to ``sqrt(mirror_reflectance)``, its phase taken against the b-b element
    of its own pixel's level (not against its own b-b element, which the twist turns from sample to sample), and the
    ``source`` clip note. Refused where the a-a form would drop more than ``OMIT_TWIST_TOL`` of a sample's field."""

    from .optics import _rotation

    table = field.table
    s = math.sqrt(cell.mirror_reflectance)
    axis = _rotation(math.radians(cell.alignment_azimuth_deg))
    sx, sy = field.oversampling
    own = np.repeat(np.repeat(field.levels, sy, axis=0), sx, axis=1)
    sample = np.einsum("ji,...jk,kl->...il", axis, table.jones[field.index], axis) / s
    level = np.einsum("ji,...jk,kl->...il", axis, table.jones[own], axis) / s
    reference = level[..., 1, 1]
    dropped = np.maximum.reduce([np.abs(sample[..., 0, 1]), np.abs(sample[..., 1, 0]),
                                 np.abs(sample[..., 1, 1] - reference)])
    worst = float(np.max(dropped))
    if worst > OMIT_TWIST_TOL:
        twist = math.degrees(float(np.max(np.abs(field.director_3d.phi_rad))))
        own = float(max(np.max(np.abs(level[..., 0, 1])), np.max(np.abs(level[..., 1, 0]))))
        causes = []
        if own > OMIT_TWIST_TOL:
            incident = table.incident
            causes.append(
                f"at this incidence (polar {decimal_text(incident.polar_deg)} deg, azimuth "
                f"{decimal_text(incident.azimuth_deg)} deg, off the alignment's plane) the levels' own reflections "
                f"couple the two axes in the engine's tangential frame by up to {own:.3g} (the e-o coupling of oblique "
                "incidence, which the per-pixel a-a table drops too, not the twist)")
        if twist > UNTWISTED_DEG:
            causes.append(f"the solved x-y transition twists (its director up to {twist:.3g} deg out of the "
                          "alignment's plane), which couples the two axes and changes the b-b element from sample to "
                          "sample")
        elif not causes:
            causes.append("the solved x-y transition, though it does not twist, changes the coupling or the b-b element "
                          "from sample to sample")
        raise ValueError(
            f"coupling='omit' would drop up to {worst:.3g} of a sample's field (of sqrt(mirror_reflectance); "
            f"OMIT_TWIST_TOL {OMIT_TWIST_TOL:g}): " + "; and ".join(causes) + ", so the a-a form does not describe "
            "it; give coupling='include' (with a response that states its matrix: to_modulator_model / "
            "to_phase_response(..., coupling='include'))"
        )
    aa = sample[..., 0, 0]
    amplitude = np.abs(aa)
    over = amplitude > 1 + AMPLITUDE_SLACK
    if np.any(over) and amplitude_overshoot == "refuse":
        raise ValueError(
            f"the modulated-axis amplitude reaches {float(np.max(amplitude)):.10g} of sqrt(mirror_reflectance): "
            f"{_overshoot_causes(cell, table)}, not a table the engine can carry "
            "(amplitude_overshoot='clip' writes them as 1)"
        )
    count = int(np.unique(field.index[over]).size)
    clipped = "" if not np.any(over) else (
        f"; amplitude clipped to 1 at {count} sample response{'' if count == 1 else 's'}"
        f" (largest {float(np.max(amplitude)):.10g})"
    )
    phase = np.angle(aa * np.conj(reference))
    return np.clip(amplitude, 0.0, 1.0) * np.exp(1j * phase), clipped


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


@_one_warning_per_call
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


@_one_warning_per_call
def to_frame_mean_phase_response(
    cell: Cell,
    drive,
    wavelength_nm: float,
    *,
    reference: TableReference = "ORTHOGONAL",
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    step_tol: float | None = None,
    periodic_tol: float | None = None,
    validate: bool = True,
    polar_deg: float = 0.0,
    azimuth_deg: float = 0.0,
    amplitude_overshoot: AmplitudeOvershoot = "refuse",
    coupling: Coupling = "omit",
) -> dict:
    """``TabulatedPhaseResponseV1`` payload of the frame-mean reflection of every level of ``drive`` (a
    :class:`~os_optics_lc.temporal.WaveformDrive`) at ``wavelength_nm`` (module docstring, *Frame-mean field*). The
    columns are written as by :func:`to_phase_response` (``reference``, the incidence, ``amplitude_overshoot``,
    ``coupling`` and the ``1e-9`` grid alike) from :func:`os_optics_lc.temporal_table` (``step_tol``, ``periodic_tol``:
    its defaults when ``None``); the ``source`` states the temporal model, ``gamma_1``, the largest peak-to-peak phase
    flicker and the smallest coherent fraction. A drive of constant waveforms gives the columns of
    :func:`to_phase_response` for its :meth:`~os_optics_lc.temporal.WaveformDrive.rms_drive`. Needs
    :attr:`Material.gamma1_pa_s`. The cost is about one temporal response per level."""

    from .temporal import DEFAULT_PERIODIC_TOL, DEFAULT_STEP_TOL, WaveformDrive, temporal_table

    if not isinstance(drive, WaveformDrive):
        raise ValueError("drive is a WaveformDrive (to_phase_response takes a DriveMap)")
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
    incident = _incidence(cell, polar_deg, azimuth_deg)
    table = temporal_table(cell, drive, wavelength_nm, incident=incident, method=method, n_z=n_z, tol=tol,
                           step_tol=DEFAULT_STEP_TOL if step_tol is None else step_tol,
                           periodic_tol=DEFAULT_PERIODIC_TOL if periodic_tol is None else periodic_tol)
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
            f"os-optics-lc {__version__} {method}; frame-mean field of declared drive waveforms (1D director dynamics "
            f"without backflow, gamma1 {decimal_text(cell.material.gamma1_pa_s, 6)} Pa s), n_z {n_z}; "
            f"phase reference {reference}; values on a {TABLE_QUANTUM:.0e} grid"
            + ("" if incident is None else
               f"; incidence polar {decimal_text(incident.polar_deg)} deg, azimuth {decimal_text(incident.azimuth_deg)} deg")
            + ("" if coupling == "omit" else "; full reflection matrix in the (a_t, b_t) frame")
            + f"; flicker up to {float(np.max(table.flicker_pp_rad)):.3g} rad p-p, coherent fraction down to "
            f"{float(np.min(table.coherent_fraction)):.6f}"
            + clipped
        ),
        **columns,
    }
    if validate:
        payload = _contract().TabulatedPhaseResponseV1.model_validate(payload).model_dump(mode="json")
    return payload


@dataclass(frozen=True)
class SubframePhaseResponse:
    """One ordinary engine table at ``time_s`` into a frame, with its share of the intensity integral."""

    time_s: float
    weight: float
    response: dict


def iter_subframe_phase_responses(
    cell: Cell,
    drive,
    wavelength_nm: float,
    *,
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    step_tol: float | None = None,
    periodic_tol: float | None = None,
    validate: bool = True,
) -> Iterator[SubframePhaseResponse]:
    """Stream synchronized ``TabulatedPhaseResponseV1`` payloads for one periodic frame (issue #83).

    All waveforms must start together and have the same period. The 1D Jones model at normal incidence has
    a fixed orthogonal reference. Each level's log amplitude and continuous phase are interpolated linearly
    on its adaptive steps, as for its coherent mean. Four-point Gauss-Legendre quadrature runs on each
    interval of the union of the steps. The cost in propagations can therefore grow with the level count.

    Propagate the same pattern with each ``response`` separately and sum ``weight * intensity`` at the detector.
    The time and weight belong to the caller. The engine sees just one ordinary static table at a time.
    To average the field itself use :func:`to_frame_mean_phase_response`.
    """

    from .temporal import DEFAULT_PERIODIC_TOL, DEFAULT_STEP_TOL, WaveformDrive, temporal_table

    if not isinstance(drive, WaveformDrive):
        raise ValueError("drive is a WaveformDrive")
    period = drive.waveforms[0].period_s
    if any(not math.isclose(w.period_s, period, rel_tol=1e-12) for w in drive.waveforms):
        raise ValueError("sub-frame tables require a common waveform period")
    table = temporal_table(cell, drive, wavelength_nm, n_z=n_z, tol=tol,
                           step_tol=DEFAULT_STEP_TOL if step_tol is None else step_tol,
                           periodic_tol=DEFAULT_PERIODIC_TOL if periodic_tol is None else periodic_tol)
    if any(np.any(~np.isfinite(r.amplitude) | (r.amplitude <= 0)) for r in table.responses):
        raise ValueError("sub-frame interpolation requires finite positive modulated amplitudes")
    # Normalize each accumulated time grid at its own endpoint to remove roundoff in the period.
    levels = [(r.times_s / r.times_s[-1], r.phase_rad - r.orthogonal_phase_rad, np.log(r.amplitude))
              for r in table.responses]
    knots = np.unique(np.concatenate([grid for grid, _, _ in levels]))
    # Collapse coincident boundaries from independent adaptive grids to machine precision.
    knots = knots[np.r_[np.diff(knots) > 32 * np.finfo(float).eps, True]]
    knots[0] = 0.0
    nodes, weights = np.polynomial.legendre.leggauss(4)
    contract = _contract().TabulatedPhaseResponseV1 if validate else None
    for left, right in zip(knots[:-1], knots[1:]):
        half = (right - left) / 2
        for node, weight in zip(nodes, weights):
            t = left + half * (1 + node)
            instant = SimpleNamespace(
                incident=table.incident,
                retardance_rad=np.array([np.interp(t, grid, phase) for grid, phase, _ in levels]),
                amplitude=np.exp([np.interp(t, grid, log_amp) for grid, _, log_amp in levels]),
            )
            columns, _ = _scalar_columns(cell, instant, "ORTHOGONAL", "refuse")
            payload = {
                "kind": "TABLE",
                "wavelength_nm": decimal_text(wavelength_nm),
                "data_kind": "INDEPENDENTLY_COMPUTED",
                "source": (f"os-optics-lc {__version__} jones, 1D director dynamics without backflow, n_z {n_z}, "
                           f"gamma1 {cell.material.gamma1_pa_s:.6g} Pa s, ORTHOGONAL sub-frame at "
                           f"{period * t:.16g} s of {period:.16g} s, values on a {TABLE_QUANTUM:.0e} grid"),
                **columns,
            }
            if contract is not None:
                payload = contract.model_validate(payload).model_dump(mode="json")
            yield SubframePhaseResponse(float(period * t), float(half * weight), payload)


SubpixelForm = Literal["AA", "MATRIX"]


@dataclass(frozen=True)
class SubpixelSamples:
    """A sub-pixel field in the os-optics ``SubpixelFieldV1`` layout (module docstring, *Sub-pixel field*):
    ``values`` is ``(rows s_y, columns s_x)`` complex (``form="AA"``: each sample's a-a element, its phase relative to
    the b-b element, the b axis reflected unmodulated) or ``(rows s_y, columns s_x, 2, 2)`` (``"MATRIX"``: each
    sample's ``[[aa, ab], [ba, bb]]`` in the engine's ``(a_t, b_t)`` frame), relative to an ideal mirror scaled by
    ``sqrt(mirror_reflectance)``, real and imaginary parts on the ``1e-9`` grid. ``voltages_v``: each sample's local
    voltage. ``source``: the provenance text the field entry carries. ``levels``: the ``[row][column]`` level pattern
    the samples were computed for (:func:`device_plane_field` refuses another; ``None``: not stated)."""

    values: np.ndarray
    form: SubpixelForm
    oversampling: tuple[int, int]
    wavelength_nm: float
    pixel_count: tuple[int, int]
    pitch_mm: tuple[float, float]
    fill_factor: float
    fringing_um: float
    voltages_v: np.ndarray
    source: str
    levels: np.ndarray | None = None

    def npy_bytes(self) -> bytes:
        """The ``.npy`` file the engine reads (little-endian ``complex128``, C order, no pickle). The header is written
        here (:func:`npy_v1_bytes`), not by NumPy's writer, so the bytes do not depend on the NumPy version."""

        return npy_v1_bytes(self.values)

    @property
    def sha256(self) -> str:
        """The SHA-256 of :meth:`npy_bytes`, which the field entry binds."""

        return hashlib.sha256(self.npy_bytes()).hexdigest()

    def write(self, path) -> str:
        """Write :meth:`npy_bytes` to ``path`` (beside the Project) and return its SHA-256."""

        from pathlib import Path

        data = self.npy_bytes()
        Path(path).write_bytes(data)
        return hashlib.sha256(data).hexdigest()


#: The ``.npy`` format 1.0 header (``numpy.lib.format``) as NumPy 1.26 to 2.5 write it: its dict text, then spaces
#: that leave room for the first axis to grow to this many digits, then spaces and a newline to a 64-byte boundary.
NPY_GROWTH_AXIS_DIGITS = 21
NPY_ALIGN = 64


def npy_v1_bytes(values: np.ndarray) -> bytes:
    """A ``.npy`` file (format version 1.0) of ``values`` as little-endian ``complex128`` in C order, with its header
    written explicitly: the same bytes as ``numpy.save(..., allow_pickle=False)`` of NumPy 1.26 to 2.5, but fixed here,
    so a later NumPy that formats or pads its header differently does not change a field file or its SHA-256."""

    data = np.ascontiguousarray(values, dtype="<c16")
    shape = tuple(int(n) for n in data.shape)
    if not shape:
        raise ValueError("a sub-pixel field file holds an array with at least one axis")
    text = f"{{'descr': '<c16', 'fortran_order': False, 'shape': {shape!r}, }}"
    text += " " * (NPY_GROWTH_AXIS_DIGITS - len(repr(shape[0])))
    header = text.encode("latin1")
    prefix = len(b"\x93NUMPY") + 2 + 2  # magic, version 1.0, uint16 header length
    pad = NPY_ALIGN - (prefix + len(header) + 1) % NPY_ALIGN
    length = len(header) + pad + 1
    return (b"\x93NUMPY\x01\x00" + length.to_bytes(2, "little") + header + b" " * pad + b"\n"
            + data.tobytes(order="C"))


def _on_grid(values: np.ndarray) -> np.ndarray:
    """Real and imaginary parts on the ``1e-9`` grid (round half to even of the scaled value; no negative zero)."""

    scale = 10.0**TABLE_DECIMAL_PLACES
    return (np.rint(values.real * scale) / scale + 0.0) + 1j * (np.rint(values.imag * scale) / scale + 0.0)


@_one_warning_per_call
def subpixel_samples(
    cell: Cell,
    drive: DriveMap,
    gray_pattern: np.ndarray,
    wavelength_nm: float,
    *,
    pitch_mm: tuple[float, float],
    fill_factor: float,
    oversampling: tuple[int, int],
    fringing_um: float,
    coupling: Coupling = "omit",
    method: Method = "jones",
    n_z: int = DEFAULT_N_Z,
    tol: float = DEFAULT_TOL,
    polar_deg: float = 0.0,
    azimuth_deg: float = 0.0,
    amplitude_overshoot: AmplitudeOvershoot = "refuse",
    thermal: Thermal | None = None,
    temperature_c: float | None = None,
    voltage_step_v: float | None = None,
    director_2d: Director2D | None = None,
    director_3d: Director3D | None = None,
) -> SubpixelSamples:
    """The sub-pixel field of the ``[row][column]`` level array ``gray_pattern`` of a device with this ``pitch_mm`` /
    ``fill_factor`` (those of its :func:`to_modulator_model`) at ``wavelength_nm``, with the declared inter-pixel
    transition of :mod:`os_optics_lc.subpixel` (``fringing_um``: the Gaussian's standard deviation, um; 0: none), as
    :class:`SubpixelSamples` for the engine. It needs no os-optics.

    The samples carry the same response as the per-pixel table of :func:`to_phase_response` with the same arguments
    (``reference="ORTHOGONAL"``): ``coupling="omit"`` gives the a-a form, ``amplitude exp(i phase_rad)``;
    ``"include"`` the whole matrix of each sample (the engine refuses an a-a field beside a response that states its
    matrix). ``amplitude_overshoot``, ``thermal`` / ``temperature_c`` and the incidence act as there. A sample at its
    own pixel's level voltage (every sample of a uniform pattern, and of any pattern with ``fringing_um = 0``) takes
    that level's entry from the same :func:`lookup_table` call, so at one sample per pixel and no transition the field
    is the per-pixel table's to the grid.

    ``director_2d`` (a :class:`~os_optics_lc.Director2D`, with ``fringing_um=0``): the transition solved instead of
    declared, by the 2D x-z director and potential of the pattern's row of pixels (:mod:`os_optics_lc.director2d`;
    the pattern varies along one axis only), each sample reflecting as its local column. The written samples, their
    layout, grid and the engine's field entry are as for the Gaussian transition; the ``source`` names the solve.
    ``director_3d`` (a :class:`~os_optics_lc.Director3D`, with ``fringing_um=0``): the same for a pattern that may vary
    along both axes, by the 3D x-y-z director and potential of the pattern as a doubly periodic tile
    (:mod:`os_optics_lc.director3d`); the samples go to the engine in the same ``SubpixelFieldV1`` layout. Its columns
    twist, so a sample's reflection couples the two axes and its b-b element changes from sample to sample:
    ``coupling="include"`` carries each sample's whole matrix. The a-a form (``"omit"``) holds the b-b element fixed
    and the coupling at zero, so on this path it writes each sample's a-a element (alignment frame) against the b-b
    element of its own pixel's level, the reference of the per-pixel table (one constant at normal incidence, where the
    o-wave of an untwisted column does not depend on its tilt), and refuses a field whose dropped part, the largest of
    ``|N_ab|``, ``|N_ba|`` and the change of ``N_bb`` from that reference over the samples (field, relative to
    ``sqrt(mirror_reflectance)``), exceeds ``OMIT_TWIST_TOL`` (``1e-3``): a twisted tile then needs
    ``coupling="include"``. "Untwisted" is the solved director, not the pattern's geometry: a tile whose solve keeps
    the director in the alignment's plane passes, as a uniform tile and a pattern that varies only along the alignment
    axis do where the held azimuth is the minimum (an ECB row along its axis); a row turned across the alignment twists
    and is refused, and so does a VA row along its axis, whose held azimuth is a saddle of the full director. At oblique
    incidence off the alignment's plane each level's own reflection already couples the axes in the engine's
    tangential frame (the e-o coupling the per-pixel a-a table drops too), so even a uniform tile is refused there; the
    message names that cause apart from the twist. The ``source`` falls back to a compact, then a minimal, description
    of the transition where the full one would take it past ``SOURCE_MAX_CHARS``. Raises ``ValueError`` if
    the minimal source still exceeds the limit."""

    if amplitude_overshoot not in ("refuse", "clip"):
        raise ValueError("amplitude_overshoot is 'refuse' or 'clip'")
    if coupling not in ("omit", "include"):
        raise ValueError("coupling is 'omit' or 'include'")
    if (thermal is None) != (temperature_c is None):
        raise ValueError("give both thermal and temperature_c, or neither")
    temperature = ""
    if thermal is not None:
        cell = at_temperature(cell, thermal, temperature_c)
        temperature = (f"; temperature {decimal_text(temperature_c)} C "
                       f"(linear thermal model about {decimal_text(thermal.reference_c)} C)")
    incident = _incidence(cell, polar_deg, azimuth_deg)
    field = subpixel_field(cell, drive, gray_pattern, wavelength_nm, pitch_mm=pitch_mm, fill_factor=fill_factor,
                           oversampling=oversampling, fringing_um=fringing_um, incident=incident, method=method, n_z=n_z,
                           tol=tol, voltage_step_v=voltage_step_v, director_2d=director_2d, director_3d=director_3d)
    if coupling == "omit" and field.director_3d is not None:
        values, clipped = _tile_aa_values(cell, field, amplitude_overshoot)
        form: SubpixelForm = "AA"
    elif coupling == "omit":
        phase, amplitude, clipped = _scalar_values(cell, field.table, "ORTHOGONAL", amplitude_overshoot)
        values = (amplitude * np.exp(1j * phase))[field.index]
        form = "AA"
    else:
        written, _, _, _, clipped = _jones_values(cell, field.table, amplitude_overshoot)
        values = written[field.index]
        form = "MATRIX"
    values = np.ascontiguousarray(_on_grid(values), dtype=np.complex128)
    sx, sy = field.oversampling
    rows, columns = field.levels.shape
    row = field.director_2d
    tile = field.director_3d
    if tile is not None:
        note = field.table.sampling["director_3d"]
        gx, gy = note["electrode_gap_um"]
        both = ", saddles left to both sides" if note.get("escapes") == "both" else ""
        pixels = f"{note['tile_pixels'][0]} x {note['tile_pixels'][1]}"
        gaps = f"{decimal_text(round(gx, 9))} x {decimal_text(round(gy, 9))} um"
        transitions = (
            (f"3D x-y-z Frank-Oseen director (K22 {decimal_text(tile.k22_pn)} pN, azimuth {tile.azimuth}) and "
             f"self-consistent field on a doubly periodic tile of {pixels} pixels ({note['boundary']}, electrode gaps "
             f"{gaps}, {tile.nodes_per_pixel} nodes per pixel, n_z {tile.n_z}{both}), local-column optics per sample"),
            (f"3D x-y-z Frank-Oseen director (K22 {decimal_text(tile.k22_pn)} pN, azimuth {tile.azimuth}), "
             f"{pixels} {note['boundary']} tile, gaps {gaps}, {tile.nodes_per_pixel} nodes per pixel, n_z {tile.n_z}"
             + (", saddles both sides" if both else "") + ", local columns"),
            f"3D x-y-z Frank-Oseen director, {pixels} tile",
        )
    elif row is None:
        sigma = decimal_text(field.fringing_um)
        transitions = (
            (f"1D Frank-Oseen director per sample, n_z {n_z}, at the local RMS voltage: pixel voltages smoothed by a "
             f"Gaussian of sigma {sigma} um (a declared inter-pixel transition, edges extended)"),
            f"1D director per sample, n_z {n_z}, voltages smoothed by a declared Gaussian of sigma {sigma} um",
            f"1D director per sample, declared Gaussian sigma {sigma} um",
        )
    else:
        note = field.table.sampling["director_2d"]
        note_both = ", saddles left to both sides" if note.get("escapes") == "both" else ""
        gap = decimal_text(round(note["electrode_gap_um"], 9))
        transitions = (
            (f"2D x-z Frank-Oseen director and self-consistent field solved across the row of pixels along "
             f"{note['axis']} ({note['boundary']} ends, electrode gap {gap} um, {row.nodes_per_pixel} nodes per pixel, "
             f"n_z {row.n_z}{note_both}), local-column optics per sample"),
            (f"2D x-z Frank-Oseen director across the row along {note['axis']}, {note['boundary']} ends, gap {gap} um, "
             f"{row.nodes_per_pixel} nodes per pixel, n_z {row.n_z}" + (", saddles both sides" if note_both else "")
             + ", local columns"),
            f"2D x-z Frank-Oseen director across the row along {note['axis']}",
        )

    def described(transition: str) -> str:
        return (
            f"os-optics-lc {__version__} {method}; {transition}; {sx} x {sy} samples per pixel; "
            + ("whole matrix in the (a_t, b_t) frame" if form == "MATRIX" else
               "a-a element relative to the b-b element" + ("" if tile is None else " of its own level"))
            + f"; values on a {TABLE_QUANTUM:.0e} grid"
            + ("" if voltage_step_v is None else f"; off-level voltages on a {decimal_text(voltage_step_v)} V grid")
            + ("" if incident is None else
               f"; incidence polar {decimal_text(incident.polar_deg)} deg, azimuth {decimal_text(incident.azimuth_deg)} "
               "deg")
            + temperature
            + clipped
        )

    # the full description of the transition, else a compact or a minimal one, within the contract's limit
    candidates = [described(t) for t in transitions]
    source = next((c for c in candidates if len(c) <= SOURCE_MAX_CHARS), None)
    if source is None:
        raise ValueError(f"minimal sub-pixel source exceeds {SOURCE_MAX_CHARS} characters")
    return SubpixelSamples(values=values, form=form, oversampling=(sx, sy), wavelength_nm=float(wavelength_nm),
                           pixel_count=(columns, rows), pitch_mm=field.pitch_mm, fill_factor=field.fill_factor,
                           fringing_um=field.fringing_um, voltages_v=field.voltages_v, source=source,
                           levels=field.levels)


@_one_warning_per_call
def to_subpixel_field(
    samples: SubpixelSamples,
    file_name: str,
    *,
    data_kind: str = "INDEPENDENTLY_COMPUTED",
    validate: bool = True,
) -> dict:
    """The ``SubpixelFieldV1`` entry of ``samples`` written as ``file_name`` beside the Project
    (:meth:`SubpixelSamples.write`): wavelength, ``oversampling`` ``[s_x, s_y]``, the file and its SHA-256,
    ``data_kind`` and ``source``. Only an engine contract with sub-pixel fields accepts it (os-optics 0.19 and
    later): it raises :class:`EngineSupportError` otherwise, also with ``validate=False``."""

    _require_subpixel_support()
    payload = {
        "wavelength_nm": decimal_text(samples.wavelength_nm),
        "oversampling": [int(samples.oversampling[0]), int(samples.oversampling[1])],
        "file_name": file_name,
        "sha256": samples.sha256,
        "data_kind": data_kind,
        "source": samples.source,
    }
    if validate:
        payload = _contract().SubpixelFieldV1.model_validate(payload).model_dump(mode="json")
    return payload


def with_subpixel_fields(pattern: dict, fields: Sequence[dict], *, validate: bool = True) -> dict:
    """The ``modulator_pattern`` payload ``pattern`` (``UNIFORM`` or ``FILE``) stating ``fields``
    (:func:`to_subpixel_field` entries, one per wavelength) as its ``subpixel_fields``. Without this call a pattern
    states none, and its payload and every hash stay as before. Raises :class:`EngineSupportError` on an engine
    contract without sub-pixel fields (os-optics older than 0.19), also with ``validate=False``."""

    _require_subpixel_support()
    if not fields:
        raise ValueError("fields holds at least one sub-pixel field (leave the pattern as it is for none)")
    payload = {**pattern, "subpixel_fields": [dict(f) for f in fields]}
    if validate:
        contract = _contract()
        kinds = {"UNIFORM": contract.UniformPatternV1, "FILE": contract.FilePatternV1}
        if payload.get("kind") not in kinds:
            raise ValueError("pattern is a UNIFORM or FILE modulator_pattern payload")
        payload = kinds[payload["kind"]].model_validate(payload).model_dump(mode="json")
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
    os-optics PR #237's contract); ``None`` for the ideal thin element.

    ``oversampling``: ``(s_x, s_y)`` when the field is a sub-pixel field's (``device_plane_field(..., subpixel=...)``):
    every array is then indexed ``[sample row, sample column]`` and ``x_mm`` / ``y_mm`` are the sample centres;
    ``None`` at the pixel centres."""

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
    oversampling: tuple[int, int] | None = None

    @property
    def reflected_power_ratio(self) -> float:
        """Reflected power over the power incident on the pixel array: ``fill_factor * sum |field|^2 / sum
        |incident|^2`` over the pixels, or over the samples of a sub-pixel field (each an equal share of its pixel;
        pixel-sampled powers; at normal incidence). It is the os-optics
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
    subpixel: SubpixelSamples | None = None,
) -> DevicePlaneField:
    """The reflected field at the pixel centres of an ``LCOS_PHASE`` ``ModulatorModelV1`` (instance or payload) showing
    ``gray_pattern`` (``[row][column]``, shape ``(rows, columns)`` = ``(pixel_count[1], pixel_count[0])``; drive levels
    for ``content="LEVELS"``, mapped by the model's response at ``wavelength_nm``, or phases in rad for
    ``"PHASE_RAD"``). ``incident``: a Jones vector ``(E_x, E_y)`` (uniform), a complex array ``(rows, columns, 2)`` at
    the pixel centres, or a callable ``f(x_mm, y_mm) -> (..., 2)`` evaluated on the pixel-centre grid.

    ``subpixel``: the pattern's sub-pixel field at ``wavelength_nm`` (:func:`subpixel_samples`, for this model's grid),
    which takes the place of the pixels' values as in the os-optics ``MODULATOR_FIELD`` analysis: the field is then at
    the sample centres (``[sample row][sample column]``), an incident array is ``(rows s_y, columns s_x, 2)`` and a
    callable is evaluated there, each sample multiplies the modulated component by its a-a element (the orthogonal one
    unmodulated) or maps the field by its matrix, and a sample above passivity (within the contract's ``1e-8``) is
    scaled back to it, as the engine does. An a-a field beside a response that states its matrix is refused, as the
    engine refuses it. The pattern is still checked against the model's response, and a ``LEVELS`` pattern against the
    one the samples state they were computed for (:attr:`SubpixelSamples.levels`): the engine's field entry binds the
    file's bytes, not the pattern, so nothing on the engine side checks that."""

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

    oversampling = None
    if subpixel is not None:
        phase, amp, matrix, x_mm, y_mm = _subpixel_response(model, subpixel, wavelength_nm,
                                                            pattern if content == "LEVELS" else None)
        oversampling = subpixel.oversampling
    shape = phase.shape
    if callable(incident):
        xx, yy = np.meshgrid(x_mm, y_mm)
        jones = np.asarray(incident(xx, yy), dtype=complex)
    else:
        jones = np.asarray(incident, dtype=complex)
    if jones.shape == (2,):
        jones = np.broadcast_to(jones, (*shape, 2))
    if jones.shape != (*shape, 2):
        raise ValueError(f"the incident field is a Jones vector (2,) or an array of shape {(*shape, 2)}")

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
        oversampling=oversampling,
    )


def _subpixel_response(model, samples: SubpixelSamples, wavelength_nm: float, levels: np.ndarray | None):
    """``(phase, amplitude, matrix, x_mm, y_mm)`` per sample of ``samples`` on ``model``'s grid (see
    :func:`device_plane_field`); ``levels``: the ``LEVELS`` pattern shown (``None`` for ``PHASE_RAD``), checked against
    the one the samples state, after the pixel count (samples for another pixel count are named as such)."""

    nx, ny = model.pixel_count
    sx, sy = samples.oversampling
    if tuple(samples.pixel_count) != (nx, ny):
        raise ValueError(f"the sub-pixel field is for {list(samples.pixel_count)} pixels, the model has {[nx, ny]}")
    if levels is not None and samples.levels is not None and not np.array_equal(samples.levels, levels):
        raise ValueError("the sub-pixel field was computed for another level pattern than gray_pattern")
    pitch = [float(Decimal(p)) for p in model.pitch_mm]
    fill = float(Decimal(model.fill_factor))
    # compared as decimal numbers, so a model that spells an equal value otherwise ("0.0080", "8e-3") is accepted
    stated = ([Decimal(decimal_text(p)) for p in samples.pitch_mm], Decimal(decimal_text(samples.fill_factor)))
    if stated != ([Decimal(p) for p in model.pitch_mm], Decimal(model.fill_factor)):
        raise ValueError(f"the sub-pixel field was computed for pitch {[str(p) for p in stated[0]]} mm and fill factor "
                         f"{stated[1]}, the model states {list(model.pitch_mm)} and {model.fill_factor}")
    if Decimal(decimal_text(samples.wavelength_nm)) != Decimal(decimal_text(wavelength_nm)):
        raise ValueError(f"the sub-pixel field is at {samples.wavelength_nm} nm, not {wavelength_nm} nm")
    response = model.response_at(Decimal(decimal_text(wavelength_nm)))
    response_states_matrix = (response is not None and response.kind == "TABLE"
                              and any(getattr(response, name, None) is not None for name in JONES_RESPONSE_FIELDS))
    grid = (ny * sy, nx * sx)
    values = np.asarray(samples.values, dtype=complex)
    if samples.form == "AA":
        if values.shape != grid:
            raise ValueError(f"an a-a sub-pixel field has shape {grid}, not {values.shape}")
        if response_states_matrix:
            raise ValueError("an a-a sub-pixel field beside a response that states its reflection matrix: give the whole "
                             "matrix of each sample (subpixel_samples(..., coupling='include'))")
        modulus = np.abs(values)
        aa = np.where(modulus > 1.0, values / np.maximum(modulus, 1.0), values)
        matrix = None
    elif samples.form == "MATRIX":
        if values.shape != (*grid, 2, 2):
            raise ValueError(f"a whole-matrix sub-pixel field has shape {(*grid, 2, 2)}, not {values.shape}")
        gain = np.linalg.svd(values, compute_uv=False)[..., 0]
        matrix = values * np.where(gain > 1.0, 1.0 / np.maximum(gain, 1.0), 1.0)[..., None, None]
        aa = matrix[..., 0, 0]
    else:
        raise ValueError("a sub-pixel field's form is 'AA' or 'MATRIX'")
    x_mm, y_mm = sample_centres_mm((nx, ny), pitch, fill, (sx, sy))
    return np.angle(aa), np.abs(aa), matrix, x_mm, y_mm


__all__ = [
    "DevicePlaneField",
    "EngineSupportError",
    "JONES_RESPONSE_FIELDS",
    "OMIT_TWIST_TOL",
    "SUBPIXEL_CONTRACT",
    "SubpixelSamples",
    "decimal_text",
    "device_plane_field",
    "missing_jones_fields",
    "missing_subpixel_support",
    "npy_v1_bytes",
    "pixel_centres_mm",
    "quantized_text",
    "sample_centres_mm",
    "subpixel_samples",
    "to_modulator_model",
    "to_phase_response",
    "to_subpixel_field",
    "with_subpixel_fields",
]
