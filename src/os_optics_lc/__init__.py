"""os-optics-lc: liquid-crystal cell physics for reflective phase modulators (LCOS).

* :mod:`~os_optics_lc.cell`: :class:`Material`, :class:`Cell`, :class:`Layer`, :class:`Mirror`, :class:`DriveMap`
  (declared inputs).
* :func:`solve_director`: 1D Frank-Oseen director of an untwisted ECB / VA cell with the self-consistent field.
* :func:`reflect`: polarized reflective round trip (Jones at normal incidence, own Berreman 4x4 at polar angles up
  to 80 deg, short of total internal reflection in the stack).
* :func:`lookup_table` / :func:`pattern_field`: per-level responses and pixel-pattern fields (local 1D approximation).
* :func:`subpixel_field`: a pattern's reflection sampled finer than one pixel, with a declared inter-pixel transition
  (a Gaussian smoothing of the RMS voltage) and the local 1D response at each sample, or (opt-in, :class:`Director2D`)
  the transition solved by :func:`solve_director_row`: the 2D x-z director and self-consistent field of a row of
  pixels (lateral elasticity and fringing), with local-column optics (:func:`row_response`); from it (opt-in,
  :mod:`~os_optics_lc.crosstalk`) a step's cross-talk kernel and smoothing length (:func:`step_crosstalk`) and a
  periodic row's diffraction efficiency against a target (:func:`pattern_efficiency`); or (opt-in,
  :class:`Director3D`) by :func:`solve_director_tile`: the 3D x-y-z director (tilt and azimuth free) and field of a
  doubly periodic tile of pixels, for patterns that vary along both axes (:func:`tile_response` for its columns;
  :func:`tile_efficiency` for its 2D orders against a target, beside the local 1D answer, :mod:`~os_optics_lc.crosstalk3d`).
* :func:`phase_only_fidelity`: how well the os-optics phase-only ``MODULATOR`` model represents a computed table;
  :func:`engine_reflection_matrix`: a table's whole per-level reflection matrix in the engine's ``(a_t, b_t)`` frame.
* :class:`Thermal`, :func:`at_temperature`, :func:`temperature_sensitivity`: a declared linear thermal model and the
  phase-versus-temperature slope per level.
* :func:`fit_stroke`: birefringence dispersion and/or gap from full-stroke phases at several wavelengths.
* :func:`fit_cell` / :func:`table_uncertainty`: a cell, its material and its drive calibrated to measured level curves
  (:class:`PhaseCurve`), with what the data constrain, and the fit's uncertainty carried to a table's entries.
* :mod:`~os_optics_lc.temporal` (opt-in): :class:`Waveform` / :class:`WaveformDrive` (PWM, bit planes),
  :func:`director_dynamics` (the director's transient), :func:`temporal_response` / :func:`temporal_table` (the periodic
  steady state: time-resolved phase, frame-mean reflection, phase flicker), :func:`relaxation_time_s`.
* :mod:`os_optics_lc.engine` (optional, needs os-optics): os-optics ``MODULATOR`` response tables and device-plane fields.

Conventions follow the os-optics ``MODULATOR`` model: device frame with +Z the outward normal of the active face,
time dependence ``exp(-i omega t)`` (a longer optical path is a positive phase), Jones vectors ``(E_x, E_y)`` in the
device frame, fields normalized to an ideal mirror at the reference plane.
"""

from ._version import __version__
from .calibrate import CellCalibration, PhaseCurve, TableUncertainty, fit_cell, table_uncertainty
from .cell import (EPSILON_0, Cauchy, Cell, DriveMap, Layer, Material, Mirror, MirrorDispersionWarning,
                   freedericksz_threshold_v)
from .device import LookupTable, PatternField, PhaseBranchWarning, lookup_table, pattern_field
from .fidelity import PhaseOnlyFidelity, engine_frame, engine_reflection_matrix, phase_only_fidelity
from .director import DirectorProfile, discrete_threshold_v, solve_director
from .director2d import Director2D, RowDirector, RowResponse, UnresolvedGapWarning, row_response, solve_director_row
from .director3d import Director3D, TileDirector, TileResponse, solve_director_tile, tile_response
from .crosstalk import (EdgeTransition, PatternEfficiency, StepCrosstalk, pattern_efficiency, step_crosstalk,
                        voltage_step_crosstalk)
from .crosstalk3d import TileEfficiency, tile_efficiency
from .fit import StrokeFit, fit_stroke
from .subpixel import SubpixelField, subpixel_field
from .optics import Incident, ReflectionResult, reflect
from .temporal import (DirectorTrajectory, TemporalResponse, TemporalTable, Waveform, WaveformDrive,
                       director_dynamics, relaxation_time_s, temporal_response, temporal_table)
from .thermal import TemperatureSensitivity, Thermal, at_temperature, temperature_sensitivity

__all__ = [
    "EPSILON_0",
    "Cauchy",
    "Cell",
    "CellCalibration",
    "Director2D",
    "Director3D",
    "DirectorProfile",
    "DirectorTrajectory",
    "DriveMap",
    "EdgeTransition",
    "Incident",
    "Layer",
    "LookupTable",
    "Material",
    "Mirror",
    "MirrorDispersionWarning",
    "PatternEfficiency",
    "PatternField",
    "PhaseBranchWarning",
    "PhaseCurve",
    "PhaseOnlyFidelity",
    "ReflectionResult",
    "RowDirector",
    "RowResponse",
    "StepCrosstalk",
    "StrokeFit",
    "SubpixelField",
    "TableUncertainty",
    "TemperatureSensitivity",
    "TemporalResponse",
    "TemporalTable",
    "Thermal",
    "TileDirector",
    "TileEfficiency",
    "TileResponse",
    "UnresolvedGapWarning",
    "Waveform",
    "WaveformDrive",
    "__version__",
    "at_temperature",
    "director_dynamics",
    "discrete_threshold_v",
    "engine_frame",
    "engine_reflection_matrix",
    "fit_cell",
    "fit_stroke",
    "freedericksz_threshold_v",
    "lookup_table",
    "pattern_efficiency",
    "pattern_field",
    "phase_only_fidelity",
    "reflect",
    "relaxation_time_s",
    "row_response",
    "solve_director",
    "solve_director_row",
    "solve_director_tile",
    "step_crosstalk",
    "subpixel_field",
    "table_uncertainty",
    "temperature_sensitivity",
    "temporal_response",
    "temporal_table",
    "tile_efficiency",
    "tile_response",
    "voltage_step_crosstalk",
]
