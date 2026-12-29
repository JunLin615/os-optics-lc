"""Library vs engine equivalence through the engine's normal entry points.

Each test builds an os-optics Project the way a user does: a Gaussian source, an observation plane and a declared
``MODULATOR`` model (``optical_models`` + a ``custom_part`` component) whose ``LCOS_PHASE`` phase response this library
generated (:func:`os_optics_lc.engine.to_modulator_model`), showing a ``FILE`` pattern (a ``.npy`` array of drive levels
beside the Project, bound by its SHA-256). The Project is run (``run_optical_project`` with a run directory), the run is
reopened (``load_run``) and analysed (``RunResults.modulator_field``, analysis ``MODULATOR_FIELD``).

1. **Direct library vs adapter vs engine** (``DEVICE_PLANE``): the reflected field at the pixel centres of a uniform gray
   and of a blazed grating with a marker pixel, from the library directly (:func:`os_optics_lc.pattern_field`, its own
   per-level reflection), from the adapter (:func:`os_optics_lc.engine.device_plane_field` on the model) and from the
   engine. How the two sides are matched:

   * **Reference plane and sampling.** Both give the field on the active face (``z = 0`` of the device frame) at the
     pixel centres, ``x = (c - (Nx - 1) / 2) pitch``, ``y = ((Ny - 1) / 2 - r) pitch`` (row 0 at +Y). The engine reports
     the illuminated region (``roi_beam_radii`` beam radii around the beam) with the original ``rows`` / ``columns``
     indices; the library fields are indexed with them.
   * **Incident field.** Both engines normalize the TEM00 beam by the power of its centre samples on the region
     (pixel area ``pitch^2``). The pinned engine uses these samples directly. With aperture integration, DEVICE_PLANE
     evaluates the retained aperture expansion at each centre. We compute that projection independently for the
     Project's Gaussian (``_incident``, waist on the device, normal incidence) and supply the same field to the
     library and adapter, polarized along device X.
   * **Phase and polarization.** ``exp(-i omega t)``; Jones vectors ``(E_x, E_y)`` in the device frame; the modulated
     axis ``a`` at the cell's alignment azimuth (30 deg: the x-polarized beam has both components). The tables are
     referenced to the orthogonal axis (``to_phase_response`` default), and the direct library field uses
     ``phase_reference="ORTHOGONAL"``: the engine reflects the orthogonal axis with phase 0.
   * **Reflectance.** The engine's device-plane field is relative (it never includes the reflectance); the library's
     includes ``sqrt(mirror_reflectance)``. The engine field times ``sqrt(reflectance)`` is compared.
   * **Fill factor.** It sets the active aperture width (``pitch sqrt(fill)``) and multiplies the power ratio once.
     The engine with aperture integration weights local efficiencies by mean aperture irradiance, the adapter by
     sample irradiance. These give the same ratio for the lossless phase patterns, even when the fields differ.

   Tolerance: the engine's document rounds a map to ``1e-9`` of its largest value and scalars to 12 significant digits,
   the tables are written on a ``1e-9`` grid (a pixel's field moves by at most ``5e-10``) and the direct library field
   solves the director independently: fields agree within ``5e-9`` of the largest field value (direct vs adapter within
   ``1e-9``), powers within ``1e-9`` relative.

2. **Engine ``TABLE`` path vs its native ``LINEAR`` path, in an ideal limit.** An ideal cell (a perfect mirror, an
   index-matched cover: no interface reflection, the lossless normal-incidence Jones round trip, local 1D pixels: ideal
   phase steps) driven through a drive table that this library calibrates on its *own* retardance so that the phase is
   the linear one, ``-2 pi g / 8`` (falling with the level, as in an ECB cell). That the table then holds these phases
   is true by construction, for any director or optics model: it checks the calibration and the table's ``1e-9`` grid,
   not the library's physics. What this section shows is on the engine side: the run with the library's ``TABLE``
   response and the same run with the engine's native ``LINEAR`` response (``stroke_rad = -2 pi``, 8 levels) give the
   same ``FOURIER_LENS`` maps (irradiance and complex field) and ``ORDERS`` table, and an independent numpy plane-wave
   array factor puts the grating's light where the engine does. The library's own analytic limits are tested without
   calibration elsewhere: the undeformed retarder and the closed-form oblique slab (``test_optics.py``), and an
   undeformed cell's engine table against ``2 k0 delta_n(lambda) d`` at several wavelengths (``test_engine.py``).

The tests skip when the installed os-optics has no ``MODULATOR_FIELD`` analysis (os-optics before 0.15).
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from os_optics_lc import Cell, Director2D, Director3D, DriveMap, Layer, lookup_table, pattern_field, reflect
from os_optics_lc.engine import (
    device_plane_field,
    pixel_centres_mm,
    subpixel_samples,
    to_modulator_model,
    to_phase_response,
    to_subpixel_field,
    with_subpixel_fields,
)
from os_optics_lc.subpixel import sample_centres_mm, subpixel_field

from conftest import engine_jones, engine_subpixel, positive_material


def _missing_field_analysis() -> str | None:
    try:
        kernel = importlib.import_module("os_optics.results.modulator_field")
        results = importlib.import_module("os_optics.results")
    except ImportError:
        return "os-optics with the MODULATOR_FIELD analysis (0.15 and later) is not installed"
    if getattr(kernel, "MODULATOR_FIELD_ANALYSIS", None) != "MODULATOR_FIELD" or not hasattr(results.RunResults, "modulator_field"):
        return "the installed os-optics has no MODULATOR_FIELD analysis (RunResults.modulator_field)"
    return None


MISSING = _missing_field_analysis()
pytestmark = [pytest.mark.engine, pytest.mark.skipif(MISSING is not None, reason=MISSING or "")]

WAVELENGTH_NM = 532.0
PIXELS = (256, 128)  # [columns, rows]
PITCH_MM = 0.008
FILL = 0.93
WAIST_MM = 0.15
BEAM_XY_MM = (0.1, -0.05)  # off centre, so the region's indices are not symmetric
POWER_W = 0.001
SOURCE_JONES = np.array([1.0, 0.0])  # the source's linear polarization at 0 deg: along device +X
#: A marker pixel (row, column) inside the illuminated region: x = 0.18 mm, y = 0.028 mm.
MARKER = (60, 150)
#: Field agreement, as a share of the largest field value (the document's map rounding, 1e-9, and the director solves).
FIELD_TOLERANCE = 5e-9
#: Field agreement through a stated reflection matrix (the engine's closed-form singular value near unitary matrices:
#: ``test_included_reflection_matrix_fields_agree_with_the_engine``).
JONES_FIELD_TOLERANCE = 2e-8
#: Power agreement, relative (the document's 12 significant digits).
POWER_TOLERANCE = 1e-9
FRAME = {"origin": "REFLECTING_FACE_CENTER", "optical_axis": "+Z", "nominal_propagation": "REFLECTED_ABOUT_+Z",
         "reference_axis": "FACE_NORMAL", "symmetry": "NONE"}


@pytest.fixture(scope="module", autouse=True)
def _private_catalog_store(tmp_path_factory):
    # The Projects use no catalog product: an empty private store keeps the runs off the user's catalog store.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OPENSCI_CATALOG_DIR", str(tmp_path_factory.mktemp("catalog_store")))
        yield


def _npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _run(directory, model: dict, pattern: np.ndarray, subpixel=None):
    """Save the Project with ``model`` showing the ``LEVELS`` array ``pattern`` (a ``.npy`` file beside it), run it into
    ``directory / "RUN"`` and reopen the run (verified). ``subpixel``: a :class:`~os_optics_lc.engine.SubpixelSamples`
    the pattern states as its sub-pixel field (``field.npy`` beside the Project; an engine with os-optics PR #237)."""

    from os_optics.local import run_optical_project
    from os_optics.results import load_run

    directory.mkdir(parents=True, exist_ok=True)
    data = _npy(pattern)
    (directory / "pattern.npy").write_bytes(data)
    shown = {"kind": "FILE", "content": "LEVELS", "file_name": "pattern.npy", "sha256": hashlib.sha256(data).hexdigest()}
    if subpixel is not None:
        subpixel.write(directory / "field.npy")
        shown = with_subpixel_fields(shown, [to_subpixel_field(subpixel, "field.npy")])
    project = {
        "schema": "opensci.project", "project_schema_version": "2.0", "environment": {"pressure_pa": "0"},
        "components": [
            {"instance_id": "SRC", "optical_role": "source",
             "custom_part": {"custom_part_key": "laser", "description": "A 532 nm Gaussian laser."},
             "nominal_pose": {"position_mm": [BEAM_XY_MM[0], BEAM_XY_MM[1], 100.0], "quaternion_wxyz": [0.0, 1.0, 0.0, 0.0]},
             "source_model": {"model_kind": "GAUSSIAN_BEAM", "wavelength_nm": WAVELENGTH_NM, "power_w": POWER_W,
                              "waist_radius_mm": WAIST_MM, "waist_position_mm": 100.0, "m2": 1.0,
                              "polarization": {"kind": "LINEAR", "angle_deg": 0.0}}},
            {"instance_id": "M", "optical_role": "other_optical",
             "custom_part": {"custom_part_key": "lc-slm", "description": "LCOS phase SLM with an os-optics-lc response."},
             "nominal_pose": {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
             "optical_model_id": "lc",
             "modulator_pattern": shown},
        ],
        "observations": [{"observation_id": "OUT", "pose": {"position_mm": [0.0, 0.0, 150.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
                          "aperture": {"shape": "circle", "radius_mm": 50.0}}],
        "targets": [],
        "optical_models": [{"model_id": "lc", "display_name": "LCOS phase SLM (os-optics-lc)", "model": model, "frame": FRAME}],
    }
    path = directory / "project.json"
    path.write_text(json.dumps(project), encoding="utf-8")
    run = run_optical_project(path, output_dir=directory / "RUN")
    assert run.engine_input_hash
    results = load_run(directory / "RUN", verify=True)
    assert results.integrity_problems == ()
    return results


def _analyse(results, request: dict) -> dict:
    return results.modulator_field("M", request).model_dump(mode="json")


def _complex(entry: dict) -> np.ndarray:
    return np.asarray(entry["re"]) + 1j * np.asarray(entry["im"])


def _quantity(doc: dict, quantity_id: str) -> dict:
    return next(q for q in doc["quantities"] if q["quantity_id"] == quantity_id)


def _incident(x_mm, y_mm, oversampling=(1, 1)):
    """Return the incident Jones field on a mesh, normalized on the specified region's centre samples."""

    kernel = importlib.import_module("os_optics.results.modulator_field")

    sx, sy = oversampling
    dx, dy = x_mm - BEAM_XY_MM[0], y_mm - BEAM_XY_MM[1]
    power = np.sum(np.exp(-2 * (dx / WAIST_MM)**2)) * np.sum(np.exp(-2 * (dy / WAIST_MM)**2))
    norm = math.sqrt(float(power) * PITCH_MM**2 / (sx * sy))

    # Both builds report 0.19.0. Only the integrating engine specifies an aperture moment tolerance.
    if not hasattr(kernel, "APERTURE_MOMENT_RTOL"):
        def point_samples(x, y):
            r2 = (x - BEAM_XY_MM[0])**2 + (y - BEAM_XY_MM[1])**2
            return (np.exp(-r2 / WAIST_MM**2) / norm)[..., None] * SOURCE_JONES

        return point_samples

    # For both grids here the least total degree meeting the 1e-10 power criterion is two. At the centre
    # all odd terms vanish, leaving (0,0), (2,0), (0,2). The Gaussian separates, so integrate each axis
    # independently. P2's contribution at zero is 5 P2(0) P2(t) = 5 (1 - 3t²) / 4 in the aperture mean.
    nodes, weights = np.polynomial.legendre.leggauss(10)

    def axis(offset, samples):
        half = PITCH_MM * math.sqrt(FILL) / (2 * samples)
        values = np.exp(-((offset[:, None] + half * nodes) / WAIST_MM)**2)
        return values @ (weights / 2), values @ (weights * 5 * (1 - 3 * nodes**2) / 8)

    def projected(x, y):
        x0, x2 = axis(x[0] - BEAM_XY_MM[0], sx)
        y0, y2 = axis(y[:, 0] - BEAM_XY_MM[1], sy)
        envelope = np.outer(y0, x0) + np.outer(y0, x2) + np.outer(y2, x0)
        return (envelope / norm)[..., None] * SOURCE_JONES

    return projected


# ------------------------------------------------------------------------------------------------ 1. direct vs adapter vs engine


@pytest.fixture(scope="module")
def lc_cell() -> Cell:
    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0,
                mirror_reflectance=0.9)


@pytest.fixture(scope="module")
def drive16() -> DriveMap:
    return DriveMap.linear(16, 0.0, 5.0)


def _pattern(kind: str) -> np.ndarray:
    columns, rows = PIXELS
    if kind == "uniform_gray":
        return np.full((rows, columns), 11, dtype=np.int16)
    pattern = np.tile((np.arange(columns) % 8) * 2, (rows, 1)).astype(np.int16)  # levels rising along +X, period 8
    pattern[MARKER] = 15
    return pattern


@pytest.mark.parametrize("kind", ["uniform_gray", "phase_grating"])
def test_direct_library_adapter_and_engine_device_plane_fields_agree(tmp_path, lc_cell, drive16, kind):
    pattern = _pattern(kind)
    model = to_modulator_model(lc_cell, drive16, [WAVELENGTH_NM], pixel_count=PIXELS, pitch_mm=(PITCH_MM, PITCH_MM),
                               fill_factor=FILL)
    response = model["phase_responses"][0]
    assert response == to_phase_response(lc_cell, drive16, WAVELENGTH_NM)  # the table at the run wavelength
    results = _run(tmp_path, model, pattern)
    doc = _analyse(results, {"output": {"kind": "DEVICE_PLANE"}})
    plane = doc["arrays"]["device_plane"]

    # Same pixel indexing: the engine's region keeps the original indices, centred where the adapter centres them.
    rows, columns = np.asarray(plane["rows"]), np.asarray(plane["columns"])
    x_all, y_all = pixel_centres_mm(PIXELS, (PITCH_MM, PITCH_MM))
    # (the document rounds an array to 1e-9 of its largest value: here 0.5 pm on positions of tenths of a mm)
    assert np.max(np.abs(np.asarray(plane["x_mm"]) - x_all[columns])) <= 1e-9 * float(np.max(np.abs(x_all[columns])))
    assert np.max(np.abs(np.asarray(plane["y_mm"]) - y_all[rows])) <= 1e-9 * float(np.max(np.abs(y_all[rows])))
    assert rows[0] > 0 and columns[0] > 0 and rows[-1] < PIXELS[1] - 1 and columns[-1] < PIXELS[0] - 1  # (a true crop)
    region = np.ix_(rows, columns)

    beam = _incident(x_all[columns], y_all[rows])
    incident = beam(*np.meshgrid(x_all[columns], y_all[rows]))

    direct = pattern_field(lc_cell, drive16, pattern[region], incident, WAVELENGTH_NM, phase_reference="ORTHOGONAL").field
    adapter = device_plane_field(model, pattern, beam, WAVELENGTH_NM)
    reflectance = float(model["reflectance"])
    engine = np.stack([_complex(plane["field_x"])[0], _complex(plane["field_y"])[0]], axis=-1) * math.sqrt(reflectance)

    scale = float(np.max(np.abs(direct)))
    assert np.max(np.abs(adapter.field[region] - direct)) <= 1e-9 * scale  # the tables' 1e-9 grid: at most 5e-10
    assert np.max(np.abs(engine - adapter.field[region])) <= FIELD_TOLERANCE * scale
    assert np.max(np.abs(engine - direct)) <= FIELD_TOLERANCE * scale
    # the modulated-axis component alone (the engine's field_a, on the cell's alignment direction)
    angle = math.radians(lc_cell.alignment_azimuth_deg)
    axis_a = np.array([math.cos(angle), math.sin(angle)])
    engine_a = _complex(plane["field_a"])[0] * math.sqrt(reflectance)
    assert np.max(np.abs(engine_a - adapter.field[region] @ axis_a)) <= FIELD_TOLERANCE * scale

    # The per-pixel response the engine applied is the table's, pixel for pixel (phase sign and row orientation).
    phases = np.asarray(plane["phase_rad"])
    assert np.max(np.abs(phases - adapter.phase_rad[region])) <= 1e-8 * float(np.max(np.abs(phases)))
    assert np.allclose(plane["amplitude"], adapter.amplitude[region], rtol=0, atol=1e-9)
    if kind == "phase_grating":
        marker_phase = lookup_table(lc_cell, drive16, WAVELENGTH_NM, levels=[15]).retardance_rad[0]
        local = (int(np.searchsorted(rows, MARKER[0])), int(np.searchsorted(columns, MARKER[1])))
        assert (rows[local[0]], columns[local[1]]) == MARKER
        assert phases[local] == pytest.approx(marker_phase, abs=1e-8 * float(np.max(np.abs(phases))))
        assert x_all[MARKER[1]] == pytest.approx(0.18) and y_all[MARKER[0]] == pytest.approx(0.028)

    # Power normalization: reflected / incident power on the array, fill factor and reflectance counted once.
    delivered = _quantity(doc, "delivered_relative_power")
    incident_power = _quantity(doc, "incident_power_on_array_W")
    delivered_power = _quantity(doc, "delivered_power_W")
    assert delivered["state"] == incident_power["state"] == delivered_power["state"] == "KNOWN"
    ratio = adapter.reflected_power_ratio
    direct_ratio = FILL * float(np.sum(np.abs(direct) ** 2)) / float(np.sum(np.abs(incident) ** 2))
    assert ratio == pytest.approx(direct_ratio, rel=POWER_TOLERANCE)
    assert ratio == pytest.approx(delivered["value"] * reflectance, rel=POWER_TOLERANCE)
    assert ratio == pytest.approx(delivered_power["value"] / incident_power["value"], rel=POWER_TOLERANCE)
    assert incident_power["value"] == pytest.approx(POWER_W, rel=1e-6)  # (the region holds the beam)


@engine_jones
@pytest.mark.parametrize("table_polar_deg", [0.0, 20.0])
def test_included_reflection_matrix_fields_agree_with_the_engine(tmp_path, drive16, table_polar_deg):
    # coupling="include" (#27) on an engine contract that carries the whole matrix (os-optics PR #237). The beam
    # arrives at normal incidence; the table is the normal-incidence one (diagonal: the b-b element's amplitude and
    # phase relative to the ideal mirror) or one computed at 20 deg off the director plane (coupling elements of about
    # 1e-2, which the engine applies as stated). The engine's field is the adapter's, which applies the same matrices;
    # with the normal-incidence table both are the library's own field with its common phase (phase reference
    # MIRROR), the field coupling="omit" gives only up to the factor exp(i orthogonal_phase_rad) per level.
    # A perfect mirror (a Berreman stack over a lossy one overshoots sqrt(R_m): refused) under an absorbing cover (the
    # b-b element below 1).
    # Tolerance: the engine scales a level whose largest singular value it finds above 1 back to 1 (the contract allows
    # 1e-8 for the table grid), and its closed form of that value, (F + sqrt(F^2 - 4 |det|^2)) / 2, loses half the
    # digits where the two singular values nearly agree (a near-unitary matrix): it scales such levels by up to about
    # 1e-8 more than an SVD does. The adapter takes the SVD, so the two agree within JONES_FIELD_TOLERANCE.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0,
                cover_layers=(Layer(1.6, 0.3, extinction=0.005),))
    model = to_modulator_model(cell, drive16, [WAVELENGTH_NM], pixel_count=PIXELS, pitch_mm=(PITCH_MM, PITCH_MM),
                               fill_factor=FILL, method="berreman", polar_deg=table_polar_deg, azimuth_deg=75.0,
                               coupling="include")
    response = model["phase_responses"][0]
    coupling = max(float(v) for v in response["coupling_ab_amplitude"] + response["coupling_ba_amplitude"])
    assert (coupling == 0.0) if table_polar_deg == 0 else (coupling > 1e-3)
    pattern = _pattern("phase_grating")
    results = _run(tmp_path, model, pattern)
    doc = _analyse(results, {"output": {"kind": "DEVICE_PLANE"}})
    plane = doc["arrays"]["device_plane"]
    rows, columns = np.asarray(plane["rows"]), np.asarray(plane["columns"])
    region = np.ix_(rows, columns)
    x_all, y_all = pixel_centres_mm(PIXELS, (PITCH_MM, PITCH_MM))
    beam = _incident(x_all[columns], y_all[rows])
    incident = beam(*np.meshgrid(x_all[columns], y_all[rows]))

    adapter = device_plane_field(model, pattern, beam, WAVELENGTH_NM)
    assert adapter.matrix is not None
    reflectance = float(model["reflectance"])
    engine = np.stack([_complex(plane["field_x"])[0], _complex(plane["field_y"])[0]], axis=-1) * math.sqrt(reflectance)
    scale = float(np.max(np.abs(adapter.field[region])))
    assert np.max(np.abs(engine - adapter.field[region])) <= JONES_FIELD_TOLERANCE * scale
    if table_polar_deg == 0:
        direct = pattern_field(cell, drive16, pattern[region], incident, WAVELENGTH_NM, phase_reference="MIRROR",
                               method="berreman").field
        assert np.max(np.abs(adapter.field[region] - direct)) <= 3e-9 * scale
        assert np.max(np.abs(engine - direct)) <= JONES_FIELD_TOLERANCE * scale
    delivered = _quantity(doc, "delivered_relative_power")
    assert delivered["state"] == "KNOWN"  # (a stated polarization through a stated matrix)
    assert adapter.reflected_power_ratio == pytest.approx(delivered["value"] * reflectance, rel=2 * JONES_FIELD_TOLERANCE)


# ------------------------------------------------------------------------------------------------ 1b. sub-pixel field (#10)

#: Samples per pixel ``(s_x, s_y)`` and the declared transition width (um) of the sub-pixel runs.
OVERSAMPLING = (4, 2)
FRINGING_UM = 1.5


def _sample_region(plane: dict, oversampling: tuple[int, int]):
    """Indices and incident field on the engine's region, the beam callable and the full sample axes."""

    sx, sy = oversampling
    rows, columns = np.asarray(plane["rows"]), np.asarray(plane["columns"])
    sample_rows = (rows[:, None] * sy + np.arange(sy)[None, :]).ravel()
    sample_columns = (columns[:, None] * sx + np.arange(sx)[None, :]).ravel()
    x_all, y_all = sample_centres_mm(PIXELS, (PITCH_MM, PITCH_MM), FILL, oversampling)
    x, y = x_all[sample_columns], y_all[sample_rows]
    beam = _incident(x, y, oversampling)
    return np.ix_(sample_rows, sample_columns), beam(*np.meshgrid(x, y)), beam, (x_all, y_all)


@engine_subpixel
def test_subpixel_field_device_plane_agrees_with_the_engine(tmp_path, lc_cell, drive16, evidence):
    # The blazed grating with its marker shown with a sub-pixel field (4 x 2 samples per pixel, a 1.5 um transition):
    # the engine's DEVICE_PLANE (os-optics PR #237) reports the field at the samples, from the beam sampled there and
    # each sample's a-a element. It equals the adapter's (device_plane_field with the samples) and the library's own
    # (subpixel_field, its own solves; ORTHOGONAL reference) within the maps' and the grids' rounding, and the powers
    # agree as in the per-pixel test. The figures go to the evidence file with the engine's revision (conftest.py).
    pattern = _pattern("phase_grating")
    model = to_modulator_model(lc_cell, drive16, [WAVELENGTH_NM], pixel_count=PIXELS, pitch_mm=(PITCH_MM, PITCH_MM),
                               fill_factor=FILL)
    samples = subpixel_samples(lc_cell, drive16, pattern, WAVELENGTH_NM, pitch_mm=(PITCH_MM, PITCH_MM), fill_factor=FILL,
                               oversampling=OVERSAMPLING, fringing_um=FRINGING_UM)
    results = _run(tmp_path, model, pattern, subpixel=samples)
    doc = _analyse(results, {"output": {"kind": "DEVICE_PLANE"}})
    plane = doc["arrays"]["device_plane"]
    region, incident, beam, (x_all, y_all) = _sample_region(plane, OVERSAMPLING)
    stated = doc["arrays"]["summary"]["subpixel_field"]
    assert stated["form"] == "AA" and stated["oversampling"] == list(OVERSAMPLING) and stated["sha256"] == samples.sha256
    assert stated["pixel_mean_rms_difference"] > 1e-3  # the transition moved the pixels' mean a-a elements
    # the engine's sample positions are the library's
    x_mm, y_mm = np.asarray(plane["x_mm"]), np.asarray(plane["y_mm"])
    assert np.max(np.abs(x_mm - x_all[region[1].ravel()])) <= 1e-9 * float(np.max(np.abs(x_mm)))
    assert np.max(np.abs(y_mm - y_all[region[0].ravel()])) <= 1e-9 * float(np.max(np.abs(y_mm)))
    # the a-a elements it applied are the file's (the map rounding: 1e-9 of the largest)
    applied = float(np.max(np.abs(_complex(plane["subpixel_aa"]) - samples.values[region])))
    evidence("a-a elements applied vs the file's (absolute)", applied, 2e-9)
    assert applied <= 2e-9

    adapter = device_plane_field(model, pattern, beam, WAVELENGTH_NM, subpixel=samples)
    direct = subpixel_field(lc_cell, drive16, pattern, WAVELENGTH_NM, pitch_mm=(PITCH_MM, PITCH_MM), fill_factor=FILL,
                            oversampling=OVERSAMPLING, fringing_um=FRINGING_UM)
    reflectance = float(model["reflectance"])
    engine = np.stack([_complex(plane["field_x"])[0], _complex(plane["field_y"])[0]], axis=-1) * math.sqrt(reflectance)
    library = direct.reflected(np.broadcast_to(SOURCE_JONES, (*direct.index.shape, 2)), "ORTHOGONAL")[region]
    library = library * (incident[..., :1] / SOURCE_JONES[0])  # the beam's envelope at the samples
    scale = float(np.max(np.abs(library)))
    differences = {  # of the largest field value
        "adapter vs library field": (float(np.max(np.abs(adapter.field[region] - library))) / scale, 1e-9),
        "engine vs adapter field": (float(np.max(np.abs(engine - adapter.field[region]))) / scale, FIELD_TOLERANCE),
        "engine vs library field": (float(np.max(np.abs(engine - library))) / scale, FIELD_TOLERANCE),
    }
    for what, (value, bound) in differences.items():
        evidence(what + " (of the largest field value)", value, bound)
    for value, bound in differences.values():
        assert value <= bound  # (adapter vs library: the samples' 1e-9 grid)
    # the field is not the per-pixel one held over each pixel: the transition shows at the samples
    per_pixel = device_plane_field(model, pattern, (1.0, 0.0), WAVELENGTH_NM).field
    held = np.repeat(np.repeat(per_pixel, OVERSAMPLING[1], axis=0), OVERSAMPLING[0], axis=1)[region]
    assert np.max(np.abs(adapter.field[region] / (incident[..., :1] / SOURCE_JONES[0]) - held)) > 0.1

    delivered = _quantity(doc, "delivered_relative_power")
    assert delivered["state"] == "KNOWN"
    power = abs(adapter.reflected_power_ratio / (delivered["value"] * reflectance) - 1)
    evidence("adapter vs engine reflected power (relative)", power, POWER_TOLERANCE)
    assert adapter.reflected_power_ratio == pytest.approx(delivered["value"] * reflectance, rel=POWER_TOLERANCE)


@engine_subpixel
def test_the_engine_binds_the_subpixel_file_by_its_sha256(tmp_path, lc_cell, drive16):
    from os_optics.local import run_optical_project
    from os_optics.local.errors import LocalRunError

    pattern = _pattern("uniform_gray")
    model = to_modulator_model(lc_cell, drive16, [WAVELENGTH_NM], pixel_count=PIXELS, pitch_mm=(PITCH_MM, PITCH_MM),
                               fill_factor=FILL)
    samples = subpixel_samples(lc_cell, drive16, pattern, WAVELENGTH_NM, pitch_mm=(PITCH_MM, PITCH_MM), fill_factor=FILL,
                               oversampling=(2, 2), fringing_um=FRINGING_UM)
    results = _run(tmp_path, model, pattern, subpixel=samples)
    assert (tmp_path / "RUN" / "field.npy").read_bytes() == samples.npy_bytes()  # the run copies the bound file
    assert results.integrity_problems == ()
    # a uniform pattern has no transition: the engine's samples are the per-pixel element on every sample
    plane = _analyse(results, {"output": {"kind": "DEVICE_PLANE"}})["arrays"]["device_plane"]
    table = to_phase_response(lc_cell, drive16, WAVELENGTH_NM)
    level = float(table["amplitude"][11]) * np.exp(1j * float(table["phase_rad"][11]))
    assert np.max(np.abs(_complex(plane["subpixel_aa"]) - level)) <= 2e-9
    # other bytes under the same name: refused
    (tmp_path / "field.npy").write_bytes(samples.npy_bytes()[:-16] + np.zeros(1, dtype="<c16").tobytes())
    with pytest.raises(LocalRunError, match="SHA-256"):
        run_optical_project(tmp_path / "project.json", output_dir=tmp_path / "RUN2")


@engine_jones
@engine_subpixel
def test_a_whole_matrix_subpixel_field_agrees_with_the_engine(tmp_path, drive16, evidence):
    # coupling="include": the response states each level's matrix, so the samples state each sample's whole matrix
    # (the engine refuses an a-a field there). An absorbing cover lowers the b-b element below 1.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=30.0,
                cover_layers=(Layer(1.6, 0.3, extinction=0.005),))
    grid = dict(pitch_mm=(PITCH_MM, PITCH_MM), fill_factor=FILL)
    model = to_modulator_model(cell, drive16, [WAVELENGTH_NM], pixel_count=PIXELS, method="berreman", coupling="include",
                               **grid)
    pattern = _pattern("phase_grating")
    samples = subpixel_samples(cell, drive16, pattern, WAVELENGTH_NM, oversampling=OVERSAMPLING, fringing_um=FRINGING_UM,
                               method="berreman", coupling="include", **grid)
    assert samples.form == "MATRIX"
    results = _run(tmp_path, model, pattern, subpixel=samples)
    doc = _analyse(results, {"output": {"kind": "DEVICE_PLANE"}})
    plane = doc["arrays"]["device_plane"]
    assert doc["arrays"]["summary"]["subpixel_field"]["form"] == "MATRIX"
    region, _, beam, _ = _sample_region(plane, OVERSAMPLING)
    adapter = device_plane_field(model, pattern, beam, WAVELENGTH_NM, subpixel=samples)
    reflectance = float(model["reflectance"])
    engine = np.stack([_complex(plane["field_x"])[0], _complex(plane["field_y"])[0]], axis=-1) * math.sqrt(reflectance)
    scale = float(np.max(np.abs(adapter.field[region])))
    field = float(np.max(np.abs(engine - adapter.field[region]))) / scale
    evidence("engine vs adapter field, whole matrix (of the largest field value)", field, JONES_FIELD_TOLERANCE)
    assert field <= JONES_FIELD_TOLERANCE
    applied = max(float(np.max(np.abs(_complex(plane[name]) - samples.values[region][..., i, j])))
                  for name, (i, j) in (("subpixel_aa", (0, 0)), ("subpixel_ab", (0, 1)), ("subpixel_ba", (1, 0)),
                                       ("subpixel_bb", (1, 1))))
    evidence("matrix elements applied vs the file's (absolute)", applied, 2e-9)
    assert applied <= 2e-9
    assert adapter.reflected_power_ratio == pytest.approx(_quantity(doc, "delivered_relative_power")["value"] * reflectance,
                                                          rel=2 * JONES_FIELD_TOLERANCE)
    # an a-a field beside this response is refused by the adapter, as by the engine
    aa = subpixel_samples(cell, drive16, pattern, WAVELENGTH_NM, oversampling=OVERSAMPLING, fringing_um=FRINGING_UM,
                          method="berreman", amplitude_overshoot="clip", **grid)
    with pytest.raises(ValueError, match="whole matrix"):
        device_plane_field(model, pattern, (1.0, 0.0), WAVELENGTH_NM, subpixel=aa)


@engine_subpixel
def test_a_solved_subpixel_field_agrees_with_the_engine(tmp_path, lc_cell, drive16, evidence):
    # The blazed grating without its marker (a row of levels along +X), its transition solved (Director2D: the 2D x-z
    # director and field of one period, periodic; K22 since the alignment is 30 deg off the axis): the engine applies
    # the file's a-a elements, its DEVICE_PLANE field equals the adapter's and the library's, and the field differs from
    # the per-pixel one held over each pixel.
    columns, rows = PIXELS
    pattern = np.tile((np.arange(columns) % 8) * 2, (rows, 1)).astype(np.int16)
    model = to_modulator_model(lc_cell, drive16, [WAVELENGTH_NM], pixel_count=PIXELS, pitch_mm=(PITCH_MM, PITCH_MM),
                               fill_factor=FILL)
    options = Director2D(nodes_per_pixel=12, n_z=24, boundary="periodic", k22_pn=7.0)
    grid = dict(pitch_mm=(PITCH_MM, PITCH_MM), fill_factor=FILL)
    samples = subpixel_samples(lc_cell, drive16, pattern, WAVELENGTH_NM, oversampling=OVERSAMPLING, fringing_um=0.0,
                               director_2d=options, **grid)
    assert "2D x-z Frank-Oseen director" in samples.source
    results = _run(tmp_path, model, pattern, subpixel=samples)
    doc = _analyse(results, {"output": {"kind": "DEVICE_PLANE"}})
    plane = doc["arrays"]["device_plane"]
    region, incident, beam, _ = _sample_region(plane, OVERSAMPLING)
    stated = doc["arrays"]["summary"]["subpixel_field"]
    assert stated["form"] == "AA" and stated["sha256"] == samples.sha256
    applied = float(np.max(np.abs(_complex(plane["subpixel_aa"]) - samples.values[region])))
    evidence("solved transition: a-a elements applied vs the file's (absolute)", applied, 2e-9)
    assert applied <= 2e-9
    adapter = device_plane_field(model, pattern, beam, WAVELENGTH_NM, subpixel=samples)
    direct = subpixel_field(lc_cell, drive16, pattern, WAVELENGTH_NM, oversampling=OVERSAMPLING, fringing_um=0.0,
                            director_2d=options, **grid)
    reflectance = float(model["reflectance"])
    engine = np.stack([_complex(plane["field_x"])[0], _complex(plane["field_y"])[0]], axis=-1) * math.sqrt(reflectance)
    library = direct.reflected(np.broadcast_to(SOURCE_JONES, (*direct.index.shape, 2)), "ORTHOGONAL")[region]
    library = library * (incident[..., :1] / SOURCE_JONES[0])
    scale = float(np.max(np.abs(library)))
    for what, value in (("engine vs adapter field", float(np.max(np.abs(engine - adapter.field[region]))) / scale),
                        ("engine vs library field", float(np.max(np.abs(engine - library))) / scale)):
        evidence("solved transition: " + what + " (of the largest field value)", value, FIELD_TOLERANCE)
        assert value <= FIELD_TOLERANCE
    per_pixel = device_plane_field(model, pattern, (1.0, 0.0), WAVELENGTH_NM).field
    held = np.repeat(np.repeat(per_pixel, OVERSAMPLING[1], axis=0), OVERSAMPLING[0], axis=1)[region]
    assert np.max(np.abs(adapter.field[region] / (incident[..., :1] / SOURCE_JONES[0]) - held)) > 0.1



@engine_jones
@engine_subpixel
def test_a_solved_x_y_subpixel_field_agrees_with_the_engine(tmp_path, lc_cell, drive16, evidence):
    # An x-y pattern (a 2 x 2 checkerboard of levels 3 and 12, repeated over the panel), its transition solved in 3D
    # (Director3D: the x-y-z director, tilt and azimuth free, and the field of one tile, doubly periodic; a 2.5 um gap
    # the grid resolves). The tile's columns twist, so each sample's reflection couples the two axes: the samples
    # state each sample's whole matrix (coupling="include"; the a-a form would drop the coupling and the change of the
    # b-b element). The engine takes the file through the same SubpixelFieldV1 entry and applies its elements, and its
    # DEVICE_PLANE field equals the adapter's and the library's own; the field differs from the per-pixel one.
    columns, rows = PIXELS
    yy, xx = np.mgrid[0:rows, 0:columns]
    pattern = np.where((xx + yy) % 2 == 0, 3, 12).astype(np.int16)
    grid = {"pitch_mm": (PITCH_MM, PITCH_MM), "fill_factor": FILL}
    model = to_modulator_model(lc_cell, drive16, [WAVELENGTH_NM], pixel_count=PIXELS, coupling="include", **grid)
    options = Director3D(k22_pn=7.0, nodes_per_pixel=4, n_z=8, electrode_gap_um=2.5)
    samples = subpixel_samples(lc_cell, drive16, pattern, WAVELENGTH_NM, oversampling=OVERSAMPLING, fringing_um=0.0,
                               coupling="include", director_3d=options, **grid)
    assert samples.form == "MATRIX"
    assert "3D x-y-z Frank-Oseen director" in samples.source and "2 x 2 pixels" in samples.source
    results = _run(tmp_path, model, pattern, subpixel=samples)
    doc = _analyse(results, {"output": {"kind": "DEVICE_PLANE"}})
    plane = doc["arrays"]["device_plane"]
    assert doc["arrays"]["summary"]["subpixel_field"]["form"] == "MATRIX"
    region, incident, beam, _ = _sample_region(plane, OVERSAMPLING)
    applied = max(float(np.max(np.abs(_complex(plane[name]) - samples.values[region][..., i, j])))
                  for name, (i, j) in (("subpixel_aa", (0, 0)), ("subpixel_ab", (0, 1)), ("subpixel_ba", (1, 0)),
                                       ("subpixel_bb", (1, 1))))
    evidence("solved x-y transition: matrix elements applied vs the file's (absolute)", applied, 2e-9)
    assert applied <= 2e-9
    coupled = float(np.max(np.abs(samples.values[..., 0, 1])))
    assert coupled > 1e-3  # the twist turns light into the other axis
    adapter = device_plane_field(model, pattern, beam, WAVELENGTH_NM, subpixel=samples)
    direct = subpixel_field(lc_cell, drive16, pattern, WAVELENGTH_NM, oversampling=OVERSAMPLING, fringing_um=0.0,
                            director_3d=options, **grid)
    reflectance = float(model["reflectance"])
    engine = np.stack([_complex(plane["field_x"])[0], _complex(plane["field_y"])[0]], axis=-1) * math.sqrt(reflectance)
    library = direct.reflected(np.broadcast_to(SOURCE_JONES, (*direct.index.shape, 2)), "MIRROR")[region]
    library = library * (incident[..., :1] / SOURCE_JONES[0])
    scale = float(np.max(np.abs(library)))
    for what, value in (("engine vs adapter field", float(np.max(np.abs(engine - adapter.field[region]))) / scale),
                        ("engine vs library field", float(np.max(np.abs(engine - library))) / scale)):
        evidence("solved x-y transition, whole matrix: " + what + " (of the largest field value)", value,
                 JONES_FIELD_TOLERANCE)
        assert value <= JONES_FIELD_TOLERANCE
    per_pixel = device_plane_field(model, pattern, (1.0, 0.0), WAVELENGTH_NM).field
    held = np.repeat(np.repeat(per_pixel, OVERSAMPLING[1], axis=0), OVERSAMPLING[0], axis=1)[region]
    assert np.max(np.abs(adapter.field[region] / (incident[..., :1] / SOURCE_JONES[0]) - held)) > 0.1


# ------------------------------------------------------------------------------------------------ 2. ideal limit vs LINEAR

LEVELS = 8
STROKE_RAD = -2.0 * math.pi
#: Drive levels of the tilted grating: period 8 columns along +X, 4 rows along Y.
GRATING_PERIOD_PX = (8, 4)


def _linear_phase_drive(cell: Cell, levels: int, wavelength_nm: float) -> DriveMap:
    """A drive table whose retardance falls by ``2 pi / levels`` per level from just above the threshold: each voltage
    solved (brentq) on the library's own retardance."""

    def retardance(voltage: float) -> float:
        return reflect(cell, wavelength_nm, voltage_v=voltage).retardance_rad

    voltages = [1.2 * cell.threshold_v]
    start = retardance(voltages[0])
    for g in range(1, levels):
        target = start + STROKE_RAD * g / levels
        voltages.append(brentq(lambda v: retardance(v) - target, voltages[-1], 20.0, xtol=1e-13, rtol=1e-15))
    return DriveMap.table(voltages)


@pytest.fixture(scope="module")
def ideal_limit(tmp_path_factory) -> dict:
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, alignment_azimuth_deg=0.0, mirror_reflectance=1.0)
    drive = _linear_phase_drive(cell, LEVELS, WAVELENGTH_NM)
    table_model = to_modulator_model(cell, drive, [WAVELENGTH_NM], pixel_count=PIXELS, pitch_mm=(PITCH_MM, PITCH_MM),
                                     fill_factor=FILL, reference="LEVEL_0")
    linear = {"kind": "LINEAR", "wavelength_nm": "532", "levels": LEVELS, "stroke_rad": "-6.283185307179586", "data_kind": "ASSUMED",
              "source": "analytic linear phase"}
    linear_model = {**table_model, "phase_responses": [linear]}
    columns, rows = PIXELS
    c, r = np.meshgrid(np.arange(columns), np.arange(rows))
    pattern = ((c + 2 * r) % LEVELS).astype(np.int16)
    requests = {
        "focal": {"output": {"kind": "FOURIER_LENS", "focal_length_mm": 100.0, "half_extent_mm": 2.5, "samples": 201},
                  "include_complex_field": True},
        "orders": {"output": {"kind": "ORDERS", "period_px": list(GRATING_PERIOD_PX), "max_order": 2}},
    }
    root = tmp_path_factory.mktemp("ideal_limit")
    out = {"table_response": table_model["phase_responses"][0]}
    for name, model in (("table", table_model), ("linear", linear_model)):
        results = _run(root / name, model, pattern)
        out[name] = {key: _analyse(results, request) for key, request in requests.items()}
    return out


def test_the_calibrated_table_holds_the_linear_phase_targets(ideal_limit):
    # By construction (the drive is calibrated on the library's own retardance): a check of the calibration and of the
    # table grid, not of the physics (module docstring, section 2).
    response = ideal_limit["table_response"]
    phases = np.array([float(v) for v in response["phase_rad"]])
    analytic = STROKE_RAD * np.arange(LEVELS) / LEVELS
    assert response["kind"] == "TABLE" and response["data_kind"] == "INDEPENDENTLY_COMPUTED"
    assert np.max(np.abs(phases - analytic)) < 1e-9
    assert response["amplitude"] == ["1"] * LEVELS  # a perfect mirror under a lossless layer


def test_table_and_native_linear_runs_give_the_same_focal_plane(ideal_limit):
    table, linear = ideal_limit["table"]["focal"], ideal_limit["linear"]["focal"]
    assert table["arrays"]["summary"]["response"]["kind"] == "table" and linear["arrays"]["summary"]["response"]["kind"] == "linear"
    assert table["settings"]["response_digest"] != linear["settings"]["response_digest"]  # (two different responses)
    a, b = table["arrays"]["focal_plane"], linear["arrays"]["focal_plane"]
    assert a["u_mm"] == b["u_mm"] and a["v_mm"] == b["v_mm"]
    irradiance_a, irradiance_b = np.asarray(a["relative_irradiance_per_mm2"]), np.asarray(b["relative_irradiance_per_mm2"])
    assert np.max(np.abs(irradiance_a - irradiance_b)) <= 1e-8 * float(np.max(irradiance_b))
    field_a, field_b = _complex(a["field_a"]), _complex(b["field_a"])
    assert np.max(np.abs(field_a - field_b)) <= 1e-8 * float(np.max(np.abs(field_b)))
    for quantity_id in ("grid_relative_power", "delivered_relative_power"):
        assert _quantity(table, quantity_id)["value"] == pytest.approx(_quantity(linear, quantity_id)["value"], rel=POWER_TOLERANCE)
    # the grating's first order: phase falling along +X (u < 0) and rising toward +Y (v > 0)
    u, v = np.asarray(b["u_mm"]), np.asarray(b["v_mm"])
    row, column = np.unravel_index(int(np.argmax(irradiance_b)), irradiance_b.shape)
    step = float(u[1] - u[0])
    wavelength_mm = WAVELENGTH_NM * 1e-6
    assert u[column] == pytest.approx(-wavelength_mm * 100.0 / (GRATING_PERIOD_PX[0] * PITCH_MM), abs=step)
    assert v[row] == pytest.approx(+wavelength_mm * 100.0 / (GRATING_PERIOD_PX[1] * PITCH_MM), abs=step)


def test_table_and_native_linear_runs_give_the_same_orders(ideal_limit):
    table, linear = ideal_limit["table"]["orders"], ideal_limit["linear"]["orders"]
    rows_a, rows_b = table["arrays"]["orders"]["rows"], linear["arrays"]["orders"]["rows"]
    assert [(r["p"], r["q"]) for r in rows_a] == [(r["p"], r["q"]) for r in rows_b]
    for a, b in zip(rows_a, rows_b):
        assert a["alpha"] == b["alpha"] and a["beta"] == b["beta"]
        assert a["relative_power"] == pytest.approx(b["relative_power"], rel=1e-8, abs=1e-12)
    assert _quantity(table, "table_relative_power")["value"] == pytest.approx(_quantity(linear, "table_relative_power")["value"],
                                                                            rel=POWER_TOLERANCE)
    strongest = max(rows_b, key=lambda r: r["relative_power"])
    assert (strongest["p"], strongest["q"]) == (-1, 1)
    # the common result against the plane-wave limit (the beam is 37 grating periods wide: within 1e-3)
    reference = _plane_wave_order_powers()
    for row in rows_b:
        assert row["relative_power"] == pytest.approx(reference[(row["p"], row["q"])], abs=1e-3)


def _plane_wave_order_powers() -> dict[tuple[int, int], float]:
    """Relative powers of the orders of the tilted staircase (phase ``STROKE_RAD ((c + 2 r) % 8) / 8``) under a plane
    wave at normal incidence, the plane-wave limit of the scalar model, with numpy only: order ``(p, q)`` at ``alpha = p
    lambda / (8 pitch)``, ``beta = q lambda / (4 pitch)``; amplitude ``sinc(a alpha / lambda) sinc(a beta / lambda) sum_n
    exp(i phi_n) exp(-i k (alpha x_n + beta y_n))`` over one period (``y_n = -r pitch``: rows run along -Y), ``a = pitch
    sqrt(fill)``; power ``gamma |A|^2`` normalized so that the propagating orders hold the fill factor."""

    lam = WAVELENGTH_NM * 1e-6
    step_a, step_b = lam / (GRATING_PERIOD_PX[0] * PITCH_MM), lam / (GRATING_PERIOD_PX[1] * PITCH_MM)
    p_max, q_max = math.floor(1.0 / step_a), math.floor(1.0 / step_b)
    p, q = np.meshgrid(np.arange(-p_max, p_max + 1), np.arange(-q_max, q_max + 1))
    alpha, beta = p * step_a, q * step_b
    gamma2 = 1.0 - alpha * alpha - beta * beta
    c, r = np.meshgrid(np.arange(GRATING_PERIOD_PX[0]), np.arange(GRATING_PERIOD_PX[1]))
    phases = STROKE_RAD * ((c + 2 * r) % LEVELS) / LEVELS
    amplitude = np.zeros(alpha.shape, dtype=complex)
    for phase, x, y in zip(phases.ravel(), (c * PITCH_MM).ravel(), (-r * PITCH_MM).ravel()):
        amplitude += np.exp(1j * phase) * np.exp(-2j * math.pi / lam * (alpha * x + beta * y))
    aperture = PITCH_MM * math.sqrt(FILL)
    amplitude *= np.sinc(aperture * alpha / lam) * np.sinc(aperture * beta / lam)
    weight = np.where(gamma2 > 0.0, np.sqrt(np.maximum(gamma2, 0.0)) * np.abs(amplitude) ** 2, 0.0)
    relative = FILL * weight / weight.sum()
    return {(int(pi), int(qi)): float(v) for pi, qi, v in zip(p.ravel(), q.ravel(), relative.ravel())}
