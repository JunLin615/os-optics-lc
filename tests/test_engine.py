"""The optional os-optics adapter. Tests needing the engine's MODULATOR contract are marked ``engine`` and skip when it
is absent (they fail instead with ``OS_OPTICS_LC_REQUIRE_ENGINE=1``)."""

import dataclasses
import math
import sys
import types

import numpy as np
import pytest

from os_optics_lc import DriveMap, __version__, lookup_table, pattern_field
from os_optics_lc import Cell
from os_optics_lc.engine import (
    TABLE_QUANTUM,
    decimal_text,
    device_plane_field,
    pixel_centres_mm,
    quantized_text,
    to_modulator_model,
    to_phase_response,
)

from conftest import engine, has_contract, negative_material, positive_material


WAVELENGTH = 532.0


@pytest.fixture
def cell(ecb_cell):
    return dataclasses.replace(ecb_cell, alignment_azimuth_deg=30.0, mirror_reflectance=0.9)


@pytest.fixture
def small_drive():
    return DriveMap.linear(16, 0.0, 5.0)


def test_decimal_text_is_canonical():
    assert decimal_text(0.1) == "0.1"
    assert decimal_text(-0.0) == "0"
    assert decimal_text(1e-7) == "0.0000001"
    assert decimal_text(123.0) == "123"
    assert decimal_text(2.0 / 3.0) == "0.666666666666667"


def test_quantized_text_is_the_canonical_spelling_on_the_table_grid():
    assert TABLE_QUANTUM == pytest.approx(1e-9, rel=1e-15)
    assert quantized_text(13.6669721200958) == quantized_text(13.6669721200957) == "13.66697212"
    assert quantized_text(-6.283185307179586) == "-6.283185307"
    assert quantized_text(0.99999999995) == quantized_text(1.0) == "1"
    assert quantized_text(-4e-10) == quantized_text(-0.0) == "0"  # no negative zero
    assert quantized_text(0.0625, places=3) == "0.062" and quantized_text(0.1875, places=3) == "0.188"  # half to even
    assert quantized_text(2.0, places=0) == "2"
    with pytest.raises(ValueError):
        quantized_text(float("nan"))


@pytest.mark.parametrize(
    ("mode", "method"), [("ECB", "jones"), ("ECB", "berreman"), ("VA", "jones"), ("VA", "berreman")],
)
def test_table_text_does_not_change_with_solver_noise(mode, method):
    # The text must not carry the solver's or the BLAS kernel's roundoff (at most 3e-14 rad between environments):
    # inputs perturbed by 1e-13 (relative) move the raw values by about 1e-12 rad, 1000 times below the 1e-9 grid, and
    # give the same text. The residual risk is a value within that change of a half-quantum rounding boundary: there
    # the two texts differ by exactly one quantum (here the VA Berreman level 48 lies 2.3e-13 rad from one).
    if mode == "ECB":
        cell = Cell(positive_material(), 3.0, "ECB", 2.0, alignment_azimuth_deg=30.0, mirror_reflectance=0.9)
    else:
        cell = Cell(negative_material(), 3.0, "VA", 88.0)
    if method == "berreman":
        cell = dataclasses.replace(cell, mirror_reflectance=1.0)  # (a lossy mirror under an air top is refused)
    voltages = np.linspace(0.0, 6.0, 64)
    drive = DriveMap.table(voltages)
    nudged_cell = dataclasses.replace(cell, gap_um=cell.gap_um * (1 + 1e-13))
    nudged_drive = DriveMap.table(voltages * (1 + 1e-13))
    a = to_phase_response(cell, drive, WAVELENGTH, method=method, validate=False)
    b = to_phase_response(nudged_cell, nudged_drive, WAVELENGTH, method=method, validate=False)
    raw_a = lookup_table(cell, drive, WAVELENGTH, method=method).retardance_rad
    raw_b = lookup_table(nudged_cell, nudged_drive, WAVELENGTH, method=method).retardance_rad
    change = float(np.max(np.abs(raw_a - raw_b)))
    assert 0 < change < 1e-11  # the perturbation is real, and 100 times below the grid
    to_boundary = np.abs(np.abs(raw_a / TABLE_QUANTUM) % 1 - 0.5) * TABLE_QUANTUM  # distance to the nearest half quantum
    clear = to_boundary > 2 * change
    assert np.count_nonzero(clear) >= len(raw_a) - 1
    for text_a, text_b, raw, is_clear in zip(a["phase_rad"], b["phase_rad"], raw_a, clear):
        assert len(text_a.partition(".")[2]) <= 9 and abs(float(text_a) - raw) <= TABLE_QUANTUM / 2
        if is_clear:
            assert text_a == text_b
        else:
            assert abs(float(text_a) - float(text_b)) <= 1.001 * TABLE_QUANTUM
    assert a["amplitude"] == b["amplitude"]


def test_an_undeformed_cell_table_is_the_analytic_retardance():
    # An analytic ideal limit with no calibration: below the Freedericksz threshold a zero-pretilt ECB cell stays
    # undeformed, so with the Jones round trip on a perfect mirror every level's table phase (reference ORTHOGONAL) is
    # the round-trip retardance 2 k0 (n_e - n_o) d at that wavelength (Cauchy dispersion), and every amplitude is 1.
    cell = Cell(positive_material(), 3.0, "ECB", 0.0, alignment_azimuth_deg=30.0)
    drive = DriveMap.linear(5, 0.0, 0.9 * cell.threshold_v)
    wavelengths = [450.0, 532.0, 633.0, 1064.0]
    model = to_modulator_model(cell, drive, wavelengths, pixel_count=(4, 2), pitch_mm=(0.008, 0.008), fill_factor=1.0,
                               validate=has_contract())
    for wavelength, response in zip(wavelengths, model["phase_responses"]):
        n_o, n_e = cell.material.indices(wavelength)
        analytic = 2 * (2 * math.pi / (wavelength * 1e-3)) * (n_e - n_o) * cell.gap_um
        phases = np.array([float(v) for v in response["phase_rad"]])
        assert np.max(np.abs(phases - analytic)) <= TABLE_QUANTUM / 2 + 1e-12
        assert response["amplitude"] == ["1"] * drive.levels
    assert len({tuple(r["phase_rad"]) for r in model["phase_responses"]}) == len(wavelengths)  # dispersion is resolved
    level0 = to_phase_response(cell, drive, 532.0, reference="LEVEL_0", validate=False)
    assert level0["phase_rad"] == ["0"] * drive.levels


def test_pixel_indexing_matches_the_engine_convention():
    x, y = pixel_centres_mm((4, 3), (0.01, 0.02))
    assert x.tolist() == pytest.approx([-0.015, -0.005, 0.005, 0.015])  # column 0 at -X
    assert y.tolist() == pytest.approx([0.02, 0.0, -0.02])  # row 0 at +Y


def test_missing_engine_raises_an_install_hint(monkeypatch, cell, small_drive):
    monkeypatch.setitem(sys.modules, "os_optics", None)
    with pytest.raises(ImportError, match=r"needs os-optics >= 0\.15"):
        to_phase_response(cell, small_drive, WAVELENGTH)
    # validate=False needs no engine
    payload = to_phase_response(cell, small_drive, WAVELENGTH, validate=False)
    assert payload["kind"] == "TABLE"


def test_engine_without_the_contract_names_the_version(monkeypatch, cell, small_drive):
    for name in [n for n in sys.modules if n == "os_optics" or n.startswith("os_optics.")]:
        monkeypatch.delitem(sys.modules, name)
    old = types.ModuleType("os_optics")  # a release without the contract package
    old.__version__ = "0.14.0"
    monkeypatch.setitem(sys.modules, "os_optics", old)
    with pytest.raises(ImportError, match=r"0\.14\.0 has no MODULATOR.*>= 0\.15"):
        to_phase_response(cell, small_drive, WAVELENGTH)


@engine
def test_phase_response_is_a_valid_engine_table(cell, small_drive):
    payload = to_phase_response(cell, small_drive, WAVELENGTH)
    from os_optics._vendor.shared_contracts.design_catalog.modulator import TabulatedPhaseResponseV1

    model = TabulatedPhaseResponseV1.model_validate(payload)
    assert model.levels == small_drive.levels
    assert payload["kind"] == "TABLE" and payload["data_kind"] == "INDEPENDENTLY_COMPUTED"
    assert payload["source"].startswith(f"os-optics-lc {__version__} jones")
    assert payload["wavelength_nm"] == "532"
    table = lookup_table(cell, small_drive, WAVELENGTH)
    phases = np.array([float(v) for v in payload["phase_rad"]])
    assert payload["phase_rad"] == [quantized_text(v) for v in table.retardance_rad]  # the 1e-9 grid
    assert np.allclose(phases, table.retardance_rad, rtol=0, atol=TABLE_QUANTUM / 2)
    assert payload["amplitude"] == ["1"] * small_drive.levels  # lossless layer: |R_aa| = sqrt(R)
    level0 = to_phase_response(cell, small_drive, WAVELENGTH, reference="LEVEL_0")
    assert level0["phase_rad"][0] == "0"
    assert float(level0["phase_rad"][-1]) == pytest.approx(table.retardance_rad[-1] - table.retardance_rad[0],
                                                           abs=TABLE_QUANTUM / 2)


@engine
def test_modulator_model_payload_validates(cell, small_drive):
    from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1

    payload = to_modulator_model(cell, small_drive, [532.0, 633.0], pixel_count=(16, 8), pitch_mm=(0.008, 0.008),
                                 fill_factor=0.95)
    model = ModulatorModelV1.model_validate(payload)
    assert model.mechanism == "LCOS_PHASE" and model.reflectance == "0.9"
    assert model.modulated_polarization_angle_deg == "30"
    assert [r.wavelength_nm for r in model.phase_responses] == ["532", "633"]


@engine
@pytest.mark.parametrize("method", ["jones", "berreman"])
def test_direct_library_field_equals_the_engine_adapter_field(cell, small_drive, method):
    # The engine-side evaluation (model + pattern -> field at pixel centres) and the library's direct per-pixel
    # reflection agree: a blazed grating along +X, a Gaussian incident field polarized off the modulated axis.
    if method == "berreman":
        # With a lossy mirror the extraordinary wave's interface reflection can return more than sqrt(R) of the field
        # (part of it never reaches the mirror): not a passive engine table, so it is refused; lossless it is exact.
        with pytest.raises(ValueError, match="amplitude reaches"):
            to_phase_response(cell, small_drive, WAVELENGTH, method=method)
        cell = dataclasses.replace(cell, mirror_reflectance=1.0)
    columns, rows = 16, 6
    model = to_modulator_model(cell, small_drive, [WAVELENGTH], pixel_count=(columns, rows),
                               pitch_mm=(0.008, 0.008), fill_factor=0.95, method=method)
    pattern = np.tile((np.arange(columns) % 8) * 2, (rows, 1)).astype(np.int64)
    pattern[0, 0] = 15  # a marker in the top-left pixel (row 0 at +Y, column 0 at -X)

    def gaussian(x_mm, y_mm):
        envelope = np.exp(-((x_mm - 0.01) ** 2 + y_mm**2) / 0.03**2)
        return np.stack([envelope * 0.8, envelope * (0.6 * 1j)], axis=-1)

    engine_field = device_plane_field(model, pattern, gaussian, WAVELENGTH)
    x_mm, y_mm = engine_field.x_mm, engine_field.y_mm
    direct = pattern_field(cell, small_drive, pattern, gaussian(*np.meshgrid(x_mm, y_mm)), WAVELENGTH,
                           phase_reference="ORTHOGONAL", method=method)
    # Independent director solves (all levels vs the levels used) agree to the solver tolerance.
    assert np.allclose(engine_field.field, direct.field, rtol=0, atol=1e-9)
    assert engine_field.reflectance == cell.mirror_reflectance and engine_field.reflectance_stated
    # reflected / incident power on the array: the fill factor times the lossless layer's mirror reflectance
    assert engine_field.reflected_power_ratio == pytest.approx(0.95 * cell.mirror_reflectance, rel=1e-9)
    assert x_mm[0] < 0 and y_mm[0] > 0
    marker = lookup_table(cell, small_drive, WAVELENGTH, levels=[15], method=method).retardance_rad[0]
    assert engine_field.phase_rad[0, 0] == float(quantized_text(marker))  # the table's 1e-9 grid


@engine
def test_linear_response_and_phase_patterns(cell):
    a = math.radians(30.0)
    model = {
        "mechanism": "LCOS_PHASE", "pixel_count": [4, 2], "pitch_mm": ["0.008", "0.008"], "fill_factor": "1",
        "modulated_polarization_angle_deg": "30", "status": "DECLARED",
        "phase_responses": [{"kind": "LINEAR", "wavelength_nm": "532", "levels": 4, "stroke_rad": "6.283185307179586",
                             "data_kind": "ASSUMED"}],
    }
    jones = (math.cos(a), math.sin(a))  # along the modulated axis
    levels = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
    out = device_plane_field(model, levels, jones, 532.0)
    assert not out.reflectance_stated and out.reflectance == 1.0
    assert out.reflected_power_ratio == pytest.approx(1.0, rel=1e-12)  # fill 1, unit amplitude, no stated reflectance
    assert np.array_equal(out.incident, np.broadcast_to(np.array(jones, dtype=complex), (2, 4, 2)))
    expected = np.exp(1j * 2 * math.pi * levels / 4)
    assert np.allclose(out.field[..., 0], expected * jones[0]) and np.allclose(out.field[..., 1], expected * jones[1])
    phases = device_plane_field(model, levels * 0.5, jones, 777.0, content="PHASE_RAD")
    assert np.allclose(phases.phase_rad, levels * 0.5)
    with pytest.raises(ValueError, match="no phase response"):
        device_plane_field(model, levels, jones, 633.0)
    with pytest.raises(ValueError, match="levels 0 .. 3"):
        device_plane_field(model, levels + 1, jones, 532.0)
    with pytest.raises(ValueError, match="shape"):
        device_plane_field(model, levels.T, jones, 532.0)


def test_a_stricter_engine_requirement_implies_the_engine_requirement():
    # OS_OPTICS_LC_REQUIRE_ENGINE_JONES=1 or ..._SUBPIXEL=1 alone asks for a run against an engine with those fields,
    # so it also fails every other skip, as OS_OPTICS_LC_REQUIRE_ENGINE=1 does.
    from conftest import require_flags

    prefix = "OS_OPTICS_LC_REQUIRE_ENGINE"
    assert require_flags({}) == (False, False, False)
    assert require_flags({prefix: "1"}) == (True, False, False)
    assert require_flags({f"{prefix}_JONES": "1"}) == (True, True, False)
    assert require_flags({f"{prefix}_SUBPIXEL": "1"}) == (True, False, True)
    assert require_flags({prefix: "0", f"{prefix}_JONES": "0", f"{prefix}_SUBPIXEL": "yes"}) == (False, False, False)


def test_a_skip_passes_only_when_no_missing_field_kind_is_required():
    # A test marked engine_jones and engine_subpixel on a contract with neither kind of field: under
    # OS_OPTICS_LC_REQUIRE_ENGINE_SUBPIXEL=1 alone its skip fails (the sub-pixel fields are required), whichever marker
    # is looked at first; with neither stricter requirement it passes.
    from conftest import allowed_skip

    both = {"engine", "engine_jones", "engine_subpixel"}
    old = dict(contract=True, jones=False, subpixel=False)
    assert allowed_skip(both, **old, require_jones=False, require_subpixel=False)
    assert not allowed_skip(both, **old, require_jones=False, require_subpixel=True)
    assert not allowed_skip(both, **old, require_jones=True, require_subpixel=False)
    # only the jones fields missing: the sub-pixel requirement is met, so the skip passes unless jones is required
    jones_missing = dict(contract=True, jones=False, subpixel=True)
    assert allowed_skip(both, **jones_missing, require_jones=False, require_subpixel=True)
    assert not allowed_skip(both, **jones_missing, require_jones=True, require_subpixel=True)
    # one marker: its own kind decides; a test whose fields are present, or one with no such marker, never passes
    assert allowed_skip({"engine", "engine_subpixel"}, **old, require_jones=True, require_subpixel=False)
    assert not allowed_skip({"engine", "engine_subpixel"}, **old, require_jones=False, require_subpixel=True)
    assert not allowed_skip({"engine", "engine_jones"}, contract=True, jones=True, subpixel=True, require_jones=False,
                            require_subpixel=False)
    assert not allowed_skip({"engine"}, **old, require_jones=False, require_subpixel=False)
    assert not allowed_skip(both, contract=False, jones=False, subpixel=False, require_jones=False,
                            require_subpixel=False)
