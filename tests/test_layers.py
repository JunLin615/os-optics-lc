"""Absorbing cover layers (complex index): Berreman against an independent thin-film recursion, energy, Jones decay."""

from __future__ import annotations

import cmath
import dataclasses
import math

import numpy as np
import pytest
from conftest import positive_material

from os_optics_lc import Cell, DriveMap, Incident, Layer, lookup_table, phase_only_fidelity, reflect

WAVELENGTH = 633.0
K0 = 2 * math.pi / (WAVELENGTH * 1e-3)
ITO = Layer(1.9, 0.15, "ITO", extinction=0.02)
GLASS = Layer(1.52, 0.5, "glass")


def _thin_film(layers_bottom_up, incident_index):
    """Normal-incidence reflection of a stack on a perfect conductor, normalized like the library (ideal mirror at the
    reference plane = 1): the reflection coefficient carried up through each layer and interface."""

    r = -1.0 + 0j
    for i, (n, t) in enumerate(layers_bottom_up):
        r *= cmath.exp(2j * K0 * n * t)
        above = layers_bottom_up[i + 1][0] if i + 1 < len(layers_bottom_up) else incident_index
        r12 = (above - n) / (above + n)
        r = (r12 + r) / (1 + r12 * r)
    return -r


def test_berreman_with_an_absorbing_layer_matches_a_thin_film_recursion():
    material = positive_material()
    n_o, n_e = material.indices(WAVELENGTH)
    cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=0.0, cover_layers=(GLASS, ITO), incident_index=1.0)
    covers = [(layer.complex_index, layer.thickness_um) for layer in reversed(cell.cover_layers)]
    for jones, n_lc, element in (((0, 1), n_o, (1, 1)), ((1, 0), n_e, (0, 0))):
        result = reflect(cell, WAVELENGTH, voltage_v=0.0, incident=Incident(jones), method="berreman")
        expected = _thin_film([(n_lc, cell.gap_um), *covers], 1.0)
        assert abs(result.jones_matrix[element] - expected) < 1e-12
        assert result.loss_ratio == pytest.approx(1 - abs(expected) ** 2, abs=1e-12)
        assert result.loss_ratio > 0.05


def test_energy_closes_for_a_lossless_stack_at_oblique_incidence():
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, cover_layers=(GLASS, Layer(1.9, 0.15)),
                incident_index=1.0)
    for voltage in (0.0, 2.0, 5.0):
        result = reflect(cell, WAVELENGTH, voltage_v=voltage, method="berreman",
                         incident=Incident((0.6, 0.8j), polar_deg=20.0, azimuth_deg=30.0))
        assert abs(result.loss_ratio) < 1e-12
    lossy = dataclasses.replace(cell, cover_layers=(GLASS, ITO))
    result = reflect(lossy, WAVELENGTH, voltage_v=2.0, method="berreman",
                     incident=Incident((0.6, 0.8j), polar_deg=20.0, azimuth_deg=30.0))
    assert 0 < result.loss_ratio < 1


def test_jones_round_trip_decays_through_the_absorbing_layer():
    lossless = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, cover_layers=(Layer(1.9, 0.15),))
    lossy = dataclasses.replace(lossless, cover_layers=(ITO,))
    decay = math.exp(-2 * K0 * ITO.extinction * ITO.thickness_um)
    for voltage in (0.0, 3.0):
        a = reflect(lossless, WAVELENGTH, voltage_v=voltage)
        b = reflect(lossy, WAVELENGTH, voltage_v=voltage)
        np.testing.assert_allclose(b.jones_matrix, decay * a.jones_matrix, rtol=0, atol=1e-15)
        assert b.phase_rad == a.phase_rad and b.retardance_rad == a.retardance_rad
        assert b.power_ratio == pytest.approx(decay**2 * a.power_ratio, rel=1e-14)


def test_lossless_layer_keeps_a_real_index_and_gain_is_refused():
    assert isinstance(Layer(1.5, 1.0).complex_index, float)
    assert Layer(1.9, 0.1, extinction=0.01).complex_index == complex(1.9, 0.01)
    with pytest.raises(ValueError, match="gain"):
        Layer(1.9, 0.1, extinction=-0.01)


def test_fidelity_reports_the_absorption_the_engine_orthogonal_axis_misses():
    # The engine reflects the orthogonal axis with sqrt(reflectance), the mirror's: an absorbing cover lowers it.
    cell = Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0, cover_layers=(ITO,))
    report = phase_only_fidelity(cell, lookup_table(cell, DriveMap.linear(6, 0.0, 5.0), WAVELENGTH))
    decay = math.exp(-2 * K0 * ITO.extinction * ITO.thickness_um)
    np.testing.assert_allclose(report.orthogonal_amplitude_error, decay - 1, atol=1e-14)
