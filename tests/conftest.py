"""Shared synthetic materials and cells (generic numbers, no product data)."""

from __future__ import annotations

import pytest

from os_optics_lc import Cauchy, Cell, DriveMap, Material


def positive_material(**changes) -> Material:
    """A generic positive-anisotropy nematic."""

    values = dict(n_o=Cauchy(1.50, 0.005), n_e=Cauchy(1.68, 0.015), k11_pn=12.0, k33_pn=18.0, eps_par=15.0,
                  eps_perp=5.0, name="synthetic positive nematic")
    values.update(changes)
    return Material(**values)


def negative_material(**changes) -> Material:
    """A generic negative-anisotropy nematic."""

    values = dict(n_o=Cauchy(1.48, 0.004), n_e=Cauchy(1.60, 0.012), k11_pn=14.0, k33_pn=16.0, eps_par=3.5,
                  eps_perp=7.5, name="synthetic negative nematic")
    values.update(changes)
    return Material(**values)


@pytest.fixture
def ecb_cell() -> Cell:
    return Cell(positive_material(), gap_um=3.0, mode="ECB", pretilt_deg=2.0)


@pytest.fixture
def va_cell() -> Cell:
    return Cell(negative_material(), gap_um=3.0, mode="VA", pretilt_deg=88.0)


@pytest.fixture
def drive() -> DriveMap:
    return DriveMap.linear(32, 0.0, 5.0)
