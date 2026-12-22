"""Shared synthetic materials and cells (generic numbers, no product data)."""

from __future__ import annotations

import importlib
import os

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


def has_contract() -> bool:
    """Whether the installed os-optics has the ``MODULATOR`` contract the adapter validates with (0.15 and later)."""

    try:
        importlib.import_module("os_optics._vendor.shared_contracts.design_catalog.modulator")
    except ImportError:
        return False
    return True


def engine(test):
    """Mark ``test`` as an engine test (``-m engine``) that skips without the ``MODULATOR`` contract (and fails instead
    with ``OS_OPTICS_LC_REQUIRE_ENGINE=1``). Every engine test uses this one condition."""

    skip = pytest.mark.skipif(not has_contract(), reason="os-optics with the MODULATOR contract is not installed")
    return pytest.mark.engine(skip(test))


#: ``OS_OPTICS_LC_REQUIRE_ENGINE=1`` (the CI engine job): the session must collect tests marked ``engine``, and a
#: skipped test (an engine test without os-optics, or any other) fails instead of passing silently. An expected failure
#: (xfail) is not a skip.
REQUIRE_ENGINE = os.environ.get("OS_OPTICS_LC_REQUIRE_ENGINE") == "1"


def _required(report) -> None:
    reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
    report.outcome = "failed"
    report.longrepr = f"skipped with OS_OPTICS_LC_REQUIRE_ENGINE=1, which allows no skip: {reason}"


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    report = yield
    if REQUIRE_ENGINE and report.skipped:
        _required(report)
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if REQUIRE_ENGINE and report.skipped and not hasattr(report, "wasxfail"):
        _required(report)
    return report


def pytest_collection_finish(session):
    if REQUIRE_ENGINE and not any(item.get_closest_marker("engine") for item in session.items):
        raise pytest.UsageError("OS_OPTICS_LC_REQUIRE_ENGINE=1 but no test marked 'engine' was collected")
