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
    with ``OS_OPTICS_LC_REQUIRE_ENGINE=1``). Engine tests use it (``engine_jones`` and ``engine_subpixel`` add their own
    condition to it); ``tests/test_engine_equivalence.py`` keeps its own, stricter one: an os-optics with the
    ``MODULATOR_FIELD`` analysis."""

    skip = pytest.mark.skipif(not has_contract(), reason="os-optics with the MODULATOR contract is not installed")
    return pytest.mark.engine(skip(test))


def has_jones_contract() -> bool:
    """Whether the installed engine contract's ``TabulatedPhaseResponseV1`` carries each level's whole reflection matrix
    (``coupling="include"``: os-optics PR #237's fields, on engine ``main``; the 0.18.0 release has none)."""

    if not has_contract():
        return False
    from os_optics_lc.engine import missing_jones_fields

    return not missing_jones_fields()


#: Why an ``engine_jones`` test skips.
JONES_SKIP_REASON = ("the installed os-optics contract has no reflection-matrix fields (os-optics PR #237, on its "
                     "main, in no release yet): coupling='include' tests skip")


def engine_jones(test):
    """Mark ``test`` as an engine test that needs the reflection-matrix fields of the engine contract (``-m
    engine_jones``). It skips without them, also with ``OS_OPTICS_LC_REQUIRE_ENGINE=1`` (the pinned 0.18.0 release
    commit has none); ``OS_OPTICS_LC_REQUIRE_ENGINE_JONES=1`` makes that skip fail too (a run against engine ``main``,
    as CI's os-optics main entry; it implies ``OS_OPTICS_LC_REQUIRE_ENGINE=1``)."""

    skip = pytest.mark.skipif(not has_jones_contract(), reason=JONES_SKIP_REASON)
    return pytest.mark.engine(pytest.mark.engine_jones(skip(test)))


def has_subpixel_contract() -> bool:
    """Whether the installed engine contract's patterns carry a sub-pixel field (``subpixel_fields``: os-optics PR
    #237, on engine ``main``; the 0.18.0 release has none)."""

    if not has_contract():
        return False
    from os_optics_lc.engine import missing_subpixel_support

    return not missing_subpixel_support()


#: Why an ``engine_subpixel`` test skips.
SUBPIXEL_SKIP_REASON = ("the installed os-optics contract has no sub-pixel fields (os-optics PR #237, on its main, in "
                        "no release yet): sub-pixel engine tests skip")


def engine_subpixel(test):
    """Mark ``test`` as an engine test that needs the engine contract's sub-pixel fields (``-m engine_subpixel``). It
    skips without them, also with ``OS_OPTICS_LC_REQUIRE_ENGINE=1`` (the pinned 0.18.0 release commit has none);
    ``OS_OPTICS_LC_REQUIRE_ENGINE_SUBPIXEL=1`` makes that skip fail too (a run against engine ``main``, as CI's
    os-optics main entry; it implies ``OS_OPTICS_LC_REQUIRE_ENGINE=1``)."""

    skip = pytest.mark.skipif(not has_subpixel_contract(), reason=SUBPIXEL_SKIP_REASON)
    return pytest.mark.engine(pytest.mark.engine_subpixel(skip(test)))


#: ``OS_OPTICS_LC_REQUIRE_ENGINE=1`` (the CI engine job): the session must collect tests marked ``engine``, and a
#: skipped test (an engine test without os-optics, or any other) fails instead of passing silently, except an
#: ``engine_jones`` test without the reflection-matrix fields (unless ``OS_OPTICS_LC_REQUIRE_ENGINE_JONES=1``) and an
#: ``engine_subpixel`` test without the sub-pixel fields (unless ``OS_OPTICS_LC_REQUIRE_ENGINE_SUBPIXEL=1``). An
#: expected failure (xfail) is not a skip. Either of those two variables alone implies
#: ``OS_OPTICS_LC_REQUIRE_ENGINE=1``: it asks for a run against an engine with those fields, so no other skip may pass.


def require_flags(environ) -> tuple[bool, bool, bool]:
    """``(engine, jones, subpixel)``: which ``OS_OPTICS_LC_REQUIRE_ENGINE*`` requirements ``environ`` sets (``"1"``).
    ``jones`` or ``subpixel`` implies ``engine``."""

    jones = environ.get("OS_OPTICS_LC_REQUIRE_ENGINE_JONES") == "1"
    subpixel = environ.get("OS_OPTICS_LC_REQUIRE_ENGINE_SUBPIXEL") == "1"
    return environ.get("OS_OPTICS_LC_REQUIRE_ENGINE") == "1" or jones or subpixel, jones, subpixel


REQUIRE_ENGINE, REQUIRE_ENGINE_JONES, REQUIRE_ENGINE_SUBPIXEL = require_flags(os.environ)


def _allowed_skip(item) -> bool:
    """A skip ``OS_OPTICS_LC_REQUIRE_ENGINE=1`` lets pass: an ``engine_jones`` test on a contract without the
    reflection-matrix fields, an ``engine_subpixel`` test on one without the sub-pixel fields (each unless its own
    ``REQUIRE`` variable is set)."""

    if not has_contract():
        return False
    if item.get_closest_marker("engine_jones") is not None and not has_jones_contract():
        return not REQUIRE_ENGINE_JONES
    if item.get_closest_marker("engine_subpixel") is not None and not has_subpixel_contract():
        return not REQUIRE_ENGINE_SUBPIXEL
    return False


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
    if REQUIRE_ENGINE and report.skipped and not hasattr(report, "wasxfail") and not _allowed_skip(item):
        _required(report)
    return report


def pytest_collection_finish(session):
    if REQUIRE_ENGINE and not any(item.get_closest_marker("engine") for item in session.items):
        raise pytest.UsageError("OS_OPTICS_LC_REQUIRE_ENGINE=1 but no test marked 'engine' was collected")
