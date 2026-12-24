"""The package metadata declared in pyproject.toml (#78). No engine needed."""

from __future__ import annotations

import tomllib
from pathlib import Path

REPOSITORY = "https://github.com/JunLin615/os-optics-lc"


def test_the_project_links_point_at_the_repository():
    # The PyPI page lists [project.urls] as the package's links (Project-URL in the wheel's METADATA): without them it
    # had none. Source, issues and changelog are those of this repository.
    with open(Path(__file__).resolve().parents[1] / "pyproject.toml", "rb") as f:
        urls = tomllib.load(f)["project"]["urls"]
    assert urls["Source"] == REPOSITORY
    assert urls["Issues"] == f"{REPOSITORY}/issues"
    assert urls["Changelog"] == f"{REPOSITORY}/blob/main/CHANGELOG.md"
    assert urls["Documentation"] == f"{REPOSITORY}#readme"
    assert all(url.startswith("https://") for url in urls.values())
