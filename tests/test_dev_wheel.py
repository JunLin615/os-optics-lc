"""``scripts/dev_wheel.py``: selecting and staging sources (nothing is built or downloaded here)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "dev_wheel.py"
if not SCRIPT.is_file():  # the source distribution has the tests without scripts/
    pytest.skip("needs a checkout", allow_module_level=True)

spec = importlib.util.spec_from_file_location("dev_wheel", SCRIPT)
dev_wheel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev_wheel)
ENGINE = dev_wheel.ENGINE


def git(folder: Path, *args: str) -> str:
    identity = ("-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false")
    return subprocess.run(["git", "-C", str(folder), *identity, *args], capture_output=True, text=True,
                          check=True).stdout.strip()


@pytest.fixture
def checkout(tmp_path) -> Path:
    """A small os-optics repository with one commit."""
    folder = tmp_path / "checkout"
    (folder / "src/os_optics").mkdir(parents=True)
    (folder / "src/os_optics/_version.py").write_text('__version__ = "7.1.0"\n', encoding="utf-8")
    git(folder, "init", "-q")
    git(folder, "add", ".")
    git(folder, "commit", "-qm", "one")
    return folder


@pytest.fixture
def scratch(tmp_path) -> Path:
    (tmp_path / "scratch").mkdir()
    return tmp_path / "scratch"


def test_a_clean_checkout_is_its_commit(checkout, scratch):
    record, repo = dev_wheel.from_checkout(ENGINE, checkout, scratch)
    assert record["commit"] == git(checkout, "rev-parse", "HEAD") and "local_edits" not in record
    folder = dev_wheel.stage(ENGINE, record, repo, scratch)
    version = dev_wheel.set_version(ENGINE, folder, record)
    assert version.startswith("7.1.0+git.")
    assert version in (folder / "src/os_optics/_version.py").read_text(encoding="utf-8")
    assert "git" not in (checkout / "src/os_optics/_version.py").read_text(encoding="utf-8")


def test_local_edits_are_built_and_stated(checkout, scratch):
    (checkout / "src/os_optics/new.py").write_text("x = 1\n", encoding="utf-8")
    before = git(checkout, "status", "--porcelain", "-uall")
    record, repo = dev_wheel.from_checkout(ENGINE, checkout, scratch)
    assert record["local_edits"] == ["src/os_optics/new.py"]
    folder = dev_wheel.stage(ENGINE, record, repo, scratch)
    assert (folder / "src/os_optics/new.py").is_file()
    assert dev_wheel.set_version(ENGINE, folder, record).endswith(f".d{record['tree'][:7]}")
    assert git(checkout, "status", "--porcelain", "-uall") == before


def test_a_selected_commit_is_read_from_history_not_from_the_files(checkout, scratch):
    commit = git(checkout, "rev-parse", "HEAD")
    (checkout / "src/os_optics/_version.py").write_text('__version__ = "8.0.0"\n', encoding="utf-8")
    sources = {"commits": {ENGINE: {"commit": commit, "path": str(checkout)}}, "builds": {}}
    record, repo = dev_wheel.from_sources(ENGINE, sources, scratch)
    folder = dev_wheel.stage(ENGINE, record, repo, scratch)
    assert dev_wheel.set_version(ENGINE, folder, record).startswith("7.1.0+git.")


def test_edits_that_changed_since_the_selection_are_refused(checkout, scratch):
    (checkout / "new.py").write_text("x = 1\n", encoding="utf-8")
    record, _ = dev_wheel.from_checkout(ENGINE, checkout, scratch)
    sources = {"commits": {ENGINE: record}, "builds": {}}
    assert dev_wheel.from_sources(ENGINE, sources, scratch)[0] == record
    (checkout / "new.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(dev_wheel.DevWheelError, match="changed"):
        dev_wheel.from_sources(ENGINE, sources, scratch)


def test_a_missing_source_stops_the_run(checkout, tmp_path, capsys):
    for commits in ({}, {ENGINE: {"commit": "0" * 40, "path": str(checkout)}}, {ENGINE: "main"}):
        file = tmp_path / "sources.json"
        file.write_text(json.dumps({"commits": commits}), encoding="utf-8")
        assert dev_wheel.main(["--out", str(tmp_path / "out"), "--sources", str(file)]) == 1
        assert ENGINE in capsys.readouterr().err
        assert not (tmp_path / "out").exists()


def test_a_failed_run_leaves_no_earlier_record(tmp_path):
    record, file = tmp_path / "os-optics-lc.build.json", tmp_path / "sources.json"
    for path in (record, file):
        path.write_text('{"commits": {}}', encoding="utf-8")
    assert dev_wheel.main(["--out", str(tmp_path), "--sources", str(record)]) == 1
    assert record.is_file()  # the input of the run
    assert dev_wheel.main(["--out", str(tmp_path), "--sources", str(file)]) == 1
    assert file.is_file() and not record.exists()


def test_a_given_wheel_is_checked(tmp_path):
    wheel = tmp_path / "os_optics-7.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("os_optics-7.1.0.dist-info/METADATA", "Name: os-optics\nVersion: 7.1.0\n")
    entry = {"commit": "a" * 40, "path": str(wheel), "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}
    source, built = dev_wheel.given_wheel(ENGINE, {"commits": {ENGINE: "a" * 40}, "builds": {ENGINE: entry}}, tmp_path)
    assert (source["commit"], built["version"]) == ("a" * 40, "7.1.0")
    relative = {"commits": {}, "builds": {ENGINE: entry | {"path": wheel.name}}}
    assert dev_wheel.given_wheel(ENGINE, relative, tmp_path)[1]["path"] == str(wheel)  # from the file's folder
    with pytest.raises(dev_wheel.DevWheelError, match="commit"):
        dev_wheel.given_wheel(ENGINE, {"commits": {ENGINE: "b" * 40}, "builds": {ENGINE: entry}}, tmp_path)
    wheel.write_bytes(wheel.read_bytes() + b"x")
    with pytest.raises(dev_wheel.DevWheelError, match="SHA-256"):
        dev_wheel.given_wheel(ENGINE, {"commits": {}, "builds": {ENGINE: entry}}, tmp_path)


@pytest.mark.parametrize("version, admitted", [("7.1.0+git.abcdef0", True), ("7.2.0+git.abcdef0", False)])
def test_only_a_range_that_excludes_the_engine_is_replaced(tmp_path, version, admitted):
    text = ('[project]\ndependencies = ["numpy>=1"]\n[project.optional-dependencies]\n'
            'engine = ["os-optics>=7,<7.2"]\ntest = ["pytest>=8"]\n')
    (tmp_path / "pyproject.toml").write_text(text, encoding="utf-8")
    requirement = dev_wheel.require_engine(tmp_path, version)
    built = "os-optics>=7,<7.2" if admitted else f"os-optics=={version}"
    assert requirement == {"declared": "os-optics>=7,<7.2", "built": built}
    assert (tmp_path / "pyproject.toml").read_text(encoding="utf-8") == text.replace("os-optics>=7,<7.2", built)
