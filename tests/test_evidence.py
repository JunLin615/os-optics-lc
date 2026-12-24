"""The evidence file of the engine comparison tests (conftest.py): its table and where it goes. No engine needed."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

from conftest import engine_revision, evidence_markdown


def test_the_evidence_table_states_each_figure_its_bound_and_the_engine():
    text = evidence_markdown([("test_a", "engine vs adapter field", 7.06e-10, 5e-9), ("test_a", "power", 2e-9, 1e-9)],
                             "os-optics 9.9, Engine build 9.9+abc")
    lines = text.splitlines()
    assert lines[0] == "### Engine comparison figures (os-optics 9.9, Engine build 9.9+abc)"
    assert lines[4] == "| `test_a` | engine vs adapter field | 7.06e-10 | 5e-09 | yes |"
    assert lines[5].endswith("| 2e-09 | 1e-09 | NO |")  # a figure past its bound is marked, not hidden
    assert engine_revision().startswith("os-optics ")


def test_the_evidence_file_is_written_only_when_named(tmp_path):
    # a session whose test records a figure: the file OS_OPTICS_LC_EVIDENCE names gets the table; unset, nothing
    (tmp_path / "test_figure.py").write_text(textwrap.dedent("""
        def test_figure(evidence):
            evidence("a figure", 1.5e-10, 1e-9)
    """))
    shutil.copy(Path(__file__).with_name("conftest.py"), tmp_path / "conftest.py")
    target = tmp_path / "evidence.md"
    for named in (False, True):
        env = {"OS_OPTICS_LC_EVIDENCE": str(target)} if named else {}
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path / "test_figure.py")],
                       cwd=tmp_path, check=True, capture_output=True,
                       env={k: v for k, v in os.environ.items() if not k.startswith("OS_OPTICS_LC_")} | env)
        assert target.exists() == named
    assert "| `test_figure` | a figure | 1.5e-10 | 1e-09 | yes |" in target.read_text(encoding="utf-8")
