"""Which jobs a change starts, and when the gate passes: runs the selection step and the gate step of ``ci.yml`` as
they are written there, in throwaway git repositories. Standard library only, plus ``jq`` for the gate
(``python3 .github/tests/test_ci_selection.py``); it is not part of the package's test suite and not in the sdist.
"""

import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / "workflows" / "ci.yml"

BOTH = ("3.11", "3.13")
NONE = ((), ())
TEST_ONLY = (BOTH, ())
WITH_ENGINE = (("3.13",), ("3.11",))
FULL = (BOTH, BOTH)

FILES = {
    "README.md": "# Package\n\nProse.\n\n```\nuv run pytest\n```\n",
    "docs/guide.md": "Prose about the engine.\n",
    "pyproject.toml": "[project]\n",
    "src/os_optics_lc/__init__.py": ("from .cell import Cell\nfrom .fit import StrokeFit, fit_stroke\n"
                                     "from .wide import (\n    Wide,\n)\n"),
    "src/os_optics_lc/_version.py": "__version__ = '1'\n",
    "src/os_optics_lc/cell.py": "class Cell: ...\n",
    "src/os_optics_lc/device.py": "from . import rel\n",
    "src/os_optics_lc/fidelity.py": "from .cell import Cell\n",
    "src/os_optics_lc/fit.py": "from .cell import Cell\n",
    "src/os_optics_lc/engine.py": "from .cell import Cell\n\n\ndef export():\n    from .fidelity import matrix\n",
    "src/os_optics_lc/rel.py": "x = 1\n",
    "src/os_optics_lc/thermal.py": "x = 1\n",
    "src/os_optics_lc/wide.py": "class Wide: ...\n",
    "tests/conftest.py": "# fixtures\n",
    "tests/test_fit.py": "from os_optics_lc import fit_stroke\n",
    "tests/test_engine.py": "from os_optics_lc.engine import to_modulator_model\n",
    # an engine test outside test_engine*.py, as tests/test_coupling.py and tests/test_subpixel.py are
    "tests/test_thermal.py": "from conftest import engine\nfrom os_optics_lc.thermal import x\n",
}


def step_script(marker: str = "id: select") -> str:
    """The ``run`` block of the step with the line ``marker`` (the selection step by default)."""

    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == marker)
    start = next(i for i in range(start, len(lines)) if lines[i].strip() == "run: |")
    indent = len(lines[start]) - len(lines[start].lstrip())
    block = []
    for line in lines[start + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        block.append(line)
    return textwrap.dedent("\n".join(block)) + "\n"


class Selection(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.repo = Path(scratch.name, "repo")
        self.bin = Path(scratch.name, "bin")
        self.bin.mkdir()
        self.command("sleep", "exit 0")
        self.git("init", "-q", "-b", "main", str(self.repo), cwd=scratch.name)
        self.before = self.commit(FILES)

    def git(self, *args, cwd=None):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
        done = subprocess.run(["git", *identity, *args], cwd=cwd or self.repo, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    def command(self, name, body):
        path = self.bin / name
        path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    def commit(self, changes):
        """Commit ``{path: text}``; the text ``None`` deletes the path."""

        for name, text in changes.items():
            path = self.repo / name
            if text is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "change")
        return self.git("rev-parse", "HEAD")

    def merge(self, changes):
        """Merge a branch with ``changes`` into ``main``, as GitHub's test merge does. ``main`` moved meanwhile, in a file
        that would select everything if it were counted."""

        self.git("checkout", "-q", "-B", "topic", self.before)
        head = self.commit(changes)
        self.git("checkout", "-q", "-B", "main", self.before)
        self.commit({"uv.lock": "main moved\n"})
        self.git("merge", "-q", "--no-ff", "-m", "merge", "topic")
        return head

    def run_step(self, event="pull_request", action="synchronize", head="", landed="", suite=""):
        output = self.bin.parent / "output"
        output.write_text("", encoding="utf-8")
        env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "EVENT": event, "ACTION": action,
               "PR_HEAD": head, "LANDED": landed, "SUITE": suite, "GITHUB_REPOSITORY": "o/r", "GITHUB_OUTPUT": str(output),
               "GITHUB_STEP_SUMMARY": str(self.bin.parent / "summary")}
        # GitHub runs a "shell: bash" step with these options.
        done = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step_script()],
                              cwd=self.repo, env=env, capture_output=True, text=True)
        return done, dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())

    def planned(self, **event):
        """``(test, pinned engine)``: the Python versions each job runs on, none when it is skipped."""

        done, out = self.run_step(**event)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return tuple(tuple(json.loads(out[f"{job}_python"])) if out[job] == "true" else () for job in ("test", "engine"))

    def test_open_pull_request(self):
        cases = {
            "prose": ({"docs/guide.md": "New prose about the engine, `pytest` too.\n"}, NONE),
            "deleted document": ({"docs/guide.md": None}, NONE),
            "release workflow": ({".github/workflows/release.yml": "name: Release\n"}, NONE),
            "example": ({"README.md": "```\nuv run pytest -q\n```\n"}, TEST_ONLY),
            "engine example": ({"README.md": "Run `python -m pip install os-optics-lc[engine]`.\n"}, WITH_ENGINE),
            "deleted package readme": ({"README.md": None}, TEST_ONLY),
            "library module alone": ({"src/os_optics_lc/fit.py": "from .cell import Cell\n\n"}, TEST_ONLY),
            "library test": ({"tests/test_fit.py": "# changed\n"}, TEST_ONLY),
            "module the engine adapter uses": ({"src/os_optics_lc/cell.py": "class Cell: x = 1\n"}, WITH_ENGINE),
            # imported inside a function, as engine.py imports fidelity.py
            "module the adapter imports late": ({"src/os_optics_lc/fidelity.py": "# changed\n"}, WITH_ENGINE),
            "module imported as a name": ({"src/os_optics_lc/rel.py": "x = 2\n"}, WITH_ENGINE),
            "module an engine test elsewhere uses": ({"src/os_optics_lc/thermal.py": "x = 2\n"}, WITH_ENGINE),
            "module exported over several lines": ({"src/os_optics_lc/wide.py": "class Wide: x = 1\n"}, WITH_ENGINE),
            "engine test elsewhere": ({"tests/test_thermal.py": FILES["tests/test_thermal.py"] + "# c\n"}, WITH_ENGINE),
            "engine test": ({"tests/test_engine.py": "# changed\n"}, WITH_ENGINE),
            "deleted engine test": ({"tests/test_engine.py": None}, WITH_ENGINE),
            "adapter": ({"src/os_optics_lc/engine.py": "from .cell import Cell\n# changed\n"}, WITH_ENGINE),
            "package interface": ({"src/os_optics_lc/__init__.py": "from .cell import Cell\n"}, WITH_ENGINE),
            "version": ({"src/os_optics_lc/_version.py": "__version__ = '2'\n"}, FULL),
            "fixtures": ({"tests/conftest.py": "# changed\n"}, FULL),
            "metadata": ({"pyproject.toml": "[project]\nname = 'x'\n"}, FULL),
            "unknown path": ({"tools/new.py": "\n"}, FULL),
            "test data in a subdirectory": ({"tests/data/table.json": "{}\n"}, FULL),
            "package subdirectory": ({"src/os_optics_lc/sub/x.py": "\n"}, FULL),
            "package data file": ({"src/os_optics_lc/py.typed": "\n"}, FULL),
            "prose with a build input": ({"docs/guide.md": "x\n", ".gitignore": "x\n"}, FULL),
            # both sides of a rename count, not only the harmless new one
            "module renamed to a document": (
                {"src/os_optics_lc/cell.py": None, "docs/cell.md": FILES["src/os_optics_lc/cell.py"]}, WITH_ENGINE),
            "metadata renamed to a document": ({"pyproject.toml": None, "docs/p.md": FILES["pyproject.toml"]}, FULL),
        }
        for name, (changes, expected) in cases.items():
            with self.subTest(name):
                head = self.merge(changes)
                self.assertEqual(self.planned(head=head), expected)

    @unittest.skipIf(os.name == "nt", "Windows cannot create a filename containing a tab")
    def test_unusual_name(self):
        head = self.merge({"docs/a\tb.md": "\n"})
        self.assertEqual(self.planned(head=head), FULL)

    def test_engine_markers(self):
        self.before = self.commit({
            "tests/test_extra.py": "from conftest import engine_subpixel\nfrom os_optics_lc import fit_stroke\n",
        })
        head = self.merge({"src/os_optics_lc/fit.py": "# changed\n"})
        self.assertEqual(self.planned(head=head), WITH_ENGINE)
        for marker in ("engine_jones", "engine_subpixel"):
            head = self.merge({"tests/test_marker.py": f"from conftest import {marker}\n"})
            self.assertEqual(self.planned(head=head), WITH_ENGINE)

    def test_reexport_in_relative_import(self):
        self.before = self.commit({"src/os_optics_lc/device.py": "from . import fit_stroke\n"})
        head = self.merge({"src/os_optics_lc/fit.py": "# changed\n"})
        self.assertEqual(self.planned(head=head), WITH_ENGINE)

    def test_multiline_relative_import(self):
        self.before = self.commit({"src/os_optics_lc/device.py": "from . import (\n    fit,\n)\n"})
        head = self.merge({"src/os_optics_lc/fit.py": "# changed\n"})
        self.assertEqual(self.planned(head=head), WITH_ENGINE)

    def test_open_pull_request_without_a_known_base(self):
        head = self.commit({"docs/guide.md": "prose\n"})
        self.assertEqual(self.planned(head=head), FULL)  # not a merge commit

    def test_open_pull_request_merge_of_another_head(self):
        self.merge({"docs/guide.md": "prose\n"})
        self.assertEqual(self.planned(head=self.before), FULL)
        self.assertEqual(self.planned(head=""), FULL)

    def test_landed_merge_commit(self):
        head = self.merge({"docs/guide.md": "prose\n"})
        landed = self.git("rev-parse", "HEAD")
        self.assertEqual(self.planned(action="closed", head=head, landed=landed), NONE)

    def test_landed_squash(self):
        landed = self.commit({"tests/test_fit.py": "# changed\n"})
        event = dict(action="closed", head="f" * 40, landed=landed)
        self.command("gh", f"echo {self.before}")
        self.assertEqual(self.planned(**event), TEST_ONLY)
        self.command("gh", f"echo {'e' * 40}")  # recorded, but not in the checkout
        self.assertEqual(self.planned(**event), FULL)
        self.command("gh", "exit 1")
        self.assertEqual(self.planned(**event), FULL)

    def test_landed_commit_is_the_one_checked_out(self):
        done, out = self.run_step(action="closed", head="f" * 40, landed=self.before[::-1])
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(out, {})

    def test_manual_and_scheduled_runs_start_the_engine_only(self):
        for event in ("workflow_dispatch", "schedule"):
            done, out = self.run_step(event=event, action="")
            self.assertEqual((done.returncode, out["test"], out["engine"]), (0, "false", "true"))

    def test_manual_suites(self):
        for suite, expected in {"library": TEST_ONLY, "full": FULL}.items():
            with self.subTest(suite):
                self.assertEqual(self.planned(event="workflow_dispatch", action="", suite=suite), expected)
        done, out = self.run_step(event="workflow_dispatch", action="", suite="engine-main")
        self.assertEqual((done.returncode, out["test"], out["engine"], out["full"]), (0, "false", "true", "false"))
        done, out = self.run_step(event="workflow_dispatch", action="", suite="other")
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(out, {})

    def test_an_unknown_event_fails(self):
        done, out = self.run_step(event="push", action="")
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(out, {})


@unittest.skipUnless(shutil.which("jq"), "the gate step needs jq (present on GitHub's runners)")
class Gate(unittest.TestCase):
    PR_JOBS = ("test (Python 3.13)", "engine (Python 3.11)", "engine (Python 3.13, os-optics main)")

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)
        (self.dir / "bin").mkdir()

    def gate(self, jobs=None, event="pull_request", changes="success", test=("true", "success", '["3.13"]'),
             engine=("true", "success", '["3.11"]'), suite=""):
        """Run the gate step; ``jobs`` is ``{name: conclusion}`` as the run's job list gives it, None: unreadable."""

        gh = self.dir / "bin" / "gh"
        listing = "".join(f"{name}\t{conclusion}\n" for name, conclusion in (jobs or {}).items())
        (self.dir / "jobs").write_text(listing, encoding="utf-8")
        gh.write_text("#!/bin/sh\n" + (f"cat '{self.dir / 'jobs'}'\n" if jobs is not None else "exit 1\n"), encoding="utf-8")
        gh.chmod(0o755)
        env = {**os.environ, "PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}", "EVENT": event, "SUITE": suite,
               "CHANGES": changes,
               "TEST": test[0], "TEST_RESULT": test[1], "TEST_PYTHON": test[2], "ENGINE": engine[0],
               "ENGINE_RESULT": engine[1], "ENGINE_PYTHON": engine[2], "RUN_ID": "1", "GITHUB_REPOSITORY": "o/r",
               "GITHUB_STEP_SUMMARY": str(self.dir / "summary")}
        done = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c",
                               step_script("- name: Check the selected jobs")], env=env, capture_output=True, text=True)
        return done.returncode

    def test_every_selected_entry_succeeded(self):
        jobs = {name: "success" for name in self.PR_JOBS}
        self.assertEqual(self.gate({"changes": "success", **jobs}), 0)

    def test_a_selected_entry_missing_failed_or_cancelled(self):
        for name in self.PR_JOBS:
            for conclusion in (None, "failure", "cancelled", "skipped"):
                with self.subTest(name=name, conclusion=conclusion):
                    jobs = {n: "success" for n in self.PR_JOBS if n != name or conclusion}
                    if conclusion:
                        jobs[name] = conclusion
                    self.assertEqual(self.gate(jobs), 1)

    def test_job_results(self):
        jobs = {name: "success" for name in self.PR_JOBS}
        self.assertEqual(self.gate(jobs, engine=("true", "skipped", '["3.11"]')), 1)
        self.assertEqual(self.gate(jobs, test=("true", "cancelled", '["3.13"]')), 1)
        self.assertEqual(self.gate(jobs, changes="failure", test=("", "skipped", ""), engine=("", "skipped", "")), 1)
        self.assertEqual(self.gate(jobs, changes="cancelled", test=("", "skipped", ""), engine=("", "skipped", "")), 1)
        self.assertEqual(self.gate(None), 1)  # the job list cannot be read

    def test_nothing_selected(self):
        none = ("false", "skipped", '["3.11", "3.13"]')
        self.assertEqual(self.gate(None, test=none, engine=none), 0)  # reads no job list
        self.assertEqual(self.gate(None, test=none, engine=("false", "success", "[]")), 1)

    def test_manual_run_needs_the_main_entry_only(self):
        jobs = {"engine (Python 3.13, os-optics main)": "success"}
        test = ("false", "skipped", '["3.13"]')
        self.assertEqual(self.gate(jobs, event="workflow_dispatch", test=test), 0)
        self.assertEqual(self.gate({}, event="schedule", test=test), 1)

    def test_full_manual_run_needs_the_pinned_entries_too(self):
        both = ("true", "success", '["3.11", "3.13"]')
        names = [f"{job} (Python {v})" for job in ("test", "engine") for v in BOTH]
        jobs = {name: "success" for name in (*names, "engine (Python 3.13, os-optics main)")}
        manual = dict(event="workflow_dispatch", suite="full", test=both, engine=both)
        self.assertEqual(self.gate(jobs, **manual), 0)
        for name in jobs:
            with self.subTest(name):
                self.assertEqual(self.gate({n: c for n, c in jobs.items() if n != name}, **manual), 1)


if __name__ == "__main__":
    unittest.main()
