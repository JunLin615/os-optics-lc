"""Which jobs a change starts: runs the selection step of ``ci.yml`` as it is written there, in throwaway git
repositories. Standard library only (``python3 .github/tests/test_ci_selection.py``); it is not part of the package's
test suite and not in the sdist.
"""

import json
import os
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
    "src/os_optics_lc/__init__.py": "from .cell import Cell\nfrom .fit import StrokeFit, fit_stroke\n",
    "src/os_optics_lc/_version.py": "__version__ = '1'\n",
    "src/os_optics_lc/cell.py": "class Cell: ...\n",
    "src/os_optics_lc/fit.py": "from .cell import Cell\n",
    "src/os_optics_lc/engine.py": "from .cell import Cell\n",
    "tests/conftest.py": "# fixtures\n",
    "tests/test_fit.py": "from os_optics_lc import fit_stroke\n",
    "tests/test_engine.py": "from os_optics_lc.engine import to_modulator_model\n",
}


def selection_script() -> str:
    """The ``run`` block of the step ``select``."""

    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "id: select")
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

    def run_step(self, event="pull_request", action="synchronize", head="", landed=""):
        output = self.bin.parent / "output"
        output.write_text("", encoding="utf-8")
        env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "EVENT": event, "ACTION": action,
               "PR_HEAD": head, "LANDED": landed, "GITHUB_REPOSITORY": "o/r", "GITHUB_OUTPUT": str(output),
               "GITHUB_STEP_SUMMARY": str(self.bin.parent / "summary")}
        # GitHub runs a "shell: bash" step with these options.
        done = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", selection_script()],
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
            "engine test": ({"tests/test_engine.py": "# changed\n"}, WITH_ENGINE),
            "deleted engine test": ({"tests/test_engine.py": None}, WITH_ENGINE),
            "adapter": ({"src/os_optics_lc/engine.py": "from .cell import Cell\n# changed\n"}, WITH_ENGINE),
            "package interface": ({"src/os_optics_lc/__init__.py": "from .cell import Cell\n"}, WITH_ENGINE),
            "version": ({"src/os_optics_lc/_version.py": "__version__ = '2'\n"}, FULL),
            "fixtures": ({"tests/conftest.py": "# changed\n"}, FULL),
            "metadata": ({"pyproject.toml": "[project]\nname = 'x'\n"}, FULL),
            "unknown path": ({"tools/new.py": "\n"}, FULL),
            "unusual name": ({"docs/a\tb.md": "\n"}, FULL),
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

    def test_an_unknown_event_fails(self):
        done, out = self.run_step(event="push", action="")
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(out, {})


if __name__ == "__main__":
    unittest.main()
