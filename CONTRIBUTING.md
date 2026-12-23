# Contributing

How to set up, test and structure a change is in the README
([Test from source](README.md#test-from-source), [Development](README.md#development)); releases and the documentation
rules are in [RELEASING.md](RELEASING.md). This file holds the CI policy.

## CI policy and budget

CI is `.github/workflows/ci.yml`. It serves a fast answer to the author at a known cost, without giving up a check that
protects a result.

| Target | Value |
| --- | --- |
| Feedback on an ordinary pull request | median 5 min, 90th percentile 10 min |
| Feedback on a prose-only change | 2 min |
| Runner minutes per revision of an ordinary pull request | median at most 6 (an initial target) |

These are targets to steer by. They are not a timeout, not another check, and never a reason to lower coverage, a
tolerance or an assertion.

### What runs when

The `changes` job compares a pull request with its base and starts only the jobs that exercise what changed or what
reads it. The widest row that applies to any changed path decides; a deleted file and both names of a renamed one count.

| Change | `test` (library without os-optics, build) | `engine` (full suite with os-optics) |
| --- | --- | --- |
| **Prose** in any Markdown file, deleting a document, `release.yml` | none | none |
| **A copyable example** in a Markdown file; deleting `README.md` | 3.11, 3.13 | none |
| **A library module or test the engine does not reach**: a module no other module imports and no test file that mentions the engine uses (`fit.py`), a test file that does not mention the engine (`test_cell.py`, `test_fit.py`) | 3.11, 3.13 | none |
| **A module or test the engine reaches** (`engine.py`, `__init__.py`, `optics.py`, `fidelity.py`, `test_engine.py`, `test_subpixel.py`), an example that uses the engine | 3.13 | pinned commit on 3.11, os-optics `main` on 3.13 |
| **Broad risk**: `_version.py`, `tests/conftest.py`, `pyproject.toml`, `uv.lock`, `ci.yml`, `.github/tests/`, a file in a subdirectory of `src/os_optics_lc/` or `tests/`, any path not named here, no base to compare with | 3.11, 3.13 | pinned commit on 3.11 and 3.13, os-optics `main` on 3.13 |

- The `engine` job runs every test of the `test` job and more, so an ordinary change does not repeat both jobs on both
  Python versions. `test` still runs once: it alone shows that the library and its tests work without os-optics. Each
  supported version keeps one run that does not depend on the moving os-optics `main`. The two combinations left out
  (`test` on 3.11, the pinned engine on 3.13) run on every broad-risk change, and so for every release, which changes
  `_version.py`.
- A module reaches the engine when another module imports it at any indentation (`engine.py` imports `fidelity.py`
  inside a function), with `from . import`, or as `os_optics_lc.<module>`, or when a test file that mentions the
  engine names it or a name `__init__.py` exports from it. An export over several lines, or a search that fails,
  counts as reaching it. The engine job's os-optics `main` entry is the one that requires the `engine_jones` and
  `engine_subpixel` tests to run, so every change that reaches the engine runs it.
- A copyable example is a code-block line, or inline code that starts with `pip install`, `python -m`,
  `uv sync|run|build|pip`, `pytest` with arguments, `os-optics` with a subcommand or `OS_OPTICS_LC_REQUIRE_ENGINE=`. No
  job runs the Python example in the README's *Scope*: run a changed one from the checkout (`uv run --no-sync python`).
- **Landing on `main`**: closing a merged pull request runs the same selection on the commit that landed, compared with
  `main` before it. `main` is not protected and may have moved since the pull request ran. Any other close starts no
  job, and a direct push to `main` runs no check.
- **Weekly on `main`, and a manual run on its branch**: only `engine (Python 3.13, os-optics main)`, to notice a change
  on the os-optics side.
- **Release**: the Release workflow builds and checks the distributions ([RELEASING.md](RELEASING.md)). Its manual run
  is a rehearsal, not a check of a change.
- A newer push to an open pull request cancels the older run. Nothing else is cancelled.

No check is required by a branch rule, so read the `gate` result before merging. `gate` runs on every pull request
revision and landing, also after a failure or a cancellation, and passes only when `changes` succeeded, every job entry
it selected is in the run by name and succeeded, and every job it did not select was skipped. A failed, cancelled,
skipped or missing entry the change needed fails it, and so does a failed `changes` job, which means nothing was
checked. Jobs the selection skipped need no waiting. The step summary of `changes` gives the reasons, that of `gate`
the entries it checked. If a branch rule is added later, require `gate`, not the individual jobs, whose names depend
on the selection.

### Changing CI

- State in the pull request what a new or changed check catches, its trigger and frequency, its runner minutes, and
  what it displaces or where a displaced check still runs. Remove duplicated work before splitting a job into shards.
- `.github/tests/test_ci_selection.py` runs the selection on sample changes and the gate on sample results; extend it
  with a new rule (`python3 .github/tests/test_ci_selection.py`; the gate tests need `jq`). The `changes` job runs it
  on every broad-risk change, which includes every change of `ci.yml` and of that file.
- A broad-risk change may exceed the targets. Record the reason and the actual cost in the pull request.
- When a job takes more than 15 minutes including setup, find where the time goes: remove duplicated work first, then
  narrow the job to the inputs it checks, then split it by measured cost. This is a diagnostic, not a timeout.

### Measuring and drift

- Feedback time runs from the creation of the first workflow run for a revision to the end of its last selected job,
  queues included. Report the median and the nearest-rank 90th percentile of first-attempt successes, with the count.
- Runner minutes are the sum of the job durations of one revision's validation runs. Keep prose, ordinary, broad-risk
  and release changes apart, and report the total per landed pull request (all revisions, retries and the landing run)
  separately.
- Use the existing Actions records; add no CI to measure CI.
- Review at a release, or when the ordinary 90th percentile misses its target two weeks in a row: look at the slowest
  steps, repeated work and regressions that escaped, then tune the selection or restore the check that would have caught
  them, and record exceptions.

### Local runs

A green CI run on the same tree need not be repeated by hand. A local pass does not replace a hosted job the change
selects.
