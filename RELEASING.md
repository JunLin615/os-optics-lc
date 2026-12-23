# Releasing (maintainers)

`.github/workflows/release.yml` publishes to PyPI through Trusted Publishing (project `os-optics-lc`, workflow
`release.yml`, environment `pypi`; no token). Only a published GitHub release publishes.

- The GitHub environment used by the publish job is `pypi`, matching the registered PyPI trusted publisher.
- Rehearse at any time: run **Release** manually on `main` with the tag name `v<version>` of the source's
  `__version__`. When that tag does not exist yet, the run builds the head of `main`; when it exists, it builds the
  tagged commit. The run builds, checks and smoke-tests the distributions and never publishes.
- To release: in a pull request, set `__version__` in `src/os_optics_lc/_version.py` to the release version (no `.devN`),
  give the `CHANGELOG.md` section that version, and merge. Then tag the merge commit `v<version>` and publish a GitHub
  release for it. A tag that differs from the built version, or does not name a commit on `main`, fails the build
  before anything is published.
- Only the release workflow's hashes are release evidence. A local build can differ for reasons outside the source,
  such as another build-backend version. A Windows clone made before `.gitattributes` was added keeps its CRLF working
  files after a pull; refresh a clean one with `git rm --cached -r .` and then `git reset --hard` (two commands, for
  shells without `&&`) before comparing a local build.
- If the publish job fails after uploading only one of the two files, re-run that failed job. It uploads the same
  pinned bytes again, and PyPI accepts a re-upload of an identical file. A file name that PyPI already has can never
  take different bytes, even after deletion. A changed build therefore needs a new version.

## Documentation follows the source

- `README.md` describes the source on `main`. A feature PR writes its final text once, in that PR.
- Do not write release status ("unpublished", "last published", "release candidate", "not yet on PyPI"), copy this
  package's own exact version into install commands, or add placeholder links whose only purpose is a later release
  update. A feature that needs another repository's not-yet-published `main` links that repository's source and gives
  the source-install instruction it needs.
- Real version constraints live in the package metadata (`__version__` in `src/os_optics_lc/_version.py`, read by
  hatch, and the `engine` extra's os-optics range in `pyproject.toml`) and in the workflows: the engine source commit
  and build id are `OS_OPTICS_COMMIT` and `OS_OPTICS_BUILD_ID` in `ci.yml`, checked there. That pin is the evidence for
  the `engine` range at a release. Between releases the `engine (Python 3.13, os-optics main)` check runs the same
  suite against the head of os-optics `main`, so a change on either side that breaks the pair shows up in the next pull
  request that runs the `engine` job (`CONTRIBUTING.md`, *What runs when*) rather than at the next joint release. A
  prose-only pull request runs no engine check, so the same entry also runs weekly on `main` (scheduled) and on demand:
  before a joint release, run the `ci` workflow manually on `main` (*Run workflow*), which runs only that entry. The
  check states the os-optics commit and Engine build id it built in its step summary. GitHub turns off a scheduled
  workflow after 60 days without repository activity; the manual run stays available.
- The release workflow verifies the actual distributions and records its evidence in its workflow run; the GitHub
  release and `CHANGELOG.md` carry the release notes. A release needs no wording-only follow-up PR.
- A stale version number in documentation is deleted rather than updated. A link that points at the wrong feature, or
  an example that does not run, is a defect worth an issue.
