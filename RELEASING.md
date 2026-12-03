# Releasing (maintainers)

`.github/workflows/release.yml` publishes to PyPI through Trusted Publishing (project `os-optics-lc`, workflow
`release.yml`, environment `pypi`; no token). Only a published GitHub release publishes.

- Before the first release, give the GitHub environment `pypi` a required reviewer and limit its deployments to `v*`
  tags. PyPI checks only the repository, the workflow file name and the environment name.
- Rehearse at any time: run **Release** manually on `main` with a tag name, e.g. `v0.1.0.dev0` for the current
  source. The tag need not exist. The run builds, checks and smoke-tests the distributions and never publishes.
- To release: in a pull request, set `__version__` in `src/os_optics_lc/_version.py` to the release version (no `.devN`),
  give the `CHANGELOG.md` section and the `README.md` status line that version, and merge. Then tag the merge commit
  `v<version>` and publish a GitHub release for it. A tag that differs from the built version, or does not name a
  commit on `main`, fails the build before anything is published.
- If the publish job fails after uploading only one of the two files, re-run that failed job. It uploads the same
  pinned bytes again, and PyPI accepts a re-upload of an identical file. A file name that PyPI already has can never
  take different bytes, even after deletion. A changed build therefore needs a new version.
