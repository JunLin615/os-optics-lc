# Changelog

## Unreleased (0.1.0.dev0, not published)

### Added

- **Cell inputs**: `Material` (Cauchy `n_o`/`n_e`, `K11`, `K33`, `eps_par`, `eps_perp`), `Cell` (ECB or VA,
  strong-anchoring pretilt, alignment azimuth, mirror reflectance, plain cover layers, incident index), `DriveMap`
  (linear or table gray level -> RMS voltage).
- **Director solver** `solve_director`: 1D Frank-Oseen splay-bend energy with the self-consistent field across the
  non-uniform permittivity, damped Newton with the analytic Hessian, stated residual tolerance; `discrete_threshold_v`.
- **Reflective optics** `reflect`: normal-incidence Jones round trip and an own Berreman 4x4 implementation (oblique
  incidence, interface reflections), fields normalized to an ideal mirror at the reference plane, `exp(-i omega t)`.
- **Tables and patterns** `lookup_table`, `pattern_field` (local 1D approximation).
- **Stroke fit** `fit_stroke`: gap and/or extraordinary-index dispersion from multi-wavelength full strokes, with an
  identifiability statement.
- **os-optics adapter** `os_optics_lc.engine`: `to_phase_response` (`TabulatedPhaseResponseV1`),
  `to_modulator_model` (`ModulatorModelV1`), `device_plane_field`; lazy import of os-optics.
- **Reflected power of a device-plane field**: `DevicePlaneField.reflected_power_ratio` (`fill_factor * sum |E_out|^2
  / sum |E_in|^2`, the os-optics `delivered_relative_power` times the reflectance) and `DevicePlaneField.incident`.
- **Library vs engine equivalence** (`tests/test_engine_equivalence.py`, skipped without the os-optics
  `MODULATOR_FIELD` analysis). A declared `MODULATOR` with a `FILE` pattern is run and analysed through
  `run_optical_project`, `load_run` and `RunResults.modulator_field`. The direct library field, the adapter field and
  the engine's `DEVICE_PLANE` field agree for a uniform gray and a phase grating, including pixel indexing, phase sign,
  polarization basis and power normalization. A library table calibrated to the analytic linear phase and the engine's
  native `LINEAR` response give the same `FOURIER_LENS` and `ORDERS` results. README section *Using with os-optics*
  documents the handoff interface and the evidence.

- **CI engine job**: on Python 3.11 and 3.13, builds os-optics from its public source commit
  `c14a4808e2753e12a5cb691e66e06c8c55329cb5` (0.15.0, Engine build id checked) with that commit's
  `scripts/build_dist.py`, installs it into the locked environment (the locked packages unchanged, checked) and runs
  the full suite with `OS_OPTICS_LC_REQUIRE_ENGINE=1`. That variable (`tests/conftest.py`) makes any skipped test fail
  and requires the `engine` tests to be collected; the adapter tests in `tests/test_engine.py` now carry the `engine`
  marker too. The `test` job still runs the locked environment without os-optics and builds the sdist and wheel;
  its checkout no longer persists credentials.

### Fixed

- **Director convergence on fine grids**: the residual's roundoff floor grows as `eps n_z^2` and passed the default
  `1e-10` near `n_z = 384`, so finer grids raised `RuntimeError` after 400 iterations. A stable point now also counts
  as converged when its full Newton step is below `tol / 8` rad, and the converged state takes that step (polish).
  `DirectorProfile.step_rad` reports it; `lookup_table` sampling adds `director_max_step_rad`.
- **Stable engine table text**: `to_phase_response` wrote phases and amplitudes to 15 significant digits, below the
  solver's accuracy, so BLAS kernels and the numpy/scipy versions of the two CI legs changed up to 77 of 256 entries
  (and the model's digest). They are now written on a fixed `1e-9` grid (`TABLE_QUANTUM`, `quantized_text`); the
  `source` text states it. README *Conventions* gives the resolution and the remaining rounding-boundary risk.
- **Per-pixel incident arrays**: `pattern_field` built the table of a `(rows, columns, 2)` incident array for an
  x-polarized wave, so `table.power_ratio` described an unrelated field. The table now uses the modulated-axis default
  (documented), and `PatternField.power_ratio` gives the pattern's own reflected over incident power.
- **Stokes wording**: `S3 > 0` is `arg(E_y) - arg(E_x) = +90 deg` (left circular facing the source, os-optics
  `s3 = +1`), not "E_y leads E_x" in time under `exp(-i omega t)`. The computed sign is unchanged and now pinned.
- **Equivalence evidence wording**: the calibrated ideal-limit table matches its targets by construction; the section
  is described as an engine `TABLE` vs native `LINEAR` path check, and a new uncalibrated analytic check compares an
  undeformed cell's engine table with `2 k0 (n_e - n_o) d` at four wavelengths.

### Removed

- **The `engine` extra**: it resolved os-optics 0.14, which the adapter refuses, and an `os-optics>=0.15` extra cannot
  be locked before that release. Install os-optics >= 0.15 separately. The CI `test` job runs without it (the adapter
  and equivalence tests that need it skip there); the CI `engine` job installs it from source and runs them.
