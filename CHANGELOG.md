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
