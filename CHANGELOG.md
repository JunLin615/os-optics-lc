# Changelog

## Unreleased

### Added

- **Weighted sub-frame tables (#83).** `os_optics_lc.engine.iter_subframe_phase_responses` samples synchronized
  periodic waveforms on a common time grid at normal incidence (Jones). Each response is a static engine table.
  The caller propagates each instant separately and averages detector intensities with the supplied weights.
- **Efficiency of a solved tile against a 2D target, beside the local 1D answer (#10).** `tile_efficiency(cell, drive,
  wavelength_nm, pitch_um=..., director_3d=Director3D(k22_pn=...), levels=... or target_phase_rad=...)`
  (`os_optics_lc.crosstalk3d`) is the tile analogue of `pattern_efficiency`: it solves one doubly periodic tile with
  `solve_director_tile` and reads, from `tile_response`'s alignment-frame elements, the efficiency into the target order
  `(m_x, m_y)`, the strongest parasitic orders, the a->b leak (`mean |R_ba|^2` and its strongest orders) and the
  overlap with the target field (a vortex, a lens, a 2D blaze, a checkerboard), each beside the local 1D (ideal step)
  answer on the same columns and `n_z` (`TileEfficiency`). The levels can be chosen from a target phase per pixel
  (`levels_for_phase`). A resolution guard, as the row's, refuses columns too coarse for a tile's transitions (the
  round-trip phase, whole turns counted, or the reflected Jones vector changing by more than a `0.9 pi` step between
  neighbouring columns). Nothing else changes (default paths, tables, the engine export). Tests: a one-row tile is
  `pattern_efficiency` on the same grid within `1e-10`; an ECB tile's overlap shortfall and leak fall toward local 1D
  as the pitch grows (0.099 to 0.004 and 0.075 to 0.004 from 4 to 32 um), as does a VA tile's with the azimuth held,
  while with it free a VA tile keeps a twisted state (leak 0.19 at 32 um); the orders of both outputs sum to the mirror
  reflectance within `1e-12`; the efficiencies equal an independent 2D FFT of the `subpixel_samples(...,
  coupling="include")` export within `1.4e-10` in #97 (test bound `1e-9`). Phase resets can trigger the
  resolution guard depending on cell, pitch, pattern and grid. See `docs/MODEL_BOUNDARIES.md`.
- **3D director of a doubly periodic tile of pixels: x-y patterns get fringing, lateral elasticity and twist (#10).**
  `solve_director_tile(cell, voltages_v, pitch_um=..., k22_pn=..., electrode_gap_um=...)` solves the x-y-z director,
  tilt and azimuth both free, and the self-consistent potential of a tile of pixels periodic along both axes
  (`os_optics_lc.director3d`): the Frank-Oseen energy with `K11`, `K22` and `K33`, Gauss's law with the
  director-dependent dielectric tensor, electrodes with gaps along x and y under a common counter electrode, strong
  anchoring at the pretilt and alignment azimuth. The row's discretization extended to three dimensions and its solver
  reused (damped Newton on the saddle-point system, the minimum checked by its inertia, saddles escaped; a solve that
  does not reach a minimum raises). `tile_response` gives each column's reflection (local-column optics) and
  `TileResponse.order_efficiency` a tile's 2D diffraction orders. `subpixel_field` and
  `os_optics_lc.engine.subpixel_samples` take `director_3d=Director3D(k22_pn=...)` for a pattern that varies along both
  axes (the 2D row still refuses one), solved as one tile of a doubly periodic pattern (or edge-extended); the samples
  and the engine's `SubpixelFieldV1` entry are as before (use `coupling="include"`: a twisted column couples the axes).
  `DirectorProfile` gains an optional `azimuth_profile_deg` (a twisted column), which the Jones round trip (a stack of
  turned retarders) and the Berreman method take; untwisted profiles are unchanged bit for bit. Tests: a pattern
  uniform along y is the 2D row on the same grid (within `1e-8`; with the azimuth freed off the axis the tile twists
  below the row's constrained answer, and along the axis a VA row's held azimuth shows as a saddle of the full
  director); a uniform tile is the 1D cell; a 90 deg turn of pattern and alignment turns the solution; grid
  convergence; the gradient and Hessian against finite differences; the minimum check against a dense eigensolve;
  twisted Jones against Berreman; the solved x-y field through the engine's `DEVICE_PLANE`. Cost: a 4 x 4 tile at the
  defaults (4 nodes per pixel per axis, `n_z` 12) with a 1.2 um electrode gap takes 8 to 32 s and about 0.8 GB
  single-threaded; with no gap (or an unresolved one) 10 to 41 s, and a high-contrast ECB checkerboard can reach the
  chart's singular direction after about 2 min and raise. A twisted tile's samples need `coupling="include"`: the a-a
  form (`"omit"`) takes each sample's a-a element against its own pixel's level's b-b element (one constant at normal
  incidence) and refuses a tile whose dropped coupling or change of the b-b element exceeds
  `os_optics_lc.engine.OMIT_TWIST_TOL` (`1e-3` of a sample's field); an untwisted tile passes and gives the 2D row's
  a-a samples. `TileResponse.order_efficiency(m_x, m_y)` is the orders of the a->a element `R_aa` (`output="b"`: a->b). Without the new
  arguments every result, table, payload and hash is unchanged. Limits: `docs/MODEL_BOUNDARIES.md`.
- **Derived answers of the 2D row for patterns: a step's cross-talk kernel and smoothing length, a pattern's
  efficiency against a target (#10).** `step_crosstalk(cell, drive, wavelength_nm, level_pairs, pitch_um=...)` (and
  `voltage_step_crosstalk` for two voltages) solves a periodic row of two runs of pixels and reads, for the rising and
  the falling step, the 10-90 % width, its centre against the electrodes' boundary, the cross-talk kernel `d share /
  ds` and its RMS width, and an equivalent phase smoothing length (an error-function fit), with the share of the step a
  lone pixel reaches and how close the run centres come to the local 1D phases (`StepCrosstalk`, `EdgeTransition`).
  `pattern_efficiency(cell, drive, wavelength_nm, pitch_um=..., levels=... or target_phase_rad=...)` solves one period
  of a periodic row and gives its diffraction efficiency into the target order, the main parasitic orders and the
  overlap with the target field, beside the local 1D (ideal step) answer on the same columns (`PatternEfficiency`).
  Both are opt-in and built on `solve_director_row` / `row_response` unchanged; nothing else changes (default paths,
  tables, the engine export). Tests: an error-function step is read back; at large pitch against the gap a step's
  width settles to a pitch-independent length, its plateaus and a lone pixel reach the local 1D phases, and a blaze's
  first-order deficit falls about as `1 / pitch`; the orders of a lossless cell on an ideal mirror sum to 1 within
  `1e-12`; the efficiencies equal a direct FFT of the solved sub-pixel field and of its engine export. Limits (normal
  incidence, the modulated axis, rows only): `docs/MODEL_BOUNDARIES.md`.
- **2D director of a row of pixels: lateral elasticity and the inter-pixel fringing field (#10).**
  `solve_director_row(cell, voltages_v, pitch_um=..., electrode_gap_um=...)` solves the x-z director and the
  self-consistent potential of a periodic row of pixels together (`os_optics_lc.director2d`): the Frank-Oseen
  splay-bend energy with lateral gradients (plus the twist term, with `k22_pn`, where the alignment azimuth is off the
  pattern axis; the azimuth is held fixed), Gauss's law with the director-dependent dielectric tensor, electrodes with
  gaps under a common counter electrode, strong anchoring. Damped Newton on the saddle-point system, convergence
  stated (residual `1e-9` or a Newton step below `1e-9 / 8` rad), the result checked to be a minimum (the inertia of
  the saddle-point matrix; a saddle is left along its unstable mode and minimized again), and a row that does not
  converge to a minimum raises `RuntimeError`, as `solve_director` does. `row_response` gives each column's reflection in
  the local-column optical approximation and `RowResponse.order_efficiency` a periodic row's diffraction orders.
  `subpixel_field` and `os_optics_lc.engine.subpixel_samples` take `director_2d=Director2D(...)` to solve the
  inter-pixel transition instead of declaring a Gaussian (`fringing_um=0`), for patterns that vary along one axis;
  the samples, their `.npy` file and the engine's `SubpixelFieldV1` entry are as before, and the `source` names the
  solve. Tests: a uniform row reproduces the 1D solver's director, field and phase within `1e-8`; grid convergence;
  the fringing field lowers the phase step between pixel centres, more as the pitch shrinks against the gap (VA 1 /
  5 V: 0.9998 of the local step at 4 gaps, 0.775 at one gap); a step's transition is about 2.7 um wide; a P = 4
  staircase loses first-order light to the zero order; the solution is a minimum with the potential solving Gauss's
  law; the solved field through the engine's `DEVICE_PLANE`. Without the new arguments every result, table, payload and
  hash is unchanged. Limits: `docs/MODEL_BOUNDARIES.md`.
- **Calibration from measured level curves, with the uncertainty carried to the tables (#15).** `fit_cell(cell, drive,
  curves, fit=...)` fits any of the gap, the `n_e` Cauchy coefficients, the pretilt, `K11`, `K33`, `eps_par`,
  `eps_perp`, a drive scale and a drive offset (`CALIBRATION_SCALES`) to measured `PhaseCurve`s: phases of drive levels
  at one wavelength each, with a declared one-sigma uncertainty per point, relative (`"RELATIVE"`: a constant per curve,
  profiled out exactly) or relative to the orthogonal axis (`"ORTHOGONAL"`: the retardance), unwrapped or modulo `2 pi`
  (`wrapped=True`: wrapped residuals, each curve returned on the fitted model's branch, and the levels between which the
  model moves by more than `pi` stated), and at several temperatures under a declared `Thermal` model. The result
  (`CellCalibration`) states each parameter combination the data constrain or leave free, with its one-sigma
  uncertainty, names the model's exact degeneracies (at one temperature, or with permittivities that shift in proportion
  to their values, the director depends on `K11`, `K33`, the permittivities and the drive only through `K33 / K11`,
  `eps_par / eps_perp` and `drive_scale^2 * eps_perp / K11`, or `(drive_scale * V + drive_offset_v)^2 * eps_perp / K11`
  with a fitted offset, `eps_perp / K11` with neither; curves at several temperatures under a `Thermal` with permittivity slopes fix the common scale
  only through those declared slopes, which the fit names in `thermal_slope_combinations` and states), says where the
  fit ends on or near a limit of the model, and gives the covariance over the constrained combinations, `chi2`, the
  degrees of freedom and a consistency test. `table_uncertainty(fit, wavelength_nm, ...)` carries the covariance to a
  table's per-level retardance, retardance relative to level 0 (the engine's `LEVEL_0` column) and amplitude (sigma
  points on the covariance's principal axes: the linear propagation at the one-sigma scale, with the covariances between
  levels and a second-order check), says which unconstrained combinations the table moves along (`bounded`; an exact
  degeneracy of the model at the curves' conditions, the director's at their temperatures or the `n_e` dispersion's at
  their wavelengths, found on the whole unconstrained span by its principal angles with the analytic null space, is
  probed along its exact valley: shared by a table at those conditions, or stated with its real change where a table's
  wavelength or temperature breaks it), and refuses
  a fit inconsistent with its declared sigma unless asked to scale the covariance.
  `os_optics_lc.engine.to_calibrated_phase_response` writes the calibrated table for the engine and states its
  uncertainty in the `source` (the contract has no uncertainty field), propagated through the columns as written
  (after an amplitude clip). Tests recover synthetic cells from noisy curves,
  check the one-sigma coverage of repeated noisy fits and the propagated table sigma against their spread (Monte Carlo),
  the degeneracies, wrapped data, temperatures, Berreman curves, and that full strokes alone give `fit_stroke`'s answer,
  on and off the birefringence limit. `fit_stroke`'s solver is now shared with `fit_cell` (`fit._Solver`) and gives
  bit-identical results. Without the new functions every result, payload and hash is unchanged.
- **Multilayer mirrors below the liquid crystal (#12).** `Cell(..., mirror=Mirror(layers, substrate_index=...,
  substrate_extinction=...))` declares the pixel mirror as plain isotropic layers (lossless or absorbing, listed from
  the liquid crystal downward) on a semi-infinite substrate of complex index, or on a perfect conductor
  (`substrate_index=None`): a metal electrode with its own phase, an enhanced metal, a quarter-wave dielectric mirror on
  glass or silicon. The Berreman path takes the fields the stack admits at its top (the substrate's transmitted or
  evanescent waves, carried up through the layers by exact transfer matrices) as the boundary condition below the
  liquid crystal, so the mirror's phase, its s / p difference and its loss enter at every angle; the Jones path
  multiplies each wave by the stack's normal-incidence reflection seen from the liquid crystal next to it
  (`Mirror.reflection_coefficient`; `n_eff` of the bottom sublayer for the extraordinary wave, as the Berreman mirror
  sees it). Both are checked against an independent Abeles characteristic-matrix calculation of the whole stack (0, 30
  and 60 deg, s and p, metal, enhanced metal, a lossless `(H L)^8 H` mirror on glass, an absorbing film on a conductor),
  the quarter-wave mirror's stopband (its centre reflectance and width), energy closure (reflected plus transmitted
  into the glass) and passivity at any incidence. `loss_ratio` includes what the stack absorbs and what its substrate
  carries away. A declared mirror keeps `mirror_reflectance` at 1 (refused otherwise): amplitudes, and the engine
  model's `reflectance`, are relative to an ideal mirror, so the tables carry the mirror's reflection. The round-trip
  estimate adds the mirror's own phase relative to a perfect conductor (the ordinary wave's in `(-pi, pi]`, the
  extraordinary wave's within `pi` of it), the same in both methods. A table's branch test treats the stack as it
  treated the scaled conductor: its layers and substrate are in the decoupling check, and `w` multiplies the mirror's
  reflection into the bottom sublayer's upgoing extraordinary mode; decoupled tables over metal, enhanced and Bragg
  mirrors (`"round_trip"`) and over a weak one under a reflecting front (`"centre"`) follow a continuous reference at
  every level count, and coupled ones keep `reflect()`'s rows. `Mirror()` gives the default ideal mirror to rounding;
  without a declared mirror every result, payload and hash is unchanged. Not modelled: dispersion of the mirror's
  indices (declare a cell per wavelength), roughness and structured mirrors (`docs/MODEL_BOUNDARIES.md`).
- **Temporal drive and phase flicker, opt-in (#13).** `Waveform` (one period of a piecewise-constant voltage:
  `Waveform.pwm`, `Waveform.bit_planes` with binary-weighted planes and repeats, or declared segments) and
  `WaveformDrive` (level -> waveform; `rms_drive()` is the static `DriveMap`). `Material.gamma1_pa_s` (optional,
  default `None`) declares the rotational viscosity. `director_dynamics` integrates the 1D director's torque balance
  `gamma_1 dt/dt = -dF/dt` (Ericksen-Leslie without flow, the static solver's energy and self-consistent field, the
  voltage held by a source) with an L-stable SDIRK2 method and error control; `temporal_response` and `temporal_table`
  solve the periodic steady state by shooting and report, per level, the time-resolved phase over a period, the
  frame-mean reflection, the peak-to-peak and RMS phase flicker and the coherent fraction `|<R_aa>|^2 / <|R_aa|^2>`;
  `relaxation_time_s` gives `gamma_1 d^2 / (K pi^2)`. `engine.to_frame_mean_phase_response` writes the frame-mean
  reflection as a `TabulatedPhaseResponseV1` for the engine's static `LCOS_PHASE` model (same fields and options as
  `to_phase_response`; any supported engine version). Not modelled: backflow, the pixel's electrical response, ions,
  the temperature dependence of `gamma_1`; the time-dependent rest of the power is not carried to the engine
  (docs/MODEL_BOUNDARIES.md). Every existing function, default and table is unchanged; a material without
  `gamma1_pa_s` behaves as before.
- **Cell specification search and fabrication tolerance, opt-in (#16).** `os_optics_lc.design` (imported on its own,
  not from the package's top level): `Targets` (a stroke at each wavelength within a voltage budget `[v_min, v_max]`,
  and optional limits on polarization leakage, axis coupling, the engine's phase-only field error, amplitude ripple,
  the small-angle relaxation time and the uncalibrated phase error), `evaluate_cell` / `CellPerformance` (per
  wavelength the largest stroke over the budget, the voltage that reaches the target, solved with the director at
  that voltage, and the maxima of `phase_only_fidelity`'s leakage, coupling, field error and ripple; relative margins;
  `drive()` for `to_modulator_model`), `candidate_cells` (the product of declared materials, pretilts, azimuths and
  stacks) and `search_cells` (every candidate at every gap of a grid, the edges of each feasible gap window refined by
  regula falsi to `gap_tol_um`, the feasible designs ranked by a declared key, and "no feasible cell in the declared
  range" when there is none). `Tolerances` / `tolerance_analysis`: central-difference slopes and curvatures of every
  metric over gap, pretilt, alignment azimuth, `n_e` Cauchy `a` and temperature errors, the parameter that dominates
  each metric, and a Monte Carlo yield drawn with `numpy.random.default_rng(seed)` (reproduced by its seed, its first
  `n` samples those of a run of `n`) with its binomial standard error, Wilson interval and per-target pass fractions.
  No new physics and no new dependency: every number is from `lookup_table`, `phase_only_fidelity`, `solve_director`
  / `reflect`, `at_temperature` and `relaxation_time_s`. Checked against the exact gap of a 2 pi Jones stroke, its
  `1 / V` approach to `lambda / (2 delta_n)`, the analytic response-time edge, independent finite differences and the
  leakage `sin^2(2 delta) sin^2(Gamma / 2)` of a turned retarder (`tests/test_design.py`). Costs: about 50 ms per
  wavelength and evaluation (Jones, defaults). Every existing function, default and table is unchanged.
- **`Targets(limits_over="drive")` (#77).** The leakage, coupling, field error and ripple limits (and those metrics)
  can be taken over the operating range `[v_min, drive_v]` of a cell that reaches every stroke, from its own table
  there (the budget's voltages below `drive_v` and `drive_v` itself), so feasibility and the `"conversion"` and
  `"field_error"` ranks follow it. The default (`"budget"`) and its results are unchanged; `CellPerformance.sampling`
  records `limits_over`.
- **`Mirror.wavelength_nm` and `MirrorDispersionWarning` (#69).** A mirror may state the wavelength its indices hold at;
  a reflection, a table or `Mirror.reflection_coefficient` at another wavelength then warns, since the indices are not
  dispersive. `None` (default) checks nothing, and the reflection is unchanged either way.
- **`escapes="both"` for the 2D director (#84).** `solve_director_row(..., escapes="both")` and
  `Director2D(escapes="both")` follow both sides of every saddle's unstable mode, minimize each and return the lower
  minimum (one more minimization per saddle met). The high-contrast ECB grating of the tests (1 V / 5 V, 3.74 um) then
  ends at `G / K11 = -254.857` instead of `-254.778`. The default (`"lower"`) and its results are unchanged; the
  sub-pixel field records `escapes` in `sampling["director_2d"]`, and the engine `source` names `"both"`.

### Fixed

- **Berreman phase continuation (#36, #91).** Coupled tables and changes of winding can now follow the phases of
  both diagonal elements via their boundary determinants (`"continuation"`). A failed check keeps the original
  branches and reports `"unresolved"`. The scalar check also probes possible turn-backs indicated by the director
  change between existing samples. See `LookupTable`, *Branch* for the sampling limits.
- **3D tile and fit follow-ups (#96, #91).** The a-a form's refusal on the `director_3d` path
  (`subpixel_samples(..., coupling="omit")`) now names its cause: at oblique incidence off the alignment's plane the
  levels' own e-o coupling in the engine's tangential frame (up to 0.23 to 0.33 of the field for a uniform VA tile at
  10 deg), which refuses even a uniform tile, apart from the solved twist. The docs say what "untwisted" means: the
  solved director, not the pattern's geometry (a pattern that varies only along the alignment axis passes where its
  held azimuth is the minimum; a row across the alignment, or a VA row along its axis, twists and is refused). The
  engine `source` of a sub-pixel field falls back to a compact, then a minimal, description of the transition where
  the full one would pass `SOURCE_MAX_CHARS` (500); the full text is unchanged where it fits. A `director_3d` field's
  table names each row's own pixel's level (`sampling["director_3d"]["own_level"]`), the tile's b-b reference, since
  its sample rows' `orthogonal_phase_rad` and `retardance_rad` are against their own b-b element. `pattern_efficiency`
  leaves columns of zero amplitude (below `AMPLITUDE_FLOOR`, `1e-6` of the largest) out of its field-phase test, where
  `angle(0 / 0)` was `nan` and passed silently, and refuses a field that is not finite. A Berreman `fit_stroke` solves
  each director its branch sampling meets once per fit (the reduced profile depends on neither the gap nor the
  indices) and reuses it: the fit is unchanged bit for bit, about twice as fast (a two-parameter, 3-wavelength fit
  behind the tests' absorber: 7.4 s against 14.8 s). Docs: the re-measured figures of the equivalence-test
  checkerboard with its settings (dropped part 1.46, a->b power 0.90), the 3D tile's cost
  range over the machines measured (8 to 32 s with a 1.2 um gap, 10 to 41 s without), the `LookupTable` cost (10 to
  16 times its levels alone) and the Berreman fit's (about 30 to 60 times the two end levels' reflections for a first
  evaluation).
- **2D row, cross-talk and calibration follow-ups (#88).** `pattern_efficiency` now refuses a row whose node columns
  are too coarse for its transitions, as the step functions do: where a column's liquid-crystal round trip (its Jones
  phase, whole turns counted) or the solved modulated phase changes by more than `0.9 pi` from one column to the next,
  it raises and asks for more `nodes_per_pixel` instead of returning aliased orders. The ECB P = 4 blaze of the tests
  on 0.75 um columns turned its round trip by up to a whole turn between two columns; its documented deficits (0.332,
  0.175, 0.089 at 6, 12 and 24 um pitch) were aliased. On 0.3 um columns the default gapless rows give
  0.441, 0.225 and 0.117 (#92). `solve_director_row` warns
  (`UnresolvedGapWarning`) where the electrode gap is no wider than the column spacing: the bottom potential is
  sampled at the columns only, so such a gap has no effect (the 0.2 um gap of the documented default-grid figures at
  3.74 um pitch is one: those are the gapless row's). With `escapes="both"`, an error where every side fails now says
  so, and the docs give the worst-case cost (`2 ** MAX_SADDLE_RESTARTS` minimizations; duplicates are not merged), not
  "one more minimization per saddle". A calibrated cell refused at another wavelength now says why also where a fitted
  value lies outside its bounds or the fitted drive is not a drive map, and a failure of the dispersion hint no longer
  hides the refusal. `docs/MODEL_BOUNDARIES.md`: the soft-mode plateau figures (now 0.09, 3e-3, 6e-6) are those of 16
  nodes per pixel, not 8 (where the call raises), and a shouldered edge's 10-90 % width depends on the grid (VA 1 /
  5 V falling: 1.27 um at the default grid, 0.97 um on finer columns) while its `smoothing_um` (0.36 um) does not. No
  numerical result changes; `pattern_efficiency` raises for rows it returned aliased orders for.
- **2D director follow-ups (#84).** A row that reaches `MAX_ITERATIONS` after a saddle push now says it did not
  converge (and how many pushes it made), not that it "keeps N negative eigenvalue(s)" of an earlier stationary point.
  The polishing Newton step is kept only where it leaves the residual below `tol` or below the converged state's;
  otherwise the converged state is returned (`step_rad` 0). The inertia factor is checked on two probe vectors instead
  of one. The documented cost of an 8-pixel row is now a measured range (0.5 to 4.5 s single-threaded on a 4-core
  container, not "about 0.6 s" or "under a second"), the uniform pattern's default-grid difference "up to about
  0.023" (it reached 0.0229 for ECB), and `docs/MODEL_BOUNDARIES.md` says ECB gratings tilt both below 0 and past
  90 deg in the gaps and that the minimum returned is not always the lowest. No default result changes.
- **A negative-zero extinction no longer picks the growing root (#69).** `Mirror(..., substrate_extinction=-0.0)`
  passed validation and made `Im(N^2) = -0`; past a lossless substrate's critical angle `cmath.sqrt` then took the
  growing root and the reflection came out as the conjugate of the `k = 0` one. `Mirror` and `Layer` now store a
  negative-zero extinction as `0.0`, and the substrate's normal wavenumber is taken with `Im q >= 0` whatever the sign
  of zero.
- **`phase_only_fidelity` names what differs (#69).** An `engine_table` of another cell now says which of the alignment
  azimuth, the scalar mirror reflectance and the declared mirror stack differ (with their values or names), and a
  declared mirror is compared by what it reflects: its `name` and its layers' names are labels and no longer refuse it.
- **`coherent_fraction` is at most 1 (#69).** It could exceed 1 by rounding (a few `1e-16`) where the modulus is
  constant; it is now clipped to 1. The ratio cannot exceed 1 otherwise (`_coherent_fraction`).
- **`MirrorDispersionWarning` once per call, at the caller (#74).** `lookup_table` warned once per level and
  `temporal_table` once per sample (about 240 warnings for a 3-level bit-plane table), and both attributed the warning
  to a line inside the package. A table, a fit, a search, `temperature_sensitivity` and the `engine` adapter's
  functions now warn once per call for each mirror and wavelength, at the first caller outside the package, as
  `reflect` and `Mirror.reflection_coefficient` already did. In a fit the reflections run inside scipy's
  `least_squares` callback; the warning still goes to the caller of `fit_stroke` / `fit_cell`, not to scipy.
- **A mirror mismatch says what differs when the names do not (#74).** Two stacks under one name made
  `phase_only_fidelity` refuse with "mirror 'mirror', not mirror 'mirror'". The error now states the first layer that
  differs (its index, extinction and thickness), the layer counts or the substrates, with the names only where they
  differ. The values in this error (and in its alignment-azimuth and mirror-reflectance parts) are printed at
  round-trip precision, so values that differ beyond ten significant digits no longer print alike. An equal copy of
  `table` that records no cell now reports `table`'s own labels in
  `inputs["engine_table"]` (its `method` could read otherwise).
- **Calibration and design follow-ups (#77).** `fit_cell` projects the model's analytic exact null space out of the
  finite-difference Jacobian before it splits constrained from unconstrained combinations: an exact degeneracy now has
  singular value 0 (sigma `inf`) instead of a finite-difference one, which at a small declared sigma could exceed one
  and count it as constrained (eps_par, eps_perp and the drive scale at sigma `1e-7` rad: 3 constrained, now 2), and a
  constrained direction no longer carries a component along it. Constrained sigmas otherwise change only at the
  finite-difference level. The texts no longer call those singular values rounding. `to_calibrated_phase_response`
  falls back to a minimal note (`source_note(minimal=True)`, at most about 130 characters) where even the compact one
  would take the `source` past 500 characters, instead of failing validation. A calibrated cell refused at another
  wavelength, with more `n_e` Cauchy terms than measured wavelengths, says why. `tolerance_analysis` counts a sample
  whose evaluation raises `ValueError` as invalid instead of aborting, and evaluates each sensitivity step once (it
  evaluated it once per metric: `2 + 2 P + samples` evaluations, as documented; the results are unchanged). The docs
  say that a yield over the stroke targets and `max_phase_error_rad` mixes the calibrated and uncalibrated scenarios,
  and that the whole-budget limits are conservative only at the grid's voltages.
- **Row and tile orders (#100, #92).** Both rankings include every distinct Fourier bin, using the positive
  Nyquist order once on even axes. The row helpers now pass the requested saddle escape strategy to the solver.
- **Tile limits (#99).** Document the pixel-held vortex target and sampling factor. Sub-pixel exports raise if
  the shortest source description exceeds the contract limit.
- **Absorbing cover layers at oblique incidence (#36).** The Berreman path refuses only incidence beyond total internal
  reflection in the liquid crystal. A cover layer of index below the tangential index, such as a thin metal (which
  absorbs and has no total internal reflection) or a lossless low-index layer past its critical angle (frustrated total
  internal reflection), was refused with a misleading message; its transfer matrix is exact for both and they now
  compute (checked against an s / p thin-film recursion at 0, 30 and 60 deg). The phase estimate takes `Re q` of each
  cover's complex normal wavenumber. A cover that attenuates the field beyond floating-point range is refused with a
  clear message instead of a NaN error. **Tables behind a front-dominated stack:** behind a strongly absorbing cover (or
  a strongly reflecting cover on a weak mirror) the front reflection can outweigh the attenuated liquid-crystal round
  trip; the modulated element then no longer turns with the round trip, and levels each put on their own round-trip
  estimate's branch jumped by `2 pi` between neighbouring voltages (6.2 rad steps at 40 deg for `k = 0.5`, `t = 0.3 um`;
  at every angle for `k = 1`). Where the extraordinary and the ordinary wave are decoupled (normal incidence, or
  incidence in the director's plane; measured per level from the layers' Berreman matrices in the probe frame and the
  mirror's extraordinary mode, within `optics.DECOUPLED_TOL`), each level now tells which case it is in exactly: with
  the mirror's reflection of the extraordinary wave multiplied by `w`, an element is a Moebius map of `w`, and it turns
  about 0 iff its zero lies in `|w| < 1`. Where it does at every level (every stack that reflects through the liquid
  crystal: bare and ITO-coated cells, lossless covers on a perfect mirror, thin metal fronts) the phase is the
  argument of the round-trip factor `a1 / b0` plus an offset within `(-pi, pi)`; the table carries that argument continuously up the voltages (the
  round-trip estimate's change plus a slowly varying rest) and adds each level's offset. That keeps `reflect()`'s phase
  bit for bit wherever `reflect()`'s per-level branches are continuous (a high-finesse Gires-Tournois stack, whose phase
  winds by `2 pi` inside a resonance between levels, keeps its stroke at any level count, -6.4183 rad at normal
  incidence for `(H, L)*4`, -12.2503 at 40 deg in the director's plane), and corrects the levels that `reflect()`'s rounding to the estimate alone puts a whole turn
  off: behind a 30 nm silver front levels 9 to 14 of 16, and strokes of -12.751 instead of -6.467 rad at 25 deg; inside
  the resonances of an `(H, L)*6` stack at 25 deg a stroke of -12.544 instead of -6.261 rad (both checked against a
  continuous reference). Where it does not, the phase is the argument of the front reflection `a0 / b0` (the element
  with the mirror's extraordinary reflection removed: the covers' reflection plus the liquid crystal's own, which move
  with the voltage and can wind it, by 11 to 39 rad over 0 to 5 V behind a front matched to the liquid crystal's
  surface index) carried continuously up the voltages, plus an offset within `(-pi, pi)`: a 2-level table finds the branch of a fine one,
  and so do the sub-pixel rows between levels. Between two levels the regime is checked, not inferred from the
  levels: the carried phase is the continuous one unless the zero crosses the positive real axis on the wrong side of
  `|w| = 1` in between, so in every step, in both regimes, the table follows the zero's argument (at least 8 steps per
  table range, halving a step until it and the round-trip estimate each move by at most a quarter turn, and, where
  the zero's argument comes near a multiple of `2 pi`, until a midpoint shows it moving monotonically, so that a
  turning point just past the axis shows both its crossings) and solves the voltage of each of its crossings through
  a multiple of `2 pi`, where the zero must lie on the regime's side by at least `1e-6` in `log`. No step is taken as
  clear from its ends: the zero's distance to `|w| = 1` can change by any amount between two levels (behind a front
  matched to the liquid crystal's surface index it is inside `|w| < 1` over 3.15 to 3.65 V between two levels at 2.0
  and 4.2 V both a factor `e` outside). **The labels rest on sampling:** each level's regime is tested exactly, but
  a `"round_trip"` or `"centre"` table can still be a whole turn off where the zero's argument or the carried argument
  turns back and forth across a multiple of `2 pi` between samples, finer than the refinement resolves; its phases
  never differ from `reflect()`'s except by whole turns, and the label is a strong but not absolute indication. Near
  critical coupling, check a coarse table against a finer one (`LookupTable`, *Branch*). Every voltage solved must
  also be decoupled and in the regime; a step that `BRANCH_MAX_HALVINGS` halvings do not resolve leaves the element
  unresolved (warned). Near critical coupling, where the zero's margin oscillates with the voltage by `1e-4` to
  `1e-3`, a table whose levels are all in one regime but whose zero leaves the disk across a crossing in between (25
  nm silver on a mirror of reflectance 0.85, 4 levels: a margin check at the levels alone gave a stroke of -12.78
  rad, the continuous one is -6.50) is unresolved, and so is a 2-level table in the director's plane whose zero's
  argument has a turning point just past the positive real axis, crossing it once outside and once inside `|w| = 1`
  (incidence from glass at 50 deg on 25 nm silver, ITO or glass near critical coupling: labelled `"round_trip"` a
  whole turn off by the previous revision, which took the whole range as one step). Where e and o couple
  (oblique incidence off the director's plane: the extraordinary phase then also enters the Moebius coefficients
  through e-o conversion, so the round-trip factor or the centre can wind by about `2 pi` between levels and no
  carried argument is safe) or no regime holds or can be checked across a table (near critical coupling), every level
  keeps `reflect()`'s value bit for bit, unverified; a new `PhaseBranchWarning` says so where two rows neighbouring in
  voltage then differ by more than `pi`, and where the halvings of a voltage step run out. `sampling["phase_branch"]` records
  the choice (`"reflect"` for Jones tables, `"round_trip"`, `"centre"` or `"unresolved"`). The orthogonal phase, Jones
  tables, every coupled table and every default payload are unchanged. Adapter users who pass `method="berreman"` with
  an oblique incidence may now see a `PhaseBranchWarning` from `to_phase_response` or `to_modulator_model` on a coupled
  table whose rows jump, and get the levels of a decoupled one on the continuous branch where they were whole turns off
  before. Coupled tables keep the per-level branches, which can still be whole turns off (a bare ECB cell at 30 deg,
  75 deg off the director's plane, 4 levels: stroke -10.886 instead of -4.603 rad, warned). **Direct `reflect()`
  users:** the cover-phase estimate's change to `Re q` moves `reflect()`'s own phases (`phase_rad`,
  `orthogonal_phase_rad`, and so `retardance_rad`) by whole turns for absorbing covers at oblique incidence, wherever
  `Re q` differs from the old `sqrt(n^2 - xi^2)` by enough to change the rounding: a phase compared with an earlier
  release modulo `2 pi` is unchanged; one compared as a number can differ by `2 pi` or more. Lossless covers, and every
  cover at normal incidence, round as before.

### Changed

- **`fit_stroke` takes Berreman strokes on the table's branch (#66).** With `method="berreman"` each modelled stroke
  was the difference of the two end levels' own `reflect()` phases, which behind a strong absorber are whole turns
  apart (an ECB cell behind a 0.3 um absorber, `k = 0.3`: 18.5 rad at 532 nm for a stroke of 0.33 rad, and a fit of
  `n_e` Cauchy `a` from its three strokes ended at 1.548 instead of 1.680). Each stroke is now taken on the branch a
  two-level `lookup_table` chooses, continuous in voltage; where that table finds no regime the ends keep
  `reflect()`'s branches, as before, and the statement says so. A Berreman stroke whose branch needs no turn is
  unchanged bit for bit; each Berreman fit evaluation now costs about 30 to 60 times as much (the table's sampled check solves at least 7 more directors; a 3-wavelength one-parameter fit went from 0.18 s to 7.3 s). Jones
  fits (the default) are unchanged. The `LookupTable` docs and `docs/MODEL_BOUNDARIES.md` now say plainly that a
  step's midpoint check starts only where the zero's argument at its ends comes within the reach of a multiple of
  `2 pi`, so an excursion beyond both ends by more than that inside one step is not checked, and state the cost of a
  2- to 4-level table (about 10 to 16 times its levels alone, 0.1 to 0.2 s).
- **`phase_only_fidelity` accepts an equal copy of `table` as `engine_table` (#58).** An `engine_table` that records
  no cell is still refused, unless it is `table` itself or an equal copy of it (the same wavelength, incidence and
  per-level arrays, bit for bit), which is the same table to the report; the check was on identity, so a copy without
  `sampling["cell"]` was refused. The 0.3.0 entry on `fit_stroke` now says that fits which never meet the limit keep
  their numbers, and that their statement gains the one-sided line where a birefringence is within one sigma of it.
- **Project links in the package metadata (#78).** `pyproject.toml` declares `[project.urls]` (homepage,
  documentation, source, issues and changelog, as os-optics-kit does), so the wheel's metadata carries `Project-URL`
  entries and the next release's PyPI page links the repository, its issues and this changelog.

### Changed

- **CI states the sub-pixel comparison figures (#60).** The sub-pixel equivalence tests record the figures they assert
  (the engine's `DEVICE_PLANE` field against the adapter's and the library's, the applied elements against the file's,
  the reflected power), and with `OS_OPTICS_LC_EVIDENCE=<file>` the session writes them with their bounds and the
  installed engine's version and Engine build ID as a Markdown table (`tests/conftest.py`). Each entry of CI's `engine`
  job appends that table to its step summary, and fails when the tests passed without recording it.

### Changed

- **Overshoot causes in an axis plane (#57).** A `to_phase_response` refusal at oblique incidence in a plane that holds
  a cell axis (the incidence azimuth at `alignment_azimuth_deg` or 90 deg from it, either way round) no longer names
  oblique incidence: there `a` is s or p, so `|R_aa|` stays at most 1 over a lossless mirror, and over a lossy one only
  the interface resonances can lift it. Off those planes the cause now reads "oblique incidence off the planes of the
  two axes, where the modulated axis is neither s nor p and the tangential reflection matrix is not unitary". The
  `coupling="include"` refusal says "over a lossy mirror, not a matrix the engine can carry" in place of "not a passive
  matrix": the stack is passive, its matrix only exceeds `sqrt(mirror_reflectance)`. `device_plane_field` refuses
  sub-pixel samples for another pixel count with the pixel-count message before comparing their level pattern. Every
  payload and hash is unchanged.

## 0.3.0

Whole reflection matrices and sub-pixel fields for os-optics 0.19, tables at the setup's angle and temperature, absorbing
cover layers and a report of what the engine's phase-only model leaves out. Part of the OS Optics 1.2 joint release. A
call that uses none of the new options writes the same table values as 0.2.0 for a material with `n_e > n_o`; only the
version in a table's `source` changes. The fixes below to `phase_only_fidelity`, the thermal model and the sub-pixel
field concern parts that this release introduces.

Two changes affect 0.2.0 calls. A material whose `n_e` does not exceed `n_o` at the wavelength asked for is refused with a
`ValueError`; 0.2.0 computed it. A `fit_stroke` that 0.2.0 ended at `n_e < n_o` now ends on `n_e = n_o`, with other
fitted parameters and a larger residual.

`coupling="include"`, `to_subpixel_field` and `with_subpixel_fields` need os-optics 0.19 or newer and raise
`EngineSupportError` on an older engine. Everything else works with os-optics 0.15 and newer.

Known limit: behind a strongly absorbing cover layer (seen with `extinction` 0.5 at 0.3 um and 1 at 0.1 um) the phase of
neighbouring levels in a Berreman `lookup_table` can jump by about `2 pi`, which also makes `stroke_rad` wrong by whole
turns; the complex reflection of each level is not affected. Thin films such as ITO are smooth. Check the level phases of
such a stack before using its stroke (#36).

### Added

- **Sub-pixel field, opt-in (#10, LC side).** `subpixel_field(cell, drive, pattern, wavelength, pitch_mm=...,
  fill_factor=..., oversampling=(s_x, s_y), fringing_um=...)` samples a level pattern's reflection 1 to 16 times per
  pixel and axis on the active apertures, with a declared inter-pixel transition (the pixel RMS voltages smoothed by
  a Gaussian of standard deviation `fringing_um`) and the local 1D cell at each sample: a defensible estimate of the
  smoothing, not a fringing-field solution (the width is an input; limits in `docs/MODEL_BOUNDARIES.md`). A uniform
  pattern and `fringing_um=0` give the per-pixel field exactly. `engine.subpixel_samples` writes it in the layout of
  the engine's `SubpixelFieldV1` (a-a elements, or whole matrices with `coupling="include"`, on the `1e-9` grid; a
  reproducible `.npy` and its SHA-256); `to_subpixel_field` and `with_subpixel_fields` state it on a pattern, which
  needs os-optics 0.19 or newer: they raise `EngineSupportError` otherwise. `device_plane_field(..., subpixel=...)`
  evaluates the field at the samples. Every default payload is unchanged. Tests that need the engine support are marked `engine_subpixel`
  (`OS_OPTICS_LC_REQUIRE_ENGINE_SUBPIXEL=1` fails their skips and implies `OS_OPTICS_LC_REQUIRE_ENGINE=1`).

- **Polarization coupling, opt-in (#27, LC side).** `engine_reflection_matrix(table)` (and `engine_frame`): each
  level's whole reflection matrix in the os-optics `(a_t, b_t)` frame (`b_t = d x a_t`, so `-b` at normal incidence),
  relative to `sqrt(mirror_reflectance)`; unitary for a lossless cell also at oblique incidence. `to_phase_response`
  and `to_modulator_model` take `coupling="omit"` (default: the same payloads, bytes and hashes as before) or
  `"include"`, which also writes `orthogonal_amplitude`, `orthogonal_phase_rad`, `coupling_ab_*` and `coupling_ba_*`
  on the `1e-9` grid (`reference="ORTHOGONAL"` only; the overshoot test is the largest singular value). Inclusion
  needs os-optics 0.19 or newer: the adapter checks the installed contract's fields and raises `EngineSupportError`
  naming the missing ones. `device_plane_field` applies a stated matrix. Tests that need the fields are marked `engine_jones` and skip without them, also under
  `OS_OPTICS_LC_REQUIRE_ENGINE=1` (`OS_OPTICS_LC_REQUIRE_ENGINE_JONES=1`, which implies `OS_OPTICS_LC_REQUIRE_ENGINE=1`,
  fails them instead). At normal incidence `phase_rad` is the `"omit"` table's; `amplitude` is too except at a level
  whose matrix overshoots, which `"include"` tests and scales as a whole (`|N_bb|` above 1 alone is enough).

- **Absorbing cover layers.** `Layer(..., extinction=k)` gives a layer the complex index `n + i k` (an ITO film), in
  the Jones round trip (the field decays by `exp(-2 k0 k t)`) and in the Berreman transfer matrices;
  `ReflectionResult.loss_ratio` is the absorbed share of the incident power. Lossless layers compute exactly as
  before (#12).
- **Temperature.** `Thermal`, a declared linear thermal model about a reference temperature (index shifts, elastic
  and permittivity coefficients, gap expansion, a valid range); `at_temperature(cell, thermal, T)`; and
  `temperature_sensitivity`, the per-level and per-pixel phase slope in rad/K. `to_phase_response` and
  `to_modulator_model` take `thermal=` / `temperature_c=`, for tables at the os-optics Project's environment
  temperature, and state it in the `source`. A cell without a thermal model computes as before (#14).
- **`amplitude_overshoot="clip"`** on `to_phase_response` and `to_modulator_model`: a Berreman table whose
  modulated-axis amplitude rises above `sqrt(mirror_reflectance)` is written with those amplitudes at 1 instead of
  refused; its `source` states how many levels and the largest amplitude (to 10 significant digits). Two causes raise
  it: interface resonances over a lossy mirror (at `mirror_reflectance` 0.9 from about `1e-4` for a VA cell to several
  `1e-3` for an ECB cell, at 0.5 up to about `1e-3` for a VA cell and several percent for an ECB cell), and oblique
  incidence off the planes of the two axes, also over a lossless mirror, where the tangential reflection matrix is not
  unitary. The default still refuses, and a table that needs no clip is unchanged (#26).
- **Model boundaries page** (`docs/MODEL_BOUNDARIES.md`): every modelled and unmodelled part of the cell, the optics
  and the engine handoff in one place, each with the issue that would move it; linked from the README (#17).
- **Engine tables at the setup's angle.** `to_phase_response` and `to_modulator_model` take `polar_deg` /
  `azimuth_deg` (with `method="berreman"`) and compute the table for light arriving at that angle; the table's
  `source` states the incidence. The default, normal incidence, writes the same bytes as before (#11).
- **`phase_only_fidelity(..., engine_table=...)`** builds the engine's model from the table the engine is given, such
  as the normal-incidence one, and so measures the error of using it at the setup's angle.
- **`phase_only_fidelity(cell, table)`** (`PhaseOnlyFidelity`): how well the os-optics `LCOS_PHASE` model, an ideal
  thin element with an unmodulated orthogonal axis, represents a computed `lookup_table` at any incidence and method.
  Per level it reports the field error over every polarization and for a declared one, the axis coupling and
  orthogonal-axis amplitude the engine drops, the amplitude ripple and the polarization conversion of the device and of
  the engine model; `to_dict()` gives a JSON record with provenance (#11).

### Changed

- **`engine` extra** accepts os-optics 0.19: `os-optics>=0.15,<0.20`. The full suite, with every engine test required to
  run, passed against os-optics 0.19.0. Against 0.18.0 and 0.15.0, the range's floor, it passed with only the tests of the
  reflection-matrix and sub-pixel fields skipped.
- **Sub-pixel field follow-ups (#47).** `SubpixelSamples.npy_bytes` writes the `.npy` format 1.0 header itself
  (`engine.npy_v1_bytes`, the same bytes NumPy 1.26 to 2.5 write), so a field file and its SHA-256 no longer depend on
  NumPy's header writer. `SubpixelSamples.levels` states the pattern the samples were computed for, and
  `device_plane_field(..., subpixel=...)` refuses another `LEVELS` pattern; it compares the samples' pitch and fill
  factor with the model's as numbers. `docs/MODEL_BOUNDARIES.md` adds PWM or bit-plane drive and level-dependent
  electrostatic weights to what the transition model leaves out.
- **CI engine job** builds os-optics 0.19.0 from its public release commit, pinned in `ci.yml` (Engine build id
  `0.19.0+0c8f6196e11809df`). It also runs on Python 3.13 against the head of os-optics `main` (`engine (Python 3.13,
  os-optics main)`), and states the commit and Engine build id it built in its step summary. Every entry sets `OS_OPTICS_LC_REQUIRE_ENGINE_JONES=1` and
  `OS_OPTICS_LC_REQUIRE_ENGINE_SUBPIXEL=1`: a skipped `engine_jones` or `engine_subpixel` test fails.

### Fixed

- **Fidelity and fit follow-ups (#50).** `phase_only_fidelity` refuses an `engine_table` that records no cell
  (`sampling["cell"]`, which `lookup_table` records): its alignment azimuth and mirror reflectance, which set the
  engine model's axes and normalization, could not be checked. `fit_stroke` rejects a trial step that makes
  `n_e <= n_o` at a data wavelength, so the trust region shrinks; 0.2.0 accepted such a step and could return
  `n_e < n_o` (near-zero strokes the declared dispersion cannot meet could do this). Its finite-difference Jacobian
  steps towards the admissible side, so a fit near the limit (a negative fitted `ne_b_um2` or `ne_c_um4`, whose
  difference step points to smaller birefringence) no longer differences into the rejected-step residual, which had
  corrupted its singular values and uncertainties; the probes are not counted as rejected steps. A trust region
  cannot slide along the limit, so a solve that rejected steps continues with the nearest limit as a solver bound
  and ends at the constrained optimum on `n_e = n_o`. Its statement counts the rejected trial steps, gives the
  smallest fitted birefringence and, where a fitted birefringence lies within its one-sigma uncertainty of the limit,
  says that the uncertainties are one-sided there. Fits that never meet the limit keep their numbers bit for bit; their
  statement gains that line where a fitted birefringence lies within its one-sigma uncertainty of the limit (e.g. an
  `ne_a` fit to one stroke of 0.01 rad at 650 nm: 0.000199, one sigma 0.0004). A starting cell that is refused at a
  data wavelength is refused before the fit. The docs of the default incident medium say that it
  matches the ordinary wave, and so the orthogonal axis only at normal incidence.
- **Thermal model consistency (#34).** `at_temperature` (and so the adapter's `thermal=` and
  `temperature_sensitivity`) refuses a `thermal` that is not a `Thermal` with a `ValueError` instead of an
  `AttributeError`. `Material.indices` refuses `n_e <= n_o` at the wavelength asked for: a linear thermal model that
  closes the birefringence inside its valid range has run past the clearing point, and a declared material without
  positive optical anisotropy would not modulate as its mode declares. The `Thermal` docs state that an undeclared
  incident medium stays index-matched to `n_o(T)` (declare `incident_index` to hold it fixed). Valid cells compute as
  before.
- **`phase_only_fidelity` at oblique incidence** takes its norms, error ratios and polarization conversion in the
  plane-wave power metric (the p tangential component weighted by `1 / cos^2`, as `power_ratio` does) instead of the
  plain tangential one. Normal-incidence reports are unchanged (#24).
- **`phase_only_fidelity` cell checks.** `lookup_table` records its cell in `sampling["cell"]`; the report refuses a
  `table` of another cell, and an `engine_table` of a cell with another alignment azimuth or mirror reflectance (#28).
- **`phase_only_fidelity(..., engine_table=...)` of another temperature.** An `engine_table` of the cell at another
  temperature is accepted also when the thermal model expands the gap (`at_temperature` with a nonzero
  `gap_expansion_dt`): the engine model takes only its amplitude and retardance, and its alignment azimuth and mirror
  reflectance are still checked. `table` itself is still checked against the cell by its gap when it records no cell
  (#39).
- **LF checkouts.** A `.gitattributes` (`* text=auto eol=lf`) keeps LF line endings in every checkout, so a wheel built
  locally from a Windows checkout (`core.autocrlf=true`) has the same bytes as the release workflow's build of that
  commit (#9).

## 0.2.0

Support for os-optics 0.18 and os-optics-kit 0.9, the OS Optics 1.1 joint release. The library and the adapter are
unchanged: os-optics 0.18.0 keeps the `MODULATOR` contract, the `TabulatedPhaseResponseV1` / `ModulatorModelV1`
schemas and the `MODULATOR_FIELD` analysis that `os_optics_lc.engine` and its tests use (its only modulator change is
run-manifest metadata, `fidelity` `IDEAL_THIN_ELEMENT`). The version is a minor one by choice: the 0.2 line is the
OS Optics 1.1 generation.

### Changed

- **`engine` extra** accepts os-optics 0.18: `os-optics>=0.15,<0.19`. The full suite, with the adapter and the
  library-vs-engine equivalence tests required to run, passed against os-optics 0.18.0 and, for the range's floor,
  0.15.0.
- **CI engine job** builds os-optics 0.18.0 from its public release commit `ee8e93ef04428ec7772466016399085b44078442`
  (Engine build id `0.18.0+cd16114a0476ab78`).

### Verified

- **os-optics-kit 0.9**: the Kit's route for an LCOS response computed by this library (`os-optics-kit modulator`,
  its `modulator` guide and the `lcos-dmd` skill page) works as documented: a `to_modulator_model` model placed with
  `modulator place --model ... --response model`, and a `to_phase_response` table given to `modulator pattern
  --response FILE` (levels or `--content PHASE_RAD`), run and analysed by os-optics 0.18.0. This package does not
  depend on the Kit.

## 0.1.2

Compatibility release: the library and the adapter are unchanged.

### Changed

- **`engine` extra** accepts os-optics 0.17: `os-optics>=0.15,<0.18`. The adapter and the library-vs-engine
  equivalence tests were run against os-optics 0.17.0 (part of the OS Optics 1.0 joint release).
- **CI engine job** builds os-optics 0.17.0 from its public release commit `fab8d3bfdee6bed8be64f97c327c20a1ec8560dc`
  (Engine build id `0.17.0+c1ac01724de387c4`).

## 0.1.1

Compatibility release: the library and the adapter are unchanged.

### Changed

- **`engine` extra** accepts os-optics 0.16: `os-optics>=0.15,<0.17`. The adapter and the library-vs-engine
  equivalence tests were run against the published os-optics 0.16.0 wheel; 0.15.0 remains verified by the 0.1.0
  release.
- **CI engine job** builds os-optics 0.16.0 from its public release commit `3fb6f1c910990467aeb6a89198b83111e2a90055` (Engine build id
  `0.16.0+6a7d90fcdfdd24a0`).

## 0.1.0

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

- **`engine` extra**: `python -m pip install "os-optics-lc[engine]"` installs os-optics 0.15 beside the library.
- **CI engine job**: on Python 3.11 and 3.13, builds os-optics 0.15.0 from its public release commit
  `c1951811a9704b644d698199338e729ceb9fa4ef` (Engine build id checked) with that commit's `scripts/build_dist.py`,
  installs it into the locked environment and runs the full suite with `OS_OPTICS_LC_REQUIRE_ENGINE=1`, so any skipped
  test fails. The `test` job runs the locked environment without os-optics and builds the sdist and wheel.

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
