# os-optics-lc

Liquid-crystal cell physics for reflective phase modulators (LCOS), as a small standalone MIT Python package
(`numpy` + `scipy`). It answers one question: for a declared nematic cell, drive mapping, wavelength and incident
field, what complex field does the device reflect at its reference plane? An optional adapter turns the answer into
the response tables of the [os-optics](https://github.com/JunLin615/os-optics) `MODULATOR` device model.

Status: alpha. What the model covers and leaves out: [model boundaries](https://github.com/JunLin615/os-optics-lc/blob/main/docs/MODEL_BOUNDARIES.md).

## Install

```
python -m pip install os-optics-lc            # the cell physics library (numpy, scipy)
python -m pip install "os-optics-lc[engine]"  # with os-optics for the engine adapter
```

Before using the adapter, see what the engine's model of the device leaves out:
[model boundaries](https://github.com/JunLin615/os-optics-lc/blob/main/docs/MODEL_BOUNDARIES.md), *The handoff to the
engine*.

Python 3.11 or newer. The adapter `os_optics_lc.engine` uses the os-optics `MODULATOR` contract.
The `engine` extra installs the compatible range specified in `pyproject.toml`.

## Test from source

```
uv sync --frozen --extra test
uv run pytest
```

Without os-optics the adapter tests skip, and so do the library vs engine equivalence tests (see *Using with
os-optics*). Both are marked `engine`; with `OS_OPTICS_LC_REQUIRE_ENGINE=1` a skipped test fails instead.

To work with an os-optics source, also one outside the released range of the `engine` extra, build both and test in an
environment of their own:

```
uv run scripts/dev_wheel.py --out dist/dev --venv .venv-dev --engine ../os-optics
OS_OPTICS_LC_REQUIRE_ENGINE=1 .venv-dev/bin/python -m pytest
```

- `--engine` takes a checkout (as it stands, local edits included) or a full commit id, a branch (`main`) or a tag of
  the public repository. `--sources FILE` takes a recorded selection instead, for example the record of an earlier run.
  A source that is missing or changed is an error; no published os-optics is installed instead.
- Without either, only os-optics-lc is built: the standalone library.
- `--revision REV` builds that commit of this repository instead of the checkout as it stands.
- The wheels are named after their commits (`+git.<commit>`; `.d<tree>` with local edits). When the `engine` extra
  excludes the selected os-optics, only the built wheel requires that exact version. No tracked file changes, and a
  development wheel is no evidence for the released range.
- The commits, wheels, SHA-256s and the requirement are in `dist/dev/os-optics-lc.build.json`.

## Scope

| Part | What it does |
| --- | --- |
| `Material`, `Cell`, `DriveMap` | Nematic (Cauchy `n_o`/`n_e`, `K11`, `K33`, `eps_par`, `eps_perp`), an untwisted ECB (positive anisotropy, homogeneous) or VA (negative anisotropy, vertical) cell with strong-anchoring pretilt, alignment azimuth, mirror reflectance or a multilayer `Mirror` (dielectric or metal layers on a metal, dielectric or perfectly conducting substrate), optional plain cover layers (lossless or absorbing, `Layer(..., extinction=k)`) and incident index; gray level -> RMS voltage (linear or table). |
| `solve_director` | 1D Frank-Oseen splay-bend energy plus the self-consistent field (constant charge: uniform `D_z`, `integral E_z dz = V` across the non-uniform `eps_zz`), minimized by damped Newton with the analytic Hessian on `n_z` intervals (default 128). Converged at a stable point when the dimensionless Euler-Lagrange residual is below `1e-10`, or when the Newton step is below `1e-10 / 8` rad (fine grids, where the residual's roundoff floor grows as `eps n_z^2`); the converged state takes that last Newton step, so it is the discrete minimizer to roundoff. `discrete_threshold_v` gives the discrete Freedericksz threshold. |
| `reflect` | Polarized round trip through the layer on a mirror. `method="jones"` (default): normal-incidence Jones without internal reflections. `method="berreman"`: own Berreman 4x4 transfer matrices at polar angles up to 80 deg (incidence beyond total internal reflection in the liquid crystal is refused; an evanescent or absorbing cover layer is exact), including interface reflections and eigenmode coupling. |
| `lookup_table`, `pattern_field` | Per-level Jones matrices, phases, retardance, amplitudes and power ratios; the field of a `[row][column]` level array for a uniform or per-pixel incident field. |
| `subpixel_field` | A level array's reflection sampled `s_x x s_y` times per pixel (1 to 16 per axis) on the pixels' active apertures, with a declared inter-pixel transition: the pixel RMS voltages smoothed by a Gaussian of standard deviation `fringing_um`, and the local 1D cell (director and round trip) at each sample's voltage. A uniform pattern, or `fringing_um=0`, gives the per-pixel field exactly. Opt-in, `director_2d=Director2D(...)` solves the transition instead (`solve_director_row`, below). |
| `solve_director_row`, `row_response` | Opt-in (#10): the 2D x-z director and self-consistent potential of a periodic row of pixels (lateral splay-bend elasticity, the director-dependent dielectric tensor, electrodes with gaps), minimized by damped Newton with a stated convergence and a stability check; each column's reflection in the local-column optical approximation and a row's diffraction orders. A uniform row is the 1D cell (`docs/MODEL_BOUNDARIES.md`). |
| `solve_director_tile`, `tile_response` | Opt-in (#10): the 3D x-y-z director (tilt and azimuth free; `K11`, `K22`, `K33`) and self-consistent potential of a doubly periodic tile of pixels with gaps along x and y, solved and checked as the row's; each column's reflection in the local-column optics (twisted columns through both methods) and a tile's 2D orders. A pattern uniform along y is the 2D row, a uniform tile the 1D cell (`docs/MODEL_BOUNDARIES.md`). |
| `step_crosstalk`, `pattern_efficiency` | Opt-in (#10), from solved rows: a step's 10-90 % width, cross-talk kernel and equivalent (phase) smoothing length for each level pair, rising and falling, and a lone pixel's share of its step; one period of a periodic row's diffraction efficiency into a target order and its main parasitic orders, against the local 1D (ideal step) answer, with the levels chosen from a target phase if asked. Normal incidence, the modulated axis (`docs/MODEL_BOUNDARIES.md`). |
| `tile_efficiency` | Opt-in (#10), from a solved tile: one doubly periodic tile's 2D diffraction efficiency into a target order, its main parasitic orders, the a->b leak and the overlap with a target field (a vortex, a lens, a 2D blaze, a checkerboard), against the local 1D (ideal step) answer. Normal incidence, the modulated axis; columns too coarse for the tile's transitions are refused (`docs/MODEL_BOUNDARIES.md`). |
| `phase_only_fidelity` | How well the os-optics `LCOS_PHASE` model (an ideal thin element: modulated axis `amplitude exp(i phase)`, orthogonal axis unmodulated) represents a computed table, per level: the field error over every polarization and for a declared one, the cross-coupling and orthogonal-axis amplitude the engine drops, the amplitude ripple, and the polarization conversion of the device and of the engine's model. Serialisable (`to_dict`). |
| `Thermal`, `at_temperature`, `temperature_sensitivity` | A declared, linearised thermal model about a reference temperature (index shifts, relative elastic-constant and absolute permittivity coefficients, gap expansion, a valid range), the cell at a temperature, and the per-level phase-versus-temperature slope in rad/K (also per pixel of a pattern). The adapter takes `thermal=` / `temperature_c=` for tables at the os-optics Project's environment temperature. |
| `Waveform`, `WaveformDrive`, `temporal_response`, `temporal_table`, `director_dynamics` | Opt-in temporal drive (#13): a periodic piecewise-constant voltage per level (PWM, binary bit planes, or declared segments) and the director's dynamic response (1D Ericksen-Leslie torque balance without flow, rotational viscosity `Material.gamma1_pa_s`). Gives the periodic steady state over one frame: time-resolved phase, the frame-mean reflection, the peak-to-peak and RMS phase flicker and the coherent fraction (*Temporal drive* below). |
| `os_optics_lc.design` | Opt-in (#16), imported on its own: `search_cells` enumerates declared candidate cells (`candidate_cells`: materials, pretilts, alignment azimuths, stacks) over a gap grid against `Targets` (a stroke at each wavelength within a voltage budget, optional limits on polarization leakage, axis coupling, the engine's phase-only error, amplitude ripple and response time), refines the edges of every feasible gap window and ranks the feasible designs; `tolerance_analysis` gives the sensitivities of stroke, drive voltage and leakage to gap, pretilt, alignment, birefringence and temperature errors and a seeded Monte Carlo yield (*Design search and tolerance* below). |
| `fit_stroke` | Fits the gap and/or the extraordinary-index Cauchy coefficients so that the full-stroke phase matches stated strokes at several wavelengths, and states what the data do and do not constrain. |
| `PhaseCurve`, `fit_cell`, `table_uncertainty` | Calibrates a cell to measured phase-versus-level curves (#15): any of the gap, the `n_e` Cauchy coefficients, the pretilt, `K11`, `K33`, `eps_par`, `eps_perp` and a drive scale and offset, from curves at one or more wavelengths and temperatures (relative phases or absolute retardance, unwrapped or modulo `2 pi`, with declared sigma). States the constrained and unconstrained parameter combinations, the covariance and a chi-square consistency test, and carries the covariance to a table's per-level phase and amplitude sigma (*Calibration* below). |
| `os_optics_lc.engine` | `to_phase_response` (`TabulatedPhaseResponseV1`), `to_calibrated_phase_response` (the table of a calibrated cell, its uncertainty stated in the `source` and returned beside it), `to_modulator_model` (`ModulatorModelV1`, `LCOS_PHASE`), `device_plane_field` (field at the pixel centres of an os-optics model, or at the samples of a sub-pixel field, and its reflected / incident power); opt-in, `subpixel_samples`, `to_subpixel_field` and `with_subpixel_fields` (a pattern's sub-pixel field, for an engine that carries one) and `to_frame_mean_phase_response` (the table of a temporal drive's frame-mean reflection). |

```python
from os_optics_lc import Cauchy, Cell, DriveMap, Material, lookup_table, pattern_field

material = Material(n_o=Cauchy(1.48, 0.004), n_e=Cauchy(1.60, 0.012), k11_pn=14.0, k33_pn=16.0,
                    eps_par=3.5, eps_perp=7.5)
cell = Cell(material, gap_um=3.0, mode="VA", pretilt_deg=88.0, mirror_reflectance=0.9)
drive = DriveMap.linear(256, 0.0, 6.0)
table = lookup_table(cell, drive, 532.0)
print(table.stroke_rad, table.phase_rad[:4])
```

## Conventions

These are the conventions of the os-optics `MODULATOR` model.

- **Frame.** Device frame: the reference plane `z = 0` is the active face (the top of the declared stack), and +Z is
  its outward normal. Light arrives from +Z. The mirror lies below the liquid crystal, and cover layers lie between the
  liquid crystal and the reference plane. The incident medium is above the reference plane. By default its index
  matches the ordinary index: an ideal anti-reflection cover, through which the ordinary wave meets no interface (so
  the orthogonal axis meets none at normal incidence; at oblique incidence its wave is in general not purely ordinary).
- **Director.** The director lies in the plane spanned by +Z and the alignment direction (`alignment_azimuth_deg`,
  from +X toward +Y). Its tilt is measured from the substrate plane: ECB rests near 0 deg and VA near 90 deg. The
  pretilt is the same at both boundaries, giving an untwisted, splay-free rest state.
- **Phase.** Time dependence is `exp(-i omega t)`, so a longer optical path gives a positive phase. The reflected field
  of a pixel multiplies the incident field by the reflection matrix.
- **Normalization.** Reflection matrices are normalized to an ideal mirror (a perfect conductor) at the reference
  plane, which gives the identity. Jones vectors are the tangential field `(E_x, E_y)` in the device frame. At oblique
  incidence this is the tangential projection, equal to the transverse Jones vector to second order in the angle.
- **Axes.** The modulated axis `a` is the alignment direction. The orthogonal axis `b` is `a` turned +90 deg.
  `phase_rad` is the full round-trip phase of `R_aa`, unwrapped onto the WKB branch: an undeformed ECB cell gives
  `2 k0 n_e d`. `retardance_rad` is `phase(a) - phase(b)`. Where the extraordinary and the ordinary wave are
  decoupled (normal incidence, or incidence in the director's plane), a Berreman `lookup_table` carries the phase
  continuously in voltage instead, whole turns from that branch where the per-level rounding is off (behind a thin
  metal front, a strongly absorbing cover or inside a high-finesse resonance, `LookupTable`, *Branch*).
  If the waves couple or the winding changes with voltage, the table follows the phases of each diagonal
  element's numerator and the shared boundary determinant separately (`"continuation"`). This also corrects the
  orthogonal phase under coupling. Near a field null or if refinement runs out, an unverified branch keeps the
  per-level phases (`"unresolved"`), with a `PhaseBranchWarning` for jumps greater than pi or exhausted refinement.
  All these checks depend on sampling between levels. A turn finer than that sampling can escape detection.
  Near critical coupling, check a coarse table against a finer one.
- **Power.** `power_ratio` is reflected over incident power: the plane-wave flux through the reference plane. The
  mirror is a perfect conductor scaled by `sqrt(mirror_reflectance)`, or a declared multilayer mirror
  (`Cell(..., mirror=Mirror(layers, substrate_index=..., substrate_extinction=...))`, below).
- **Mirror stack.** A `Mirror` lists plain isotropic layers from the liquid crystal downward on a semi-infinite
  substrate (complex index `n + i k`; `None` is a perfect conductor). Both methods take its reflection from the stack
  itself, its phase and loss included: `"berreman"` as the boundary condition below the liquid crystal at every angle
  and polarization (exact transfer matrices, the substrate's transmitted or evanescent waves), `"jones"` as each wave's
  normal-incidence reflection seen from the liquid crystal next to the mirror (`Mirror.reflection_coefficient`). A
  declared mirror keeps `mirror_reflectance` at 1: amplitudes and the engine model's `reflectance` are then relative to
  an ideal mirror, and the stack's loss is in the amplitudes. The phases' round-trip estimate adds the mirror's own
  phase relative to a perfect conductor, the ordinary wave's in `(-pi, pi]` (a whole-turn convention); a table's
  branch test covers the mirror's layers and its extraordinary reflection (`LookupTable`, *Branch*). The values hold at
  every wavelength (no dispersion): a metal's index changes across the visible, so declare a cell per wavelength.
  `Mirror(..., wavelength_nm=633.0)` records the wavelength the indices hold at; a reflection or a table at another
  wavelength then warns (`MirrorDispersionWarning`, once per call and wavelength, at the caller). `name` is a label:
  `phase_only_fidelity` compares mirrors without it, and its error on a mismatch names the layer or substrate that
  differs.

  ```python
  from os_optics_lc import Layer, Mirror

  quarter = lambda n: Layer(n, 0.633 / (4 * n))  # a quarter wave at 633 nm
  enhanced_aluminium = Mirror(layers=(quarter(2.35), quarter(1.46)) * 2, substrate_index=1.37, substrate_extinction=7.62)
  ```
- **Temperature.** A `Cell` holds at one temperature. A `Thermal` model states its coefficients about `reference_c`
  (deg C), to first order, and holds only in its `valid_c` range (default 10 K either side), which `at_temperature`
  enforces. os-optics evaluates a native Project's materials at its environment's `temperature_c` (20 C when the
  Project states none), so give that temperature to `to_phase_response` / `to_modulator_model` with the model. An
  undeclared incident medium stays index-matched to `n_o(T)`; declare `incident_index` to hold it fixed. A shift that
  closes the birefringence (`n_e <= n_o`, past the clearing point) is refused, as for a declared material.
- **Pixel indexing** (adapter). Pixel arrays are `[row][column]`. Column 0 is at -X and row 0 at +Y:
  `x = (c - (Nx-1)/2) px`, `y = ((Ny-1)/2 - r) py`.
- **Engine tables.** The engine reflects the orthogonal axis unmodulated with phase 0. A table entry is therefore the
  modulated-axis phase relative to the orthogonal axis (`reference="ORTHOGONAL"`, the default), or relative to level
  0 (`"LEVEL_0"`). Amplitudes are `|R_aa| / sqrt(mirror_reflectance)`, to be used with
  `reflectance = mirror_reflectance` on the model (1 with a declared `Mirror`, whose reflection the amplitudes carry;
  the phase-only model then reflects the orthogonal axis without the mirror's loss, which `phase_only_fidelity`
  reports). `pattern_field(..., phase_reference="ORTHOGONAL")` gives the
  library field in this convention. `device_plane_field` reproduces it from an os-optics model.
  `coupling="include"` (opt-in, below) also writes the rest of each level's reflection matrix; it needs os-optics 0.19
  or newer.
- **Table resolution.** Table phases (rad) and amplitudes are written on a fixed `1e-9` grid (`TABLE_QUANTUM`, round
  half to even), not to 15 significant digits. The grid is 20 times coarser than the solver's accuracy (converging the
  director further moves a phase by about `5e-11` rad), and far coarser than the differences between environments:
  BLAS kernels, thread counts and the numpy/scipy versions of the Python 3.11 and 3.13 locks move a phase by at most
  `3e-14` rad. A regenerated table, and so its model and os-optics response digest, is therefore byte-identical
  across environments, unless a value lies within that noise of a half-quantum rounding boundary (about `6e-5` per
  entry). Such an entry differs by one quantum, `1e-9`.

## Using with os-optics

The handoff to the os-optics `MODULATOR` model (`LCOS_PHASE`) is a phase response table, not a field. The library
computes the table for a cell, a drive map and a wavelength. os-optics places the device, traces the light to it and
evaluates the pattern.

1. `to_phase_response(cell, drive, wavelength_nm)` returns a `TabulatedPhaseResponseV1` (`kind TABLE`, `data_kind
   INDEPENDENTLY_COMPUTED`, `source "os-optics-lc <version> <method>; ..."`). `to_modulator_model(cell, drive,
   wavelengths, pixel_count=..., pitch_mm=..., fill_factor=...)` wraps one table per wavelength in a `ModulatorModelV1`
   with the cell's alignment azimuth as `modulated_polarization_angle_deg` and its mirror reflectance as `reflectance`.
   Both compute the table at normal incidence unless given the setup's angle: `polar_deg=...` (and `azimuth_deg`, the
   plane of incidence from +X toward +Y) with `method="berreman"`. The engine holds one table per wavelength and
   applies it at whatever angle the light meets the device, so a folded setup should give the chief ray's angle; the
   table's `source` then ends with `; incidence polar P deg, azimuth A deg`.
2. Declare the model in a Project's `optical_models` and point a `custom_part` component at it (`optical_model_id`).
   Alternatively, pass the tables as `phase_responses` to `os-optics native build modulator.lcos_phase`. The
   component's `modulator_pattern` names the drive levels it shows: `{"kind": "UNIFORM", "content": "LEVELS", "value":
   "11"}`, or a `FILE` with a `.npy` integer array of shape `(rows, columns)` beside the Project, bound by its SHA-256.
3. Run the Project with `os-optics project run project.json --out-dir RUN`. Analyse the run with `os-optics results
   modulator RUN --device M --request R.json` (in Python, `load_run(RUN).modulator_field("M", request)`). The outputs
   are `DEVICE_PLANE`, `FOURIER_LENS`, `DIRECTIONS`, `ORDERS` and `COLLECTION`.

The interface, both sides:

| | os-optics-lc | os-optics `MODULATOR_FIELD` |
| --- | --- | --- |
| Reference plane | The active face, `z = 0` of the device frame. +Z is its outward normal, and light arrives from +Z. | The same face (the component's pose places it). |
| Sampling | Pixel centres, `[row][column]`. Column 0 is at -X and row 0 at +Y: `x = (c - (Nx-1)/2) px`, `y = ((Ny-1)/2 - r) py` (`pixel_centres_mm`). | The same centres. `DEVICE_PLANE` reports the illuminated region with the original `rows` / `columns` indices and `x_mm` / `y_mm`. |
| Phase | `exp(-i omega t)`. A pixel multiplies the modulated component by `amplitude exp(+i phase)`. A table entry is the phase relative to the orthogonal axis (`reference="ORTHOGONAL"`, default) or to level 0 (`"LEVEL_0"`). | The same sign. The orthogonal axis is reflected with phase 0. |
| Polarization | Jones vectors `(E_x, E_y)` in the device frame. The modulated axis is `alignment_azimuth_deg`. | `field_x` / `field_y` in the device frame. `field_a` / `field_b` are the components along the modulated axis and across it. |
| Field normalization | Relative to the incident field, normalized to an ideal mirror. The field includes `sqrt(mirror_reflectance)`. | Relative: the incident beam has unit power on the region's pixels (pixel area `pitch^2`). The field never includes the reflectance. |
| Fill factor | `DevicePlaneField.reflected_power_ratio` is `fill * sum abs(E_out)^2 / sum abs(E_in)^2` over the samples. | It sets the active width `pitch sqrt(fill)` per axis and multiplies the irradiance-weighted efficiency once. |
| Power | `reflected_power_ratio` is reflected power over the power incident on the pixel array. | `delivered_relative_power x reflectance`, equal to `delivered_power_W / incident_power_on_array_W` when both are known. |

To compare `device_plane_field(model, pattern, E_in, wavelength).field[np.ix_(rows, columns)]` with `DEVICE_PLANE`
times `sqrt(reflectance)`, match the incident field as well as the coordinates. For the normally incident Gaussian
in the equivalence tests, both Engine builds normalize by the power of the centre samples of `exp(-r^2 / w^2)` over
the reported region. They differ in which amplitude multiplies the source Jones vector after that normalization.

- The CI pin (`e3a0f7d`) uses the point samples.
- The aperture-integrating Engine (`07a4740`) evaluates its truncated Legendre expansion at each centre. For this
  beam the expansion stops at total degree two. The omitted power fraction is below `1e-10`, yet the reconstructed
  amplitude differs from the point samples by about `8.6e-8` of peak. The tests independently project the Gaussian
  over the active aperture of each pixel or sub-pixel sample.

Both builds identify as 0.19.0. The integrating Engine weights delivered power by mean irradiance over each active
aperture. A centre field alone does not determine that mean. The power ratios coincide for a lossless phase pattern
but can differ for spatially varying loss.

**Is the phase-only table enough?** The engine contract takes only the modulated-axis table above, so it drops
whatever couples the two axes or changes the orthogonal axis. `phase_only_fidelity(cell, table)` says how much that is
for a `lookup_table` of the cell at the incidence and with the method of the setup (here the `cell` and `drive` of
*Scope*):

```python
from os_optics_lc import Incident, lookup_table, phase_only_fidelity

table = lookup_table(cell, drive, 532.0, method="berreman", incident=Incident((1, 0), polar_deg=12.0, azimuth_deg=45.0))
report = phase_only_fidelity(cell, table)
print(report.max_field_error, report.max_matrix_error, report.max_conversion_error)
```

By default the report builds the engine's model from `table` itself: the phase-only table computed at that angle.
`engine_table=` builds it from the table the engine is actually given, such as the normal-incidence default, and so
says what using that table at the setup's angle costs. For the synthetic VA cell of `tests/test_oblique_tables.py` at
10 deg in the plane of its modulated axis, the table computed at 10 deg leaves a field error below `1e-3`, while the
normal-incidence table leaves more than 0.1.

At normal incidence with the Jones round trip the engine model is exact (errors at roundoff). At oblique incidence
in a plane that is neither the modulated nor the orthogonal axis, a VA cell's near-vertical director couples the axes.
For the example above (12 deg in the 45 deg plane) the largest field error is 0.36 of the reflected field, and the
polarization conversion is off by up to 0.13 of the reflected power: the engine's table is then an approximation of
that size, however accurately it was computed. With the Jones method at normal incidence the same cell gives
`2e-16`; with Berreman there, interface reflections leave about `1e-4`. At oblique incidence the errors use the
plane-wave power metric (p weighted by `1 / cos^2`).

**Polarization coupling (opt-in, #27).** `engine_reflection_matrix(table)` gives each level's whole reflection matrix
in the engine's frame: across the incident direction `d`, `a_t` is the field direction nearest the modulated axis and
`b_t = d x a_t` (at normal incidence `b_t = -b`), relative to an ideal mirror scaled by `sqrt(mirror_reflectance)`
(`fidelity.py`). In that frame power is the plain norm, so a lossless cell's matrix is unitary even at oblique
incidence off the axis planes, where the tangential matrix is not. An untwisted cell at normal incidence has zero
coupling; incidence off the director plane couples the axes. `to_phase_response(..., coupling="include")` and
`to_modulator_model(..., coupling="include")` write that matrix into the table: `orthogonal_amplitude` /
`orthogonal_phase_rad` and `coupling_ab_*` / `coupling_ba_*`, on the `1e-9` grid, with `reference="ORTHOGONAL"`. The
default, `coupling="omit"`, writes exactly the table above (same bytes and hashes). **Inclusion needs os-optics 0.19 or
newer**, the first engine whose contract has these fields. The adapter checks the installed contract's fields and, on an
older engine, raises `EngineSupportError` (an `ImportError`) naming the missing ones. Its tests are marked
`engine_jones`; they skip on such an engine, also under `OS_OPTICS_LC_REQUIRE_ENGINE=1`, and
`OS_OPTICS_LC_REQUIRE_ENGINE_JONES=1` makes those skips fail (it implies `OS_OPTICS_LC_REQUIRE_ENGINE=1`, so no other
skip passes either); every entry of CI's `engine` job sets it.

**Sub-pixel field (opt-in, #10).** The engine's per-pixel model holds each pixel's response constant across the pixel,
so phase steps between pixels are ideal. `subpixel_samples(cell, drive, pattern, wavelength, pitch_mm=...,
fill_factor=..., oversampling=(s_x, s_y), fringing_um=...)` computes the pattern's reflected field finer than one pixel
with the transition model of `subpixel_field` (*Scope*; `src/os_optics_lc/subpixel.py`), in the layout of the
engine's `SubpixelFieldV1`: samples tiling each pixel's active aperture, sample `(i, j)` of pixel `(r, c)` at entry `[r
s_y + i][c s_x + j]`, each the a-a element relative to `sqrt(reflectance)` (`coupling="omit"`, the per-pixel table's
convention) or the whole matrix (`coupling="include"`), on the `1e-9` grid. `samples.write("field.npy")` writes the
`.npy` file and returns its SHA-256; `to_subpixel_field(samples, "field.npy")` is the field entry and
`with_subpixel_fields(pattern, [entry])` adds it to the component's `modulator_pattern`:

```python
from os_optics_lc.engine import subpixel_samples, to_subpixel_field, with_subpixel_fields

samples = subpixel_samples(cell, drive, levels, 532.0, pitch_mm=(0.008, 0.008), fill_factor=0.93,
                           oversampling=(4, 4), fringing_um=1.5)
samples.write("field.npy")  # beside the Project
pattern = with_subpixel_fields(pattern, [to_subpixel_field(samples, "field.npy")])
```

`fringing_um` is an input, not a result: the Gaussian stands in for the fringing field and the lateral elasticity
together, and its width should come from a measurement (a grating's efficiency) or a 2D cell calculation. For a
pattern that varies along one axis, `subpixel_samples(..., fringing_um=0.0, director_2d=Director2D())` computes that
calculation instead: the row's 2D x-z director and fringing field (`solve_director_row`), each sample reflecting as its
own column (an 8-pixel row at the defaults takes about 0.5 to 4.5 s single-threaded on a 4-core cloud container,
longest for high-contrast ECB gratings; see the model limits). `step_crosstalk(cell, drive, wavelength,
[(from_level, to_level)], pitch_um=...)` reads how far that transition reaches (10-90 % width and a fitted phase
smoothing length, about 2.7 um and 0.95 um for a 1 V to 5 V step of the synthetic VA cell at 3.74 um pitch) and
`pattern_efficiency(cell, drive, wavelength, pitch_um=..., target_phase_rad=...)` a periodic row's efficiency into its
target order beside the ideal-step answer (a P = 8 blaze there: 0.829 against 0.947). For a pattern that varies
along both axes (a vortex, a lens or a checkerboard tile), `director_3d=Director3D(k22_pn=7.0)` solves it as one tile
of a doubly periodic pattern with the 3D x-y-z director, azimuth free (`solve_director_tile`; a 4 x 4 tile at the
defaults with a 1.2 um electrode gap takes 8 to 32 s and about 0.8 GB single-threaded; with no gap, or one the
0.94 um columns do not resolve, 10 to 41 s, and a high-contrast ECB checkerboard can reach the chart's singular
direction after about 2 min and raise); pass `coupling="include"` to `subpixel_samples`, since a twisted column
couples the two axes and turns its b-b element (the a-a form, `coupling="omit"`, refuses a tile whose samples it
would change by more than `OMIT_TWIST_TOL`, `1e-3`). `tile_response(...).order_efficiency(m_x, m_y)` gives the
orders of the a->a element `R_aa` (`output="b"`: of the a->b element).

`tile_efficiency(cell, drive, wavelength, pitch_um=..., director_3d=Director3D(k22_pn=7.0), target_phase_rad=...)`
is the tile's `pattern_efficiency`: for one doubly periodic tile (levels `[row][column]`, or chosen from a target phase
such as a vortex, a lens, a 2D blaze or a checkerboard) the efficiency into the target order `(m_x, m_y)`, the main
parasitic orders, the a->b leak and the overlap with the target field, each beside the local 1D (ideal step) answer
on the same columns. A one-row tile gives `pattern_efficiency`'s answers, and its orders of both outputs sum to the
mirror reflectance. For the synthetic VA cell at 3.74 um pitch a 0 / pi checkerboard puts 0.034 into its (1, 1) order
against 0.182 local 1D, and a 2 x 2 charge-1 vortex keeps an overlap of 0.50 against 0.999. Repeating the vortex
tile gives a vortex/antivortex lattice. The overlap compares with the target held per pixel. Phase resets may
trigger the resolution guard depending on the cell, pitch and grid. An even axis lists its Nyquist order once,
with the positive sign.

The model's limits are in [docs/MODEL_BOUNDARIES.md](https://github.com/JunLin615/os-optics-lc/blob/main/docs/MODEL_BOUNDARIES.md).
For an 8-pixel blaze of 4 um pixels on the synthetic ECB cell of the tests, the first order falls from the
staircase's 0.950 to 0.887, 0.821 and 0.676 at `fringing_um` 0.5, 1 and 2, and the zero order rises to 0.003, 0.011
and 0.050 (`tests/test_subpixel.py`, scalar Fourier series of the samples). **Carrying the field needs os-optics 0.19 or
newer**, the first engine whose pattern contract has `subpixel_fields`. `to_subpixel_field` and `with_subpixel_fields`
check the installed contract and, on an older engine, raise `EngineSupportError` naming what is missing.
`subpixel_samples` itself, `device_plane_field(..., subpixel=samples)` and every default payload need no such engine.
The tests that need it are marked `engine_subpixel`; they skip on an older engine, also under
`OS_OPTICS_LC_REQUIRE_ENGINE=1`, and `OS_OPTICS_LC_REQUIRE_ENGINE_SUBPIXEL=1` (which implies the former) makes those
skips fail; every entry of CI's `engine` job sets it. Against os-optics `main` at `2fbba19` (PR #237
merged; the same figures as at its head `c796039`), the blazed grating with its marker of the equivalence tests at 4
x 2 samples per pixel and `fringing_um=1.5` gives the engine's `DEVICE_PLANE` field at the samples within `7.1e-10` of
the largest field value of `device_plane_field(..., subpixel=...)` and within `1.1e-9` of the library's own field
(tolerance `5e-9`), the a-a elements it applied are the file's, its powers agree within `1e-9`, a whole-matrix field
agrees within the reflection matrix test's tolerance, and other bytes under the field's name are refused. These
figures are from a local run at that commit; os-optics 0.19.0 (the commit `ci.yml` pins) gives the same. Every run of
CI's `engine` job writes the figures it got, with the version and Engine build ID of the os-optics it built and the
bound each test asserts, to its step summary (*Development*).

**Equivalence evidence** (`tests/test_engine_equivalence.py`). These tests run the engine through its normal entry
points: a declared model, a `FILE` pattern, `run_optical_project`, `load_run` and `RunResults.modulator_field`. They
skip when the installed os-optics has no `MODULATOR_FIELD` analysis. The setup is a generic ECB cell with alignment
azimuth 30 deg and mirror reflectance 0.9, a 16-level drive and a 256 x 128 pixel array at 8 um with fill factor 0.93.
The light is a 532 nm Gaussian beam (`w = 0.15 mm`), polarized along X, off centre.

- **Direct library vs adapter vs engine** (`DEVICE_PLANE`), for a uniform gray and for a blazed grating with a marker
  pixel. Results on this machine:
  - The direct field (`pattern_field`, its own director solves) and the adapter field agree within `3.7e-10` of the
    largest field value (tolerance `1e-9`): the tables' `1e-9` grid moves a pixel's field by at most `5e-10`.
  - The adapter field and the engine field agree within `7.1e-10` of the largest field value. The tolerance is `5e-9`:
    the engine's document rounds maps to `1e-9` of their largest value.
  - The engine's per-pixel phases equal the table's, and the marker sits at its original index.
  - `reflected_power_ratio` = 0.837 = 0.93 x 0.9. It equals the engine's `delivered_relative_power x reflectance` and
    `delivered_power_W / incident_power_on_array_W` within `1e-9`.
- **Engine `TABLE` path vs native `LINEAR`, in an ideal limit.** The setup is a perfect mirror with an index-matched
  cover and the Jones round trip. The library calibrates the drive table on its own retardance so that the phase is
  `-2 pi g / 8`, so the table holds these phases by construction (within `4.1e-10` rad, the `1e-9` grid): that part
  checks the calibration, not the library's physics. The evidence is on the engine side. The run with that `TABLE` and
  the run with the engine's `LINEAR` response (`stroke_rad = -2 pi`, 8 levels) were compared with `FOURIER_LENS`
  (f = 100 mm) and `ORDERS`:
  - The focal irradiance agrees within `2e-16` of its largest value and the complex field within `1e-9` (tolerance
    `1e-8`): the table's grid and the document's rounding of maps to `1e-9` of their largest value.
  - The order powers agree within `8e-21` (tolerance `1e-8` relative).
  - The tilted staircase sends 0.69358 of the light on the array to order `(-1, +1)`, where the grating equation puts
    it. An independent plane-wave array factor gives 0.69383 (all orders within `2.6e-4`).
- **Library vs analytic, no calibration.** The library's own ideal limits are tested without the engine run: the
  undeformed retarder and the closed-form oblique uniaxial slab (`tests/test_optics.py`), and the engine table of an
  undeformed cell, whose every level equals `2 k0 (n_e - n_o) d` at 450, 532, 633 and 1064 nm within the grid
  (`tests/test_engine.py`).

## Fit scope

- **Pixel patterns.** `pattern_field` uses the local one-dimensional approximation. Each pixel is an infinite uniform
  cell driven at its level. The model has no fringing field between pixels, no lateral elasticity, no pixel gaps and no
  diffraction inside the cell, so phase steps between pixels are ideal. Real devices smooth them over a few
  micrometres, and that loss of short-period grating efficiency is not predicted here. `subpixel_field` estimates it
  with a declared transition width (a Gaussian smoothing of the RMS voltage), not a fringing-field solution: the width
  is an input, and the shape of the transition, its asymmetry and disclinations are not modelled
  (docs/MODEL_BOUNDARIES.md). With `director_2d=` it solves the transition of a row of pixels instead (2D x-z director
  and fringing field, local-column optics): shape and asymmetry included, disclinations only as smooth walls, and
  patterns that vary along both axes not at all.
- **What strokes fix.** A full stroke is `|phase(V_last) - phase(V_first)|` at normal incidence. Strokes at several
  wavelengths fix the retardance dispersion `d * delta_n(lambda)` at those wavelengths, and nothing else:
  - **Gap and birefringence.** The reduced director profile does not depend on the gap, so strokes cannot separate the
    gap from the birefringence. Fix one of them. `fit_stroke` reports the singular values of the scaled Jacobian, the
    one-sigma uncertainty of each parameter combination for a stated stroke uncertainty, and the combinations left
    unconstrained.
  - **Never constrained.** `n_o`, the elastic constants, the permittivities, the pretilt and the drive curve between
    its end levels. The fit uses their declared values.
  - **Ripple.** With `method="berreman"`, interface reflections add a ripple to every stroke that oscillates with the
    gap. A gap fit can stop in a ripple minimum. The default fit therefore uses `"jones"`. Each Berreman stroke is
    taken on the phase branch of a two-level `lookup_table` (continuous in voltage), not on each end level's own
    `reflect()` branch, which behind a strong absorber can be whole turns off. Each evaluation reflects the 18 to 40
    voltages per wavelength sampled in the absorber examples (determinant continuation can take more). Their directors
    are solved once per fit and reused bit for bit, since the reduced profile depends on neither the gap nor the indices.
    In those examples a first evaluation costs about 30 to 60 times the two end levels' reflections and a later one
    about two thirds of that. Where the table cannot verify a branch the ends keep `reflect()`'s branches and the
    statement says so.
  - **At n_e = n_o.** Strokes near zero can ask for less birefringence than a nematic of positive optical anisotropy
    has. The fit then ends at the constrained optimum on that limit, and its statement says where the uncertainties
    are one-sided: only more birefringence is admissible there, so they are not symmetric one-sigma intervals. A fit
    that ends short of the limit, within one sigma of it, gets the same line: its uncertainties are cut off there.

## Calibration

`fit_cell` fits declared parameters of a cell and its drive to measured level curves; `table_uncertainty` carries the
fit's uncertainty to a table (#15). Everything not named in `fit` stays as declared, and the user declares the mode.

```python
import numpy as np
from os_optics_lc import Cauchy, Cell, DriveMap, Material, PhaseCurve, fit_cell, lookup_table, table_uncertainty

material = Material(n_o=Cauchy(1.50, 0.005), n_e=Cauchy(1.68, 0.015), k11_pn=12.0, k33_pn=18.0,
                    eps_par=15.0, eps_perp=5.0)
drive = DriveMap.linear(64, 0.0, 5.0)
levels = tuple(range(0, 64, 4)) + (63,)
truth = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=2.0)
rng = np.random.default_rng(1)
curves = []
for w in (450.0, 532.0, 650.0):  # synthetic "measurements": phase relative to level 0, 0.02 rad noise
    phase = lookup_table(truth, drive, w, levels=levels).phase_rad
    curves.append(PhaseCurve(w, levels, tuple(phase - phase[0] + rng.normal(0, 0.02, len(levels))), 0.02))
start = Cell(Material(n_o=Cauchy(1.50, 0.005), n_e=Cauchy(1.66, 0.012), k11_pn=11.0, k33_pn=18.0,
                      eps_par=15.0, eps_perp=5.0), gap_um=3.0, mode="ECB", pretilt_deg=3.0)
fit = fit_cell(start, drive, curves, fit=("ne_a", "ne_b_um2", "k11_pn", "pretilt_deg"))
print(fit.parameters, fit.sigma, fit.chi2, fit.degrees_of_freedom)
u = table_uncertainty(fit, 532.0, drive=DriveMap.linear(256, 0.0, 5.0))
print(u.retardance_sigma_rad.max(), u.statement)
```

- **Measurements.** A `PhaseCurve` holds measured phases of drive levels at one wavelength (and, with a declared
  `Thermal` model, one temperature), each with a one-sigma uncertainty, in the library's sign convention (an ECB
  cell's phase falls with voltage). `reference="RELATIVE"` (default) is the modulated-axis phase up to one constant per
  curve (an interferometer, phases relative to one level): the constant is fitted with the curve and costs one degree
  of freedom. `reference="ORTHOGONAL"` is the retardance relative to the orthogonal axis, absolute (a polarimeter),
  the phase of the engine's default tables. A curve against voltage is a curve against the levels of
  `DriveMap.table(voltages)`.
- **Wrapped data.** `wrapped=True` declares phases known modulo `2 pi`: residuals are wrapped differences, so the data
  need no unwrapping, and the fit returns each curve put on the fitted model's branch (`unwrapped_rad`). Whole turns
  then rest on the model and the sampling: where the fitted phase moves by more than `pi` between levels neighbouring
  in voltage, the statement names them (`unresolved_branch`). A wrapped least squares has one minimum per whole-turn
  assignment, so start within half a turn of the stroke; a wrong one shows in the chi-square.
- **What the data constrain.** The fit reports each right singular vector of the Jacobian of the weighted residuals
  (in the scale steps of `CALIBRATION_SCALES`) with its one-sigma uncertainty, constrained when that is at most one
  step. Exact degeneracies of the model appear there: at one temperature the director depends on `K11`, `K33`,
  `eps_par`, `eps_perp` and the drive only through `K33 / K11`, `eps_par / eps_perp` and `drive_scale^2 * eps_perp /
  K11` (`(drive_scale * V + drive_offset_v)^2 * eps_perp / K11` with a fitted offset, `eps_perp / K11` with neither;
  the statement prints the form for the fitted set), and the gap separates from
  `n_e` only at second order (one curve at 0.05 rad noise leaves `gap - n_e` unconstrained; at 0.01 rad it can
  constrain both). The director's degeneracies stay exact across temperatures only while the permittivities shift in
  proportion to their values: a `Thermal` with `deps_par_dt` / `deps_perp_dt` shifts them by fixed amounts, so curves
  at several temperatures can then fix the common scale of the elastic constants and permittivities, but only through
  those declared slopes (not propagated). The fit names such combinations (`thermal_slope_combinations`) and states
  that the absolute scale rests on the slopes. The phases depend on the `n_e` Cauchy coefficients only through `n_e`
  at the curves' wavelengths, so more fitted Cauchy terms than measured wavelengths (`ne_a` and `ne_b_um2` from one
  wavelength) leave an exact degeneracy of the dispersion, which a table at another wavelength does not share. Exact
  degeneracies have rounding singular values, so several of them mix in the SVD: the fit classifies the unconstrained
  span as a whole (principal angles with the model's analytic exact null space, the director's and the dispersion's),
  names the exact degeneracies in their own basis and the weak rest rediagonalized. A parameter that takes part in an
  unconstrained combination has `sigma` `inf`. `n_o` is not fitted: it is nearly degenerate with `ne_a`. A fit that
  ends on or within one sigma of a limit (a pretilt of 0, the drive's 0 V for a fitted offset) is stated as such.
- **Statistics.** Least squares of the residuals over their declared sigma, with `fit_stroke`'s limit handling (a step
  to `n_e <= n_o` or to a cell the library refuses is rejected; a fit that ends on `n_e = n_o` is continued on the
  limit). `covariance` is the inverse of `J^T J` over the constrained combinations at the declared sigma, not scaled
  by the misfit. The statement gives `chi2`, the degrees of freedom (data less fitted constants less constrained
  combinations; each weakly constrained fitted combination can take up to one more, which it says) and the
  probability of a larger misfit; below
  `1e-3` the fit is `consistent=False` and `table_uncertainty` refuses it unless `inconsistent="scale"` (the
  covariance times `chi2 / dof`, said so).
- **Propagation.** `table_uncertainty` evaluates the table at the fit and one sigma either way along each constrained
  combination: the linear propagation with central differences at the one-sigma scale, its covariances between levels
  (`retardance_covariance`, `level0_covariance`, `amplitude_covariance`) and a second-order term as a check of the
  linearisation (not checked, and said so, where every constrained combination is one-sided at a limit). The
  propagated quantities are the engine table's columns: the retardance, the retardance relative to level 0
  (`level0_sigma_rad`, the `reference="LEVEL_0"` column; off normal incidence it differs from the modulated-axis phase
  relative to level 0) and the amplitude. Along each unconstrained combination it measures how far the table moves
  per scale step: a table that does not move shares the degeneracy, one that moves is `bounded=False`, and the
  statement says by how much (and, for a weak combination with a finite sigma, about how much at that sigma,
  extrapolated). An exact degeneracy of the model at the curves' conditions (the director's at their temperatures, the
  dispersion's at their wavelengths) carries no information (it is projected out of the finite-difference Jacobian
  before the constrained / unconstrained split, where its singular value is only at the finite-difference or solver
  level: sigma `inf`, also in the table's `unconstrained`, `exact_degeneracies` marks it) and its valley can be curved
  (`eps / s^2` against `s`), so it is probed along the exact valley, not the straight combination: a table at those
  conditions does not depend on it (`bounded`, stated as a shared exact degeneracy); a table at another wavelength
  (the dispersion's), or at another temperature under permittivity slopes (the director's), can, and then the
  statement gives the real change along the valley per scale step, never an extrapolation. A combination the table
  could not be followed along is stated as such and unbounded, with no figure. A
  Monte Carlo of repeated noisy fits in `tests/test_calibrate.py` checks the one-sigma coverage of the parameters and
  the propagated table sigma.
- **To the engine.** `TabulatedPhaseResponseV1` has no uncertainty field, so
  `os_optics_lc.engine.to_calibrated_phase_response(fit, wavelength_nm, ...)` writes `to_phase_response`'s table of the
  calibrated cell and drive, appends the largest and median one-sigma phase uncertainty (of the written column, for
  the table's `reference`), the largest amplitude uncertainty (of the written amplitude, after any clip), the
  extrapolated change along a weakly bounded
  combination, any unbounded one and a scale fixed only by declared thermal slopes to its `source`, and returns
  the `TableUncertainty` beside the payload. `data_kind` stays `INDEPENDENTLY_COMPUTED`.

## Temporal drive

Opt-in (#13). A digital LCOS panel drives a gray level as a periodic pulse pattern, not a steady voltage, so the
director and the phase ripple within each frame. `Waveform` declares one period of the voltage across the liquid
crystal (`Waveform.pwm`, `Waveform.bit_planes` with binary-weighted planes and `repeats` per frame, or segments of
your own); `WaveformDrive` maps levels to waveforms, and its `rms_drive()` is the `DriveMap` of the static model.

```python
from os_optics_lc import Cauchy, Cell, Material, Waveform, temporal_response

material = Material(n_o=Cauchy(1.50, 0.005), n_e=Cauchy(1.68, 0.015), k11_pn=12.0, k33_pn=18.0,
                    eps_par=15.0, eps_perp=5.0, gamma1_pa_s=0.1)
cell = Cell(material, gap_um=3.0, mode="ECB", pretilt_deg=2.0)
for hz in (60, 240, 960, 3840):
    r = temporal_response(cell, Waveform.pwm(0.5, 1 / hz, 3.0), 633.0)
    print(hz, r.flicker_pp_rad, r.flicker_rms_rad, r.coherent_fraction)
```

With this synthetic cell (`tau = gamma_1 d^2 / (K11 pi^2) = 7.6 ms`) one 3 V pulse of duty 0.5 per frame flickers by
7.68, 3.05, 0.90 and 0.23 rad peak to peak (2.68, 0.90, 0.26 and 0.067 rad RMS) at 60, 240, 960 and 3840 Hz, and the
frame-mean field keeps 0.18, 0.41, 0.93 and 0.995 of the reflected power (`coherent_fraction`). The usual rule holds:
a higher refresh rate, or the same pulse repeated within the frame (`Waveform.pwm(0.5, 1 / 240, 3.0, pulses=4)`
gives 0.90 rad, as one pulse at 960 Hz; `repeats` does the same for the planes of `Waveform.bit_planes`), shrinks the
ripple, about as `1 / f` once the frame is short against the director's response. More bits at the same frame rate do
not by themselves: the most significant plane still lasts half the frame.

The model (`os_optics_lc/temporal.py`):

- **Director.** The static solver's 1D splay-bend energy and self-consistent field, relaxing by the torque balance
  `gamma_1 dt/dt = -dF/dt` (Ericksen-Leslie without flow). The field follows the instantaneous voltage, held by a source
  as in a digital (SRAM) pixel; the torque goes with `V^2`, so polarity inversion does not enter.
- **Time integration.** An L-stable second-order SDIRK method with Newton stages and a filtered local error estimate
  (`step_tol`, default `1e-5` rad of tilt); steps end on every voltage switch. The periodic steady state is solved by
  shooting (Newton on the period map with its monodromy matrix) to `periodic_tol` (default `1e-10` rad), from the
  static director at the RMS voltage. At the defaults the phases, the flicker and the coherent fraction are within
  `3.6e-5` of a run at `step_tol=1e-8` for the cell above (the RMS flicker at 60 Hz; `1.3e-5` at 240 Hz, under `5e-6`
  at 960 and 3840 Hz). A level of that example takes about 0.4 s (3840 Hz) to 2.5 s (60 Hz) on one core. A full 8-bit
  table is 256 such responses: for the cell above at 60 Hz, `temporal_table` of `WaveformDrive.bit_planes(8, 1 / 60,
  3.0)` takes about 8 min and that of `WaveformDrive.pwm(256, 1 / 60, 3.0)` about 7.5 min (2 s per level, the slowest
  3.8 s); a stiffer cell or drive takes longer per level. Give `levels=` the levels a design uses.
- **Optics.** Each sample is reflected as a static state (Jones or Berreman). Phases are carried continuously in time
  from the quasi-static level's branch. Frame means are time averages over one period: `mean_jones`, the phase and
  modulus of the mean modulated element (`mean_phase_rad`, `mean_amplitude`), and `coherent_fraction = |<R_aa>|^2 /
  <|R_aa|^2>`, at most 1. This is a coherent-field model, not a time-averaged intensity model: `1 - coherent_fraction`
  is the power outside the frame-mean field, not power lost. When every pixel flickers in step (a uniform level, whose
  flicker only moves a piston), an intensity detector loses no power, yet the frame-mean amplitude is lowered
  (`mean_amplitude` is `sqrt(0.18)` of the RMS reflected amplitude in the 60 Hz example above), so do not read
  `coherent_fraction` as lost efficiency.
- **Checked limits** (`tests/test_temporal.py`): a 0 % or 100 % duty is the static level; a small tilt relaxes with
  `tau = gamma_1 d^2 / (K pi^2)` (`K11` ECB, `K33` VA, `relaxation_time_s`) and grows above threshold with
  `tau / ((V / V_th)^2 - 1)`; at a constant voltage the free energy falls by the dissipated `gamma_1 integral
  (dt/dt)^2 dz`; a frame short against the response gives the RMS director (the mean phase tends to the quasi-static
  phase as `T^2`, the ripple to its first-order prediction); a response fast against the frame gives the two-level
  switch (duty-weighted mean phase, RMS ripple `|dphi| sqrt(D (1 - D))`); the frame mean of a passive cell is passive.

For the engine, whose `LCOS_PHASE` tables are static, `to_frame_mean_phase_response(cell, wdrive, wavelength_nm)` writes
each level's frame-mean reflection as an ordinary `TabulatedPhaseResponseV1` (same fields, grid, `reference`,
incidence and `coupling` options as `to_phase_response`): the phase of the mean field and its modulus, lowered by the
flicker. Its `source` states the largest flicker and the smallest coherent fraction. The engine then propagates the
frame-averaged field. That single table omits the fluctuating part of the power.

For a detector that integrates **intensity**, use `os_optics_lc.engine.iter_subframe_phase_responses` at normal
incidence (scalar Jones model, orthogonal reference). All waveforms must start together and have the same period.
Replace the model's single wavelength table with each `frame.response` in turn, keeping the pattern fixed.
Sum the detector intensities multiplied by `frame.weight`. For example, given an existing single-wavelength
`model` and your own `detector_intensity` function for propagating it:

```python
from os_optics_lc.engine import iter_subframe_phase_responses

intensity = sum(
    frame.weight * detector_intensity({**model, "phase_responses": [frame.response]})
    for frame in iter_subframe_phase_responses(cell, wdrive, wavelength_nm)
)
```

Each table covers every gray level at the same `frame.time_s`. The caller handles time and weights outside the
static engine contract. The iterator uses four propagation times per interval of the combined adaptive grids.
A many-level drive can require many more propagations than levels. Check numerical sensitivity with a smaller
`step_tol`. The per-level dynamic solve and quadrature are separate from the detector propagation.

The model omits backflow (which speeds switching and gives the optical
bounce at turn-off), the pixel's electrical response (declare finer segments to approximate a finite rise), charge-held
analog pixels, the frequency dependence of the permittivities, ions and flexoelectricity, and the temperature
dependence of `gamma_1` (`at_temperature` keeps it: declare it at the temperature of use). Sub-pixel fields still use
RMS voltages (docs/MODEL_BOUNDARIES.md).

## Design search and tolerance

Opt-in (#16): `from os_optics_lc.design import ...`. The forward question: which declared cell reaches a stroke at given
wavelengths within a voltage budget, and how far does that move when the gap, the pretilt, the alignment, the
birefringence or the temperature is off? Every number comes from the library's own physics: `lookup_table` (the
declared method), `phase_only_fidelity`, the director and round trip solved at a voltage, `at_temperature` and
`relaxation_time_s`. They are engineering targets of the declared model, not a vendor guarantee.

```python
from os_optics_lc import Cauchy, Material
from os_optics_lc.design import Targets, Tolerances, candidate_cells, search_cells, tolerance_analysis

material = Material(n_o=Cauchy(1.48, 0.004), n_e=Cauchy(1.60, 0.012), k11_pn=14.0, k33_pn=16.0,
                    eps_par=3.5, eps_perp=7.5, gamma1_pa_s=0.1)
targets = Targets((532.0, 633.0), v_max=6.0, max_conversion=0.002, max_relaxation_time_s=0.008)
search = search_cells(candidate_cells([material], [86.0, 88.0]), targets, gaps_um=[2.5, 3.0, 3.5, 4.0])
print(search.statement)
cell = search.evaluated[0][1].cell  # pretilt 86 deg, 3.0 um
tolerance = tolerance_analysis(cell, targets, Tolerances(gap_um=0.1, pretilt_deg=1.0, alignment_azimuth_deg=1.0),
                               samples=200, seed=1)
print(tolerance.statement)
```

With this synthetic material the search finds the gap window 2.845 to 3.554 um at a pretilt of 86 deg (2.862 to 3.554
um at 88 deg): below it the 633 nm stroke needs more than 6 V, above it the response time `gamma_1 d^2 / (K33 pi^2)`
exceeds 8 ms. The drive that reaches 2 pi at both wavelengths falls from 6 V to 3.93 V across the window, and the best
design by drive voltage is its upper edge (22 evaluations, about 2 s). At 3.0 um, with a gap error of 0.1 um and
pretilt and alignment errors of 1 deg (standard deviations), 200 samples give a yield of 0.745 +- 0.031 (Wilson 95 %
interval 0.680 to 0.800, about 30 s): the 633 nm stroke fails in 6.5 % of the cells, its spread dominated by the gap
(2.21 rad per um, 99.5 % of the variance), and the leakage limit in 20.5 %, all from the alignment error.

- **Evaluation** (`evaluate_cell`, `CellPerformance`). The cell's table at each wavelength on `voltage_steps`
  voltages (default 33) over the budget. The stroke is the largest change of the engine table's phase (the retardance)
  from `v_min`: a calibrated look-up table can use any phase in that range. `stroke_voltage_v` is the lowest voltage
  that reaches the target (bracketed on the grid, then solved with the director at that voltage); `drive_v`, the
  largest over the wavelengths, and `drive()` give the drive to hand `to_modulator_model` with the cell. Leakage
  (`conversion`, the share of the reflected power in the polarization orthogonal to the incident one), axis coupling,
  the phase-only field error and the amplitude ripple are maxima over the whole budget, or with
  `Targets(limits_over="drive")` over the operating range `[v_min, drive_v]` (the cell's own table of the budget's
  voltages below `drive_v` and `drive_v` itself, one more table per wavelength), which feasibility and the
  `"conversion"` and `"field_error"` ranks then follow. Each target gives a relative margin; a cell is feasible when
  none is negative.
- **Search** (`search_cells`). An enumeration, not an optimizer: every candidate at every gap of the grid, the edges
  of each feasible gap window refined (regula falsi on the smallest margin) to `gap_tol_um`, the feasible designs
  ranked by `rank` (default `"drive_v"`; also `"margin"`, `"relaxation_time_s"`, `"conversion"`, `"field_error"`). A
  key monotone in the gap is best at a window edge, which is refined; any other is ranked at the grid's resolution. An
  infeasible target gives `best is None` and a statement that no cell of the declared range is feasible. Not searched:
  anything not declared as a candidate (material constants, pretilts, azimuths, stacks), the drive curve between
  levels, the flicker of a PWM or bit-plane drive (only the small-angle relaxation time: evaluate finalists with
  `temporal_table`), fringing between pixels.
- **Tolerance** (`tolerance_analysis`, `Tolerances`). Independent normal (standard deviations) or uniform (half widths)
  errors of `gap_um`, `pretilt_deg`, `alignment_azimuth_deg`, `ne_a` (a birefringence offset) and `temperature_c`
  (with a `Thermal` model). The incident polarization stays the nominal cell's, so an alignment error shows as
  leakage, which is quadratic in it: the sensitivities are central differences with their curvatures, and the
  predicted spread keeps the curvature term. A pretilt error across the substrate plane (ECB) or the normal (VA) is the
  mirrored tilt with the azimuth turned by 180 deg, the same director; any other cell the model refuses, or whose
  evaluation it refuses (a `ValueError`), is an invalid sample and fails. The Monte Carlo draws with
  `numpy.random.default_rng(seed)`, so a run is reproduced by its seed and its first `n` samples are those of a run of
  `n` (`yield_at(n)`); it reports the yield, its binomial standard error and Wilson interval, the pass fraction per
  target, which parameter dominates each metric (`dominant`), and per sample also the uncalibrated `phase_error_rad`:
  how far the nominal table's phases are off for that cell (`Targets.max_phase_error_rad` can limit it). A yield over
  both the stroke targets and `max_phase_error_rad` mixes two scenarios: the stroke counts what each device's own
  calibrated look-up table can use, the phase error what the nominal table gets wrong uncalibrated (`target_yield`
  gives each target's share on its own).
- **Costs.** One evaluation is about 50 ms per wavelength with the Jones method at the defaults (80 to 160 ms with the
  Berreman method). A search costs one per candidate and grid gap plus about 2 to 15 per refined edge; a tolerance
  analysis `2 + 2 P + samples` for `P` declared parameters.
- **Checked** (`tests/test_design.py`): the gap of exactly a 2 pi stroke (the Jones stroke is proportional to the
  gap), its approach to `lambda / (2 delta_n)` as `1 / V`, the response-time edge at `pi sqrt(tau K / gamma_1)`, the
  stroke voltage against a direct solve, the sensitivities against independent finite differences and the exact gap
  and `tau` slopes, the leakage of a turned retarder `sin^2(2 delta) sin^2(Gamma / 2)` sample by sample, and a yield
  that converges to its analytic value and is reproduced by its seed.

## Limits

The full list of what is and is not modelled, with the issue that would change each line, is
[docs/MODEL_BOUNDARIES.md](https://github.com/JunLin615/os-optics-lc/blob/main/docs/MODEL_BOUNDARIES.md). In short:

- Untwisted cells only: no twist elastic term (`K22`), no twisted-nematic modes, no flexoelectricity. Strong anchoring
  with the same pretilt at both boundaries. The voltage is the RMS value across the liquid crystal, with no drop
  across alignment layers. Temperature enters only through a declared linear `Thermal` model, with no heat transport
  and no self-heating.
- Cover layers are plain isotropic layers, lossless or absorbing (`extinction`, the imaginary part of the index, the
  same at every wavelength). `ReflectionResult.loss_ratio` is the power the stack and the mirror absorb (and a
  dielectric mirror's substrate carries away). The mirror is a scaled perfect conductor, or a declared multilayer
  `Mirror` with its own phase and loss, at fixed indices (no dispersion). A thick cover glass should be the incident medium
  (`incident_index`), not a coherent layer. An absorbing cover lowers the orthogonal axis too, which the engine
  reflects with the mirror's `sqrt(reflectance)`: `phase_only_fidelity` reports it as `orthogonal_amplitude_error`.
- `"jones"` is a normal-incidence model. Oblique incidence needs `"berreman"`, and its Jones vectors are tangential
  components.
- **Tables the engine cannot carry.** os-optics reflects the orthogonal axis unmodulated with amplitude
  `sqrt(reflectance)`. A stack whose orthogonal axis meets reflecting interfaces cannot be represented exactly, nor can
  one whose modulated-axis amplitude exceeds `sqrt(mirror_reflectance)` (a lossy mirror under a reflecting top
  interface, or oblique incidence off the planes of the two axes). `to_phase_response` refuses the second case, or
  with `amplitude_overshoot="clip"` writes those amplitudes as 1 and states it in the table's `source`.
  `phase_only_fidelity` measures what the first case, and the cross-coupling of oblique incidence, cost.
- The design search (`os_optics_lc.design`) enumerates declared candidates and gaps; it searches no material constant
  and assumes a calibrated look-up table. Its tolerances are independent, with no correlations between parameters.
- The temporal drive model is opt-in, 1D and without backflow (*Temporal drive*); every static result, and the default
  table, is for a steady RMS voltage. No drive electronics (gamma tables, the pixel circuit) and no measured device
  data. The tests and examples use synthetic numbers only.

## Development

- `uv sync --frozen --extra test` and `uv run pytest`. To run the adapter and equivalence tests, add the engine:
  `uv sync --frozen --extra test --extra engine`, then `OS_OPTICS_LC_REQUIRE_ENGINE=1 uv run --no-sync pytest`. With
  that variable the session must collect the `engine` tests, and a skipped test (an engine test without os-optics, or
  any other) fails, except an `engine_jones` test on an engine contract without the reflection-matrix fields and an
  `engine_subpixel` test on one without the sub-pixel fields (os-optics older than 0.19).
  `OS_OPTICS_LC_REQUIRE_ENGINE_JONES=1` and `OS_OPTICS_LC_REQUIRE_ENGINE_SUBPIXEL=1` fail those too; each
  implies `OS_OPTICS_LC_REQUIRE_ENGINE=1`, so it needs no second variable. `OS_OPTICS_LC_EVIDENCE=<file>` writes the
  figures the sub-pixel comparison tests assert (each with its bound) and the installed engine's version and build ID
  to that file as a Markdown table (`tests/conftest.py`).
- Supported Python: 3.11 and later. CI (`.github/workflows/ci.yml`) runs on request only and is advisory.
  It has two jobs, on Python 3.11, 3.13 or both, chosen by its `suite` (see *Choosing the checks*):
  - `test`: the suite in the locked environment without the `engine` extra, so the `engine` tests skip there, then
    the sdist and wheel build.
  - `engine`: builds os-optics from the public source commit pinned by `OS_OPTICS_COMMIT` in `ci.yml`, using that
    commit's `scripts/build_dist.py` and hashed build tools. The job verifies the commit and the Engine build ID
    (`OS_OPTICS_BUILD_ID`), installs the wheel, checks that the locked packages are unchanged, and runs the full
    suite with `OS_OPTICS_LC_REQUIRE_ENGINE=1`, `OS_OPTICS_LC_REQUIRE_ENGINE_JONES=1` and
    `OS_OPTICS_LC_REQUIRE_ENGINE_SUBPIXEL=1`, so no test may skip, and appends the sub-pixel comparison figures
    (`OS_OPTICS_LC_EVIDENCE`) to its step summary; a passing run that records none fails. A further entry, `engine (Python 3.13, os-optics
    main)`, does the same with the head of os-optics `main` at the time of the run, and writes the commit and build ID
    it built to its step summary. `main` of this repository tracks the engine's `main`, and a joint release pins the versions
    against each other. The default suite, `engine-main`, runs only that entry.
- Releases: `.github/workflows/release.yml` (PyPI Trusted Publishing on a published GitHub release; a manual run is a
  build-only release rehearsal and never publishes).
  See [RELEASING.md](https://github.com/JunLin615/os-optics-lc/blob/main/RELEASING.md) for release and documentation policy.
- The Berreman method is implemented from the original formulation (D. W. Berreman, J. Opt. Soc. Am. 62, 502 (1972)).
  No code is copied from other liquid-crystal optics packages.

### Choosing the checks

Developers choose the checks for a change, including none. Useful ones are none for prose, `uv run pytest` for a part the
engine does not reach, and the suite with the engine for the rest. A manual run of `ci` (*Run workflow*) takes a suite:
`engine-main`, `library` (the `test` job) or `full` (both jobs, with the pinned os-optics too). Its `gate` job passes only
when every job of the suite ran and succeeded. The policy and the jobs of each suite are in
[CONTRIBUTING.md](https://github.com/JunLin615/os-optics-lc/blob/main/CONTRIBUTING.md#ci-policy-and-budget).

## Acknowledgments

We thank the UPOLabs team, especially Mr. Chao Xue (薛超), for their technical support.

## License

MIT, see `LICENSE`.
