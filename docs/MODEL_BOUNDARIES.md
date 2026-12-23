# Model boundaries

What `os-optics-lc` models and what it does not, in one place. Each row is backed by the source on `main`. The last
column names the open issue that would move the boundary, where there is one. The [README](../README.md) gives the
conventions and the evidence.

## The cell

| Part | Modelled | Not modelled | Issue |
| --- | --- | --- | --- |
| Liquid-crystal mode | Untwisted ECB (positive dielectric anisotropy, homogeneous) and VA (negative anisotropy, vertical) cells. The director lies in the plane of +Z and the alignment azimuth (`cell.py`, `director.py`). | Twisted nematic, IPS / FFS (in-plane fields), the twist elastic constant `K22`, flexoelectricity, ions. | |
| Anchoring | Strong anchoring with the same pretilt at both boundaries (`director.py`): ECB in `[0, 45)` deg, VA in `(45, 90]` deg from the substrate plane (`Cell`). | Weak anchoring, different pretilts at the two surfaces, hybrid alignment. | |
| Director | 1D Frank-Oseen splay-bend energy across the gap with the self-consistent field at constant charge, solved by damped Newton (`solve_director`). | Lateral variation (see *Pixels*, #10); hysteresis between director branches. | |
| Drive | A gray level maps to a steady RMS voltage across the liquid crystal (`DriveMap`, linear or table). | Voltage drop across alignment layers, gamma tables and bit depth of the electronics (no issue yet); PWM waveforms, the RC response of the cell, phase flicker (#13). | #13 |
| Materials | Cauchy `n_o` / `n_e`, `K11`, `K33`, `eps_par`, `eps_perp` at one temperature. A declared `Thermal` model shifts them, and the gap, linearly about a reference temperature within a valid range (`thermal.py`); `temperature_sensitivity` gives the per-level phase slope. | Coefficients from the order parameter (behaviour near the clearing point), heat transport inside the cell, thermal lensing, self-heating from absorbed light. | |
| Stack | Plain isotropic cover layers, lossless or absorbing (`Layer.extinction`, a complex index `n + i k`, in the Jones and the Berreman paths); the incident medium's index, index-matched to `n_o` by default. A thick cover glass is the incident medium, not a coherent layer. `ReflectionResult.loss_ratio` is the absorbed share. | Dispersion of the layer indices, layers below the liquid crystal (dielectric mirrors), anti-reflection design. The engine's orthogonal axis keeps the mirror's amplitude, so an absorbing cover is approximated there (`phase_only_fidelity`). | #12 |
| Mirror | A perfect electric conductor scaled by `sqrt(mirror_reflectance)`. | Metal phase and its dispersion. | #12 |

## The optics

| Part | Modelled | Not modelled | Issue |
| --- | --- | --- | --- |
| Jones (`method="jones"`, default) | The normal-incidence round trip without internal reflections (`optics.py`). It refuses oblique incidence. | Interface reflections, oblique incidence. | |
| Berreman (`method="berreman"`) | Own 4x4 transfer matrices at polar angles up to 80 deg, with interface and gradient reflections and eigenmode coupling. Jones vectors are tangential components, equal to transverse ones to second order in the angle. | Incidence beyond total internal reflection in the stack (refused). | |
| Pixels (`pattern_field`) | The local 1D approximation: each pixel is an infinite uniform cell at its own level (`device.py`). | Fringing fields between pixels, lateral elasticity, pixel gaps, diffraction inside the cell. So phase steps between pixels are ideal, and the efficiency loss of short-period gratings is not predicted. | #10 |
| Inverse problems | `fit_stroke`: gap and / or the extraordinary-index Cauchy coefficients from full-stroke phases at several wavelengths, with the combinations the data leave unconstrained (README *Fit scope*). | Strokes are computed at normal incidence only. The fit never constrains `n_o`, the elastic constants, the permittivities, the pretilt or the drive curve between its end levels, and strokes alone cannot separate the gap from the birefringence. With `method="berreman"` the interface ripple can stop a gap fit in a ripple minimum (`fit.py`). Fits to measured level curves, amplitudes or leakage; uncertainty propagated to the tables; design search and fabrication tolerance. | #15, #16 |

## The handoff to the engine

| Part | Modelled | Not modelled | Issue |
| --- | --- | --- | --- |
| Engine table | One `TabulatedPhaseResponseV1` per wavelength: the modulated-axis phase relative to the orthogonal axis, and its amplitude relative to `sqrt(mirror_reflectance)`, on a `1e-9` grid (`reference="LEVEL_0"` instead subtracts level 0 and drops the relative phase of the two axes). By default it is at normal incidence; `polar_deg` / `azimuth_deg` (Berreman) compute it at the setup's angle (`engine.py`). | By default (`coupling="omit"`), anything that couples the two axes or changes the orthogonal axis: engine `main`'s `LCOS_PHASE` model is an ideal thin element with the orthogonal axis unmodulated. `coupling="include"` writes each level's whole reflection matrix in the engine's `(a_t, b_t)` frame (`engine_reflection_matrix`), but only an engine contract with those fields accepts it, which os-optics `main` does not have yet (os-optics PR #237); otherwise it raises `EngineSupportError`. One table per wavelength, applied by the engine at every angle a ray meets the device. | #27 |
| What the table drops | `phase_only_fidelity` reports it per level: field error, axis coupling, orthogonal-axis amplitude, polarization conversion. With `engine_table=` it reports the error of the table the engine is actually given. | At oblique incidence it is exact only to second order in the angle (tangential components, no power weight). | #24 |
| Amplitude overshoot | Modulated-axis amplitudes above `sqrt(mirror_reflectance)` (Berreman: interface resonances over a lossy mirror, and oblique incidence off the planes of the two axes, where the tangential reflection matrix is not unitary) are refused by default. `amplitude_overshoot="clip"` writes them as 1, states it in the `source`, and `phase_only_fidelity` reports the clipped share. | A normalization that carries them exactly: the engine's amplitudes are at most 1 of `sqrt(reflectance)`, and its orthogonal axis has exactly that amplitude. With `coupling="include"` the test is each level's largest singular value, and `"clip"` scales the whole matrix; in the engine frame a lossless cell needs no clip at oblique incidence. | |
| Pixel field | `device_plane_field`: the field at the pixel centres of an os-optics model for a level pattern and an incident field, through the model's tables; its `reflected_power_ratio` sums powers at normal incidence, with the fill factor in the power only. | Sub-pixel structure. The engine takes per-pixel levels or phases, not a sampled field. | #10 |

## Data

The tests and examples use synthetic materials and cells only. No measured device data or product data ship with the
package.
