# Live correction of the SLM pattern with the polarization camera

Branch `live-correction`, December 2026.

The minimizer (`get_best_psi`) chooses the SLM bits from the calibration only. Nothing checks what
actually arrives at the sample, so drift since the calibration, crosstalk between neighbouring SLM pixels,
non-uniformity of the SLM and errors in the assumed SLM-to-camera geometry all end up in the written
pattern. The live correction closes the loop: the polarization camera, which images the **sample
plane**, measures the polarization angle ψ that arrives, and the bits are corrected iteratively until
the measured ψ matches the wanted pattern.

On the real setup, the RMS angle error drops from about **1.8–2.0° to about 0.6°** in 4–6 iterations
(~3 s each).

---

## Contents

1. [Quick start](#1-quick-start)
2. [Safety and exposure workflow](#2-safety-and-exposure-workflow)
3. [How it works](#3-how-it-works)
4. [Results](#4-results)
5. [Fringing: large bit jumps and elliptical polarization](#5-fringing-large-bit-jumps-and-elliptical-polarization)
6. [Files and data formats](#6-files-and-data-formats)
7. [Parameters](#7-parameters)
8. [Limitations and known issues](#8-limitations-and-known-issues)
9. [Other changes on this branch](#9-other-changes-on-this-branch)

---

## 1. Quick start

### In the GUI (`GUI_SLM_v2.py`)

The GUI has three tabs, each with its controls on the left and its own plot on the right:

| Tab | Contents |
|---|---|
| **Pattern** | *Minimize pattern* and *SLM pattern file* (**Show**) |
| **Camera & correction** | *Polarization camera* (connect, exposure, frames, **Live view**, **Snapshot**), *Registration*, *Live correction* (settings, start/stop, log) |
| **Illumination** | *LED diode controller* (current, on/off, timed illumination) and the *Elliptec* filter mount |

1. LED on (max current), **ND filter in** (*Illumination* tab).
2. *Camera & correction* tab: **Connect camera**. Default exposure is 500 ms with 2 frames averaged.
   **Live view** shows continuously, next to each other: the **wanted pattern** of what is on the SLM now (as the camera
   should see it, through the registration), the **live AoLP** (angle of linear polarization) and their **difference**, with
   the RMS difference and the camera level in the status line. It keeps running when you press **Show** in the *Pattern* tab
   (the wanted panel follows), and the exposure can be changed while it runs. Without a registration it shows the wanted pattern
   in SLM pixels next to the full camera image. **Snapshot** takes one image (ψ and intensity).
3. **Register SLM → camera** (~20 s). Do this once per session, or whenever the optics were touched. The status
   line then shows the result, e.g. `not mirrored, rotation 1.30 deg, 0.5582 superpixels per SLM pixel ...`.
4. Select the pattern in the *SLM pattern file* list (a minimized `.npz`), and select the calibration
   file in the *Minimize pattern* section (it is used for the ψ-vs-bit slope). The min/max bit from the
   *Minimize pattern* section are the limits for the corrected bits.
5. **Correct selected pattern**. The plot shows the target, the measured ψ, the error map and the RMS error
   per iteration, updated live; the log shows the numbers. **Stop** ends after the current iteration.
6. When it finishes, the best pattern is **on the SLM**, saved as `<name>_corrected.npz` in
   `SLM_optimized_structures/` and selected in the list, so **Show** works with it later.
7. **Cover the camera**, then expose at full power.

![Live view](img/gui_live_view.png)

*Live view with the corrected +1 defect on the SLM: wanted, live AoLP, difference (RMS 0.85°).*

Registration and correction need the camera, so they stop the live view first (press **Live view** again afterwards).

### From the command line

```bat
python live_correction.py register                             :: registration, saved as live_correction/registration_latest.npz
python live_correction.py correct uniform_90.npz               :: correct a pattern from SLM_optimized_structures
python live_correction.py correct 1_defect_100um.npz --iterations 12 --gain 0.5
python live_correction.py correct uniform_90.npz --simulate    :: no hardware: simulated SLM + camera
python fringing_test.py                                        :: fringing test (section 5)
```

The command line versions save an image of every iteration and `<name>_corrected.npz` into
`<DATA_ROOT>/live_correction/<name>_<time>/` (not into `SLM_optimized_structures/`).

---

## 2. Safety and exposure workflow

- During the correction the **ND filter is in** (between the SLM and the sample), so the sample gets only a
  negligible dose even at max LED current. Polarization effects of the ND filter are ignored.
- The correction never moves the filter mount and never changes the LED. When it finishes, a message
  reminds you to **cover the camera** before the full-power exposure (at full power the camera would be
  overexposed; it is not used then).
- The camera brightness is reported as the *camera level*: the 99.9th percentile of the brightest polarizer
  channel inside the SLM area (1 = saturated). Single hot pixels of the sensor reach 1.0 and are ignored this way.
  With 500 ms exposure, LED at 1.5 A and the ND filter in, the level is about 0.5. A warning is logged above 0.95
  (lower the exposure) and below 0.1 (LED off?).

---

## 3. How it works

This section is the overview. The full derivation (registration fit, smoothing, convergence and stability, the noise floor of the
reported RMS, the stopping rule) is in **[LIVE_CORRECTION_ALGORITHM.md](LIVE_CORRECTION_ALGORITHM.md)**.

### 3.1 Conventions

These are the same as in the rest of the program, so a pattern means the same with or without correction:

- Camera Stokes parameters: `S1 = i90 − i0`, `S2 = i135 − i45`, as in `Calibration.SLM_scan` (the opposite sign
  of `polarimetry.stokes`). ψ = ½·atan2(S2, S1).
- The wanted pattern (0–360°) becomes the camera target `ψ_cam = −transform_to_90_m90_range(ψ_wanted)`,
  exactly what the minimizer uses.
- ψ on the camera **decreases** with the bit: ≈ −0.51°/bit, i.e. one 180° period of ψ is about 350 bits.
  The bit range 0–718 covers about two periods.
- Angle errors are wrapped to [−90°, 90°), because the polarization angle is defined modulo 180°.

### 3.2 Registration: where is every SLM pixel on the camera?

The old minimizer assumes that the selected camera ROI rectangle *is* the SLM, axis-aligned and not flipped,
and simply resizes the pattern to it. This was never checked: `calibration_run.py` mirrors the image
(`[::-1, ::-1]`, "Moraš zrcalit!!!") but only for a *uniform* image, where it has no effect, and **Show** does not
mirror at all.

`live_correction.register` measures the geometry instead. Two bits with almost orthogonal polarization
(bit A = 0, ψ ≈ −6°; bit B = 160, ψ ≈ −86°) are used to show six binary patterns:

| Pattern | Used for |
|---|---|
| all A, all B | where the SLM is on the camera, and the reference Stokes vectors of A and B |
| left half B | left/right flip |
| top half B | up/down flip |
| top-left corner B | check (a single asymmetric feature) |
| 5 × 7 grid of 60 px squares | the affine fit |

Every camera superpixel is classified by projecting its Stokes vector onto the line between the "all A" and
"all B" images (0 = A, 1 = B). The SLM area is the largest connected region where A and B differ strongly.
The half-plane patterns give the flips and a rough scale; each grid square is then matched to the nearest
blob on the camera, and the affine map

```
(cam_row, cam_col) = L · (slm_row, slm_col) + t
```

is fitted by least squares to the 35 square centres. A negative `det(L)` would mean a mirror (a single flip),
which would also change the sign of the polarization angle; a 90° rotation is detected and refused.

**Measured on 17.12.2026** (three times, identical to 0.2 superpixel):

- **not flipped and not mirrored**: the SLM's top-left is at the camera's top-left. The GUI's **Show**
  (no flip) is therefore correct, and the geometry does not change the sign of ψ.
- **rotated by 1.30°**,
- **0.558 camera superpixels per SLM pixel** (one superpixel ≈ 1.8 SLM pixels),
- SLM pixel (0, 0) at camera superpixel (181.7, 84.4),
- fit residual 0.47 superpixels, 35/35 squares found.

Because of the 1.3° rotation, an axis-aligned ROI is off by ~24 superpixels (~43 SLM pixels) vertically between
its left and right ends, so the old minimizer used the calibration curve from a slightly wrong place for many pixels.
The live correction does not depend on this, because it uses the measured map.

![Registration](img/registration.png)

*Top row and bottom left: classification of the camera superpixels for the half, corner and grid patterns (white
= bit B); cyan = SLM outline from the fit, red crosses = fitted square centres. Bottom middle and right: ψ with the whole
SLM at bit A and at bit B; the horizontal stripes are the SLM non-uniformity that the correction removes.*

### 3.3 Target on the camera

For every camera superpixel the SLM coordinates are computed with the inverse map. The target is sampled there
**through its Stokes vector** (cos 2ψ, sin 2ψ, bilinear interpolation) and converted back to an angle. This
blurs it a bit, like the optics do, and handles the 180° wrap correctly.

Not every superpixel is used for the error:

- a border of 3 superpixels at the edge of the SLM area is left out;
- **sharp pattern features** (option *edge limit*, default 8° per superpixel): where the target angle changes faster
  than this, the measured error is mostly optical blur (the camera cannot resolve the feature), and correcting it
  would only distort the pattern around it. These superpixels (dilated by 2) are left out, and the correction there is
  filled in from the surroundings. For a +1 defect only two small spots at the core are left out; set it to 0 to use
  every superpixel.

### 3.4 One iteration

```
show bits on the SLM, wait 1.1 s (SLM response time)
measure: average n frames -> normalized (S1, S2) per superpixel -> ψ_measured
error     = wrap180(ψ_measured − ψ_target)                  (camera grid)
smoothed  = weighted Gaussian of the error, σ = 1 superpixel, weights = used superpixels
            (where no weights are near, a 6σ+4 smoothing fills in; else 0)
error_slm = smoothed error sampled at the camera position of every SLM pixel (bilinear, through the affine map)
step      = clip(−gain · error_slm / slope, ±40 bits)
bits      = clip(bits + step, min_bit, max_bit)
```

- **Slope.** Instead of per-pixel calibration curves, one global slope dψ/dbit is used (fitted to the unwrapped
  calibration curve at the SLM centre, within the bit limits; −0.509°/bit for the 14.12.2026 calibration; default
  −0.55 if no calibration is selected). The calibration file does not record where its ROI was on the camera, so
  its per-pixel curves cannot be placed reliably on the measured map. The ψ(bit) curve is a nearly linear sawtooth
  (local slope varies by ~±15%), and with gain 0.6 the loop converges anyway.
- **Bit limits.** Bits that would leave [min_bit, max_bit] are clipped (not wrapped to another period, which would
  create a new seam; see section 5). The log reports the fraction of clipped pixels.
- **Resolution.** The error is measured and smoothed at camera resolution and then interpolated to SLM pixels, so the
  correction is smooth on the scale of ~2 SLM pixels and above. It does not touch the pixel-scale structure of the
  minimized bits (e.g. the wrap seams).

### 3.5 Stopping and the result

The loop stops after *max iterations*, when **Stop** is pressed, or when the best RMS error has not improved by 2%
for 2 iterations. Every pattern that was shown is also measured (the last iteration only measures). The bits with
the **lowest measured RMS error** are shown again at the end and saved; this is usually the last or the second-to-last
iteration.

The RMS error is computed over the used superpixels (section 3.3), so it excludes the SLM border and the sharp features.

### 3.6 Simulation

`SimulatedSetup` replaces the SLM and camera: a ψ(bit) sawtooth with a deliberately non-linear slope, a spatially
varying offset (stripes, a gradient and random smooth variation, like the real SLM), optical blur and camera noise,
seen through the measured registration. It was used to test the loop before running it on the hardware
(`--simulate`). It is harsher than the real SLM: with it, the +1 defect needs >10 iterations (9.1° → 1.4°), while the
real setup needs 5.

![Simulation](img/simulation_defect_iter10.png)

---

## 4. Results

All measured on the real setup on 17.12.2026 (LED 1.5 A, ND filter in, exposure 500 ms, 2 frames, gain 0.6, σ = 1,
edge limit 8, bits 0–718, calibration 14.12.2026).

| Pattern | Start (minimizer) RMS | Best RMS | Iterations to best |
|---|---|---|---|
| `uniform_90` (command line) | 1.85° | 0.57° | 6 |
| `uniform_90` (GUI) | 1.81° | 0.59° | 4 |
| `1_defect_100um` (command line) | 2.01° | 0.59° | 5 |

- After ~5 iterations the error does not improve further; ~0.6° RMS is the noise floor of the measurement
  (2 frames at camera level 0.5). More frames would lower it a bit, at the cost of time.
- The minimizer output has a systematic offset (−1.3 to −1.5° mean error) and horizontal stripes plus a band along
  the right edge of the SLM. These are the SLM non-uniformity and the drift since the calibration (at bit 0 the camera
  measured −5.7° on 17.12., the calibration of 14.12. says −3°). Both are removed.

**`uniform_90`**, minimizer output (left) and after 6 iterations (right):

![uniform_90 iteration 0](img/uniform_90_iter00.png)
![uniform_90 iteration 6](img/uniform_90_iter06.png)

**`1_defect_100um`**, minimizer output and after 5 iterations:

![defect iteration 0](img/defect_iter00.png)
![defect iteration 5](img/defect_iter05.png)

*Panels: target ψ on the camera, measured ψ, error (±10° scale), the bits for the next iteration, the area used for the
error (white), and RMS / 95th percentile of |error| per iteration.*

---

## 5. Fringing: large bit jumps and elliptical polarization

**Question:** if neighbouring SLM pixels have very different bits, the fringing field between them gives light that
is not the linear polarization of either pixel (elliptical, or an angle sweeping through all values within a pixel).
Does this happen with our patterns?

**How it was measured** (`fringing_test.py`). The camera measures only linear Stokes parameters, so this shows up as a
drop of the **degree of linear polarization**, DoLP = √(S1² + S2²)/S0. It is ≈ 1.00 for a uniform SLM image.

### 5.1 Controlled test

Stripes alternating bit 100 and bit 444 were shown. These give the **same ψ** (−58°) but differ by 344 bits (one period).
Without fringing they would look exactly like a uniform image. For comparison, stripes of bit 100 and bit 284 (ψ 90° apart)
were also shown.

| Stripe width (SLM px) | 240 | 64 | 16 | 8 | 4 | 2 | 1 |
|---|---|---|---|---|---|---|---|
| Mean DoLP, same ψ (uniform: 1.00) | 1.000 | 0.995 | 0.975 | 0.946 | 0.868 | **0.410** | 0.913* |
| Camera level (uniform: 0.46) | 0.46 | 0.46 | 0.44 | 0.40 | 0.32 | 0.18 | 0.31 |

- **Every seam is a thin line of lower DoLP.** At camera resolution it dips to ~0.97–0.975, 2–3 superpixels wide; the
  real line is narrower and deeper. The losses scale with the number of seams: each one costs the equivalent of
  roughly 0.4 SLM pixel of fully depolarized light.
- **Below ~8 px, the seams take over.** At 2 px the DoLP is 0.41, and the intensity also drops to less than half
  (light is probably diffracted out of the imaging aperture).
- \*At 1 px the liquid crystal cannot follow at all and behaves like an intermediate bit: the DoLP is high again, but ψ
  is completely wrong (+38° instead of −60°).
- A sharp 90° angle step (orange) lowers the DoLP much more, but that is just the optical blur of a wanted sharp
  feature (two orthogonal polarizations mixed), not fringing.

![Fringing, summary](img/fringing_stripes_summary.png)
![Fringing, DoLP maps](img/fringing_stripes_maps.png)

### 5.2 Our patterns

Neighbour bit jumps in the optimized structures (`SLM_optimized_structures/`): for almost all pixels the jump to the
neighbours is 0. The large ones are the **wrap seams**, where the minimizer jumps by one period (~330 bits, same ψ):
~0.05% of the pixels in the defect and half patterns. The angle-scan patterns also have ~0.6% of pixels with
100–250 bit jumps at their square boundaries (wanted 90° steps).

| Pattern | DoLP elsewhere | DoLP at the >250 bit jumps (±2 superpixels) |
|---|---|---|
| `1_defect_100um` | 0.981 | 0.935 |
| `1_defect_100um_corrected` | 0.980 | 0.936 |
| `half_100um` | 0.978 | 0.942 |
| `half_100um_corrected` | 0.977 | 0.943 |

![DoLP of the corrected +1 defect](img/fringing_defect_dolp.png)

*The vertical line through the defect core is the wrap seam (cyan in the right panel). It is clearly visible in the
DoLP.*

![DoLP of angle_scan_1deg](img/fringing_angle_scan_dolp.png)

*The dark grid of `angle_scan_1deg` is the wanted 90° steps between the squares, i.e. optical blur, not fringing.*

### 5.3 Conclusions

- Fringing is real but, in our patterns, it is limited to the **wrap seams**: thin lines, ~1–3 SLM pixels wide, where the
  light is not the wanted linear polarization. On the sample these lines can show up as weaker or wrong alignment.
- The live correction **neither creates nor removes** the seams (the corrected patterns have exactly the same ones): the bits
  there are right, the problem is physical and below the camera resolution.
- **Defect patterns cannot avoid a seam**: ψ winds around the core, so somewhere the bits must jump by a period. But its
  position can be chosen: the minimizer's *Min/Max angle* (`phase_b`) decides where the wrap happens, e.g. 90–450 instead
  of 0–359 rotates the seam around the core. Put it where it matters least.
- Avoid **stripes or features narrower than ~8 SLM pixels** that need large bit differences.
- **Caveat:** the camera cannot tell real ellipticity from an angle sweeping through all values within a sub-camera-pixel
  seam; both lower the DoLP. A quarter-wave plate in front of the camera (measuring S3) would separate the two. For the
  sample it does not matter: in both cases the light along the seam is not the wanted linear polarization.

---

## 6. Files and data formats

### Code

| File | What |
|---|---|
| `live_correction.py` | everything: helpers, `Hardware` (show/measure on `SLMcalibration`), registration (`register`, `fit_registration`, `Registration`), `LiveCorrector`, `run_correction`, `SimulatedSetup`, plots, command line |
| `GUI_SLM_v2.py` | *Camera & correction* tab; the camera jobs (live view, snapshot, registration, correction) run in a `CameraWorker` in a `QThread` (like the minimizer's `Worker`), one at a time |
| `fringing_test.py` | the fringing test of section 5 |
| `docs/LIVE_CORRECTION.md` | this document |
| `docs/LIVE_CORRECTION_ALGORITHM.md` | the algorithm in depth |

The loop only talks to the hardware through two functions, `show(bits)` and `measure() → (stokes (H, W, 2), max intensity)`,
so the same code runs on the real setup and on the simulation.

### Data (in `<DATA_ROOT>/live_correction/`)

| File | Contents |
|---|---|
| `registration_<time>.npz`, `registration_latest.npz` | `L` (2×2), `t` (2), `cam_shape`, `residual` |
| `registration_<time>.png` | registration image (as above) |
| `<name>_<time>/iter_XX.png` | image of every iteration |
| `<name>_<time>/<name>_corrected.npz` | copy of the result |
| `fringing_<time>/` | results of `fringing_test.py` |

### Corrected structure (`SLM_optimized_structures/<name>_corrected.npz`)

Same format as the minimizer output (so **Show** works), plus:

| Key | |
|---|---|
| `psi_wanted` | the wanted pattern (unchanged) |
| `optimal_bits` | the corrected bits (int, 1200 × 1920) |
| `start_bits` | the bits it started from |
| `source` | path of the structure it started from |
| `rms_history` | RMS error per iteration (deg) |
| `registration_L`, `registration_t` | the registration used |

If `<name>_corrected.npz` exists, `_2`, `_3`, ... is appended. Correcting a `_corrected` file again does not add a second
`_corrected`.

---

## 7. Parameters

| GUI | Command line | Default | Meaning |
|---|---|---|---|
| Exposure | `--exposure` (µs) | 500 ms | camera exposure; camera level should be ~0.3–0.9 |
| Frames | `--n-average` | 2 | frames averaged per measurement (less noise, slower) |
| Gain | `--gain` | 0.6 | fraction of the error corrected per iteration; lower = slower but more robust |
| Max iterations | `--iterations` | 10 | it usually stops earlier (no improvement) |
| Smoothing σ | `--sigma` | 1.0 | smoothing of the error map, in camera superpixels |
| Edge limit | `--edge-threshold` | 8 | deg per superpixel; sharper target features are not used for the error; 0 = off |
| Min/Max bit (Minimize section) | `--min-bit`, `--max-bit` | 0, 718 | limits for the bits (clipped) |
| Calibration file (Minimize section) | `--calibration` | 14.12.2026 | only for the ψ-vs-bit slope |
| — | `--registration` | latest | registration file |

Fixed in the code: SLM settle time 1.1 s, max step 40 bits per iteration, SLM border 3 superpixels, stop when the best
RMS improved less than 2% for 2 iterations. The defaults of the GUI are in `CORRECTION_DEFAULTS` at the top of
`GUI_SLM_v2.py`.

---

## 8. Limitations and known issues

- **Resolution.** 1 camera superpixel ≈ 1.8 SLM pixels, plus the optical blur. Errors on smaller scales (the wrap seams,
  sharp pattern edges, defect cores) are not corrected.
- **The camera only sees linear polarization.** Ellipticity is only visible as a lower DoLP (section 5); the correction uses ψ only.
- **One global slope.** Good enough for this SLM (nearly linear sawtooth). If a future SLM/wavelength has a strongly
  non-linear ψ(bit), lower the gain.
- **The calibration file does not store its ROI.** That is why the per-pixel calibration curves are not used in the loop.
  It would be worth saving `Imin, Imax, Jmin, Jmax` in the `_info.npz` of future calibrations.
- **Registration needs the light on** and the SLM in focus on the camera; it warns if not all 35 squares are found or the fit
  residual is above 2 superpixels. Re-register after touching the optics.
- **slmpy exit hang.** slmpy runs wxPython in a thread, and a script that closes the SLM window sometimes never exits. The
  command line scripts therefore end with `os._exit(0)` (after flushing the output). The GUI is not affected.
- `fringing_test.py` was run on the hardware as two scratch scripts with the same code; the repository version was put together
  from them afterwards and was not re-run as a single script.

---

## 9. Other changes on this branch

- **GUI layout:** the GUI is split into the tabs *Pattern*, *Camera & correction* and *Illumination* (section 1); every tab has
  a scrollable control column and its own plot. **Show** is disabled while a snapshot, registration or correction is running
  (they would fight over the SLM), but not during the live view. Closing the GUI stops the camera jobs and releases the camera.
- **Live camera view** in the GUI (section 1): wanted pattern | live AoLP | difference.
- **Calibration ROI selection with a live camera image** (`calibration_run.py` → `Calibration.get_region(live=True)` →
  `RectangleFinder_v2.ImageSelectorApp(frame_source=...)`): the selection window now shows the camera continuously instead of
  one snapshot. Frames are taken in a background thread and the newest is shown every 100 ms. The rectangles are kept in image
  coordinates, so they **stay in the same place from frame to frame** (also when zooming or panning). **Freeze** stops the updates
  and the camera (the button then says **Live**). Closing the window waits until the camera is free, so the scan can start right
  away. `get_region(live=False)` gives the old single-snapshot behaviour. Also fixed: when the image was dragged out of the window
  and snapped back, the stored offset was not reset, so new rectangles were saved at wrong coordinates.

  ![ROI picker, live](img/roi_picker_live.png)

  *The SLM switched from a uniform image to a half pattern after the rectangle was drawn; the live image followed and the
  rectangle stayed. Then frozen.*
- **Minimize section:** selecting a pattern `.npy` fills in the *optimized pattern name* with the pattern's file name
  (without `.npy`). It can still be edited before pressing **Minimize**.
- **README:** the hardware table, workflow (new step 5), data folders and code overview mention the live correction.
