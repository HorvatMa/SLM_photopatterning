# The live correction algorithm in depth

How `live_correction.py` closes the loop between the SLM and the polarization camera: what is measured, what is
minimized, how one iteration is computed, why it converges, where it stops converging, and what the reported numbers
mean. Written from the code as of 18.12.2026 (commit `fdee253`); the code was not changed for it.

For using it (GUI, command line, safety, results on the setup, fringing) see **[LIVE_CORRECTION.md](LIVE_CORRECTION.md)**.
For the open-loop minimizer that produces the starting bits see **[MINIMIZATION.md](MINIMIZATION.md)**.

---

## Contents

1. [What is minimized, and how](#1-what-is-minimized-and-how)
2. [The three grids and the maps between them](#2-the-three-grids-and-the-maps-between-them)
3. [Measurement: camera frame → angle per superpixel](#3-measurement-camera-frame--angle-per-superpixel)
4. [Registration: SLM pixel → camera superpixel](#4-registration-slm-pixel--camera-superpixel)
5. [Target and weights on the camera grid](#5-target-and-weights-on-the-camera-grid)
6. [One iteration](#6-one-iteration)
7. [Why it converges: linear analysis](#7-why-it-converges-linear-analysis)
8. [The noise floor: reported RMS vs. true error](#8-the-noise-floor-reported-rms-vs-true-error)
9. [Stopping and the result](#9-stopping-and-the-result)
10. [The slope](#10-the-slope)
11. [GUI and command line: what differs](#11-gui-and-command-line-what-differs)
12. [Quirks, limitations and possible improvements](#12-quirks-limitations-and-possible-improvements)

---

## 1. What is minimized, and how

**Objective.** The RMS of the polarization-angle error over the *used* camera superpixels U (section 5):

```
E(b) = sqrt( mean_{q ∈ U}  wrap180( ψ_meas(q; b) − ψ_target(q) )² )
```

where `b` is the 1200 × 1920 bit map on the SLM, `ψ_meas(q; b)` the angle the camera measures at superpixel q when `b`
is shown, `ψ_target(q)` the wanted pattern seen through the registration, and `wrap180(x) = (x + 90) mod 180 − 90`
(polarization angles are defined modulo 180°).

**Method.** A damped fixed-point (Newton-like) iteration in bit space, with a **constant, scalar** estimate of the
Jacobian: every SLM pixel is assumed to respond to a bit change with the same slope `s = dψ/dbit` (≈ −0.51°/bit, section
10). Each iteration measures the error map, smooths it, maps it onto the SLM pixels, and moves every bit by

```
Δb = clip( −g · ẽ / s , ±40 bits )
```

where ẽ is the smoothed error at that pixel and g the gain (0.6). There is no line search, no per-pixel Jacobian and no
model of the optics: the camera measurement itself replaces the model. The measured function `ψ_meas(b)` is never
differentiated; only the sign and size of the slope matter (section 7).

**Starting point.** The minimizer's bits (`optimal_bits` of the selected `.npz`). The correction keeps the minimizer's
pixel-scale structure (period choice, wrap seams) and adds a *smooth* bit field to it (section 6.4).

---

## 2. The three grids and the maps between them

| Grid | Size | Index | Used for |
|---|---|---|---|
| SLM pixels | 1200 × 1920 | (r, c) | bits, wanted pattern |
| camera superpixels | 1024 × 1224 (half of 2048 × 2448) | (y, x) | measurement, target, error, masks, smoothing |
| registration | affine map, 6 numbers | `L` (2×2), `t` (2) | between the two |

```
(y, x) = L · (r, c) + t                       Registration.slm_to_cam
(r, c) = L⁻¹ · ((y, x) − t)                   Registration.cam_to_slm
```

Measured on 17.12.2026: `L` ≈ 0.558 × (rotation by 1.30°), not mirrored, `t` = (181.7, 84.4). One superpixel ≈ 1.8 SLM
pixels, so the SLM occupies roughly 670 × 1070 superpixels.

Two precomputed coordinate maps are used every iteration:

- `slm_coords_of_camera()`: the SLM (r, c) of every superpixel, `(1024, 1224, 2)`; used to put the target on the camera.
- `camera_coords_of_slm()`: the camera (y, x) of every SLM pixel, `(1200, 1920, 2)`; used to bring the error back to the SLM.

All resampling between the grids is **bilinear** (`scipy.ndimage.map_coordinates(order=1)`), and angles are resampled
only through `cos 2ψ, sin 2ψ` or as small (unwrapped) errors, never as raw angles across the ±90° wrap.

---

## 3. Measurement: camera frame → angle per superpixel

`Hardware.show(bits)`: `np.rint(bits)` → `convert_to_RGB` → `slm.updateArray`, then **1.1 s** wait (SLM response).

`Hardware.measure()`:

1. `n_average` raw Mono16 frames (default 2) are taken and **averaged as raw frames** (before any Stokes calculation).
2. `stokes_from_mono`: the frame is split into the four polarizer channels per 2 × 2 superpixel
   (`polar_image` → `i90, i45, i135, i0`, scaled by 1/65535), and

   ```
   S0 = i0 + i90        s1 = (i90 − i0)/S0        s2 = (i135 − i45)/S0
   ```

   (the sign convention of `Calibration.SLM_scan`; S0 = 0 → NaN). The maximum of the four channels per superpixel is
   returned as well (for the camera level).
3. `ψ = ½ · atan2(s2, s1)` in degrees (`psi_from_stokes`). The magnitude of (s1, s2), the degree of linear polarization,
   is not used by the loop (it is used in the fringing analysis, `LIVE_CORRECTION.md` section 5).

**Camera level** = 99.9th percentile of the max channel inside the SLM area (1 = saturated). The loop warns above 0.95
and below 0.1 but does not stop.

**Time per iteration** ≈ 1.1 s settle + 2 × 0.5 s exposure + read-out and computation ≈ 2.5–3 s.

---

## 4. Registration: SLM pixel → camera superpixel

`register()` shows six binary patterns made of two bits, A = 0 and B = 160 (ψ_cam ≈ −6° and −86°, nearly orthogonal
polarizations), and measures (s1, s2) for each:

| Pattern | True (= bit B) where |
|---|---|
| `all_A`, `all_B` | nowhere / everywhere |
| `left_half` | c < 960 |
| `top_half` | r < 600 |
| `topleft_corner` | r < 300 and c < 480 |
| `grid` | 35 squares of 60 × 60 px, 5 rows × 7 columns, centres from 150 to H−150 / W−150 |

### 4.1 Classification (`classify_registration`)

With `d = s_B − s_A` (per superpixel, measured from `all_B` and `all_A`), every image `s` gets a score

```
score = (s − s_A) · d / |d|²          0 = looks like A, 1 = looks like B
```

the projection of the measured Stokes vector onto the line from A to B. This uses both Stokes components and is
insensitive to the absolute angles, the non-uniformity of the SLM and the intensity.

The SLM area: superpixels where `|d|²` is larger than half the median of its top 10 % (where switching A ↔ B actually
changes the polarization), reduced to the **largest connected region**.

### 4.2 Rough map and flips (`fit_registration`)

- Centre of the SLM area `(cy, cx)` = mean position of the valid superpixels.
- Centre of the "B" part of `left_half` and of `top_half`. If the B half of `top_half` lies above the centre, the
  vertical scale is positive (not flipped), otherwise negative; likewise for `left_half` horizontally.
- Rough scales: extent of the SLM area / 1200 and / 1920, with those signs.
- If the `top_half` split is more horizontal than vertical, the SLM would be rotated by ~90°: refused (not supported).

### 4.3 Affine fit

The grid image is thresholded (score > 0.5) inside the SLM area and labelled into blobs; blobs smaller than 0.3 × the
median blob size are dropped. Each of the 35 squares' expected position (from the rough map) is matched to the **nearest
blob centroid**, and the six parameters are fitted by linear least squares:

```
[y x] = [r c 1] · A,     A (3×2) = lstsq;    L = A[:2]ᵀ,  t = A[2]
residual = RMS distance between fitted and measured centres (superpixels)
```

Reported: mirrored if `det L < 0`, rotation `atan2(L[1,0], L[0,0])`, scale `sqrt|det L|`. A warning is given if fewer
than 35 blobs were found or the residual is > 2 superpixels (17.12.2026: 35/35, 0.47). The two patterns `topleft_corner`
and the `all_A`/`all_B` ψ maps are only used for the check image.

Note: the matching does not enforce one-to-one; if a square is missing, two squares can be matched to the same blob, and
the fit is then distorted. That case is always accompanied by the "not all squares found" warning.

---

## 5. Target and weights on the camera grid

Done once, when the `LiveCorrector` is created.

### 5.1 Target (`target_on_camera`)

1. Wanted pattern (0–360°, SLM grid) → camera convention, exactly as the minimizer:
   `ψ_cam = −transform_to_90_m90_range(ψ_wanted)` (see `MINIMIZATION.md`, step 3).
2. `cos 2ψ_cam` and `sin 2ψ_cam` are sampled **bilinearly** at the SLM coordinates of every superpixel centre and
   converted back: `ψ_target = ½ atan2(sin, cos)`. This handles the 180° wrap; it is a point sample at the superpixel
   centre with bilinear interpolation, not a model of the optical blur.
3. `inside`: superpixels whose SLM coordinates fall on the SLM.

### 5.2 Weights (which superpixels define the error)

```
weight = inside, eroded by `border` = 3 superpixels
         minus the edge mask (if edge limit > 0)
         and only where the measurement is finite
```

**Edge mask.** Forward differences of `ψ_target` along both axes, each wrapped to [−90°, 90°), give the target gradient
|∇ψ_target| in degrees per superpixel. Where it exceeds the edge limit (default 8°/superpixel), dilated by 2 superpixels,
the superpixels are excluded. Reason: there the camera and the optics cannot resolve the pattern, so the measured
ψ differs from the point-sampled target because of blur, not because of wrong bits; "correcting" it would distort the
surroundings. For a +1 defect (ψ = azimuth φ, so |∇ψ| = 1/ρ rad per superpixel at distance ρ in superpixels) the gradient exceeds
8° ≈ 0.14 rad per superpixel only within ρ ≲ 7 superpixels (≈ 13 SLM pixels) of the core, so only a small region around the
core is excluded (`LIVE_CORRECTION.md`, section 3.3). The 0/360° seam of the defect is **not** an edge for the target (360° ≡ 0°), only for the bits.

---

## 6. One iteration

`LiveCorrector.update(stokes)`, called by `run_correction` after `show(bits)` and `measure()`.

### 6.1 Error and statistics

```
ψ_meas = ½ atan2(s2, s1)
err    = wrap180(ψ_meas − ψ_target)                       (camera grid)
w      = weight · isfinite(err);   U = {w > 0}
rms    = sqrt(mean_U err²),  mean = mean_U err,  p95 = 95th percentile of |err| over U
clipped = fraction of SLM pixels with bits at min_bit or max_bit (before this step)
```

If `rms` is the lowest so far, the **bits that were just measured** are stored as `best_bits` (before they are changed).

### 6.2 Smoothing and filling (normalized convolution)

```
smooth(σ) = G_σ * (w · err)  /  G_σ * w          (G_σ = Gaussian, in superpixels)
sm   = smooth(σ)           where G_σ * w  > 0.05
     = smooth(6σ + 4)      else, where G_{6σ+4} * w > 0.001
     = 0                   else
```

- Normalized convolution averages only the used superpixels, so the excluded border and edges do not pull the average
  towards 0, and the result near them is an extrapolation from the used neighbours.
- With σ = 1 the wide fill uses σ = 10 superpixels: it fills the edge-mask holes and the 3-superpixel border, and the
  SLM edge pixels that map onto it.
- The Gaussian with σ = 1 reduces uncorrelated per-superpixel noise by a factor 1/(2√π σ) ≈ 0.28 (2D).

### 6.3 Back to the SLM and the step

```
ẽ(r, c)  = sm sampled bilinearly at the camera position of SLM pixel (r, c)
Δb       = clip( −g · ẽ / s,  −40, +40 )
b        ← clip( b + Δb, min_bit, max_bit )
```

Sign check: s < 0 (ψ falls with the bit). A positive error (measured angle too large) gives Δb > 0, a higher bit, a
smaller angle. Correct.

`b` is kept as a **float**; only `show()` rounds it. So sub-bit corrections accumulate over iterations instead of being
lost to rounding, and the corrected bits can be odd even though the minimizer only produced the scanned (even) bits.

### 6.4 What the step does to the pattern

Within one smoothing neighbourhood (~2 superpixels ≈ 4 SLM pixels and up) every SLM pixel gets nearly the same Δb.
Because ψ(bit) is periodic with one constant slope sign, the same Δb shifts the angle by the same amount whatever period
the pixel is in. Pixels on both sides of a wrap seam (bits ≈ 0 and ≈ 700) are therefore corrected consistently, and the
seam stays where the minimizer put it. The step is a smooth field added to the minimizer's bits; it cannot change pixel-
scale features.

---

## 7. Why it converges: linear analysis

Write the true local response of pixel p as `ψ(b + Δb) ≈ ψ(b) + s_p Δb` and let `r_p = s_p / s` be the ratio of the true
local slope to the slope used by the loop. For an error component that is smooth on the smoothing scale (so that the
smoothing and the mapping leave it unchanged), one iteration gives

```
e_new = e − g · r · e = (1 − g r) · e
```

### 7.1 Rate and stability

- **Per-iteration factor** `|1 − g r|`. With g = 0.6 and the real SLM's local slope varying by about ±15 % along the
  sawtooth (`LIVE_CORRECTION.md`, section 3.4), r ∈ [0.85, 1.15] → factor 0.31–0.49, i.e. the error falls 2–3× per
  iteration until it reaches the noise floor. Because the reported RMS is `sqrt(e² + σ_n²)` (section 8), it approaches the
  floor slowly even when e falls fast: on the setup (start 1.85°, floor ≈ 0.57°) a factor 0.4 per iteration gives reported
  values ≈ 1.85, 0.91, 0.64, 0.58°, … , consistent with the best RMS after 4–6 iterations that was observed.
- **Stability** needs `0 < g r < 2` everywhere: `g < 2 / r_max`. For r_max = 1.15 that is g < 1.74; the GUI allows at most
  1.0. Fastest (one-step) convergence would be g = 1/r, ≈ 1, but at 0.6 a slope error of up to ±60 % is still tolerated.
- **Wrong slope sign** (r < 0) makes the error grow; that is why the slope is fitted from the calibration (section 10)
  and is negative.
- **Large errors.** The linearization holds only within the linear part of the sawtooth; the ±40-bit step limit (≈ ±20°)
  keeps one step there. The error wrap at ±90° is harmless: an error of +100° is read as −80° and the loop then converges to
  ψ_target − 180°, which is the same polarization.

The `SimulatedSetup` is deliberately harsher than this: its ψ(bit) = ψ₀ + s·b·(1 + 0.12 sin(2πb/330)) has a local slope
ratio r = 1 + 0.12 sin(·) + 0.12·(2πb/330)·cos(·), which ranges from −0.16 to **2.53**, with r > 2 for bits 623–711. In
the simulation below, a +1 defect with **gain 1.0 stalls at ~9° RMS**, and the residual error sits entirely in bits 550–719
(19° RMS there, 0.3–1.8° elsewhere): there g·r > 2, the step overshoots and oscillates. With gain 0.6 (g·r ≤ 1.5) it
converges. The real SLM's ±15 % is far from this.

### 7.2 Spatial frequencies

An error component with spatial wavenumber k (on the camera grid) is corrected with the factor

```
1 − g · r · G(k) · B(k),     G(k) = exp(−k² σ² / 2)  (smoothing),   B(k) = optical/camera transfer
```

(the bilinear mappings add a little more low-pass). With σ = 1 superpixel, G = 0.5 at k ≈ 1.18 rad/superpixel, i.e. a
wavelength of ≈ 5.3 superpixels ≈ 10 SLM pixels; at a wavelength of 3 superpixels G ≈ 0.11. So:

- errors on scales above ~10 SLM pixels (drift, offsets, the SLM stripes, a wrong calibration ROI) are corrected at the
  full rate;
- errors at a few SLM pixels (wrap seams, sharp features, pixel crosstalk) are corrected little or not at all, and those
  that the optics blur away (B ≈ 0) are invisible to the loop anyway. A larger σ makes the loop more robust to noise
  but corrects only larger scales.

### 7.3 Bit quantization

The SLM gets integer bits: 1 bit ≈ 0.51°, so the rounding error per SLM pixel is up to ±0.25° (RMS 0.15° for a uniform
spread). The camera superpixel (≈ 3 SLM pixels) and the optics average over several pixels with different rounding, so
the measured angle can be corrected more finely than one bit, but individual SLM pixels cannot.

---

## 8. The noise floor: reported RMS vs. true error

The `rms` that the loop reports (and uses for stopping and for choosing the best bits) is computed from the **raw,
unsmoothed** error per superpixel. It therefore contains the measurement noise of every superpixel:

```
rms_reported² ≈ e_true² + σ_n²          (σ_n = noise of ψ_meas per superpixel)
```

When the true error becomes smaller than σ_n, the reported RMS stops at ≈ σ_n, while the true error can keep falling.
The step, on the other hand, uses the **smoothed** error, so the noise injected into the bits is much smaller. With
e_{k+1} = (1 − g) e_k − g n_k, the stationary true error from noise alone is

```
e_true,∞ ≈ sqrt( g / (2 − g) ) · 0.28 σ_n   ≈ 0.18 σ_n    (g = 0.6, σ = 1)
```

**Simulation check** (`SimulatedSetup` with the measured registration, Stokes noise 0.01 → σ_n = 0.29°; the true error
evaluated with the noise switched off):

![Convergence in the simulation](img/live_correction_convergence.png)

*Reported RMS (solid) and true RMS (dashed) per iteration, for gains 0.3, 0.6 and 1.0. Uniform 90°: the reported RMS
saturates at the noise floor (0.29°), the true error goes on to 0.04–0.05° (predicted 0.18 × 0.29 = 0.052°). +1 defect:
gain 0.6 converges, gain 1.0 stalls (section 7.1).*

**Consequence for the setup.** The ~0.6° RMS reached on 17.12.2026 is most likely the measurement noise (2 frames at
camera level ~0.5), as `LIVE_CORRECTION.md` already says; the true remaining error is then smaller. By the model above
it would be ~0.1° for σ_n ≈ 0.6°, but that assumes uncorrelated noise and errors on scales the loop can correct; it was not
measured. More frames per measurement lower σ_n (∝ 1/√n for shot/read noise).

---

## 9. Stopping and the result

`run_correction(corrector, show, measure, iterations=10, min_improvement=0.02, patience=2)`:

```
for it = 0 … iterations:
    show(bits); measure()
    if it == iterations or Stop pressed:
        only evaluate this measurement (rms, best bits), no step; break
    update()                                   (section 6; records rms of the bits just shown)
    if best_rms improved by ≥ 2 % relative: counter = 0
    else: counter += 1; if counter ≥ 2: iterations = it + 1   (one more show + measure, then stop)
show(best_bits); return rint(best_bits)
```

- Every shown bit map is measured; the last one is only measured, so no unmeasured step is ever returned.
- The result is the bit map with the **lowest reported RMS**, shown again at the end and saved.
- The stop rule looks at the reported RMS, which saturates at the noise floor (section 8). In practice this does not stop
  the loop too early: `sqrt(e² + σ_n²)` keeps falling by ≥ 2 % per iteration until e is well below σ_n. Simulation with
  `run_correction` itself (g = 0.6, max 20 iterations): uniform 90° stopped after 11 iterations with reported 0.29° and true
  0.04°; the +1 defect ran 18 iterations, reported 0.34°, true 0.19°. With the default maximum of 10 iterations the
  defect stops at the limit (true ≈ 0.4° in the simulation), so for patterns with large initial errors a higher maximum
  can help. Near the floor, which of the last iterations is "best" is decided by noise; their true errors are close.
- At most `iterations + 1` measurements, ~3 s each.

---

## 10. The slope

`slope_from_calibration(calib_info, (min_bit, max_bit))`:

1. Reads the calibration memmap at a 40 × 40 block in the **centre of the calibration ROI**, averages (s1, s2) over the
   block for every scanned bit.
2. `2ψ = unwrap(atan2(s2, s1))`, so the sawtooth becomes a monotonic line.
3. Linear fit of ψ vs. bit over the scanned bits within [min_bit, max_bit] → slope (−0.509°/bit for the 14.12.2026
   calibration, bits 0–718).

Without a readable calibration file: `DEFAULT_SLOPE = −0.55°/bit`. One global slope is used because the calibration file
does not store where its ROI was on the camera, so its per-pixel curves cannot be placed on the registered map. By
section 7.1 the loop needs only the sign and the rough size: any slope within a factor ~2 of the truth converges with g = 0.6.

---

## 11. GUI and command line: what differs

Both call the same `LiveCorrector` and `run_correction`.

| | GUI (*Camera & correction* tab) | `python live_correction.py correct` |
|---|---|---|
| Starting pattern | selected in the *SLM pattern* list | argument (`.npz` path or name in `SLM_optimized_structures/`) |
| Bit limits | Min/Max bit of the *Minimize pattern* section | `--min-bit`, `--max-bit` (0, 718) |
| Slope | from the calibration file selected in *Minimize pattern*; default slope if none | `--calibration` (default `14.12.2026_info.npz`) |
| Gain range | 0.05–1.0 | any |
| Registration | `registration_latest.npz` loaded at start-up or the last **Register**; *Correct* is disabled without one | `--registration` or `registration_latest.npz` |
| Result | `SLM_optimized_structures/<name>_corrected[_k].npz` + copy in the run folder | only in `live_correction/<name>_<time>/` |
| Stop | **Stop** button (after the current iteration) | Ctrl-C (no clean stop) |

---

## 12. Quirks, limitations and possible improvements

None of these was changed.

1. **The reported RMS includes the measurement noise** (section 8), so it overstates the true error near convergence and
   cannot show how far below the noise the true error is. Possible improvement: measure σ_n from the difference of two frames of the
   same pattern and report `sqrt(rms² − σ_n²)`, or stop on the smoothed error.
2. **The local model is per pixel and scalar.** It ignores crosstalk between SLM pixels (fringing) and the slope variation
   along the sawtooth. Both are fine on the current SLM (section 7); a strongly non-linear ψ(bit) would need a lower gain
   or per-pixel slopes.
3. **Clipping at the bit limits.** Pixels at `min_bit` that need a lower bit (or at `max_bit` needing a higher one) cannot be
   corrected; their error stays and is smoothed into the neighbours' correction. This includes the wedge of wanted angles
   below ψ(min_bit) that the minimizer already clips (`MINIMIZATION.md`, section 4.3). The `clipped` statistic counts all
   pixels exactly at a limit, including those the minimizer placed there correctly, so it overstates the problem.
4. **Edge mask is target-based only.** Sharp features in the *bits* (wrap seams) are not masked; their blur-induced error is
   small in angle (the measured DoLP drops there instead, `LIVE_CORRECTION.md` section 5) and is smoothed.
5. **Registration matching is not one-to-one** (section 4.3); trust it only with 35/35 squares and a small residual.
6. **Target sampling** is a bilinear point sample at superpixel centres, not an area average over the ~1.8 × 1.8 SLM pixels
   of a superpixel nor a model of the optical blur; for smooth patterns this makes no difference, at sharp features it is
   handled by the edge mask.
7. **Drift during the run.** The loop assumes the setup is static over the ~30 s of a run; drift on that time scale is
   corrected only in later iterations (and partly mistaken for noise).
8. **Ctrl-C on the command line** leaves the last shown (not the best) bits on the SLM and saves nothing.
