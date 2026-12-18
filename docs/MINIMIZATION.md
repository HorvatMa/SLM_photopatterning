# How the pattern minimizer works (`get_best_psi`)

Code: `minimize_pattern.py` (CPU) and `minimize_cuda.py` (GPU, cupy). Both define `get_best_psi` with the same
mathematics; the GUI (`GUI_SLM_v2.py`, *Pattern* tab → *Minimize pattern* → **Minimize**) picks one of them at start-up.
This document describes what the code actually does, line by line where it matters, including its quirks. It was written
from the code as of 18.12.2026 (commit `1e40f44`); nothing in the minimizer was changed for it.

This is the **open-loop** minimizer (calibration only). The closed-loop correction against the camera is described in
**[LIVE_CORRECTION_ALGORITHM.md](LIVE_CORRECTION_ALGORITHM.md)**.

**In one sentence:** for every camera pixel of the calibration ROI, independently, the minimizer tries **every scanned
bit** inside the bit window and keeps the one with the smallest cost, where the cost is the distance between the measured
and the wanted polarization direction plus a λ-weighted term that says *which period of the SLM's ψ(bit) curve* to use.

There is no iterative optimizer, no gradient, and no coupling between neighbouring pixels. "Minimization" means an
exhaustive `argmin` over a lookup table (the calibration scan).

---

## Contents

1. [Inputs](#1-inputs)
2. [The algorithm step by step](#2-the-algorithm-step-by-step)
3. [The cost function](#3-the-cost-function)
4. [What λ and the angle bounds really do](#4-what-λ-and-the-angle-bounds-really-do)
5. [Resolution and geometry](#5-resolution-and-geometry)
6. [CPU and GPU implementations](#6-cpu-and-gpu-implementations)
7. [Status of the CUDA (GPU) minimizer](#7-status-of-the-cuda-gpu-minimizer)
8. [Quirks and known issues](#8-quirks-and-known-issues)
9. [Choosing the parameters](#9-choosing-the-parameters)

---

## 1. Inputs

```python
get_best_psi(psiwanted, calib_info_loc, lamb=1., bit_b=[80, 1010], phase_b=[90, 450],
             with_psi=False, progress_callback=None)                 # minimize_pattern.py
get_best_psi(..., cuda_on=True)                                      # minimize_cuda.py, extra argument
```

| Argument | Meaning | GUI field (default) |
|---|---|---|
| `psiwanted` | wanted polarization angle per SLM pixel, `(1200, 1920)`, **degrees, 0–360** (the `.npy` pattern) | *pattern* |
| `calib_info_loc` | the calibration `<name>_info.npz` (it points to the big `<name>.dat`) | *calibration* |
| `lamb` (λ) | weight of the "phase" (period-selection) term, see section 4 | λ (1.0) |
| `bit_b = [bit_lo, bit_hi]` | only scanned bits with `bit_lo ≤ bit ≤ bit_hi` are candidates | Min/Max bit (0, 718) |
| `phase_b = [φ_lo, φ_hi]` | the angle (degrees) assigned to `bit_lo` and `bit_hi` for the phase term | Min/Max angle (0, 359) |
| `with_psi` | alternative cost on angles instead of Stokes vectors (section 3.4); CPU only | always `False` |
| `progress_callback` | called once per chunk (progress bar) | |
| `cuda_on` | GPU version only: use the GPU if one is available | `True` when a GPU was found |

The function defaults (`bit_b=[80, 1010]`, `phase_b=[90, 450]`) are **not** what the GUI uses; the GUI always passes
its own fields (`DEFAULT_VALUES` at the top of `GUI_SLM_v2.py`: bits 0–718, angles 0–359, λ = 1).

**Calibration data** (made by `calibration_run.py` → `SLMcalibration.SLM_scan`):

- `bits`: the scanned bit values, normally `0, 2, 4, …, 1022` (512 values).
- `<name>.dat`: `np.memmap` of shape `(N_bits, N_roi, M_roi, 3)`, `float32`. For every scanned bit and every camera
  superpixel of the ROI it holds the normalized Stokes parameters
  `s1 = S1/S0`, `s2 = S2/S0`, `s3 = S3/S0`, with `S1 = i90 − i0`, `S2 = i135 − i45` (the sign convention of the scan, see
  the README) and `S3 = sqrt(max(S0² − S1² − S2², 0))`. The polarization camera does not measure circular polarization, so
  **S3 is not measured**: it is whatever is needed to make the light fully polarized. This matters in section 2, step 7.

The output is a `(1200, 1920)` array of bits (`float` dtype holding integer values) that the GUI saves as
`optimal_bits` in `SLM_optimized_structures/<name>.npz`.

---

## 2. The algorithm step by step

Notation: `k` indexes the candidate bits inside the window (`k = 0 … K−1`), `(i, j)` a pixel of the ROI grid.

**Step 1: open the calibration.** The `_info.npz` gives `bits`, `bar_shape = (N_bits, N_roi, M_roi, 3)`, the dtype and
the path of the `.dat` (`paths.find_calibration_dat` also finds it if the files were moved). The `.dat` is opened as a
read-only memmap, so only the chunks that are used are read from disk.

**Step 2: resample the pattern to the ROI grid.**

```python
psismaller360 = resize(psiwanted, (N_roi, M_roi), preserve_range=True, order=0)
```

The `1200 × 1920` pattern is squeezed into the `N_roi × M_roi` camera ROI (nearest neighbour, `order=0`). From here on
everything happens on the **camera grid**, and the result is blown up again in the last step. Two consequences:
the minimizer can never be sharper than the ROI grid (section 5), and the ROI rectangle is assumed to *be* the SLM
(section 5). Note that scikit-image still applies its Gaussian **anti-aliasing** here (see section 8).

**Step 3: convert to the angle the camera sees.**

```python
psismaller = -transform_to_90_m90_range(psismaller360)
```

`transform_to_90_m90_range` folds 0–360° into [−90°, 90°] (polarization angle is defined modulo 180°):

| wanted ψ | folded | camera target ψ_cam = −folded |
|---|---|---|
| 0 … 90° | ψ | −ψ |
| 90 … 270° | ψ − 180° | 180° − ψ |
| 270 … 360° | ψ − 360° | 360° − ψ |
| (negative down to −90°) | unchanged | −ψ |
| anything below −90° or above 360° | **0** (not folded) | 0 |

The minus sign makes the wanted pattern match the camera's angle convention. The live correction uses exactly the same
conversion (`docs/LIVE_CORRECTION.md`, section 3.1), and its registration showed that the SLM is not mirrored on the
camera (same document, section 3.2), so the sign is a convention of the Stokes definitions, not a geometric flip.

**Step 4: target Stokes vector.** `calculate_wanted_stokes` (numba) gives, per ROI pixel,

```
t = (t1, t2) = (cos 2ψ_cam, sin 2ψ_cam)
```

i.e. fully linearly polarized light at the target angle, on the unit circle of the (s1, s2) plane.

**Step 5: the bit window.** `bits_short` = the scanned bits in `[bit_lo, bit_hi]` (a contiguous slice
`ind_first:ind_last` of `bits`). With the GUI defaults and a step-2 scan these are `0, 2, …, 718`, K = 360 candidates.
Only scanned values can come out, so a step-2 calibration gives only **even** bits.

**Step 6: the phase ramp.**

```python
full_phase = np.linspace(phase_lo, phase_hi, num=K) % 360
```

Every candidate bit gets an angle φ_k, linear in its **index** (= linear in the bit value for an evenly spaced scan):
with the defaults φ goes from 0° at bit 0 to 359° at bit 718, i.e. 0.5° per bit. This ramp is a *model* of the wanted
angle (0–360°) that each bit produces; it is only used in the λ term (section 4).

**Step 7: per chunk, normalize the measured Stokes vectors.** The ROI is processed in rectangular chunks (10 × 10 chunks
on the CPU, 5 × 5 on the GPU; section 6). For a chunk, the calibration slice `(K, rows, cols, 3)` is read and

```python
chi     = 0.5*arcsin(s3)
cos_chi = cos(2*chi)        # = sqrt(1 - s3²)
s1 /= cos_chi;  s2 /= cos_chi
```

On a sphere of fully polarized light, `(s1, s2, s3) = (cos 2χ cos 2ψ, cos 2χ sin 2ψ, sin 2χ)`, so dividing by cos 2χ
leaves `(cos 2ψ, sin 2ψ)`. Because S3 was **constructed** as `sqrt(S0² − S1² − S2²)` (step "Calibration data" above),
`sqrt(1 − s3²) = sqrt(s1² + s2²)` exactly, and this step is simply

```
u_k = (s1, s2) / |(s1, s2)|  =  (cos 2ψ_k, sin 2ψ_k)
```

i.e. the measured (s1, s2) is **projected onto the unit circle**. The measured degree of linear polarization is thrown
away; only the measured angle ψ_k(i, j) of every bit at every pixel is used. (Exception: where noise gives
s1² + s2² > 1, S3 was clipped to 0, cos 2χ = 1 and the vector is left slightly longer than 1.) The variable `Ip`
computed next to it is not used.

**Step 8: cost and argmin.** For every candidate k and pixel (i, j) of the chunk

```
cost_k(i,j) = sqrt( |u_k(i,j) − t(i,j)|²  +  λ · (ψ360(i,j) − φ_k)² / D_chunk )
k*(i,j)     = argmin_k cost_k(i,j)
bit(i,j)    = bits_short[k*(i,j)]
```

with `D_chunk = max over the chunk and all k of (ψ360 − φ_k)²` (section 3.2). The square root does not change the
argmin; it is cosmetic.

**Step 9: back to the SLM grid.** `resize(optimal_bits, (1200, 1920), preserve_range=True, order=0)`: every ROI pixel
becomes a block of about 1.8 × 1.8 SLM pixels (section 5). The bits stay integers (nearest neighbour on an integer-valued
array, the anti-aliasing is only applied when downsampling).

---

## 3. The cost function

### 3.1 The Stokes term

```
|u_k − t|² = |e^{2iψ_k} − e^{2iψ_cam}|² = 2 − 2 cos 2(ψ_k − ψ_cam) = 4 sin²(ψ_k − ψ_cam)
```

It is 0 for the right angle, 4 for the orthogonal one, periodic with 180° in the angle error (so the 180° ambiguity of
polarization is handled automatically), and ≈ 4·Δψ² (Δψ in radians) for small errors: 1° error costs 0.0012, 5° costs 0.030.

Because ψ(bit) of the SLM is periodic (on the current setup ψ_cam ≈ −6° − 0.51°·bit, one 180° period ≈ 350 bits,
`docs/LIVE_CORRECTION.md` section 3.1), **every target angle is reached at about two bits** inside 0–718, one in each
period. The Stokes term alone cannot tell them apart; their costs differ only by measurement noise. Without the second
term, neighbouring pixels of a smooth pattern would jump randomly between the two periods (bit jumps of ~350).

### 3.2 The phase term

```
λ · (ψ360 − φ_k)² / D_chunk
```

- `ψ360` is the wanted angle **before folding**, 0–360°. This is the only place where 0–360 matters: ψ and ψ + 180°
  are the same polarization for the Stokes term, but different targets for the phase term.
- `φ_k` is the linear ramp of step 6.
- The difference is **not** wrapped: 359° and 1° are 358° apart. This is intentional for period selection, but it
  means the λ term can never pick "the other end" of the ramp (section 4.3).
- `D_chunk` normalizes the term to [0, 1] **per chunk**: it is the largest (ψ360 − φ_k)² in that chunk, which lies between
  ~180² (a chunk whose angles are all near 180°) and ~360² (a chunk containing angles near 0° or near 360°). So the
  effective λ varies by up to a factor 4 from chunk to chunk, depends on the chunk size (CPU and GPU differ, section 6)
  and depends on what else is in the chunk.

### 3.3 Picture

![Cost function](img/minimization_cost.png)

*Cost of one pixel against the bit, on a **synthetic** linear calibration (ψ_cam = −6° − 0.51°·bit, the slope measured on
the setup, without noise), GUI defaults, D = 359². Left: wanted 90° (target −90°). The Stokes term (blue) has two equal
minima, at bit ≈ 165 and ≈ 518; the phase term (orange) is smallest where φ = 90°, i.e. bit 180, and lifts the second
minimum, so bit 164 is chosen (red). Right: wanted 250° (target −70°, the same polarization as 70°): the same Stokes
minima as for 70°, but now the phase term prefers the second period and bit 478 is chosen. The dotted line (λ = 10) shows
the phase term deforming the cost much more strongly.*

### 3.4 The alternative `with_psi=True` (CPU only, unused)

```
psi_k  = ½ atan2(s2, s1)            (degrees, after the step-7 normalization)
cost_k = min(|psi_k − ψ_cam|, 180 − |psi_k − ψ_cam|)
k*     = argsort(cost, axis=0)[0]   (= argmin)
```

The wrapped angle error, with **no phase term**, so it does not choose between periods (the period is decided by noise).
The GUI never uses it, and the GPU version ignores the flag (it always uses the Stokes cost).

---

## 4. What λ and the angle bounds really do

### 4.1 Period selection (the main job)

The λ term is not a smoothness term in the usual sense (it does not compare neighbouring pixels). It is a **prior**:
"the bit for wanted angle ψ360 should be near the bit where the ramp φ equals ψ360". For the two Stokes minima, the
phase term differs by roughly λ·180²/D ≈ 0.25 λ … 1·λ, while the Stokes term differs only by noise (≪ 0.01 for a
good calibration). So **any λ above ~0.01 already selects the period reliably**, and the period is set by ψ360:

- wanted 0–180° → the first period (bits ~0–350),
- wanted 180–360° → the second period (bits ~350–700),

as long as the ramp is aligned with the real ψ(bit) (4.4). This is why the patterns are drawn in 0–360°: a +1 defect
(ψ = azimuth, 0→360°) becomes a continuous bit ramp from ~0 to ~700 with **one** jump back to 0, instead of a jump every
180°. A smooth pattern stays in one period where it can, which is the "smoothness" the README refers to. The jumps that
remain (at the 0/360 seam, and at 180° where the period changes) are large bit jumps between neighbouring pixels, which
give fringing (`docs/LIVE_CORRECTION.md`, section 5).

With **λ = 0** the period choice is random from pixel to pixel (on the synthetic test above, a uniform 90° pattern got
bit 510 instead of 164).

### 4.2 Bias inside a period

Within the chosen period, the phase term also pulls the bit towards the ramp. If at the bit with the exactly right angle
the ramp is off by δ (degrees), then for small errors

```
cost² ≈ 4 (π/180)² e²  +  λ (δ − e)² / D          (e = angle error in degrees)
e*    = δ · λc / (4 + λc),        c = (180/π)² / D
```

(assuming the ramp and ψ(bit) have nearly the same slope, which holds for the defaults: 0.50 °/bit vs. 0.51 °/bit).

| D | λ = 1 | λ = 10 |
|---|---|---|
| 359² (chunk contains angles near 0° or 360°) | e* = 0.6 % of δ | 6 % of δ |
| 180² (chunk with angles near 180° only) | 2.5 % of δ | 20 % of δ |

With the defaults the offset is δ ≈ 6° at bit 0 (ψ_wanted at bit 0 ≈ 6°) growing to ~13° at bit 718 because of the
slope difference (estimate from the linear model; the real ψ(bit) is a sawtooth with ±15 % slope variation, so δ varies
more). So with λ = 1 the bias is a few tenths of a degree at most, smaller than the quantization of a step-2 scan
(2 bits ≈ 1°, i.e. up to ±0.5°). With λ = 10 it can reach 1–3°. **Keep λ small (≈ 1 or less).**

### 4.3 The low end of the window: angles that are not reachable without a jump

The ramp starts at φ = 0° at bit 0, but bit 0 gives ψ_wanted ≈ 6°. For wanted angles between 0° and ~6° the exact bit
would be at a negative bit (outside the window) in the first period, or in the second period (bit ≈ 345), where the
phase term is ≈ λ·170²/D ≈ 0.2 λ. The Stokes term of the nearest in-window bit (bit 0, error up to 6°) is at most
4 sin²6° ≈ 0.04, so **bit 0 is chosen and the angle is wrong by up to ~6°**. Verified on the synthetic calibration:
wanted 2° → bit 0, error +4°. The same can happen just above 180° (period change), depending on where the first period
ends. With the current setup this affects wanted angles in [0°, ~6°) and possibly a few degrees above 180°; for a
+1 defect that is a thin wedge along one direction. The live correction later clips at `min_bit` too, so it cannot fix
it either. To avoid it, start the ramp at the real angle of `bit_lo` (e.g. Min angle ≈ 6°), or move the window
(Min bit) so that the first period is complete.

### 4.4 Aligning the angle bounds with the calibration

For the λ term to choose the right period, φ_k must approximate the wanted angle (0–360°) that bit k really gives:

```
φ_lo ≈ ψ_wanted(bit_lo),    φ_hi ≈ ψ_wanted(bit_hi) (unwrapped)
```

where ψ_wanted = −ψ_cam (unwrapped, increasing with the bit). With slope −0.509°/bit (fitted to the 14.12.2026
calibration) and ψ_cam(0) ≈ −6° (measured during the registration of 17.12.2026), both from
`docs/LIVE_CORRECTION.md`: bits 0–718 span ψ_wanted ≈ 6° … 371°, so angles 0–359 are close (offset 6–12°). Misalignment of a few
tens of degrees is harmless for period selection (4.1); misalignment approaching 90° breaks it (the wrong period then
gets the smaller phase term for some angles). Check the ψ(bit) curve in `see_scan_file.py` after every new calibration.

---

## 5. Resolution and geometry

- **Resolution.** The minimization runs on the ROI grid. One camera superpixel ≈ 1.8 SLM pixels (0.558 superpixels per
  SLM pixel, measured 17.12.2026), so the output consists of blocks of ~1.8 × 1.8 SLM pixels (nearest-neighbour
  upsampling): pattern features below ~2 SLM pixels are lost, and edges are staircased at that scale. The pattern is also
  stretched anisotropically if the ROI aspect ratio differs from 1200:1920.
- **Geometry.** The minimizer assumes that the ROI rectangle is exactly the SLM, axis-aligned, not mirrored, and that
  ROI pixel (i, j) sees SLM pixel (i, j)·1200/N_roi. The registration of 17.12.2026 found the SLM **rotated by 1.30°** on
  the camera, so an axis-aligned ROI is off by up to ~24 superpixels (~43 SLM pixels) between its left and right ends, and
  the calibration curve of a slightly wrong place is used for many pixels (`docs/LIVE_CORRECTION.md`, section 3.2). The
  error that this causes is one of the things the live correction removes. The ROI is also not stored in the `_info.npz`.
- **Each pixel uses its own calibration curve.** This is the strength of the method: the SLM non-uniformity (stripes in
  the ψ maps) is in the calibration, and every ROI pixel is corrected for it, to the extent the geometry above is right
  and the SLM has not drifted since the calibration.

---

## 6. CPU and GPU implementations

Both implement steps 1–9 identically; the differences:

| | `minimize_pattern.py` (CPU) | `minimize_cuda.py` (GPU path) |
|---|---|---|
| array library | numpy (numba only for `calculate_wanted_stokes`) | cupy |
| chunks | 10 × 10 (`row_chunk = N_roi // 10`) | 5 × 5 |
| `with_psi` | supported | ignored (always Stokes cost) |
| progress callback | chunk count: 1, 2, … (100 at the end for a ROI divisible by 10) | `+4` per chunk (100 for 25 chunks) |
| copies | the chunk is copied from the memmap to RAM | the chunk is copied from the memmap to the GPU (`cp.asarray`) |

`minimize_cuda.get_best_psi` also contains the CPU algorithm (a copy of `minimize_pattern.py`): with `cuda_on=False` or
without a CUDA device it runs that instead. It still needs `import cupy` to succeed.

**The results are not bit-identical** between the two, only because of the per-chunk normalization `D_chunk`
(section 3.2) with different chunk sizes. Test (18.12.2026, synthetic calibration with noise, ROI 63 × 101, bits 0–718,
angles 0–359): uniform 90° identical; +1 defect 1.3 % of pixels differ, by at most 4 bits (2 scan steps ≈ 2°);
a 0–180° gradient 0.7 %, at most 4 bits. With λ = 0 the two give **identical** results, which confirms that
`D_chunk` is the only source of difference.

**Memory.** A chunk holds K × rows × cols × 3 values. For a typical ROI of ~670 × 1070 superpixels (estimated from the
registration scale) and K = 360: ~67 × 107 pixels per CPU chunk → ~31 MB of `float32` (plus temporary arrays of the same
size, partly `float64`); ~134 × 214 per GPU chunk → ~125 MB, a few times that with temporaries. Both are far below the
available RAM / GPU memory; the run time is dominated by reading the `.dat` from disk (each chunk once).

---

## 7. Status of the CUDA (GPU) minimizer

Checked on 18.12.2026: **the CUDA functionality is still there and still wired into the GUI.** The live-correction
changes of 17.12.2026 did not touch `minimize_cuda.py` or `minimize_pattern.py`.

- `GUI_SLM_v2.py` (top): `import cupy` and `cp.cuda.runtime.getDeviceCount() > 0` → `CUDA_ON`. If true it imports
  `get_best_psi` from `minimize_cuda` and passes `cuda_on=True`, otherwise from `minimize_pattern`. It prints
  `Minimizer: GPU (cupy)` or `Minimizer: CPU` at start-up; that line tells you which one runs.
- `requirements.txt` pins `cupy-cuda12x==13.4.1` (needs an NVIDIA driver with CUDA 12); without it, or without an NVIDIA
  GPU, the GUI falls back to the CPU minimizer.
- **Tested how:** the machine used for this check has no NVIDIA GPU, so the GPU code path of `minimize_cuda.py` was run with
  a numpy-backed stand-in for cupy (same function names, `.get()` on arrays, a dummy memory pool). This exercises all of
  the GPU code's logic (indexing, chunking, cost, argmin, the result transfer), and it gives the results in section 6. It
  does **not** test cupy itself, the driver or GPU memory; on the lab PC check that the GUI prints `Minimizer: GPU (cupy)`.

Small defects in the GPU path (harmless with the current settings, not fixed):

- `col_chunk = bar_shape[2] // nrow` uses `nrow` instead of `ncol` (both are 5, so no effect).
- `optimal_bits = optimal_bits_gpu.get()` and the memory-pool cleanup are indented **inside the outer chunk loop**, so
  the whole result is copied back to the CPU once per chunk row instead of once at the end (correct result, a little
  slower).
- Progress: `+int(100/25) = 4` per chunk assumes exactly 25 chunks. If `N_roi` or `M_roi` is not divisible by 5 there
  are 6 chunks along that axis (the remainder), up to 36 chunks, and the value passes 100. Qt ignores values outside the
  progress bar range, so the bar stops at the last value ≤ 100 for the rest of the run. (The CPU version has the same
  issue with 10: up to 121 chunks.)
- `with_psi` is ignored (only matters if someone calls it with `with_psi=True`).
- `dev = cp.cuda.Device()` is created but not used; the block that would put the whole calibration on the GPU is
  commented out.

---

## 8. Quirks and known issues

All of these are in both versions unless noted. None was changed.

1. **Per-chunk normalization of the λ term** (section 3.2): effective λ varies up to 4× between chunks; CPU and GPU
   give slightly different bits. A global normalization (e.g. D = 360² or the maximum over the whole ROI) would remove both.
2. **Anti-aliasing in the downsampling** (step 2). `skimage.transform.resize` applies a Gaussian filter before
   downsampling float images even with `order=0` (scikit-image 0.25 sets `anti_aliasing=False` automatically only for
   integer or bool input). On angle data this averages across the 0/360° seam and across sharp edges. Measured for a
   +1 defect resized to a 670 × 1071 ROI: ~1000 ROI pixels change by more than 5°, at most 20°, all along the seam and at
   the core. Passing `anti_aliasing=False` (or resampling cos 2ψ, sin 2ψ) would fix it.
3. **Low end of the window** (section 4.3): wanted angles below ψ_wanted(bit_lo) are clipped to bit_lo, error up to ~6° with
   the defaults.
4. **Non-wrapped phase difference** (section 3.2): by design, but it means the 0/360° seam is always a full jump from the
   top of the window to the bottom (~700 bits), the largest possible bit jump, which is where fringing is strongest.
5. **Angles outside [−90°, 360°]** in the pattern are silently set to 0 by `transform_to_90_m90_range` (camera target 0°),
   while the phase term still uses the original value.
6. **Dark or depolarized calibration pixels.** Where s1 = s2 = 0 (e.g. S0 = 0 outside the illuminated area), cos 2χ = 0
   and the normalized vector is NaN; `argmin` then returns the index of the **first NaN**, i.e. an arbitrary bit. Only
   matters if the ROI includes unlit pixels.
7. **Empty bit window.** The check `if not np.any(bit_mask): raise ValueError(...)` comes *after* `np.where(bit_mask)[0][0]`,
   so an empty window raises an `IndexError` instead of the intended message.
8. **Only scanned bits.** The output bits are always values from the scan (even bits for a step-2 scan); there is no
   interpolation between scanned bits. Quantization ≈ ±0.5° in ψ for step 2.
9. **No temporal information.** The calibration is a snapshot; drift of the SLM or the light source since the scan is not
   corrected (that is the job of the live correction).

---

## 9. Choosing the parameters

- **Min/Max bit:** a window of about two full periods (0–718 now, ~350 bits per period). Fewer than one full period
  leaves some angles unreachable; much more than two only adds more equivalent minima.
- **Min/Max angle:** the wanted angle (0–360°) that Min bit and Max bit actually produce (section 4.4). With the
  current calibration, ~6° and ~371° would be exact; the defaults 0/359 are close enough for period selection but cause
  the low-end clipping of section 4.3.
- **λ:** ~1. It only needs to be large enough to pick the period (> ~0.01); larger values bias the angle inside the
  period (section 4.2). λ = 0 makes the period random.
- After a new calibration: look at ψ(bit) in `see_scan_file.py`, re-check the slope and the angle at Min bit, and adjust
  Min/Max angle.
- If the result matters at the sub-degree level, follow the minimization with the live correction
  (`docs/LIVE_CORRECTION.md`), which measures and corrects what actually arrives at the sample.
