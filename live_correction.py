# -*- coding: utf-8 -*-
"""
Live (closed-loop) correction of the SLM pattern with the polarization camera.

The minimizer picks the SLM bits from the calibration only (open loop). Here the
camera, which looks at the sample plane, measures the polarization angle that
actually arrives, and the bits are corrected until it matches the wanted pattern.

Steps
-----
1. Registration (`register`): binary test patterns are shown on the SLM and
   imaged, which gives the affine map SLM pixel -> camera superpixel (flips,
   rotation, scale, offset are measured, not assumed).
2. Correction (`LiveCorrector`): starting from the minimized bits, repeat
       show bits -> measure psi -> error = psi_measured - psi_target (mod 180)
       -> smooth the error -> map it to SLM pixels -> bits -= gain * error / slope
   until the RMS error stops improving.

Conventions (same as the rest of the program)
---------------------------------------------
- Camera Stokes: S1 = i90 - i0, S2 = i135 - i45 (as Calibration.SLM_scan).
- The wanted pattern (0-360 deg) becomes the camera angle
  psi_cam = -transform_to_90_m90_range(psi_wanted), exactly as the minimizer.
- psi on the camera decreases with the bit (about -0.55 deg/bit).

The hardware is accessed only through two functions, show(bits) and
measure() -> (stokes (H, W, 2), max intensity), so the loop can also run on a
simulated camera (see `SimulatedSetup`).

Command line (needs SLM, camera, LED on with the ND filter in):

    python live_correction.py register
    python live_correction.py correct uniform_90.npz --iterations 10
"""

import os
import time
import argparse
import numpy as np
from scipy import ndimage

from polarimetry import polar_image
from minimize_pattern import transform_to_90_m90_range

SLM_H, SLM_W = 1200, 1920
NORM = 2**16 - 1          # camera normalization (Mono16), same as SLMcalibration.NORM
DEFAULT_SLOPE = -0.55     # deg per bit, from the calibration scans (psi falls with the bit)


######################## SMALL HELPERS ########################

def wrap180(angle):
    """Angle difference wrapped to [-90, 90) degrees (polarization angle is defined modulo 180)."""
    return (angle + 90.) % 180. - 90.


def psi_from_stokes(s):
    """Polarization angle in degrees from normalized (S1, S2) on the last axis."""
    return 0.5 * np.degrees(np.arctan2(s[..., 1], s[..., 0]))


def stokes_from_mono(mono_img):
    """Normalized (S1, S2) per camera superpixel (SLM_scan convention) and the max intensity per superpixel."""
    it = polar_image(mono_img).astype(float) / NORM
    i90, i45, i135, i0 = it[..., 0], it[..., 1], it[..., 2], it[..., 3]
    s0 = i0 + i90
    s0 = np.where(s0 > 0, s0, np.nan)
    return np.stack(((i90 - i0) / s0, (i135 - i45) / s0), axis=-1), it.max(axis=-1)


def target_camera_angle(psi_wanted):
    """Wanted pattern (0-360 deg, SLM pixels) -> angle the camera should see (same convention as the minimizer)."""
    return -transform_to_90_m90_range(np.asarray(psi_wanted, dtype=float))


def slope_from_calibration(calib_info_loc, bit_b=(0, 1023)):
    """
    Average d(psi)/d(bit) in deg/bit from the centre of a calibration scan, in the bit range bit_b.
    Falls back to DEFAULT_SLOPE if the file can't be read.
    """
    try:
        from paths import find_calibration_dat
        m = np.load(calib_info_loc, allow_pickle=True)
        sh = tuple(int(v) for v in m['bar_shape'])
        bits = m['bits']
        mm = np.memmap(find_calibration_dat(calib_info_loc, str(m['location'])), dtype=str(m['bar_dtype']), mode='r', shape=sh)
        c = np.asarray(mm[:, sh[1]//2 - 20:sh[1]//2 + 20, sh[2]//2 - 20:sh[2]//2 + 20, :2]).mean(axis=(1, 2))
        two_psi = np.unwrap(np.arctan2(c[:, 1], c[:, 0]))
        sel = (bits >= bit_b[0]) & (bits <= bit_b[1])
        slope = np.polyfit(bits[sel], 0.5 * np.degrees(two_psi[sel]), 1)[0]
        return float(slope)
    except Exception as e:
        print(f'Could not get the slope from the calibration ({e}), using {DEFAULT_SLOPE} deg/bit')
        return DEFAULT_SLOPE


######################## HARDWARE ########################

class Hardware:
    """show/measure on the real setup, through an initialized SLMcalibration object (SLM + camera)."""

    def __init__(self, cal, n_average=2, settle=1.1):
        self.cal = cal
        self.n_average = int(max(n_average, 1))
        self.settle = settle

    def show(self, bits):
        from Calibration import SLMcalibration
        rgb = SLMcalibration.convert_to_RGB(np.rint(bits)).astype(np.int8)
        self.cal.slm.updateArray(rgb)
        time.sleep(self.settle)  # SLM response time

    def measure(self):
        frames = [self.cal.get_image().astype(float) for _ in range(self.n_average)]
        return stokes_from_mono(np.mean(frames, axis=0))


######################## REGISTRATION ########################

def registration_grid(n_rows=5, n_cols=7, size=60):
    """Centres (row, col) of the grid of squares on the SLM, and their size."""
    rows = np.linspace(150, SLM_H - 150, n_rows)
    cols = np.linspace(150, SLM_W - 150, n_cols)
    return np.array([(r, c) for r in rows for c in cols]), size


def registration_patterns():
    """Dict name -> boolean (SLM_H, SLM_W) mask, True = bit B."""
    rr, cc = np.mgrid[0:SLM_H, 0:SLM_W]
    pats = {
        'all_A': np.zeros((SLM_H, SLM_W), bool),
        'all_B': np.ones((SLM_H, SLM_W), bool),
        'left_half': cc < SLM_W // 2,
        'top_half': rr < SLM_H // 2,
        'topleft_corner': (rr < 300) & (cc < 480),
    }
    centers, size = registration_grid()
    g = np.zeros((SLM_H, SLM_W), bool)
    for (r, c) in centers:
        g[int(r - size / 2):int(r + size / 2), int(c - size / 2):int(c + size / 2)] = True
    pats['grid'] = g
    return pats


class Registration:
    """
    Affine map between SLM pixels and camera superpixels:
        (cam_row, cam_col) = L @ (slm_row, slm_col) + t
    """

    def __init__(self, L, t, cam_shape, residual=np.nan, info=None):
        self.L = np.asarray(L, float)
        self.t = np.asarray(t, float)
        self.cam_shape = tuple(int(v) for v in cam_shape)
        self.residual = float(residual)
        self.info = info or {}

    def slm_to_cam(self, slm_rc):
        return slm_rc @ self.L.T + self.t

    def cam_to_slm(self, cam_rc):
        return (cam_rc - self.t) @ np.linalg.inv(self.L).T

    @property
    def flips(self):
        """Human-readable description of the mapping."""
        det = np.linalg.det(self.L)
        rot = np.degrees(np.arctan2(self.L[1, 0], self.L[0, 0]))
        scale = np.sqrt(abs(det))
        return (f"{'MIRRORED' if det < 0 else 'not mirrored'}, rotation {rot:.2f} deg, "
                f"{scale:.4f} superpixels per SLM pixel, SLM (0,0) at camera {self.t.round(1)}, fit rms {self.residual:.2f} superpixels")

    def slm_coords_of_camera(self):
        """SLM (row, col) of every camera superpixel, shape (H, W, 2)."""
        H, W = self.cam_shape
        rr, cc = np.mgrid[0:H, 0:W]
        return self.cam_to_slm(np.stack((rr, cc), axis=-1).reshape(-1, 2).astype(float)).reshape(H, W, 2)

    def camera_coords_of_slm(self, step=1):
        """Camera (row, col) of every SLM pixel, shape (SLM_H, SLM_W, 2)."""
        rr, cc = np.mgrid[0:SLM_H:step, 0:SLM_W:step]
        return self.slm_to_cam(np.stack((rr, cc), axis=-1).reshape(-1, 2).astype(float)).reshape(rr.shape + (2,))

    def save(self, path):
        np.savez(path, L=self.L, t=self.t, cam_shape=self.cam_shape, residual=self.residual)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d['L'], d['t'], d['cam_shape'], float(d['residual']))


def register(show, measure, bit_a=0, bit_b=160, log=print, frame_callback=None):
    """
    Show the registration patterns, image them and fit the SLM -> camera affine map.
    frame_callback(name, mask, stokes, maxint) is called after every capture (for live display).
    Returns (Registration, raw dict of stokes images).
    """
    raw = {}
    for name, mask in registration_patterns().items():
        show(np.where(mask, bit_b, bit_a))
        s, mx = measure()
        raw[name] = s
        log(f'registration: {name:15s} camera level {np.nanpercentile(mx, 99.9):.2f}')
        if frame_callback is not None:
            frame_callback(name, mask, s, mx)
    reg = fit_registration(raw, log=log)
    reg.info.update(bit_a=bit_a, bit_b=bit_b)
    return reg, raw


def classify_registration(raw):
    """Score per camera superpixel: 0 = bit A, 1 = bit B, NaN where the SLM doesn't switch the polarization."""
    sa, sb = raw['all_A'], raw['all_B']
    d = sb - sa
    dn2 = np.sum(d ** 2, axis=-1)
    dn2 = np.where(np.isfinite(dn2), dn2, 0)
    strong = np.percentile(dn2, 90)
    valid = dn2 > 0.5 * np.median(dn2[dn2 >= strong])
    lab, n = ndimage.label(valid)
    if n == 0:
        raise RuntimeError('Registration failed: the SLM does not change the polarization anywhere on the camera. Is the light on?')
    biggest = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    valid = lab == biggest
    scores = {k: np.sum((v - sa) * d, axis=-1) / np.where(valid, dn2, np.nan) for k, v in raw.items()}
    return scores, valid


def fit_registration(raw, log=print):
    scores, valid = classify_registration(raw)
    ys, xs = np.nonzero(valid)
    cy, cx = ys.mean(), xs.mean()

    def centre(name):
        b = scores[name][ys, xs] > 0.5
        return ys[b].mean(), xs[b].mean()

    ly, lx = centre('left_half')
    ty, tx = centre('top_half')

    # Rough map from the half-plane patterns (it also tells the flips), then match each grid square to its blob
    sy = (ys.max() - ys.min()) / SLM_H * (1 if ty < cy else -1)
    sx = (xs.max() - xs.min()) / SLM_W * (1 if lx < cx else -1)
    swap = abs(ty - cy) < abs(tx - cx)   # top/bottom of the SLM appears left/right -> 90 deg rotation
    if swap:
        raise RuntimeError('The SLM looks rotated by ~90 deg on the camera; this is not supported.')

    g = (scores['grid'] > 0.5) & valid
    lab, n = ndimage.label(g)
    cents = np.array(ndimage.center_of_mass(g, lab, range(1, n + 1)))
    sizes = np.bincount(lab.ravel())[1:]
    cents = cents[sizes > 0.3 * np.median(sizes)]
    slm_c, _ = registration_grid()
    guess = np.c_[cy + sy * (slm_c[:, 0] - SLM_H / 2), cx + sx * (slm_c[:, 1] - SLM_W / 2)]
    matched = cents[[np.argmin(np.sum((cents - p) ** 2, axis=1)) for p in guess]]

    X = np.c_[slm_c, np.ones(len(slm_c))]
    A, *_ = np.linalg.lstsq(X, matched, rcond=None)
    resid = np.sqrt(np.mean(np.sum((X @ A - matched) ** 2, axis=1)))
    reg = Registration(A[:2].T, A[2], valid.shape, resid, info={'n_squares': len(cents)})
    log(f'registration: found {len(cents)}/{len(slm_c)} squares. {reg.flips}')
    if len(cents) != len(slm_c) or resid > 2:
        log('registration WARNING: not all squares were found or the fit is poor - check the light and the camera focus.')
    return reg


######################## CORRECTION ########################

def target_on_camera(psi_wanted, reg):
    """
    The wanted pattern (0-360 deg, SLM pixels) as the camera should see it: angle per camera
    superpixel (camera convention), sampled through the Stokes vector so it is blurred a bit
    like the optics do and the 180 deg wrap is handled. Returns (target_cam, inside), where
    inside marks the camera superpixels that show the SLM.
    """
    tgt = np.radians(2 * target_camera_angle(psi_wanted))
    slm_rc = reg.slm_coords_of_camera()
    coords = [slm_rc[..., 0], slm_rc[..., 1]]
    c2 = ndimage.map_coordinates(np.cos(tgt), coords, order=1, mode='nearest')
    s2 = ndimage.map_coordinates(np.sin(tgt), coords, order=1, mode='nearest')
    inside = ((slm_rc[..., 0] >= 0) & (slm_rc[..., 0] <= SLM_H - 1) &
              (slm_rc[..., 1] >= 0) & (slm_rc[..., 1] <= SLM_W - 1))
    return 0.5 * np.degrees(np.arctan2(s2, c2)), inside


def nan_gaussian(values, weights, sigma):
    """Weighted Gaussian smoothing (normalized convolution). Returns (smoothed, smoothed weights)."""
    v = np.where(weights > 0, np.nan_to_num(values) * weights, 0.)
    num = ndimage.gaussian_filter(v, sigma)
    den = ndimage.gaussian_filter(weights.astype(float), sigma)
    return num / np.where(den > 1e-6, den, np.inf), den


class LiveCorrector:
    """
    Closed-loop correction of the SLM bits.

    Parameters
    ----------
    psi_wanted : (1200, 1920) wanted angle, 0-360 deg (as in the pattern files)
    bits0 : (1200, 1920) starting bits (the minimizer result)
    reg : Registration
    slope : d(psi_camera)/d(bit) in deg/bit (negative)
    gain : fraction of the measured error corrected per iteration (0-1)
    sigma : smoothing of the error map, camera superpixels
    bit_b : (min, max) allowed bits; bits are clipped to this range
    edge_threshold : deg per superpixel. Where the (blurred) target changes faster than
        this, the measured error is mostly optical blur, so it is not used there (the
        correction is filled in from the surroundings). None or 0 = use everywhere.
    border : superpixels at the edge of the SLM area that are not used for the error
    """

    def __init__(self, psi_wanted, bits0, reg, slope=DEFAULT_SLOPE, gain=0.6, sigma=1.0,
                 bit_b=(0, 1023), edge_threshold=8.0, border=3, max_step=40):
        self.psi_wanted = np.asarray(psi_wanted, float)
        self.bits = np.clip(np.asarray(bits0, float), *bit_b)
        self.reg = reg
        self.slope = slope
        self.gain = gain
        self.sigma = sigma
        self.bit_b = bit_b
        self.max_step = max_step
        self.history = []          # dicts with rms, mean, p95 per iteration
        self.best_bits = self.bits.copy()
        self.best_rms = np.inf

        # ---- target on the camera grid ----
        self.target_cam, inside = target_on_camera(self.psi_wanted, reg)
        self.inside = inside
        weight = ndimage.binary_erosion(inside, iterations=border) if border else inside.copy()

        # ---- edges of the pattern: angle gradient of the target on the camera ----
        self.edge_mask = np.zeros_like(inside)
        if edge_threshold:
            gy = wrap180(np.diff(self.target_cam, axis=0, append=self.target_cam[-1:]))
            gx = wrap180(np.diff(self.target_cam, axis=1, append=self.target_cam[:, -1:]))
            grad = np.hypot(gx, gy)
            self.edge_mask = ndimage.binary_dilation((grad > edge_threshold) & inside, iterations=2)
            weight &= ~self.edge_mask
        self.weight = weight.astype(float)

        # camera coordinates of every SLM pixel, for mapping the error back
        cam = reg.camera_coords_of_slm()
        self._cam_coords = [cam[..., 0], cam[..., 1]]

    def error_map(self, stokes):
        """Measured angle and wrapped error (camera grid). NaN outside the used area."""
        psi = psi_from_stokes(stokes)
        err = wrap180(psi - self.target_cam)
        return psi, err

    def update(self, stokes):
        """One correction step from a measurement of the currently shown bits. Returns a dict with the maps and stats."""
        psi, err = self.error_map(stokes)
        w = self.weight * np.isfinite(err)
        used = w > 0
        rms = float(np.sqrt(np.mean(err[used] ** 2)))
        stats = {'iteration': len(self.history), 'rms': rms, 'mean': float(np.mean(err[used])),
                 'p95': float(np.percentile(np.abs(err[used]), 95)),
                 'clipped': float(np.mean((self.bits <= self.bit_b[0]) | (self.bits >= self.bit_b[1])))}
        self.history.append(stats)
        if rms < self.best_rms:
            self.best_rms, self.best_bits = rms, self.bits.copy()

        # smooth the error where it is valid, and fill the masked parts (edges, border) from the surroundings
        sm, den = nan_gaussian(err, w, self.sigma)
        far, den_far = nan_gaussian(err, w, 6 * self.sigma + 4)
        sm = np.where(den > 0.05, sm, np.where(den_far > 1e-3, far, 0.))

        err_slm = ndimage.map_coordinates(sm, self._cam_coords, order=1, mode='nearest')
        step = np.clip(-self.gain * err_slm / self.slope, -self.max_step, self.max_step)
        self.bits = np.clip(self.bits + step, *self.bit_b)

        return {'psi': psi, 'err': np.where(self.inside, err, np.nan), 'err_used': np.where(used, err, np.nan),
                'step': step, **stats}


def camera_level(maxint, inside):
    """Brightness of the SLM area: 99.9th percentile of the max channel (ignores single hot pixels), 1 = saturated."""
    return float(np.nanpercentile(maxint[inside], 99.9))


def run_correction(corrector, show, measure, iterations=10, min_improvement=0.02, patience=2,
                   log=print, iteration_callback=None, stop_flag=None):
    """
    Run the loop. Stops after `iterations`, when stop_flag() is True, or when the RMS
    error hasn't improved by `min_improvement` (relative) for `patience` iterations.
    The last measurement is of the final bits, so every shown pattern is measured.
    At the end the best measured bits are shown again and returned.
    """
    no_improve = 0
    for it in range(iterations + 1):
        show(corrector.bits)
        s, mx = measure()
        level = camera_level(mx, corrector.inside)
        prev_best = corrector.best_rms
        if it == iterations or (stop_flag is not None and stop_flag()):
            # only measure, don't step any more
            psi, err = corrector.error_map(s)
            used = corrector.weight > 0
            rms = float(np.sqrt(np.nanmean(err[used] ** 2)))
            corrector.history.append({'iteration': it, 'rms': rms, 'mean': float(np.nanmean(err[used])),
                                      'p95': float(np.nanpercentile(np.abs(err[used]), 95)), 'clipped': 0.})
            if rms < corrector.best_rms:
                corrector.best_rms, corrector.best_bits = rms, corrector.bits.copy()
            res = {'psi': psi, 'err': np.where(corrector.inside, err, np.nan), 'step': None, **corrector.history[-1]}
            log(f'iteration {it}: rms {rms:.2f} deg (final measurement), camera level {level:.2f}')
            if iteration_callback:
                iteration_callback(res, mx)
            break
        res = corrector.update(s)
        log(f"iteration {it}: rms {res['rms']:.2f} deg, mean {res['mean']:+.2f}, |err| 95% {res['p95']:.2f}, "
            f"camera level {level:.2f}, bits at the limit {100 * res['clipped']:.1f}%")
        if level > 0.95:
            log('WARNING: the camera is close to saturation in the SLM area - lower the exposure.')
        elif level < 0.1:
            log('WARNING: the camera image is very dark - is the LED on? Raise the exposure.')
        if iteration_callback:
            iteration_callback(res, mx)
        if corrector.best_rms < prev_best * (1 - min_improvement):
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log('RMS error is not improving any more - stopping.')
                iterations = it + 1   # one more pass: show and measure the current bits, then stop
    show(corrector.best_bits)
    log(f'best rms {corrector.best_rms:.2f} deg (start {corrector.history[0]["rms"]:.2f} deg)')
    return np.rint(corrector.best_bits).astype(int)


######################## SIMULATION (for testing without hardware) ########################

class SimulatedSetup:
    """
    Fake SLM + camera: psi(bit) sawtooth from the slope, plus a spatially varying offset
    (stripes and a gradient, like the real SLM), optical blur and camera noise.
    """

    def __init__(self, reg, slope=DEFAULT_SLOPE, psi0=-3.0, blur=1.5, noise=0.01, seed=0):
        self.reg, self.slope, self.psi0, self.blur, self.noise = reg, slope, psi0, blur, noise
        rng = np.random.default_rng(seed)
        rr, cc = np.mgrid[0:SLM_H, 0:SLM_W]
        self.offset = (4 * np.sin(2 * np.pi * rr / 300.) + 3 * (cc / SLM_W - 0.5)
                       + ndimage.gaussian_filter(rng.normal(0, 30, (SLM_H, SLM_W)), 40))
        self.nonlin = 0.12   # relative slope variation along the sawtooth
        self.rng = rng
        self.slm_rc = reg.slm_coords_of_camera()
        self.bits = np.zeros((SLM_H, SLM_W))

    def psi_slm(self, bits):
        b = np.asarray(bits, float)
        return self.psi0 + self.slope * b * (1 + self.nonlin * np.sin(2 * np.pi * b / 330.)) + self.offset

    def show(self, bits):
        self.bits = np.rint(bits)

    def measure(self):
        two = np.radians(2 * self.psi_slm(self.bits))
        sig = self.blur / np.sqrt(abs(np.linalg.det(self.reg.L)))   # blur in camera superpixels -> SLM pixels
        c = ndimage.gaussian_filter(np.cos(two), sig)
        s = ndimage.gaussian_filter(np.sin(two), sig)
        coords = [self.slm_rc[..., 0], self.slm_rc[..., 1]]
        c = ndimage.map_coordinates(c, coords, order=1, mode='constant', cval=0.3)
        s = ndimage.map_coordinates(s, coords, order=1, mode='constant', cval=0.3)
        st = np.stack((c, s), axis=-1) + self.rng.normal(0, self.noise, c.shape + (2,))
        return st, np.full(c.shape, 0.5)


######################## PLOTS ########################

def save_iteration_png(path, corrector, res, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(18, 9.5))
    rows, cols = np.nonzero(corrector.inside)
    crop = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    im = axs[0, 0].imshow(np.where(corrector.inside, corrector.target_cam, np.nan)[crop], cmap='twilight', vmin=-90, vmax=90)
    axs[0, 0].set_title('target psi on camera (deg)'); fig.colorbar(im, ax=axs[0, 0], fraction=0.046)
    im = axs[0, 1].imshow(np.where(corrector.inside, res['psi'], np.nan)[crop], cmap='twilight', vmin=-90, vmax=90)
    axs[0, 1].set_title('measured psi (deg)'); fig.colorbar(im, ax=axs[0, 1], fraction=0.046)
    im = axs[0, 2].imshow(res['err'][crop], cmap='RdBu_r', vmin=-10, vmax=10)
    axs[0, 2].set_title(f"error (deg), rms {res['rms']:.2f} over the used area"); fig.colorbar(im, ax=axs[0, 2], fraction=0.046)
    im = axs[1, 0].imshow(np.rint(corrector.bits), cmap='viridis', vmin=corrector.bit_b[0], vmax=corrector.bit_b[1])
    axs[1, 0].set_title('bits on the SLM (next)'); fig.colorbar(im, ax=axs[1, 0], fraction=0.046)
    used = (corrector.weight > 0)[crop]
    axs[1, 1].imshow(used, cmap='gray'); axs[1, 1].set_title('area used for the error (white)')
    h = corrector.history
    axs[1, 2].plot([x['iteration'] for x in h], [x['rms'] for x in h], 'o-', label='rms')
    axs[1, 2].plot([x['iteration'] for x in h], [x['p95'] for x in h], 's--', label='95% |error|')
    axs[1, 2].set_xlabel('iteration'); axs[1, 2].set_ylabel('deg'); axs[1, 2].legend(); axs[1, 2].grid(alpha=0.3)
    axs[1, 2].set_ylim(bottom=0)
    fig.suptitle(title or f"iteration {res['iteration']}")
    fig.tight_layout()
    fig.savefig(path, dpi=65)
    plt.close(fig)


def save_registration_png(path, raw, reg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scores, valid = classify_registration(raw)
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))
    for ax, k in zip(axs.ravel(), ['left_half', 'top_half', 'topleft_corner', 'grid']):
        ax.imshow(scores[k], vmin=0, vmax=1, cmap='gray'); ax.set_title(f'{k} (white = bit B)')
    slm_c, _ = registration_grid()
    p = reg.slm_to_cam(slm_c)
    axs[1, 0].plot(p[:, 1], p[:, 0], 'r+', ms=12)
    # SLM outline from the fit
    corners = reg.slm_to_cam(np.array([[0, 0], [0, SLM_W - 1], [SLM_H - 1, SLM_W - 1], [SLM_H - 1, 0], [0, 0]], float))
    for ax in axs.ravel()[:4]:
        ax.plot(corners[:, 1], corners[:, 0], 'c-', lw=1)
    for ax, k in zip(axs[1, 1:], ['all_A', 'all_B']):
        psi = psi_from_stokes(raw[k])
        ax.imshow(psi, vmin=-90, vmax=90, cmap='twilight')
        ax.set_title(f'psi, whole SLM at {k}, median {np.nanmedian(psi[valid]):.1f} deg')
    fig.suptitle(reg.flips)
    fig.tight_layout()
    fig.savefig(path, dpi=65)
    plt.close(fig)


######################## COMMAND LINE ########################

def _open_hardware(exposure, n_average, settle):
    from Calibration import SLMcalibration
    cal = SLMcalibration()
    cal.init_SLM()
    cal.init_camera(exposure_time=exposure)
    return cal, Hardware(cal, n_average=n_average, settle=settle)


def main():
    from paths import DATA_ROOT, OPTIMIZED_STRUCTURES_FOLDER, CALIBRATION_FOLDER
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['register', 'correct'])
    ap.add_argument('pattern', nargs='?', help='optimized structure .npz (in SLM_optimized_structures) to start from')
    ap.add_argument('--out', default=os.path.join(DATA_ROOT, 'live_correction'), help='folder for images and results')
    ap.add_argument('--registration', default=None, help='registration .npz (default: the latest in --out)')
    ap.add_argument('--calibration', default=os.path.join(CALIBRATION_FOLDER, '14.12.2026_info.npz'))
    ap.add_argument('--exposure', type=float, default=5e5, help='camera exposure, microseconds')
    ap.add_argument('--n-average', type=int, default=2)
    ap.add_argument('--settle', type=float, default=1.1)
    ap.add_argument('--iterations', type=int, default=10)
    ap.add_argument('--gain', type=float, default=0.6)
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--edge-threshold', type=float, default=8.0)
    ap.add_argument('--min-bit', type=int, default=0)
    ap.add_argument('--max-bit', type=int, default=718)
    ap.add_argument('--simulate', action='store_true', help='no hardware: simulated SLM + camera')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    latest_reg = os.path.join(a.out, 'registration_latest.npz')

    if a.simulate:
        reg = Registration.load(a.registration or latest_reg)
        sim = SimulatedSetup(reg)
        show, measure, cal = sim.show, sim.measure, None
    else:
        cal, hw = _open_hardware(a.exposure, a.n_average, a.settle)
        show, measure = hw.show, hw.measure

    try:
        if a.command == 'register':
            reg, raw = register(show, measure)
            reg.save(os.path.join(a.out, f'registration_{stamp}.npz'))
            reg.save(latest_reg)
            save_registration_png(os.path.join(a.out, f'registration_{stamp}.png'), raw, reg)
            print('saved', os.path.join(a.out, f'registration_{stamp}.png'))
        else:
            reg = Registration.load(a.registration or latest_reg)
            loc = a.pattern if os.path.isfile(a.pattern) else os.path.join(OPTIMIZED_STRUCTURES_FOLDER, a.pattern)
            d = np.load(loc)
            slope = slope_from_calibration(a.calibration, (a.min_bit, a.max_bit))
            print(f'slope {slope:.3f} deg/bit')
            cor = LiveCorrector(d['psi_wanted'], d['optimal_bits'], reg, slope=slope, gain=a.gain, sigma=a.sigma,
                                bit_b=(a.min_bit, a.max_bit), edge_threshold=a.edge_threshold)
            name = os.path.splitext(os.path.basename(loc))[0]
            run_dir = os.path.join(a.out, f'{name}_{stamp}')
            os.makedirs(run_dir, exist_ok=True)

            def cb(res, mx):
                p = os.path.join(run_dir, f"iter_{res['iteration']:02d}.png")
                save_iteration_png(p, cor, res, f"{name}: iteration {res['iteration']}, rms {res['rms']:.2f} deg")
                print('  image', p)

            best = run_correction(cor, show, measure, iterations=a.iterations, iteration_callback=cb)
            res_path = os.path.join(run_dir, f'{name}_corrected.npz')
            np.savez(res_path, psi_wanted=d['psi_wanted'], optimal_bits=best, start_bits=d['optimal_bits'],
                     rms_history=np.array([h['rms'] for h in cor.history]), registration_L=reg.L, registration_t=reg.t)
            print('saved', res_path)
    finally:
        if cal is not None:
            cal.close_camera()
    # slmpy runs wx in a thread that doesn't always exit cleanly (the process hung), so leave hard
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
