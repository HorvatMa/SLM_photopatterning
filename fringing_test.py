# -*- coding: utf-8 -*-
"""
Fringing test: do large bit jumps between neighbouring SLM pixels spoil the polarization?

Between two SLM pixels with very different bits (voltages), the liquid crystal goes
through intermediate states (fringing field). There the light is not the linear
polarization of either pixel: it can be elliptical, or its angle sweeps through all
values within a pixel. The polarization camera only measures linear polarization, so
both show up as a drop of the degree of linear polarization (DoLP = sqrt(S1^2+S2^2)/S0).

Part 1 (controlled): stripes alternating bit B0 and the bit one period higher (same psi,
          ~350 bits more). Without fringing they would look exactly like a uniform image.
          Different stripe widths, plus stripes with a 90 deg angle step for comparison.
Part 2 (patterns):  DoLP of real optimized structures, compared at the large bit jumps
          (wrap seams) and elsewhere.

Needs SLM, camera, LED on with the ND filter in, and a registration
(python live_correction.py register). See docs/LIVE_CORRECTION.md.

    python fringing_test.py
    python fringing_test.py --patterns 1_defect_100um.npz half_100um.npz
"""

import os
import sys
import time
import argparse
import numpy as np
from scipy import ndimage

import live_correction as lc
from paths import DATA_ROOT, CALIBRATION_FOLDER, OPTIMIZED_STRUCTURES_FOLDER, find_calibration_dat


def centre_psi_curve(calib_info):
    """psi(bit) at the centre of the calibration ROI."""
    m = np.load(calib_info, allow_pickle=True)
    sh = tuple(int(v) for v in m['bar_shape'])
    bits = m['bits']
    mm = np.memmap(find_calibration_dat(calib_info, str(m['location'])), dtype=str(m['bar_dtype']), mode='r', shape=sh)
    c = np.asarray(mm[:, sh[1]//2 - 20:sh[1]//2 + 20, sh[2]//2 - 20:sh[2]//2 + 20, :2]).mean(axis=(1, 2))
    return bits, 0.5 * np.degrees(np.arctan2(c[:, 1], c[:, 0]))


def stripe_test(hw, reg, calib_info, out, b0=100):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    bits, psi_cal = centre_psi_curve(calib_info)
    p0 = np.interp(b0, bits, psi_cal)
    cand = (bits > b0 + 150) & (bits < b0 + 400)
    b_same = int(bits[cand][np.argmin(np.abs(lc.wrap180(psi_cal[cand] - p0)))])
    q = (bits > b0 + 40) & (bits < b0 + 300)
    b_90 = int(bits[q][np.argmin(np.abs(np.abs(lc.wrap180(psi_cal[q] - p0)) - 90))])
    print(f'bit {b0}: psi {p0:.1f}; same psi at bit {b_same}; 90 deg away at bit {b_90}')

    slm_rc = reg.slm_coords_of_camera()
    centre = (slm_rc[..., 0] > 300) & (slm_rc[..., 0] < 900) & (slm_rc[..., 1] > 480) & (slm_rc[..., 1] < 1440)
    cc = np.arange(lc.SLM_W)[None, :].repeat(lc.SLM_H, 0)
    widths = [1, 2, 4, 8, 16, 64, 240]
    widths90 = [8, 64, 240]
    tests = [('uniform', np.full((lc.SLM_H, lc.SLM_W), b0))]
    tests += [(f'same_psi_w{w}', np.where((cc // w) % 2 == 0, b0, b_same)) for w in widths]
    tests += [(f'psi90_w{w}', np.where((cc // w) % 2 == 0, b0, b_90)) for w in widths90]

    res = {}
    for name, b in tests:
        hw.show(b)
        s, mx = hw.measure()
        dolp, psi = np.hypot(s[..., 0], s[..., 1]), lc.psi_from_stokes(s)
        res[name] = dolp
        mean_psi = np.degrees(0.5 * np.angle(np.nanmean(np.exp(2j * np.radians(psi[centre])))))
        print(f'{name:16s} DoLP mean {np.nanmean(dolp[centre]):.3f} (p5 {np.nanpercentile(dolp[centre], 5):.3f})  '
              f'psi {mean_psi:6.1f}  camera level {lc.camera_level(mx, centre):.2f}')
    np.savez(os.path.join(out, 'stripes_dolp.npz'), **res)

    r0, c0 = np.round(reg.slm_to_cam(np.array([[600., 960.]]))[0]).astype(int)
    zoom = (slice(r0 - 60, r0 + 60), slice(c0 - 120, c0 + 120))
    fig, axs = plt.subplots(3, 4, figsize=(20, 11))
    for ax, (n, _) in zip(axs.ravel(), tests):
        im = ax.imshow(res[n][zoom], vmin=0.6, vmax=1.0, cmap='magma')
        ax.set_title(f'{n}: DoLP {np.nanmean(res[n][centre]):.3f}')
    axs.ravel()[-1].axis('off')
    fig.colorbar(im, ax=axs.ravel().tolist(), fraction=0.02)
    fig.suptitle(f'DoLP, zoom on the SLM centre. Stripes: bit {b0} / {b_same} (same psi) or {b0} / {b_90} (90 deg apart)')
    fig.savefig(os.path.join(out, 'stripes_dolp_maps.png'), dpi=60)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].semilogx(widths, [np.nanmean(res[f'same_psi_w{w}'][centre]) for w in widths], 'o-', label=f'stripes {b0}/{b_same} (same psi)')
    ax[0].semilogx(widths90, [np.nanmean(res[f'psi90_w{w}'][centre]) for w in widths90], 's-', label=f'stripes {b0}/{b_90} (90 deg apart)')
    ax[0].axhline(np.nanmean(res['uniform'][centre]), color='k', ls='--', label='uniform')
    ax[0].set_xlabel('stripe width (SLM pixels)'); ax[0].set_ylabel('mean DoLP'); ax[0].legend(); ax[0].grid(alpha=.3)
    for w in [64, 240]:
        ax[1].plot(res[f'same_psi_w{w}'][r0 - 100:r0 + 100, :].mean(axis=0)[c0 - 300:c0 + 300], label=f'same psi, w={w}')
    ax[1].plot(res['uniform'][r0 - 100:r0 + 100, :].mean(axis=0)[c0 - 300:c0 + 300], 'k--', label='uniform')
    ax[1].set_xlabel('camera column (superpixels)'); ax[1].set_ylabel('DoLP (row average)'); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'stripes_summary.png'), dpi=70)
    plt.close(fig)


def pattern_test(hw, reg, patterns, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cam_of_slm = reg.camera_coords_of_slm()
    for name in patterns:
        path = name if os.path.isfile(name) else os.path.join(OPTIMIZED_STRUCTURES_FOLDER, name)
        d = np.load(path)
        b = d['optimal_bits'].astype(float)
        jump = np.maximum(np.abs(np.diff(b, axis=1, append=b[:, -1:])), np.abs(np.diff(b, axis=0, append=b[-1:])))
        cor = lc.LiveCorrector(d['psi_wanted'], b, reg, edge_threshold=8.0)
        inside = ndimage.binary_erosion(cor.inside, iterations=4)

        def to_cam(mask):
            m = np.zeros(cor.inside.shape, bool)
            rc = np.round(cam_of_slm[mask]).astype(int)
            ok = (rc[:, 0] >= 0) & (rc[:, 0] < m.shape[0]) & (rc[:, 1] >= 0) & (rc[:, 1] < m.shape[1])
            m[rc[ok, 0], rc[ok, 1]] = True
            return m

        seam = ndimage.binary_dilation(to_cam(jump > 250), iterations=2) & inside
        mid = ndimage.binary_dilation(to_cam((jump > 60) & (jump <= 250)), iterations=2) & inside & ~seam
        edge = cor.edge_mask & inside
        rest = inside & ~seam & ~mid & ~edge

        hw.show(b)
        s, mx = hw.measure()
        dolp = np.hypot(s[..., 0], s[..., 1])

        def st(m):
            return f'{np.nanmean(dolp[m]):.3f} ({m.sum()} px)' if m.sum() else '-'
        print(f'{os.path.basename(path):32s} DoLP elsewhere {st(rest)} | at >250 bit jumps {st(seam & ~edge)} | '
              f'at 60-250 jumps {st(mid & ~edge)} | at sharp pattern edges {st(edge)}')

        rows, cols = np.nonzero(cor.inside)
        crop = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
        fig, axs = plt.subplots(1, 3, figsize=(21, 5.6))
        axs[0].imshow(np.where(cor.inside, cor.target_cam, np.nan)[crop], cmap='twilight', vmin=-90, vmax=90)
        axs[0].set_title(f'{os.path.basename(path)}: target psi')
        axs[1].imshow(np.where(jump > 250, 2, np.where(jump > 60, 1, 0)), cmap='inferno', vmin=0, vmax=2, interpolation='nearest')
        axs[1].set_title('bit jump to a neighbour: >250 (yellow), 60-250 (red)  [SLM pixels]')
        im = axs[2].imshow(np.where(cor.inside, dolp, np.nan)[crop], cmap='magma', vmin=0.7, vmax=1.0)
        fig.colorbar(im, ax=axs[2], fraction=0.046)
        ov = np.zeros(seam[crop].shape + (4,))
        ov[seam[crop]] = (0, 1, 1, 0.35)
        axs[2].imshow(ov)
        axs[2].set_title('measured DoLP (cyan = the >250 bit jumps)')
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'dolp_{os.path.splitext(os.path.basename(path))[0]}.png'), dpi=60)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None, help='output folder (default: <DATA_ROOT>/live_correction/fringing_<time>)')
    ap.add_argument('--registration', default=os.path.join(DATA_ROOT, 'live_correction', 'registration_latest.npz'))
    ap.add_argument('--calibration', default=os.path.join(CALIBRATION_FOLDER, '14.12.2026_info.npz'))
    ap.add_argument('--patterns', nargs='*', default=['1_defect_100um.npz', 'half_100um.npz', 'angle_scan_1deg.npz'])
    ap.add_argument('--exposure', type=float, default=5e5, help='camera exposure, microseconds')
    ap.add_argument('--n-average', type=int, default=4)
    ap.add_argument('--skip-stripes', action='store_true')
    a = ap.parse_args()
    out = a.out or os.path.join(DATA_ROOT, 'live_correction', f"fringing_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)

    reg = lc.Registration.load(a.registration)
    cal, hw = lc._open_hardware(a.exposure, a.n_average, 1.1)
    try:
        if not a.skip_stripes:
            stripe_test(hw, reg, a.calibration, out)
        if a.patterns:
            pattern_test(hw, reg, a.patterns, out)
        print('images saved in', out)
    finally:
        cal.close_camera()
    sys.stdout.flush()
    os._exit(0)   # slmpy's wx thread doesn't always let the process exit


if __name__ == '__main__':
    main()
