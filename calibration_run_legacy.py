# -*- coding: utf-8 -*-
"""
LEGACY calibration scan: works exactly as calibration_run.py did before the
changes of 17.12.2026 (live-correction branch).

The only part of the calibration that changed on 17.12.2026 is the ROI selection:
calibration_run.py now calls Calibration.get_region(live=True), which shows a
live camera image in the RectangleFinder_v2 window (background camera thread,
Freeze/Live button). This script does not use any of that:

  - get_region_legacy() below is the old SLMcalibration.get_region, copied
    unchanged (one camera snapshot, no live update);
  - it uses RectangleFinder_legacy.ImageSelectorApp, a verbatim copy of
    RectangleFinder_v2.py from before 17.12.2026 (commit 405d327).

Everything else (camera and SLM initialisation, SLM_scan, the .dat/_info.npz
files) is the unchanged code from Calibration.py, so the output files are the
same as from calibration_run.py.

Note: the old ROI picker still has the bug fixed on 17.12.2026: if you drag the
image out of the window and it snaps back, the rectangles drawn afterwards are
saved with a wrong offset. Do not drag the image out of the window.

Run:  python calibration_run_legacy.py
"""

from Calibration import SLMcalibration
import polarimetry as stks
from polarimetry import polar_image
from RectangleFinder_legacy import ImageSelectorApp
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from pathlib import Path
import time
from paths import CALIBRATION_FOLDER


def get_region_legacy(cal, which='polarization'):
    '''
    Old SLMcalibration.get_region (before 17.12.2026), unchanged apart from self -> cal.

    Get your region of interest and write the indices of your ROI (imin, imax, jmin, jmax) in an instance variable.
    Cropping your original picture would then be : image[Imin:Imax, Jmin:Jmax]

    which: string that tells whether you are looking at intensity or polarization values of the senzor. Default is
    'polarization', because you can more accurately determine the location of SLM activate area.
    '''

    #First take an image
    mono_img = cal.get_image()
    intensity = polar_image(mono_img)/SLMcalibration.NORM
    max_values = intensity.max(axis = -1)
    mvalue = np.max(max_values)
    intensity_bit = (255*max_values).astype(np.uint8)

    #Get the stokes vector from which you get values of s0, s1, s2 and s3
    s = stks.stokes(mono_img)
    pol = stks.psi(s)   #Angle of polarization
    polarization_bit  = 0 + ((pol - (-90)) * (255 - 0) / (90 - (-90))).astype(np.uint8)

    ##### SHOW YOUR INTENSITY VALUE ON A GRAPH ############
    fig_i, ax_i  = plt.subplots(1,1)
    im1 = ax_i.imshow(max_values, cmap='plasma', vmin = 0, vmax  =1)
    cbar1 = plt.colorbar(im1,  ax= ax_i)
    ax_i.set_title(f'Max intensity across all channels. \n Max intensity: {mvalue:.3e}. Exposure: {cal.exposure_time:.2f} microseconds.')
    ########################################################

    #Izberi si prvi frame in oznaci pravokotnike, ki jih zelis gledati.
    root = tk.Tk()

    #If you are looking at intensity or polarization values.
    if which == 'intensity':
        app = ImageSelectorApp(root, intensity_bit)
    else:
        app = ImageSelectorApp(root, polarization_bit)

    root.mainloop()

    plt.close(fig_i)    #Close the figure.

    #Rectangle names
    rects = [r for r in app.rectangles.keys()]

    # Prvo dobi velikost prvega oznacenega obmocja, ta ti bo določil število pikslov
    x1, y1 = app.rectangles[rects[0]]['top left']
    x2, y2 = app.rectangles[rects[0]]['bottom right']

    x1, y1, x2,y2 = int(x1), int(y1), int(x2), int(y2)

    cal.Imin = y1
    cal.Imax = y2
    cal.Jmin = x1
    cal.Jmax = x2


# ------------- From here on: the same as calibration_run.py -------------

# exp_time = float(input('Running the calibration scan. Please select the exposure time in microseconds: '))
exp_time = 5.0e5
name_file = str(input('Name of your file: ')) + '.dat'
cal = SLMcalibration()
cal.init_camera(exposure_time =  exp_time)
cal.init_SLM()

#Set the structure to some pattern of all the same values
rgbimg = SLMcalibration.convert_to_RGB(500*np.ones((1200,1920))).astype(dtype=np.int8)[::-1, ::-1, :]     #Moraš zrcalit!!!
#Update the SLM screen, but first do the covnersion to RGB space
cal.slm.updateArray(rgbimg)
time.sleep(1.2)
get_region_legacy(cal)  #To write the ROI coordinates (old single-snapshot ROI picker).

# Define the file where the memory-mapped array will be stored
dire = Path(CALIBRATION_FOLDER) #On the external disk (set in paths.py)

dtype = 'float32'  # Choose appropriate data type, e.g., float32 or float64

# Define the bit array
step = 2
bits = np.arange(0, 1023, step=step)

#Scan the whole SLM bit space
cal.SLM_scan(dire, name_file, bits, dtype=dtype, n_average = 4, sigma=1, plot = True)

#Release the camera
cal.close_camera()
