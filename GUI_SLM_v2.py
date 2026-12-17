# -*- coding: utf-8 -*-
"""
SLM controller + minimizer in one GUI.

Combines GUI_SLM_v1 (SLM pattern display, LED diode, Elliptec filter mount)
with GUI_minimize (calculating the optimal SLM bits for a wanted pattern).
After a minimization finishes, the optimized structure is saved, added to the
pattern dropdown and plotted, so you can send it to the SLM with "Show".
"""

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QMessageBox, QFrame, QStyle, QLineEdit
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from pathlib import Path
import os
import sys
import pyvisa as visa
import time
from scipy import ndimage

from Calibration import SLMcalibration #Custom module to communicate with SLM
import VISA_connection #Custom module to communicate with the laser
from filtermount import ELL6Bmanager #Custom module to communicate with the Thorlabs ELL6B filter mount
from paths import CALIBRATION_FOLDER, PATTERNS_FOLDER, OPTIMIZED_STRUCTURES_FOLDER, DATA_ROOT #Data folders on the external disk (set in paths.py)
import live_correction as lc #Closed-loop correction of the SLM pattern with the polarization camera

LIVE_CORRECTION_FOLDER = os.path.join(DATA_ROOT, 'live_correction') #Registrations and correction runs (images, history)




###### THESE PARAMETERS NEED TO BE ADJUSTED IF YOU CHANGE THE SETUP A BIT ######
MAX_CURRENT = 1500 #mA

DEFAULT_VALUES  = {'min_bit': 0,
                    'max_bit': 718,
                    'min_angle': 0,
                    'max_angle': 359,
                    'lamb': 1.0}

# Live correction defaults (camera exposure in ms, frames averaged per measurement, ...)
CORRECTION_DEFAULTS = {'exposure_ms': 500,
                       'n_average': 2,
                       'gain': 0.6,
                       'iterations': 10,
                       'sigma': 1.0,
                       'edge_threshold': 8.0}

###### THESE PARAMETERS NEED TO BE ADJUSTED IF YOU CHANGE THE SETUP A BIT ######


# Use the GPU (cupy) minimizer if there is an NVIDIA GPU, otherwise the CPU one
try:
    import cupy as cp
    CUDA_ON = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    CUDA_ON = False

if CUDA_ON:
    from minimize_cuda import get_best_psi
else:
    from minimize_pattern import get_best_psi
print(f"Minimizer: {'GPU (cupy)' if CUDA_ON else 'CPU'}")


FRAME_STYLE = """
    QFrame {
        border: 1px solid black;
    }
"""




class Worker(QtCore.QObject):

    # Define signals for updating the progress bar and completing the task
    progress_signal = QtCore.pyqtSignal(int)  # To update progress
    finished_signal = QtCore.pyqtSignal()  # To notify when the task is finished
    error_signal = QtCore.pyqtSignal(str)  # To notify when the minimization failed

    def __init__(self, psi_wanted_loc, calib_info_loc, lamb, bit_b, phase_b):

        super().__init__()
        self.psi_wanted_loc = psi_wanted_loc
        self.calib_info_loc = calib_info_loc
        self.lamb = lamb
        self.bit_b = bit_b
        self.phase_b = phase_b

    def progress_callback(self, progress):
        # This will be called from get_best_psi to update the progress bar
        self.progress_signal.emit(progress)

    def run(self):
        try:
            # Load the array of the pattern
            self.psiwanted = np.load(self.psi_wanted_loc)

            # Call get_best_psi with the progress_callback (only the GPU version takes cuda_on)
            extra_kwargs = {'cuda_on': True} if CUDA_ON else {}
            self.result = get_best_psi(
                self.psiwanted,
                self.calib_info_loc,
                self.lamb,
                self.bit_b,
                self.phase_b,
                with_psi=False,
                progress_callback=self.progress_callback,  # Pass the callback
                **extra_kwargs
            )

            # Notify that the task is finished
            self.finished_signal.emit()

        except Exception as e:
            print(f"Error: {e}")
            self.error_signal.emit(str(e))




class CameraWorker(QtCore.QObject):
    """
    Runs the camera jobs (snapshot, registration, live correction) in a thread, so the GUI stays responsive.
    Results are sent back with signals; the GUI plots them.
    """

    log_signal = QtCore.pyqtSignal(str)
    image_signal = QtCore.pyqtSignal(object)       # dict for plotting (registration frame / snapshot / iteration)
    finished_signal = QtCore.pyqtSignal(object)    # result of the job
    error_signal = QtCore.pyqtSignal(str)

    def __init__(self, job, hardware, **kwargs):
        super().__init__()
        self.job = job
        self.hw = hardware
        self.kwargs = kwargs
        self.stop_requested = False
        self.pending_exposure = None   # set by the GUI to change the exposure between live frames

    def run(self):
        try:
            result = getattr(self, 'run_' + self.job)(**self.kwargs)
            self.finished_signal.emit(result)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error_signal.emit(str(e))

    def run_snapshot(self):
        s, mx = self.hw.measure()
        self.image_signal.emit({'kind': 'snapshot', 'psi': lc.psi_from_stokes(s), 'maxint': mx})
        return None

    def run_live(self):
        """Measure continuously until stop_requested."""
        n = 0
        while not self.stop_requested:
            if self.pending_exposure is not None:
                cam = self.hw.cal.cam
                cam.ExposureTime.SetValue(min(max(self.pending_exposure, 7.0), cam.ExposureTime.GetMax()))
                self.pending_exposure = None
            s, mx = self.hw.measure()
            self.image_signal.emit({'kind': 'live', 'psi': lc.psi_from_stokes(s), 'maxint': mx, 'n': n, 't': time.time()})
            n += 1
        return None

    def run_register(self, out_folder):
        def frame_cb(name, mask, s, mx):
            self.image_signal.emit({'kind': 'registration', 'name': name, 'mask': mask, 'psi': lc.psi_from_stokes(s), 'maxint': mx})

        reg, raw = lc.register(self.hw.show, self.hw.measure, log=self.log_signal.emit, frame_callback=frame_cb)
        os.makedirs(out_folder, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        reg.save(os.path.join(out_folder, f'registration_{stamp}.npz'))
        reg.save(os.path.join(out_folder, 'registration_latest.npz'))
        lc.save_registration_png(os.path.join(out_folder, f'registration_{stamp}.png'), raw, reg)
        self.log_signal.emit(f'Registration saved to {out_folder}')
        return reg

    def run_correct(self, corrector, iterations, run_dir, name):
        os.makedirs(run_dir, exist_ok=True)

        def it_cb(res, mx):
            res = dict(res)
            res['kind'] = 'iteration'
            res['level'] = lc.camera_level(mx, corrector.inside)
            self.image_signal.emit(res)
            try:
                lc.save_iteration_png(os.path.join(run_dir, f"iter_{res['iteration']:02d}.png"), corrector, res,
                                      f"{name}: iteration {res['iteration']}, rms {res['rms']:.2f} deg")
            except Exception as e:
                self.log_signal.emit(f'Could not save the iteration image: {e}')

        best = lc.run_correction(corrector, self.hw.show, self.hw.measure, iterations=iterations,
                                 log=self.log_signal.emit, iteration_callback=it_cb,
                                 stop_flag=lambda: self.stop_requested)
        return best




class Ui_SLMcontroller(object):
    def setupUi(self, SLMcontroller):



        # Setup the SLM class
        self.cal = SLMcalibration()
        self.cal.init_SLM()


        #Setup the VISA connection module
        self.laser  = VISA_connection.LaserController()
        self.laser.init()
        self.laser.setup()

        # Thorlabs ELL6B filter mount is not connected until the user clicks "Connect"
        self.ell = None

        # Minimizer worker thread
        self.thread = None

        # Images currently shown on the canvas, used for the hover readout: {axes: (data, label)}
        self.hover_images = {}

        # Live correction: the camera is connected only when the user clicks "Connect camera"
        self.cam_connected = False
        self.cam_thread = None
        self.cam_worker = None
        self.corrector = None
        self.registration = None
        self.shown_psi = None          # wanted pattern of what is on the SLM now (for the live view)
        self.live_plot = None          # handles of the live view images
        self._live_target = None
        self._live_target_key = None
        latest_reg = os.path.join(LIVE_CORRECTION_FOLDER, 'registration_latest.npz')
        if os.path.isfile(latest_reg):
            try:
                self.registration = lc.Registration.load(latest_reg)
            except Exception as e:
                print(f'Could not load the last registration: {e}')



        SLMcontroller.setObjectName("SLMcontroller")
        SLMcontroller.resize(1500, 900)

        # The window is split into tabs. Every tab has its controls on the left (scrollable)
        # and its own plot on the right, so the sections don't have to share one column.
        self.tabs = QtWidgets.QTabWidget(SLMcontroller)
        self.centralwidget = self.tabs
        self.centralwidget.setObjectName("centralwidget")

        self.patternControls, self.patternTabLayout, self.figure, self.canvas = self.makeTab("Pattern")
        self.cameraControls, self.cameraTabLayout, self.cam_figure, self.cam_canvas = self.makeTab("Camera && correction")
        self.illumControls, self.illumTabLayout, _, _ = self.makeTab("Illumination", with_plot=False)

        # Widgets below are created with this parent and moved to their tab when added to its layout
        self.controlsWidget = self.patternControls




        ######################## MINIMIZER ########################

        # Create the minimizer label (outside the frame)
        self.minimize_label = QtWidgets.QLabel(self.controlsWidget)
        self.minimize_label.setObjectName("minimize_label")
        self.patternTabLayout.addWidget(self.minimize_label)

        # Create the frame for the minimizer
        self.minimizeFrame = QFrame(self.controlsWidget)
        self.minimizeFrame.setFrameShape(QFrame.StyledPanel)
        self.minimizeFrame.setFrameShadow(QFrame.Sunken)
        self.minimizeFrame.setStyleSheet(FRAME_STYLE)
        self.minimizeLayout = QtWidgets.QVBoxLayout(self.minimizeFrame)

        folder_icon = SLMcontroller.style().standardIcon(QStyle.SP_DirOpenIcon)

        # --- Wanted pattern row ---
        self.patternLayout = QtWidgets.QHBoxLayout()
        self.browseButton = QtWidgets.QPushButton(self.minimizeFrame)
        self.browseButton.setIcon(folder_icon)
        self.browseButton.setMaximumWidth(40)
        self.browseButton.clicked.connect(self.browse_pattern_directory)
        self.patternLayout.addWidget(self.browseButton)
        self.fileLine = QLineEdit(self.minimizeFrame)
        self.fileLine.setObjectName("fileLine")
        self.patternLayout.addWidget(self.fileLine)
        self.minimizeLayout.addLayout(self.patternLayout)

        # --- Calibration file row ---
        self.calibrationLayout = QtWidgets.QHBoxLayout()
        self.loadCalibration = QtWidgets.QPushButton(self.minimizeFrame)
        self.loadCalibration.setIcon(folder_icon)
        self.loadCalibration.setMaximumWidth(40)
        self.loadCalibration.clicked.connect(self.browse_calibration_directory)
        self.calibrationLayout.addWidget(self.loadCalibration)
        self.calibrationLine = QLineEdit(self.minimizeFrame)
        self.calibrationLine.setObjectName("calibrationLine")
        self.calibrationLayout.addWidget(self.calibrationLine)
        self.minimizeLayout.addLayout(self.calibrationLayout)

        # --- All the settings for the minimizer ---
        self.settingsLayout = QtWidgets.QGridLayout()

        self.minBitLabel = QtWidgets.QLabel("Min bit", self.minimizeFrame)
        self.settingsLayout.addWidget(self.minBitLabel, 0, 0)
        self.minBit = QLineEdit(self.minimizeFrame)
        self.minBit.setMaximumWidth(60)
        #Determine the type in the line and also biggest and smallest values available. Also default.
        self.minBit.editingFinished.connect(lambda: self.save_value_and_clear_focus(self.minBit, dtype=int, min_value=0, max_value=1023, default_value=DEFAULT_VALUES['min_bit']))
        self.settingsLayout.addWidget(self.minBit, 0, 1)

        self.maxBitLabel = QtWidgets.QLabel("Max bit", self.minimizeFrame)
        self.settingsLayout.addWidget(self.maxBitLabel, 1, 0)
        self.maxBit = QLineEdit(self.minimizeFrame)
        self.maxBit.setMaximumWidth(60)
        self.maxBit.editingFinished.connect(lambda: self.save_value_and_clear_focus(self.maxBit, dtype=int, min_value=0, max_value=1023, default_value=DEFAULT_VALUES['max_bit']))
        self.settingsLayout.addWidget(self.maxBit, 1, 1)

        self.minAngleLabel = QtWidgets.QLabel("Min angle (deg)", self.minimizeFrame)
        self.settingsLayout.addWidget(self.minAngleLabel, 0, 2)
        self.minAngle = QLineEdit(self.minimizeFrame)
        self.minAngle.setMaximumWidth(60)
        self.minAngle.editingFinished.connect(lambda: self.save_value_and_clear_focus(self.minAngle, dtype=float, min_value=0, max_value=np.inf, default_value=DEFAULT_VALUES['min_angle']))
        self.settingsLayout.addWidget(self.minAngle, 0, 3)

        self.maxAngleLabel = QtWidgets.QLabel("Max angle (deg)", self.minimizeFrame)
        self.settingsLayout.addWidget(self.maxAngleLabel, 1, 2)
        self.maxAngle = QLineEdit(self.minimizeFrame)
        self.maxAngle.setMaximumWidth(60)
        self.maxAngle.editingFinished.connect(lambda: self.save_value_and_clear_focus(self.maxAngle, dtype=float, min_value=0, max_value=np.inf, default_value=DEFAULT_VALUES['max_angle']))
        self.settingsLayout.addWidget(self.maxAngle, 1, 3)

        self.lambdaLabel = QtWidgets.QLabel(self.minimizeFrame)
        self.lambdaLabel.setTextFormat(QtCore.Qt.RichText)
        self.settingsLayout.addWidget(self.lambdaLabel, 0, 4)
        self.lambdaLine = QLineEdit(self.minimizeFrame)
        self.lambdaLine.setMaximumWidth(60)
        self.lambdaLine.editingFinished.connect(lambda: self.save_value_and_clear_focus(self.lambdaLine, dtype=float, min_value=0, max_value=np.inf, default_value=DEFAULT_VALUES['lamb']))
        self.settingsLayout.addWidget(self.lambdaLine, 0, 5)

        self.minimizeLayout.addLayout(self.settingsLayout)

        # --- Save folder row ---
        self.saveFolderLayout = QtWidgets.QHBoxLayout()
        self.chooseFolderButton = QtWidgets.QPushButton(self.minimizeFrame)
        self.chooseFolderButton.setIcon(folder_icon)
        self.chooseFolderButton.setMaximumWidth(40)
        self.chooseFolderButton.clicked.connect(self.browse_save_directory)
        self.saveFolderLayout.addWidget(self.chooseFolderButton)
        self.saveFolderLabel = QtWidgets.QLabel(self.minimizeFrame)
        self.saveFolderLabel.setObjectName("saveFolderLabel")
        self.saveFolderLayout.addWidget(self.saveFolderLabel)
        self.minimizeLayout.addLayout(self.saveFolderLayout)

        # --- Name + run row ---
        self.runLayout = QtWidgets.QHBoxLayout()
        self.nameOptimized = QLineEdit(self.minimizeFrame)
        self.nameOptimized.setObjectName("nameOptimized")
        # Remove the suffix if the user typed one
        self.nameOptimized.editingFinished.connect(self.remove_suffix)
        self.runLayout.addWidget(self.nameOptimized)
        self.runButton = QtWidgets.QPushButton("Minimize", self.minimizeFrame)
        self.runButton.setIcon(SLMcontroller.style().standardIcon(QStyle.SP_MediaPlay))
        self.runButton.clicked.connect(self.on_run_button_clicked)
        self.runLayout.addWidget(self.runButton)
        self.minimizeLayout.addLayout(self.runLayout)

        # Progress bar under the run button
        self.progressBar = QtWidgets.QProgressBar(self.minimizeFrame)
        self.progressBar.setObjectName("progressBar")
        self.progressBar.setRange(0, 100)  # The progress bar will go from 0 to 100
        self.progressBar.setValue(0)
        self.progressBar.setVisible(False)  # Make the progress bar invisible initially
        self.progressBar.setTextVisible(True)
        self.minimizeLayout.addWidget(self.progressBar)

        self.patternTabLayout.addWidget(self.minimizeFrame)




        ######################## SLM PATTERN FILE ########################

        # Create the file selection label (outside the frame)
        self.file_selection_label = QtWidgets.QLabel(self.controlsWidget)
        self.file_selection_label.setObjectName("file_selection_label")
        self.patternTabLayout.addWidget(self.file_selection_label)

        # Create the frame for the file selection section
        self.fileSelectionFrame = QFrame(self.controlsWidget)
        self.fileSelectionFrame.setFrameShape(QFrame.StyledPanel)
        self.fileSelectionFrame.setFrameShadow(QFrame.Sunken)
        self.fileSelectionFrame.setLineWidth(3)
        self.fileSelectionFrame.setStyleSheet(FRAME_STYLE)
        self.fileSelectionLayout = QtWidgets.QHBoxLayout(self.fileSelectionFrame)

        # ComboBox for file selection
        self.comboBox = QtWidgets.QComboBox(self.fileSelectionFrame)
        self.comboBox.setObjectName("comboBox")
        self.loadFilesToComboBox()  # Load files into the comboBox
        self.fileSelectionLayout.addWidget(self.comboBox)

        # Refresh button with an icon
        self.pushButton_2 = QtWidgets.QPushButton(self.fileSelectionFrame)
        self.pushButton_2.setText("")
        self.pushButton_2.setIcon(SLMcontroller.style().standardIcon(QStyle.SP_BrowserReload))
        self.pushButton_2.setIconSize(QtCore.QSize(24, 24))
        self.pushButton_2.clicked.connect(self.loadFilesToComboBox)
        self.fileSelectionLayout.addWidget(self.pushButton_2)

        # Show button
        self.pushButton = QtWidgets.QPushButton("Show", self.fileSelectionFrame)
        self.pushButton.setObjectName("load_button")
        self.pushButton.clicked.connect(self.loadSelectedFile)
        self.fileSelectionLayout.addWidget(self.pushButton)

        self.patternTabLayout.addWidget(self.fileSelectionFrame)




        ######################## LIVE CORRECTION ########################

        self.controlsWidget = self.cameraControls

        self.camera_label = self.sectionLabel("Polarization camera")
        self.cameraTabLayout.addWidget(self.camera_label)
        self.cameraFrame, self.cameraBoxLayout = self.sectionFrame()
        self.cameraTabLayout.addWidget(self.cameraFrame)

        self.registration_label = self.sectionLabel("Registration (where the SLM is on the camera)")
        self.cameraTabLayout.addWidget(self.registration_label)
        self.registrationFrame, self.registrationBoxLayout = self.sectionFrame()
        self.cameraTabLayout.addWidget(self.registrationFrame)

        self.correction_label = QtWidgets.QLabel(self.controlsWidget)
        self.correction_label.setObjectName("correction_label")
        self.cameraTabLayout.addWidget(self.correction_label)

        self.correctionFrame = QFrame(self.controlsWidget)
        self.correctionFrame.setFrameShape(QFrame.StyledPanel)
        self.correctionFrame.setFrameShadow(QFrame.Sunken)
        self.correctionFrame.setStyleSheet(FRAME_STYLE)
        self.correctionLayout = QtWidgets.QVBoxLayout(self.correctionFrame)

        # --- Camera row: connect, exposure, frames, snapshot ---
        self.cameraLayout = QtWidgets.QHBoxLayout()
        self.cam_connect_button = QtWidgets.QPushButton("Connect camera", self.correctionFrame)
        self.cam_connect_button.clicked.connect(self.connectCamera)
        self.cameraLayout.addWidget(self.cam_connect_button)
        self.cameraLayout.addWidget(QtWidgets.QLabel("Exposure", self.correctionFrame))
        self.exposureSpin = QtWidgets.QDoubleSpinBox(self.correctionFrame)
        self.exposureSpin.setRange(0.01, 30000)
        self.exposureSpin.setDecimals(2)
        self.exposureSpin.setValue(CORRECTION_DEFAULTS['exposure_ms'])
        self.exposureSpin.setSuffix(" ms")
        self.exposureSpin.editingFinished.connect(self.setCameraExposure)
        self.cameraLayout.addWidget(self.exposureSpin)
        self.cameraLayout.addWidget(QtWidgets.QLabel("Frames", self.correctionFrame))
        self.nAverageSpin = QtWidgets.QSpinBox(self.correctionFrame)
        self.nAverageSpin.setRange(1, 20)
        self.nAverageSpin.setValue(CORRECTION_DEFAULTS['n_average'])
        self.cameraLayout.addWidget(self.nAverageSpin)
        self.snapshot_button = QtWidgets.QPushButton("Snapshot", self.correctionFrame)
        self.snapshot_button.setToolTip("Take one camera image of what is on the SLM now and plot the polarization angle and intensity")
        self.snapshot_button.clicked.connect(self.takeSnapshot)
        self.cameraBoxLayout.addLayout(self.cameraLayout)

        # --- Live view row ---
        self.liveLayout = QtWidgets.QHBoxLayout()
        self.live_button = QtWidgets.QPushButton("Live view", self.correctionFrame)
        self.live_button.setIcon(SLMcontroller.style().standardIcon(QStyle.SP_MediaPlay))
        self.live_button.setToolTip("Continuously show the polarization angle (AoLP) the camera sees, next to the wanted pattern on the SLM "
                                    "and their difference. Keeps running when you press Show in the Pattern tab.")
        self.live_button.clicked.connect(self.toggleLive)
        self.liveLayout.addWidget(self.live_button)
        self.liveLayout.addWidget(self.snapshot_button)
        self.live_status = QtWidgets.QLabel("", self.correctionFrame)
        self.liveLayout.addWidget(self.live_status, stretch=1)
        self.cameraBoxLayout.addLayout(self.liveLayout)

        # --- Registration row ---
        self.registrationLayout = QtWidgets.QHBoxLayout()
        self.register_button = QtWidgets.QPushButton("Register SLM → camera", self.correctionFrame)
        self.register_button.setToolTip("Show test patterns on the SLM and measure where every SLM pixel is on the camera (~20 s)")
        self.register_button.clicked.connect(self.startRegistration)
        self.registrationLayout.addWidget(self.register_button)
        self.registration_status = QtWidgets.QLabel(self.correctionFrame)
        self.registration_status.setWordWrap(True)
        self.registrationLayout.addWidget(self.registration_status, stretch=1)
        self.registrationBoxLayout.addLayout(self.registrationLayout)

        # --- Loop settings ---
        self.corrSettingsLayout = QtWidgets.QGridLayout()
        self.gainSpin = QtWidgets.QDoubleSpinBox(self.correctionFrame)
        self.gainSpin.setRange(0.05, 1.0); self.gainSpin.setSingleStep(0.05); self.gainSpin.setValue(CORRECTION_DEFAULTS['gain'])
        self.gainSpin.setToolTip("Fraction of the measured error corrected per iteration (lower = slower but more stable)")
        self.iterSpin = QtWidgets.QSpinBox(self.correctionFrame)
        self.iterSpin.setRange(1, 100); self.iterSpin.setValue(CORRECTION_DEFAULTS['iterations'])
        self.iterSpin.setToolTip("Maximum number of iterations (it stops earlier when the error stops improving)")
        self.sigmaSpin = QtWidgets.QDoubleSpinBox(self.correctionFrame)
        self.sigmaSpin.setRange(0.0, 20.0); self.sigmaSpin.setSingleStep(0.5); self.sigmaSpin.setValue(CORRECTION_DEFAULTS['sigma'])
        self.sigmaSpin.setToolTip("Smoothing of the error map, in camera superpixels (1 superpixel ~ 1.8 SLM pixels)")
        self.edgeSpin = QtWidgets.QDoubleSpinBox(self.correctionFrame)
        self.edgeSpin.setRange(0.0, 90.0); self.edgeSpin.setValue(CORRECTION_DEFAULTS['edge_threshold'])
        self.edgeSpin.setToolTip("Where the wanted angle changes faster than this (deg per superpixel), the measured error is "
                                 "mostly optical blur and is not used - the correction there is filled in from around. 0 = off")
        for k, (label, w) in enumerate([("Gain", self.gainSpin), ("Max iterations", self.iterSpin),
                                        ("Smoothing σ", self.sigmaSpin), ("Edge limit (deg/px)", self.edgeSpin)]):
            self.corrSettingsLayout.addWidget(QtWidgets.QLabel(label, self.correctionFrame), k // 2, 2 * (k % 2))
            self.corrSettingsLayout.addWidget(w, k // 2, 2 * (k % 2) + 1)
        self.correctionLayout.addLayout(self.corrSettingsLayout)

        # --- Start / stop row ---
        self.corrRunLayout = QtWidgets.QHBoxLayout()
        self.correct_button = QtWidgets.QPushButton("Correct selected pattern", self.correctionFrame)
        self.correct_button.setIcon(SLMcontroller.style().standardIcon(QStyle.SP_MediaPlay))
        self.correct_button.setToolTip("Start from the pattern selected in the SLM pattern list and correct it with the camera")
        self.correct_button.clicked.connect(self.startCorrection)
        self.corrRunLayout.addWidget(self.correct_button)
        self.stop_correction_button = QtWidgets.QPushButton("Stop", self.correctionFrame)
        self.stop_correction_button.setIcon(SLMcontroller.style().standardIcon(QStyle.SP_MediaStop))
        self.stop_correction_button.clicked.connect(self.stopCorrection)
        self.corrRunLayout.addWidget(self.stop_correction_button)
        self.correctionLayout.addLayout(self.corrRunLayout)

        # --- Log ---
        self.corr_log = QtWidgets.QPlainTextEdit(self.correctionFrame)
        self.corr_log.setReadOnly(True)
        self.corr_log.setMaximumHeight(110)
        self.corr_log.setStyleSheet("QPlainTextEdit { background-color: rgb(30, 30, 30); color: rgb(200, 200, 200); font-family: Consolas, monospace; font-size: 9pt; }")
        self.correctionLayout.addWidget(self.corr_log)

        self.cameraTabLayout.addWidget(self.correctionFrame)
        self.updateCorrectionControls()

        self.controlsWidget = self.illumControls




        ######################## LED DIODE ########################

        # Create the label for the diode frame (outside the frame)
        self.laser_label = QtWidgets.QLabel(self.controlsWidget)
        self.laser_label.setObjectName("laser_label")
        self.illumTabLayout.addWidget(self.laser_label)

        # Create a frame for laser control (spinbox, slider, buttons)
        self.laserControlFrame = QFrame(self.controlsWidget)
        self.laserControlFrame.setFrameShape(QFrame.StyledPanel)
        self.laserControlFrame.setFrameShadow(QFrame.Sunken)
        self.laserControlFrame.setLineWidth(2)
        self.laserControlFrame.setStyleSheet(FRAME_STYLE)
        self.laserControlLayout = QtWidgets.QVBoxLayout(self.laserControlFrame)

        # Current label, slider and spinbox (horizontal layout)
        self.currentLayout = QtWidgets.QHBoxLayout()

        self.current_slider_label = QtWidgets.QLabel("Current", self.laserControlFrame)
        self.currentLayout.addWidget(self.current_slider_label)

        self.horizontalSlider = QtWidgets.QSlider(self.laserControlFrame)
        self.horizontalSlider.setOrientation(QtCore.Qt.Horizontal)
        self.horizontalSlider.setMinimum(0)
        self.horizontalSlider.setMaximum(MAX_CURRENT)
        self.horizontalSlider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.horizontalSlider.setTickInterval(100)
        self.currentLayout.addWidget(self.horizontalSlider)

        self.spinBox = QtWidgets.QSpinBox(self.laserControlFrame)
        self.spinBox.setMaximum(MAX_CURRENT)
        self.spinBox.setSingleStep(50)
        self.spinBox.setObjectName("spinBox")
        self.spinBox.setSuffix(" mA")
        self.spinBox.setMinimumWidth(100)

        #When a value is changed in the spinbox or in the slider, the current is changed
        self.spinBox.valueChanged.connect(self.sendCurrentToInstrument)
        self.horizontalSlider.valueChanged.connect(self.sendCurrentToInstrument)

        self.currentLayout.addWidget(self.spinBox)
        self.laserControlLayout.addLayout(self.currentLayout)

        # OFF and ON buttons (second line)
        self.buttonLayout = QtWidgets.QHBoxLayout()

        self.OFF_button = QtWidgets.QPushButton("OFF", self.laserControlFrame)
        self.OFF_button.setStyleSheet("background-color:rgb(255, 0, 0); color: white;")
        self.OFF_button.clicked.connect(self.turnOffLaser)
        self.buttonLayout.addWidget(self.OFF_button)

        self.ON_button = QtWidgets.QPushButton("ON", self.laserControlFrame)
        self.ON_button.setStyleSheet("background-color: rgb(85, 170, 0); color: white;")
        self.ON_button.clicked.connect(self.turnOnLaser)
        self.buttonLayout.addWidget(self.ON_button)

        self.laserControlLayout.addLayout(self.buttonLayout)

        self.laserControlLayout.addSpacing(20)

        # Timed Illumination row
        self.timed_illumination_layout = QtWidgets.QHBoxLayout()

        self.timed_illumination_label = QtWidgets.QLabel("Timed Illumination:", self.laserControlFrame)
        self.timed_illumination_layout.addWidget(self.timed_illumination_label)

        self.timed_illumination_spinbox = QtWidgets.QSpinBox(self.laserControlFrame)
        self.timed_illumination_spinbox.setRange(0, 5000)
        self.timed_illumination_spinbox.setValue(300)
        self.timed_illumination_spinbox.setSuffix(" s")
        self.timed_illumination_layout.addWidget(self.timed_illumination_spinbox)

        self.TIMED_button = QtWidgets.QPushButton("SET TIMER", self.laserControlFrame)
        self.TIMED_button.clicked.connect(self.askForDuration)
        self.TIMED_button.setStyleSheet("background-color: rgb(255, 170, 0); color: white;")
        self.timed_illumination_layout.addWidget(self.TIMED_button)

        self.laserControlLayout.addLayout(self.timed_illumination_layout)

        self.illumTabLayout.addWidget(self.laserControlFrame)




        ######################## ELLIPTEC ########################

        # Create the label for the Elliptec frame (outside the frame)
        self.elliptec_label = QtWidgets.QLabel(self.controlsWidget)
        self.elliptec_label.setObjectName("elliptec_label")
        self.illumTabLayout.addWidget(self.elliptec_label)

        # Create a frame for the Elliptec connection controls
        self.elliptecFrame = QFrame(self.controlsWidget)
        self.elliptecFrame.setFrameShape(QFrame.StyledPanel)
        self.elliptecFrame.setFrameShadow(QFrame.Sunken)
        self.elliptecFrame.setLineWidth(2)
        self.elliptecFrame.setStyleSheet(FRAME_STYLE)

        # Overall (vertical) layout for the Elliptec frame: COM row, log, position row
        self.elliptecFrameLayout = QtWidgets.QVBoxLayout(self.elliptecFrame)

        # --- COM port / connect row ---
        self.elliptecLayout = QtWidgets.QHBoxLayout()

        self.ell_com_label = QtWidgets.QLabel("COM port:", self.elliptecFrame)
        self.elliptecLayout.addWidget(self.ell_com_label)

        # COM port entry (leave blank to auto-detect)
        self.ell_com_edit = QLineEdit(self.elliptecFrame)
        self.ell_com_edit.setObjectName("ell_com_edit")
        self.ell_com_edit.setPlaceholderText("e.g. COM5 (blank = auto)")
        self.ell_com_edit.setMaximumWidth(160)
        self.elliptecLayout.addWidget(self.ell_com_edit)

        self.ell_connect_button = QtWidgets.QPushButton("Connect", self.elliptecFrame)
        self.ell_connect_button.setObjectName("ell_connect_button")
        self.ell_connect_button.clicked.connect(self.connectElliptec)
        self.elliptecLayout.addWidget(self.ell_connect_button)

        self.ell_status_label = QtWidgets.QLabel(self.elliptecFrame)
        self.ell_status_label.setObjectName("ell_status_label")
        self.ell_status_label.setMinimumWidth(160)
        self.elliptecLayout.addWidget(self.ell_status_label)

        self.elliptecFrameLayout.addLayout(self.elliptecLayout)

        # --- Log box, directly under the COM row ---
        self.ell_log = QtWidgets.QPlainTextEdit(self.elliptecFrame)
        self.ell_log.setObjectName("ell_log")
        self.ell_log.setReadOnly(True)
        self.ell_log.setMaximumHeight(90)
        self.ell_log.setStyleSheet("QPlainTextEdit { background-color: rgb(30, 30, 30); color: rgb(200, 200, 200); font-family: Consolas, monospace; font-size: 9pt; }")
        self.elliptecFrameLayout.addWidget(self.ell_log)

        # --- Position control row ---
        self.elliptecPositionLayout = QtWidgets.QHBoxLayout()

        self.ell_pos1_button = QtWidgets.QPushButton("Position 1 (Home)", self.elliptecFrame)
        self.ell_pos1_button.setObjectName("ell_pos1_button")
        self.ell_pos1_button.clicked.connect(lambda: self.moveElliptecToPosition(1))
        self.elliptecPositionLayout.addWidget(self.ell_pos1_button)

        self.ell_pos2_button = QtWidgets.QPushButton("Position 2", self.elliptecFrame)
        self.ell_pos2_button.setObjectName("ell_pos2_button")
        self.ell_pos2_button.clicked.connect(lambda: self.moveElliptecToPosition(2))
        self.elliptecPositionLayout.addWidget(self.ell_pos2_button)

        self.ell_position_label = QtWidgets.QLabel("Position: --", self.elliptecFrame)
        self.ell_position_label.setObjectName("ell_position_label")
        self.elliptecPositionLayout.addWidget(self.ell_position_label)

        self.elliptecFrameLayout.addLayout(self.elliptecPositionLayout)

        # Initialize as disconnected (also disables the position buttons)
        self.setElliptecStatus(connected=False)

        self.illumTabLayout.addWidget(self.elliptecFrame)

        # Push all the sections to the top
        self.patternTabLayout.addStretch(1)
        self.cameraTabLayout.addStretch(1)
        self.illumTabLayout.addStretch(1)




        SLMcontroller.setCentralWidget(self.centralwidget)

        # Status bar
        self.statusbar = QtWidgets.QStatusBar(SLMcontroller)
        self.statusbar.setObjectName("statusbar")
        SLMcontroller.setStatusBar(self.statusbar)



        #Connection between the spinbox and the slider
        self.retranslateUi(SLMcontroller)
        self.horizontalSlider.valueChanged['int'].connect(self.spinBox.setValue)  # type: ignore
        self.spinBox.valueChanged['int'].connect(self.horizontalSlider.setValue)  # type: ignore
        QtCore.QMetaObject.connectSlotsByName(SLMcontroller)


        #Get the current current of the controller and set it to that value.
        self.spinBox.setValue(int(float(self.laser.get_current().replace('\n',''))*1000.)) #Set current value of current from the controller (if you meddled with it before)



        # Timer for countdown
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.updateCountdown)


    def makeTab(self, title, with_plot=True):
        """A tab with a scrollable column of controls on the left and (optionally) its own plot on the right."""
        page = QtWidgets.QWidget()
        hlayout = QtWidgets.QHBoxLayout(page)
        controls = QtWidgets.QWidget()
        vlayout = QtWidgets.QVBoxLayout(controls)
        vlayout.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea(page)
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumWidth(560)
        scroll.setMaximumWidth(600)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        hlayout.addWidget(scroll)
        figure = canvas = None
        if with_plot:
            figure = Figure()
            canvas = FigureCanvas(figure)
            canvas.mpl_connect("motion_notify_event", self.on_motion)
            hlayout.addWidget(canvas, stretch=1)
        else:
            hlayout.addStretch(1)
        self.tabs.addTab(page, title)
        return controls, vlayout, figure, canvas

    def sectionLabel(self, text):
        label = QtWidgets.QLabel(f"<html><head/><body><p align=\"center\"><span style=\" font-weight:600;\">{text}</span></p></body></html>", self.controlsWidget)
        return label

    def sectionFrame(self):
        frame = QFrame(self.controlsWidget)
        frame.setFrameShape(QFrame.StyledPanel)
        frame.setFrameShadow(QFrame.Sunken)
        frame.setStyleSheet(FRAME_STYLE)
        return frame, QtWidgets.QVBoxLayout(frame)

    def retranslateUi(self, SLMcontroller):
        _translate = QtCore.QCoreApplication.translate
        SLMcontroller.setWindowTitle(_translate("SLMcontroller", "SLM controller"))
        self.minimize_label.setText(_translate("SLMcontroller", "<html><head/><body><p align=\"center\"><span style=\" font-weight:600;\">Minimize pattern</span></p></body></html>"))
        self.file_selection_label.setText(_translate("SLMcontroller", "<html><head/><body><p align=\"center\"><span style=\" font-weight:600;\">SLM pattern file</span></p></body></html>"))
        self.correction_label.setText(_translate("SLMcontroller", "<html><head/><body><p align=\"center\"><span style=\" font-weight:600;\">Live correction</span></p></body></html>"))
        self.laser_label.setText(_translate("SLMcontroller", "<html><head/><body><p align=\"center\"><span style=\" font-weight:600;\">LED diode controller</span></p></body></html>"))
        self.elliptec_label.setText(_translate("SLMcontroller", "<html><head/><body><p align=\"center\"><span style=\" font-weight:600;\">Thorlabs Elliptec (ELL6B) filter mount</span></p></body></html>"))
        self.OFF_button.setText(_translate("SLMcontroller", "OFF"))
        self.TIMED_button.setText(_translate("SLMcontroller", "SET TIMED"))
        self.ON_button.setText(_translate("SLMcontroller", "ON"))
        self.pushButton.setText(_translate("SLMcontroller", "Show"))

        self.fileLine.setPlaceholderText(_translate("SLMcontroller", "Select the pattern you want to calculate for the SLM..."))
        self.calibrationLine.setPlaceholderText(_translate("SLMcontroller", "Select your calibration file."))
        self.minBit.setText(_translate("SLMcontroller", f"{DEFAULT_VALUES['min_bit']}"))
        self.maxBit.setText(_translate("SLMcontroller", f"{DEFAULT_VALUES['max_bit']}"))
        self.minAngle.setText(_translate("SLMcontroller", f"{DEFAULT_VALUES['min_angle']}"))
        self.maxAngle.setText(_translate("SLMcontroller", f"{DEFAULT_VALUES['max_angle']}"))
        self.lambdaLabel.setText(_translate("SLMcontroller", "<html><head/><body><p align=\"center\"><span style=\" font-weight:600;\">λ</span></p></body></html>"))
        self.lambdaLine.setText(_translate("SLMcontroller", f"{DEFAULT_VALUES['lamb']}"))
        self.saveFolderLabel.setText(_translate("SLMcontroller", f"{OPTIMIZED_STRUCTURES_FOLDER}"))
        self.nameOptimized.setPlaceholderText(_translate("SLMcontroller", "Optimized pattern name (without .npz)"))




    ######################## PLOTTING ########################

    def clearFigure(self, figure):
        """Clear one of the figures and forget its hover images."""
        figure.clear()
        self.hover_images = {ax: v for ax, v in self.hover_images.items() if ax.figure is not figure}
        if figure is self.cam_figure:
            self.live_plot = None   # the live view has to set up its axes again

    def plotImages(self, images, figure=None, canvas=None):
        """Plots a list of (data, title, label, vmin, vmax, cmap) next to each other (default: the Pattern tab)."""
        figure = figure or self.figure
        canvas = canvas or self.canvas
        self.clearFigure(figure)

        for i, (data, title, label, vmin, vmax, cmap) in enumerate(images):
            ax = figure.add_subplot(1, len(images), i + 1)
            im = ax.imshow(data, vmin=vmin, vmax=vmax, cmap=cmap)
            cbar = figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(label, rotation=270, labelpad=15, fontsize=12)
            cbar.ax.tick_params(labelsize=12)
            ax.tick_params(axis='both', which='major', labelsize=12)
            ax.set_title(title, fontsize=16)
            self.hover_images[ax] = (data, label)

        figure.tight_layout()
        canvas.draw()  # Update the canvas

    def plotGraph(self):
        """Plots the wanted pattern (psi data)."""
        self.plotImages([(self.psi_data, "Wanted pattern", "Angle of the polarization", 0, 360, None)])

    def on_motion(self, event):
        """Shows the value under the cursor in the status bar."""
        if event.inaxes in self.hover_images and event.xdata is not None:
            data, label = self.hover_images[event.inaxes]
            x, y = int(event.xdata + 0.5), int(event.ydata + 0.5)  # Get the cursor's data coordinates
            if 0 <= x < data.shape[1] and 0 <= y < data.shape[0]:  # Check bounds
                self.statusbar.setStyleSheet("QStatusBar { font-weight: bold; color: red; font-size: 12pt; }")
                self.statusbar.showMessage(f"{label} : {data[y, x]:.2f}")
                return

        # Clear the status bar if out of bounds
        self.statusbar.clearMessage()




    ######################## SLM PATTERN FILE ########################

    def loadFilesToComboBox(self):
        self.current_directory = OPTIMIZED_STRUCTURES_FOLDER
        try:
            files = os.listdir(self.current_directory)
            files = [f for f in files if os.path.isfile(os.path.join(self.current_directory, f))]
        except OSError:
            print("Directory not found!")
            return

        # Add files to the comboBox
        self.comboBox.clear()
        self.comboBox.addItems(files)

    def loadSelectedFile(self):
        selected_file = self.comboBox.currentText()
        if selected_file:
            full_path = os.path.join(self.current_directory, selected_file)
            print(f"Selected file: {full_path}")

            # Load the optimized bits
            optdata = np.load(full_path)
            optbits = optdata['optimal_bits']

            self.psi_data = optdata['psi_wanted']

            rgbimg = self.cal.convert_to_RGB(optbits).astype(dtype=np.int8)[: ,:, :]
            # Update the SLM screen
            self.cal.slm.updateArray(rgbimg)
            self.shown_psi = self.psi_data   # the live view compares the camera with this

            # Update the plot
            self.plotGraph()

        else:
            QtWidgets.QMessageBox.warning(None, "No File Selected", "Please select a file from the dropdown.")




    ######################## MINIMIZER ########################

    def browse_pattern_directory(self):
        # Open the file selection dialog with a filter for .npy files
        file, _ = QtWidgets.QFileDialog.getOpenFileName(
            None,
            "Select a .npy File",
            PATTERNS_FOLDER,
            "Numpy Files (*.npy);;All Files (*)"
        )

        if file:
            # If a file is selected, update the lineEdit to show the file path
            self.fileLine.setText(file)
            print(f"\n Selected file: {file}")

            # Name the optimized structure like the pattern (you can still change it before minimizing)
            self.nameOptimized.setText(Path(file).stem)

            #Plot the selected file
            self.plotImages([(np.load(file), "Chosen pattern", "Angle of the polarization", 0, 360, 'plasma')])

        else:
            print("No file selected")

    def browse_calibration_directory(self):
        # Open the file selection dialog with a filter for .npz files
        file, _ = QtWidgets.QFileDialog.getOpenFileName(
            None,
            "Select a calibration info file",
            CALIBRATION_FOLDER,
            "NPZ Files (*.npz);;All Files (*)"
        )

        if file:
            # If a file is selected, update the calibration line
            self.calibrationLine.setText(file)
            print(f"\n Selected file: {file}")
        else:
            print("No file selected")

    def browse_save_directory(self):
        # Open the directory selection dialog with the default folder
        directory = QtWidgets.QFileDialog.getExistingDirectory(None, "Select Directory", OPTIMIZED_STRUCTURES_FOLDER)

        if directory:
            self.saveFolderLabel.setText(directory)
            print(f"\n Selected directory: {directory}")
        else:
            print("No directory selected")

    def remove_suffix(self):
        text = self.nameOptimized.text()

        if '.' in text:
           # Split the string at the dot and take everything except the last part
           text = '.'.join(text.split('.')[:-1])

        self.nameOptimized.clearFocus()
        self.nameOptimized.setText(text)
        print(f"\n Save file name:  {text}")

    def save_value_and_clear_focus(self, line, dtype=float, min_value=None, max_value=None, default_value=None):
        """Save the value, clear focus, and validate dtype with min/max constraints."""
        text = line.text()

        try:
            # If the dtype is int and you accidentally put in float, it can convert it to int, so you dont have an error.
            value = dtype(float(text))

            # Check min/max constraints
            if min_value is not None and value < min_value:
                raise ValueError(f"Value must be greater than or equal to {min_value}.")
            if max_value is not None and value > max_value:
                raise ValueError(f"Value must be less than or equal to {max_value}.")

            print(f"\n Saved Value: {value}")
            line.setText(str(value))

        except (ValueError, TypeError) as e:
            # If there was an error (invalid type or out of bounds), set the default value
            if default_value is not None:
                value = default_value
                self.show_error("Invalid input", f'Invalid input - out of range or wrong dtype. Enter the value of type {dtype} in the range [{min_value}, {max_value}]. Reverting to default value: {value}' )
                line.setText(str(value))

        line.clearFocus()

    def show_error(self, title, message):
        """Show an error dialog with the provided title and message."""
        QMessageBox.critical(None, title, message)

    def on_run_button_clicked(self):

        psi_wanted_loc  = self.fileLine.text()
        calib_info_loc = self.calibrationLine.text()

        # Check the inputs before starting the (long) minimization
        if not os.path.isfile(psi_wanted_loc):
            self.show_error("Invalid input", "Select the pattern (.npy) you want to minimize.")
            return
        if not os.path.isfile(calib_info_loc):
            self.show_error("Invalid input", "Select the calibration info file (.npz).")
            return
        if not self.nameOptimized.text().strip():
            self.show_error("Invalid input", "Enter the name of the optimized pattern.")
            return

        try:
            lamb = float(self.lambdaLine.text())
            bit_b = [int(self.minBit.text()), int(self.maxBit.text())]
            phase_b = [float(self.minAngle.text()), float(self.maxAngle.text())]
        except ValueError:
            self.show_error("Invalid input", "One or more inputs are invalid. Please ensure all fields are correctly filled.")
            return

        print("\n ################## VALUES ##################")
        print(f"Psi Wanted Location: {psi_wanted_loc}")
        print(f"Calibration Info Location: {calib_info_loc}")
        print(f"Lambda Value: {lamb}")
        print(f"Bit bounds: {bit_b}")
        print(f"Angle bounds: {phase_b}")
        print("###################################")

        self.worker = Worker(psi_wanted_loc=psi_wanted_loc,
                             calib_info_loc=calib_info_loc,
                             lamb=lamb,
                             bit_b=bit_b,
                             phase_b=phase_b)

        # Run the worker in its own thread, so the rest of the GUI keeps working
        self.thread = QtCore.QThread()
        self.worker.moveToThread(self.thread)

        self.worker.progress_signal.connect(self.update_progress)
        self.worker.finished_signal.connect(self.on_task_finished)
        self.worker.error_signal.connect(self.on_task_error)

        self.thread.started.connect(self.worker.run)
        self.thread.start()

        # Only one minimization at a time
        self.runButton.setEnabled(False)
        self.progressBar.setValue(0)
        self.progressBar.setVisible(True)
        self.statusbar.showMessage("Minimizing...")

    def update_progress(self, value):
        self.progressBar.setValue(value)

    def stop_worker_thread(self):
        """Stop the worker thread and reset the minimizer controls."""
        self.thread.quit()
        self.thread.wait()
        self.thread = None

        self.progressBar.setVisible(False)
        self.runButton.setEnabled(True)

    def on_task_error(self, message):
        self.stop_worker_thread()
        self.statusbar.showMessage("Minimization failed.")
        self.show_error("Minimization error", f"The minimization failed:\n{message}")

    def on_task_finished(self):
        self.stop_worker_thread()

        self.opt_savepath = Path(self.saveFolderLabel.text())/(self.nameOptimized.text() + '.npz')

        #Save the npz file with the optimal bits to the save location.
        np.savez(self.opt_savepath, psi_wanted=self.worker.psiwanted, optimal_bits = self.worker.result)
        print(f"Task finished. Saved to {self.opt_savepath}")
        self.statusbar.showMessage(f"Saved {self.opt_savepath}")

        # Refresh the pattern dropdown and select the new file, so you can send it to the SLM with "Show"
        self.loadFilesToComboBox()
        if Path(self.opt_savepath).parent == Path(self.current_directory):
            self.comboBox.setCurrentText(self.opt_savepath.name)

        ######## PLOT THE PSI WANTED FILE AND THE OPTIMIZED STRUCTURE #########
        self.plotImages([(self.worker.psiwanted, "Wanted pattern", "Angle of the polarization", 0, 360, 'plasma'),
                         (self.worker.result, "Optimal bits", "Bit", 0, 1023, 'viridis')])

        QMessageBox.information(None, "File Saved", f"The file has been saved at:\n{self.opt_savepath}\n\nIt is selected in the SLM pattern list - press \"Show\" to send it to the SLM.")




    ######################## LIVE CORRECTION ########################

    def logCorrection(self, message):
        """Append a timestamped line to the live correction log (and the console)."""
        print(message)
        self.corr_log.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {message}")
        self.corr_log.verticalScrollBar().setValue(self.corr_log.verticalScrollBar().maximum())

    def updateCorrectionControls(self):
        """Enable/disable the live correction buttons depending on the camera, registration and a running job."""
        live = self.liveRunning()
        busy = self.cam_thread is not None and not live   # snapshot / registration / correction running
        connected = self.cam_connected
        self.cam_connect_button.setText("Disconnect camera" if connected else "Connect camera")
        self.cam_connect_button.setEnabled(not busy)
        self.live_button.setText("Stop live view" if live else "Live view")
        self.live_button.setEnabled(connected and not busy)
        self.snapshot_button.setEnabled(connected and not busy)
        self.register_button.setEnabled(connected and not busy)
        self.correct_button.setEnabled(connected and not busy and self.registration is not None)
        self.stop_correction_button.setEnabled(busy)
        self.pushButton.setEnabled(not busy)   # "Show" would fight with the loop for the SLM
        if self.registration is None:
            self.registration_status.setText("No registration yet - register before correcting.")
        else:
            self.registration_status.setText(self.registration.flips)

    def connectCamera(self):
        """Connect / disconnect the polarization camera."""
        if self.cam_connected:
            self.stopLiveAndWait()
            self.cal.close_camera()
            self.cam_connected = False
            self.logCorrection("Camera disconnected.")
        else:
            try:
                self.statusbar.showMessage("Connecting the camera...")
                QtWidgets.QApplication.processEvents()
                self.cal.init_camera(exposure_time=self.exposureSpin.value() * 1000.)
                self.cam_connected = True
                self.logCorrection(f"Camera connected, exposure {self.cal.exposure_time / 1000.:.2f} ms.")
                self.statusbar.showMessage("Camera connected")
            except Exception as e:
                self.cam_connected = False
                self.statusbar.showMessage("Camera connection failed.")
                self.show_error("Camera error", f"Could not connect the camera:\n{e}")
        self.updateCorrectionControls()

    def setCameraExposure(self):
        if self.liveRunning():
            self.cam_worker.pending_exposure = self.exposureSpin.value() * 1000.
            self.logCorrection(f"Exposure will change to {self.exposureSpin.value():.2f} ms.")
        elif self.cam_connected and self.cam_thread is None:
            us = max(self.exposureSpin.value() * 1000., 7.0)
            self.cal.cam.ExposureTime.SetValue(min(us, self.cal.cam.ExposureTime.GetMax()))
            self.logCorrection(f"Exposure set to {self.cal.exposure_time / 1000.:.2f} ms.")

    def startCameraJob(self, job, **kwargs):
        """Run snapshot / register / correct in a worker thread."""
        self.setCameraExposure()
        hw = lc.Hardware(self.cal, n_average=self.nAverageSpin.value(), settle=1.1)
        self.cam_worker = CameraWorker(job, hw, **kwargs)
        self.cam_thread = QtCore.QThread()
        self.cam_worker.moveToThread(self.cam_thread)
        self.cam_worker.log_signal.connect(self.logCorrection)
        self.cam_worker.image_signal.connect(self.onCameraImage)
        self.cam_worker.finished_signal.connect(self.onCameraFinished)
        self.cam_worker.error_signal.connect(self.onCameraError)
        self.cam_thread.started.connect(self.cam_worker.run)
        self.cam_thread.start()
        self.updateCorrectionControls()

    def stopCameraThread(self):
        job = self.cam_worker.job if self.cam_worker else None
        if self.cam_thread is not None:
            self.cam_thread.quit()
            self.cam_thread.wait()
        self.cam_thread = None
        self.updateCorrectionControls()
        return job

    def takeSnapshot(self):
        self.stopLiveAndWait()
        self.startCameraJob('snapshot')

    def startRegistration(self):
        self.stopLiveAndWait()
        self.shown_psi = None   # the SLM shows the test patterns now
        self.logCorrection("Registration: showing test patterns on the SLM...")
        self.statusbar.showMessage("Registering the SLM on the camera...")
        self.startCameraJob('register', out_folder=LIVE_CORRECTION_FOLDER)

    def startCorrection(self):
        self.stopLiveAndWait()
        selected = self.comboBox.currentText()
        if not selected:
            self.show_error("No pattern", "Select the pattern to correct in the SLM pattern list.")
            return
        path = os.path.join(self.current_directory, selected)
        try:
            data = np.load(path)
            psi_wanted, bits0 = data['psi_wanted'], data['optimal_bits']
            bit_b = (int(self.minBit.text()), int(self.maxBit.text()))
        except Exception as e:
            self.show_error("Invalid pattern", f"Could not read {path}:\n{e}")
            return

        calib = self.calibrationLine.text()
        if os.path.isfile(calib):
            slope = lc.slope_from_calibration(calib, bit_b)
            self.logCorrection(f"Slope {slope:.3f} deg/bit from {os.path.basename(calib)}")
        else:
            slope = lc.DEFAULT_SLOPE
            self.logCorrection(f"No calibration file selected - using the default slope {slope} deg/bit")

        self.statusbar.showMessage("Preparing the correction...")
        QtWidgets.QApplication.processEvents()
        self.corrector = lc.LiveCorrector(psi_wanted, bits0, self.registration, slope=slope,
                                          gain=self.gainSpin.value(), sigma=self.sigmaSpin.value(),
                                          bit_b=bit_b, edge_threshold=self.edgeSpin.value())
        self.correction_source = path
        self.correction_name = os.path.splitext(selected)[0]
        self.correction_run_dir = os.path.join(LIVE_CORRECTION_FOLDER, f"{self.correction_name}_{time.strftime('%Y%m%d_%H%M%S')}")
        self.logCorrection(f"Correcting {selected} (bits {bit_b[0]}-{bit_b[1]}, gain {self.gainSpin.value()}, "
                           f"max {self.iterSpin.value()} iterations). Images: {self.correction_run_dir}")
        self.statusbar.showMessage("Live correction running...")
        self.shown_psi = psi_wanted
        self.startCameraJob('correct', corrector=self.corrector, iterations=self.iterSpin.value(),
                            run_dir=self.correction_run_dir, name=self.correction_name)

    def stopCorrection(self):
        if self.cam_worker is not None and self.cam_worker.job == 'correct':
            self.cam_worker.stop_requested = True
            self.logCorrection("Stopping after this iteration...")

    def liveRunning(self):
        return self.cam_thread is not None and self.cam_worker is not None and self.cam_worker.job == 'live'

    def toggleLive(self):
        if self.liveRunning():
            self.cam_worker.stop_requested = True
            self.live_button.setEnabled(False)
            return
        self.live_plot = None
        self.logCorrection("Live view started.")
        self.startCameraJob('live')

    def stopLiveAndWait(self, timeout=30):
        """Stop the live view (if running) and wait until the camera is free."""
        if not self.liveRunning():
            return
        self.cam_worker.stop_requested = True
        t0 = time.time()
        while self.cam_thread is not None and time.time() - t0 < timeout:
            QtWidgets.QApplication.processEvents()
            time.sleep(0.02)

    def liveTarget(self):
        """(target angle on the camera, SLM area mask) for the pattern on the SLM, or None without a registration."""
        if self.shown_psi is None or self.registration is None:
            return None
        key = (id(self.shown_psi), id(self.registration))
        if key != self._live_target_key:
            self._live_target = lc.target_on_camera(self.shown_psi, self.registration)
            self._live_target_key = key
        return self._live_target

    def updateLive(self, d):
        """Show one live frame: wanted pattern | measured AoLP | difference (updated in place, so it is fast)."""
        psi = d['psi']
        target = self.liveTarget()
        if target is not None:
            target_cam, inside = target
            rows, cols = np.nonzero(inside)
            crop = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
            wanted = np.where(inside, target_cam, np.nan)[crop]
            measured = np.where(inside, psi, np.nan)[crop]
            diff = np.where(inside, lc.wrap180(psi - target_cam), np.nan)[crop]
            core = ndimage.binary_erosion(inside, iterations=3)
            rms = float(np.sqrt(np.nanmean(lc.wrap180(psi - target_cam)[core] ** 2)))
            level = lc.camera_level(d['maxint'], inside)
            layout = ('target', self._live_target_key)
        elif self.shown_psi is not None:
            # no registration: the wanted pattern in SLM pixels (camera convention) next to the full camera image
            wanted = lc.target_camera_angle(self.shown_psi)
            measured, diff, rms = psi, None, None
            level = float(np.nanpercentile(d['maxint'], 99.9))
            layout = ('slm', id(self.shown_psi))
        else:
            wanted, measured, diff, rms = None, psi, None, None
            level = float(np.nanpercentile(d['maxint'], 99.9))
            layout = ('camera', None)

        if self.live_plot is None or self.live_plot['layout'] != layout:
            # set up the axes once; the following frames only replace the data
            self.clearFigure(self.cam_figure)
            panels = []
            if wanted is not None:
                panels.append(('wanted', wanted, "Wanted (on the SLM now)" if diff is not None else "Wanted (SLM pixels, no registration)",
                               "psi (deg)", -90, 90, 'twilight'))
            panels.append(('measured', measured, "Live AoLP", "psi (deg)", -90, 90, 'twilight'))
            if diff is not None:
                panels.append(('diff', diff, "Live − wanted", "difference (deg)", -10, 10, 'RdBu_r'))
            plot = {'layout': layout, 'ims': {}, 'axes': {}}
            for i, (key, data, title, label, vmin, vmax, cmap) in enumerate(panels):
                ax = self.cam_figure.add_subplot(1, len(panels), i + 1)
                im = ax.imshow(data, vmin=vmin, vmax=vmax, cmap=cmap)
                cbar = self.cam_figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_label(label, rotation=270, labelpad=15)
                ax.set_title(title)
                self.hover_images[ax] = (data, label)
                plot['ims'][key], plot['axes'][key] = im, ax
            self.cam_figure.tight_layout()
            self.live_plot = plot
        else:
            plot = self.live_plot
            plot['ims']['measured'].set_data(measured)
            self.hover_images[plot['axes']['measured']] = (measured, "psi (deg)")
            if diff is not None:
                plot['ims']['diff'].set_data(diff)
                self.hover_images[plot['axes']['diff']] = (diff, "difference (deg)")

        title = f"Live AoLP, frame {d['n']}"
        plot['axes']['measured'].set_title(title)
        if diff is not None:
            plot['axes']['diff'].set_title(f"Live − wanted, rms {rms:.2f} deg")
        self.cam_canvas.draw_idle()
        warn = '  SATURATED - lower the exposure' if level > 0.95 else ('  very dark - LED on?' if level < 0.1 else '')
        self.live_status.setText(f"frame {d['n']}, camera level {level:.2f}" + (f", rms {rms:.2f}°" if rms is not None else '') + warn)

    def shutdown(self):
        """Called when the app closes: stop the camera jobs and release the camera."""
        if self.cam_worker is not None:
            self.cam_worker.stop_requested = True
        t0 = time.time()
        while self.cam_thread is not None and time.time() - t0 < 30:
            QtWidgets.QApplication.processEvents()
            time.sleep(0.02)
        if self.cam_connected:
            self.cal.close_camera()
            self.cam_connected = False

    def onCameraImage(self, d):
        kind = d['kind']
        if kind == 'snapshot':
            self.plotImages([(d['psi'], "Camera: polarization angle", "psi (deg)", -90, 90, 'twilight'),
                             (d['maxint'], "Camera: max intensity", "intensity (1 = saturated)", 0, 1, 'inferno')],
                            self.cam_figure, self.cam_canvas)
        elif kind == 'registration':
            self.plotImages([(d['mask'].astype(float), f"SLM: {d['name']}", "bit A / B", 0, 1, 'gray'),
                             (d['psi'], "Camera: polarization angle", "psi (deg)", -90, 90, 'twilight')],
                            self.cam_figure, self.cam_canvas)
        elif kind == 'live':
            self.updateLive(d)
        elif kind == 'iteration':
            self.plotCorrection(d)
            self.statusbar.showMessage(f"Live correction: iteration {d['iteration']}, rms error {d['rms']:.2f} deg")

    def plotCorrection(self, res):
        """Target, measured angle, error and the RMS error per iteration."""
        cor = self.corrector
        rows, cols = np.nonzero(cor.inside)
        crop = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
        self.clearFigure(self.cam_figure)
        panels = [(np.where(cor.inside, cor.target_cam, np.nan)[crop], "Target (camera)", "psi (deg)", -90, 90, 'twilight'),
                  (np.where(cor.inside, res['psi'], np.nan)[crop], f"Measured, iteration {res['iteration']}", "psi (deg)", -90, 90, 'twilight'),
                  (res['err'][crop], f"Error, rms {res['rms']:.2f} deg", "error (deg)", -5, 5, 'RdBu_r')]
        for i, (data, title, label, vmin, vmax, cmap) in enumerate(panels):
            ax = self.cam_figure.add_subplot(2, 2, i + 1)
            im = ax.imshow(data, vmin=vmin, vmax=vmax, cmap=cmap)
            cbar = self.cam_figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(label, rotation=270, labelpad=15)
            ax.set_title(title)
            self.hover_images[ax] = (data, label)
        ax = self.cam_figure.add_subplot(2, 2, 4)
        h = cor.history
        ax.plot([x['iteration'] for x in h], [x['rms'] for x in h], 'o-', label='rms')
        ax.plot([x['iteration'] for x in h], [x['p95'] for x in h], 's--', label='95% of |error| below')
        ax.set_xlabel('iteration'); ax.set_ylabel('error (deg)'); ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3); ax.legend()
        ax.set_title(f"camera level {res.get('level', np.nan):.2f}")
        self.cam_figure.tight_layout()
        self.cam_canvas.draw()

    def onCameraError(self, message):
        job = self.stopCameraThread()
        self.logCorrection(f"ERROR ({job}): {message}")
        self.statusbar.showMessage(f"{job} failed.")
        self.show_error("Camera job failed", f"{job} failed:\n{message}")

    def onCameraFinished(self, result):
        job = self.stopCameraThread()
        if job == 'live':
            self.logCorrection("Live view stopped.")
            self.live_status.setText("")
        elif job == 'register':
            self.registration = result
            self.updateCorrectionControls()
            self.statusbar.showMessage("Registration done.")
            if result.residual > 2 or result.info.get('n_squares', 35) != len(lc.registration_grid()[0]):
                QMessageBox.warning(None, "Registration", "Not all test squares were found or the fit is poor. "
                                    "Check the light, the exposure and the focus, and register again.")
        elif job == 'correct':
            self.finishCorrection(result)
        else:
            self.statusbar.showMessage("Snapshot taken.")

    def finishCorrection(self, best_bits):
        """Save the corrected pattern next to the other optimized structures and select it."""
        cor = self.corrector
        base = self.correction_name if self.correction_name.endswith('_corrected') else self.correction_name + '_corrected'
        save_path = Path(OPTIMIZED_STRUCTURES_FOLDER) / (base + '.npz')
        k = 2
        while save_path.exists():
            save_path = Path(OPTIMIZED_STRUCTURES_FOLDER) / f'{base}_{k}.npz'
            k += 1
        extra = dict(start_bits=np.load(self.correction_source)['optimal_bits'], source=self.correction_source,
                     rms_history=np.array([h['rms'] for h in cor.history]),
                     registration_L=cor.reg.L, registration_t=cor.reg.t)
        np.savez(save_path, psi_wanted=cor.psi_wanted, optimal_bits=best_bits, **extra)
        np.savez(os.path.join(self.correction_run_dir, save_path.name), psi_wanted=cor.psi_wanted, optimal_bits=best_bits, **extra)
        self.logCorrection(f"Saved {save_path}")

        self.loadFilesToComboBox()
        self.comboBox.setCurrentText(save_path.name)
        self.psi_data = cor.psi_wanted
        self.shown_psi = cor.psi_wanted
        start, best = cor.history[0]['rms'], cor.best_rms
        self.statusbar.showMessage(f"Correction done: rms {start:.2f} -> {best:.2f} deg. Saved {save_path.name}")
        QMessageBox.information(None, "Live correction finished",
                                f"RMS error {start:.2f} deg -> {best:.2f} deg.\n\n"
                                f"The best pattern is on the SLM now and saved as\n{save_path}\n\n"
                                f"Cover the camera before the full-power exposure.")

    ######################## TIMED ILLUMINATION ########################

    def askForDuration(self):
        """Ask for the duration and start the countdown."""
        # The Elliptec filter mount must be connected before a timed run can be started
        if self.ell is None:
            QMessageBox.warning(
                None,
                "No Instrument Connection",
                "Elliptec filter mount is not connected. Connect it before using timed mode."
            )
            return

        self.countdown = self.timed_illumination_spinbox.value()

        if self.countdown == 0:
            self.statusbar.showMessage("Please enter a valid duration greater than 0.")
            return

        reply = QMessageBox.question(
            None,
            "Confirmation",
            f"Proceed with timed illumination for {self.countdown} seconds? "
            f"The filter mount will move to position 2 for the duration, "
            f"then back to position 1.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes
        )

        if reply == QMessageBox.Yes:

            # Prevent starting another timed run while this one is active
            self.TIMED_button.setEnabled(False)

            # Move the filter mount to position 2 for the duration of the countdown
            self.moveElliptecToPosition(2)

            # Start the countdown
            self.timer.start(1000)  # 1 second intervals

            # Show the countdown message box with an Abort button
            self.timerMessageBox = QtWidgets.QMessageBox()
            self.timerMessageBox.setWindowTitle("Timed Illumination Countdown")
            self.timerMessageBox.setText(f"Timed illumination activated! Countdown: {self.countdown} seconds.")
            self.timerMessageBox.setIcon(QMessageBox.Information)

            self.abort_button = self.timerMessageBox.addButton("Abort", QMessageBox.RejectRole)

            self.timerMessageBox.setStandardButtons(QMessageBox.NoButton)
            self.timerMessageBox.show()

            self.abort_button.clicked.connect(self.abortCountdown)

    def abortCountdown(self):
        """Handles the abort button press to stop the countdown and reset the values."""
        self.timer.stop()

        # Move the filter mount back to position 1
        self.moveElliptecToPosition(1)

        # Re-enable the timed button (only if the mount is still connected)
        self.TIMED_button.setEnabled(self.ell is not None)

        self.timerMessageBox.close()

    def updateCountdown(self):
        """Updates the countdown every second and shows it in the message box."""
        self.countdown -= 1
        if self.countdown >= 0:
            self.timerMessageBox.setText(f"Filter mount at position 2. Countdown: {self.countdown} seconds.")
        else:
            self.timer.stop()

            # Move the filter mount back to position 1
            self.moveElliptecToPosition(1)

            # Re-enable the timed button (only if the mount is still connected)
            self.TIMED_button.setEnabled(self.ell is not None)

            self.timerMessageBox.setText("Illumination ended.")
            self.timerMessageBox.removeButton(self.abort_button)
            self.timerMessageBox.setStandardButtons(QMessageBox.Ok)




    ######################## ELLIPTEC ########################

    def logElliptec(self, message):
        """Append a timestamped line to the Elliptec log box."""
        timestamp = time.strftime("%H:%M:%S")
        self.ell_log.appendPlainText(f"[{timestamp}] {message}")
        # Keep the view scrolled to the latest entry
        self.ell_log.verticalScrollBar().setValue(self.ell_log.verticalScrollBar().maximum())

    def updateElliptecPositionDisplay(self, position):
        """Update the position label and highlight the button matching the current position in green."""
        active_style = "background-color: rgb(85, 170, 0); color: white;"

        self.ell_position_label.setText(f"Position: {position}")

        self.ell_pos1_button.setStyleSheet(active_style if position == 1 else "")
        self.ell_pos2_button.setStyleSheet(active_style if position == 2 else "")

    def setElliptecStatus(self, connected, port_name=None):
        """Update the status label/color for the Elliptec connection, and enable/disable position controls."""
        if connected:
            self.ell_status_label.setText(f"\u25CF Connected ({port_name})")
            self.ell_status_label.setStyleSheet("color: rgb(85, 170, 0); font-weight: bold;")
            self.ell_connect_button.setText("Reconnect")
        else:
            self.ell_status_label.setText("\u25CF Disconnected")
            self.ell_status_label.setStyleSheet("color: rgb(255, 0, 0); font-weight: bold;")
            self.ell_connect_button.setText("Connect")
            self.ell_position_label.setText("Position: --")
            self.ell_pos1_button.setStyleSheet("")
            self.ell_pos2_button.setStyleSheet("")

        self.ell_pos1_button.setEnabled(connected)
        self.ell_pos2_button.setEnabled(connected)
        # Timed mode drives the filter mount, so it requires a connection
        self.TIMED_button.setEnabled(connected)

    def connectElliptec(self):
        """Connect (or reconnect) to the Thorlabs ELL6B filter mount on the given COM port."""
        requested_port = self.ell_com_edit.text().strip()
        port = requested_port if requested_port else None

        # If already connected, close the existing connection first (reconnect / switch port)
        if self.ell is not None:
            self.logElliptec("Closing existing connection...")
            try:
                self.ell.close()
            except Exception:
                pass
            self.ell = None
            self.setElliptecStatus(connected=False)

        self.ell_connect_button.setEnabled(False)
        port_desc = port if port else "auto-detect"
        self.logElliptec(f"Connecting on {port_desc}...")
        self.statusbar.showMessage("Connecting to Elliptec filter mount...")
        QtWidgets.QApplication.processEvents()

        try:
            self.ell = ELL6Bmanager(port=port)
            self.setElliptecStatus(connected=True, port_name=self.ell.port_name)

            #Move it to the default position
            position = 1
            self.moveElliptecToPosition(position)

            self.updateElliptecPositionDisplay(position)
            self.logElliptec(f"Connected on {self.ell.port_name}. Current position: {position}.")
            self.statusbar.showMessage(f"Elliptec connected on {self.ell.port_name}")
        except Exception as e:
            self.ell = None
            self.setElliptecStatus(connected=False)
            self.logElliptec(f"ERROR: connection failed - {str(e)}")
            self.statusbar.showMessage("Failed to connect to Elliptec filter mount.")
            QMessageBox.critical(None, "Elliptec Connection Error", f"Failed to connect to the ELL6B:\n{str(e)}")
        finally:
            self.ell_connect_button.setEnabled(True)

    def moveElliptecToPosition(self, position):
        """Move the ELL6B filter mount to logical position 1 or 2."""
        if self.ell is None:
            QMessageBox.warning(None, "No Instrument Connection", "Elliptec filter mount is not connected.")
            return

        self.ell_pos1_button.setEnabled(False)
        self.ell_pos2_button.setEnabled(False)
        self.logElliptec(f"Moving to position {position}...")
        self.statusbar.showMessage(f"Moving Elliptec filter mount to position {position}...")
        QtWidgets.QApplication.processEvents()

        try:
            self.ell.set_position(position)
            # Use the manager's get_position() function to confirm the actual hardware position
            reached_position = self.ell.get_position()
            self.updateElliptecPositionDisplay(reached_position)
            self.logElliptec(f"Reached position {reached_position}.")
            self.statusbar.showMessage(f"Elliptec filter mount at position {reached_position}")
        except Exception as e:
            self.logElliptec(f"ERROR: move failed - {str(e)}")
            self.statusbar.showMessage("Failed to move Elliptec filter mount.")
            QMessageBox.critical(None, "Elliptec Move Error", f"Failed to move the ELL6B:\n{str(e)}")
        finally:
            self.ell_pos1_button.setEnabled(True)
            self.ell_pos2_button.setEnabled(True)




    ######################## LED DIODE ########################

    def turnOffLaser(self):
        # Set the OFF button to blue background with yellow text when clicked
        self.OFF_button.setStyleSheet("background-color: rgb(0, 0, 255); color: rgb(255, 255, 0);")
        # Keep the ON button's original color (green background with white text)
        self.ON_button.setStyleSheet("background-color: rgb(85, 170, 0); color: white;")

        #Turn the laser off
        self.laser.ld_off()

    def turnOnLaser(self):
        # Set the ON button to blue background with yellow text when clicked
        self.ON_button.setStyleSheet("background-color: rgb(0, 0, 255); color: rgb(255, 255, 0);")
        # Keep the OFF button's original color (red background with white text)
        self.OFF_button.setStyleSheet("background-color: rgb(255, 0, 0); color: white;")

        #Turn the laser on
        self.laser.ld_on()

    def sendCurrentToInstrument(self, value):
        """Send the current value from the SpinBox to the instrument."""
        if self.laser is not None:
            try:
                self.laser.set_current(value/1000) #Tu nujno faktor 1000!!!! Ker imaš mA
                self.statusbar.showMessage(f"Current set to {value} mA")
            except visa.VisaIOError as e:
                QMessageBox.critical(None, "Communication Error", f"Failed to send current value: {str(e)}")
        else:
            QMessageBox.warning(None, "No Instrument Connection", "Instrument is not connected.")






# Main block to run the app
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    SLMcontroller = QtWidgets.QMainWindow()
    ui = Ui_SLMcontroller()
    ui.setupUi(SLMcontroller)

    # Ensure the program exits when the main window is closed
    app.aboutToQuit.connect(ui.shutdown)

    SLMcontroller.show()
    sys.exit(app.exec_())
