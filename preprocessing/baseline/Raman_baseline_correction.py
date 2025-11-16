import os
import numpy as np
import pandas as pd
import csv
import sys
import matplotlib.pyplot as plt
from pathlib import Path
import logging
from pickle import TRUE
from tarfile import SUPPORTED_TYPES
from telnetlib import DO
from time import strftime
from dataclasses import dataclass, field
from typing import Type
from numpy import expand_dims, ndarray
from dataclasses import asdict
import traceback
from importlib.metadata import version
from typing import List, Tuple
from pathlib import Path


import orpl
from orpl import file_io
from orpl.baseline_removal import bubblefill, bubbleloop
from orpl.calibration import autogenx, compute_irf, xaxis_from_peaks
from orpl.cosmic_ray import crfilter_multi, crfilter_single
from orpl import datatypes
from orpl.datatypes import Acquisition_info, Rdf_metadata, Spectrum
from orpl.file_io import RDF
from orpl.gui.mplcanvas import PlotWidget
from orpl.gui.uis.ui_mainWindow import Ui_mainWindow
from orpl.normalization import auc, maxband, minmax, snv
from orpl.metrics import assi
from orpl.plot import shadeplot
from orpl.baseline_removal import imodpoly
from orpl.baseline_removal import morph_br

#sys.path.append('C:/Users/sey5434/AppData/Roaming/Python/Python310/site-packages/orpl2')

MULTI_CRR = True
SINGLE_CRR = False
BC_METHOD = "BubbleFill" # "MorphBR", "IModPoly", "BubbleFill"
NO_NORM = True
MINMAX = False
AUC = False
SNV = False
MAXBAND = False 
BBL_LOOP = True
MAX  = False
DEV_MODE = False

# Set-up home directory for ORPL
HOME_DIR = Path.home()
SOHAS_DIR = HOME_DIR / "myorpl"
if not SOHAS_DIR.exists():
    SOHAS_DIR.mkdir()
LOG_DIR = SOHAS_DIR / "logs"
if not LOG_DIR.exists():
    LOG_DIR.mkdir()

# Creates logger
LOG_FORMAT = (
    "%(asctime)s - %(levelname)s"
    "(%(filename)s:%(funcName)s)"
    "(%(filename)s:%(lineno)d) - "
    "%(message)s"
)

if DEV_MODE:
    LOG_PATH = LOG_DIR / "dev.log"
else:
    LOG_PATH = LOG_DIR / f"{strftime('%Y_%m_%d_%H_%M_%S')}.log"

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.DEBUG,
    format=str(LOG_FORMAT),
    filemode="w",
)
logger = logging.getLogger()

class Raman_processor():
    def __init__(self):
        self.raw_spectra: List[np.ndarray] = []
        self.trunc_spectra: List[np.ndarray] = []
        self.nylon_spectra: List[np.ndarray] = []
        self.baseline_spectra: List[np.ndarray] = []
        #self.irf_corrections: List[np.ndarray] = []
        self.raman_spectra = None
        self.xaxis: Spectrum = None
        self.irf: Spectrum = None
        self.xaxis_trunc: Spectrum = None
        # self.LeftCrop = 56
        # self.RightCrop = 540
        self.LeftCrop = 90 # for muscle 
        self.RightCrop = 540 # for muscle
        # self.LeftCrop = 110 # for skin 
        # self.RightCrop = 540 # for skin
        self.MCRRWidth = 3
        self.MCRRthreshold = 0.1
        self.SCRRWidth = 3
        self.SCRRstd = 5
        self.PolyOrder = 6
        self.HWS = 100
        
        self.BubbleWidth_mini = 1
        # self.BubbleWidth = 40 # for fat
        # self.BubbleWidth = 50 # for bone marrow 
        # self.BubbleWidth = 65 # for bone 
        self.BubbleWidth = 70 # for muscle
        # self.BubbleWidth = 70 # for skin

        self.norm_band_value = 500


    def get_files(self, folder) -> list: #read all; the files in a folder
        # Get files from selection

        entries = os.listdir(folder)
        file_paths = [Path(folder+f) for f in entries] 

        #This line uses a list comprehension to convert the filenames in entries into Path objects using the Path() constructor from the pathlib module. 
        # It concatenates the folder path with each filename to get the full path to each file in the folder.

        file_paths = [f for f in file_paths if file_io.is_file_supported(f)] 

        #This line further filters the list of file_paths using a condition. 
        #It checks each Path object in file_paths against a function named file_io.is_file_supported(f). 
        #The function file_io.is_file_supported(f) is expected to return True if the file f is supported (based on some criteria), and False if it is not supported. 
        #The result is a list of Path objects representing only the supported files in the folder.
        return file_paths


    def load_spectra(self, files):
        # Load selected data 
        for file in files:
            try:
                spectrum = file_io.load_file(file)
                self.raw_spectra.append(spectrum)
            except Exception:
                logger.error(traceback.format_exc())      
        return self.raw_spectra

    
    # For x-axis calibration, nylon is used as the reference sample
    def load_xref(self, xfiles):
        for xfile in xfiles: 
            try:
                xref = file_io.load_file(xfile)
                self.nylon_spectra.append(xref)
            except Exception:
                logger.error(traceback.format_exc()) 

        # X-reference x-axis calibration
        xaxis = autogenx(xref.mean_spectrum)
        self.xaxis = xaxis

        # self.plot_xref(xref)


    def plot_xref(self, xref: Spectrum):
        logger.info("Plotting (xaxis, xref)")

        plt.figure()

        if self.xaxis is not None:
            plt.plot(self.xaxis, xref.mean_spectrum)
            plt.title("Nylon x-reference for x-axis calibration")
            plt.xlabel(r"Raman Shifts / cm$^{-1}$")
            plt.ylabel("Intensity / counts")

    # This part is just for me to check how the raw spectra is being truncated according to the set parameters 
    def process_trunc(
        self, spectrum: Spectrum
    ) -> Tuple[np.ndarray, np.ndarray]:

        spectrum_ = spectrum.accumulations
        xaxis_ = spectrum.xaxis

        # Truncation
        lbound = self.LeftCrop
        rbound = self.RightCrop
        if spectrum.naccumulations == 1:
            spectrum_ = spectrum_[lbound:rbound]
            xaxis_ = xaxis_[lbound:rbound]
        else:
            spectrum_ = spectrum_[lbound:rbound, :]
            xaxis_ = xaxis_[lbound:rbound]

        # Combining accumulations
        if spectrum_.ndim > 1:
            spectrum_ = spectrum_.mean(axis=1)
        else: 
            spectrum_ = spectrum_

        return xaxis_, spectrum_


    def trunc(self, raw_spectra22: Spectrum):

        self.trunc_spectra = []
        self.xaxis_spectra = []
        for a in raw_spectra22:
            try:
                xaxis_, spectrum_trunc = self.process_trunc(a)
                self.trunc_spectra.append(spectrum_trunc)
                self.xaxis_spectra.append(xaxis_)
            except Exception:
                logger.error(traceback.format_exc())
        return self.trunc_spectra


    def plot_truncated(self, spectrum: Spectrum):

        plt.figure()

        for spectrum_trunc in self.trunc_spectra:
            if self.xaxis is not None:
                #lbound = self.LeftCrop
                #rbound = self.RightCrop
                #self.xaxis[lbound:rbound]
                xaxis = self.xaxis
                plt.plot(xaxis, spectrum_trunc)
                plt.xlabel(r"Raman shift / cm$^{-1}$")
            else:
                plt.plot(spectrum_trunc)
                plt.xlabel(r"Camera pixel")
            
            plt.title("Truncated Spectra")
            plt.ylabel("Intensity / counts")

    # This is the main part of the code with the following processes taking place: 
    # truncation, spectrum averaging, cosmic ray removal, baseline correction, normalization 
    def process_spectrum(
        self, spectrum: Spectrum
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        spectrum_ = spectrum.accumulations
        background_ = spectrum.background
        xaxis_ = spectrum.xaxis

        # Truncation
        lbound = self.LeftCrop
        rbound = self.RightCrop
        if spectrum.naccumulations == 1:
            spectrum_ = spectrum_[lbound:rbound]
            xaxis_ = xaxis_[lbound:rbound]
        else:
            spectrum_ = spectrum_[lbound:rbound, :]
            xaxis_ = xaxis_[lbound:rbound]
        if background_ is not None:
            background_ = background_[lbound:rbound]
        self.xaxis = xaxis_;
        "--------------------------------------------------------------------------------------------------------"
        "--------------------------------------------------------------------------------------------------------"

        # CRR filters
        if MULTI_CRR:
            width = self.MCRRWidth
            threshold = self.MCRRthreshold
            if spectrum_.ndim > 1:
                spectrum_ = crfilter_multi(spectrum_, width=width, disparity_threshold=threshold)
        if SINGLE_CRR:
           width = self.SCRRWidth
           std_factor = self.SCRRstd
           spectrum_ = self.crfilter_single(spectrum_, 3, 3)
           #spectrum_ = self.crfilter_single(spectrum_, width=width, std_factor=std_factor)

        "--------------------------------------------------------------------------------------------------------"
        "--------------------------------------------------------------------------------------------------------"
        
        # Background removal
        if background_ is not None:
            #background_ = self.crfilter_single(background_)
            if background_.ndim != spectrum_.ndim:
                spectrum_ = spectrum_ - np.expand_dims(background_, axis=1)
            else:
                spectrum_ = spectrum_ - background_

        "--------------------------------------------------------------------------------------------------------"
        "--------------------------------------------------------------------------------------------------------"

        # Combining accumulations
        if spectrum_.ndim > 1:
            spectrum_ = spectrum_.mean(axis=1)

        "--------------------------------------------------------------------------------------------------------"
        "--------------------------------------------------------------------------------------------------------"

        # Baseline removal 
        method = BC_METHOD
        if method == "BubbleFill":
            width = self.BubbleWidth
            if BBL_LOOP:

                raman, baseline = bubblefill(spectrum_, min_bubble_widths = width)             
            
        elif method == "IModPoly":
            poly_order = self.PolyOrder
            raman, baseline = imodpoly(spectrum_, poly_order=poly_order)
        elif method == "MorphBR":
            hws = self.HWS
            raman, baseline = morph_br(spectrum_, hws=hws)
        else:
            raman = spectrum_
            baseline = np.zeros(raman.shape)

        "--------------------------------------------------------------------------------------------------------"
        "--------------------------------------------------------------------------------------------------------"

        # Normalization
        if MINMAX:
            raman = minmax(raman)
        elif AUC:
            raman = auc(raman)
        elif SNV:
            raman = snv(raman)
        elif MAXBAND:
            if self.xaxis is not None:
                band_ix = (np.argmin((self.xaxis - self.norm_band_value) ** 2) - lbound)
            else:
                band_ix = int(self.norm_band_value.value())
            raman = maxband(raman, band_ix=band_ix)

        return xaxis_, raman, baseline


    def process_spectra(self, raw_spectra2: Spectrum):
        logger.info("Processing spectra")
        self.raman_spectra = []
        self.baseline_spectra = []
        self.xaxis_spectra = []
        for s in raw_spectra2:
            try:
                xaxis_, raman, baseline = self.process_spectrum(s)
                self.raman_spectra.append(raman)
                self.baseline_spectra.append(baseline)
                self.xaxis_spectra.append(xaxis_)
            except Exception:
                logger.error(traceback.format_exc())
        return self.baseline_spectra
        return raman


    def plot_raw_spectra(self, raw_spectra: Spectrum):

        plt.figure() 

        # Plot raw spectra
        for s in self.raw_spectra:
            plt.plot(s.mean_spectrum)

        # Plot crop lines
        lc = self.LeftCrop
        rc = self.RightCrop
        ylim = plt.gca().get_ylim()
        plt.plot(
            [lc, lc],
            ylim,
            color="tab:red",
        )
        plt.plot(
            [rc, rc],
            ylim,
            color="tab:red",
        )

        plt.title("Raw unprocessed spectra")
        plt.xlabel("Raman shift / cm$^{-1}$")
        plt.ylabel("Intensity / counts")
        plt.ylim(ylim)


    def plot_processed_spectra(self, spectrum1: Spectrum):
        logger.info("Plotting processed spectra")
        plt.figure()

        for raman in self.raman_spectra:
            if self.xaxis is not None:
                xaxis = self.xaxis 
                plt.plot(xaxis, raman)
                plt.xlabel(r"Raman shift / cm$^{-1}$")
            else:
                plt.plot(raman)
                plt.xlabel(r"Camera pixel")
            if NO_NORM:
                plt.ylabel("Intensity / counts")
                plt.title("Processed Spectra")
            else:
                plt.ylabel("Normalized Intensity / au")
                plt.title("Processed Spectra")


    def plot_baseline_fit(self):
        logger.info("plotting baseline fits")

        plt.figure()        

        for spectrum_trunc, baseline in zip(self.trunc_spectra, self.baseline_spectra):
            #c = plt.tab10(i % 10)
            lbound = self.LeftCrop
            rbound = self.RightCrop
            if self.xaxis is not None:
                xaxis = self.xaxis #self.xaxis[lbound:rbound]
                plt.plot(xaxis, spectrum_trunc, alpha=0.75)
                plt.plot(xaxis, baseline, linewidth=1)
                # plt.plot(xaxis, spectrum_trunc, alpha=0.75, label = "Before Basline")
                # plt.plot(xaxis, baseline, linewidth=1, label = "Basline")

                plt.xlabel(r"Raman shift / cm$^{-1}$")

            else:
                plt.plot(spectrum_trunc, alpha=0.75)
                plt.plot(baseline, linewidth=1)
                # plt.plot(spectrum_trunc, alpha=0.75, label = "Before Basline")
                # plt.plot(baseline, linewidth=1, label = "Basline")
                plt.xlabel("Camera pixel")

        plt.ylabel("Intensity / counts")
        plt.title("Checking baseline fit")
        plt.legend()
        plt.tight_layout()


    def get_processing_metadata(self, spectrum: Spectrum) -> dict:
        metadata = {}

        # Software version
        #metadata["software_info"] = {"software": "ORPL GUI", "version": ORPL_VERSION}

        # Spectrum info
        metadata["raw_spectrum_path"] = str(spectrum.metadata.filepath)

        # Units
        metadata["units"] = {"xaxis": "camera pixel", "yaxis": "counts"}
        if self.xaxis is not None:
            metadata["units"]["xaxis"] = "cm-1"
        if not NO_NORM:
            metadata["units"]["yaxis"] = "au"

        # Truncation
        lbound = self.LeftCrop
        rbound = self.RightCrop
        metadata["truncation"] = {"left_bound": lbound, "right_bound": rbound}

        # Cosmic ray removal
        metadata["cosmic_ray_removal"] = {
            "single_filter": {"enabled": False},
            "multi_filter": {"enabled": False},
        }
        if SINGLE_CRR:
            width = self.SCRRWidth
            std_factor = self.SCRRstd
            metadata["cosmic_ray_removal"]["single_filter"]["enabled"] = True
            metadata["cosmic_ray_removal"]["single_filter"]["width"] = width
            metadata["cosmic_ray_removal"]["single_filter"]["std_factor"] = std_factor
        if MULTI_CRR:
            width = self.SCRRWidth
            disparity_threshold = self.MCRRthreshold
            metadata["cosmic_ray_removal"]["multi_filter"]["enabled"] = True
            metadata["cosmic_ray_removal"]["multi_filter"]["width"] = width
            metadata["cosmic_ray_removal"]["multi_filter"][
                "disparity_threshold"
            ] = disparity_threshold

        # Baseline removal
        method = BC_METHOD
        if method == "BubbleFill":
            width = self.BubbleWidth
            metadata["baseline_removal"] = {
                "method": "BubbleFill",
                "min_bubble_width": width,
            }
        elif method == "IModPoly":
            poly_order = self.PolyOrder
            metadata["baseline_removal"] = {
                "method": "IModPoly",
                "poly_order": poly_order,
            }
        elif method == "MorphBR":
            poly_order = self.HWS
            metadata["baseline_removal"] = {
                "method": "IModPoly",
                "poly_order": poly_order,
            }
        else:
            metadata["baseline_removal"] = {"method": "None"}

        # Normalization
        if NO_NORM:
            metadata["normalization"] = {"method": "None"}
        elif MINMAX:
            metadata["normalization"] = {"method": "MinMax"}
        elif AUC:
            metadata["normalization"] = {"method": "AUC"}
        elif SNV:
            metadata["normalization"] = {"method": "SNV"}
        elif MAX:
            metadata["normalization"] = {
                "method": "MaxBand",
                "band": self.norm_band_value,
            }
        return metadata


    def export_data(self):
        logger.info("Exporting data")

        for i, spectrum in enumerate(self.raw_spectra):
            rdf = RDF()
            rdf.metadata = self.get_processing_metadata(spectrum)

            # Spectra
            rdf.raman = self.raman_spectra[i]
            rdf.baseline = self.baseline_spectra[i]

            # Xaxis
            lbound = self.LeftCrop
            rbound = self.RightCrop
            if self.xaxis is not None:
                rdf.xaxis = self.xaxis #self.xaxis[lbound:rbound]
            else:
                rdf.xaxis = np.arange(lbound, rbound)

            # export file name
            rdf_name = spectrum.metadata.filepath.stem
            export_path = Path("/Users/irfank/Desktop/PI LAB/after_baselin")
            rdf_path = export_path / (rdf_name + "_processed.csv")

            # exporting file
            try:
                rdf.save(rdf_path)
            except Exception:
                logger.error(traceback.format_exc())
                continue

            # Logging
            logger.info(f"Exported - {rdf_path}")
          
            
 #-----------------------------------------------------------------------------------------------------------------#

t1 = Raman_processor()

files_path = t1.get_files("/Users/irfank/Desktop/PI LAB/test"); #Select the sample data files
nylon_file_path = t1.get_files("/Users/irfank/Desktop/PI LAB/nylon_raman_spectra_28th.csv");

nylon_ref = t1.load_xref(nylon_file_path)

#-----------------------------------------------------------------------------------------------------------------#

# For each Raman file DO;

# for file_p in files_path: 
#    arr_spectra = t1.load_spectra([file_p]);

#    spectrum_processed = t1.process_spectra(arr_spectra);
    
#    qf = assi(np.array(t1.raman_spectra))
     
#    # if qf > 0.7: # for fat spectra 
#    # if qf > 0.55: # for bone marrow spectra
#    # if qf > 0.3: # for muscle spectra
#    if qf >= 0.55: # for bone spectra 
#    # if qf > 0.3: # for skin spectra
#        try: 
#            print("Calculated quality factor : "+str(qf))
#            # t1.export_data()
#        except Exception as e:
#            print("Error during export_data:", e)
#    else:
#         print("Calculated quality factor: " + str(qf) + ", therefore not exporting data")

# print("I BEAT this code ;)")

#-----------------------------------------------------------------------------------------------------------------#

arr_spectra = t1.load_spectra(files_path)
s = arr_spectra[0].mean_spectrum

spectrum_processed = t1.process_spectra(arr_spectra)

# To Check #
trunc = t1.trunc(arr_spectra)
t1.plot_truncated(trunc)
t1.plot_baseline_fit()

# Plots # 
t1.plot_raw_spectra(arr_spectra)
t1.plot_processed_spectra(spectrum_processed)

plt.show()

print("I BEAT this code ;)")

#define MAX

#-----------------------------------------------------------------------------------------------------------------#

