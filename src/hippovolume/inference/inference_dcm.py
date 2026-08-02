"""
Here we do inference on a DICOM volume, constructing the volume first, and then sending it to the
clinical archive

This code will do the following:
    1. Identify the series to run HippoCrop.AI algorithm on from a folder containing multiple studies
    2. Construct a NumPy volume from a set of DICOM files
    3. Run inference on the constructed volume
    4. Create report from the inference
    5. Call a shell script to push report to the storage archive
"""

import os
import sys
import datetime
import time
import shutil
import subprocess

import numpy as np
import pydicom

from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw

from inference.UNetInferenceAgent import UNetInferenceAgent

def load_dicom_volume_as_numpy_from_list(dcmlist):
    """Loads a list of PyDicom objects a Numpy array.
    Assumes that only one series is in the array

    Arguments:
        dcmlist {list of PyDicom objects} -- path to directory

    Returns:
        tuple of (3D volume, header of the 1st image)
    """

    # In the real world you would do a lot of validation here
    slices = [np.flip(dcm.pixel_array).T for dcm in sorted(dcmlist, key=lambda dcm: dcm.InstanceNumber)]

    # Make sure that you have correctly constructed the volume from your axial slices!
    hdr = dcmlist[0]

    # We return header so that we can inspect metadata properly.
    # Since for our purposes we are interested in "Series" header, we grab header of the
    # first file (assuming that any instance-specific values will be ighored - common approach)
    # We also zero-out Pixel Data since the users of this function are only interested in metadata
    hdr.PixelData = None
    return (np.stack(slices, 2), hdr)

def get_predicted_volumes(pred, voxel_vol_mm3=1.0):
    """Gets volumes of two hippocampal structures from the predicted array

    Arguments:
        pred {Numpy array} -- array with labels. Assuming 0 is bg, 1 is anterior, 2 is posterior
        voxel_vol_mm3 {float} -- physical volume of one voxel in mm^3

    Returns:
        A dictionary with respective volumes
    """

    # TASK: Compute the volume of your hippocampal prediction
    volume_ant = int(round(float(np.sum(pred == 1)) * voxel_vol_mm3))
    volume_post = int(round(float(np.sum(pred == 2)) * voxel_vol_mm3))
    total_volume = int(round(float(np.sum(pred > 0)) * voxel_vol_mm3))

    return {"anterior": volume_ant, "posterior": volume_post, "total": total_volume}

def create_report(inference, header, orig_vol, pred_vol):
    """Generates an image with inference report

    Arguments:
        inference {Dictionary} -- dict containing anterior, posterior and full volume values
        header {PyDicom Dataset} -- DICOM header
        orig_vol {Numpy array} -- original volume
        pred_vol {Numpy array} -- predicted label

    Returns:
        PIL image
    """

    # The code below uses PIL image library to compose an RGB image that will go into the report
    # A standard way of storing measurement data in DICOM archives is creating such report and
    # sending them on as Secondary Capture IODs (http://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_A.8.html)
    # Essentially, our report is just a standard RGB image, with some metadata, packed into 
    # DICOM format. 

    pimg = Image.new("RGB", (1000, 1000), color=(12, 16, 24))
    draw = ImageDraw.Draw(pimg)

    font_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "Roboto-Regular.ttf")
    header_font = ImageFont.truetype(font_path, size=40)
    sub_font = ImageFont.truetype(font_path, size=24)
    main_font = ImageFont.truetype(font_path, size=20)
    small_font = ImageFont.truetype(font_path, size=16)

    # Select 3 axial slices centered on the segmented hippocampus (with safe fallback)
    fg_slices = np.where(np.sum(pred_vol > 0, axis=(0, 1)) > 0)[0]
    if len(fg_slices) >= 3:
        slice_nums = [
            int(fg_slices[len(fg_slices) // 4]),
            int(fg_slices[len(fg_slices) // 2]),
            int(fg_slices[(3 * len(fg_slices)) // 4]),
        ]
    else:
        slice_nums = [orig_vol.shape[2] // 3, orig_vol.shape[2] // 2, orig_vol.shape[2] * 3 // 4]

    # TASK: Create the report here and show information that you think would be relevant to
    # clinicians.
    patient_id = getattr(header, "PatientID", "N/A")
    patient_name = str(getattr(header, "PatientName", "N/A"))
    accession = getattr(header, "AccessionNumber", "N/A")
    study_date = getattr(header, "StudyDate", "N/A")
    series_desc = getattr(header, "SeriesDescription", "HippoCrop")
    ap_ratio = (inference["anterior"] / inference["posterior"]) if inference["posterior"] > 0 else 0.0

    draw.text((25, 20), "HippoVolume.AI - Hippocampal Volumetry Report", (255, 255, 255), font=header_font)
    draw.text((25, 72), "Automated Right Hippocampal Segmentation (Investigational Use Only)", (160, 195, 235), font=small_font)
    draw.line([(25, 102), (975, 102)], fill=(70, 95, 130), width=2)

    draw.multiline_text(
        (25, 118),
        f"Patient Name: {patient_name}    |    Patient ID: {patient_id}\n"
        f"Accession Number: {accession}    |    Study Date: {study_date}\n"
        f"Source Series: {series_desc}    |    Volume Shape: {orig_vol.shape[0]}x{orig_vol.shape[1]}x{orig_vol.shape[2]} (1.0 mm isotropic)",
        (230, 235, 245),
        font=main_font,
        spacing=8,
    )

    draw.rectangle([(25, 220), (975, 345)], fill=(22, 30, 45), outline=(80, 120, 175), width=2)
    draw.text((40, 232), "Quantitative Volumetric Measurements (mm³):", (130, 210, 255), font=sub_font)
    draw.multiline_text(
        (40, 268),
        f"Anterior Hippocampus (Red): {inference['anterior']:,} mm³      "
        f"Posterior Hippocampus (Green): {inference['posterior']:,} mm³\n"
        f"Total Right Hippocampus: {inference['total']:,} mm³      "
        f"Anterior/Posterior Ratio: {ap_ratio:.2f}\n"
        f"UK Biobank Normative Context (Ages 52-71): ~2,700 - 4,400 mm³ (verify against age/sex/ICV)",
        (255, 255, 255),
        font=main_font,
        spacing=6,
    )

    draw.text(
        (25, 365),
        f"Axial MRI Slices with Predicted Segmentation Overlay (Slices: {slice_nums})",
        (200, 220, 245),
        font=main_font,
    )

    panel_size = (300, 300)
    x_positions = [25, 350, 675]
    vol_max = float(np.max(orig_vol)) if np.max(orig_vol) > 0 else 1.0

    for idx, slc_z in enumerate(slice_nums):
        slc_img = orig_vol[:, :, slc_z]
        slc_pred = pred_vol[:, :, slc_z]

        nd_img = np.flip((slc_img / vol_max) * 255.0).T.astype(np.uint8)
        base_rgba = Image.fromarray(nd_img, mode="L").convert("RGBA").resize(panel_size, Image.NEAREST)

        # Build color-coded segmentation overlay: Red=Anterior (1), Green=Posterior (2)
        pred_t = np.flip(slc_pred).T
        overlay_arr = np.zeros((pred_t.shape[0], pred_t.shape[1], 4), dtype=np.uint8)
        overlay_arr[pred_t == 1] = [255, 70, 70, 120]
        overlay_arr[pred_t == 2] = [60, 230, 110, 120]
        overlay_rgba = Image.fromarray(overlay_arr, mode="RGBA").resize(panel_size, Image.NEAREST)

        blended = Image.alpha_composite(base_rgba, overlay_rgba).convert("RGB")
        pimg.paste(blended, box=(x_positions[idx], 405))
        draw.text((x_positions[idx], 715), f"Axial Slice {slc_z} (Overlay)", (220, 230, 245), font=small_font)

        # Raw grayscale reference below for clinician boundary verification
        raw_rgb = base_rgba.convert("RGB").resize((200, 200), Image.NEAREST)
        pimg.paste(raw_rgb, box=(x_positions[idx] + 50, 750))
        draw.text((x_positions[idx] + 50, 958), f"Slice {slc_z} (Raw MRI)", (170, 180, 195), font=small_font)

    return pimg

def save_report_as_dcm(header, report, path):
    """Writes the supplied image as a DICOM Secondary Capture file

    Arguments:
        header {PyDicom Dataset} -- original DICOM file header
        report {PIL image} -- image representing the report
        path {Where to save the report}

    Returns:
