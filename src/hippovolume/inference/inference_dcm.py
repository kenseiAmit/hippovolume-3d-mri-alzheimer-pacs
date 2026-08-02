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
        N/A
    """

    # Code below creates a DICOM Secondary Capture instance that will be correctly
    # interpreted by most imaging viewers including our OHIF
    # The code here is complete as it is unlikely that as a data scientist you will 
    # have to dive that deep into generating DICOMs. However, if you still want to understand
    # the subject, there are some suggestions below

    # Set up DICOM metadata fields. Most of them will be the same as original file header
    out = pydicom.Dataset(header)

    out.file_meta = pydicom.Dataset()
    out.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    # STAND OUT SUGGESTION: 
    # If you want to understand better the generation of valid DICOM, remove everything below
    # and try writing your own DICOM generation code from scratch.
    # Refer to this part of the standard to see what are the requirements for the valid
    # Secondary Capture IOD: http://dicom.nema.org/medical/dicom/2019e/output/html/part03.html#sect_A.8
    # The Modules table (A.8-1) contains a list of modules with a notice which ones are mandatory (M)
    # and which ones are conditional (C) and which ones are user-optional (U)
    # Note that we are building an RGB image which would have three 8-bit samples per pixel
    # Also note that writing code that generates valid DICOM has a very calming effect
    # on mind and body :)

    out.is_little_endian = True
    out.is_implicit_VR = False

    # We need to change class to Secondary Capture
    out.SOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    out.file_meta.MediaStorageSOPClassUID = out.SOPClassUID

    # Our report is a separate image series of one image
    out.SeriesInstanceUID = pydicom.uid.generate_uid()
    out.SOPInstanceUID = pydicom.uid.generate_uid()
    out.file_meta.MediaStorageSOPInstanceUID = out.SOPInstanceUID
    out.Modality = "OT" # Other
    out.SeriesDescription = "HippoVolume.AI"

    out.Rows = report.height
    out.Columns = report.width

    out.ImageType = r"DERIVED\PRIMARY\AXIAL" # We are deriving this image from patient data
    out.SamplesPerPixel = 3 # we are building an RGB image.
    out.PhotometricInterpretation = "RGB"
    out.PlanarConfiguration = 0 # means that bytes encode pixels as R1G1B1R2G2B2... as opposed to R1R2R3...G1G2G3...
    out.BitsAllocated = 8 # we are using 8 bits/pixel
    out.BitsStored = 8
    out.HighBit = 7
    out.PixelRepresentation = 0

    # Set time and date
    dt = datetime.date.today().strftime("%Y%m%d")
    tm = datetime.datetime.now().strftime("%H%M%S")
    out.StudyDate = dt
    out.StudyTime = tm
    out.SeriesDate = dt
    out.SeriesTime = tm

    out.ImagesInAcquisition = 1

    # We empty these since most viewers will then default to auto W/L
    out.WindowCenter = ""
    out.WindowWidth = ""

    # Data imprinted directly into image pixels is called "burned in annotation"
    out.BurnedInAnnotation = "YES"

    out.PixelData = report.tobytes()

    pydicom.filewriter.dcmwrite(path, out, write_like_original=False)

def get_series_for_inference(path):
    """Reads multiple series from one folder and picks the one
    to run inference on.

    Arguments:
        path {string} -- location of the DICOM files

    Returns:
        Numpy array representing the series
    """

    # Safely read all valid DICOM files in path (ignoring hidden files or non-DICOM files)
    dicoms = []
    for f in sorted(os.listdir(path)):
        fpath = os.path.join(path, f)
        if not os.path.isfile(fpath) or f.startswith("."):
            continue
        try:
            dicoms.append(pydicom.dcmread(fpath))
        except Exception:
            continue

    # TASK: create a series_for_inference variable that will contain a list of only 
    # those PyDicom objects that represent files that belong to the series that you 
    # will run inference on.
    series_for_inference = [
        d for d in dicoms
        if getattr(d, "Modality", "") == "MR"
        and getattr(d, "SeriesDescription", "") == "HippoCrop"
    ]

    # Check if there are more than one series (using set comprehension).
    if len({f.SeriesInstanceUID for f in series_for_inference}) != 1:
        print("Error: can not figure out what series to run inference on")
        return []

    return series_for_inference

def os_command(command):
    # Comment this if running under Windows
    sp = subprocess.Popen(["/bin/bash", "-i", "-c", command])
    sp.communicate()

    # Uncomment this if running under Windows
    # os.system(command)

if __name__ == "__main__":
    # This code expects a single command line argument with link to the directory containing
    # routed studies
    if len(sys.argv) != 2:
        print("You should supply one command line argument pointing to the routing folder. Exiting.")
        sys.exit()

    # Find all subdirectories within the supplied directory. We assume that 
    # one subdirectory contains a full study
    subdirs = [os.path.join(sys.argv[1], d) for d in os.listdir(sys.argv[1]) if
                os.path.isdir(os.path.join(sys.argv[1], d))]

    # Get the latest directory
    study_dir = sorted(subdirs, key=lambda dir: os.stat(dir).st_mtime, reverse=True)[0]

    print(f"Looking for series to run inference on in directory {study_dir}...")

    # TASK: get_series_for_inference is not complete. Go and complete it
    volume, header = load_dicom_volume_as_numpy_from_list(get_series_for_inference(study_dir))
    print(f"Found series of {volume.shape[2]} axial slices")

    print("HippoVolume.AI: Running inference...")
    # TASK: Use the UNetInferenceAgent class and model parameter file from the previous section
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "..", "..", "section2", "out", "model.pth")
    if not os.path.exists(model_path):
        model_path = "/home/workspace/model.pth"
    inference_agent = UNetInferenceAgent(
        device="cpu",
        parameter_file_path=model_path)

    # Run inference
    # TASK: single_volume_inference_unpadded takes a volume of arbitrary size 
    # and reshapes y and z dimensions to the patch size used by the model before 
    # running inference. Your job is to implement it.
    pred_label = inference_agent.single_volume_inference_unpadded(np.array(volume))
    # Compute physical voxel volume (mm^3) from DICOM header if available, else 1.0 mm^3
    try:
        ps = [float(v) for v in header.PixelSpacing]
        st = float(getattr(header, "SliceThickness", 1.0))
        voxel_vol_mm3 = ps[0] * ps[1] * st
    except Exception:
        voxel_vol_mm3 = 1.0
    # TASK: get_predicted_volumes is not complete. Go and complete it
    pred_volumes = get_predicted_volumes(pred_label, voxel_vol_mm3=voxel_vol_mm3)

    # Create and save the report
    print("Creating and pushing report...")
    out_dir = os.path.join(script_dir, "..", "out")
    os.makedirs(out_dir, exist_ok=True)
    report_save_path = os.path.join(out_dir, "report.dcm")
    # TASK: create_report is not complete. Go and complete it. 
    # STAND OUT SUGGESTION: save_report_as_dcm has some suggestions if you want to expand your
    # knowledge of DICOM format
    report_img = create_report(pred_volumes, header, volume, pred_label)
    report_img.save(os.path.join(out_dir, "report.png"))
    save_report_as_dcm(header, report_img, report_save_path)

    # Send report to our storage archive
    # TASK: Write a command line string that will issue a DICOM C-STORE request to send our report
    # to our Orthanc server (that runs on port 4242 of the local machine), using storescu tool
    os_command(f"storescu 127.0.0.1 4242 -v -aec HIPPOAI {report_save_path}")

    # This line will remove the study dir if run as root user
    # Sleep to let our StoreSCP server process the report (remember - in our setup
    # the main archive is routing everyting that is sent to it, including our freshly generated
    # report) - we want to give it time to save before cleaning it up
    time.sleep(2)
    shutil.rmtree(study_dir, onerror=lambda f, p, e: print(f"Error deleting: {e[1]}"))

    print(f"Inference successful on {header['SOPInstanceUID'].value}, out: {pred_label.shape}",
          f"volume ant: {pred_volumes['anterior']}, ",
          f"volume post: {pred_volumes['posterior']}, total volume: {pred_volumes['total']}")
