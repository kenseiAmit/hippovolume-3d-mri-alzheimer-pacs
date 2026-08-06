# Clinical Validation Plan: HippoVolume.AI

**Product:** HippoVolume.AI — Automated Right Hippocampal Volumetry Software (SaMD)  
**Target Indication:** Quantitative MRI measurement of right hippocampal volume (anterior, posterior, and total) to support clinical diagnosis and longitudinal progression monitoring in Alzheimer's disease (AD) and mild cognitive impairment (MCI).

---

## 1. Intended Use & Clinical Workflow Integration
HippoVolume.AI is an AI-enabled radiological decision-support module integrated into the hospital PACS/Orthanc network via DICOM DIMSE/DICOMweb. Upon completion of a brain MRI study, the `HippoCrop` preprocessing pipeline extracts the medial temporal lobe region of interest (ROI) and routes the study to the AI server. HippoVolume.AI segments the right hippocampus into anterior and posterior subfields using a 2D Recursive U-Net, computes physical volumes in $\text{mm}^3$, and pushes a DICOM Secondary Capture report (`Modality: OT`, `SeriesDescription: HippoVolume.AI`) back to PACS for radiologist review in the OHIF Viewer.

**Regulatory Boundary:** HippoVolume.AI is intended as an adjunctive **decision-support and quantification tool** for board-certified radiologists and neurologists—not as a standalone diagnostic device. Every generated segmentation overlay must be visually verified by the reading clinician prior to clinical reporting.

---

## 2. Training Data Collection & Provenance
The development dataset originates from the **Medical Segmentation Decathlon (Task 04: Hippocampus)**, comprising T2-weighted brain MRI scans cropped around the hippocampus and resampled to isotropic $1.0 \times 1.0 \times 1.0\text{ mm}^3$ voxel spacing. After exploratory data analysis and quality control (removing 1 unpaired scan `hippocampus_118`, 1 uncropped $512 \times 512 \times 241$ volume `hippocampus_010`, and 1 non-hippocampal CT outlier `hippocampus_281`), **260 curated 3D volumes** (9,198 sagittal slices) were split at the patient level into **80% training (208)**, **10% validation (26)**, and **10% held-out test (26)** sets.

**Known Training Data Limitations:** The Decathlon dataset lacks patient age, sex, scanner vendor, field strength (1.5T vs. 3T), intracranial volume (ICV), and clinical diagnosis labels. Consequently, external multi-site clinical validation is mandatory to prove generalizability before commercial deployment.

---

## 3. Ground Truth Definition & Labeling Protocol
To establish a defensible, regulatory-grade reference standard for clinical validation:
* **Annotation Standard:** Manual slice-by-slice tracing of the right hippocampus (anterior head/body and posterior tail) following the **EADC-ADNI Harmonized Protocol (HarP)** for hippocampal segmentation.
* **Multi-Rater Consensus:** Each validation scan is independently segmented by **three board-certified neuroradiologists** blinded to clinical diagnosis and AI output. Discrepancies are adjudicated by a senior neuroradiologist, and voxel-wise consensus masks are generated via **STAPLE** (Simultaneous Truth and Performance Level Estimation).
* **Inter-Rater Benchmarking:** Human inter-rater Dice Similarity Coefficient (typically $0.88\text{–}0.92$ for hippocampal MRI) and Intraclass Correlation Coefficient ($\text{ICC} > 0.90$) are recorded to establish the upper clinical performance ceiling.
* **Cohort Representativeness:** Prospective and retrospective validation cohorts will be stratified across **cognitively normal (CN)**, **MCI**, and **AD** patients aged 50–85 years, balanced by sex, ethnicity, and scanner manufacturer (Siemens, GE, Philips) at 1.5T and 3T across $\ge 5$ independent clinical centers ($N \ge 500$ studies).
