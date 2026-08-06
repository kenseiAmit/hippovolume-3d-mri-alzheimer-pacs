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

---

## 4. Accuracy Definition & Real-World Performance Evaluation
Algorithm performance will be evaluated across both **spatial segmentation fidelity** and **clinical volumetric accuracy**:

| Metric Category | Metric | Acceptance Target | Clinical Meaning |
| :--- | :--- | :--- | :--- |
| **Voxel Overlap** | 3D Dice Similarity Coefficient (DSC) | Mean $\ge 0.89$ (95% CI $\ge 0.87$) | Overall spatial agreement with consensus ground truth |
| **Voxel Overlap** | 3D Jaccard Index (IoU) | Mean $\ge 0.80$ | Strict overlap penalizing false positives/negatives |
| **Boundary Error** | 95th-Percentile Hausdorff Distance (HD95) | $\le 2.0\text{ mm}$ | Bounds worst-case contour deviation |
| **Error Direction** | Sensitivity & Specificity | Sens $\ge 0.88$, Spec $\ge 0.99$ | Distinguishes under-segmentation (missed atrophy) vs. over-segmentation |
| **Volumetric Agreement** | Bland-Altman Bias & 95% LoA | Mean bias $< \pm 100\text{ mm}^3$ ($\le 3\%$) | Ensures volume error is smaller than annual AD atrophy ($\sim 3\text{–}5\%/\text{yr}$) |
| **Reliability** | ICC (two-way mixed, absolute) | $\text{ICC} \ge 0.92$ | Consistency with expert manual volumetry |
| **Longitudinal** | Scan-Rescan Repeatability (COV) | $\text{COV} \le 2.5\%$ | Sensitivity to true longitudinal hippocampal atrophy |

**Population Normative Calibration:** Measured volumes will be compared against age-, sex-, and head-size-corrected normative percentiles derived from the **UK Biobank ($N > 19,700$, Nobis et al., 2019 / HippoFit)** to verify that AI-derived volumes separate CN, MCI, and AD cohorts with an $\text{AUC} \ge 0.85$ matching manual HarP tracings.

---

## 5. Operating Envelope, Failure Modes & Post-Market Monitoring
* **In-Scope Operating Envelope (Expected High Performance):** Adult brain MRI studies (T2-weighted or harmonized volumetric MRI) with isotropic/near-isotropic spacing ($\le 1.5\text{ mm}$), valid `HippoCrop` ROI extraction, minimal motion artifact, and intact medial temporal lobe anatomy.
* **Out-of-Scope / Degraded Performance Conditions:**
  * *Acquisition & Hardware:* Non-MRI modalities (e.g., CT), T1-weighted vs. T2-weighted contrast shifts without domain adaptation, thick-slice 2D acquisitions ($> 3\text{ mm}$), or severe susceptibility/metal artifacts (e.g., dental hardware, aneurysm clips).
  * *Pathology & Anatomy:* Prior temporal lobectomy/resection, hippocampal sclerosis with severe architectural distortion, adjacent temporal lobe tumors, or mass effect/hydrocephalus displacing the medial temporal lobe.
  * *Pipeline & DICOM Routing:* Free-text `SeriesDescription == "HippoCrop"` filtering is brittle in multi-vendor PACS; production deployment should enforce multi-tag DICOM validation (`Modality == "MR"`, `ImageType`, spatial resolution/matrix dimensions, and `SeriesDescription`) with automated rejection/quarantine alerts for non-conformant series.
* **Post-Market Surveillance:** Log per-study volume distributions, `HippoCrop` bounding-box failures, and radiologist override rates quarterly to detect scanner-upgrade drift or population shift.
