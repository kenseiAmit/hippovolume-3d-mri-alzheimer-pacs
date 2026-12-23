<div align="center">
  <img src="assets/hero-banner.svg" alt="HippoVolume.AI: 3D MRI Volumetry" width="100%" />
  <br/><br/>
  <p>
    <a href="https://github.com/kenseiAmit/hippovolume-3d-mri-alzheimer-pacs/actions/workflows/ci.yml"><img src="https://github.com/kenseiAmit/hippovolume-3d-mri-alzheimer-pacs/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-RecursiveUNet-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch" />
    <img src="https://img.shields.io/badge/Mean%203D%20Dice-0.9067%20%28N%3D26%29-16A34A?style=flat-square" alt="Dice" />
    <img src="https://img.shields.io/badge/PACS-Orthanc%20%2B%20OHIF%20Viewer-0D9488?style=flat-square" alt="PACS" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="License" /></a>
  </p>
  <img src="assets/live-demo.svg" alt="Live Execution Trace" width="96%" />
</div>

---

![HippoVolume.AI Enterprise Architecture Blueprint](docs/images/architecture_blueprint.png)

Automated **3D Brain MRI Hippocampal Volumetry & PACS/OHIF Clinical Integration** system built with PyTorch **`RecursiveUNet`**, Orthanc DICOM routing (`deploy_scripts/`), Secondary Capture clinical reporting (`inference_dcm.py`), and an EADC-ADNI HarP regulatory validation protocol ([`docs/CLINICAL_VALIDATION_PLAN.md`](docs/CLINICAL_VALIDATION_PLAN.md)).

> **Model Weights (`118.4 MB`):** The trained `hippovolume_recursive_unet_model.pth` checkpoint is attached as a downloadable binary asset on the [`v1.0.0` GitHub Release](https://github.com/kenseiAmit/hippovolume-3d-mri-alzheimer-pacs/releases/tag/v1.0.0) to keep repository clones lightweight.

---

## 1. Held-Out 3D Volumetric Benchmark (`N = 26` Studies)

| Metric | Mean ± Std | Median | Best Study |
| :--- | :---: | :---: | :---: |
| **3D Dice Similarity Coefficient (Total)** | **`0.9067 ± 0.0319`** | `0.9138` | `0.9446` |
| **3D Jaccard Index (IoU)** | **`0.8307 ± 0.0515`** | `0.8413` | `0.8950` |
| **Anterior Subfield Dice** | `0.8913 ± 0.0378` | `0.9096` | `0.9356` |
| **Posterior Subfield Dice** | `0.8667 ± 0.0384` | `0.8756` | `0.9156` |
| **Voxel Sensitivity / Specificity** | `0.8927` / **`0.9982`** | `0.8978` / `0.9985` | `0.9573` / `0.9995` |

---

## 2. Volumetric Study Distribution, TensorBoard & OHIF PACS Viewer

![26-Study 3D Dice Distribution](docs/images/volumetric_dice_and_jaccard.png)

| TensorBoard Loss Convergence | Segmentation Mask Overlays |
| :---: | :---: |
| ![TensorBoard Loss](docs/images/tensorboard_scalars_loss.png) | ![Predictions](docs/images/tensorboard_images_predictions.png) |
| **OHIF Viewer DICOM Secondary Capture** | **Generated Clinical Report** |
| ![OHIF Viewer](docs/images/ohif_report_viewer.png) | ![Report](docs/images/secondary_capture_report.png) |

---

## 3. Quickstart & Offline Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1.0,<2.16.0"
pip install -e ".[dev]"
pytest -v
```


### Additional Empirical Telemetry

![Per-Subject Anterior vs. Posterior Hippocampal Dice & Sensitivity Distribution](docs/images/anterior_posterior_subfield_dice.png)

![3D Slicer Sagittal/Coronal/Axial Hippocampal Mask Overlay](docs/images/slicer_3d_overlay.png)
