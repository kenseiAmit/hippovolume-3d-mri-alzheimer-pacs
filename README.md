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
