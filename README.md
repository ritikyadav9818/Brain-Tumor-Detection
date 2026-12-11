<div align="center">

# Brain Tumor Detection

<img src="docs/assets/header.svg" alt="Brain Tumor Detection — stylized research illustration" width="100%" />

**Four-class brain MRI image classification with a fine-tuned ResNet-18.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ResNet-18](https://img.shields.io/badge/ResNet--18-Transfer%20Learning-168B89?style=flat-square)](https://arxiv.org/abs/1512.03385)
[![Torchvision](https://img.shields.io/badge/Torchvision-Vision-44798B?style=flat-square)](https://pytorch.org/vision/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)
[![CPU CI](https://github.com/ritikyadav9818/Brain-Tumor-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/ritikyadav9818/Brain-Tumor-Detection/actions/workflows/ci.yml)

[Overview](#overview) · [Demo](#demo) · [Architecture](#architecture) · [Results](#results) · [Getting started](#getting-started)

</div>

## Overview

This educational computer-vision project classifies individual brain MRI images into four categories: glioma, meningioma, no tumor and pituitary tumor. The training script initializes a ResNet-18 with ImageNet weights, replaces its classification head, and fine-tunes all model parameters. A local Tkinter file picker and Matplotlib display provide inference with a predicted class and softmax score.

> **Research prototype only. Not a medical device or a diagnostic tool.** Do not use its predictions to diagnose, rule out, grade or treat a brain tumor. No patient-level or prospective clinical validation is established.

| Recorded matrix accuracy | Correct predictions | Classes | Local inference |
| :---: | :---: | :---: | :---: |
| **94.56%** | **1,513 / 1,600** | **4** | CPU / compatible CUDA |
| Derived from recorded counts | Image-level, not patient-level | Three tumor labels + no tumor | Weights supplied locally |

## Demo

![Preprocessing and classification pipeline](docs/assets/pipeline.svg)

The original `predict.py` opens a local JPG, JPEG or PNG image, converts it to RGB, resizes it, normalizes it and displays a predicted class and score. The diagram explains the implemented workflow; it is not a live application screenshot. The score is the largest softmax probability, not calibrated medical confidence. No hosted inference service is provided.

The original repository also contains [binary-labelled sample images](results/sample_predictions.png) and a [historical Grad-CAM visualization](results/gradcam.png). Their exact model/run provenance and Grad-CAM implementation are not available in the supplied code. They are preserved as historical artifacts, not evidence of multiclass localization. No new MRI images are added by this update.

## Features

| Component | Implementation |
| --- | --- |
| Input | RGB conversion and fixed 224 × 224 resize |
| Training augmentation | Horizontal flip, rotation (15°), brightness/contrast jitter |
| Model | ImageNet-initialized ResNet-18 with a modified dense head |
| Learning | Full-model fine-tuning, Adam, cross-entropy loss |
| Output | Four image-level classes, softmax and argmax at inference |
| Interface | Tkinter file selection; Matplotlib image and score |
| Evaluation | Accuracy/loss curves, confusion matrix, one-vs-rest ROC curves |
| Validation | Recorded-metric checks, synthetic CPU CI, local trained-weight checks |

## Architecture

![ResNet-18 architecture](docs/assets/architecture.svg)

The original backbone is not frozen: `train.py` passes all parameters to Adam. The head contains Dropout(0.5), Linear(512 → 512), ReLU, Dropout(0.3) and Linear(512 → 4). The inference script constructs the matching head without downloading pretrained weights, loads a local state dictionary and switches to evaluation mode.

The four-class label order used by `predict.py` is `glioma`, `meningioma`, `notumor`, `pituitary`. The training script uses ImageFolder's class order. The original training dataset is needed to independently confirm the exact training labels and split.

## Technology stack

| Layer | Tools |
| --- | --- |
| Deep learning | PyTorch, Torchvision, ResNet-18 |
| Image processing | Pillow, Torchvision transforms |
| Evaluation | NumPy, scikit-learn, Matplotlib, seaborn |
| Desktop interface | Tkinter, Matplotlib |
| Reproducibility | Notebook, recorded figures, numeric matrix export |
| Testing | GitHub Actions, CPU-only smoke checks |

## Results

![Recorded evaluation dashboard](docs/assets/evaluation.svg)

All figures are historical recorded artifacts. The following metrics are calculated from the published [confusion matrix](results/confusion_matrix.png), not from a new inference run. This matrix contains 400 examples per class. Its diagonal totals 1,513 out of 1,600 (94.5625%). The original script computes its matrix from the last epoch's validation predictions and saves the final model, not a best-epoch checkpoint. The precise linkage of the recorded image to the supplied weight file cannot be independently proven without original per-image predictions and dataset.

| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Glioma | 400 | 99.39% | 81.75% | 89.71% |
| Meningioma | 400 | 93.69% | 96.50% | 95.07% |
| No tumor | 400 | 90.70% | 100.00% | 95.12% |
| Pituitary | 400 | 95.69% | 100.00% | 97.80% |
| **Macro average** | **1,600 total** | **94.87%** | **94.56%** | **94.43%** |

Glioma recall is lowest. The matrix contains 41 tumor-labelled images predicted as no tumor (39 glioma and 2 meningioma). These are image-level counts, not clinical patient outcomes.

[Numeric matrix](results/recorded/confusion_matrix.csv) · [Derived metrics](results/recorded/class_metrics.csv) · [Evidence and limitations](docs/RESULTS.md)

### Original training curves

| Accuracy | Loss |
| --- | --- |
| [![Recorded accuracy](results/accuracy.png)](results/accuracy.png) | [![Recorded loss](results/loss.png)](results/loss.png) |

The recorded curves show higher training accuracy than validation accuracy in later epochs. The earlier README reported a best validation accuracy of 95.88%, but numeric epoch logs are unavailable and the notebook has no saved outputs. That exact peak is not independently verified and is not the headline metric. The legacy 98.7% training accuracy and 0.037 final loss are not used as verified multiclass results.

### Original evaluation plots

| Confusion matrix | One-vs-rest ROC curves |
| --- | --- |
| [![Confusion matrix](results/confusion_matrix.png)](results/confusion_matrix.png) | [![ROC curves](results/roc_curve.png)](results/roc_curve.png) |

The ROC plot reports rounded AUC values of 0.97 (glioma), 0.99 (meningioma), 1.00 (no tumor) and 1.00 (pituitary). Underlying probabilities were not supplied, so exact AUC values are not independently recomputed; rounded 1.00 is not proof of perfect performance.

## Dataset and training

The original repository identifies the [Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) as its source. The exact version, preprocessing history, subject identities, duplicate handling and actual training counts have not been supplied. The earlier approximate dataset table is omitted rather than reconciling it speculatively with the 1,600-image matrix. The data directory is local-only. Follow dataset terms and verify permission before downloading or redistributing images.

| Setting | Source configuration |
| --- | --- |
| Backbone | ResNet-18, ImageNet initialization |
| Input | 224 × 224, RGB |
| Optimizer | Adam, learning rate 0.0003 |
| Loss | CrossEntropyLoss |
| Epochs | 10 |
| Batch size | 32 |
| Normalization | ImageNet mean and standard deviation |
| Validation | `data/raw/Testing` evaluated every epoch |
| Save policy | Final-epoch state dictionary |

Since the Testing directory is evaluated during training, an independent held-out test set is not established. A fixed patient-level split, duplicate check, calibration and external evaluation are future work.

## Local model artifacts

| File | Compatible architecture | Outputs |
| --- | --- | ---: |
| `brain_tumor_multiclass.pth` | ResNet-18, modified head (main project) | 4 |
| `brain_tumor_model.pth` | ResNet-18, modified head | 2 |
| `best_model.pth` | EfficientNet-B0, two-output classifier | 2 |

All three supplied files are kept in the private local backup, not in Git. Their [checksum manifest](results/recorded/model_manifest.json) records file identity and compatible architecture. Binary-model training scripts, preprocessing, label mappings and quantitative evaluation logs were not supplied. The binary models and historical extra plots are not combined with the four-class results.

## Project structure

```text
Brain-Tumor-Detection/
├── .github/
│   ├── scripts/                 # Artifact and inference checks
│   └── workflows/ci.yml
├── docs/
│   ├── assets/                  # Banner, architecture, pipeline, results
│   ├── SETUP.md
│   ├── RESULTS.md
│   └── TESTING.md
├── notebooks/
│   └── brain_tumor_training.ipynb
├── results/
│   ├── recorded/                # Numeric matrix, metrics, model checksums
│   └── *.png                    # Original figures (unchanged)
├── requirements/
│   ├── ci.txt
│   └── training.txt
├── train.py
├── predict.py
├── requirements.txt             # Original public dependency list
├── .gitignore
├── LICENSE
└── README.md
```

The local-only `models/` and `data/` directories are deliberately omitted from the public tree. No training is required when a trusted copy of the main weight file is already available.

## Getting started

Python 3.11 is the CI target. Create a clean CPU environment first; see [setup](docs/SETUP.md) for additional dependencies and CUDA considerations.

```powershell
git clone https://github.com/ritikyadav9818/Brain-Tumor-Detection.git
cd Brain-Tumor-Detection
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements/ci.txt
.\.venv\Scripts\python.exe .github/scripts/check_artifacts.py
.\.venv\Scripts\python.exe .github/scripts/smoke_inference.py
```

For actual model inference, place a trusted local `brain_tumor_multiclass.pth` inside `models/`. The weight file is not publicly distributed here. Run `python predict.py` in the activated environment on a desktop with Tkinter available. For all three supplied weights, run `python .github/scripts/smoke_inference.py --local`. The latter checks their exact identity and CPU execution, not predictive accuracy.

For training, use a scratch copy, install `requirements/training.txt`, obtain the intended dataset and follow [SETUP.md](docs/SETUP.md). Training can overwrite original weights and results. No retraining was performed for this update.

## Testing and reproducibility

Public [CPU CI](.github/workflows/ci.yml) verifies original artifacts, derived metrics and the inference path using temporary randomly initialized synthetic weights and artificial images. It does not download the original model, access datasets or perform a clinical evaluation. Local checks with supplied trained weights are separate. See [TESTING.md](docs/TESTING.md).

## Limitations and future work

- Classification is image-level; no lesion segmentation, grading, DICOM support or real-world clinical validation is established.
- Softmax scores are not calibrated uncertainty. Predictions can be wrong, including tumor-to-no-tumor errors.
- Dataset provenance, patient-level independence, external generalization and potential leakage are not independently established.
- Binary artifacts lack full training provenance; their recorded images and the Grad-CAM visualization are not evidence of clinical localization.
- Use only de-identified, authorized research images. The preserved original sample figures should be reviewed for burned-in metadata and distribution rights before further redistribution.

**Future work:** patient-level split and duplicate audit, independent evaluation, calibration, multiclass Grad-CAM implementation, controlled robustness experiments and reproducible training logs. None is claimed as implemented.

## Documentation

| Guide | Contents |
| --- | --- |
| [Setup](docs/SETUP.md) | CPU/GPU and trusted local weights |
| [Results](docs/RESULTS.md) | Metric provenance and limitations |
| [Testing](docs/TESTING.md) | Public synthetic checks vs local trained checks |

## Author

**Ritik Yadav** — Computer-vision research project exploring MRI image classification and transfer learning.

## License

The repository code is licensed under the MIT License. See [LICENSE](LICENSE). Dataset images and third-party model components may have separate terms.

## Acknowledgements

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) · [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) · [PyTorch](https://pytorch.org/).
