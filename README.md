# PH² Skin Lesion Research Prototype

**Research and education only. Not a diagnostic tool. Do not use for patient care.**

This project trains an image segmentation and three-class skin-lesion classification ensemble using PH². It is a research baseline, not a clinical decision-support product. The Streamlit app requires a research-only acknowledgment and warns against uploading identifiable patient images.

## Model and data

- Classes: common nevus, atypical nevus, and melanoma.
- Dataset: 200 PH² images with lesion masks.
- Fixed split: 140 train, 30 validation, and 30 test images.
- Segmentation: U-Net/ResNet34, U-Net++/EfficientNet-B0, and DeepLabV3+/ResNet50.
- Classification: EfficientNet-B0, ResNet50, and DenseNet121 with equal-weight soft voting.
- The test split contains only six melanoma images. The project has no independent multi-site or prospective clinical validation.

The latest held-out test results are in `runs/seg_scores.csv` and `runs/cls_scores.csv`; `docs/index.html` contains a readable report. These small-sample results do not establish safety or clinical utility. Classifier outputs are raw, uncalibrated model scores, not patient-specific probabilities.

## Data layout

The dataset itself is not included in Git. The project expects the original PH² images and masks at paths recorded in `data/processed/ph2_splits.csv`. The manifest must contain exactly 200 unique image IDs with 140/30/30 train/validation/test assignments. Review the dataset's applicable terms before reuse.

Validate the manifest and referenced files:

```powershell
python verify_ph2_manifest.py
```

## Train

Use a Python environment with the dependencies in `requirements.txt`. For GPU training, install a CUDA-enabled PyTorch build compatible with the NVIDIA driver, then confirm `torch.cuda.is_available()` is true in that same environment.

```powershell
python -m pip install -r requirements.txt
python train.py --data data --epochs 15 --batch 4
```

The training pipeline uses early stopping and writes six model checkpoints and ensemble configuration to `runs/`. Scores and the HTML report are written to `runs/` and `docs/`. To reuse already completed model checkpoints after an interrupted run:

```powershell
python train.py --data data --epochs 15 --batch 4 --resume-completed
```

## Run the research demonstration

```powershell
python -m streamlit run app.py
```

Only use public, synthetic, or otherwise authorized research images. Do not upload identifiable patient images. Do not use the output to diagnose, rule out disease, or make treatment, referral, or other patient-care decisions.

## Clinical-use boundary

This software has not been established as safe or effective for diagnosis or clinical decision-making. Clinical investigation, product-specific Indian regulatory review, representative external validation, quality processes, and appropriate approvals would be required before any clinical use or diagnostic claim. See [`docs/clinical_readiness_gap_review.md`](docs/clinical_readiness_gap_review.md) for the current gap review and proposed next steps.
