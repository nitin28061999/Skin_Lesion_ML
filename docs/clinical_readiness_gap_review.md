# Clinical readiness gap review

**Status:** Research prototype. Not for patient care or clinical decision-making.

**Proposed target:** An adjunctive second read for a clinician reviewing a dermoscopic skin-lesion image. The clinician remains responsible for the diagnosis and management decision. This intended use is a working proposal and needs review by practicing dermatologists and Indian medical-device regulatory specialists.

## Current project baseline

- Dataset: PH², 200 images total, split into 140 training, 30 validation, and 30 test images.
- Classification: common nevus, atypical nevus, and melanoma.
- Segmentation: three models with an ensemble Dice score of 0.938 on the 30-image test split.
- Classification: three models with an ensemble accuracy of 0.800, macro F1 of 0.802, ROC AUC of 0.944, and melanoma recall of 0.833 on the 30-image test split.
- The test split contains six melanoma images. These results are therefore preliminary and have wide uncertainty; they do not establish clinical performance.
- The Streamlit interface uploads an image and displays class scores and a highest-scoring class. It does not currently establish calibrated disease probabilities, image-quality suitability, out-of-distribution detection, or a clinically validated abstention policy.

## Gaps before an Indian clinical investigation

1. **Freeze the intended use.** Define eligible users, patient population, lesion types, imaging hardware, care setting, role in the second-read workflow, exclusions, and what the software must never decide. Confirm the language and claims with dermatologists and regulatory specialists.
2. **Build representative evidence.** Establish access to multi-site clinical images with pathology-confirmed reference labels where appropriate. Plan independent patient-level development and external test cohorts. Characterize age, sex, skin tone, lesion site, image device, care setting, and disease prevalence. Avoid splitting images from the same patient or lesion across partitions.
3. **Predefine clinical endpoints and sample size.** Dermatologists should set clinically justified target sensitivity and specificity, especially for melanoma. Predefine confidence intervals, PPV/NPV at intended-use prevalence, calibration, subgroup analyses, and handling of missing, poor-quality, or unsupported images. Size the prospective study around those endpoints rather than model convenience.
4. **Validate the workflow prospectively.** Begin with a silent-mode study where predictions do not affect care. Then, if justified and approved, evaluate clinician-plus-model performance and workflow effects under a controlled protocol. Track missed disease, unnecessary escalations, disagreement, and model abstentions.
5. **Add safety controls.** Implement image quality checks, supported-input checks, an explicit abstain/uncertain outcome, calibrated outputs, model and dataset version display, clinician override, and clear behavior when models disagree. Do not present raw softmax scores as patient-specific probabilities.
6. **Establish product controls.** Define software requirements, traceability, verification and validation, risk management, change control, cybersecurity, access control, audit records, data retention, complaint handling, and post-deployment performance monitoring.
7. **Confirm regulatory pathway.** CDSCO's 2026 Medical Device Software guidance says software intended for medical purposes, including diagnosis, can fall under Medical Device Software under the Medical Devices Rules, 2017. Obtain a product-specific classification and submission plan from qualified Indian regulatory specialists before clinical investigation, distribution, or diagnostic claims.

## Immediate engineering sequence

1. Keep the app and model marked as research-only; do not use them on patients.
2. Write and approve the intended-use and hazard-analysis documents with clinical collaborators.
3. Build a data-governance and annotation protocol before collecting or importing patient data.
4. Add reproducible cohort manifests, leakage checks, confidence intervals, calibration analysis, and subgroup reporting.
5. Create a separate, access-controlled clinical-study build only after ethics, site, and regulatory approvals are in place.

## Regulatory source

CDSCO, *Guidance document on Medical Device Software under MDR-2017*, Doc. No. CDSCO/MD/GD/MDSW/01/2026: https://www.cdsco.gov.in/opencms/export/sites/CDSCO_WEB/Pdf-documents/Guidance-document-on-Medical-Device-Software-under-MDR-2017.pdf
