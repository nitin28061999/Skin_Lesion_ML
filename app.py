"""Run with: streamlit run app.py"""
import json
import numpy as np
import pandas as pd
import torch
import streamlit as st

from pathlib import Path
from PIL import Image

from common import CLASSES, SEG_NAMES, CLS_NAMES, DEVICE, tensor
from models import seg_model, cls_model


NAMES = {
    "common_nevus": "Common nevus",
    "atypical_nevus": "Atypical nevus",
    "melanoma": "Melanoma",
}

st.set_page_config(page_title="PH2 Skin Lesion Ensemble", layout="wide")
st.title("PH² Skin Lesion Segmentation and Classification")

st.warning(
    "Research and educational demonstration only — NOT a diagnostic tool. "
    "Predictions can be wrong, including missed melanoma. "
    "Do not use this application to diagnose, exclude, or delay medical care. "
    "Consult a qualified dermatologist about any concerning, new, or changing lesion."
)

st.info(
    "Research baseline: trained on the PH² dataset (200 images; three lesion classes). "
    "The held-out test split contains 30 images, including only 6 melanoma images. "
    "There is no independent multi-site or prospective clinical validation. "
    "Reported scores are not estimates of clinical performance."
)

with st.expander("Held-out research results"):
    st.write(
        "On the 30-image test split, the classification ensemble had 0.800 accuracy, "
        "0.802 macro F1, and 0.944 ROC AUC. Melanoma recall was 0.833 (5 of 6 cases). "
        "The segmentation ensemble Dice score was 0.938. These small-sample results "
        "have substantial uncertainty and do not establish safety or clinical utility."
    )

research_acknowledged = st.checkbox(
    "I understand this is a research-only demonstration. I will not use its outputs "
    "for patient care, diagnosis, treatment, or referral decisions, and I will not "
    "upload identifiable patient images."
)

if not research_acknowledged:
    st.info("Acknowledge the research-only limits to explore the demonstration.")
    st.stop()

runs = Path("runs")

need = (
    [runs / f"{n}.pt" for n in SEG_NAMES + CLS_NAMES]
    + [runs / "ensemble.json"]
)

missing = [p.name for p in need if not p.exists()]

if missing:
    st.info(
        "Train the models first, then make the runs folder available next to app.py. "
        "Missing files: " + ", ".join(missing)
    )
    st.stop()

cfg = json.loads((runs / "ensemble.json").read_text())

if len(CLASSES) != 3 or set(CLASSES) != set(NAMES):
    st.error("The configured class names do not match the PH² application.")
    st.stop()

weights = np.asarray(cfg["cls_weights"], dtype=np.float32)

if weights.shape != (len(CLS_NAMES),):
    st.error("Classifier ensemble weights do not match the classifier models.")
    st.stop()

if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
    st.error("Classifier ensemble weights are invalid.")
    st.stop()

weights = weights / weights.sum()


@st.cache_resource
def load():
    def get(build, name):
        model = build(name, pretrained=False)
        state = torch.load(
            runs / f"{name}.pt",
            map_location=DEVICE,
            weights_only=True,
        )
        model.load_state_dict(state)
        return model.to(DEVICE).eval()

    segmenters = [get(seg_model, n) for n in SEG_NAMES]
    classifiers = [get(cls_model, n) for n in CLS_NAMES]

    return segmenters, classifiers


@torch.no_grad()
def predict(img):
    segmenters, classifiers = load()

    seg_size = int(cfg["seg_size"])
    cls_size = int(cfg["cls_size"])

    # Segmentation operates independently on the resized full image.
    x_seg = tensor(img.resize((seg_size, seg_size)))[None].to(DEVICE)

    mask = torch.stack(
        [model(x_seg).sigmoid() for model in segmenters]
    ).mean(0)[0, 0].cpu().numpy()

    # Classification uses the complete image, not a segmentation-derived crop.
    x_cls = tensor(img.resize((cls_size, cls_size)))[None].to(DEVICE)

    probabilities = np.stack(
        [model(x_cls).softmax(1)[0].cpu().numpy() for model in classifiers]
    )

    return mask, probabilities


file = st.file_uploader(
    "Upload a research image",
    type=["jpg", "jpeg", "png"],
)

st.caption(
    "For demonstration, use only public, synthetic, or otherwise authorized research images. "
    "The models were developed using PH² dermoscopic images. Phone photographs and "
    "non-dermoscopic images are outside the research scope."
)

if file:
    try:
        img = Image.open(file).convert("RGB")

        with st.spinner("Running three segmentation and three classification models..."):
            mask, probs = predict(img)

        mask_image = Image.fromarray(
            (mask > 0.5).astype(np.uint8) * 255
        ).resize(img.size, Image.NEAREST)

        binary_mask = np.asarray(mask_image) > 0

        overlay = np.asarray(img).copy()
        overlay[binary_mask] = (
            overlay[binary_mask] * 0.6
            + np.array([255, 0, 120]) * 0.4
        ).astype(np.uint8)

        a, b = st.columns(2)
        a.image(img, caption="Uploaded dermoscopic image")
        b.image(
            overlay,
            caption="Segmentation overlay"
            if binary_mask.any()
            else "No lesion region predicted",
        )

        final = weights @ probs
        top = int(final.argmax())

        st.subheader(f"Highest-scoring research label: {NAMES[CLASSES[top]]}")
        st.write(
            f"Raw ensemble model score: {final[top]:.1%}. "
            "This score is not calibrated and is not the probability that a person has a disease."
        )

        if len({int(p.argmax()) for p in probs}) > 1:
            st.warning(
                "The three classifiers disagree. "
                "This indicates model uncertainty and should not be interpreted clinically."
            )

        table = pd.DataFrame(
            np.vstack([probs, final]).T,
            index=[NAMES[k] for k in CLASSES],
            columns=CLS_NAMES + ["Ensemble"],
        ).sort_values("Ensemble", ascending=False)

        st.subheader("Classification scores")
        st.dataframe(table.style.format("{:.1%}"))

        st.caption(
            "Classification uses the complete resized image independently "
            "of the segmentation output."
        )

    except Exception as exc:
        st.error(f"Could not process this image: {exc}")


for title, filename in (
    ("Segmentation test scores", "seg_scores.csv"),
    ("Classification test scores", "cls_scores.csv"),
):
    if (runs / filename).exists():
        with st.expander(title):
            st.dataframe(
                pd.read_csv(runs / filename),
                hide_index=True,
            )
