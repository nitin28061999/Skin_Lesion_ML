"""streamlit run app.py   (needs the weights in runs/ from train.py)"""
import json, numpy as np, pandas as pd, torch, streamlit as st
from pathlib import Path
from PIL import Image
from common import CLASSES, SEG_NAMES, CLS_NAMES, DEVICE, tensor
from models import seg_model, cls_model
from train import box

NAMES = {"akiec": "Actinic keratosis / intraepithelial carcinoma", "bcc": "Basal cell carcinoma",
         "bkl": "Benign keratosis", "df": "Dermatofibroma", "mel": "Melanoma",
         "nv": "Melanocytic nevus (mole)", "vasc": "Vascular lesion"}

st.set_page_config(page_title="Skin lesion ensemble", layout="wide")
st.title("Skin lesion segmentation and classification")
st.warning("Research demo, not a diagnosis. Results can be wrong, including missed melanoma. "
           "See a dermatologist about any new or changing spot, whatever this shows.")

runs = Path("runs")
need = [runs / f"{n}.pt" for n in SEG_NAMES + CLS_NAMES] + [runs / "ensemble.json"]
missing = [p.name for p in need if not p.exists()]
if missing:
    st.info("Train the models first, then copy the `runs` folder next to app.py. Missing: " + ", ".join(missing))
    st.stop()
cfg = json.loads((runs / "ensemble.json").read_text())

@st.cache_resource
def load():
    def get(build, name):
        m = build(name, pretrained=False)
        m.load_state_dict(torch.load(runs / f"{name}.pt", map_location=DEVICE, weights_only=True))
        return m.to(DEVICE).eval()
    return [get(seg_model, n) for n in SEG_NAMES], [get(cls_model, n) for n in CLS_NAMES]

@torch.no_grad()
def predict(img):
    seg, cls = load()
    s, c = cfg["seg_size"], cfg["cls_size"]
    x = tensor(img.resize((s, s)))[None].to(DEVICE)
    mask = torch.stack([m(x).sigmoid() for m in seg]).mean(0)[0, 0].cpu().numpy()
    x0, y0, x1, y1 = box(mask)
    w, h = img.size
    crop = img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    xc = tensor(crop.resize((c, c)))[None].to(DEVICE)
    probs = np.stack([m(xc).softmax(1)[0].cpu().numpy() for m in cls])
    return mask, crop, probs

file = st.file_uploader("Upload a dermoscopy image", type=["jpg", "jpeg", "png"])
st.caption("The models learn from dermatoscope images. Phone photos and non-skin images will give meaningless results.")
if file:
    img = Image.open(file).convert("RGB")
    with st.spinner("Running six models"):
        mask, crop, probs = predict(img)
    m = np.array(Image.fromarray((mask > .5).astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 0
    over = np.array(img)
    over[m] = (over[m] * .6 + np.array([255, 0, 120]) * .4).astype(np.uint8)
    a, b, c = st.columns(3)
    a.image(img, caption="Uploaded")
    b.image(over, caption="Segmented lesion" if m.any() else "No lesion found, using the whole image")
    c.image(crop, caption="Region sent to classifiers")

    final = np.array(cfg["cls_weights"]) @ probs
    top = int(final.argmax())
    st.subheader(f"Closest match: {NAMES[CLASSES[top]]}")
    st.write(f"Ensemble score {final[top]:.1%}. This is a model score, not the chance you have this condition.")
    if len({int(p.argmax()) for p in probs}) > 1:
        st.write("The three classifiers disagree, so treat this result with extra caution.")
    table = pd.DataFrame(np.vstack([probs, final]).T, index=[NAMES[k] for k in CLASSES],
                         columns=CLS_NAMES + ["Ensemble"]).sort_values("Ensemble", ascending=False)
    st.dataframe(table.style.format("{:.1%}"))

for title, f in (("Segmentation test scores", "seg_scores.csv"), ("Classification test scores", "cls_scores.csv")):
    if (runs / f).exists():
        with st.expander(title):
            st.dataframe(pd.read_csv(runs / f), hide_index=True)
