# Skin lesion segmentation and classification (ensemble learning)
**Research project only. Not a diagnostic tool.**

1. Segmentation: U-Net, U-Net++ and DeepLabV3+ probabilities are averaged.
2. Each image is cropped to the predicted lesion.
3. Classification: EfficientNet-B0, ResNet50 and DenseNet121, weighted soft voting (weights picked on validation).
4. Test scores are written to `docs/index.html`; runs are logged in MLflow.

## Run on Google Colab (Runtime > Change runtime type > GPU)
Upload `kaggle.json` (Kaggle > Settings > API) and this zip, then run:
```
!unzip -q skin-lesion-ensemble.zip -d skin
%cd skin
!pip install -q -r requirements.txt
!mkdir -p ~/.kaggle && cp ../kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 -p data --unzip
!kaggle datasets download -d tschandl/ham10000-lesion-segmentations -p data --unzip
!python train.py --data data
```
Six models are trained. Copy `runs/` and `docs/` to Drive afterwards; Colab sessions can disconnect.

## Limits
HAM10000 is mostly one class (nv) and has limited skin-tone diversity. No external validation.
Check the dataset licence (non-commercial) before reuse.

## App
Download the whole `runs/` folder from Colab into the project folder, then:
```
pip install -r requirements.txt
streamlit run app.py
```
