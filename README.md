# AmroodCheck — Guava Ripeness Classifier

Course project, built with AI coding tools. Three-stage guava ripeness classification (`0 unripe`, `1 semi-ripe`, `2 ripe`) using color baselines (SVM, Random Forest) and MobileNetV2 + Grad-CAM, with an offline-capable Streamlit web demo, FastAPI local server, and iOS 16 SwiftUI app.

Saved validation results (`51` images, `validation` split) are recorded in [`outputs/comparison.csv`](outputs/comparison.csv) (`0.980`–`1.000` accuracy across `svm`, `forest`, and `cnn` with/without white balance).

## Setup (Python 3.11 `.venv`)

```sh
cd guava_ai
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run Streamlit App

```sh
.venv/bin/streamlit run app.py --server.address localhost
```

## Run FastAPI Local Server (for iOS app)

```sh
.venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000
```

## Offline CLI Prediction & Grad-CAM

```sh
.venv/bin/python predict.py data/own/AK-R1_01.jpg --save outputs/figures/pred_sample.png
.venv/bin/python predict.py --folder data/own --save outputs/figures/folder_predictions.png
.venv/bin/python src/gradcam.py data/own/AK-R1_01.jpg
```
