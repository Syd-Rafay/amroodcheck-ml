"""Single-page local Streamlit demo app for guava ripeness classification.

Run locally with:
    .venv/bin/streamlit run app.py --server.address localhost
"""

import io
import sys
import tempfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from baselines import NAMES
from cnn import NORMALIZE, network
from evaluate_own import OWN_PATTERN, foreground_features
from gradcam import explain as gradcam_explain
from inventory import CLASSES
from preprocess import ROOT, prepare

LABEL_NAMES = [c[2] for c in CLASSES]  # ['unripe', 'semi-ripe', 'ripe']
MIN_FOREGROUND_FRACTION = 0.01
OWN_DIR = ROOT / "data/own"


@st.cache_resource
def load_cnn(white_balance: bool):
    suffix = "_wb" if white_balance else ""
    torch.set_num_threads(2)
    model = network(pretrained=False)
    model.load_state_dict(torch.load(ROOT / f"outputs/models/cnn{suffix}.pt", weights_only=True))
    model.eval()
    return model


@st.cache_resource
def load_tabular_model(model_key: str, white_balance: bool):
    suffix = "_wb" if white_balance else ""
    return joblib.load(ROOT / f"outputs/models/{model_key}{suffix}.joblib")


def run_prediction(raw_bytes: bytes, model_choice: str, white_balance: bool, show_gradcam: bool = False):
    with Image.open(io.BytesIO(raw_bytes)) as img:
        original = ImageOps.exif_transpose(img).convert("RGB")

    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        try:
            model_input, mask = prepare(tmp.name, white_balance=white_balance)
        except ValueError:
            return {
                "original": original,
                "model_input": None,
                "found": False,
                "predicted": None,
                "probs": None,
                "confidence": None,
                "note": "No foreground mask detected.",
            }

    if float(mask.mean()) < MIN_FOREGROUND_FRACTION:
        return {
            "original": original,
            "model_input": model_input,
            "found": False,
            "predicted": None,
            "probs": None,
            "confidence": None,
            "note": "Foreground mask is almost empty.",
        }

    wb_suffix = "_wb" if white_balance else ""
    gradcam_overlay = None
    gradcam_error = None

    if model_choice == "MobileNetV2 CNN":
        model = load_cnn(white_balance)
        if show_gradcam:
            with tempfile.NamedTemporaryFile(suffix=".png") as tmp_cam:
                tmp_cam.write(raw_bytes)
                tmp_cam.flush()
                try:
                    cam_result = gradcam_explain(tmp_cam.name, white_balance=white_balance, model=model)
                    probs = cam_result["probabilities"]
                    gradcam_overlay = cam_result["overlay"]
                except RuntimeError as error:
                    gradcam_error = str(error)
                    with torch.no_grad():
                        probs = model(NORMALIZE(model_input).unsqueeze(0)).softmax(dim=1)[0].numpy()
        else:
            with torch.no_grad():
                probs = model(NORMALIZE(model_input).unsqueeze(0)).softmax(dim=1)[0].numpy()
        best_idx = int(probs.argmax())
        note = "softmax confidence is not calibrated"
    elif model_choice == "Random Forest":
        model = load_tabular_model("forest", white_balance)
        feats = pd.DataFrame([foreground_features(model_input, mask)], columns=[name + wb_suffix for name in NAMES])
        probs = model.predict_proba(feats)[0]
        best_idx = int(model.predict(feats)[0])
        note = "tree vote fraction; not calibrated"
    else:
        model = load_tabular_model("svm", white_balance)
        feats = pd.DataFrame([foreground_features(model_input, mask)], columns=[name + wb_suffix for name in NAMES])
        probs = model.predict_proba(feats)[0]
        best_idx = int(model.predict(feats)[0])
        note = "Platt-scaled SVM probability; not calibrated"

    return {
        "original": original,
        "model_input": model_input,
        "found": True,
        "predicted": LABEL_NAMES[best_idx],
        "probs": probs,
        "confidence": float(probs[best_idx]),
        "note": note,
        "gradcam_overlay": gradcam_overlay,
        "gradcam_error": gradcam_error,
    }


def save_to_own(raw_bytes: bytes, target_name: str):
    clean_name = target_name.strip()
    if not clean_name:
        return False, "Please enter a file name first (e.g. AK-U1_03.jpg)."
    if not OWN_PATTERN.fullmatch(clean_name):
        return False, f"'{clean_name}' must match INITIALS-STAGE-NUMBER_##.jpg (e.g. AK-U1_03.jpg)."
    OWN_DIR.mkdir(parents=True, exist_ok=True)
    dest = OWN_DIR / clean_name
    if dest.exists():
        return False, f"Refused: '{dest.relative_to(ROOT)}' already exists."
    dest.write_bytes(raw_bytes)
    return True, f"Saved to {dest.relative_to(ROOT)}"


def render_image_card(item_key: str, filename: str, raw_bytes: bytes, model_choice: str, white_balance: bool, show_gradcam: bool):
    st.subheader(filename)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            preview = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        st.error(f"Could not read '{filename}' as an image ({error}).")
        st.divider()
        return
    st.image(preview, caption="Preview (choose true stage before predicting)", width=240)

    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    with ctrl_col1:
        true_stage = st.selectbox("True stage (optional)", options=["unknown", "unripe", "semi-ripe", "ripe"], index=0, key=f"true_{item_key}")
    with ctrl_col2:
        st.write("")
        predict_clicked = st.button("Predict", key=f"pred_{item_key}", type="primary")

    pred_store = st.session_state.setdefault("predictions", {})
    if predict_clicked:
        result = run_prediction(
            raw_bytes,
            model_choice,
            white_balance,
            show_gradcam=(show_gradcam and model_choice == "MobileNetV2 CNN"),
        )
        pred_store[item_key] = {
            "result": result,
            "model": model_choice,
            "white_balance": white_balance,
            "true_stage": true_stage,
        }
        if result["found"]:
            correct_val = "N/A" if true_stage == "unknown" else ("Yes" if result["predicted"] == true_stage else "No")
            st.session_state.setdefault("results", []).append({
                "filename": filename,
                "model": model_choice,
                "white_balance": "On" if white_balance else "Off",
                "predicted": result["predicted"],
                "true": true_stage,
                "confidence": f"{result['confidence']:.1%}",
                "correct?": correct_val,
            })
        else:
            st.session_state.setdefault("results", []).append({
                "filename": filename,
                "model": model_choice,
                "white_balance": "On" if white_balance else "Off",
                "predicted": "No guava found",
                "true": true_stage,
                "confidence": "—",
                "correct?": "—",
            })

    if item_key in pred_store:
        entry = pred_store[item_key]
        res = entry["result"]
        if not res["found"]:
            st.error("No guava found")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(res["original"], caption="Original", use_container_width=True)
            with col2:
                if res["model_input"] is not None:
                    st.image(res["model_input"], caption="Model input (mask)", use_container_width=True)
                else:
                    st.info("No foreground mask detected.")
            with col3:
                st.warning(res["note"])
        else:
            pred_label = res["predicted"]
            conf_pct = f"{res['confidence']:.1%}"
            shown_true = entry["true_stage"]
            head_col1, head_col2 = st.columns([2, 1])
            with head_col1:
                st.markdown(f"### Prediction: **{pred_label.upper()}** ({conf_pct})")
                st.caption(res["note"])
            with head_col2:
                if shown_true == "unknown":
                    st.info(f"Model: {entry['model']}")
                elif pred_label == shown_true:
                    st.success(f"Correct (True: {shown_true})")
                else:
                    st.error(f"Incorrect (True: {shown_true})")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(res["original"], caption="Original", use_container_width=True)
            with col2:
                st.image(res["model_input"], caption="Model input (224x224 masked)", use_container_width=True)
            with col3:
                fig, ax = plt.subplots(figsize=(4, 3))
                ax.bar(LABEL_NAMES, res["probs"])
                ax.set_ylim(0, 1)
                ax.set_ylabel("Probability")
                ax.set_title("Class probabilities")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            if res.get("gradcam_overlay") is not None:
                st.image(res["gradcam_overlay"], caption="Grad-CAM overlay (MobileNetV2 features[-1])", width=260)
            elif res.get("gradcam_error"):
                st.error(res["gradcam_error"])

        with st.expander("Save to data/own/ (test set only)"):
            target_name = st.text_input("Filename (e.g. AK-U1_03.jpg)", key=f"save_name_{item_key}")
            if st.button("Save photo", key=f"save_btn_{item_key}"):
                ok, msg = save_to_own(raw_bytes, target_name)
                st.success(msg) if ok else st.error(msg)

    st.divider()


def main():
    st.set_page_config(page_title="AmroodCheck", layout="wide")
    st.title("AmroodCheck — Guava Ripeness Classifier")
    st.caption("Local offline inference using saved SVM, Random Forest, or MobileNetV2 models.")

    with st.sidebar:
        st.header("Settings")
        model_choice = st.selectbox("Model", ["MobileNetV2 CNN", "SVM", "Random Forest"], index=0)
        white_balance = st.checkbox("White balance (border pixels)", value=False)
        show_gradcam = False
        if model_choice == "MobileNetV2 CNN":
            show_gradcam = st.checkbox("Show Grad-CAM overlay", value=True)
        else:
            st.caption("Grad-CAM is available for MobileNetV2 CNN only.")

    uploads = st.file_uploader(
        "Upload guava image(s)",
        type=["jpg", "jpeg", "png", "heic", "heif"],
        accept_multiple_files=True,
    )
    if uploads:
        for idx, up in enumerate(uploads):
            render_image_card(f"up_{idx}_{up.name}", up.name, up.getvalue(), model_choice, white_balance, show_gradcam)

    if st.session_state.get("results"):
        st.subheader("Session predictions")
        st.dataframe(pd.DataFrame(st.session_state["results"]), use_container_width=True)


if __name__ == "__main__":
    main()
