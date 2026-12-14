"""Streamlit demo for RealWaste classification with Grad-CAM and optional LIME."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare_splits import REALWASTE_CLASSES
from src.models.classifiers import SUPPORTED_MODELS
from src.xai.explain import (
    compute_gradcam_overlay,
    compute_lime_explanation,
    load_trained_model,
)

st.set_page_config(page_title="RealWaste Classifier & XAI", layout="wide")


@st.cache_resource
def get_cached_model(model_name: str, ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_trained_model(model_name, ckpt_path, device)
    return model, checkpoint, device


@st.cache_data
def load_test_manifest(manifest_path: str) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    return df[df["split"] == "test"].reset_index(drop=True)


def load_model_metrics(model_name: str) -> dict | None:
    metrics_path = PROJECT_ROOT / "artifacts" / "models" / model_name / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    st.title("RealWaste 9-Class Classifier & Explainability")
    st.caption("Upload a waste image or sample from the held-out test split to inspect predictions and Grad-CAM attributions.")

    with st.sidebar:
        st.header("Configuration")
        default_order = ["efficientnet_b0", "mobilenet_v3_large", "baseline_cnn"]
        available_models = [
            m for m in default_order if (PROJECT_ROOT / "artifacts" / "models" / m / "best_model.pt").exists()
        ] or list(SUPPORTED_MODELS)

        model_name = st.selectbox("Model Checkpoint", available_models, index=0)
        ckpt_path = PROJECT_ROOT / "artifacts" / "models" / model_name / "best_model.pt"

        source_mode = st.radio("Image Source", ["Pick from Test Split", "Upload Image"])
        explain_mode = st.selectbox(
            "Grad-CAM Target Class",
            ["Predicted Class", *REALWASTE_CLASSES],
            index=0,
        )
        run_lime = st.checkbox("Also compute LIME superpixels (~1-3s)", value=False)

        metrics = load_model_metrics(model_name)
        if metrics is not None:
            st.divider()
            st.subheader("Test Benchmark")
            st.metric("Test Accuracy", f"{metrics['accuracy']:.2%}")
            st.metric("Test Macro F1", f"{metrics['macro_f1']:.4f}")
            st.caption(
                f"Checkpoint: {metrics['checkpoint_size_mb']:.2f} MB | "
                f"Latency (bs=1): {metrics['inference_latency']['batch_1']['ms_per_image']:.2f} ms/img"
            )

    if not ckpt_path.exists():
        st.error(f"Checkpoint not found at `{ckpt_path}`. Run training first.")
        return

    model, checkpoint, device = get_cached_model(model_name, str(ckpt_path))
    image_size = int(checkpoint.get("image_size", 224))
    class_names = checkpoint.get("class_names", list(REALWASTE_CLASSES))

    pil_image: Image.Image | None = None
    true_label: str | None = None
    image_caption = ""

    if source_mode == "Upload Image":
        uploaded = st.file_uploader("Upload an image (JPG / PNG)", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            pil_image = Image.open(uploaded).convert("RGB")
            image_caption = uploaded.name
    else:
        manifest_path = PROJECT_ROOT / "artifacts" / "splits" / "realwaste_splits.csv"
        if not manifest_path.exists():
            st.error(f"Manifest not found at `{manifest_path}`.")
            return
        test_df = load_test_manifest(str(manifest_path))
        cls_filter = st.sidebar.selectbox("Filter Test Class", ["All", *REALWASTE_CLASSES])
        filtered_df = test_df if cls_filter == "All" else test_df[test_df["label"] == cls_filter].reset_index(drop=True)
        options = [f"{i}: {row['label']} ({Path(row['filepath']).name})" for i, row in filtered_df.iterrows()]
        chosen = st.sidebar.selectbox("Test Image", options)
        chosen_idx = int(chosen.split(":", 1)[0])
        chosen_row = filtered_df.iloc[chosen_idx]
        img_path = PROJECT_ROOT / chosen_row["filepath"]
        pil_image = Image.open(img_path).convert("RGB")
        true_label = str(chosen_row["label"])
        image_caption = str(chosen_row["filepath"])

    if pil_image is None:
        st.info("Select or upload an image to run inference.")
        return

    target_idx = None if explain_mode == "Predicted Class" else class_names.index(explain_mode)
    orig_uint8, cam_uint8, pred_idx, probs = compute_gradcam_overlay(
        model=model,
        model_name=model_name,
        pil_image=pil_image,
        device=device,
        image_size=image_size,
        target_class=target_idx,
    )
    pred_label = class_names[pred_idx]
    pred_conf = float(probs[pred_idx])

    col_info1, col_info2, col_info3 = st.columns(3)
    col_info1.metric("Predicted Class", pred_label)
    col_info2.metric("Confidence", f"{pred_conf:.2%}")
    if true_label is not None:
        match_text = "Correct" if pred_label == true_label else "Misclassified"
        col_info3.metric("Ground Truth", f"{true_label} ({match_text})")
    else:
        col_info3.metric("Device", str(device).upper())

    if run_lime:
        c1, c2, c3 = st.columns(3)
        lime_uint8, _ = compute_lime_explanation(
            model=model,
            pil_image=pil_image,
            device=device,
            image_size=image_size,
            target_class=pred_idx if target_idx is None else target_idx,
            num_samples=250,
        )
        c1.image(orig_uint8, caption=f"Input ({image_caption})", width="stretch")
        c2.image(cam_uint8, caption=f"Grad-CAM ({explain_mode})", width="stretch")
        c3.image(lime_uint8, caption="LIME Top Superpixels", width="stretch")
    else:
        c1, c2 = st.columns(2)
        c1.image(orig_uint8, caption=f"Input ({image_caption})", width="stretch")
        c2.image(cam_uint8, caption=f"Grad-CAM ({explain_mode})", width="stretch")

    st.subheader("Top-3 Class Probabilities")
    top3_indices = probs.argsort()[::-1][:3]
    top3_df = pd.DataFrame(
        [
            {"Class": class_names[int(i)], "Probability": float(probs[int(i)])}
            for i in top3_indices
        ]
    )
    st.dataframe(
        top3_df.style.format({"Probability": "{:.2%}"}),
        hide_index=True,
        width="stretch",
    )
    st.bar_chart(top3_df.set_index("Class"))


if __name__ == "__main__":
    main()
