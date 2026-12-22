"""Front end. Run from the repository root: streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedact.config import CLASS_NAMES, Config  # noqa: E402
from fedact.gradcam import grad_cam, overlay  # noqa: E402
from fedact.models import MODEL_NAMES, build_model  # noqa: E402

OUT = ROOT / "outputs"
RESULTS, FIGURES, CHECKPOINTS = OUT / "results", OUT / "figures", OUT / "checkpoints"
st.set_page_config(page_title="Federated driver activity recognition", layout="wide")


@st.cache_resource
def load_model(name: str):
    model = build_model(name, pretrained=False)
    path = CHECKPOINTS / f"{name}__unequal_fedavg.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def to_tensor(image: Image.Image, size: int) -> torch.Tensor:
    image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image).transpose(2, 0, 1))


def predict_page():
    available = [m for m in MODEL_NAMES if (CHECKPOINTS / f"{m}__unequal_fedavg.pt").exists()]
    if not available:
        st.info("No trained model found. Run the notebook, then unzip fedact_outputs.zip "
                "in the repository root.")
        return
    info = RESULTS / "run_info.json"
    size = json.loads(info.read_text())["config"]["image_size"] if info.exists() else Config().image_size
    left, right = st.columns(2)
    with left:
        name = st.selectbox("Model", available, format_func=MODEL_NAMES.get)
        file = st.file_uploader("Photo of a driver, taken from the passenger side",
                                type=["jpg", "jpeg", "png"])
    if file is None:
        return
    image = to_tensor(Image.open(file), size)
    cam, cls, probs = grad_cam(load_model(name), image, torch.device("cpu"))
    with left:
        a, b = st.columns(2)
        a.image(image.permute(1, 2, 0).numpy(), caption="Model input", width="stretch")
        b.image(overlay(image, cam), caption="Regions the model used", width="stretch", clamp=True)
    with right:
        st.metric("Predicted activity", CLASS_NAMES[cls], f"{probs[cls]:.0%} confidence",
                  delta_color="off", delta_arrow="off")
        table = pd.DataFrame({"Activity": CLASS_NAMES, "Probability": probs})
        st.bar_chart(table, x="Activity", y="Probability", horizontal=True, sort="-Probability")
        st.caption("The model always picks one of these ten activities, even for an unrelated photo. "
                   "It is a course project and not a safety system.")


def results_page():
    if not (RESULTS / "summary.csv").exists():
        st.info("No results found. Run the notebook, then unzip fedact_outputs.zip "
                "in the repository root.")
        return
    summary = pd.read_csv(RESULTS / "summary.csv")
    model = st.selectbox("Model", summary["model"].unique(), key="results_model")
    rows = summary[summary["model"] == model]
    st.subheader("Methods")
    st.dataframe(rows[["method", "test_acc_mean", "test_acc_std", "test_macro_f1_mean",
                       "low_acc_mean", "high_acc_mean", "gap_mean"]].rename(columns={
        "method": "Method", "test_acc_mean": "Unseen-driver accuracy", "test_acc_std": "SD over seeds",
        "test_macro_f1_mean": "Macro-F1", "low_acc_mean": "Accuracy, least data",
        "high_acc_mean": "Accuracy, most data", "gap_mean": "Gap"}).round(3),
        hide_index=True, width="stretch")
    st.subheader("Accuracy per driver")
    clients = pd.read_csv(RESULTS / "per_client.csv")
    method = st.selectbox("Method", rows["method"])
    chosen = clients[(clients["model"] == model) & (clients["method"] == method)]
    st.scatter_chart(chosen, x="train_images", y="holdout_acc",
                     x_label="Training images from this driver", y_label="Accuracy on held-out images")
    st.subheader("Figures")
    key = {v: k for k, v in MODEL_NAMES.items()}[model]
    for name in ["client_sizes", f"curves_{key}", f"confusion_matrix_{key}", f"roc_{key}"]:
        path = FIGURES / f"{name}.png"
        if path.exists():
            st.image(str(path), width=850)


st.title("Federated driver activity recognition")
st.write("Each driver trains on their own photos. Only model weights are shared and averaged.")
first, second = st.tabs(["Try the model", "Results"])
with first:
    predict_page()
with second:
    results_page()
