"""Condition-aware vehicle detection demo.

Upload a traffic camera image and compare the YOLO26 baseline with the proposed
condition-aware model: detections, counts by vehicle type, density level and day/night.
Run locally with:  streamlit run app.py
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).parent
MODELS = {
    "YOLO26 baseline": (ROOT / "models" / "baseline.pt", 0.65),
    "Proposed (condition-aware)": (ROOT / "models" / "proposed.pt", 0.60),
}
NAMES = ["car", "bus", "van", "others"]
COLORS = [(0, 200, 0), (255, 140, 0), (0, 120, 255), (220, 0, 220)]  # RGB per type
NIGHT_T = 108  # mean-brightness threshold chosen on training frames (97.4% test accuracy)
EXAMPLES = {
    "Sunny": ROOT / "examples" / "sunny.jpg",
    "Cloudy": ROOT / "examples" / "cloudy.jpg",
    "Rainy": ROOT / "examples" / "rainy.jpg",
    "Night": ROOT / "examples" / "night.jpg",
}


@st.cache_resource
def load_models():
    return {name: (YOLO(str(path)), thr) for name, (path, thr) in MODELS.items()}


def density(n):
    return "Low" if n <= 4 else ("Medium" if n <= 7 else "High")


def day_or_night(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    keep = ~(np.abs(img.astype(int) - 114) <= 3).all(-1)  # skip grayed ignored regions
    bright = float(gray[keep].mean() if keep.any() else gray.mean())
    return ("Night" if bright < NIGHT_T else "Day"), bright


def detect(model, img, conf):
    r = model.predict(np.ascontiguousarray(img[..., ::-1]), imgsz=640, conf=conf, verbose=False)[0]
    out, counts = img.copy(), [0, 0, 0, 0]
    for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.cpu().numpy().astype(int),
                                      r.boxes.cls.cpu().numpy().astype(int),
                                      r.boxes.conf.cpu().numpy()):
        counts[k] += 1
        cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[k], 2)
        cv2.putText(out, f"{NAMES[k]} {s:.2f}", (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[k], 1, cv2.LINE_AA)
    return out, counts


st.set_page_config(page_title="Condition-Aware Vehicle Detection", layout="wide")
st.title("Condition-Aware Vehicle Detection")
st.write("Compare the YOLO26 baseline with the proposed condition-aware model on a traffic camera image. "
         "Trained on UA-DETRAC: sunny, cloudy, rainy and night traffic video from Beijing and Tianjin.")

with st.sidebar:
    st.header("Settings")
    tuned = st.checkbox("Use each model's counting threshold", value=True,
                        help="Thresholds chosen on validation: 0.65 for the baseline, 0.60 for the proposed model.")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05, disabled=tuned)
    st.markdown("**Box colors:** green car, orange bus, blue van, purple others")
    st.markdown("**Density levels:** low up to 4 vehicles, medium 5 to 7, high 8 or more")

available = {k: v for k, v in EXAMPLES.items() if v.exists()}
source = st.radio("Image source", ["Upload an image"] + [f"Example: {k}" for k in available], horizontal=True)
if source == "Upload an image":
    file = st.file_uploader("Traffic camera image", type=["jpg", "jpeg", "png"])
    img = np.array(Image.open(file).convert("RGB")) if file else None
else:
    img = np.array(Image.open(available[source.split(": ")[1]]).convert("RGB"))

if img is not None:
    models = load_models()
    cond, bright = day_or_night(img)
    st.subheader(f"Detected condition: {cond}  (mean brightness {bright:.0f} of 255)")

    results = {}
    cols = st.columns(2)
    for col, (name, (model, thr)) in zip(cols, models.items()):
        with st.spinner(f"Running {name}..."):
            drawn, counts = detect(model, img, thr if tuned else conf)
        results[name] = counts
        col.image(drawn, caption=name, use_container_width=True)

    table = pd.DataFrame(
        {name: [sum(c)] + c + [density(sum(c))] for name, c in results.items()},
        index=["Total vehicles"] + [n.capitalize() for n in NAMES] + ["Density level"],
    )
    st.table(table)
    st.caption("Test-set results: 79.94 AP for the proposed model against 78.90 for the baseline "
               "(IoU 0.7, 56,340 frames), with 3 to 7 points fewer small vehicles missed in every condition.")
else:
    st.info("Upload an image or pick an example to start.")
