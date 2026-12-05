"""Condition-aware vehicle detection demo (Streamlit).

Compares the YOLO26 baseline with the proposed condition-aware model on a traffic camera image:
detections, vehicle counts by type, traffic density level and an automatic day/night label.
Run locally with:  streamlit run app.py
"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).parent
MODELS = {
    "Standard model (baseline)": (ROOT / "models" / "baseline.pt", 0.65, "YOLO26 fine-tuned the usual way"),
    "Condition-aware model (mine)": (ROOT / "models" / "proposed.pt", 0.60,
                                     "YOLO26 fine-tuned with my condition-aware method"),
}
NAMES = ["Car", "Bus", "Van", "Others"]
COLORS = [(46, 204, 113), (255, 159, 28), (52, 152, 219), (155, 89, 182)]  # RGB per type
HEX = ["#2ecc71", "#ff9f1c", "#3498db", "#9b59b6"]
NIGHT_T = 108  # mean-brightness threshold chosen on training frames (97.4% test accuracy)
EXAMPLES = {name: ROOT / "examples" / f"{name.lower()}.jpg" for name in ["Sunny", "Cloudy", "Rainy", "Night"]}
DENSITY_STYLE = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}

st.set_page_config(page_title="Condition-Aware Vehicle Detection", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.subtitle {font-size: 1.05rem; color: #555; margin-top: -0.6rem;}
.pill {display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px; color: white;
       font-weight: 600; font-size: 0.95rem;}
.chip {display: inline-block; padding: 0.2rem 0.6rem; margin: 0.15rem 0.25rem 0.15rem 0;
       border-radius: 6px; color: white; font-size: 0.9rem; font-weight: 600;}
.model-head {font-size: 1.25rem; font-weight: 700; margin-bottom: 0;}
.model-sub {color: #777; font-size: 0.9rem; margin-top: 0;}
.big-num {font-size: 2.2rem; font-weight: 700; line-height: 1.1;}
.label {color: #777; font-size: 0.85rem;}
.cond {font-size: 1.1rem; padding: 0.6rem 1rem; border-radius: 10px; background: #f4f6f8;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    return {name: YOLO(str(path)) for name, (path, _, _) in MODELS.items()}


@st.cache_data
def load_example(path):
    return np.array(Image.open(path).convert("RGB"))


def density(n):
    return "Low" if n <= 4 else ("Medium" if n <= 7 else "High")


def day_or_night(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    keep = ~(np.abs(img.astype(int) - 114) <= 3).all(-1)  # skip grayed ignored regions
    bright = float(gray[keep].mean() if keep.any() else gray.mean())
    return ("Night" if bright < NIGHT_T else "Day"), bright


def detect(model, img, conf):
    """Runs the model and draws boxes with readable, filled labels."""
    r = model.predict(np.ascontiguousarray(img[..., ::-1]), imgsz=640, conf=conf, verbose=False)[0]
    out, counts = img.copy(), [0, 0, 0, 0]
    scale = max(img.shape[1] / 960, 0.6)
    thick, fs = max(2, int(2 * scale)), 0.5 * scale
    for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.cpu().numpy().astype(int),
                                      r.boxes.cls.cpu().numpy().astype(int),
                                      r.boxes.conf.cpu().numpy()):
        counts[k] += 1
        cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[k], thick)
        text = f"{NAMES[k]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = max(y1, th + 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6, ty), COLORS[k], -1)
        cv2.putText(out, text, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return out, counts


def set_choice(value):
    st.session_state.choice = value


# ---------- Header ----------
st.title("Counting Traffic in Any Weather")
st.markdown('<p class="subtitle">Condition-aware vehicle detection from roadside traffic cameras</p>',
            unsafe_allow_html=True)

st.markdown(
    "Traffic cameras can count vehicles automatically, which tells cities how busy a road is. "
    "But detection models get worse exactly when it matters most: **in rain, in heavy traffic and at night**, "
    "where vehicles are small, blurred, hidden behind each other or hard to see. A model that misses vehicles "
    "reports a road as emptier than it is.\n\n"
    "**My goal:** train a model that stays accurate in these hard conditions. I fine-tuned the same detector "
    "(YOLO26) in two ways, the standard way and with my **condition-aware method**, which gives rainy, night "
    "and rare-vehicle images a fair share of training and adds simulated rain, blur and darkness. "
    "Both models were trained and tested on the same 100 real traffic videos (UA-DETRAC)."
)

left, right = st.columns([1, 1], gap="large")
with left:
    st.markdown("#### What this app does")
    st.markdown(
        "1. **Pick a traffic image** below, or upload your own.\n"
        "2. **Both models look for every vehicle** in it, side by side.\n"
        "3. **For each model you see** the vehicles it found (boxes colored by type), the total count, "
        "the traffic density level (low, medium or high), and whether the scene is day or night."
    )
with right:
    st.markdown("#### What I found, on 56,340 test frames")
    st.markdown(
        "- **More vehicles detected correctly:** 79.94 against 78.90 average precision, "
        "better in all four conditions, with the largest gains in cloudy and rainy scenes.\n"
        "- **Fewer missed small, distant vehicles:** 3 to 7 percentage points fewer in every condition "
        "(in rain, 54.5% missed instead of 61.6%).\n"
        "- **More accurate counts:** off by 2.23 vehicles per frame instead of 2.51 (in rain, 3.86 instead of 4.55).\n"
        "- **Still hard:** night scenes, and telling vans from cars."
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric("Detection accuracy (AP)", "79.94", "+1.04 vs standard model",
          help="Average precision at IoU 0.7, the UA-DETRAC benchmark score. Higher is better.")
m2.metric("Counting error", "2.23 vehicles", "-0.28 vs standard model", delta_color="inverse",
          help="Average difference between counted and true vehicles per frame. Lower is better.")
m3.metric("Small vehicles missed in rain", "54.5%", "-7.1 points vs standard model", delta_color="inverse",
          help="Share of vehicles under 50 pixels that the model did not find. Lower is better.")
m4.metric("Published YOLOv3 result", "76.17 AP", "both of my models score higher", delta_color="off",
          help="Score of YOLOv3 on the same benchmark, from the UA-DETRAC paper.")

st.divider()

# ---------- Step 1: choose an image ----------
st.subheader("1. Choose a traffic image")
available = {k: v for k, v in EXAMPLES.items() if v.exists()}
if "choice" not in st.session_state:
    st.session_state.choice = "Rainy" if "Rainy" in available else None

cols = st.columns(len(available) + 1) if available else [st.container()]
for col, (name, path) in zip(cols, available.items()):
    col.image(load_example(str(path)), use_container_width=True)
    col.button(f"{name} example", key=f"btn_{name}", on_click=set_choice, args=(name,),
               use_container_width=True, type="primary" if st.session_state.choice == name else "secondary")
with cols[-1]:
    upload = st.file_uploader("Or upload your own (JPG or PNG)", type=["jpg", "jpeg", "png"],
                              on_change=set_choice, args=("upload",))

if st.session_state.choice == "upload" and upload is not None:
    img, source_name = np.array(Image.open(upload).convert("RGB")), "Your image"
elif st.session_state.choice in available:
    img, source_name = load_example(str(available[st.session_state.choice])), f"{st.session_state.choice} example"
else:
    img, source_name = None, None

# ---------- Sidebar: advanced settings ----------
with st.sidebar:
    st.header("Advanced settings")
    tuned = st.checkbox("Use each model's tuned threshold", value=True,
                        help="Chosen on validation data to give the lowest counting error: "
                             "0.65 for the standard model, 0.60 for the condition-aware model.")
    manual = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05, disabled=tuned,
                       help="Lower shows more detections, including uncertain ones.")
    st.markdown("**Vehicle colors**")
    st.markdown("".join(f'<span class="chip" style="background:{HEX[i]}">{n}</span>' for i, n in enumerate(NAMES)),
                unsafe_allow_html=True)
    st.markdown("**Density levels**")
    st.markdown("".join(f'<span class="chip" style="background:{c}">{lvl}</span>'
                        for lvl, c in DENSITY_STYLE.items()), unsafe_allow_html=True)
    st.caption("Low: up to 4 vehicles. Medium: 5 to 7. High: 8 or more.")

if img is None:
    st.info("Pick an example or upload an image to start.")
    st.stop()

# ---------- Step 2: results ----------
st.divider()
st.subheader(f"2. Results: {source_name}")
cond, bright = day_or_night(img)
icon = "Night" if cond == "Night" else "Daytime"
st.markdown(f'<div class="cond"><b>Detected condition: {icon}</b> &nbsp;·&nbsp; '
            f"mean image brightness {bright:.0f} of 255 (below 108 is treated as night)</div>",
            unsafe_allow_html=True)
st.write("")

models = load_models()
results = {}
res_cols = st.columns(2, gap="large")
for col, (name, (_, thr, desc)) in zip(res_cols, MODELS.items()):
    with st.spinner(f"Running {name}..."):
        drawn, counts = detect(models[name], img, thr if tuned else manual)
    results[name] = counts
    total, level = sum(counts), density(sum(counts))
    with col:
        st.markdown(f'<p class="model-head">{name}</p><p class="model-sub">{desc}</p>', unsafe_allow_html=True)
        st.image(drawn, use_container_width=True)
        a, b = st.columns(2)
        a.markdown(f'<div class="label">Vehicles detected</div><div class="big-num">{total}</div>',
                   unsafe_allow_html=True)
        b.markdown(f'<div class="label">Traffic density</div>'
                   f'<span class="pill" style="background:{DENSITY_STYLE[level]}">{level}</span>',
                   unsafe_allow_html=True)
        st.markdown("".join(f'<span class="chip" style="background:{HEX[i]}">{n}: {counts[i]}</span>'
                            for i, n in enumerate(NAMES)), unsafe_allow_html=True)

b_total, p_total = (sum(results[n]) for n in MODELS)
if p_total == b_total:
    st.success(f"Both models count {p_total} vehicles in this image.")
else:
    more = "condition-aware model" if p_total > b_total else "standard model"
    st.info(f"The {more} finds {abs(p_total - b_total)} more vehicle(s) in this image "
            f"({b_total} for the standard model, {p_total} for the condition-aware model).")

with st.expander("How to read these results"):
    st.markdown(
        "- **Boxes** mark each detected vehicle, colored by type, with the model's confidence from 0 to 1.\n"
        "- **Gray rectangles** are areas the dataset leaves unlabeled (too far away or parked). Both models ignore them.\n"
        "- **Vehicle type is the harder part.** Vans and cars look alike from a roadside camera, so either model can "
        "swap them. On the test set both models type cars correctly 92% of the time, and vans about 63%.\n"
        "- **Accuracy is measured on detection and counting**, not on type: the benchmark counts any vehicle found. "
        "One image can go either way. The results at the top come from 56,340 test frames."
    )

with st.expander("About this project"):
    st.markdown(
        "**Dataset:** UA-DETRAC, 100 traffic videos (140,131 frames, 1.27 million labeled vehicles) recorded in "
        "Beijing and Tianjin in sunny, cloudy, rainy and night conditions.\n\n"
        "**Standard model (baseline):** YOLO26 small, fine-tuned the usual way.\n\n"
        "**Condition-aware model (mine):** the same YOLO26 small, fine-tuned so that every condition and rare vehicle type gets "
        "a fair share of training, with condition-specific augmentation (synthetic rain and blur, synthetic low "
        "light, more small vehicles) and a second training stage on the weakest condition.\n\n"
        "**Result:** 79.94 against 78.90 average precision on the full test set, fewer missed small vehicles in "
        "every condition and a lower counting error, with less total training than the standard model.\n\n"
        "CS279 capstone project, UC Riverside, by Avasarala Lakshmi Vineesha."
    )
