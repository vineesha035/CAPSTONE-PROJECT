"""Every Car Counts, Rain or Shine: condition-aware vehicle detection demo.

Pages: Live Demo, Results, How It Works, About.
Run locally with:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).parent
REPO_URL = ""  # paste your GitHub repository link here, e.g. "https://github.com/<user>/capstone-project"

STD, CA = "Standard model", "Condition-aware model"
MODELS = {
    STD: (ROOT / "models" / "baseline.pt", 0.65, "Trained on the data as it comes, mostly clear-weather cars"),
    CA: (ROOT / "models" / "proposed.pt", 0.60, "Trained with extra rain, night and small-vehicle practice"),
}
NAMES = ["Car", "Bus", "Van", "Others"]
COLORS = [(46, 204, 113), (255, 159, 28), (52, 152, 219), (155, 89, 182)]  # RGB per type
HEX = ["#2ecc71", "#ff9f1c", "#3498db", "#9b59b6"]
DENSITY = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
MODEL_COLORS = {"YOLOv3 (published)": "#b0b7c3", STD: "#7f8c8d", CA: "#e4572e"}
NIGHT_T = 108  # mean-brightness threshold chosen on training frames (97.4% test accuracy)
IMGSZ = 640  # size used for every result in the report
IMGSZ_FULL = 960  # Experiment 10: the 640-trained models score best when run on full-size images
ONLY_STD, ONLY_CA, BOTH = (127, 140, 141), (228, 87, 46), (255, 255, 255)  # RGB for the differences view

# Test-set results per condition (all-point AP, count error, share of small vehicles missed), from the report
TEST = {
    "Sunny": dict(ap=(91.19, 91.21), err=(0.89, 0.74), small=(30.2, 22.9)),
    "Cloudy": dict(ap=(87.00, 88.62), err=(2.09, 2.07), small=(33.7, 30.9)),
    "Rainy": dict(ap=(73.50, 75.08), err=(4.55, 3.86), small=(61.6, 54.5)),
    "Night": dict(ap=(77.38, 77.65), err=(2.44, 2.18), small=(65.9, 59.6)),
    "All": dict(ap=(80.88, 81.97), err=(2.51, 2.23), small=None),
}
EXAMPLES = {n: ROOT / "examples" / f"{n.lower()}.jpg" for n in ["Sunny", "Cloudy", "Rainy", "Night"]}
CONDS = ["Sunny", "Cloudy", "Rainy", "Night"]

st.set_page_config(page_title="Every Car Counts, Rain or Shine", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1250px;}
.lead {font-size: 1.12rem; color: #444; line-height: 1.6;}
.muted {color: #777; font-size: 0.92rem;}
.pill {display: inline-block; padding: 0.25rem 0.8rem; border-radius: 999px; color: white; font-weight: 600;}
.chip {display: inline-block; padding: 0.18rem 0.6rem; margin: 0.12rem 0.25rem 0.12rem 0;
       border-radius: 6px; color: white; font-size: 0.88rem; font-weight: 600;}
.grid {display: grid; gap: 1rem; align-items: stretch; margin: 0.3rem 0 1rem 0;}
.card {border: 1px solid #e6e8eb; border-radius: 14px; padding: 1.1rem 1.2rem; background: #fff;
       display: flex; flex-direction: column;}
@media (max-width: 800px) {.grid {grid-template-columns: 1fr !important;}}
.card h4 {margin: 0 0 0.4rem 0; font-size: 1.05rem;}
.card p {margin: 0; color: #555; font-size: 0.95rem; line-height: 1.5;}
.step-num {display: inline-block; width: 1.9rem; height: 1.9rem; border-radius: 50%; background: #e4572e;
           color: white; text-align: center; line-height: 1.9rem; font-weight: 700; margin-bottom: 0.5rem;}
.model-head {font-size: 1.2rem; font-weight: 700; margin: 0;}
.model-sub {color: #777; font-size: 0.9rem; margin: 0 0 0.4rem 0;}
.big-num {font-size: 2.3rem; font-weight: 800; line-height: 1.1;}
.label {color: #777; font-size: 0.85rem;}
.banner {font-size: 1.05rem; padding: 0.7rem 1rem; border-radius: 10px; background: #f4f6f8;}
.callout {border-left: 4px solid #e4572e; background: #fdf3ef; padding: 0.8rem 1rem; border-radius: 6px;}
</style>
""", unsafe_allow_html=True)


# ---------- shared helpers ----------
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
    return ("Night" if bright < NIGHT_T else "Daytime"), bright


@st.cache_data(show_spinner=False, max_entries=64)
def predict(name, img, conf, imgsz):
    """Boxes (x1, y1, x2, y2), types and confidences found by one model."""
    r = load_models()[name].predict(np.ascontiguousarray(img[..., ::-1]), imgsz=imgsz, conf=conf, verbose=False)[0]
    return (r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.cls.cpu().numpy().astype(int),
            r.boxes.conf.cpu().numpy())


def draw_box(out, box, color, text, thick, fs):
    x1, y1, x2, y2 = box
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    ty = max(y1, th + 6)
    cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
    txt_color = (0, 0, 0) if color == BOTH else (255, 255, 255)
    cv2.putText(out, text, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, txt_color, 1, cv2.LINE_AA)


def style(img):
    scale = max(img.shape[1] / 960, 0.6)
    return max(2, int(2 * scale)), 0.5 * scale


def draw_detections(img, boxes, cls, conf):
    out, counts = img.copy(), [0, 0, 0, 0]
    thick, fs = style(img)
    for b, k, c in zip(boxes, cls, conf):
        counts[k] += 1
        draw_box(out, b, COLORS[k], f"{NAMES[k]} {c:.2f}", thick, fs)
    return out, counts


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(std_boxes, ca_boxes, thr=0.5):
    """Pair up vehicles found by both models (overlap of at least 50%)."""
    pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(std_boxes) for j, b in enumerate(ca_boxes)), reverse=True)
    used_s, used_c, both = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_s and j not in used_c:
            used_s.add(i); used_c.add(j); both.append(j)
    only_s = [i for i in range(len(std_boxes)) if i not in used_s]
    only_c = [j for j in range(len(ca_boxes)) if j not in used_c]
    return both, only_s, only_c


def draw_differences(img, std_boxes, ca_boxes, both, only_s, only_c):
    out = img.copy()
    thick, fs = style(img)
    for j in both:
        cv2.rectangle(out, tuple(ca_boxes[j][:2]), tuple(ca_boxes[j][2:]), BOTH, max(1, thick - 1))
    for i in only_s:
        draw_box(out, std_boxes[i], ONLY_STD, "Standard only", thick + 1, fs)
    for j in only_c:
        draw_box(out, ca_boxes[j], ONLY_CA, "Condition-aware only", thick + 1, fs)
    return out


def to_b64(img):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    import base64
    return base64.b64encode(buf.tobytes()).decode()


def swipe(left, right, left_label, right_label):
    """Drag a slider across one image to wipe between the two models' detections."""
    import streamlit.components.v1 as components
    h, w = left.shape[:2]
    width = 900
    height = int(width * h / w) + 70
    components.html(f"""
    <div style="max-width:{width}px;margin:auto;font-family:sans-serif">
      <div style="display:flex;justify-content:space-between;font-weight:700;margin-bottom:6px">
        <span style="color:#7f8c8d">&#9664; {left_label}</span><span style="color:#e4572e">{right_label} &#9654;</span>
      </div>
      <div style="position:relative;width:100%;line-height:0">
        <img src="data:image/jpeg;base64,{to_b64(right)}" style="width:100%;border-radius:10px">
        <div id="clip" style="position:absolute;top:0;left:0;height:100%;width:50%;overflow:hidden">
          <img src="data:image/jpeg;base64,{to_b64(left)}" style="width:{width}px;max-width:none;border-radius:10px">
        </div>
        <div id="bar" style="position:absolute;top:0;left:50%;height:100%;width:3px;background:#fff;
             box-shadow:0 0 6px rgba(0,0,0,.6)"></div>
      </div>
      <input type="range" min="0" max="100" value="50" style="width:100%;margin-top:10px;accent-color:#e4572e"
        oninput="document.getElementById('clip').style.width=this.value+'%';
                 document.getElementById('bar').style.left=this.value+'%';">
    </div>
    <script>
      const fit=()=>{{const w=document.querySelector('div').clientWidth;
        document.querySelector('#clip img').style.width=w+'px';}};
      window.addEventListener('resize',fit); fit();
    </script>""", height=height)


def chips(items):
    return "".join(f'<span class="chip" style="background:{c}">{t}</span>' for t, c in items)


def card_grid(cards, numbered=False):
    """One row of equal-height cards. cards = [(title, body), ...]."""
    html = f'<div class="grid" style="grid-template-columns: repeat({len(cards)}, 1fr);">'
    for i, (title, body) in enumerate(cards, 1):
        num = f'<div class="step-num">{i}</div>' if numbered else ""
        html += f'<div class="card">{num}<h4>{title}</h4><p>{body}</p></div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def grouped_bars(df, y_title, lower_better=False, domain=None):
    """df columns: Condition, Model, Value."""
    colors = [MODEL_COLORS[m] for m in df.Model.unique()]
    base = alt.Chart(df).encode(
        x=alt.X("Condition:N", sort=list(df.Condition.unique()), title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Model:N", sort=list(df.Model.unique())),
        y=alt.Y("Value:Q", title=y_title, scale=alt.Scale(domain=domain) if domain else alt.Undefined),
        color=alt.Color("Model:N", sort=list(df.Model.unique()),
                        scale=alt.Scale(domain=list(df.Model.unique()), range=colors),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Condition", "Model", alt.Tooltip("Value:Q", format=".2f")],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
    labels = base.mark_text(dy=-6, fontSize=11).encode(text=alt.Text("Value:Q", format=".1f"))
    title = "Lower is better" if lower_better else "Higher is better"
    return (bars + labels).properties(height=320, title=alt.TitleParams(title, anchor="start",
                                                                        fontSize=12, color="#888"))


# ---------- Page: Live Demo ----------
def demo_page():
    st.title("Every Car Counts, Rain or Shine")
    st.markdown('<p class="muted" style="margin-top:-0.8rem;font-size:1.05rem">Teaching traffic cameras to keep counting in rain, crowds and darkness</p>', unsafe_allow_html=True)
    st.markdown('<p class="lead">Pick a traffic camera image. Two versions of the same detector find every '
                "vehicle side by side: the <b>standard model</b> and my <b>condition-aware model</b>, trained to "
                "stay accurate in rain, heavy traffic and at night.</p>", unsafe_allow_html=True)

    available = {k: v for k, v in EXAMPLES.items() if v.exists()}
    if "choice" not in st.session_state:
        st.session_state.choice = "Rainy" if "Rainy" in available else None

    st.subheader("1. Choose an image")
    cols = st.columns(len(available) + 1) if available else [st.container()]
    for col, (name, path) in zip(cols, available.items()):
        col.image(load_example(str(path)), width="stretch")
        col.button(name, key=f"btn_{name}", on_click=lambda n=name: st.session_state.update(choice=n),
                   width="stretch", type="primary" if st.session_state.choice == name else "secondary")
    with cols[-1]:
        upload = st.file_uploader("Or upload your own", type=["jpg", "jpeg", "png"],
                                  on_change=lambda: st.session_state.update(choice="upload"))

    with st.expander("Display settings"):
        tuned = st.checkbox("Use each model's tuned confidence threshold", value=True,
                            help="Chosen on validation data for the lowest counting error: "
                                 "0.65 for the standard model, 0.60 for the condition-aware model.")
        manual = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05, disabled=tuned,
                           help="Lower shows more detections, including uncertain ones.")
        full = st.checkbox("Run at full resolution (960 pixels)", value=False,
                           help="Every result in the report uses 640 pixels. Running the same models on full-size "
                                "images found more small vehicles in Experiment 10 (83.17 against 81.65 all-point AP "
                                "for the condition-aware model), but takes about twice as long.")

    if st.session_state.choice == "upload" and upload is not None:
        img, source = np.array(Image.open(upload).convert("RGB")), "your image"
        known = None
    elif st.session_state.choice in available:
        img, source = load_example(str(available[st.session_state.choice])), f"{st.session_state.choice.lower()} scene"
        known = st.session_state.choice
    else:
        st.info("Pick an example or upload an image to start.")
        return

    st.subheader(f"2. What each model sees in the {source}")
    cond, bright = day_or_night(img)
    st.markdown(f'<div class="banner"><b>Detected condition: {cond}</b>'
                f'<span class="muted"> &nbsp;·&nbsp; image brightness {bright:.0f} of 255, '
                "below 108 counts as night</span></div>", unsafe_allow_html=True)

    # --- how the two models differ, and how they compare on test videos of this condition ---
    st.markdown("#### How the two models differ")
    card_grid([
        (f"{STD}",
         "Trained on the training frames as they come: 38% cloudy, 29% night and only 16% rainy, "
         "with 85% of vehicles being cars. No weather effects are added, and training runs in one stage."),
        (f"{CA}",
         "Same detector and data, trained differently: rainy and night frames and rare vehicle types are "
         "repeated, extra copies get artificial rain, blur or darkness, images are zoomed out more so "
         "vehicles look small, and a second stage practices on night scenes."),
    ])
    key = known if known in TEST else "All"
    t = TEST[key]
    where = f"the {key.lower()} test videos" if key != "All" else "all 40 test videos"
    st.markdown(f"#### What to expect, from {where}")
    st.caption("Measured on the benchmark test set in the report, not on this one image.")
    m = st.columns(3 if t["small"] else 2)
    m[0].metric("Detection accuracy (all-point AP)", f"{t['ap'][1]:.2f}", f"{t['ap'][1] - t['ap'][0]:+.2f} vs standard")
    m[1].metric("Counting error (vehicles per frame)", f"{t['err'][1]:.2f}",
                f"{t['err'][1] - t['err'][0]:+.2f} vs standard", delta_color="inverse")
    if t["small"]:
        m[2].metric("Small vehicles missed", f"{t['small'][1]:.1f}%",
                    f"{t['small'][1] - t['small'][0]:+.1f} points vs standard", delta_color="inverse")

    # --- run both models once, then show them three ways ---
    size = IMGSZ_FULL if full else IMGSZ
    res, drawn, counts = {}, {}, {}
    with st.spinner("Running both models..."):
        for name, (_, thr, _) in MODELS.items():
            res[name] = predict(name, img, thr if tuned else manual, size)
            drawn[name], counts[name] = draw_detections(img, *res[name])
    both, only_s, only_c = match(res[STD][0], res[CA][0])

    st.markdown("#### Compare the detections")
    view = st.segmented_control("View", ["Side by side", "Swipe to compare", "Show differences"],
                                default="Show differences", label_visibility="collapsed")
    if view == "Swipe to compare":
        st.caption("Drag the slider: the left part shows the standard model, the right part the condition-aware model.")
        swipe(drawn[STD], drawn[CA], STD, CA)
    elif view == "Show differences":
        st.caption("White boxes: vehicles both models found. Gray: found only by the standard model. "
                   "Orange: found only by the condition-aware model.")
        st.image(draw_differences(img, res[STD][0], res[CA][0], both, only_s, only_c), width="stretch")
        d = st.columns(3)
        d[0].metric("Found by both", len(both))
        d[1].metric("Only the standard model", len(only_s))
        d[2].metric("Only the condition-aware model", len(only_c))
    else:
        st.markdown("<div>" + chips(list(zip(NAMES, HEX))) +
                    "<span class='muted'>&nbsp; box colors by vehicle type</span></div>", unsafe_allow_html=True)
        pic = st.columns(2, gap="large")
        for col, name in zip(pic, MODELS):
            col.markdown(f'<p class="model-head">{name}</p>', unsafe_allow_html=True)
            col.image(drawn[name], width="stretch")

    # --- counts for each model ---
    res_cols = st.columns(2, gap="large")
    for col, (name, (_, _, desc)) in zip(res_cols, MODELS.items()):
        n = sum(counts[name])
        level = density(n)
        with col:
            st.markdown(f'<p class="model-head">{name}</p><p class="model-sub">{desc}</p>', unsafe_allow_html=True)
            a, b = st.columns(2)
            a.markdown(f'<div class="label">Vehicles found</div><div class="big-num">{n}</div>',
                       unsafe_allow_html=True)
            b.markdown(f'<div class="label">Traffic density</div>'
                       f'<span class="pill" style="background:{DENSITY[level]}">{level}</span>',
                       unsafe_allow_html=True)
            st.markdown(chips([(f"{k}: {counts[name][i]}", HEX[i]) for i, k in enumerate(NAMES)]),
                        unsafe_allow_html=True)

    s_n, c_n = sum(counts[STD]), sum(counts[CA])
    msg = (f"The models agree on {len(both)} vehicles. The condition-aware model finds {len(only_c)} that the "
           f"standard model misses, and the standard model finds {len(only_s)} that the condition-aware model misses "
           f"({s_n} against {c_n} in total).")
    if key != "All":
        msg += (f" One image can go either way. On the {key.lower()} test videos the condition-aware model's count "
                f"was off by {t['err'][1]:.2f} vehicles per frame on average, against {t['err'][0]:.2f} for the "
                "standard model.")
    else:
        msg += " One image can go either way. See the Results page for the full test set."
    st.info(msg)

    with st.expander("How to read these results"):
        st.markdown(
            "- **Boxes** mark each vehicle found, colored by type, with the model's confidence from 0 to 1.\n"
            "- **Gray rectangles** are areas the dataset leaves unlabeled (too far away or parked). Both models ignore them.\n"
            "- **Density** is low up to 4 vehicles, medium for 5 to 7 and high for 8 or more.\n"
            "- **Vehicle type is the harder part.** From a roadside camera, vans and cars look alike, so either model "
            "can swap them. On the test set both type cars correctly 92% of the time and vans about 63%.\n"
            "- **Accuracy is judged on finding and counting vehicles**, which is what traffic counting needs."
        )


# ---------- Page: Results ----------
def results_page():
    st.title("Results")
    st.markdown('<p class="lead">On 56,340 test frames from 40 videos never seen in training, the condition-aware '
                "model finds more vehicles, misses fewer small ones and counts more accurately than the standard "
                "model, in every weather condition.</p>", unsafe_allow_html=True)

    m = st.columns(4)
    m[0].metric("Detection accuracy (AP)", "79.94", "+1.04 vs standard model",
                help="Average precision at IoU 0.7, the UA-DETRAC benchmark score. Higher is better.")
    m[1].metric("Counting error", "2.23 vehicles", "-0.28 vs standard model", delta_color="inverse",
                help="Average difference between counted and true vehicles per frame. Lower is better.")
    m[2].metric("Small vehicles missed in rain", "54.5%", "-7.1 points", delta_color="inverse",
                help="Share of vehicles under 50 pixels that were not found. Lower is better.")
    m[3].metric("Published YOLOv3", "76.17 AP", "both of my models score higher", delta_color="off",
                help="YOLOv3's score on the same benchmark, from the UA-DETRAC paper.")

    st.divider()
    st.subheader("Detection accuracy by condition")
    ap = pd.DataFrame({
        "Condition": ["Overall", *CONDS] * 3,
        "Model": ["YOLOv3 (published)"] * 5 + [STD] * 5 + [CA] * 5,
        "Value": [76.17, 87.88, 81.16, 65.04, 78.94,
                  78.90, 89.41, 80.57, 70.13, 76.35,
                  79.94, 89.51, 86.87, 70.81, 76.44],
    })
    st.altair_chart(grouped_bars(ap, "Average precision (AP, %)", domain=[50, 95]), width="stretch")
    st.caption("Benchmark AP at IoU 0.7. The cloudy jump is partly a quirk of this 11-point score: measured over "
               "the whole precision-recall curve, the gains are cloudy +1.6, rainy +1.6, overall +1.1.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Small vehicles missed")
        sm = pd.DataFrame({"Condition": CONDS * 2, "Model": [STD] * 4 + [CA] * 4,
                           "Value": [30.2, 33.7, 61.6, 65.9, 22.9, 30.9, 54.5, 59.6]})
        st.altair_chart(grouped_bars(sm, "Share of small vehicles missed (%)", lower_better=True),
                        width="stretch")
        st.caption("Vehicles under 50 pixels. 3 to 7 points fewer missed in every condition.")
    with right:
        st.subheader("Counting error")
        ce = pd.DataFrame({"Condition": CONDS * 2, "Model": [STD] * 4 + [CA] * 4,
                           "Value": [0.89, 2.09, 4.55, 2.44, 0.74, 2.07, 3.86, 2.18]})
        st.altair_chart(grouped_bars(ce, "Vehicles off per frame", lower_better=True), width="stretch")
        st.caption("Largest improvement in rain: 0.69 fewer vehicles off per frame.")

    st.divider()
    st.subheader("Is the improvement real?")
    st.markdown('<div class="callout">I resampled the 40 test videos 1,000 times. The gain stayed positive in '
                "<b>98% of resamples</b>, with a 95% range of <b>+0.20 to +1.97 AP</b>. The condition-aware model "
                "wins in 25 of the 40 videos. The gain is modest but consistent.</div>", unsafe_allow_html=True)

    st.subheader("What else I tested")
    card_grid([
        ("Occlusion augmentation",
         "Covering parts of vehicles in training cut missed hidden vehicles in cloudy scenes from "
         "33.7% to 24.5%, but lowered night accuracy by 5.6 points."),
        ("Higher resolution",
         "Running my model at 960 instead of 640 pixels gave the best score of the project: "
         "83.17 all-point AP on the test subset."),
        ("Test-time augmentation",
         "Predicting flipped and resized copies helped at night but hurt in rain, with no overall "
         "gain at three times the cost."),
        ("Without image masking",
         "Scored on the original frames, my model still leads, so its advantage does not come "
         "from the masking."),
    ])

    st.subheader("Limitations")
    st.markdown(
        "- **Night stays hardest:** 76.44 AP, below YOLOv3's 78.94.\n"
        "- **Vans and cars** are still confused, and heavily hidden vehicles are often missed by both models.\n"
        "- **One training run per model**, so run-to-run variation is not measured."
    )


# ---------- Page: How It Works ----------
def method_page():
    st.title("How It Works")
    st.markdown('<p class="lead">Both models start from the same detector and the same training images. '
                "The only difference is how they are fine-tuned, so any difference in results comes from "
                "the method.</p>", unsafe_allow_html=True)

    steps = [
        ("Prepare the data", "100 UA-DETRAC videos, cleaned with the benchmark rules. Every 10th frame used, "
                             "unlabeled areas grayed out."),
        ("Start from YOLO26", "A modern object detector, already trained on everyday photos, including cars, "
                              "buses and trucks."),
        ("Fine-tune two ways", "The standard way and the condition-aware way, with the same model, settings "
                               "and training budget."),
        ("Score on unseen videos", "40 test videos, 56,340 frames, scored with the benchmark's strict rules "
                                   "and compared with the published YOLOv3 result."),
    ]
    card_grid(steps, numbered=True)

    st.divider()
    st.subheader("Standard vs condition-aware fine-tuning")
    st.table(pd.DataFrame({
        "Standard model": [
            "Images in their natural mix (only 16% rainy)",
            "Generic random changes to the images",
            "One training stage",
        ],
        "Condition-aware model": [
            "Each condition gets a fair share, and images with rare vans or other vehicles are shown twice as often",
            "Each extra copy gets changes that match its condition: simulated rain, blur or darkness",
            "A second, short training stage on the weakest condition",
        ],
    }, index=["What the model sees", "How images are varied", "How it is trained"]))

    st.subheader("Why each change, from the data")
    card_grid([
        ("Rain is crowded, not dark",
         "Rainy test frames hold 14.8 vehicles on average and 41% are partly hidden, yet they are as "
         "bright as sunny ones. So rainy copies get rain streaks and motion blur, not darkness."),
        ("Night is dark",
         "Night frames are about 30 brightness levels darker than daytime. So daytime copies are "
         "darkened to create extra night-like examples."),
        ("Small vehicles are under-trained",
         "Small vehicles are 30% of rainy test vehicles but only 13% in rainy training images. So "
         "images are zoomed out more often during training, creating more small vehicles."),
    ])

    st.subheader("How accuracy is measured")
    st.markdown(
        "- **Average precision (AP):** the benchmark's standard score. A detection counts only if its box overlaps "
        "the true vehicle by at least 70%. Higher is better.\n"
        "- **Counting error:** how many vehicles the count is off by, per frame. Lower is better.\n"
        "- **Missed vehicles:** the share of real vehicles a model does not find, by size and by how hidden they are.\n"
        "- **Fair choices:** every setting was chosen on separate validation videos, and the test videos were "
        "scored only once per model."
    )


# ---------- Page: About ----------
def about_page():
    st.title("About the Project")
    st.markdown('<p class="lead">Cities use traffic cameras to measure how busy roads are. Detection models '
                "struggle most in rain, heavy traffic and darkness, which is exactly when accurate counts matter. "
                "A model that misses vehicles reports a road as emptier than it is. This project builds a model "
                "that holds up better in those conditions.</p>", unsafe_allow_html=True)

    st.subheader("The dataset")
    d = st.columns(4)
    d[0].metric("Traffic videos", "100", "60 training, 40 test", delta_color="off")
    d[1].metric("Video frames", "140,131", "960 × 540 pixels", delta_color="off")
    d[2].metric("Labeled vehicles", "1.27 M", "car, bus, van, others", delta_color="off")
    d[3].metric("Conditions", "4", "sunny, cloudy, rainy, night", delta_color="off")
    st.caption("UA-DETRAC benchmark: roadside camera video from 24 locations in Beijing and Tianjin.")

    st.subheader("Why the weather matters")
    facts = [("Sunny", "Easiest. Light traffic (5.9 vehicles per frame) and few hidden vehicles."),
             ("Cloudy", "Crowded (14.6 vehicles per frame) with the lowest image contrast."),
             ("Rainy", "Hardest. Most crowded (14.8 per frame), most hidden vehicles (41%), many small ones."),
             ("Night", "Darkest, about 30 brightness levels below daytime. Vehicles show mainly as lights.")]
    card_grid(facts)

    st.subheader("Questions I set out to answer")
    st.markdown(
        "1. **How accurate are detection and counting in each condition?** Accuracy ranges from 89.5 AP in sunny "
        "scenes to 70.8 in rain.\n"
        "2. **What makes some conditions harder?** Crowding, hidden vehicles and small vehicles in rain, "
        "and darkness at night.\n"
        "3. **Can a condition-aware method beat standard fine-tuning?** Yes: 79.94 against 78.90 AP, with fewer "
        "missed small vehicles and lower counting error in every condition."
    )

    st.divider()
    st.markdown("**Avasarala Lakshmi Vineesha** · M.S. Computational Data Science, UC Riverside · CS279 Capstone, "
                "Fall 2026")
    if REPO_URL:
        st.markdown(f"[Code and full report on GitHub]({REPO_URL})")
    st.caption("Built with Python, PyTorch, Ultralytics YOLO26, OpenCV and Streamlit.")


# ---------- Navigation ----------
nav = st.navigation([
    st.Page(demo_page, title="Live Demo", icon=":material/directions_car:", default=True, url_path="demo"),
    st.Page(results_page, title="Results", icon=":material/insights:", url_path="results"),
    st.Page(method_page, title="How It Works", icon=":material/settings_suggest:", url_path="method"),
    st.Page(about_page, title="About", icon=":material/info:", url_path="about"),
], position="top")
nav.run()
