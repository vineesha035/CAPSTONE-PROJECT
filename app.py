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
    STD: (ROOT / "models" / "baseline.pt", 0.65, "Trained the usual way, on the footage as it was recorded"),
    CA: (ROOT / "models" / "proposed.pt", 0.60, "Trained to handle rain, night and small, far-away vehicles"),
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

# What the condition-aware model improves and does not fix, per condition (all from the report's test set)
EXPLAIN = {
    "Sunny": dict(
        better="It misses fewer small, far-away vehicles (22.9% against 30.2%) and its count is a little closer "
               "to the truth (off by 0.74 vehicles per frame against 0.89).",
        worse="Overall accuracy is basically the same as the standard model (91.21 against 91.19 AP), and it "
              "actually lost 5 of the 8 sunny test videos when compared one by one.",
        why="Sunny scenes are already easy, so there was not much left to fix. The extra zoom-out during training "
            "is what helps with small vehicles, and that shows up here too."),
    "Cloudy": dict(
        better="Accuracy goes up by about 1.6 points (88.62 against 87.00 AP), and it misses fewer small vehicles "
               "(30.9% against 33.7%).",
        worse="The count is no better (off by 2.07 vehicles per frame against 2.09). Large buses cut off at the "
              "edge of the image are still missed by both models.",
        why="Cloudy roads are crowded and the light is flat, so seeing more varied training images helps. A bus "
            "that is half out of the picture is a different problem, because the benchmark needs the box to "
            "match the full vehicle closely."),
    "Rainy": dict(
        better="This is where it helps most. The count is off by 3.86 vehicles per frame instead of 4.55, the "
               "traffic level is right 83.0% of the time instead of 78.7%, and it misses fewer small vehicles "
               "(54.5% against 61.6%).",
        worse="Vehicles that are mostly hidden behind others are still missed about half the time by both models "
              "(46.0% against 47.5%).",
        why="Rain was rare in the original training data, so the condition-aware model sees rainy scenes more "
            "than twice as often and practices on fake rain streaks and blur. Heavily hidden vehicles need a "
            "different fix, since the model cannot find what it cannot see."),
    "Night": dict(
        better="It misses fewer small vehicles (59.6% against 65.9%), its count is closer (off by 2.18 vehicles "
               "per frame against 2.44), and it gets the traffic level right more often (63.5% against 60.5%).",
        worse="Overall night accuracy barely moves (77.65 against 77.38 AP), night is still the hardest "
              "condition after rain, and hidden vehicles are missed about 75% of the time by both models.",
        why="At night most vehicles are just headlights and a dark outline. Darkening daytime images gives the "
            "model more practice with low light, but it does not recreate headlight glare, which is likely why "
            "the night gain is smaller than I hoped."),
    "All": dict(
        better="Across all 40 test videos it is more accurate (81.97 against 80.88 AP), misses 3 to 7 points "
               "fewer small vehicles in every condition, and its count is closer (off by 2.23 vehicles per frame "
               "against 2.51).",
        worse="It does not fix night, it still mixes up vans and cars, and heavily hidden vehicles are missed by "
              "both models.",
        why="The changes target what makes bad-weather scenes hard: rain and night were rare in training, and "
            "small vehicles were under-represented. Problems that are not about weather, like telling a van "
            "from a car, need more labeled examples rather than a different way of training."),
}
TYPE_NOTE = {
    frozenset({"Car", "Van"}):
        "Car or van is the most common mix-up for both models. From a high roadside camera both are boxy shapes "
        "seen from above, and at night headlight glare hides the outline even more. The condition-aware model "
        "saw images with vans twice as often during training, to make up for how rare vans are, so it is a bit "
        "quicker to call a boxy vehicle a van. On the whole test set the two models are about equal on this: "
        "vans are labeled correctly 63.1% of the time against 63.4%, and cars 92.2% for both.",
    frozenset({"Car", "Others"}):
        "\"Others\" is the rarest vehicle type, with only 41 distinct examples in training, so both models are "
        "unsure about it. The condition-aware model labels \"others\" correctly more often (30.0% against 22.6%), "
        "but it also calls more of them cars.",
    frozenset({"Car", "Bus"}):
        "Buses that are far away or cut off by the edge of the image can look like large cars. On the test set "
        "the condition-aware model labels buses correctly slightly less often (91.2% against 92.4%).",
}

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
            used_s.add(i)
            used_c.add(j)
            both.append((i, j))
    only_s = [i for i in range(len(std_boxes)) if i not in used_s]
    only_c = [j for j in range(len(ca_boxes)) if j not in used_c]
    return both, only_s, only_c


def draw_differences(img, std_boxes, ca_boxes, both, only_s, only_c):
    out = img.copy()
    thick, fs = style(img)
    for _, j in both:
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
def explain_panel(res, both, only_s, only_c, key):
    """Plain-language explanation of this image and of the condition, shown under the side-by-side view."""
    std_cls, ca_cls = res[STD][1], res[CA][1]
    swaps = {}
    for i, j in both:
        a, b = NAMES[std_cls[i]], NAMES[ca_cls[j]]
        if a != b:
            swaps[(a, b)] = swaps.get((a, b), 0) + 1

    here = []
    if swaps:
        for (a, b), n in swaps.items():
            who = "One vehicle" if n == 1 else f"{n} vehicles"
            here.append(f"{who} is labeled a <b>{a.lower()}</b> by the standard model and a <b>{b.lower()}</b> by "
                        f"the condition-aware model." if n == 1 else
                        f"{who} are labeled <b>{a.lower()}s</b> by the standard model and <b>{b.lower()}s</b> by "
                        "the condition-aware model.")
            note = TYPE_NOTE.get(frozenset({a, b}))
            if note and note not in here:
                here.append(note)
        here.append("The label does not change the vehicle count or the traffic level, and those are what the "
                    "condition-aware training was built to improve.")
    if only_c or only_s:
        def veh(n):
            return f"{n} vehicle" if n == 1 else f"{n} vehicles"
        here.append(f"The condition-aware model found {veh(len(only_c))} that the standard model missed, and the "
                    f"standard model found {veh(len(only_s))} that the condition-aware model missed.")
    elif not swaps:
        here.append("Both models found the same vehicles and gave them the same labels, so on this image they agree "
                    "completely.")
    else:
        here.append("Apart from the labels, both models found exactly the same vehicles here.")

    e = EXPLAIN[key]
    scene = f"{key.lower()} scenes" if key != "All" else "general"
    with st.container(border=True):
        st.markdown("#### Why the results look like this")
        st.markdown("**In this image**")
        st.markdown("\n".join(f"- {h}" for h in here), unsafe_allow_html=True)
        title = f"In {scene}" if key != "All" else "Across the whole test set"
        st.markdown(f"**{title}, from the test videos**")
        a, b, c = st.columns(3, gap="medium")
        a.markdown(f"<div class='label'>What improved</div><p>{e['better']}</p>", unsafe_allow_html=True)
        b.markdown(f"<div class='label'>What it does not fix yet</div><p>{e['worse']}</p>", unsafe_allow_html=True)
        c.markdown(f"<div class='label'>Why</div><p>{e['why']}</p>", unsafe_allow_html=True)


def demo_page():
    st.title("Every Car Counts, Rain or Shine")
    st.markdown('<p class="muted" style="margin-top:-0.8rem;font-size:1.05rem">Teaching traffic cameras to keep counting in rain, crowds and darkness</p>', unsafe_allow_html=True)
    st.markdown('<p class="lead">Pick a traffic camera image below. Two copies of the same detector look at it. '
                "The <b>standard model</b> was trained the normal way. The <b>condition-aware model</b> is the one "
                "I built, trained to keep the count right when rain, crowds or darkness make vehicles hard to "
                "see.</p>", unsafe_allow_html=True)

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
                            help="Each model uses the cutoff that gave it the most accurate counts on the validation "
                                 "videos: 0.65 for the standard model and 0.60 for the condition-aware model.")
        manual = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05, disabled=tuned,
                           help="Lower values show more boxes, including ones the model is not sure about.")
        full = st.checkbox("Run at full resolution (960 pixels)", value=False,
                           help="Everything in my report was run at 640 pixels. Running the same models on the full-size "
                                "image picks up more small vehicles and gave my best score (83.17 AP), but it is "
                                "about twice as slow.")

    if st.session_state.choice == "upload" and upload is not None:
        img, source = np.array(Image.open(upload).convert("RGB")), "your image"
        known = None
    elif st.session_state.choice in available:
        img, source = load_example(str(available[st.session_state.choice])), f"{st.session_state.choice.lower()} scene"
        known = st.session_state.choice
    else:
        st.info("Pick an example or upload an image to start.")
        return

    st.subheader(f"2. Results for the {source}")
    cond, bright = day_or_night(img)
    st.markdown(f'<div class="banner">This image looks like <b>{cond.lower()}</b>'
                f'<span class="muted"> &nbsp;·&nbsp; its brightness is {bright:.0f} out of 255, and anything '
                "under 108 is treated as night</span></div>", unsafe_allow_html=True)

    # --- how the two models differ, and how they compare on test videos of this condition ---
    st.markdown("#### What each model is built for")
    card_grid([
        (f"{STD}",
         "This is how most people would train a detector. It learns from the training videos exactly as they "
         "were recorded, and most of that footage is dry weather full of cars. It does well on easy scenes, "
         "but it has seen very little rain and few small, far-away vehicles, so that is where it slips."),
        (f"{CA}",
         "Same detector and same videos, but I changed how it learns. It sees rainy and night scenes as often "
         "as sunny ones, practices on images where I added fake rain, blur and darkness, and sees far more "
         "small vehicles. The goal is to keep the count right in bad weather, because that is when traffic "
         "data matters most."),
    ])
    key = known if known in TEST else "All"
    t = TEST[key]
    where = f"the {key.lower()} test videos" if key != "All" else "all 40 test videos"
    st.markdown(f"#### How they did on {where}")
    st.caption("These numbers come from the full test set in my report, not from this one picture.")
    m = st.columns(3 if t["small"] else 2)
    m[0].metric("Accuracy score (AP)", f"{t['ap'][1]:.2f}", f"{t['ap'][1] - t['ap'][0]:+.2f} compared with standard")
    m[1].metric("Count is off by (vehicles per frame)", f"{t['err'][1]:.2f}",
                f"{t['err'][1] - t['err'][0]:+.2f} compared with standard", delta_color="inverse")
    if t["small"]:
        m[2].metric("Small vehicles missed", f"{t['small'][1]:.1f}%",
                    f"{t['small'][1] - t['small'][0]:+.1f} points compared with standard", delta_color="inverse")

    # --- run both models once, then show them three ways ---
    size = IMGSZ_FULL if full else IMGSZ
    res, drawn, counts = {}, {}, {}
    with st.spinner("Running both models..."):
        for name, (_, thr, _) in MODELS.items():
            res[name] = predict(name, img, thr if tuned else manual, size)
            drawn[name], counts[name] = draw_detections(img, *res[name])
    both, only_s, only_c = match(res[STD][0], res[CA][0])

    st.markdown("#### See where they disagree")
    view = st.segmented_control("View", ["Where they differ", "Swipe", "Side by side"],
                                default="Where they differ", label_visibility="collapsed")
    if view == "Swipe":
        st.caption("Drag the slider left and right. The standard model is on the left and the condition-aware "
                   "model is on the right.")
        swipe(drawn[STD], drawn[CA], STD, CA)
    elif view == "Where they differ":
        st.caption("White boxes are vehicles both models caught. Orange ones were caught only by the "
                   "condition-aware model, and gray ones only by the standard model.")
        st.image(draw_differences(img, res[STD][0], res[CA][0], both, only_s, only_c), width="stretch")
        d = st.columns(3)
        d[0].metric("Both caught", len(both))
        d[1].metric("Only the condition-aware model caught", len(only_c))
        d[2].metric("Only the standard model caught", len(only_s))
    else:
        st.markdown("<div>" + chips(list(zip(NAMES, HEX))) +
                    "<span class='muted'>&nbsp; box colors by vehicle type</span></div>", unsafe_allow_html=True)
        pic = st.columns(2, gap="large")
        for col, name in zip(pic, MODELS):
            col.markdown(f'<p class="model-head">{name}</p>', unsafe_allow_html=True)
            col.image(drawn[name], width="stretch")
        explain_panel(res, both, only_s, only_c, key)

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
    msg = (f"Both models caught the same {len(both)} vehicles. The condition-aware model picked up {len(only_c)} "
           f"that the standard model missed, and the standard model caught {len(only_s)} that the other one missed. "
           f"That makes {s_n} for the standard model and {c_n} for the condition-aware model.")
    if key != "All":
        msg += (f" A single picture can go either way, so it is worth looking at the bigger picture too. Across "
                f"all the {key.lower()} test videos, the condition-aware model's count was off by "
                f"{t['err'][1]:.2f} vehicles per frame on average, compared with {t['err'][0]:.2f} for the "
                "standard model.")
    else:
        msg += " A single picture can go either way, so the Results page shows how they compare across the whole test set."
    st.info(msg)

    with st.expander("What am I looking at?"):
        st.markdown(
            "- Each box is a vehicle the model found. The color shows what type it thinks the vehicle is, and the "
            "number is how sure it is, from 0 to 1.\n"
            "- The gray patches are parts of the road the dataset never labeled, usually far away or parked, so "
            "both models skip them.\n"
            "- Traffic density is low for up to 4 vehicles, medium for 5 to 7, and high for 8 or more.\n"
            "- Telling a van from a car is hard from a roadside camera, so both models sometimes mix them up. On "
            "the test set they get cars right 92% of the time but vans only about 63%.\n"
            "- What matters most here is finding and counting the vehicles, because that is what traffic data "
            "is built on."
        )


# ---------- Page: Results ----------
def results_page():
    st.title("Results")
    st.markdown('<p class="lead">I tested both models on 40 videos they had never seen, 56,340 frames in total. '
                "The condition-aware model came out ahead in every kind of weather. The gains are not huge, but "
                "they are consistent, and they are biggest where the standard model struggles.</p>",
                unsafe_allow_html=True)

    m = st.columns(4)
    m[0].metric("Accuracy score (AP)", "79.94", "+1.04 compared with standard",
                help="The UA-DETRAC benchmark's official score. A box only counts if it overlaps the real "
                     "vehicle by at least 70%. Higher is better.")
    m[1].metric("Count is off by", "2.23 vehicles", "-0.28 compared with standard", delta_color="inverse",
                help="On average, how many vehicles the count is off by in each frame. Lower is better.")
    m[2].metric("Small vehicles missed in rain", "54.5%", "-7.1 points", delta_color="inverse",
                help="The share of vehicles smaller than 50 pixels that the model did not find. Lower is better.")
    m[3].metric("Published YOLOv3", "76.17 AP", "both models beat it", delta_color="off",
                help="YOLOv3's score on the same benchmark, from the paper that introduced UA-DETRAC.")

    st.divider()
    st.subheader("Accuracy in each kind of weather")
    ap = pd.DataFrame({
        "Condition": ["Overall", *CONDS] * 3,
        "Model": ["YOLOv3 (published)"] * 5 + [STD] * 5 + [CA] * 5,
        "Value": [76.17, 87.88, 81.16, 65.04, 78.94,
                  78.90, 89.41, 80.57, 70.13, 76.35,
                  79.94, 89.51, 86.87, 70.81, 76.44],
    })
    st.altair_chart(grouped_bars(ap, "Average precision (AP, %)", domain=[50, 95]), width="stretch")
    st.caption("This is the benchmark's official score. The big cloudy jump is partly a quirk of how that score "
               "is calculated. With a finer version of it, the real gains are about 1.6 points in cloudy and rainy "
               "scenes and 1.1 overall.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Small vehicles missed")
        sm = pd.DataFrame({"Condition": CONDS * 2, "Model": [STD] * 4 + [CA] * 4,
                           "Value": [30.2, 33.7, 61.6, 65.9, 22.9, 30.9, 54.5, 59.6]})
        st.altair_chart(grouped_bars(sm, "Share of small vehicles missed (%)", lower_better=True),
                        width="stretch")
        st.caption("Vehicles smaller than 50 pixels. The condition-aware model misses 3 to 7 points fewer of "
                   "them in every condition, which was its clearest win.")
    with right:
        st.subheader("Counting error")
        ce = pd.DataFrame({"Condition": CONDS * 2, "Model": [STD] * 4 + [CA] * 4,
                           "Value": [0.89, 2.09, 4.55, 2.44, 0.74, 2.07, 3.86, 2.18]})
        st.altair_chart(grouped_bars(ce, "Vehicles off per frame", lower_better=True), width="stretch")
        st.caption("Rain improved the most. The count there is off by 0.69 fewer vehicles per frame.")

    st.divider()
    st.subheader("Is the gain real, or just luck?")
    st.markdown('<div class="callout">Each model was trained once, so I checked whether the gain holds up across '
                "different test videos. I resampled the 40 videos 1,000 times, and the condition-aware model came out "
                "ahead in <b>98% of those draws</b>, with the gain most likely between <b>0.20 and 1.97 points</b>. "
                "It also won 25 of the 40 videos one by one. So the improvement is small, but it is real.</div>",
                unsafe_allow_html=True)

    st.subheader("Other things I tried")
    card_grid([
        ("Hiding parts of vehicles",
         "I covered parts of vehicles during training so the model would practice on hidden ones. It helped "
         "in cloudy scenes, where missed hidden vehicles dropped from 33.7% to 24.5%, but it backfired at "
         "night and cost 5.6 points."),
        ("Full-size images",
         "Running the condition-aware model on the full 960-pixel image instead of shrinking it to 640 gave "
         "my best score of the whole project, 83.17 AP on the test subset."),
        ("Flipping and resizing at test time",
         "Averaging predictions over flipped and resized copies helped at night and hurt in rain. Overall it "
         "did not help, and it was three times slower."),
        ("Without the gray patches",
         "I also scored both models on the original frames, with nothing grayed out. The condition-aware model "
         "still came out ahead, so the masking is not what made it win."),
    ])

    st.subheader("What still does not work well")
    st.markdown(
        "- Night is still the hardest. The condition-aware model scores 76.44 there, below YOLOv3's 78.94.\n"
        "- Vans and cars still get mixed up, and vehicles that are mostly hidden behind others are often missed "
        "by both models.\n"
        "- I trained each model once, so I cannot say how much the results would move with a different random start."
    )


# ---------- Page: How It Works ----------
def method_page():
    st.title("How It Works")
    st.markdown('<p class="lead">Both models start from the same detector and learn from the same training '
                "videos. The only thing I changed is how they are trained, so any difference you see comes from "
                "that.</p>", unsafe_allow_html=True)

    steps = [
        ("Clean up the data", "I took the 100 UA-DETRAC videos, removed the labels the benchmark says to "
                              "ignore, kept every 10th frame, and grayed out parts of the road that were never "
                              "labeled."),
        ("Start from YOLO26", "Instead of starting from scratch, both models begin from YOLO26, a recent "
                              "detector that already knows what cars, buses and trucks look like from everyday "
                              "photos."),
        ("Train it two ways", "One copy is trained the usual way and the other with my condition-aware "
                              "approach. The settings and the amount of training stay the same."),
        ("Test on new videos", "Both are scored on 40 videos they never saw, using the benchmark's strict "
                               "rules, and compared with the published YOLOv3 result."),
    ]
    card_grid(steps, numbered=True)

    st.divider()
    st.subheader("The standard way and the condition-aware way")
    st.table(pd.DataFrame({
        "Standard model": [
            "The footage as it was recorded, which is only 16% rain",
            "The usual random flips, crops and color shifts",
            "One",
        ],
        "Condition-aware model": [
            "Every weather condition gets a fair share, and frames with rare vans or other vehicles show up "
            "twice as often",
            "Extra copies get changes that match their weather, such as fake rain and blur for rainy scenes or "
            "darkness for night practice",
            "Two. A short second stage focuses on night, the weakest condition",
        ],
    }, index=["What it trains on", "How images are changed", "Training stages"]))

    st.subheader("Why I made each change")
    card_grid([
        ("Rain is crowded, not dark",
         "Rainy test frames have about 15 vehicles each, and 41% of them are partly hidden, but they are just "
         "as bright as sunny frames. So I added rain streaks and blur, not darkness."),
        ("Night really is dark",
         "Night frames are about 30 brightness levels darker than daytime. So I darkened some daytime copies "
         "to give the model more night-like practice."),
        ("Small vehicles were rare in training",
         "Small vehicles make up 30% of the rainy test set but only 13% of rainy training images. So I zoomed "
         "images out more during training, which makes more vehicles look small."),
    ])

    st.subheader("How I measured accuracy")
    st.markdown(
        "- The accuracy score (AP) is the benchmark's standard measure. A box only counts if it overlaps the "
        "real vehicle by at least 70%, and higher is better.\n"
        "- Counting error is how many vehicles the count is off by in each frame, so lower is better.\n"
        "- Missed vehicles is the share of real vehicles a model did not find, broken down by size and by how "
        "hidden they are.\n"
        "- To keep it fair, I made every choice on separate validation videos and scored the test videos only "
        "once per model."
    )


# ---------- Page: About ----------
def about_page():
    st.title("About the Project")
    st.markdown('<p class="lead">Traffic cameras are already everywhere, and cities use them to see how busy '
                "roads are. The catch is that detection models struggle most in rain, heavy traffic and darkness, "
                "which is exactly when good counts matter. If the model misses cars, the road looks emptier than it "
                "really is. I wanted to see whether training a model with those hard conditions in mind would fix "
                "that.</p>", unsafe_allow_html=True)

    st.subheader("The dataset")
    d = st.columns(4)
    d[0].metric("Traffic videos", "100", "60 training, 40 test", delta_color="off")
    d[1].metric("Video frames", "140,131", "960 × 540 pixels", delta_color="off")
    d[2].metric("Labeled vehicles", "1.27 M", "car, bus, van, others", delta_color="off")
    d[3].metric("Conditions", "4", "sunny, cloudy, rainy, night", delta_color="off")
    st.caption("UA-DETRAC is a public benchmark of roadside camera video from 24 locations in Beijing and "
               "Tianjin, China.")

    st.subheader("Why weather makes this hard")
    facts = [("Sunny", "The easy case. Light traffic, around 6 vehicles per frame, and not many hidden cars."),
             ("Cloudy", "Busy roads with about 15 vehicles per frame, in flat, low-contrast light."),
             ("Rainy", "The hardest. Packed roads, 41% of vehicles partly hidden, and lots of small, far-away "
                       "cars."),
             ("Night", "About 30 brightness levels darker than daytime, so vehicles are often just "
                       "headlights.")]
    card_grid(facts)

    st.subheader("Questions I set out to answer")
    st.markdown(
        "1. **How well do detection and counting work in each condition?** It varies a lot, from 89.5 AP on "
        "sunny days down to 70.8 in rain.\n"
        "2. **What makes some conditions harder?** In rain it is crowding, hidden vehicles and small vehicles. "
        "At night it is mostly the darkness.\n"
        "3. **Can training with the conditions in mind beat the standard approach?** Yes. It scores 79.94 against "
        "78.90 AP, misses fewer small vehicles and counts more accurately in every condition."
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
