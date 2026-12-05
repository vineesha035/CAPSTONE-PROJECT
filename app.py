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
.card h4 {margin: 0 0 0.4rem 0; padding: 0; font-size: 1.08rem; font-weight: 800;}
.card p {margin: 0; color: #555; font-size: 0.95rem; line-height: 1.5;}
.step-num {display: inline-block; width: 1.9rem; height: 1.9rem; border-radius: 50%; background: #e4572e;
           color: white; text-align: center; line-height: 1.9rem; font-weight: 700; margin-bottom: 0.5rem;}
.model-head {font-size: 1.2rem; font-weight: 700; margin: 0;}
.model-sub {color: #777; font-size: 0.9rem; margin: 0 0 0.4rem 0;}
.big-num {font-size: 2.3rem; font-weight: 800; line-height: 1.1;}
.label {color: #777; font-size: 0.85rem;}
.banner {font-size: 1.05rem; padding: 0.7rem 1rem; border-radius: 10px; background: #f4f6f8;}
.sec {display: flex; align-items: center; gap: 0.75rem; margin: 2.4rem 0 0.2rem 0;}
.sec .n {flex: none; width: 2.1rem; height: 2.1rem; border-radius: 50%; background: #e4572e; color: #fff;
         font-weight: 800; display: flex; align-items: center; justify-content: center;}
.sec h3 {margin: 0; padding: 0; font-size: 1.5rem; font-weight: 800;}
.sec-sub {color: #666; font-size: 0.98rem; margin: 0.15rem 0 0.9rem 2.85rem;}
.sub-h {font-size: 1.08rem; font-weight: 800; margin: 1.3rem 0 0.15rem 0;}
.sub-note {color: #888; font-size: 0.88rem; margin: 0 0 0.6rem 0;}
.tile {border: 1px solid #e6e8eb; border-radius: 14px; padding: 0.95rem 1.15rem; background: #fff;
       box-shadow: 0 1px 3px rgba(0,0,0,0.05); height: 100%;}
.tile .l {color: #555; font-size: 0.9rem; font-weight: 700;}
.tile .v {font-size: 2.1rem; font-weight: 800; line-height: 1.15; margin: 0.25rem 0 0.35rem 0;}
.tile .s {color: #888; font-size: 0.85rem; margin-top: 0.4rem;}
.badge {display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px; font-size: 0.85rem; font-weight: 700;}
.good {background: #e6f5ec; color: #1e7e45;}
.bad {background: #fdecea; color: #b3261e;}
.flat {background: #eef0f2; color: #555;}
.mcard {border: 1px solid #e6e8eb; border-top: 5px solid var(--c); border-radius: 14px; padding: 1.1rem 1.25rem;
        background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.05); height: 100%;}
.mcard .tag {font-size: 0.75rem; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase; color: var(--c);}
.mcard h4 {margin: 0.15rem 0 0.3rem 0; padding: 0; font-size: 1.2rem; font-weight: 800;}
.mcard .one {font-weight: 700; color: #333; margin: 0 0 0.45rem 0; font-size: 1rem;}
.mcard p {color: #555; font-size: 0.95rem; line-height: 1.55; margin: 0;}
.dot {display: inline-block; width: 0.8rem; height: 0.8rem; border-radius: 3px; margin-right: 0.4rem;
      vertical-align: -0.05rem; border: 1px solid #999;}
.bottom {border-left: 5px solid #e4572e; background: #fdf3ef; border-radius: 10px; padding: 0.9rem 1.15rem;
         font-size: 1rem; line-height: 1.6; margin: 1.2rem 0 1rem 0;}
.why h5 {margin: 0 0 0.35rem 0; padding: 0; font-size: 0.95rem; font-weight: 800; color: var(--c);}
.why p {margin: 0; color: #444; font-size: 0.95rem; line-height: 1.55;}
.why {border: 1px solid #e6e8eb; border-top: 4px solid var(--c); border-radius: 12px; padding: 0.9rem 1.05rem;
      background: #fff; height: 100%;}
.here li {margin-bottom: 0.35rem; line-height: 1.55;}
.cond {display: inline-block; padding: 0.3rem 0.85rem; border-radius: 999px; background: #f1f3f5; font-weight: 700;}
.h2 {font-size: 1.45rem; font-weight: 800; margin: 2.2rem 0 0.15rem 0; padding-left: 0.7rem;
      border-left: 5px solid #e4572e; line-height: 1.3;}
.h2-sub {color: #666; font-size: 0.98rem; margin: 0.2rem 0 0.9rem 0.7rem;}
table.cmp {width: 100%; border-collapse: separate; border-spacing: 0; border: 1px solid #e6e8eb; border-radius: 14px;
           overflow: hidden; font-size: 0.97rem; margin-bottom: 0.5rem;}
table.cmp th {text-align: left; padding: 0.8rem 1rem; font-weight: 800; background: #f6f7f8;}
table.cmp td {padding: 0.8rem 1rem; border-top: 1px solid #eceef0; vertical-align: top; line-height: 1.5;}
table.cmp td.rl {font-weight: 700; color: #444; width: 22%; background: #fafbfc;}
.cond-card {border-top: 5px solid var(--c) !important;}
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


def section(n, title, sub=None):
    st.markdown(f'<div class="sec"><div class="n">{n}</div><h3>{title}</h3></div>'
                + (f'<div class="sec-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def heading(title, sub=None):
    st.markdown(f'<div class="h2">{title}</div>' + (f'<div class="h2-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def html_grid(items, cols):
    st.markdown(f'<div class="grid" style="grid-template-columns: repeat({cols}, 1fr);">' + "".join(items) + "</div>",
                unsafe_allow_html=True)


def change_badge(diff, unit="", lower_better=False, digits=2):
    if abs(diff) < 10 ** -digits:
        return '<span class="badge flat">no change</span>'
    good = (diff < 0) if lower_better else (diff > 0)
    arrow = "&#9650;" if diff > 0 else "&#9660;"
    return f'<span class="badge {"good" if good else "bad"}">{arrow} {abs(diff):.{digits}f}{unit}</span>'


def stat_tile(label, value, badge="", note=""):
    return (f'<div class="tile"><div class="l">{label}</div><div class="v">{value}</div>{badge}'
            + (f'<div class="s">{note}</div>' if note else "") + "</div>")


def model_card(color, tag, name, one, body):
    return (f'<div class="mcard" style="--c:{color}"><div class="tag">{tag}</div><h4>{name}</h4>'
            f'<div class="one">{one}</div><p>{body}</p></div>')


def count_card(name, color, desc, counts):
    n = sum(counts)
    level = density(n)
    chips_html = chips([(f"{k}: {counts[i]}", HEX[i]) for i, k in enumerate(NAMES)])
    return (f'<div class="mcard" style="--c:{color}"><div class="tag">{desc}</div><h4>{name}</h4>'
            f'<div style="display:flex;gap:2.2rem;align-items:flex-end;margin:0.3rem 0 0.5rem 0">'
            f'<div><div class="label">Vehicles found</div><div class="big-num">{n}</div></div>'
            f'<div><div class="label">Traffic density</div><span class="pill" style="background:{DENSITY[level]}">'
            f'{level}</span></div></div>{chips_html}</div>')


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
        y=alt.Y("Value:Q", title=y_title, scale=alt.Scale(domain=domain, zero=False, nice=False) if domain else alt.Undefined),
        color=alt.Color("Model:N", sort=list(df.Model.unique()),
                        scale=alt.Scale(domain=list(df.Model.unique()), range=colors),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Condition", "Model", alt.Tooltip("Value:Q", format=".2f")],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
    if domain:
        bars = bars.encode(y2=alt.datum(domain[0]))
    labels = base.mark_text(dy=-6, fontSize=11).encode(text=alt.Text("Value:Q", format=".1f"))
    return (bars + labels).properties(height=320)


# ---------- Page: Live Demo ----------
def explain_panel(res, both, only_s, only_c, key):
    """Plain-language explanation of this image and of the condition, shown under the side-by-side view."""
    std_cls, ca_cls = res[STD][1], res[CA][1]
    swaps = {}
    for i, j in both:
        a, b = NAMES[std_cls[i]], NAMES[ca_cls[j]]
        if a != b:
            swaps[(a, b)] = swaps.get((a, b), 0) + 1

    def veh(n):
        return f"{n} vehicle" if n == 1 else f"{n} vehicles"

    here = []
    notes = []
    for (a, b), n in swaps.items():
        if n == 1:
            here.append(f"One vehicle is labeled a <b>{a.lower()}</b> by the standard model and a "
                        f"<b>{b.lower()}</b> by the condition-aware model.")
        else:
            here.append(f"{n} vehicles are labeled <b>{a.lower()}s</b> by the standard model and "
                        f"<b>{b.lower()}s</b> by the condition-aware model.")
        note = TYPE_NOTE.get(frozenset({a, b}))
        if note and note not in notes:
            notes.append(note)
    here += notes
    if swaps:
        here.append("<b>The label does not change the vehicle count or the traffic level</b>, and those are what "
                    "the condition-aware training was built to improve.")
    if only_c or only_s:
        here.append(f"The condition-aware model found <b>{veh(len(only_c))}</b> that the standard model missed, and "
                    f"the standard model found <b>{veh(len(only_s))}</b> that the condition-aware model missed.")
    elif swaps:
        here.append("Apart from the labels, both models found exactly the same vehicles here.")
    else:
        here.append("Both models found the same vehicles and gave them the same labels, so on this image they "
                    "<b>agree completely</b>.")

    e = EXPLAIN[key]
    title = f"In {key.lower()} scenes, across the test videos" if key != "All" else "Across the whole test set"
    with st.container(border=True):
        st.markdown('<div class="sub-h" style="margin-top:0.2rem">Why the results look like this</div>'
                    '<div class="sub-note">In this image</div>'
                    '<ul class="here">' + "".join(f"<li>{h}</li>" for h in here) + "</ul>"
                    f'<div class="sub-note" style="margin-top:0.6rem">{title}</div>', unsafe_allow_html=True)
        html_grid([
            f'<div class="why" style="--c:#1e7e45"><h5>What improved</h5><p>{e["better"]}</p></div>',
            f'<div class="why" style="--c:#b3261e"><h5>What it does not fix yet</h5><p>{e["worse"]}</p></div>',
            f'<div class="why" style="--c:#2c6fbb"><h5>Why</h5><p>{e["why"]}</p></div>',
        ], 3)


def demo_page():
    st.title("Every Car Counts, Rain or Shine")
    st.markdown('<p class="muted" style="margin-top:-0.8rem;font-size:1.1rem">Teaching traffic cameras to keep '
                "counting in rain, crowds and darkness</p>", unsafe_allow_html=True)
    st.markdown('<p class="lead">Pick a traffic camera image below. Two copies of the same detector look at it. '
                "The <b>standard model</b> was trained the normal way. The <b>condition-aware model</b> is the one "
                "I built, trained to keep the count right when rain, crowds or darkness make vehicles hard to "
                "see.</p>", unsafe_allow_html=True)

    available = {k: v for k, v in EXAMPLES.items() if v.exists()}
    if "choice" not in st.session_state:
        st.session_state.choice = "Rainy" if "Rainy" in available else None

    # 1. image choice
    section(1, "Choose an image", "Four frames from test videos the models never saw in training, or your own.")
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
                           help="Everything in my report was run at 640 pixels. Running the same models on the "
                                "full-size image picks up more small vehicles and gave my best score (83.17 AP), "
                                "but it is about twice as slow.")

    if st.session_state.choice == "upload" and upload is not None:
        img, source = np.array(Image.open(upload).convert("RGB")), "your image"
        known = None
    elif st.session_state.choice in available:
        img, source = load_example(str(available[st.session_state.choice])), f"the {st.session_state.choice.lower()} scene"
        known = st.session_state.choice
    else:
        st.info("Pick an example or upload an image to start.")
        return
    key = known if known in TEST else "All"
    t = TEST[key]

    # 2. the two models
    section(2, "Meet the two models", "Same detector, same training videos. Only the way they were trained differs.")
    html_grid([
        model_card(MODEL_COLORS[STD], "The baseline", STD, "A general detector, trained the usual way.",
                   "It learns from the training videos exactly as they were recorded, and most of that footage is "
                   "dry weather full of cars. It does well on easy scenes, but it has seen very little rain and few "
                   "small, far-away vehicles, so that is where it slips."),
        model_card(MODEL_COLORS[CA], "My method", CA, "Built to keep counting right in bad weather.",
                   "It sees rainy and night scenes as often as sunny ones, practices on images where I added fake "
                   "rain, blur and darkness, and sees far more small vehicles. Bad weather is when traffic data "
                   "matters most, so that is what it is trained for."),
    ], 2)

    # 3. results on this image
    cond, bright = day_or_night(img)
    icon = "&#127769;" if cond == "Night" else "&#9728;&#65039;"
    section(3, f"Results for {source}",
            f'<span class="cond">{icon} Looks like {cond.lower()}</span> &nbsp;brightness {bright:.0f} out of 255, '
            "anything under 108 is treated as night")

    where = f"the {key.lower()} test videos" if key != "All" else "all 40 test videos"
    st.markdown(f'<div class="sub-h">How the condition-aware model did on {where}</div>'
                '<div class="sub-note">From the full test set in my report, not from this one picture. '
                "Badges show the change from the standard model.</div>", unsafe_allow_html=True)
    tiles = [
        stat_tile("Accuracy score (AP)", f"{t['ap'][1]:.2f}", change_badge(t['ap'][1] - t['ap'][0]),
                  f"Standard model: {t['ap'][0]:.2f}"),
        stat_tile("Count is off by", f"{t['err'][1]:.2f}",
                  change_badge(t['err'][1] - t['err'][0], lower_better=True),
                  f"vehicles per frame &nbsp;·&nbsp; standard model: {t['err'][0]:.2f}"),
    ]
    if t["small"]:
        tiles.append(stat_tile("Small vehicles missed", f"{t['small'][1]:.1f}%",
                               change_badge(t['small'][1] - t['small'][0], " pts", lower_better=True, digits=1),
                               f"Standard model: {t['small'][0]:.1f}%"))
    html_grid(tiles, len(tiles))

    size = IMGSZ_FULL if full else IMGSZ
    res, drawn, counts = {}, {}, {}
    with st.spinner("Running both models..."):
        for name, (_, thr, _) in MODELS.items():
            res[name] = predict(name, img, thr if tuned else manual, size)
            drawn[name], counts[name] = draw_detections(img, *res[name])
    both, only_s, only_c = match(res[STD][0], res[CA][0])

    # 4. compare
    section(4, "See where they disagree", "Switch between three views of the same detections.")
    view = st.segmented_control("View", ["Where they differ", "Swipe", "Side by side"],
                                default="Where they differ", label_visibility="collapsed")
    count_cards = [count_card(STD, MODEL_COLORS[STD], "The baseline", counts[STD]),
                   count_card(CA, MODEL_COLORS[CA], "My method", counts[CA])]
    if view == "Swipe":
        st.markdown('<div class="sub-note">Drag the slider left and right. The <b>standard model</b> is on the left '
                    "and the <b>condition-aware model</b> is on the right.</div>", unsafe_allow_html=True)
        swipe(drawn[STD], drawn[CA], STD, CA)
        html_grid(count_cards, 2)
    elif view == "Side by side":
        st.markdown("<div>" + chips(list(zip(NAMES, HEX))) +
                    "<span class='muted'>&nbsp; box colors by vehicle type</span></div>", unsafe_allow_html=True)
        pic = st.columns(2, gap="large")
        for col, name, card in zip(pic, MODELS, count_cards):
            col.image(drawn[name], width="stretch")
            col.markdown(card, unsafe_allow_html=True)
        st.write("")
        explain_panel(res, both, only_s, only_c, key)
    else:
        st.markdown('<div class="sub-note"><span class="dot" style="background:#fff"></span>found by both &nbsp; '
                    '<span class="dot" style="background:#e4572e;border-color:#e4572e"></span>only the '
                    'condition-aware model &nbsp; <span class="dot" style="background:#7f8c8d;border-color:#7f8c8d">'
                    "</span>only the standard model</div>", unsafe_allow_html=True)
        st.image(draw_differences(img, res[STD][0], res[CA][0], both, only_s, only_c), width="stretch")
        html_grid([
            stat_tile('<span class="dot" style="background:#fff"></span>Found by both', len(both)),
            stat_tile('<span class="dot" style="background:#e4572e;border-color:#e4572e"></span>'
                      "Only the condition-aware model", len(only_c)),
            stat_tile('<span class="dot" style="background:#7f8c8d;border-color:#7f8c8d"></span>'
                      "Only the standard model", len(only_s)),
        ], 3)
        html_grid(count_cards, 2)

    s_n, c_n = sum(counts[STD]), sum(counts[CA])
    if key != "All":
        tail = (f"A single picture can go either way. Across all the {key.lower()} test videos, the condition-aware "
                f"model's count was off by <b>{t['err'][1]:.2f}</b> vehicles per frame on average, compared with "
                f"<b>{t['err'][0]:.2f}</b> for the standard model.")
    else:
        tail = "A single picture can go either way, so the Results page compares them across the whole test set."
    st.markdown(f'<div class="bottom"><b>Bottom line for this image:</b> the standard model counts <b>{s_n}</b> '
                f"vehicles and the condition-aware model counts <b>{c_n}</b>. They agree on <b>{len(both)}</b> of "
                f"them. {tail}</div>", unsafe_allow_html=True)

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

    html_grid([
        stat_tile("Accuracy score (AP)", "79.94", change_badge(1.04), "Standard model: 78.90. Higher is better."),
        stat_tile("Count is off by", "2.23", change_badge(-0.28, lower_better=True),
                  "vehicles per frame. Standard model: 2.51."),
        stat_tile("Small vehicles missed in rain", "54.5%", change_badge(-7.1, " pts", lower_better=True, digits=1),
                  "Standard model: 61.6%. Lower is better."),
        stat_tile("Published YOLOv3", "76.17", '<span class="badge good">both models beat it</span>',
                  "The score to beat, from the UA-DETRAC paper."),
    ], 4)

    heading("Accuracy in each kind of weather", "The benchmark's official score (AP). Higher is better.")
    ap = pd.DataFrame({
        "Condition": ["Overall", *CONDS] * 3,
        "Model": ["YOLOv3 (published)"] * 5 + [STD] * 5 + [CA] * 5,
        "Value": [76.17, 87.88, 81.16, 65.04, 78.94,
                  78.90, 89.41, 80.57, 70.13, 76.35,
                  79.94, 89.51, 86.87, 70.81, 76.44],
    })
    st.altair_chart(grouped_bars(ap, "Accuracy score (AP)", domain=[50, 95]), width="stretch")
    st.caption("The big cloudy jump is partly a quirk of how this score is calculated. With a finer version of it, "
               "the real gains are about 1.6 points in cloudy and rainy scenes and 1.1 overall.")

    left, right = st.columns(2, gap="large")
    with left:
        heading("Small vehicles missed", "Vehicles smaller than 50 pixels. Lower is better.")
        sm = pd.DataFrame({"Condition": CONDS * 2, "Model": [STD] * 4 + [CA] * 4,
                           "Value": [30.2, 33.7, 61.6, 65.9, 22.9, 30.9, 54.5, 59.6]})
        st.altair_chart(grouped_bars(sm, "Small vehicles missed (%)", lower_better=True), width="stretch")
        st.caption("The condition-aware model misses 3 to 7 points fewer small vehicles in every condition. "
                   "This was its clearest win.")
    with right:
        heading("Counting error", "How many vehicles the count is off by, per frame. Lower is better.")
        ce = pd.DataFrame({"Condition": CONDS * 2, "Model": [STD] * 4 + [CA] * 4,
                           "Value": [0.89, 2.09, 4.55, 2.44, 0.74, 2.07, 3.86, 2.18]})
        st.altair_chart(grouped_bars(ce, "Vehicles off per frame", lower_better=True), width="stretch")
        st.caption("Rain improved the most. The count there is off by 0.69 fewer vehicles per frame.")

    heading("Is the gain real, or just luck?")
    st.markdown('<div class="callout">Each model was trained once, so I checked whether the gain holds up across '
                "different test videos. I resampled the 40 videos 1,000 times, and the condition-aware model came out "
                "ahead in <b>98% of those draws</b>, with the gain most likely between <b>0.20 and 1.97 points</b>. "
                "It also won <b>25 of the 40 videos</b> one by one. So the improvement is small, but it is real.</div>",
                unsafe_allow_html=True)

    heading("Other things I tried", "Four extra experiments to see whether the method could be pushed further.")
    card_grid([
        ("Hiding parts of vehicles",
         "I covered parts of vehicles during training so the model would practice on hidden ones. It helped "
         "in cloudy scenes, where missed hidden vehicles dropped from <b>33.7% to 24.5%</b>, but it backfired at "
         "night and cost <b>5.6 points</b>."),
        ("Full-size images",
         "Running the condition-aware model on the full 960-pixel image instead of shrinking it to 640 gave "
         "my best score of the whole project, <b>83.17 AP</b> on the test subset."),
        ("Flipping and resizing at test time",
         "Averaging predictions over flipped and resized copies helped at night and hurt in rain. Overall it "
         "did not help, and it was <b>three times slower</b>."),
        ("Without the gray patches",
         "I also scored both models on the original frames, with nothing grayed out. The condition-aware model "
         "<b>still came out ahead</b>, so the masking is not what made it win."),
    ])

    heading("What still does not work well")
    html_grid([
        '<div class="why" style="--c:#b3261e"><h5>Night is still hard</h5><p>The condition-aware model scores '
        "<b>76.44</b> at night, below YOLOv3's 78.94.</p></div>",
        '<div class="why" style="--c:#b3261e"><h5>Vans and hidden vehicles</h5><p>Vans and cars still get mixed '
        "up, and vehicles mostly hidden behind others are often missed by <b>both models</b>.</p></div>",
        '<div class="why" style="--c:#b3261e"><h5>One training run</h5><p>I trained each model once, so I cannot '
        "say how much the results would move with a different random start.</p></div>",
    ], 3)


# ---------- Page: How It Works ----------
def method_page():
    st.title("How It Works")
    st.markdown('<p class="lead">Both models start from the same detector and learn from the same training '
                "videos. <b>The only thing I changed is how they are trained</b>, so any difference you see comes "
                "from that.</p>", unsafe_allow_html=True)

    heading("From raw video to results")
    card_grid([
        ("Clean up the data", "I took the 100 UA-DETRAC videos, removed the labels the benchmark says to "
                              "ignore, kept every 10th frame, and grayed out parts of the road that were never "
                              "labeled."),
        ("Start from YOLO26", "Instead of starting from scratch, both models begin from YOLO26, a recent "
                              "detector that already knows what cars, buses and trucks look like from everyday "
                              "photos."),
        ("Train it two ways", "One copy is trained the usual way and the other with my condition-aware "
                              "approach. The settings and the amount of training stay the same."),
        ("Test on new videos", "Both are scored on <b>40 videos they never saw</b>, using the benchmark's strict "
                               "rules, and compared with the published YOLOv3 result."),
    ], numbered=True)

    heading("The standard way and the condition-aware way")
    rows = [
        ("What it trains on", "The footage as it was recorded, which is only <b>16% rain</b>",
         "Every weather condition gets a <b>fair share</b>, and frames with rare vans or other vehicles show up "
         "<b>twice as often</b>"),
        ("How images are changed", "The usual random flips, crops and color shifts",
         "Extra copies get changes that <b>match their weather</b>, such as fake rain and blur for rainy scenes "
         "or darkness for night practice"),
        ("How small vehicles are handled", "Zoomed out a little at random",
         "Zoomed out <b>further</b>, so many more vehicles look small during training"),
        ("Training stages", "One", "<b>Two.</b> A short second stage focuses on night, the weakest condition"),
    ]
    st.markdown('<table class="cmp"><tr><th></th>'
                f'<th style="color:{MODEL_COLORS[STD]}">{STD}</th><th style="color:{MODEL_COLORS[CA]}">{CA}</th></tr>'
                + "".join(f'<tr><td class="rl">{r}</td><td>{a}</td><td>{b}</td></tr>' for r, a, b in rows)
                + "</table>", unsafe_allow_html=True)

    heading("Why I made each change", "Each change comes from something I found in the data.")
    card_grid([
        ("Rain is crowded, not dark",
         "Rainy test frames have about <b>15 vehicles</b> each, and <b>41%</b> of them are partly hidden, but they "
         "are just as bright as sunny frames. So I added rain streaks and blur, not darkness."),
        ("Night really is dark",
         "Night frames are about <b>30 brightness levels darker</b> than daytime. So I darkened some daytime "
         "copies to give the model more night-like practice."),
        ("Small vehicles were rare in training",
         "Small vehicles make up <b>30%</b> of the rainy test set but only <b>13%</b> of rainy training images. "
         "So I zoomed images out more during training, which makes more vehicles look small."),
    ])

    heading("How I measured accuracy")
    card_grid([
        ("Accuracy score (AP)", "The benchmark's standard measure. A box only counts if it overlaps the real "
                                "vehicle by at least <b>70%</b>. Higher is better."),
        ("Counting error", "How many vehicles the count is off by in each frame. Lower is better."),
        ("Missed vehicles", "The share of real vehicles a model did not find, broken down by size and by how "
                            "hidden they are."),
        ("Keeping it fair", "Every choice was made on separate validation videos, and the test videos were "
                            "scored <b>only once</b> per model."),
    ])


# ---------- Page: About ----------
def about_page():
    st.title("About the Project")
    st.markdown('<p class="lead">Traffic cameras are already everywhere, and cities use them to see how busy '
                "roads are. The catch is that detection models struggle most in <b>rain, heavy traffic and "
                "darkness</b>, which is exactly when good counts matter. If the model misses cars, the road looks "
                "emptier than it really is. I wanted to see whether training a model with those hard conditions "
                "in mind would fix that.</p>", unsafe_allow_html=True)

    heading("The dataset", "UA-DETRAC, a public benchmark of roadside camera video from 24 locations in Beijing "
                           "and Tianjin, China.")
    html_grid([
        stat_tile("Traffic videos", "100", note="60 for training, 40 for testing"),
        stat_tile("Video frames", "140,131", note="960 × 540 pixels at 25 frames per second"),
        stat_tile("Labeled vehicles", "1.27 M", note="car, bus, van and others"),
        stat_tile("Conditions", "4", note="sunny, cloudy, rainy and night"),
    ], 4)

    heading("Why weather makes this hard")
    weather = [("Sunny", "#f5b301", "&#9728;&#65039;", "The easy case. Light traffic, around <b>6 vehicles</b> "
                "per frame, and not many hidden cars."),
               ("Cloudy", "#8a99a8", "&#9729;&#65039;", "Busy roads with about <b>15 vehicles</b> per frame, in "
                "flat, low-contrast light."),
               ("Rainy", "#2c6fbb", "&#127783;&#65039;", "<b>The hardest.</b> Packed roads, <b>41%</b> of vehicles "
                "partly hidden, and lots of small, far-away cars."),
               ("Night", "#3d3a6b", "&#127769;", "About <b>30 brightness levels darker</b> than daytime, so "
                "vehicles are often just headlights.")]
    html_grid([f'<div class="why" style="--c:{c}"><h5>{i} {n}</h5><p>{t}</p></div>' for n, c, i, t in weather], 4)

    heading("Questions I set out to answer")
    html_grid([
        '<div class="card"><h4>How well do detection and counting work in each condition?</h4><p>It varies a lot, '
        "from <b>89.5 AP</b> on sunny days down to <b>70.8</b> in rain.</p></div>",
        '<div class="card"><h4>What makes some conditions harder?</h4><p>In rain it is crowding, hidden vehicles '
        "and small vehicles. At night it is mostly the darkness.</p></div>",
        '<div class="card"><h4>Can training with the conditions in mind beat the standard approach?</h4><p><b>Yes.</b> '
        "It scores 79.94 against 78.90 AP, misses fewer small vehicles and counts more accurately in every "
        "condition.</p></div>",
    ], 3)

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
