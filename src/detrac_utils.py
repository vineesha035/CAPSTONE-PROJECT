"""Shared helpers for UA-DETRAC: XML parsing, scale labels, masking, YOLO conversion."""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd

CLASSES = ["car", "bus", "van", "others"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
IMG_W, IMG_H = 960, 540


def parse_xml(xml_path):
    """Parse one video's XML. Returns (boxes DataFrame, metadata dict)."""
    root = ET.parse(xml_path).getroot()
    video = root.get("name") or Path(xml_path).stem

    attr = root.find("sequence_attribute")
    condition, camera_state = None, None
    if attr is not None:
        # The original dataset spells it "sence_weather"
        cond = attr.get("sence_weather") or attr.get("scene_weather") or ""
        condition = cond.strip().lower() or None
        camera_state = attr.get("camera_state")

    ignored = []
    ir = root.find("ignored_region")
    if ir is not None:
        for b in ir.findall("box"):
            ignored.append([float(b.get(k)) for k in ("left", "top", "width", "height")])

    rows = []
    frames = root.findall("frame")
    for fr in frames:
        fnum = int(fr.get("num"))
        tl = fr.find("target_list")
        if tl is None:
            continue
        for t in tl.findall("target"):
            b = t.find("box")
            a = t.find("attribute")
            left, top, w, h = (float(b.get(k)) for k in ("left", "top", "width", "height"))
            occ_area = 0.0
            occ = t.find("occlusion")
            if occ is not None:
                for r in occ.findall("region_overlap"):
                    occ_area += float(r.get("width")) * float(r.get("height"))
            area = w * h
            rows.append(dict(
                video=video,
                frame=fnum,
                track_id=int(t.get("id")),
                left=left, top=top, width=w, height=h,
                vehicle_type=(a.get("vehicle_type", "").strip().lower() if a is not None else None),
                truncation=float(a.get("truncation_ratio", 0)) if a is not None else 0.0,
                occlusion=min(occ_area / area, 1.0) if area > 0 else 0.0,
            ))

    meta = dict(video=video, condition=condition, camera_state=camera_state,
                n_ignored=len(ignored), ignored=ignored, n_frames_annotated=len(frames))
    return pd.DataFrame(rows), meta


def scale_label(w, h):
    """small < 50 px, medium 50 to 150 px, large > 150 px, by sqrt of box area."""
    s = np.sqrt(np.asarray(w, dtype=float) * np.asarray(h, dtype=float))
    return np.select([s < 50, s <= 150], ["small", "medium"], default="large")


def frac_in_ignored(l, t, w, h, ignored):
    """Fraction of each box's area that falls inside the ignored regions."""
    l, t, w, h = (np.asarray(x, dtype=float) for x in (l, t, w, h))
    inter = np.zeros(len(l))
    for il, it, iw, ih in ignored:
        ix = np.clip(np.minimum(l + w, il + iw) - np.maximum(l, il), 0, None)
        iy = np.clip(np.minimum(t + h, it + ih) - np.maximum(t, it), 0, None)
        inter += ix * iy
    area = w * h
    frac = np.divide(inter, area, out=np.zeros_like(inter), where=area > 0)
    return np.clip(frac, 0, 1)


def mask_image(img, ignored, value=114):
    """Fill ignored regions with gray (114 matches YOLO's padding color)."""
    for il, it, iw, ih in ignored:
        x0, y0 = int(max(0, np.floor(il))), int(max(0, np.floor(it)))
        x1 = int(min(img.shape[1], np.ceil(il + iw)))
        y1 = int(min(img.shape[0], np.ceil(it + ih)))
        img[y0:y1, x0:x1] = value
    return img


def yolo_lines(df):
    """YOLO label line per box (class cx cy w h, normalized). None if the clipped box is empty."""
    l = df.left.clip(lower=0)
    t = df.top.clip(lower=0)
    r = (df.left + df.width).clip(upper=IMG_W)
    b = (df.top + df.height).clip(upper=IMG_H)
    ok = (r > l) & (b > t)
    cls = df.vehicle_type.map(CLASS_ID).astype("Int64").astype(str)
    fmt = "{:.6f}".format
    line = (cls + " " + ((l + r) / 2 / IMG_W).map(fmt) + " " + ((t + b) / 2 / IMG_H).map(fmt)
            + " " + ((r - l) / IMG_W).map(fmt) + " " + ((b - t) / IMG_H).map(fmt))
    return line.where(ok, None)
