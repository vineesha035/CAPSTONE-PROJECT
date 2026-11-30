"""Benchmark scoring for UA-DETRAC: prediction, AP at IoU 0.7 and per-vehicle hits."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from tqdm.auto import tqdm
import detrac_utils as du

CONDS = ["sunny", "cloudy", "rainy", "night"]


def find_img_dirs(raw="/content/raw"):
    img_map = {}
    for root, dirs, fnames in os.walk(raw):
        name = os.path.basename(root)
        if name.startswith("MVI_") and any(f.endswith(".jpg") for f in fnames) and name not in img_map:
            img_map[name] = Path(root)
    return img_map


def predict_videos(model, videos, meta_idx, img_map, out_dir, imgsz=640, batch=32):
    """Runs the model on every frame of each video (ignored regions grayed) and saves one file per video."""
    os.makedirs(out_dir, exist_ok=True)
    for vid in tqdm(videos, desc="Predicting"):
        out = f"{out_dir}/{vid}.parquet"
        if os.path.exists(out):
            continue
        ign = meta_idx.loc[vid, "ignored"]
        files = sorted(img_map[vid].glob("img*.jpg"))
        parts = []
        for i in range(0, len(files), batch):
            chunk = files[i:i + batch]
            ims = [du.mask_image(cv2.imread(str(f)), ign) for f in chunk]
            results = model.predict(ims, imgsz=imgsz, conf=0.001, max_det=100, verbose=False)
            for f, r in zip(chunk, results):
                if len(r.boxes) == 0:
                    continue
                d = pd.DataFrame(r.boxes.xyxy.cpu().numpy(), columns=["x1", "y1", "x2", "y2"])
                d["conf"] = r.boxes.conf.cpu().numpy()
                d["cls"] = r.boxes.cls.cpu().numpy().astype(int)
                d["frame"] = int(f.stem[3:])
                parts.append(d)
        cols = ["x1", "y1", "x2", "y2", "conf", "cls", "frame"]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
        df["video"] = vid
        df.to_parquet(out, index=False)


def load_preds(out_dir, videos):
    return pd.concat([pd.read_parquet(f"{out_dir}/{v}.parquet") for v in videos], ignore_index=True)


def _xyxy(g):
    return np.stack([g.left.values, g.top.values, (g.left + g.width).values, (g.top + g.height).values], axis=1)


def _iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_video(g, p, ign, thr=0.7, min_conf=0.0):
    """g: labeled boxes of one video, p: its detections.
    Returns confidences and TP flags of counted detections, and which kept labeled boxes were found."""
    p = p[p.conf >= min_conf]
    if len(p) and ign:
        fi = du.frac_in_ignored(p.x1.values, p.y1.values, (p.x2 - p.x1).values, (p.y2 - p.y1).values, ign)
        p = p[fi <= 0.5]
    gk = g[g.keep]
    hit = pd.Series(False, index=gk.index)
    keep_by = {f: x for f, x in gk.groupby("frame")}
    drop_by = {f: _xyxy(x) for f, x in g[~g.keep].groupby("frame")}
    confs, tps = [], []
    for f, pf in p.groupby("frame"):
        pf = pf.sort_values("conf", ascending=False)
        P = pf[["x1", "y1", "x2", "y2"]].values
        gf = keep_by.get(f)
        G = _xyxy(gf) if gf is not None else np.zeros((0, 4))
        Gd = drop_by.get(f)
        ious = _iou(P, G) if len(G) else None
        iou_d = _iou(P, Gd).max(1) if Gd is not None and len(Gd) else None
        matched = np.zeros(len(G), bool)
        tp = np.zeros(len(P))
        counted = np.ones(len(P), bool)
        for i in range(len(P)):
            if ious is not None:
                j = ious[i].argmax()
                if ious[i, j] >= thr:
                    if not matched[j]:
                        matched[j] = True
                        tp[i] = 1
                    continue
            if iou_d is not None and iou_d[i] >= thr:
                counted[i] = False
        if gf is not None:
            hit.loc[gf.index[matched]] = True
        confs.append(pf.conf.values[counted])
        tps.append(tp[counted])
    conf = np.concatenate(confs) if confs else np.array([])
    tp = np.concatenate(tps) if tps else np.array([])
    return conf, tp, hit


def ap_11pt(conf, tp, n_gt):
    order = np.argsort(-conf)
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    return 100 * np.mean([precision[recall >= t].max() if (recall >= t).any() else 0 for t in np.linspace(0, 1, 11)])


def ap_table(boxes, preds, meta_idx, videos):
    """Benchmark AP overall and per condition for the given videos."""
    by_vid_g = {v: x for v, x in boxes[boxes.video.isin(videos)].groupby("video")}
    by_vid_p = {v: x for v, x in preds.groupby("video")}
    per = {}
    for v in tqdm(videos, desc="Matching"):
        conf, tp, hit = match_video(by_vid_g[v], by_vid_p.get(v, preds.iloc[0:0]), meta_idx.loc[v, "ignored"])
        per[v] = (conf, tp, int(by_vid_g[v].keep.sum()))
    groups = [("Overall", list(videos))] + [(c.capitalize(), [v for v in videos if meta_idx.loc[v, "condition"] == c]) for c in CONDS]
    rows = []
    for name, vids in groups:
        if not vids:
            continue
        conf = np.concatenate([per[v][0] for v in vids])
        tp = np.concatenate([per[v][1] for v in vids])
        n = sum(per[v][2] for v in vids)
        rows.append({"Subset": name, "Videos": len(vids), "Frames": int(meta_idx.loc[vids, "n_images"].sum()),
                     "Vehicle boxes": n, "AP (IoU 0.7)": round(ap_11pt(conf, tp, n), 2)})
    return pd.DataFrame(rows).set_index("Subset")
