"""Pre-annotate embryo OBBs (X-AnyLabeling JSON) using MobileSAM + classical foreground recovery.

Generated boxes use ``Embryo`` for single-mask detections and ``Embryo_cluster``
for ellipses peeled from touching/overlapping masks. Reviewers assign
``Embryo_shriveled`` manually in X-AnyLabeling.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import differential_evolution

REPO = Path(__file__).resolve().parents[2]
RAW_DIR = REPO / "training/datasets/raw_data"
CACHE_DIR = Path(os.environ.get("MREX_SAM_CACHE", REPO / "training/datasets/sam_cache"))
PREVIEW_DIR = Path(os.environ.get("MREX_PREANNOTATE_PREVIEW", REPO / "training/datasets/preannotate_preview"))
WEIGHTS = REPO / "training/weights/mobile_sam.pt"

KIND_SINGLE = "single"
KIND_CLUSTER_FIT = "cluster_fit"
KIND_CLUSTER_BOX = "cluster_box"

LABEL_EMBRYO = "Embryo"
LABEL_EMBRYO_SHRIVELED = "Embryo_shriveled"
LABEL_EMBRYO_CLUSTER = "Embryo_cluster"
LABELS = (LABEL_EMBRYO, LABEL_EMBRYO_SHRIVELED, LABEL_EMBRYO_CLUSTER)
KIND_LABELS = {
    KIND_SINGLE: LABEL_EMBRYO,
    KIND_CLUSTER_FIT: LABEL_EMBRYO_CLUSTER,
    KIND_CLUSTER_BOX: LABEL_EMBRYO_CLUSTER,
}


# --------------------------------------------------------------------------- masks

def load_masks(stem: str):
    d = np.load(CACHE_DIR / f"{stem}.npz")
    h, w = int(d["shape"][1]), int(d["shape"][2])
    return np.unpackbits(d["masks"], axis=2)[:, :, :w].astype(bool), d["scores"].astype(float)


def mask_stats(mask: np.ndarray, val: np.ndarray, sat: np.ndarray, score: float) -> dict | None:
    area = int(mask.sum())
    if area < 450 or area > 20000:
        return None
    mv = float(val[mask].mean())
    ms = float(sat[mask].mean())
    if ms > 0.32 or mv < 90:
        return None
    ys, xs = np.where(mask)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    hull_area = cv2.contourArea(cv2.convexHull(pts))
    solidity = area / max(hull_area, 1.0)
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    fill_rect = area / max(rw * rh, 1.0)
    cov = np.cov(np.vstack([xs - xs.mean(), ys - ys.mean()]))
    ev = np.linalg.eigvalsh(cov)
    elong = math.sqrt(float(ev[1]) / max(float(ev[0]), 1e-6))
    return {
        "mask": mask, "area": area, "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
        "val": mv, "sat": ms, "solidity": solidity, "fill": fill_rect, "elong": elong, "score": float(score),
    }


def is_single_shape(area: int, solidity: float, elong: float) -> bool:
    return 700 <= area <= 5000 and solidity >= 0.62 and elong >= 1.5


def single_score(c: dict) -> float:
    s = 0.0
    a = c["area"]
    if 1500 <= a <= 4500:
        s += 1.2
    elif 900 <= a <= 5000:
        s += 0.3
    else:
        s -= 1.2
    s += (c["solidity"] - 0.65) * 2.0
    s += (c["fill"] - 0.45) * 1.5
    e = c["elong"]
    if 1.8 <= e <= 4.2:
        s += 1.0
    elif 1.4 <= e <= 5.0:
        s += 0.2
    else:
        s -= 1.0
    s += (c["score"] - 0.93) * 6.0
    return s


# --------------------------------------------------------------------------- recovery of missed embryos

def classical_foreground(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    val = img.max(axis=2).astype(np.float32)
    mn = img.min(axis=2).astype(np.float32)
    sat = (val - mn) / np.maximum(val, 1.0)
    v4 = cv2.GaussianBlur(val, (0, 0), 4)
    s4 = cv2.GaussianBlur(sat, (0, 0), 4)
    score = v4 * (1.0 - s4)
    lc = score - cv2.GaussianBlur(score, (0, 0), 35)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 3))
    tex = cv2.GaussianBlur(hp, (0, 0), 5)
    fg = ((lc > 8) & (s4 < 0.30) & (tex < 12)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return fg.astype(bool), sat


def recover_missed(img, stem, masks, scores, val, sat, cands, sam_model):
    fg, _ = classical_foreground(img)
    cand_union = np.zeros(fg.shape, dtype=bool)
    for c in cands:
        cand_union |= c["mask"]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    added = 0
    for ci in range(1, n):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        bw = int(stats[ci, cv2.CC_STAT_WIDTH])
        bh = int(stats[ci, cv2.CC_STAT_HEIGHT])
        if area < 600 or min(bw, bh) < 22 or max(bw, bh) > 280:
            continue
        comp = labels == ci
        cover = float((comp & cand_union).sum()) / area
        if cover >= 0.55:
            continue
        # seed at the deepest interior point
        dist = ndi.distance_transform_edt(comp)
        sy, sx = np.unravel_index(int(np.argmax(dist)), dist.shape)
        new_mask = None
        new_score = 0.9
        try:
            res = sam_model(str(RAW_DIR / f"{stem}.bmp"), points=[[int(sx), int(sy)]], labels=[1],
                            device="mps", verbose=False, retina_masks=True, imgsz=1024)[0]
            if res.masks is not None and len(res.masks.data) > 0:
                m = res.masks.data[0].cpu().numpy() > 0.5
                if float((m & comp).sum()) / max(area, 1) > 0.3:
                    new_mask = m
                    new_score = float(res.boxes.conf[0]) if res.boxes is not None else 0.9
        except Exception as exc:  # noqa
            print("  prompt failed:", stem, exc)
        if new_mask is None:
            new_mask = comp
        st = mask_stats(new_mask, val, sat, new_score)
        if st is None:
            continue
        st["id"] = 1000 + ci
        st["source"] = "recovered"
        cands.append(st)
        cand_union |= new_mask
        added += 1
    return added


# --------------------------------------------------------------------------- selection

def select_singles(cands: list[dict]) -> tuple[list[dict], list[dict]]:
    eligible = [c for c in cands if is_single_shape(c["area"], c["solidity"], c["elong"])]
    order = sorted(eligible, key=single_score, reverse=True)
    selected: list[dict] = []
    for c in order:
        m = c["mask"]
        dup = False
        for s in selected:
            sm = s["mask"]
            inter = int((m & sm).sum())
            if inter == 0:
                continue
            iou = inter / (c["area"] + s["area"] - inter)
            contain = inter / min(c["area"], s["area"])
            if iou > 0.35 or contain > 0.6:
                dup = True
                break
        if not dup:
            selected.append(c)
    sel_ids = {id(c) for c in selected}
    union = np.zeros_like(cands[0]["mask"]) if selected else None
    for s in selected:
        union |= s["mask"]
    residuals: list[dict] = []
    for c in cands:
        if id(c) in sel_ids:
            continue
        if is_single_shape(c["area"], c["solidity"], c["elong"]):
            # duplicate / composite of already selected singles?
            if union is not None and float((c["mask"] & union).sum()) / c["area"] > 0.5:
                continue
        # cluster or odd shape: skip if mostly covered by selected singles
        if union is not None and float((c["mask"] & union).sum()) / c["area"] > 0.55:
            continue
        residuals.append(c)
    kept: list[dict] = []
    for c in sorted(residuals, key=lambda x: (x["score"], x["area"]), reverse=True):
        m = c["mask"]
        dup = False
        for k in kept:
            inter = int((m & k["mask"]).sum())
            if inter and inter / min(c["area"], k["area"]) > 0.6:
                dup = True
                break
        if not dup:
            kept.append(c)
    return selected, kept


# --------------------------------------------------------------------------- geometry

def box_from_mask(mask: np.ndarray) -> tuple[float, float, float, float, float]:
    m = mask.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (labels == idx).astype(np.uint8)
    else:
        m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    (cx, cy), (w, h), ang = cv2.minAreaRect(cnt)
    if w < h:
        w, h = h, w
        ang += 90.0
    th = math.radians(ang)
    th = (th + math.pi / 2) % math.pi - math.pi / 2
    return float(cx), float(cy), float(w), float(h), float(th)


def peel_fit(mask: np.ndarray, k: int, seed: int = 0) -> list[tuple[float, float, float, float, float]]:
    ys, xs = np.where(mask)
    pad = 60
    y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
    M = mask[y0:y1, x0:x1].copy()
    h, w = M.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    R = M.copy()
    ellipses: list[tuple[float, float, float, float, float]] = []
    for j in range(k):
        if int(R.sum()) < 150:
            break
        rys, rxs = np.where(R)
        c0y, c0x = float(rys.mean()), float(rxs.mean())
        cov = np.cov(np.vstack([rxs - c0x, rys - c0y])) + np.eye(2) * 1e-3
        ev, evec = np.linalg.eigh(cov)
        major = evec[:, int(np.argmax(ev))]
        th0 = math.atan2(major[1], major[0])
        th0 = (th0 + math.pi / 2) % math.pi - math.pi / 2
        bounds = [(0, w - 1), (0, h - 1), (36.0, 58.0), (13.0, 25.0), (-math.pi / 2, math.pi / 2)]

        def loss(p):
            cx, cy, a, b, th = p
            ct, st = math.cos(th), math.sin(th)
            dx = xx - cx
            dy = yy - cy
            u = dx * ct + dy * st
            v = -dx * st + dy * ct
            E = (u / a) ** 2 + (v / b) ** 2 <= 1.0
            ea = max(float(E.sum()), 1.0)
            inside_r = float((E & R).sum()) / ea
            outside = float((E & ~M).sum()) / ea
            asp = a / b
            prior = 0.25 * (math.log(asp / 2.5) / 0.18) ** 2 + 0.1 * (math.log((a * b) / (48 * 19)) / 0.28) ** 2
            return -inside_r + 0.9 * outside + 0.15 * prior

        rng = np.random.default_rng(seed * 131 + j)
        init = np.array([c0x, c0y, 48.0, 20.0, th0])
        scale = np.array([18.0, 18.0, 5.0, 3.0, 0.5])
        pop = init[None, :] + rng.normal(size=(32, 5)) * scale
        for d, (lo, hi) in enumerate(bounds):
            pop[:, d] = np.clip(pop[:, d], lo, hi)
        res = differential_evolution(loss, bounds, seed=seed * 17 + j, maxiter=40, tol=5e-3,
                                     polish=False, init=pop, mutation=(0.5, 1.0), recombination=0.7, workers=1)
        cx, cy, a, b, th = (float(v) for v in res.x)
        ellipses.append((cx + x0, cy + y0, a, b, th))
        ct, st = math.cos(th), math.sin(th)
        dx = xx - cx
        dy = yy - cy
        u = dx * ct + dy * st
        v = -dx * st + dy * ct
        E = (u / a) ** 2 + (v / b) ** 2 <= 1.0
        R = R & ~E
    return ellipses


def shrink_box_to_frame(cx, cy, w, h, th, width, height, min_scale=0.75):
    ct, st = abs(math.cos(th)), abs(math.sin(th))
    ex = w / 2 * ct + h / 2 * st
    ey = w / 2 * st + h / 2 * ct
    if cx - ex >= 0 and cx + ex <= width - 1 and cy - ey >= 0 and cy + ey <= height - 1:
        return cx, cy, w, h, th
    limits = []
    if ex > 1e-6:
        limits += [cx / ex if cx > 0 else 0.0, (width - 1 - cx) / ex if width - 1 - cx > 0 else 0.0]
    if ey > 1e-6:
        limits += [cy / ey if cy > 0 else 0.0, (height - 1 - cy) / ey if height - 1 - cy > 0 else 0.0]
    scale = min([1.0] + limits)
    if scale >= min_scale:
        return cx, cy, w * scale, h * scale, th
    return cx, cy, w, h, th


def corners(cx, cy, w, h, th):
    ct, st = math.cos(th), math.sin(th)
    u = (ct, st)
    v = (-st, ct)
    hw, hh = w / 2.0, h / 2.0
    return [
        [cx - hw * u[0] - hh * v[0], cy - hw * u[1] - hh * v[1]],
        [cx + hw * u[0] - hh * v[0], cy + hw * u[1] - hh * v[1]],
        [cx + hw * u[0] + hh * v[0], cy + hw * u[1] + hh * v[1]],
        [cx - hw * u[0] + hh * v[0], cy - hw * u[1] + hh * v[1]],
    ]


# --------------------------------------------------------------------------- per image

def process_image(stem: str, sam_model, write_json: bool):
    img = cv2.imread(str(RAW_DIR / f"{stem}.bmp"))
    h, w = img.shape[:2]
    masks, scores = load_masks(stem)
    val = img.max(axis=2).astype(np.float32)
    mn = img.min(axis=2).astype(np.float32)
    sat = (val - mn) / np.maximum(val, 1.0)

    cands = []
    for i in range(masks.shape[0]):
        st = mask_stats(masks[i], val, sat, scores[i])
        if st is not None:
            st["id"] = i
            st["source"] = "sam"
            cands.append(st)
    n_added = recover_missed(img, stem, masks, scores, val, sat, cands, sam_model)

    singles, residuals = select_singles(cands)
    median_area = float(np.median([c["area"] for c in singles])) if singles else 3000.0

    boxes: list[dict] = []
    for c in singles:
        cx, cy, bw, bh, th = box_from_mask(c["mask"])
        boxes.append({"cx": cx, "cy": cy, "w": bw, "h": bh, "theta": th, "kind": KIND_SINGLE, "id": c["id"]})

    for r in residuals:
        m = cv2.morphologyEx(r["mask"].astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        comps = [labels == ci for ci in range(1, n) if int(stats[ci, cv2.CC_STAT_AREA]) >= 500]
        for cm in comps:
            area = int(cm.sum())
            ys, xs = np.where(cm)
            pts = np.column_stack([xs, ys]).astype(np.float32)
            hull = cv2.contourArea(cv2.convexHull(pts))
            solidity = area / max(hull, 1.0)
            cov = np.cov(np.vstack([xs - xs.mean(), ys - ys.mean()]))
            ev = np.linalg.eigvalsh(cov)
            elong = math.sqrt(float(ev[1]) / max(float(ev[0]), 1e-6))
            if is_single_shape(area, solidity, elong):
                cx, cy, bw, bh, th = box_from_mask(cm)
                boxes.append({"cx": cx, "cy": cy, "w": bw, "h": bh, "theta": th, "kind": KIND_SINGLE, "id": r["id"]})
                continue
            k = max(2, min(5, int(round(area / max(median_area, 800.0)))))
            for cx, cy, a, b, th in peel_fit(cm, k, seed=int(r["id"]) % 97):
                th = (th + math.pi / 2) % math.pi - math.pi / 2
                boxes.append({"cx": cx, "cy": cy, "w": 2 * a, "h": 2 * b, "theta": th, "kind": KIND_CLUSTER_FIT, "id": r["id"]})

    if write_json:
        shapes = []
        for b in boxes:
            cx, cy, bw, bh, th = shrink_box_to_frame(b["cx"], b["cy"], b["w"], b["h"], b["theta"], w, h)
            pts = corners(cx, cy, bw, bh, th)
            dx = pts[1][0] - pts[0][0]
            dy = pts[1][1] - pts[0][1]
            direction = math.atan2(dy, dx)
            if direction < 0:
                direction += 2 * math.pi
            shapes.append({
                "label": KIND_LABELS[b["kind"]],
                "score": None,
                "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": "rotation",
                "flags": {},
                "attributes": {},
                "kie_linking": [],
                "direction": float(direction),
            })
        doc = {
            "version": "4.3.5",
            "flags": {},
            "checked": False,
            "shapes": shapes,
            "imagePath": f"{stem}.bmp",
            "imageData": None,
            "imageHeight": h,
            "imageWidth": w,
        }
        (RAW_DIR / f"{stem}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return img, boxes, n_added


def main():
    from ultralytics import SAM

    t0 = time.time()
    stems = sorted(p.stem for p in RAW_DIR.glob("*.bmp"))
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    sam_model = SAM(str(WEIGHTS))
    thumbs = []
    totals = {"single": 0, "cluster_fit": 0, "recovered": 0}
    for stem in stems:
        img, boxes, n_added = process_image(stem, sam_model, write_json=True)
        kinds = {}
        for b in boxes:
            kinds[b["kind"]] = kinds.get(b["kind"], 0) + 1
        totals["single"] += kinds.get(KIND_SINGLE, 0)
        totals["cluster_fit"] += kinds.get(KIND_CLUSTER_FIT, 0)
        totals["recovered"] += n_added
        vis = img.copy()
        for b in boxes:
            pts = np.array(corners(b["cx"], b["cy"], b["w"], b["h"], b["theta"]), dtype=np.int32)
            # Green = Embryo (single), orange = Embryo_cluster (cluster fit estimate).
            color = (0, 220, 0) if b["kind"] == KIND_SINGLE else (0, 165, 255)
            cv2.polylines(vis, [pts], True, color, 3)
        cv2.imwrite(str(PREVIEW_DIR / f"{stem}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        th = cv2.resize(vis, (400, 320))
        cv2.putText(th, stem.replace("Image__2026-12-19__", ""), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(th, f"n={len(boxes)} s={kinds.get(KIND_SINGLE,0)} f={kinds.get(KIND_CLUSTER_FIT,0)} rec={n_added}",
                    (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        thumbs.append(th)
        print(f"{stem}: total={len(boxes)} s={kinds.get(KIND_SINGLE,0)} f={kinds.get(KIND_CLUSTER_FIT,0)} rec={n_added}", flush=True)
    cols = 4
    rows_per_sheet = 3
    for si in range(0, len(thumbs), cols * rows_per_sheet):
        chunk = thumbs[si : si + cols * rows_per_sheet]
        sheet = np.zeros((rows_per_sheet * 320, cols * 400, 3), dtype=np.uint8)
        for i, t in enumerate(chunk):
            r, c = divmod(i, cols)
            sheet[r * 320 : (r + 1) * 320, c * 400 : (c + 1) * 400] = t
        cv2.imwrite(str(PREVIEW_DIR / f"sheet_{si // (cols * rows_per_sheet) + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("TOTALS", totals, "time", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
