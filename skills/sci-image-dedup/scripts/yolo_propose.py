"""Optional dedicated sub-panel YOLO proposer with numbered visual review previews.

Completely self-contained inside `skills/sci-image-dedup/scripts/`:
- Loads a user-supplied sub-panel YOLO `.pt` weight (with optional SHA-256 verification).
- Runs local detection + lightweight post-processing (FlowJo closed-frame alignment/recovery,
  unframed flat-chart rejection, wide outer label stripping, regular-grid gap recovery).
- Emits:
  1. `<out_dir>/proposals/<fig_id>_preview.jpg`: numbered bounding-box overlay for rapid
     single-glance VLM verification (fix only the ~5% missed/extra boxes instead of drawing all).
  2. `<out_dir>/panels.json`: full-figure panel wrapper compatible with `snap-crop`.
  3. `<out_dir>/raw_boxes.json`: `figure_px` coordinate proposals directly consumable by `snap-crop`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from io_utils import (
    ExitError,
    atomic_write_json,
    load_json_file,
    make_web_preview,
    read_image_bgr,
    safe_join,
    validate_rel_path,
    validate_safe_id,
    write_image_bgr,
)
from snap_crop import _dedup_nested_boxes, _is_blank_crop, _strip_outer_text_bands


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _clamp_box(box: List[int], w: int, h: int) -> Optional[List[int]]:
    x1 = max(0, min(w - 1, int(round(box[0]))))
    y1 = max(0, min(h - 1, int(round(box[1]))))
    x2 = max(0, min(w, int(round(box[2]))))
    y2 = max(0, min(h, int(round(box[3]))))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return None
    return [x1, y1, x2, y2]


def _box_area(box: List[int]) -> int:
    return max(0, int(box[2]) - int(box[0])) * max(0, int(box[3]) - int(box[1]))


def _box_iou_iom(a: List[int], b: List[int]) -> Tuple[float, float]:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0, 0.0
    aa = max(1, _box_area(a))
    ab = max(1, _box_area(b))
    iou = inter / float(aa + ab - inter)
    iom = inter / float(min(aa, ab))
    return iou, iom


def _is_unframed_chart_or_flat_graphic(bgr, gray, box: List[int]) -> bool:
    import cv2
    import numpy as np

    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 24 or bh < 24:
        return True
    crop_g = gray[y1:y2, x1:x2]
    white_ratio = float(np.mean(crop_g > 236))
    if white_ratio < 0.62:
        return False
    gx = cv2.Sobel(crop_g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop_g, cv2.CV_32F, 0, 1, ksize=3)
    grad_sq = gx * gx + gy * gy
    flat_ratio = float(np.mean(grad_sq < 64.0))

    if white_ratio >= 0.78 and flat_ratio >= 0.80:
        return True
    if white_ratio >= 0.62 and flat_ratio >= 0.85:
        top_cov = float(np.mean(crop_g[:3, 4:-4] < 220)) if bw > 10 else 0.0
        bot_cov = float(np.mean(crop_g[-3:, 4:-4] < 220)) if bw > 10 else 0.0
        lft_cov = float(np.mean(crop_g[4:-4, :3] < 220)) if bh > 10 else 0.0
        rgt_cov = float(np.mean(crop_g[4:-4, -3:] < 220)) if bh > 10 else 0.0
        if min(top_cov, bot_cov, lft_cov, rgt_cov) < 0.72:
            nw_mask = crop_g < 236
            nw_flat = float(np.mean(grad_sq[nw_mask] < 64.0)) if int(np.count_nonzero(nw_mask)) >= 32 else 1.0
            if nw_flat >= 0.62:
                return True
            lap_var = float(cv2.Laplacian(crop_g, cv2.CV_64F).var())
            hsv_sat = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)[..., 1]
            if lap_var < 900.0 or float(np.mean(hsv_sat > 40)) < 0.18:
                return True
    return False


def _strip_wide_outer_text_band(bgr, gray, box: List[int], min_side: int = 36) -> List[int]:
    import cv2
    import numpy as np

    x1, y1, x2, y2 = [int(v) for v in box]

    def _is_pure_text_strip(sx1: int, sy1: int, sx2: int, sy2: int) -> bool:
        if sx2 <= sx1 + 4 or sy2 <= sy1 + 4:
            return False
        g_s = gray[sy1:sy2, sx1:sx2]
        if float(np.mean(g_s > 236)) < 0.65:
            return False
        hsv_s = cv2.cvtColor(bgr[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2HSV)
        if float(np.mean((hsv_s[..., 1] > 55) & (hsv_s[..., 2] < 235))) > 0.05:
            return False
        nw = (g_s < 232).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(nw, connectivity=8)
        if n_lbl <= 1:
            return True
        max_cc = int(stats[1:, cv2.CC_STAT_AREA].max())
        return (max_cc / float(max(g_s.size, 1))) < 0.14

    def _runs(mask_1d) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        n = len(mask_1d)
        i = 0
        while i < n:
            if mask_1d[i]:
                j = i
                while j < n and mask_1d[j]:
                    j += 1
                if j - i >= 4:
                    out.append((i, j))
                i = j
            else:
                i += 1
        return out

    for _ in range(3):
        bw, bh = x2 - x1, y2 - y1
        if bw < min_side + 16 or bh < min_side + 16:
            break
        sub = gray[y1:y2, x1:x2]
        changed = False

        c_runs = _runs(np.mean(sub > 236, axis=0) >= 0.96)
        for rs, re_ in c_runs:
            if re_ <= int(bw * 0.46) and (bw - re_) >= max(min_side, int(bw * 0.50)):
                if _is_pure_text_strip(x1, y1, x1 + rs, y2) and float(np.mean(sub[:, re_:] < 232)) > 0.25:
                    x1 = x1 + re_
                    changed = True
                    break
        if not changed:
            for rs, re_ in reversed(c_runs):
                if (bw - rs) <= int(bw * 0.46) and rs >= max(min_side, int(bw * 0.50)):
                    if _is_pure_text_strip(x1 + re_, y1, x2, y2) and float(np.mean(sub[:, :rs] < 232)) > 0.25:
                        x2 = x1 + rs
                        changed = True
                        break
        if not changed:
            r_runs = _runs(np.mean(sub > 236, axis=1) >= 0.96)
            for rs, re_ in r_runs:
                if re_ <= int(bh * 0.44) and (bh - re_) >= max(min_side, int(bh * 0.52)):
                    if _is_pure_text_strip(x1, y1, x2, y1 + rs) and float(np.mean(sub[re_:, :] < 232)) > 0.25:
                        y1 = y1 + re_
                        changed = True
                        break
            if not changed:
                for rs, re_ in reversed(r_runs):
                    if (bh - rs) <= int(bh * 0.44) and rs >= max(min_side, int(bh * 0.52)):
                        if _is_pure_text_strip(x1, y1 + re_, x2, y2) and float(np.mean(sub[:rs, :] < 232)) > 0.25:
                            y2 = y1 + rs
                            changed = True
                            break
        if not changed:
            break
        sub2 = gray[y1:y2, x1:x2]
        ys, xs = np.where(sub2 < 236)
        if ys.size > 0 and xs.size > 0:
            nx1, nx2 = x1 + int(xs.min()), x1 + int(xs.max()) + 1
            ny1, ny2 = y1 + int(ys.min()), y1 + int(ys.max()) + 1
            if (nx2 - nx1) >= min_side and (ny2 - ny1) >= min_side:
                x1, y1, x2, y2 = nx1, ny1, nx2, ny2

    return [x1, y1, x2, y2]


def _detect_closed_flow_frames(bgr, gray) -> List[List[int]]:
    import cv2
    import numpy as np

    h, w = gray.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1]

    raw_cands: List[Tuple[List[int], float]] = []
    for thr in (225, 200):
        mask = (gray < thr).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < 75 or ch < 75 or cw > w * 0.72 or ch > h * 0.72:
                continue
            ar = cw / float(max(ch, 1))
            if not (0.55 <= ar <= 1.85):
                continue
            x1, y1, x2, y2 = x, y, x + cw, y + ch
            inset = max(4, min(10, min(cw, ch) // 16))
            if x2 - inset <= x1 + inset or y2 - inset <= y1 + inset:
                continue
            top_c = float(np.mean(gray[y1 : min(y1 + 3, y2), x1 + inset : x2 - inset] < thr))
            bot_c = float(np.mean(gray[max(y1, y2 - 3) : y2, x1 + inset : x2 - inset] < thr))
            lft_c = float(np.mean(gray[y1 + inset : y2 - inset, x1 : min(x1 + 3, x2)] < thr))
            rgt_c = float(np.mean(gray[y1 + inset : y2 - inset, max(x1, x2 - 3) : x2] < thr))
            border_min = min(top_c, bot_c, lft_c, rgt_c)
            if border_min < 0.80:
                continue
            ix1, iy1 = x1 + max(4, cw // 15), y1 + max(4, ch // 15)
            ix2, iy2 = x2 - max(4, cw // 15), y2 - max(4, ch // 15)
            ig = gray[iy1:iy2, ix1:ix2]
            if ig.size < 100:
                continue
            white_in = float(np.mean(ig > 235))
            if not (0.28 <= white_in <= 0.992):
                continue
            color_in = float(np.mean(sat[iy1:iy2, ix1:ix2] > 40))
            dark_in = float(np.mean(ig < 175))
            if color_in < 0.008 and dark_in < 0.015:
                continue
            raw_cands.append(([x1, y1, x2, y2], border_min))

    if not raw_cands:
        return []
    raw_cands.sort(key=lambda t: (-t[1], -_box_area(t[0])))
    deduped: List[List[int]] = []
    for box, _ in raw_cands:
        if all(_box_iou_iom(box, prev)[0] < 0.78 for prev in deduped):
            deduped.append(box)

    # Drop nested internal gates while keeping 4-quadrant outer frames
    ordered = sorted(deduped, key=_box_area, reverse=True)
    n = len(ordered)
    drop = [False] * n
    for i in range(n):
        if drop[i]:
            continue
        ai = max(1, _box_area(ordered[i]))
        children = [
            j
            for j in range(i + 1, n)
            if not drop[j] and _box_area(ordered[j]) < ai * 0.85 and _box_iou_iom(ordered[i], ordered[j])[1] >= 0.85
        ]
        if not children:
            continue
        non_ov: List[int] = []
        for idx in children:
            if all(_box_iou_iom(ordered[idx], ordered[k])[0] < 0.25 for k in non_ov):
                non_ov.append(idx)
        if len(non_ov) >= 2:
            fill_r = sum(_box_area(ordered[k]) for k in non_ov) / float(ai)
            if len(non_ov) <= 4 and fill_r >= 0.85:
                for idx in children:
                    drop[idx] = True
            else:
                drop[i] = True
        else:
            for idx in children:
                if _box_area(ordered[idx]) < ai * 0.45:
                    drop[idx] = True
    return [ordered[i] for i in range(n) if not drop[i]]


def _complete_regular_grid_gaps(bgr, gray, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    import numpy as np

    h, w = gray.shape[:2]
    yolo_idxs = [i for i, it in enumerate(items) if it.get("source") == "yolo_subpanel"]
    if len(yolo_idxs) < 5:
        return items

    visited: set[int] = set()
    added: List[Dict[str, Any]] = []
    for seed in yolo_idxs:
        if seed in visited:
            continue
        sb = items[seed]["bbox"]
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]
        if sw < 45 or sh < 45:
            continue
        cluster = [
            i
            for i in yolo_idxs
            if 0.80 <= (items[i]["bbox"][2] - items[i]["bbox"][0]) / float(sw) <= 1.25
            and 0.80 <= (items[i]["bbox"][3] - items[i]["bbox"][1]) / float(sh) <= 1.25
        ]
        for i in cluster:
            visited.add(i)
        if len(cluster) < 5:
            continue
        med_w = float(np.median([items[i]["bbox"][2] - items[i]["bbox"][0] for i in cluster]))
        med_h = float(np.median([items[i]["bbox"][3] - items[i]["bbox"][1] for i in cluster]))

        def _cluster_1d(vals: List[float], tol: float) -> List[List[int]]:
            order = sorted(range(len(vals)), key=lambda k: vals[k])
            groups: List[List[int]] = []
            for k in order:
                if not groups or abs(vals[k] - float(np.mean([vals[m] for m in groups[-1]]))) > tol:
                    groups.append([k])
                else:
                    groups[-1].append(k)
            return groups

        row_groups = _cluster_1d([0.5 * (items[i]["bbox"][1] + items[i]["bbox"][3]) for i in cluster], med_h * 0.42)
        col_groups = _cluster_1d([0.5 * (items[i]["bbox"][0] + items[i]["bbox"][2]) for i in cluster], med_w * 0.42)
        n_rows, n_cols = len(row_groups), len(col_groups)
        if n_rows < 2 or n_cols < 2 or (n_rows * n_cols) < 6:
            continue

        row_of = {k: r for r, grp in enumerate(row_groups) for k in grp}
        col_of = {k: c for c, grp in enumerate(col_groups) for k in grp}
        occupied = {(row_of[k], col_of[k]): items[idx]["bbox"] for k, idx in enumerate(cluster)}
        missing = [(r, c) for r in range(n_rows) for c in range(n_cols) if (r, c) not in occupied]
        if not (1 <= len(missing) <= 3) or len(occupied) / float(n_rows * n_cols) < 0.75:
            continue

        row_y1 = [int(round(np.median([items[cluster[k]]["bbox"][1] for k in grp]))) for grp in row_groups]
        row_y2 = [int(round(np.median([items[cluster[k]]["bbox"][3] for k in grp]))) for grp in row_groups]
        col_x1 = [int(round(np.median([items[cluster[k]]["bbox"][0] for k in grp]))) for grp in col_groups]
        col_x2 = [int(round(np.median([items[cluster[k]]["bbox"][2] for k in grp]))) for grp in col_groups]
        if max((row_y1[r + 1] - row_y2[r] for r in range(n_rows - 1)), default=0) > med_h * 1.4:
            continue
        if max((col_x1[c + 1] - col_x2[c] for c in range(n_cols - 1)), default=0) > med_w * 1.4:
            continue

        ref_nws = [float(np.mean(gray[b[1] : b[3], b[0] : b[2]] < 236)) for b in occupied.values()]
        min_ref_nw = max(0.15, float(np.percentile(ref_nws, 10)) * 0.45)

        for r, c in missing:
            cand = _clamp_box([col_x1[c], row_y1[r], col_x2[c], row_y2[r]], w, h)
            if cand is None or any(_box_iou_iom(cand, it["bbox"])[0] >= 0.15 for it in items + added):
                continue
            if _is_blank_crop(bgr[cand[1] : cand[3], cand[0] : cand[2]]):
                continue
            if float(np.mean(gray[cand[1] : cand[3], cand[0] : cand[2]] < 236)) < min_ref_nw:
                continue
            if _is_unframed_chart_or_flat_graphic(bgr, gray, cand):
                continue
            added.append(
                {
                    "bbox": cand,
                    "modality": _infer_modality(bgr, gray, cand, "grid_gap_recover"),
                    "confidence": 0.72,
                    "source": "grid_gap_recover",
                }
            )
    return items + added


def _infer_modality(bgr, gray, box: List[int], source: str) -> str:
    import cv2
    import numpy as np

    if source in {"cv_flow_frame", "yolo_flow_aligned"}:
        return "flow_cytometry"
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 20 or bh < 20:
        return "other"
    cg = gray[y1:y2, x1:x2]
    sat = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)[..., 1]
    if float(np.mean(cg < 45)) > 0.38 and float(np.mean(sat > 65)) > 0.025:
        return "fluorescence"
    if (bw / float(max(bh, 1))) >= 1.80 and float(np.mean(sat > 35)) < 0.03 and float(np.mean(cg > 236)) < 0.82:
        return "western_blot"
    return "other"


def _sort_reading_order(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if len(items) <= 1:
        return list(items)
    heights = sorted(max(1, it["bbox"][3] - it["bbox"][1]) for it in items)
    row_band = max(24, int(heights[len(heights) // 2] * 0.45))
    return sorted(items, key=lambda it: (it["bbox"][1] // row_band, it["bbox"][0]))


def _render_numbered_preview(bgr, boxes: List[Dict[str, Any]], fig_id: str, max_side: int = 1800):
    """Draw numbered high-contrast overlay boxes so a multimodal Agent can verify & fix in one glance."""
    import cv2

    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(w, h, 1)))
    if scale < 1.0:
        vis = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    else:
        vis = bgr.copy()

    palette = {
        "flow_cytometry": (220, 90, 20),
        "fluorescence": (200, 180, 0),
        "western_blot": (200, 50, 160),
    }
    thick = max(2, int(round(min(vis.shape[:2]) / 450.0)))
    font_scale = max(0.50, min(0.95, min(vis.shape[:2]) / 1200.0))

    for idx, item in enumerate(boxes, start=1):
        x1, y1, x2, y2 = [int(round(v * scale)) for v in item["bbox"]]
        col = palette.get(item.get("modality", "other"), (30, 50, 235))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
        tag = f"#{idx}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        tx1 = max(0, x1)
        ty1 = max(0, y1)
        cv2.rectangle(vis, (tx1, ty1), (tx1 + tw + 8, ty1 + th + 8), col, -1)
        cv2.putText(vis, tag, (tx1 + 4, ty1 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

    banner_h = 36
    banner = vis.shape[1]
    import numpy as np

    header = np.full((banner_h, banner, 3), (28, 34, 48), dtype=np.uint8)
    title = f"{fig_id} | YOLO Proposals: {len(boxes)} boxes (Review missed/extra boxes before snap-crop)"
    cv2.putText(header, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 248, 255), 2, cv2.LINE_AA)
    return np.vstack([header, vis])


def _predict_boxes(model: Any, bgr, *, conf: float, imgsz: int) -> List[Tuple[List[int], float]]:
    preds = model.predict(bgr, conf=conf, imgsz=imgsz, verbose=False)
    out: List[Tuple[List[int], float]] = []
    if preds and len(preds) > 0 and preds[0].boxes is not None:
        xyxy = preds[0].boxes.xyxy.cpu().numpy()
        confs = preds[0].boxes.conf.cpu().numpy()
        for box, sc in zip(xyxy, confs):
            out.append(([int(round(v)) for v in box.tolist()], float(sc)))
    return out


def propose_figure_boxes(
    bgr,
    raw_preds: List[Tuple[List[int], float]],
    *,
    min_side: int = 18,
    nms_iou: float = 0.65,
) -> List[Dict[str, Any]]:
    """Run lightweight post-processing on raw YOLO boxes for a single figure."""
    import cv2

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    yolo_items: List[Dict[str, Any]] = []
    for box, sc in raw_preds:
        clamped = _clamp_box(box, w, h)
        if clamped is None:
            continue
        if (clamped[2] - clamped[0]) < min_side or (clamped[3] - clamped[1]) < min_side:
            continue
        yolo_items.append({"bbox": clamped, "confidence": sc, "source": "yolo_subpanel"})

    # Fuse closed FlowJo frames
    flow_frames = _detect_closed_flow_frames(bgr, gray)
    fused: List[Dict[str, Any]] = []
    if flow_frames:
        used_flow: set[int] = set()
        for yit in yolo_items:
            yb = yit["bbox"]
            inside = [fi for fi, fb in enumerate(flow_frames) if _box_iou_iom(fb, yb)[1] >= 0.72]
            if len(inside) >= 2:
                for fi in inside:
                    used_flow.add(fi)
                    fused.append({"bbox": list(flow_frames[fi]), "confidence": max(0.8, yit["confidence"]), "source": "cv_flow_frame"})
                continue
            best_fi, best_iou = -1, 0.0
            for fi, fb in enumerate(flow_frames):
                iou_v, _ = _box_iou_iom(yb, fb)
                if iou_v > best_iou:
                    best_iou, best_fi = iou_v, fi
            if best_fi >= 0 and (best_iou >= 0.45 or len(inside) == 1):
                fi = best_fi if best_iou >= 0.45 else inside[0]
                used_flow.add(fi)
                fused.append({"bbox": list(flow_frames[fi]), "confidence": yit["confidence"], "source": "yolo_flow_aligned"})
            else:
                fused.append(yit)
        for fi, fb in enumerate(flow_frames):
            if fi not in used_flow:
                fused.append({"bbox": list(fb), "confidence": 0.78, "source": "cv_flow_frame"})
    else:
        fused = yolo_items

    cleaned: List[Dict[str, Any]] = []
    for it in fused:
        bx = list(it["bbox"])
        src = str(it.get("source") or "yolo_subpanel")
        if src == "yolo_subpanel" and _is_unframed_chart_or_flat_graphic(bgr, gray, bx):
            continue
        if src == "yolo_subpanel":
            s1 = _clamp_box(_strip_outer_text_bands(gray, bx), w, h)
            if s1 is not None and (s1[2] - s1[0]) >= min_side and (s1[3] - s1[1]) >= min_side and _box_area(s1) >= 0.55 * max(1, _box_area(bx)):
                bx = s1
            s2 = _clamp_box(_strip_wide_outer_text_band(bgr, gray, bx, min_side=max(36, min_side)), w, h)
            if s2 is not None and (s2[2] - s2[0]) >= min_side and (s2[3] - s2[1]) >= min_side and _box_area(s2) >= 0.48 * max(1, _box_area(bx)):
                bx = s2
        if _is_blank_crop(bgr[bx[1] : bx[3], bx[0] : bx[2]]):
            continue
        cleaned.append(
            {
                "bbox": bx,
                "modality": _infer_modality(bgr, gray, bx, src),
                "confidence": round(float(it.get("confidence") or 0.0), 3),
                "source": src,
            }
        )

    cleaned = _complete_regular_grid_gaps(bgr, gray, cleaned)
    deduped, _ = _dedup_nested_boxes(cleaned, box_key="bbox", nms_iou=nms_iou, iom_thr=0.80, cross_panel_only=False)
    return _sort_reading_order(deduped)


def run_yolo_propose(
    *,
    manifest_path: str | Path,
    model_path: str | Path,
    out_dir: str | Path,
    expected_sha256: Optional[str] = None,
    conf: float = 0.25,
    imgsz: int = 1024,
    nms_iou: float = 0.65,
    min_side: int = 18,
) -> Dict[str, Any]:
    """Generate sub-panel YOLO proposals, numbered review previews, and snap-crop-ready JSONs."""
    if not (0.0 < conf <= 1.0):
        raise ExitError(f"--conf 必须在 (0, 1] 范围内，当前: {conf}", code=2)
    if not (0.0 <= nms_iou <= 1.0):
        raise ExitError(f"--nms-iou 必须在 [0, 1] 范围内，当前: {nms_iou}", code=2)
    if min_side < 8:
        raise ExitError(f"--min-side 必须 >= 8，当前: {min_side}", code=2)

    m_path = Path(manifest_path).resolve()
    manifest = load_json_file(m_path, "manifest.json")
    if not isinstance(manifest.get("figures"), list):
        raise ExitError("manifest.json 缺少有效的 figures 数组", code=2)

    pt_path = Path(model_path).expanduser().resolve()
    if not pt_path.is_file():
        raise ExitError(f"未找到子图检测模型权重: {pt_path}", code=3)
    if expected_sha256:
        actual = _sha256_file(pt_path)
        if actual != expected_sha256.strip().lower():
            raise ExitError(
                f"子图检测模型 SHA-256 校验失败: expected={expected_sha256.strip().lower()[:16]}..., actual={actual[:16]}...",
                code=3,
            )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ExitError(f"缺少 ultralytics 依赖，无法加载小模型权重: {exc}", code=3) from exc

    model = YOLO(str(pt_path))

    m_base = m_path.parent
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    proposals_dir = safe_join(out_root, "proposals")
    proposals_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = safe_join(out_root, "panels")
    panels_dir.mkdir(parents=True, exist_ok=True)

    panels_figs: List[Dict[str, Any]] = []
    raw_box_panels: List[Dict[str, Any]] = []
    preview_rel_paths: List[str] = []
    total_boxes = 0

    for fig in manifest["figures"]:
        fig_id = validate_safe_id(fig.get("fig_id"), "fig_id")
        img_rel, img_abs = validate_rel_path(fig.get("image_rel"), m_base, field_name="image_rel")
        web_rel_raw = fig.get("web_rel")
        web_rel = validate_rel_path(web_rel_raw, m_base, field_name="web_rel")[0] if web_rel_raw else None

        bgr = read_image_bgr(img_abs)
        h, w = int(bgr.shape[0]), int(bgr.shape[1])

        raw_preds = _predict_boxes(model, bgr, conf=conf, imgsz=imgsz)
        proposed = propose_figure_boxes(bgr, raw_preds, min_side=min_side, nms_iou=nms_iou)

        # Render numbered visual preview for rapid VLM verification
        prev_rel = f"proposals/{fig_id}_preview.jpg"
        prev_abs = safe_join(out_root, prev_rel)
        prev_img = _render_numbered_preview(bgr, proposed, fig_id=fig_id)
        write_image_bgr(prev_abs, prev_img, quality=88)
        preview_rel_paths.append(prev_rel)

        # Full-figure panel entry so snap-crop can consume panels.json + raw_boxes.json directly
        panel_id = f"{fig_id}_P01"
        panel_rel = f"panels/{panel_id}.png"
        panel_abs = safe_join(out_root, panel_rel)
        if not panel_abs.exists():
            write_image_bgr(panel_abs, bgr)

        # Copy figure/web assets only when out_dir differs from manifest base
        if out_root != m_base.resolve():
            dst_img = safe_join(out_root, img_rel)
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            if not dst_img.exists():
                write_image_bgr(dst_img, bgr)
            if web_rel:
                dst_web = safe_join(out_root, web_rel)
                dst_web.parent.mkdir(parents=True, exist_ok=True)
                if not dst_web.exists():
                    write_image_bgr(dst_web, make_web_preview(bgr, 1600), quality=88)

        panels_figs.append(
            {
                "fig_id": fig_id,
                "title": fig.get("title") or fig_id,
                "source_file": fig.get("source_file") or "",
                "source_type": fig.get("source_type") or "image",
                "page": int(fig.get("page") or 1),
                "width": w,
                "height": h,
                "image_rel": img_rel,
                "web_rel": web_rel,
                "panels": [
                    {
                        "panel_id": panel_id,
                        "fig_id": fig_id,
                        "bbox": [0, 0, w, h],
                        "width": w,
                        "height": h,
                        "image_rel": panel_rel,
                        "source": "yolo_propose_full_figure",
                    }
                ],
            }
        )

        boxes_out = [
            {
                "index": idx,
                "bbox": list(it["bbox"]),
                "modality": it["modality"],
                "confidence": it["confidence"],
                "source": it["source"],
            }
            for idx, it in enumerate(proposed, start=1)
        ]
        total_boxes += len(boxes_out)
        raw_box_panels.append(
            {
                "panel_id": panel_id,
                "fig_id": fig_id,
                "preview_rel": prev_rel,
                "boxes": boxes_out,
            }
        )

    panels_doc = {
        "schema_version": "1.0",
        "backend": "yolo_propose",
        "model": pt_path.name,
        "figures": panels_figs,
    }
    raw_boxes_doc = {
        "schema_version": "1.0",
        "coord_space": "figure_px",
        "backend": "yolo_propose",
        "model": pt_path.name,
        "panels": raw_box_panels,
    }

    atomic_write_json(out_root / "panels.json", panels_doc)
    atomic_write_json(out_root / "raw_boxes.json", raw_boxes_doc)

    return {
        "figure_count": len(panels_figs),
        "total_boxes": total_boxes,
        "panels_json": str(out_root / "panels.json"),
        "raw_boxes_json": str(out_root / "raw_boxes.json"),
        "previews": preview_rel_paths,
    }
