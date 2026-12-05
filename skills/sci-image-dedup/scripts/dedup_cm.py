"""Dual-path intra-image Copy-Move detectors: sift_pixel_cm and wb_lane_ncc."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


MAX_CM_SIDE = 1024


def _patch_gray_ncc(patch_a, patch_b) -> float:
    import cv2
    import numpy as np

    if patch_a.size == 0 or patch_b.size == 0:
        return 0.0
    if patch_a.shape != patch_b.shape:
        h = min(patch_a.shape[0], patch_b.shape[0])
        w = min(patch_a.shape[1], patch_b.shape[1])
        patch_a = patch_a[:h, :w]
        patch_b = patch_b[:h, :w]
    ga = cv2.cvtColor(patch_a, cv2.COLOR_BGR2GRAY).astype(np.float32) if patch_a.ndim == 3 else patch_a.astype(np.float32)
    gb = cv2.cvtColor(patch_b, cv2.COLOR_BGR2GRAY).astype(np.float32) if patch_b.ndim == 3 else patch_b.astype(np.float32)
    sa, sb = float(ga.std()), float(gb.std())
    if sa < 3.5 or sb < 3.5:
        return 0.0
    na = (ga - float(ga.mean())) / (sa + 1e-6)
    nb = (gb - float(gb.mean())) / (sb + 1e-6)
    return float(np.clip(np.mean(na * nb), 0.0, 1.0))


def _is_chart_or_uniform(gray) -> bool:
    import cv2
    import numpy as np

    if float(gray.std()) < 8.0:
        return True
    white_ratio = float(np.mean(gray > 240))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Pure bar/line charts have huge white background and low continuous texture variance
    if white_ratio > 0.62 and lap_var < 450.0:
        return True
    # Flat synthetic bars: very few unique intensity levels dominate
    hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).ravel()
    top3 = float(np.sort(hist)[-3:].sum()) / float(max(1, gray.size))
    if top3 > 0.88 and white_ratio > 0.40:
        return True
    return False


def detect_sift_pixel_cm(img_bgr, modality: str = "other") -> Optional[Dict[str, Any]]:
    """Path A: SIFT g2NN self-match + displacement clustering + pixel-level connected-component verification."""
    import cv2
    import numpy as np

    if (modality or "").lower() in {"chart", "diagram", "flow_cytometry"}:
        return None
    oh, ow = img_bgr.shape[:2]
    if min(oh, ow) < 64:
        return None

    scale = min(1.0, float(MAX_CM_SIDE) / float(max(oh, ow)))
    if scale < 1.0:
        work = cv2.resize(
            img_bgr,
            (max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = img_bgr
    h, w = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    if _is_chart_or_uniform(gray):
        return None

    sift = cv2.SIFT_create(nfeatures=2800)
    kps, des = sift.detectAndCompute(gray, None)
    kps_list = list(kps) if kps is not None else []
    if des is None or len(kps_list) < 20:
        return None

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = list(bf.knnMatch(des, des, k=6))

    min_disp = max(20.0, min(w, h) * 0.08)
    pairs = []
    for row in knn:
        if len(row) < 3:
            continue
        q_idx = row[0].queryIdx
        qx, qy = kps_list[q_idx].pt
        bg_dist = float(row[-1].distance)
        for k_i in range(1, len(row) - 1):
            m = row[k_i]
            tx, ty = kps_list[m.trainIdx].pt
            dist_px = float(np.hypot(tx - qx, ty - qy))
            if dist_px < min_disp:
                continue
            nxt_dist = float(row[k_i + 1].distance)
            if m.distance < 1e-3 or m.distance < 0.72 * nxt_dist or (bg_dist > 1e-3 and m.distance < 0.65 * bg_dist):
                dx, dy = tx - qx, ty - qy
                if dx < 0 or (abs(dx) < 1e-3 and dy < 0):
                    qx, qy, tx, ty = tx, ty, qx, qy
                    dx, dy = -dx, -dy
                pairs.append((qx, qy, tx, ty, dx, dy))
                break

    if len(pairs) < 5:
        return None

    # Quantize displacement vectors into 5px bins and pick top candidate clusters
    bins: Dict[tuple[int, int], List[tuple[float, float, float, float, float, float]]] = {}
    for p in pairs:
        key = (int(round(p[4] / 5.0)), int(round(p[5] / 5.0)))
        bins.setdefault(key, []).append(p)

    # Merge 3x3 neighboring bins
    scored_clusters = []
    for (bx, by), items in bins.items():
        merged = []
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                merged.extend(bins.get((bx + ox, by + oy), []))
        if len(merged) >= 5:
            scored_clusters.append((len(merged), merged))

    scored_clusters.sort(key=lambda x: x[0], reverse=True)
    tried_shifts: set[tuple[int, int]] = set()
    best_hit: Optional[Dict[str, Any]] = None

    for cl_size, cl_items in scored_clusters[:8]:
        dx = int(round(float(np.median([p[4] for p in cl_items]))))
        dy = int(round(float(np.median([p[5] for p in cl_items]))))
        if abs(dx) < 16 and abs(dy) < 16:
            continue
        sk = (dx // 4, dy // 4)
        if sk in tried_shifts:
            continue
        tried_shifts.add(sk)

        # Compute pixel-level overlap region under shift (dx, dy)
        sx1 = max(0, -dx)
        sy1 = max(0, -dy)
        sx2 = min(w, w - dx)
        sy2 = min(h, h - dy)
        if (sx2 - sx1) < 24 or (sy2 - sy1) < 24:
            continue

        reg_a = work[sy1:sy2, sx1:sx2]
        reg_b = work[sy1 + dy : sy2 + dy, sx1 + dx : sx2 + dx]
        diff = np.mean(np.abs(reg_a.astype(np.float32) - reg_b.astype(np.float32)), axis=2)

        # Exclude uniform background pixels from match mask
        ga = gray[sy1:sy2, sx1:sx2]
        grad_a = np.abs(cv2.Laplacian(ga, cv2.CV_32F))
        non_flat = (grad_a > 3.0) | ((ga > 25) & (ga < 240))
        min_area = max(650, int(w * h * 0.008))

        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        cand_boxes: List[Tuple[int, int, int, int, int]] = []
        # Try tight pixel threshold first (prevents dark background merging), then relaxed for JPEG
        for d_thr in (7.5, 15.0):
            match_mask = ((diff < d_thr) & non_flat).astype(np.uint8) * 255
            match_mask = cv2.morphologyEx(match_mask, cv2.MORPH_CLOSE, k_close)
            match_mask = cv2.morphologyEx(match_mask, cv2.MORPH_OPEN, k_open)
            num_lbl, _lbls, stats, _ = cv2.connectedComponentsWithStats(match_mask, connectivity=8)
            found_tight = False
            for cid in range(1, num_lbl):
                cx, cy, cw, ch, carea = [int(v) for v in stats[cid]]
                if carea >= min_area and cw >= 24 and ch >= 24:
                    cand_boxes.append((sx1 + cx, sy1 + cy, sx1 + cx + cw, sy1 + cy + ch, carea))
                    found_tight = True
            if found_tight:
                break

        # Also add tight bounding box of the SIFT cluster inliers (resistant to background merging)
        cl_xs = [p[0] for p in cl_items]
        cl_ys = [p[1] for p in cl_items]
        if cl_xs and cl_ys:
            pad_b = 10
            ix1_c = max(sx1, int(round(min(cl_xs))) - pad_b)
            iy1_c = max(sy1, int(round(min(cl_ys))) - pad_b)
            ix2_c = min(sx2, int(round(max(cl_xs))) + pad_b)
            iy2_c = min(sy2, int(round(max(cl_ys))) + pad_b)
            if (ix2_c - ix1_c) >= 24 and (iy2_c - iy1_c) >= 24:
                c_area = int(
                    np.sum(diff[iy1_c - sy1 : iy2_c - sy1, ix1_c - sx1 : ix2_c - sx1] < 16.0)
                )
                if c_area >= min_area:
                    cand_boxes.append((ix1_c, iy1_c, ix2_c, iy2_c, c_area))

        for ax1, ay1, ax2, ay2, carea in cand_boxes:
            cw, ch = ax2 - ax1, ay2 - ay1
            bx1, by1, bx2, by2 = ax1 + dx, ay1 + dy, ax2 + dx, ay2 + dy
            if bx1 < 0 or by1 < 0 or bx2 > w or by2 > h:
                continue
            # Reject self-overlapping regions (>20% overlap)
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            ov = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if ov > 0.20 * (cw * ch):
                continue

            pa = work[ay1:ay2, ax1:ax2]
            pb = work[by1:by2, bx1:bx2]
            ncc = _patch_gray_ncc(pa, pb)
            if ncc < 0.85:
                continue
            pa_g = cv2.cvtColor(pa, cv2.COLOR_BGR2GRAY)
            if float(pa_g.std()) < 10.0:
                continue

            inv = 1.0 / scale
            hit = {
                "method": "sift_pixel_cm",
                "cluster": int(cl_size),
                "area": int(round(carea * inv * inv)),
                "patch_ncc": round(ncc, 3),
                "score_pct": round(min(99.8, max(88.0, ncc * 100.0)), 1),
                "box_a": [
                    max(0, int(round(ax1 * inv))),
                    max(0, int(round(ay1 * inv))),
                    min(ow, int(round(ax2 * inv))),
                    min(oh, int(round(ay2 * inv))),
                ],
                "box_b": [
                    max(0, int(round(bx1 * inv))),
                    max(0, int(round(by1 * inv))),
                    min(ow, int(round(bx2 * inv))),
                    min(oh, int(round(by2 * inv))),
                ],
            }
            if best_hit is None or (hit["patch_ncc"], hit["area"]) > (best_hit["patch_ncc"], best_hit["area"]):
                best_hit = hit

    return best_hit


def detect_wb_lane_cm(img_bgr, modality: str = "western_blot") -> Optional[Dict[str, Any]]:
    """Path B: Horizontal sliding-window lane autocorrelation for Western Blot / gel strips."""
    import cv2
    import numpy as np

    mod = (modality or "other").lower()
    oh, ow = img_bgr.shape[:2]
    # Morphology gate: WB/gel strip must be horizontal band-like image
    if oh < 36 or ow < 120 or (ow / float(max(1, oh))) < 1.35:
        return None
    if mod not in {"western_blot", "gel", "other"}:
        return None

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Require low color saturation for grayscale blot/gel
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    if float(hsv[:, :, 1].mean()) > 45.0:
        return None
    if _is_chart_or_uniform(gray):
        return None

    # Trim top/bottom 8% to avoid border lines
    y1 = max(2, int(round(oh * 0.08)))
    y2 = min(oh - 2, int(round(oh * 0.92)))
    bh = y2 - y1
    if bh < 24:
        return None

    # Candidate lane widths proportional to strip height
    cand_widths = sorted(
        {
            max(24, min(ow // 3, int(round(bh * f))))
            for f in (0.55, 0.72, 0.90)
            if int(round(bh * f)) >= 24 and int(round(bh * f)) <= ow // 3
        }
    )
    if not cand_widths:
        return None

    best_hit: Optional[Dict[str, Any]] = None
    step = max(4, ow // 70)

    for lw in cand_widths:
        xs = list(range(4, ow - lw - 4, step))
        if len(xs) < 4:
            continue
        # Pre-filter active lane windows containing real band contrast (not blank gel background)
        lanes = []
        for x in xs:
            patch = gray[y1:y2, x : x + lw].astype(np.float32)
            std_v = float(patch.std())
            # Must have vertical intensity transition (dark band on lighter bg or vice versa)
            row_prof = patch.mean(axis=1)
            band_range = float(row_prof.max() - row_prof.min())
            if std_v < 11.0 or band_range < 22.0:
                continue
            norm = (patch - float(patch.mean())) / (std_v + 1e-6)
            lanes.append((x, norm))

        if len(lanes) < 2:
            continue

        for i in range(len(lanes)):
            xa, na = lanes[i]
            for j in range(i + 1, len(lanes)):
                xb, nb = lanes[j]
                if xb - xa < int(lw * 1.15):
                    continue
                ncc = float(np.mean(na * nb))
                if ncc >= 0.985:
                    pa = img_bgr[y1:y2, xa : xa + lw]
                    pb = img_bgr[y1:y2, xb : xb + lw]
                    ga_p = cv2.cvtColor(pa, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    gb_p = cv2.cvtColor(pb, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    std_ratio = float(ga_p.std()) / max(1e-6, float(gb_p.std()))
                    if not (0.80 <= std_ratio <= 1.25):
                        continue
                    centered_diff = float(np.mean(np.abs((ga_p - ga_p.mean()) - (gb_p - gb_p.mean()))))
                    if centered_diff > 7.0:
                        continue
                    exact_ncc = _patch_gray_ncc(pa, pb)
                    if exact_ncc < 0.985:
                        continue
                    hit = {
                        "method": "wb_lane_ncc",
                        "cluster": 0,
                        "area": int(lw * bh),
                        "patch_ncc": round(exact_ncc, 3),
                        "score_pct": round(min(99.8, exact_ncc * 100.0), 1),
                        "box_a": [int(xa), int(y1), int(xa + lw), int(y2)],
                        "box_b": [int(xb), int(y1), int(xb + lw), int(y2)],
                    }
                    if best_hit is None or hit["patch_ncc"] > best_hit["patch_ncc"]:
                        best_hit = hit

    return best_hit


def detect_copymove(img_bgr, modality: str = "other") -> List[Dict[str, Any]]:
    """Run dual-path intra-image Copy-Move detection and return non-duplicate hits."""
    hits: List[Dict[str, Any]] = []
    wb_hit = detect_wb_lane_cm(img_bgr, modality=modality)
    if wb_hit is not None:
        hits.append(wb_hit)
    sift_hit = detect_sift_pixel_cm(img_bgr, modality=modality)
    if sift_hit is not None:
        # Avoid duplicate alert if wb_lane_ncc already caught virtually the same pair
        if not hits:
            hits.append(sift_hit)
        else:
            prev = hits[0]
            if abs(prev["box_a"][0] - sift_hit["box_a"][0]) > 25 or abs(prev["box_b"][0] - sift_hit["box_b"][0]) > 25:
                hits.append(sift_hit)
    return hits
