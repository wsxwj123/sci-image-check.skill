"""White-gap + zero-gap 3-level pixel boundary snapping and unit cropping."""

from __future__ import annotations

import shutil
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

ALLOWED_MODALITIES = {
    "fluorescence", "histology", "sem", "tem", "western_blot",
    "flow_cytometry", "in_vivo", "brightfield", "gel", "other", "chart", "diagram",
}
CHART_MODALITIES = {"chart", "diagram"}


def _iou(a: List[int], b: List[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(aa + ab - inter)


def _iom(a: List[int], b: List[int]) -> float:
    """Intersection over Minimum area: detects nested/contained boxes even when IoU is small."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(min(aa, ab))


def _dedup_nested_boxes(
    items: List[Dict[str, Any]],
    box_key: str,
    nms_iou: float = 0.65,
    iom_thr: float = 0.80,
) -> Tuple[List[Dict[str, Any]], int]:
    """Deduplicate overlapping & nested boxes with bidirectional Subdivision guard:
    - If a big box encloses >=2 mutually disjoint smaller boxes (composite container), drop the big box.
    - Otherwise (e.g., cross-panel truncated fragment inside a complete unit), keep the big box and drop the fragment.
    """
    if len(items) <= 1:
        return list(items), 0

    ordered = sorted(
        items,
        key=lambda it: (it[box_key][2] - it[box_key][0]) * (it[box_key][3] - it[box_key][1]),
        reverse=True,
    )
    n = len(ordered)
    areas = [
        max(1, (it[box_key][2] - it[box_key][0]) * (it[box_key][3] - it[box_key][1]))
        for it in ordered
    ]

    # Pass 1: Identify composite mega-boxes that strictly wrap >=2 mutually disjoint sub-units
    drop_container = [False] * n
    for i in range(n):
        bi = ordered[i][box_key]
        ai = areas[i]
        children: List[int] = []
        for j in range(i + 1, n):
            if areas[j] >= ai * 0.92:
                continue
            if _iom(bi, ordered[j][box_key]) >= iom_thr:
                children.append(j)
        if len(children) < 2:
            continue
        # Greedily select mutually disjoint children (largest first)
        disjoint: List[int] = []
        for j in children:
            bj = ordered[j][box_key]
            if all(
                _iou(bj, ordered[d][box_key]) < 0.20 and _iom(bj, ordered[d][box_key]) < 0.30
                for d in disjoint
            ):
                disjoint.append(j)
        cov = sum(areas[d] for d in disjoint) / float(ai)
        if len(disjoint) >= 3 or (len(disjoint) >= 2 and cov >= 0.35):
            drop_container[i] = True

    # Pass 2: Standard IoU + IoM suppression (keep larger valid box first)
    # Distinguish cross-panel truncated fragments / large duplicates from legitimate small same-panel insets
    def _is_nested_duplicate(small_it: Dict[str, Any], big_it: Dict[str, Any]) -> bool:
        sb, bb = small_it[box_key], big_it[box_key]
        if _iou(sb, bb) >= nms_iou:
            return True
        if _iom(sb, bb) < iom_thr:
            return False
        # Cross-panel containment is almost always EMBO overlap truncation (e.g. half-cut unit)
        if small_it.get("panel_id") != big_it.get("panel_id"):
            return True
        sa = max(1, (sb[2] - sb[0]) * (sb[3] - sb[1]))
        ba = max(1, (bb[2] - bb[0]) * (bb[3] - bb[1]))
        if (sa / float(ba)) >= 0.25:
            return True
        # Same-panel small box flush with >=2 borders of the enclosing box is a truncated fragment, not an inset
        tol = max(10, int(0.06 * min(bb[2] - bb[0], bb[3] - bb[1])))
        flush_sides = sum([
            abs(sb[0] - bb[0]) <= tol,
            abs(sb[1] - bb[1]) <= tol,
            abs(sb[2] - bb[2]) <= tol,
            abs(sb[3] - bb[3]) <= tol,
        ])
        return flush_sides >= 2

    kept: List[Dict[str, Any]] = []
    skipped = 0
    for i, it in enumerate(ordered):
        if drop_container[i]:
            skipped += 1
            continue
        if any(_is_nested_duplicate(it, k) for k in kept):
            skipped += 1
            continue
        kept.append(it)

    return kept, skipped


def _overlap_1d(a1: int, a2: int, b1: int, b2: int) -> float:
    inter = max(0, min(a2, b2) - max(a1, b1))
    denom = max(1, min(a2 - a1, b2 - b1))
    return inter / float(denom)


def _is_blank_crop(crop_bgr) -> bool:
    import cv2
    import numpy as np

    if crop_bgr.size == 0:
        return True
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    mean_v = float(gray.mean())
    std_v = float(gray.std())
    non_white = float(np.mean(gray < 240))
    if mean_v > 246.0 and std_v < 6.0:
        return True
    if non_white < 0.03 and std_v < 10.0 and mean_v > 220.0:
        return True
    return False


def _trim_frame_header_bar(gray, box: List[int], min_side: int = 60) -> List[int]:
    """Strip a thin top/bottom table header bar (e.g. 'G4' above a full-width divider line) inside a framed plot."""
    import numpy as np

    x1, y1, x2, y2 = [int(v) for v in box]
    for _ in range(2):
        ih, iw = y2 - y1, x2 - x1
        if ih < min_side + 16 or iw < min_side:
            break
        in_strip = gray[y1:y2, max(0, x1 + 4) : max(x1 + 5, x2 - 4)]
        if in_strip.size == 0:
            break
        row_dark = np.mean(in_strip < 224, axis=1)
        trimmed = False

        # Top header divider within top 12px..22%
        top_hi = min(ih - min_side, int(ih * 0.22))
        if top_hi >= 12:
            cand_rs = [r for r in range(12, top_hi + 1) if float(row_dark[r]) >= 0.85]
            if cand_rs:
                r_cut = cand_rs[-1]
                hdr = gray[y1 + 2 : y1 + r_cut - 1, x1 + 3 : x2 - 3]
                if hdr.size > 0 and float(np.mean(hdr > 235)) > 0.72:
                    y1 = y1 + r_cut
                    trimmed = True

        # Bottom footer divider within bottom 12px..22%
        if not trimmed:
            bot_lo = max(min_side, ih - int(ih * 0.22))
            if bot_lo <= ih - 12:
                cand_rs = [r for r in range(bot_lo, ih - 11) if float(row_dark[r]) >= 0.85]
                if cand_rs:
                    r_cut = cand_rs[0]
                    ftr = gray[y1 + r_cut + 2 : y2 - 2, x1 + 3 : x2 - 3]
                    if ftr.size > 0 and float(np.mean(ftr > 235)) > 0.72:
                        y2 = y1 + r_cut + 1
                        trimmed = True

        if not trimmed:
            break
    return [x1, y1, x2, y2]


def _discover_cv_framed_boxes(gray, min_side: int = 60) -> List[List[int]]:
    """Globally detect axis-aligned rectangular frames (black or light-gray thin borders, gray < 224)
    so framed flow cytometry / scatter plots snap with 0px error even under +-80px VLM drift.
    """
    import cv2
    import numpy as np

    H, W = gray.shape[:2]
    if H < min_side or W < min_side:
        return []

    mask = (gray < 222).astype(np.uint8)
    klen = max(40, min_side // 2)
    h_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    v_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    h_lines = cv2.morphologyEx(h_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
    v_lines = cv2.morphologyEx(v_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, klen)))
    grid = cv2.bitwise_or(h_lines, v_lines)
    grid_d = cv2.dilate(grid, np.ones((3, 3), np.uint8), iterations=1)

    cands: List[List[int]] = []

    # Method 1: Enclosed interior components (handles shared-border grids & touching frames)
    inv = (grid_d == 0).astype(np.uint8)
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for lbl in range(1, num_l):
        x, y, w, h, area = [int(v) for v in stats[lbl]]
        if w < min_side - 4 or h < min_side - 4:
            continue
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        if area / float(w * h) < 0.88:
            continue
        cands.append([max(0, x - 2), max(0, y - 2), min(W, x + w + 2), min(H, y + h + 2)])

    # Method 2: Contour bounding boxes (handles frames with internal gating rectangles / quadrant crosses)
    contours, _ = cv2.findContours(grid_d, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < min_side or h < min_side:
            continue
        if w > W * 0.96 and h > H * 0.96:
            continue
        cands.append([int(x), int(y), int(x + w), int(y + h)])

    verified: List[List[int]] = []
    for bx1, by1, bx2, by2 in cands:
        bw, bh = bx2 - bx1, by2 - by1
        if bw < min_side or bh < min_side:
            continue

        def _best_h(yc: int) -> Tuple[int, float]:
            lo, hi = max(0, yc - 4), min(H - 1, yc + 4)
            ix1, ix2 = max(0, bx1 + 4), min(W, bx2 - 4)
            if ix2 <= ix1:
                return yc, 0.0
            covs = np.mean(gray[lo : hi + 1, ix1:ix2] < 224, axis=1)
            bi = int(np.argmax(covs))
            return lo + bi, float(covs[bi])

        def _best_v(xc: int) -> Tuple[int, float]:
            lo, hi = max(0, xc - 4), min(W - 1, xc + 4)
            iy1, iy2 = max(0, by1 + 4), min(H, by2 - 4)
            if iy2 <= iy1:
                return xc, 0.0
            covs = np.mean(gray[iy1:iy2, lo : hi + 1] < 224, axis=0)
            bi = int(np.argmax(covs))
            return lo + bi, float(covs[bi])

        ny1, tc = _best_h(by1)
        ny2_l, bc = _best_h(by2 - 1)
        nx1, lc = _best_v(bx1)
        nx2_l, rc = _best_v(bx2 - 1)
        nx2, ny2 = nx2_l + 1, ny2_l + 1
        if min(tc, bc, lc, rc) < 0.82:
            continue
        if (nx2 - nx1) < min_side or (ny2 - ny1) < min_side:
            continue
        inner = gray[ny1 + 3 : ny2 - 3, nx1 + 3 : nx2 - 3]
        if inner.size == 0 or float(np.mean(inner > 235)) < 0.35:
            continue
        trimmed = _trim_frame_header_bar(gray, [int(nx1), int(ny1), int(nx2), int(ny2)], min_side=min_side)
        verified.append(trimmed)

    verified.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    uniq: List[List[int]] = []
    for b in verified:
        if any(_iou(b, k) >= 0.88 for k in uniq):
            continue
        uniq.append(b)
    return uniq


def _anchor_boxes_to_framed_blocks(
    boxes: List[List[int]],
    framed_blocks: List[List[int]],
) -> List[bool]:
    """One-to-one snap VLM boxes onto globally discovered rectangular plot frames (tolerates +-80px drift)."""
    import math

    n = len(boxes)
    locked = [False] * n
    if not framed_blocks or n == 0:
        return locked

    cands: List[Tuple[float, int, int]] = []
    for i in range(n):
        vx1, vy1, vx2, vy2 = boxes[i]
        vw, vh = max(1, vx2 - vx1), max(1, vy2 - vy1)
        va = float(vw * vh)
        vcx, vcy = (vx1 + vx2) * 0.5, (vy1 + vy2) * 0.5
        v_ar = vw / float(vh)

        for fi, fb in enumerate(framed_blocks):
            fx1, fy1, fx2, fy2 = fb
            fw, fh = max(1, fx2 - fx1), max(1, fy2 - fy1)
            fa = float(fw * fh)
            f_ar = fw / float(fh)

            area_ratio = min(va, fa) / max(va, fa)
            ar_ratio = max(v_ar / f_ar, f_ar / v_ar)
            if area_ratio < 0.40 or ar_ratio > 1.95:
                continue

            ov_iou = _iou(boxes[i], fb)
            fcx, fcy = (fx1 + fx2) * 0.5, (fy1 + fy2) * 0.5
            diag = math.hypot(max(vw, fw), max(vh, fh))
            dist_norm = math.hypot(vcx - fcx, vcy - fcy) / max(1.0, diag)
            if ov_iou < 0.25 and dist_norm > 0.45:
                continue

            score = 0.70 * ov_iou + 0.30 * max(0.0, 1.0 - dist_norm)
            cands.append((score, i, fi))

    cands.sort(key=lambda x: x[0], reverse=True)
    used_v: set[int] = set()
    used_f: List[List[int]] = []
    for _, i, fi in cands:
        if i in used_v:
            continue
        fb = framed_blocks[fi]
        # Avoid assigning an inner quadrant/gating sub-frame if its parent frame was already claimed (or vice versa)
        if any(_iom(fb, uf) >= 0.80 for uf in used_f):
            continue
        used_v.add(i)
        used_f.append(fb)
        boxes[i] = list(fb)
        locked[i] = True

    return locked


def _detect_black_frame_edges(
    gray, box: List[int], search_pad: int = 22
) -> Tuple[bool, List[int]]:
    """Lock onto full-length (>72%) dark or light-gray border lines for white-background framed plots."""
    import numpy as np

    H, W = gray.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 24 or bh < 24:
        return False, box

    crop_g = gray[y1:y2, x1:x2]
    white_ratio = float(np.mean(crop_g > 240))
    if white_ratio <= 0.35:
        return False, box

    dark_thr = 212
    min_cov = 0.74
    found_edges: Dict[str, int] = {}

    # Top edge
    ty_lo, ty_hi = max(0, y1 - search_pad), min(H - 1, y1 + search_pad)
    ix1, ix2 = max(0, x1 + int(bw * 0.04)), min(W, x2 - int(bw * 0.04))
    if ix2 > ix1 and ty_hi >= ty_lo:
        strip = gray[ty_lo : ty_hi + 1, ix1:ix2]
        covs = np.mean(strip < dark_thr, axis=1)
        best_i = int(np.argmax(covs))
        if float(covs[best_i]) > min_cov:
            found_edges["top"] = ty_lo + best_i

    # Bottom edge
    by_lo, by_hi = max(0, y2 - 1 - search_pad), min(H - 1, y2 - 1 + search_pad)
    if ix2 > ix1 and by_hi >= by_lo:
        strip = gray[by_lo : by_hi + 1, ix1:ix2]
        covs = np.mean(strip < dark_thr, axis=1)
        best_i = int(np.argmax(covs))
        if float(covs[best_i]) > min_cov:
            found_edges["bottom"] = by_lo + best_i + 1

    # Left edge
    lx_lo, lx_hi = max(0, x1 - search_pad), min(W - 1, x1 + search_pad)
    iy1, iy2 = max(0, y1 + int(bh * 0.04)), min(H, y2 - int(bh * 0.04))
    if iy2 > iy1 and lx_hi >= lx_lo:
        strip = gray[iy1:iy2, lx_lo : lx_hi + 1]
        covs = np.mean(strip < dark_thr, axis=0)
        best_i = int(np.argmax(covs))
        if float(covs[best_i]) > min_cov:
            found_edges["left"] = lx_lo + best_i

    # Right edge
    rx_lo, rx_hi = max(0, x2 - 1 - search_pad), min(W - 1, x2 - 1 + search_pad)
    if iy2 > iy1 and rx_hi >= rx_lo:
        strip = gray[iy1:iy2, rx_lo : rx_hi + 1]
        covs = np.mean(strip < dark_thr, axis=0)
        best_i = int(np.argmax(covs))
        if float(covs[best_i]) > min_cov:
            found_edges["right"] = rx_lo + best_i + 1

    if len(found_edges) >= 3:
        nx1 = found_edges.get("left", x1)
        ny1 = found_edges.get("top", y1)
        nx2 = found_edges.get("right", x2)
        ny2 = found_edges.get("bottom", y2)
        if nx2 - nx1 >= 20 and ny2 - ny1 >= 20:
            snapped = _trim_frame_header_bar(gray, [int(nx1), int(ny1), int(nx2), int(ny2)], min_side=24)
            return True, snapped
    return False, box


def _snap_free_edge_white_gap(
    gray, box: List[int], side: str, max_shift: int = 12
) -> int:
    """Snap a single free outer edge against white background (trim white margin or expand slightly)."""
    import numpy as np

    H, W = gray.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    white_thr = 240

    if side in {"left", "right"}:
        sy1 = max(0, y1 + int(bh * 0.08))
        sy2 = min(H, y2 - int(bh * 0.08))
        if sy2 <= sy1:
            return x1 if side == "left" else x2
        col_white = lambda c: float(np.mean(gray[sy1:sy2, c] > white_thr))
        if side == "left":
            cur = x1
            # If currently on white, shrink inward up to max_shift
            if cur < W and col_white(cur) >= 0.96:
                for step in range(1, min(max_shift + 1, bw // 3)):
                    c = cur + step
                    if c < x2 - 4 and col_white(c) < 0.94:
                        return c
                return cur
            # Otherwise expand outward up to max_shift until hitting white gap
            best = cur
            for step in range(1, max_shift + 1):
                c = cur - step
                if c < 0:
                    break
                if col_white(c) >= 0.96:
                    return best
                best = c
            return cur
        else:
            cur = x2 - 1
            if cur >= 0 and col_white(cur) >= 0.96:
                for step in range(1, min(max_shift + 1, bw // 3)):
                    c = cur - step
                    if c > x1 + 4 and col_white(c) < 0.94:
                        return c + 1
                return x2
            best = x2
            for step in range(1, max_shift + 1):
                c = cur + step
                if c >= W:
                    break
                if col_white(c) >= 0.96:
                    return best
                best = c + 1
            return x2
    else:
        sx1 = max(0, x1 + int(bw * 0.08))
        sx2 = min(W, x2 - int(bw * 0.08))
        if sx2 <= sx1:
            return y1 if side == "top" else y2
        row_white = lambda r: float(np.mean(gray[r, sx1:sx2] > white_thr))
        if side == "top":
            cur = y1
            if cur < H and row_white(cur) >= 0.96:
                for step in range(1, min(max_shift + 1, bh // 3)):
                    r = cur + step
                    if r < y2 - 4 and row_white(r) < 0.94:
                        return r
                return cur
            best = cur
            for step in range(1, max_shift + 1):
                r = cur - step
                if r < 0:
                    break
                if row_white(r) >= 0.96:
                    return best
                best = r
            return cur
        else:
            cur = y2 - 1
            if cur >= 0 and row_white(cur) >= 0.96:
                for step in range(1, min(max_shift + 1, bh // 3)):
                    r = cur - step
                    if r > y1 + 4 and row_white(r) < 0.94:
                        return r + 1
                return y2
            best = y2
            for step in range(1, max_shift + 1):
                r = cur + step
                if r >= H:
                    break
                if row_white(r) >= 0.96:
                    return best
                best = r + 1
            return y2


def _snap_free_edge_general(
    gray, lab, box: List[int], side: str, max_shift: int = 10
) -> int:
    """For non-white backgrounds (e.g. black outer frame or tight borders), refine free edge gently."""
    import numpy as np

    H, W = gray.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1

    # Check if outer surrounding strip is predominantly white
    if side == "left":
        out_strip = gray[y1:y2, max(0, x1 - 6) : max(1, x1)]
    elif side == "right":
        out_strip = gray[y1:y2, min(W - 1, x2) : min(W, x2 + 6)]
    elif side == "top":
        out_strip = gray[max(0, y1 - 6) : max(1, y1), x1:x2]
    else:
        out_strip = gray[min(H - 1, y2) : min(H, y2 + 6), x1:x2]

    if out_strip.size > 0 and float(np.mean(out_strip > 235)) >= 0.70:
        return _snap_free_edge_white_gap(gray, box, side, max_shift=12)

    # Dark background outer margin trimming (only if outside is uniform dark/colored frame and inside has content)
    if side in {"left", "right"}:
        sy1, sy2 = max(0, y1 + int(bh * 0.08)), min(H, y2 - int(bh * 0.08))
        if sy2 <= sy1:
            return x1 if side == "left" else x2
        ref = x1 if side == "left" else x2
        lo, hi = max(1, ref - max_shift), min(W - 2, ref + max_shift)
        if hi <= lo:
            return ref
        best_c, best_score = ref, -1.0
        for c in range(lo, hi + 1):
            d_lab = np.linalg.norm(
                lab[sy1:sy2, c, :].astype(np.float32) - lab[sy1:sy2, c - 1, :].astype(np.float32),
                axis=1,
            )
            score = float(np.median(d_lab) + 0.35 * np.mean(d_lab)) * float(
                np.exp(-0.5 * ((c - ref) / 6.0) ** 2)
            )
            if score > best_score:
                best_score = score
                best_c = c
        return best_c if best_score > 6.0 else ref
    else:
        sx1, sx2 = max(0, x1 + int(bw * 0.08)), min(W, x2 - int(bw * 0.08))
        if sx2 <= sx1:
            return y1 if side == "top" else y2
        ref = y1 if side == "top" else y2
        lo, hi = max(1, ref - max_shift), min(H - 2, ref + max_shift)
        if hi <= lo:
            return ref
        best_r, best_score = ref, -1.0
        for r in range(lo, hi + 1):
            d_lab = np.linalg.norm(
                lab[r, sx1:sx2, :].astype(np.float32) - lab[r - 1, sx1:sx2, :].astype(np.float32),
                axis=1,
            )
            score = float(np.median(d_lab) + 0.35 * np.mean(d_lab)) * float(
                np.exp(-0.5 * ((r - ref) / 6.0) ** 2)
            )
            if score > best_score:
                best_score = score
                best_r = r
        return best_r if best_score > 6.0 else ref


def _locate_seam_between(
    gray,
    lab,
    axis: str,
    mid: int,
    span_start: int,
    span_end: int,
    search_rad: int = 16,
) -> Tuple[int, int]:
    """3-level tight seam locator: Level 1 narrow white/dark gap -> Level 2 LAB+gradient peak.
    Returns (end_of_first, start_of_second).
    """
    import numpy as np

    H, W = gray.shape[:2]
    trim = max(2, int((span_end - span_start) * 0.05))
    s1 = max(0, span_start + trim)
    s2 = min(H if axis == "v" else W, span_end - trim)
    if s2 - s1 < 10:
        return mid, mid

    limit = W if axis == "v" else H
    lo = max(2, mid - search_rad)
    hi = min(limit - 3, mid + search_rad)
    if hi <= lo:
        return mid, mid

    # Level 1: Narrow white gap (1..6 px) or narrow uniform black gap (1..4 px on non-black neighbors)
    white_lines: List[int] = []
    dark_lines: List[int] = []
    for p in range(lo, hi + 1):
        line = gray[s1:s2, p] if axis == "v" else gray[p, s1:s2]
        w_cov = float(np.mean(line > 235))
        d_cov = float(np.mean(line < 16))
        if w_cov >= 0.85 and float(line.std()) < 22.0:
            white_lines.append(p)
        elif d_cov >= 0.90 and float(line.std()) < 10.0:
            dark_lines.append(p)

    def _pick_nearest_run(indices: List[int], max_width: int) -> Optional[Tuple[int, int]]:
        if not indices:
            return None
        runs: List[Tuple[int, int]] = []
        rs = re_ = indices[0]
        for v in indices[1:]:
            if v == re_ + 1:
                re_ = v
            else:
                runs.append((rs, re_))
                rs = re_ = v
        runs.append((rs, re_))
        valid = [r for r in runs if (r[1] - r[0] + 1) <= max_width]
        if not valid:
            return None
        valid.sort(key=lambda r: abs((r[0] + r[1]) * 0.5 - mid))
        return valid[0]

    w_run = _pick_nearest_run(white_lines, max_width=28)
    if w_run is not None:
        return int(w_run[0]), int(w_run[1] + 1)

    d_run = _pick_nearest_run(dark_lines, max_width=6)
    if d_run is not None:
        # Ensure at least one side outside the dark seam is not pure black
        p_before = max(0, d_run[0] - 4)
        p_after = min(limit - 1, d_run[1] + 4)
        lb = gray[s1:s2, p_before] if axis == "v" else gray[p_before, s1:s2]
        la = gray[s1:s2, p_after] if axis == "v" else gray[p_after, s1:s2]
        if float(lb.mean()) > 12.0 or float(la.mean()) > 12.0:
            return int(d_run[0]), int(d_run[1] + 1)

    # Level 2: Pure 0 px zero-gap -> full-length LAB color jump + normal gradient peak
    best_p = mid
    best_score = -1.0
    for p in range(lo, hi + 1):
        if axis == "v":
            left_band = lab[s1:s2, max(0, p - 2) : p, :].astype(np.float32).mean(axis=1)
            right_band = lab[s1:s2, p : min(W, p + 2), :].astype(np.float32).mean(axis=1)
            g_jump = np.abs(
                gray[s1:s2, p].astype(np.float32) - gray[s1:s2, p - 1].astype(np.float32)
            )
        else:
            left_band = lab[max(0, p - 2) : p, s1:s2, :].astype(np.float32).mean(axis=0)
            right_band = lab[p : min(H, p + 2), s1:s2, :].astype(np.float32).mean(axis=0)
            g_jump = np.abs(
                gray[p, s1:s2].astype(np.float32) - gray[p - 1, s1:s2].astype(np.float32)
            )
        d_lab = np.linalg.norm(right_band - left_band, axis=1)
        # Full-length consistency: combine median + p75 + mean with Gaussian prior around mid
        raw_sig = (
            0.55 * float(np.median(d_lab))
            + 0.30 * float(np.mean(d_lab))
            + 0.15 * float(np.percentile(g_jump, 75))
        )
        prior = float(np.exp(-0.5 * ((p - mid) / 10.0) ** 2))
        score = raw_sig * prior
        if score > best_score:
            best_score = score
            best_p = p

    return int(best_p), int(best_p)


def _tighten_white_roi(gray, x1: int, y1: int, x2: int, y2: int, white_thr: int = 238) -> Optional[List[int]]:
    import numpy as np

    sub = gray[y1:y2, x1:x2]
    if sub.size == 0:
        return None
    non_w = sub <= white_thr
    row_has = np.mean(non_w, axis=1) > 0.015
    col_has = np.mean(non_w, axis=0) > 0.015
    ys = np.where(row_has)[0]
    xs = np.where(col_has)[0]
    if len(ys) == 0 or len(xs) == 0:
        return None
    return [int(x1 + xs[0]), int(y1 + ys[0]), int(x1 + xs[-1] + 1), int(y1 + ys[-1] + 1)]


def _find_white_gutter_runs(is_white_1d, min_gap: int = 2) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    n = len(is_white_1d)
    i = 0
    while i < n:
        if is_white_1d[i]:
            j = i
            while j < n and is_white_1d[j]:
                j += 1
            if (j - i) >= min_gap and i > 0 and j < n:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _discover_cv_white_gutter_blocks(gray, min_side: int = 28) -> List[List[int]]:
    """Deterministic recursive white-gutter XY-cut to locate exact 0px-error solid sub-images."""
    import cv2
    import numpy as np

    H, W = gray.shape[:2]
    root = _tighten_white_roi(gray, 0, 0, W, H)
    if root is None:
        return []

    leaves: List[List[int]] = []
    stack: List[Tuple[List[int], int]] = [(root, 0)]

    while stack:
        box, depth = stack.pop()
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if bw < min_side or bh < min_side:
            continue
        if depth >= 14:
            leaves.append(box)
            continue

        sub = gray[y1:y2, x1:x2]
        # Guard: never slice across continuous thin side borders of a framed plot (e.g. 1px FlowJo frame)
        has_lr_frame = (
            bw >= 48
            and float(np.mean(np.min(sub[:, :3], axis=1) < 224)) >= 0.82
            and float(np.mean(np.min(sub[:, -3:], axis=1) < 224)) >= 0.82
        )
        has_tb_frame = (
            bh >= 48
            and float(np.mean(np.min(sub[:3, :], axis=0) < 224)) >= 0.82
            and float(np.mean(np.min(sub[-3:, :], axis=0) < 224)) >= 0.82
        )
        # Require >= 97.5% white pixels across full span to count as a clean gutter
        row_white = np.mean(sub > 238, axis=1) >= 0.975
        col_white = np.mean(sub > 238, axis=0) >= 0.975

        h_runs = [] if has_lr_frame else _find_white_gutter_runs(row_white, min_gap=2)
        v_runs = [] if has_tb_frame else _find_white_gutter_runs(col_white, min_gap=2)

        best_split = None
        best_score = -1.0
        min_strip = 6
        for rs, re_ in h_runs:
            top_h, bot_h = rs, bh - re_
            if max(top_h, bot_h) >= min_side and min(top_h, bot_h) >= min_strip:
                sc = float(re_ - rs) + (1000.0 if min(top_h, bot_h) >= min_side else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_split = ("h", rs, re_)
        for cs, ce in v_runs:
            left_w, right_w = cs, bw - ce
            if max(left_w, right_w) >= min_side and min(left_w, right_w) >= min_strip:
                sc = float(ce - cs) + (1000.0 if min(left_w, right_w) >= min_side else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_split = ("v", cs, ce)

        if best_split is None:
            leaves.append(box)
            continue

        axis, s0, s1 = best_split
        if axis == "h":
            c1 = _tighten_white_roi(gray, x1, y1, x2, y1 + s0)
            c2 = _tighten_white_roi(gray, x1, y1 + s1, x2, y2)
        else:
            c1 = _tighten_white_roi(gray, x1, y1, x1 + s0, y2)
            c2 = _tighten_white_roi(gray, x1 + s1, y1, x2, y2)
        if c1 is not None:
            stack.append((c1, depth + 1))
        if c2 is not None:
            stack.append((c2, depth + 1))

    # Keep only genuine image-like blocks (exclude isolated text lines & sparse labels)
    valid: List[List[int]] = []
    for x1, y1, x2, y2 in leaves:
        bw, bh = x2 - x1, y2 - y1
        if bw < min_side or bh < min_side or bw * bh < 1800:
            continue
        sub = gray[y1:y2, x1:x2]
        non_white = (sub < 238).astype(np.uint8)
        nw_ratio = float(non_white.mean())
        if nw_ratio < 0.14:
            continue
        # Connected component check: text lines fragment into tiny strokes; real images/WB have coherent mass
        num_l, _, stats, _ = cv2.connectedComponentsWithStats(non_white, connectivity=8)
        max_cc_area = int(stats[1:, cv2.CC_STAT_AREA].max()) if num_l > 1 else 0
        if (max_cc_area / float(bw * bh)) < 0.08 and nw_ratio < 0.35:
            continue
        valid.append([int(x1), int(y1), int(x2), int(y2)])
    return valid


def _strip_outer_text_bands(gray, box: List[int]) -> List[int]:
    """Strip isolated external caption/label text bands separated by a clean white gutter."""
    import numpy as np

    x1, y1, x2, y2 = [int(v) for v in box]
    for _ in range(3):
        changed = False
        bw, bh = x2 - x1, y2 - y1
        if bw < 40 or bh < 40:
            break
        sub = gray[y1:y2, x1:x2]

        # Top & Bottom outer text bands (within outer 24% thickness, separated by >=2px white gutter)
        row_white = np.mean(sub > 238, axis=1) >= 0.97
        h_runs = _find_white_gutter_runs(row_white, min_gap=2)
        if h_runs:
            # Top band
            rs0, re0 = h_runs[0]
            if re0 <= int(bh * 0.26) and (bh - re0) >= int(bh * 0.62):
                band = sub[:rs0, :]
                body = sub[re0:, :]
                if band.size > 0 and float(np.mean(band > 238)) > 0.62 and float(np.mean(body < 238)) > 0.20:
                    y1 = y1 + re0
                    changed = True
            # Bottom band
            if not changed:
                rs1, re1 = h_runs[-1]
                if (bh - rs1) <= int(bh * 0.26) and rs1 >= int(bh * 0.62):
                    band = sub[re1:, :]
                    body = sub[:rs1, :]
                    if band.size > 0 and float(np.mean(band > 238)) > 0.62 and float(np.mean(body < 238)) > 0.20:
                        y2 = y1 + rs1
                        changed = True

        # Left & Right outer text bands
        if not changed:
            col_white = np.mean(sub > 238, axis=0) >= 0.97
            v_runs = _find_white_gutter_runs(col_white, min_gap=2)
            if v_runs:
                cs0, ce0 = v_runs[0]
                if ce0 <= int(bw * 0.26) and (bw - ce0) >= int(bw * 0.62):
                    band = sub[:, :cs0]
                    body = sub[:, ce0:]
                    if band.size > 0 and float(np.mean(band > 238)) > 0.62 and float(np.mean(body < 238)) > 0.20:
                        x1 = x1 + ce0
                        changed = True
                if not changed:
                    cs1, ce1 = v_runs[-1]
                    if (bw - cs1) <= int(bw * 0.26) and cs1 >= int(bw * 0.62):
                        band = sub[:, ce1:]
                        body = sub[:, :cs1]
                        if band.size > 0 and float(np.mean(band > 238)) > 0.62 and float(np.mean(body < 238)) > 0.20:
                            x2 = x1 + cs1
                            changed = True

        if not changed:
            break
        tight = _tighten_white_roi(gray, x1, y1, x2, y2, white_thr=238)
        if tight is not None and (tight[2] - tight[0]) >= 24 and (tight[3] - tight[1]) >= 24:
            x1, y1, x2, y2 = tight

    return [x1, y1, x2, y2]


def _anchor_boxes_to_cv_blocks(
    gray,
    boxes: List[List[int]],
    black_locked: List[bool],
    white_protected: List[bool],
    cv_blocks: List[List[int]],
) -> List[bool]:
    """One-to-one snap VLM rough boxes onto exact CV white-gutter blocks (tolerates +-80px drift)."""
    import math

    n = len(boxes)
    anchored = [False] * n
    if not cv_blocks or n == 0:
        return anchored

    # Exclude mega CV blocks that contain >=2 distinct VLM boxes (tight zero-gap grids)
    multi_unit_cv: set[int] = set()
    for ci, cb in enumerate(cv_blocks):
        cx1, cy1, cx2, cy2 = cb
        inside_cnt = 0
        for i in range(n):
            vx1, vy1, vx2, vy2 = boxes[i]
            va = float(max(1, (vx2 - vx1) * (vy2 - vy1)))
            ix1, iy1 = max(vx1, cx1), max(vy1, cy1)
            ix2, iy2 = min(vx2, cx2), min(vy2, cy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if (inter / va) >= 0.55:
                inside_cnt += 1
        if inside_cnt >= 2:
            multi_unit_cv.add(ci)

    # Score candidate (vlm_idx, cv_idx) pairs with size/aspect compatibility guard
    cands: List[Tuple[float, int, int]] = []
    for i in range(n):
        if black_locked[i] or white_protected[i]:
            continue
        vx1, vy1, vx2, vy2 = boxes[i]
        vw, vh = max(1, vx2 - vx1), max(1, vy2 - vy1)
        va = float(vw * vh)
        vcx, vcy = (vx1 + vx2) * 0.5, (vy1 + vy2) * 0.5
        v_ar = vw / float(vh)

        for ci, cb in enumerate(cv_blocks):
            if ci in multi_unit_cv:
                continue
            cx1, cy1, cx2, cy2 = cb
            cw, ch = max(1, cx2 - cx1), max(1, cy2 - cy1)
            ca = float(cw * ch)
            c_ar = cw / float(ch)

            area_ratio = min(va, ca) / max(va, ca)
            ar_ratio = max(v_ar / c_ar, c_ar / v_ar)
            if area_ratio < 0.35 or ar_ratio > 2.15:
                continue

            ov_iou = _iou(boxes[i], cb)
            ccx, ccy = (cx1 + cx2) * 0.5, (cy1 + cy2) * 0.5
            diag = math.hypot(max(vw, cw), max(vh, ch))
            dist_norm = math.hypot(vcx - ccx, vcy - ccy) / max(1.0, diag)
            if ov_iou < 0.22 and dist_norm > 0.52:
                continue

            score = 0.65 * ov_iou + 0.35 * max(0.0, 1.0 - dist_norm)
            cands.append((score, i, ci))

    cands.sort(key=lambda x: x[0], reverse=True)
    used_v: set[int] = set()
    used_c: set[int] = set()
    for sc, i, ci in cands:
        if i in used_v or ci in used_c:
            continue
        used_v.add(i)
        used_c.add(ci)
        boxes[i] = list(cv_blocks[ci])
        anchored[i] = True

    return anchored


def _snap_figure_boxes(
    bgr,
    raw_items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Apply CV white-gutter block anchoring + full 3-level zero-gap snapping on all boxes."""
    import cv2
    import numpy as np

    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    n = len(raw_items)
    if n == 0:
        return []

    boxes = [list(item["raw_bbox"]) for item in raw_items]
    zero_gap_sets: List[set[str]] = [set() for _ in range(n)]
    white_protected = [False] * n
    black_locked = [False] * n

    # Step 0a: Global CV rectangular frame discovery & 1-to-1 anchoring (handles black & light-gray FlowJo borders)
    cv_framed_blocks = _discover_cv_framed_boxes(gray, min_side=60)
    cv_frame_anchored = _anchor_boxes_to_framed_blocks(boxes, cv_framed_blocks)
    for i in range(n):
        if cv_frame_anchored[i]:
            black_locked[i] = True

    # Pre-check local black/gray frames & white sparse subplots before CV white-gutter anchoring
    white_sparse_mods = {"in_vivo", "brightfield", "other"}
    for i in range(n):
        if black_locked[i]:
            continue
        b = boxes[i]
        mod_i = str(raw_items[i].get("modality") or "other").lower()
        locked, snapped_b = _detect_black_frame_edges(gray, b)
        if locked:
            black_locked[i] = True
            boxes[i] = snapped_b
            continue
        crop_g = gray[b[1] : b[3], b[0] : b[2]]
        if mod_i in white_sparse_mods and crop_g.size > 0 and float(np.mean(crop_g > 240)) > 0.60:
            white_protected[i] = True

    # Step 0b: Deterministic CV white-gutter block discovery & 1-to-1 anchoring
    cv_blocks = _discover_cv_white_gutter_blocks(gray, min_side=28)
    cv_anchored = _anchor_boxes_to_cv_blocks(gray, boxes, black_locked, white_protected, cv_blocks)

    # Identify tight neighbor pairs (gap < 22 px, orthogonal overlap >= 0.50)
    h_pairs: List[Tuple[int, int]] = []  # i left of j
    v_pairs: List[Tuple[int, int]] = []  # i above j

    for i in range(n):
        ax1, ay1, ax2, ay2 = boxes[i]
        for j in range(i + 1, n):
            bx1, by1, bx2, by2 = boxes[j]
            if _overlap_1d(ay1, ay2, by1, by2) >= 0.50:
                gap_ij = bx1 - ax2
                gap_ji = ax1 - bx2
                if -18 <= gap_ij < 22:
                    h_pairs.append((i, j))
                    zero_gap_sets[i].add("right")
                    zero_gap_sets[j].add("left")
                elif -18 <= gap_ji < 22:
                    h_pairs.append((j, i))
                    zero_gap_sets[j].add("right")
                    zero_gap_sets[i].add("left")
            if _overlap_1d(ax1, ax2, bx1, bx2) >= 0.50:
                gap_ij = by1 - ay2
                gap_ji = ay1 - by2
                if -18 <= gap_ij < 22:
                    v_pairs.append((i, j))
                    zero_gap_sets[i].add("bottom")
                    zero_gap_sets[j].add("top")
                elif -18 <= gap_ji < 22:
                    v_pairs.append((j, i))
                    zero_gap_sets[j].add("bottom")
                    zero_gap_sets[i].add("top")

    # Step A: Free outer edge snapping for boxes not already locked by black_frame / white_protected / cv_anchored
    for i in range(n):
        if black_locked[i] or white_protected[i] or cv_anchored[i]:
            continue
        for side_idx, side_name in enumerate(("left", "top", "right", "bottom")):
            if side_name in zero_gap_sets[i]:
                continue
            boxes[i][side_idx] = _snap_free_edge_general(gray, lab, boxes[i], side_name)

    # Step B: Internal tight seams (Level 1 + Level 2) — skip pairs where both are already cv_anchored or black_locked
    v_seams: List[Tuple[int, int, int, int]] = []  # (i, j, end_i, start_j)
    for i, j in h_pairs:
        if (black_locked[i] and black_locked[j]) or (cv_anchored[i] and cv_anchored[j]):
            continue
        mid = int(round((boxes[i][2] + boxes[j][0]) * 0.5))
        s1 = max(boxes[i][1], boxes[j][1])
        s2 = min(boxes[i][3], boxes[j][3])
        ei, sj = _locate_seam_between(gray, lab, "v", mid, s1, s2, search_rad=16)
        v_seams.append((i, j, ei, sj))

    h_seams: List[Tuple[int, int, int, int]] = []
    for i, j in v_pairs:
        if (black_locked[i] and black_locked[j]) or (cv_anchored[i] and cv_anchored[j]):
            continue
        mid = int(round((boxes[i][3] + boxes[j][1]) * 0.5))
        s1 = max(boxes[i][0], boxes[j][0])
        s2 = min(boxes[i][2], boxes[j][2])
        ei, sj = _locate_seam_between(gray, lab, "h", mid, s1, s2, search_rad=16)
        h_seams.append((i, j, ei, sj))

    # Step B Level 3: Collinear median propagation across shared grid seams
    def _propagate_median(seams: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        if len(seams) < 2:
            return seams
        mids = [(s[2] + s[3]) * 0.5 for s in seams]
        out = list(seams)
        visited = [False] * len(seams)
        for idx in range(len(seams)):
            if visited[idx]:
                continue
            cluster = [idx]
            visited[idx] = True
            for k in range(idx + 1, len(seams)):
                if not visited[k] and abs(mids[k] - mids[idx]) <= 12.0:
                    cluster.append(k)
                    visited[k] = True
            if len(cluster) >= 2:
                med_e = int(round(float(np.median([seams[c][2] for c in cluster]))))
                med_s = int(round(float(np.median([seams[c][3] for c in cluster]))))
                for c in cluster:
                    if abs(seams[c][2] - med_e) <= 10:
                        out[c] = (seams[c][0], seams[c][1], med_e, med_s)
        return out

    for i, j, ei, sj in _propagate_median(v_seams):
        if ei > boxes[i][0] + 8:
            boxes[i][2] = ei
        if sj < boxes[j][2] - 8:
            boxes[j][0] = sj

    for i, j, ei, sj in _propagate_median(h_seams):
        if ei > boxes[i][1] + 8:
            boxes[i][3] = ei
        if sj < boxes[j][3] - 8:
            boxes[j][1] = sj

    # Step C: Align white_protected outer edges to same-row / same-col peers
    for i in range(n):
        if not white_protected[i]:
            continue
        ax1, ay1, ax2, ay2 = boxes[i]
        same_row = [
            boxes[j]
            for j in range(n)
            if j != i and _overlap_1d(ay1, ay2, boxes[j][1], boxes[j][3]) >= 0.60
        ]
        if same_row:
            med_top = int(round(float(np.median([b[1] for b in same_row]))))
            med_bot = int(round(float(np.median([b[3] for b in same_row]))))
            if "top" not in zero_gap_sets[i] and abs(med_top - ay1) <= 20:
                boxes[i][1] = med_top
            if "bottom" not in zero_gap_sets[i] and abs(med_bot - ay2) <= 20:
                boxes[i][3] = med_bot
        same_col = [
            boxes[j]
            for j in range(n)
            if j != i and _overlap_1d(ax1, ax2, boxes[j][0], boxes[j][2]) >= 0.60
        ]
        if same_col:
            med_l = int(round(float(np.median([b[0] for b in same_col]))))
            med_r = int(round(float(np.median([b[2] for b in same_col]))))
            if "left" not in zero_gap_sets[i] and abs(med_l - ax1) <= 20:
                boxes[i][0] = med_l
            if "right" not in zero_gap_sets[i] and abs(med_r - ax2) <= 20:
                boxes[i][2] = med_r

    out: List[Dict[str, Any]] = []
    for i, item in enumerate(raw_items):
        x1 = max(0, min(W - 1, int(boxes[i][0])))
        y1 = max(0, min(H - 1, int(boxes[i][1])))
        x2 = max(x1 + 1, min(W, int(boxes[i][2])))
        y2 = max(y1 + 1, min(H, int(boxes[i][3])))
        if not black_locked[i] and not white_protected[i]:
            x1, y1, x2, y2 = _strip_outer_text_bands(gray, [x1, y1, x2, y2])
        out.append(
            {
                **item,
                "bbox": [x1, y1, x2, y2],
                "snap_info": {
                    "white_protected": bool(white_protected[i]),
                    "black_frame_locked": bool(black_locked[i]),
                    "cv_frame_anchored": bool(cv_frame_anchored[i]),
                    "cv_gutter_anchored": bool(cv_anchored[i]),
                    "zero_gap_edges": sorted(zero_gap_sets[i]),
                },
            }
        )
    return out


def run_snap_crop(
    panels_path: str,
    boxes_path: str,
    out_dir: str,
    skip_charts: bool = True,
    nms_iou: float = 0.65,
    min_side: int = 15,
) -> Dict[str, Any]:
    if not (0.0 <= nms_iou <= 1.0):
        raise ExitError(f"非法 --nms-iou={nms_iou}（范围应为 [0, 1]）", code=2)
    if min_side < 1:
        raise ExitError(f"非法 --min-side={min_side}（必须 >= 1）", code=2)

    p_path = Path(panels_path).expanduser().resolve()
    b_path = Path(boxes_path).expanduser().resolve()
    panels_doc = load_json_file(p_path, label="panels.json")
    boxes_doc = load_json_file(b_path, label="raw_boxes.json")

    if not isinstance(panels_doc, dict) or not isinstance(panels_doc.get("figures"), list):
        raise ExitError("panels.json 缺少有效的 figures 列表", code=2)
    if not isinstance(boxes_doc, dict) or not isinstance(boxes_doc.get("panels"), list):
        raise ExitError("raw_boxes.json 缺少有效的 panels 列表", code=2)

    coord_space = str(boxes_doc.get("coord_space", "panel_norm_1000")).strip()
    if coord_space not in {"panel_norm_1000", "figure_px"}:
        raise ExitError(
            f"未知 coord_space={coord_space!r}（仅支持 panel_norm_1000 | figure_px）", code=2
        )

    p_base = p_path.parent
    out_root = Path(out_dir).expanduser().resolve()
    crops_dir = safe_join(out_root, "crops")
    crops_dir.mkdir(parents=True, exist_ok=True)
    same_dir = (out_root == p_base.resolve())

    # Index panels by panel_id and figures by fig_id
    fig_map: Dict[str, Dict[str, Any]] = {}
    panel_map: Dict[str, Dict[str, Any]] = {}
    fig_order: List[str] = []

    for fig in panels_doc["figures"]:
        fig_id = validate_safe_id(fig.get("fig_id"), "fig_id")
        img_rel, img_abs = validate_rel_path(fig.get("image_rel"), p_base, field_name="image_rel")
        web_rel_raw = fig.get("web_rel")
        web_rel = None
        if web_rel_raw:
            web_rel, _ = validate_rel_path(web_rel_raw, p_base, field_name="web_rel")
        fig_order.append(fig_id)
        fig_map[fig_id] = {
            "meta": fig,
            "image_rel": img_rel,
            "image_abs": img_abs,
            "web_rel": web_rel,
            "first_panel_id": None,
        }
        for pn in fig.get("panels", []):
            pid = validate_safe_id(pn.get("panel_id"), "panel_id")
            if fig_map[fig_id]["first_panel_id"] is None:
                fig_map[fig_id]["first_panel_id"] = pid
            panel_map[pid] = {"panel": pn, "fig_id": fig_id}

    stats = {
        "input_boxes": 0,
        "kept_units": 0,
        "skipped_small": 0,
        "skipped_chart": 0,
        "skipped_blank": 0,
        "skipped_nms": 0,
    }

    # Group incoming boxes by fig_id
    raw_by_fig: Dict[str, List[Dict[str, Any]]] = {fid: [] for fid in fig_order}

    for p_entry in boxes_doc["panels"]:
        if not isinstance(p_entry, dict) or not isinstance(p_entry.get("boxes"), list):
            raise ExitError("raw_boxes.json 中 panel 条目缺少 boxes 列表", code=2)

        raw_pid = p_entry.get("panel_id")
        raw_fid = p_entry.get("fig_id")

        if raw_pid is not None:
            pid = validate_safe_id(raw_pid, "panel_id")
        else:
            pid = None
        if raw_fid is not None:
            fid = validate_safe_id(raw_fid, "fig_id")
        else:
            fid = None

        if pid is not None and pid in panel_map:
            fid = panel_map[pid]["fig_id"]
            p_bbox = panel_map[pid]["panel"]["bbox"]
        elif coord_space == "figure_px" and fid is not None and fid in fig_map:
            pid = fig_map[fid]["first_panel_id"] or f"{fid}_P01"
            p_bbox = [0, 0, int(fig_map[fid]["meta"]["width"]), int(fig_map[fid]["meta"]["height"])]
        else:
            raise ExitError(
                f"raw_boxes.json 中的 panel_id={raw_pid!r} / fig_id={raw_fid!r} 未在 panels.json 中找到",
                code=2,
            )

        fig_w = int(fig_map[fid]["meta"]["width"])
        fig_h = int(fig_map[fid]["meta"]["height"])
        px1, py1, px2, py2 = [int(v) for v in p_bbox]
        pw, ph = max(1, px2 - px1), max(1, py2 - py1)

        for b_item in p_entry["boxes"]:
            if not isinstance(b_item, dict):
                raise ExitError("raw_boxes.json 中 box 条目必须为对象", code=2)
            stats["input_boxes"] += 1
            mod = str(b_item.get("modality") or "other").strip().lower()
            if mod == "fluorescence_microscopy":
                mod = "fluorescence"
            if mod not in ALLOWED_MODALITIES:
                mod = "other"

            if skip_charts and mod in CHART_MODALITIES:
                stats["skipped_chart"] += 1
                continue

            if coord_space == "panel_norm_1000":
                b2d = b_item.get("box_2d")
                if not isinstance(b2d, list) or len(b2d) != 4:
                    raise ExitError("panel_norm_1000 模式下 box 缺少 4 元组 box_2d", code=2)
                ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) for v in b2d]
                x1 = int(round(px1 + xmin * pw / 1000.0))
                y1 = int(round(py1 + ymin * ph / 1000.0))
                x2 = int(round(px1 + xmax * pw / 1000.0))
                y2 = int(round(py1 + ymax * ph / 1000.0))
            else:
                bb = b_item.get("bbox")
                if not isinstance(bb, list) or len(bb) != 4:
                    raise ExitError("figure_px 模式下 box 缺少 4 元组 bbox", code=2)
                x1, y1, x2, y2 = [int(round(float(v))) for v in bb]

            x1 = max(0, min(fig_w - 1, x1))
            y1 = max(0, min(fig_h - 1, y1))
            x2 = max(0, min(fig_w, x2))
            y2 = max(0, min(fig_h, y2))

            if (x2 - x1) < min_side or (y2 - y1) < min_side:
                stats["skipped_small"] += 1
                continue

            raw_by_fig[fid].append(
                {
                    "fig_id": fid,
                    "panel_id": pid,
                    "modality": mod,
                    "raw_bbox": [x1, y1, x2, y2],
                }
            )

    out_figures: List[Dict[str, Any]] = []
    for fid in fig_order:
        finfo = fig_map[fid]
        meta = finfo["meta"]
        bgr = read_image_bgr(finfo["image_abs"])
        H, W = bgr.shape[:2]

        if same_dir:
            fig_img_rel = finfo["image_rel"]
            fig_web_rel = finfo["web_rel"] or f"figures_web/{fid}_web.jpg"
            web_abs = safe_join(out_root, fig_web_rel)
            if not web_abs.is_file():
                write_image_bgr(web_abs, make_web_preview(bgr, 1600), quality=88)
        else:
            fig_img_rel = f"figures/{fid}.png"
            fig_web_rel = f"figures_web/{fid}_web.jpg"
            dst_fig = safe_join(out_root, fig_img_rel)
            dst_fig.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(finfo["image_abs"], dst_fig)
            write_image_bgr(safe_join(out_root, fig_web_rel), make_web_preview(bgr, 1600), quality=88)

        # Pre-snap nested/cross-panel fragment deduplication so truncated duplicates
        # do not corrupt multi-unit CV anchoring or tight neighbor seam pairing
        deduped_raw, pre_skipped = _dedup_nested_boxes(
            raw_by_fig[fid], box_key="raw_bbox", nms_iou=nms_iou, iom_thr=0.80
        )
        stats["skipped_nms"] += pre_skipped

        snapped = _snap_figure_boxes(bgr, deduped_raw)

        # Filter blank & too small after snapping
        valid_after_snap: List[Dict[str, Any]] = []
        for item in snapped:
            x1, y1, x2, y2 = item["bbox"]
            if (x2 - x1) < min_side or (y2 - y1) < min_side:
                stats["skipped_small"] += 1
                continue
            crop = bgr[y1:y2, x1:x2]
            if _is_blank_crop(crop):
                stats["skipped_blank"] += 1
                continue
            valid_after_snap.append(item)

        # Post-snap IoU + IoM nested deduplication with Subdivision guard
        kept, post_skipped = _dedup_nested_boxes(
            valid_after_snap, box_key="bbox", nms_iou=nms_iou, iom_thr=0.80
        )
        stats["skipped_nms"] += post_skipped

        # Sort reading order
        if kept:
            med_h = sorted([max(1, k["bbox"][3] - k["bbox"][1]) for k in kept])[len(kept) // 2]
            band = max(25, int(med_h * 0.45))
            kept.sort(key=lambda k: (k["bbox"][1] // band, k["bbox"][0]))

        units_entries: List[Dict[str, Any]] = []
        for idx, item in enumerate(kept, start=1):
            short_id = f"u{idx:02d}"
            uid = f"{fid}_{short_id}"
            validate_safe_id(uid, "uid")
            x1, y1, x2, y2 = item["bbox"]
            crop_rel = f"crops/{uid}.png"
            write_image_bgr(safe_join(out_root, crop_rel), bgr[y1:y2, x1:x2])
            units_entries.append(
                {
                    "uid": uid,
                    "short_id": short_id,
                    "fig_id": fid,
                    "panel_id": item["panel_id"],
                    "modality": item["modality"],
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "raw_bbox": [int(v) for v in item["raw_bbox"]],
                    "width": int(x2 - x1),
                    "height": int(y2 - y1),
                    "crop_rel": crop_rel,
                    "snap_info": item["snap_info"],
                }
            )
            stats["kept_units"] += 1

        out_figures.append(
            {
                "fig_id": fid,
                "title": str(meta.get("title") or fid),
                "source_file": str(meta.get("source_file") or ""),
                "width": int(W),
                "height": int(H),
                "image_rel": fig_img_rel,
                "web_rel": fig_web_rel,
                "unit_count": len(units_entries),
                "units": units_entries,
            }
        )

    units_doc = {
        "schema_version": "1.0",
        "stats": stats,
        "figures": out_figures,
    }
    atomic_write_json(safe_join(out_root, "units.json"), units_doc)
    return units_doc
