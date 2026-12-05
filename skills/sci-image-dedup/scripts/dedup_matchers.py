"""Pure-function inter-image matchers: SIFT (+mirror), 384x384 Affine2D, offline 8-pose CLAHE-Grad NCC."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


MAX_SIFT_SIDE = 2048


def _resize_limit(img_bgr, max_side: int = MAX_SIFT_SIDE):
    import cv2

    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img_bgr, 1.0
    scale = float(max_side) / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA), scale


def build_feature_mask(img_bgr, modality: str, mask_corners: bool = True):
    """Build uint8 mask (255=keep, 0=ignore) suppressing corner text labels & flow axes/gates."""
    import cv2
    import numpy as np

    h, w = img_bgr.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    if not mask_corners or h < 32 or w < 32:
        return mask

    mod = (modality or "other").lower()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if mod == "flow_cytometry":
        # Mask outer axes, tick labels & frame borders (12% perimeter)
        mx = max(6, int(round(w * 0.12)))
        my = max(6, int(round(h * 0.12)))
        mask[:my, :] = 0
        mask[h - my :, :] = 0
        mask[:, :mx] = 0
        mask[:, w - mx :] = 0
        # Mask crisp horizontal/vertical gate lines spanning > 35% of interior
        dark = (gray < 140).astype(np.uint8)
        row_cov = dark.mean(axis=1)
        col_cov = dark.mean(axis=0)
        for r in np.where(row_cov > 0.35)[0]:
            mask[max(0, r - 3) : min(h, r + 4), :] = 0
        for c in np.where(col_cov > 0.35)[0]:
            mask[:, max(0, c - 3) : min(w, c + 4)] = 0
        # Mask quadrant percentage text blocks near the four interior corners
        ch, cw = max(8, int(round(h * 0.22))), max(8, int(round(w * 0.28)))
        for ry1, ry2 in ((my, min(h, my + ch)), (max(0, h - my - ch), h - my)):
            for rx1, rx2 in ((mx, min(w, mx + cw)), (max(0, w - mx - cw), w - mx)):
                patch = gray[ry1:ry2, rx1:rx2]
                if patch.size > 0 and float(np.mean(patch > 220)) > 0.65:
                    mask[ry1:ry2, rx1:rx2] = 0
        return mask

    # General microscopy / fluorescence / histology / SEM: suppress corner text labels & scale bars
    ch = max(10, int(round(h * 0.18)))
    cw = max(14, int(round(w * 0.28)))
    corners = [
        (0, 0, cw, ch),
        (w - cw, 0, w, ch),
        (0, h - ch, cw, h),
        (w - cw, h - ch, w, h),
    ]
    for x1, y1, x2, y2 in corners:
        patch_bgr = img_bgr[y1:y2, x1:x2]
        patch_g = gray[y1:y2, x1:x2]
        if patch_g.size == 0:
            continue
        # Detect bright overlay text/scale bars (white or saturated colored text on dark/bright bg)
        bright_px = (patch_g > 215).astype(np.uint8)
        high_sat = (
            cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)[:, :, 1] > 180
        ).astype(np.uint8) & (patch_g > 110).astype(np.uint8)
        overlay = (bright_px | high_sat)
        # Also detect dark crisp text on white background corners
        dark_on_white = (
            (float(np.mean(patch_g > 220)) > 0.55)
            and (float(np.mean(patch_g < 100)) > 0.015)
        )
        ov_ratio = float(overlay.mean())
        if (0.008 <= ov_ratio <= 0.65) or dark_on_white:
            # Dilate detected overlay strokes or mask corner strip conservatively
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
            if dark_on_white:
                text_m = (patch_g < 140).astype(np.uint8) * 255
            else:
                text_m = overlay * 255
            dil = cv2.dilate(text_m, k, iterations=1)
            mask[y1:y2, x1:x2][dil > 0] = 0

    # Extra guard: bottom-right and bottom-left thin scale bar strip (bottom 10%)
    sh = max(6, int(round(h * 0.10)))
    sw = max(12, int(round(w * 0.26)))
    for x1, x2 in ((0, sw), (w - sw, w)):
        patch_g = gray[h - sh : h, x1:x2]
        if patch_g.size > 0 and float(np.mean(patch_g > 230)) > 0.04:
            mask[h - sh : h, x1:x2] = 0

    return mask


def extract_sift_features(img_bgr, modality: str, mask_corners: bool = True) -> Dict[str, Any]:
    """Pre-extract lightweight SIFT keypoints/descriptors for normal, mirrored, and 384x384 views."""
    import cv2
    import numpy as np

    work_bgr, work_scale = _resize_limit(img_bgr, MAX_SIFT_SIDE)
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    mask = build_feature_mask(work_bgr, modality, mask_corners=mask_corners)
    sift = cv2.SIFT_create(nfeatures=2500)

    kps, des = sift.detectAndCompute(gray, mask)
    kps_list = list(kps) if kps is not None else []
    pts = np.array([kp.pt for kp in kps_list], dtype=np.float32) if kps_list else np.zeros((0, 2), dtype=np.float32)

    # Mirrored view (horizontal flip)
    gray_f = cv2.flip(gray, 1)
    mask_f = cv2.flip(mask, 1)
    kps_f, des_f = sift.detectAndCompute(gray_f, mask_f)
    kps_f_list = list(kps_f) if kps_f is not None else []
    pts_f = np.array([kp.pt for kp in kps_f_list], dtype=np.float32) if kps_f_list else np.zeros((0, 2), dtype=np.float32)

    # 384x384 square normalized view (for anisotropic stretch + rotation resistance)
    sq_size = 384
    sq_bgr = cv2.resize(work_bgr, (sq_size, sq_size), interpolation=cv2.INTER_AREA)
    sq_gray = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2GRAY)
    sq_mask = cv2.resize(mask, (sq_size, sq_size), interpolation=cv2.INTER_NEAREST)
    sift_sq = cv2.SIFT_create(nfeatures=1800)
    sq_kps, sq_des = sift_sq.detectAndCompute(sq_gray, sq_mask)
    sq_kps_list = list(sq_kps) if sq_kps is not None else []
    sq_pts = np.array([kp.pt for kp in sq_kps_list], dtype=np.float32) if sq_kps_list else np.zeros((0, 2), dtype=np.float32)

    sq_gray_f = cv2.flip(sq_gray, 1)
    sq_mask_f = cv2.flip(sq_mask, 1)
    sq_kps_f, sq_des_f = sift_sq.detectAndCompute(sq_gray_f, sq_mask_f)
    sq_kps_f_list = list(sq_kps_f) if sq_kps_f is not None else []
    sq_pts_f = np.array([kp.pt for kp in sq_kps_f_list], dtype=np.float32) if sq_kps_f_list else np.zeros((0, 2), dtype=np.float32)

    # Compact CLAHE + Sobel gradient descriptor (96x96) for low-texture 8-pose NCC
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    g_eq = clahe.apply(cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA))
    gx = cv2.Sobel(g_eq, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_eq, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    # Trim 6% outer frame to suppress border artifacts
    grad_mag = grad_mag[6:90, 6:90]
    grad_energy = float(grad_mag.std())

    return {
        "orig_h": int(img_bgr.shape[0]),
        "orig_w": int(img_bgr.shape[1]),
        "work_h": int(work_bgr.shape[0]),
        "work_w": int(work_bgr.shape[1]),
        "work_scale": float(work_scale),
        "pts": pts,
        "des": des,
        "pts_f": pts_f,
        "des_f": des_f,
        "sq_pts": sq_pts,
        "sq_des": sq_des,
        "sq_pts_f": sq_pts_f,
        "sq_des_f": sq_des_f,
        "grad96": grad_mag.astype(np.float32),
        "grad_energy": grad_energy,
        "gray_std": float(gray.std()),
        "modality": modality,
    }


def _knn_good_matches(des_a, des_b, ratio: float = 0.75) -> List[Any]:
    import cv2

    if des_a is None or des_b is None or len(des_a) < 4 or len(des_b) < 4:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = list(bf.knnMatch(des_a, des_b, k=2))
    good = []
    for pair in raw:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    return good


def _spatial_spread_ok(pts, w: int, h: int) -> bool:
    import numpy as np

    if len(pts) < 4:
        return False
    span_x = float(np.ptp(pts[:, 0]))
    span_y = float(np.ptp(pts[:, 1]))
    # Reject degenerate point clusters concentrated inside a tiny corner watermark
    return (span_x >= max(16.0, w * 0.08)) or (span_y >= max(16.0, h * 0.08))


def _fit_partial_sift(
    pts_a, des_a, wa: int, ha: int, pts_b, des_b, wb: int, hb: int, min_inliers: int
) -> Optional[Dict[str, Any]]:
    import cv2
    import numpy as np

    good = _knn_good_matches(des_a, des_b, ratio=0.75)
    if len(good) < min_inliers:
        return None
    src = np.float32([pts_a[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([pts_b[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    M, inlier_mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.5, maxIters=3000, confidence=0.99
    )
    if M is None or inlier_mask is None:
        return None
    idx_in = np.where(inlier_mask.ravel() > 0)[0]
    n_in = int(len(idx_in))
    if n_in < min_inliers:
        return None
    in_src = src[idx_in, 0, :]
    in_dst = dst[idx_in, 0, :]
    if not (_spatial_spread_ok(in_src, wa, ha) and _spatial_spread_ok(in_dst, wb, hb)):
        return None

    scale = float(math.hypot(M[0, 0], M[1, 0]))
    if not (0.20 <= scale <= 5.0):
        return None
    angle = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    ratio = float(n_in) / float(max(1, len(good)))
    if ratio < 0.22 and n_in < max(min_inliers * 2, 24):
        return None

    return {
        "inliers": n_in,
        "good": len(good),
        "inlier_ratio": round(ratio, 3),
        "scale": round(scale, 2),
        "angle": round(angle, 1),
        "anisotropy": 1.0,
        "M": M,
        "inlier_pts_a": in_src,
        "inlier_pts_b": in_dst,
    }


def match_sift_pair(feat_a: Dict[str, Any], feat_b: Dict[str, Any], min_inliers: int = 12) -> Optional[Dict[str, Any]]:
    """Path 1: Regular SIFT + explicit horizontal mirror branch with estimateAffinePartial2D."""
    best = None
    res_norm = _fit_partial_sift(
        feat_a["pts"], feat_a["des"], feat_a["work_w"], feat_a["work_h"],
        feat_b["pts"], feat_b["des"], feat_b["work_w"], feat_b["work_h"],
        min_inliers=min_inliers,
    )
    if res_norm is not None:
        res_norm["mirrored"] = False
        best = res_norm

    res_mir = _fit_partial_sift(
        feat_a["pts_f"], feat_a["des_f"], feat_a["work_w"], feat_a["work_h"],
        feat_b["pts"], feat_b["des"], feat_b["work_w"], feat_b["work_h"],
        min_inliers=min_inliers,
    )
    if res_mir is not None:
        res_mir["mirrored"] = True
        if best is None or res_mir["inliers"] > best["inliers"] * 1.15:
            # Map flipped A coords back to original A work coords for evidence drawing
            pts_unflip = res_mir["inlier_pts_a"].copy()
            pts_unflip[:, 0] = (feat_a["work_w"] - 1) - pts_unflip[:, 0]
            res_mir["inlier_pts_a"] = pts_unflip
            best = res_mir

    if best is None:
        return None

    # Convert scale from working-resolution coords back to original crop pixel resolution
    ws_a = float(feat_a.get("work_scale", 1.0))
    ws_b = float(feat_b.get("work_scale", 1.0))
    if ws_a > 0 and ws_b > 0 and abs(ws_a - ws_b) > 1e-6:
        best["scale"] = round(float(best["scale"]) * (ws_a / ws_b), 2)

    best["matcher"] = "sift"
    best["verified_kind"] = "local_geom"
    return best


def match_square_affine2d(
    feat_a: Dict[str, Any], feat_b: Dict[str, Any], min_inliers: int = 12
) -> Optional[Dict[str, Any]]:
    """Path 2: 384x384 square-normalized SIFT + full cv2.estimateAffine2D (defeats anisotropic stretch)."""
    import cv2
    import numpy as np

    sq = 384.0
    best = None
    for mirrored, pts_a, des_a in (
        (False, feat_a["sq_pts"], feat_a["sq_des"]),
        (True, feat_a["sq_pts_f"], feat_a["sq_des_f"]),
    ):
        good = _knn_good_matches(des_a, feat_b["sq_des"], ratio=0.78)
        if len(good) < min_inliers:
            continue
        src = np.float32([pts_a[m.queryIdx] for m in good]).reshape(-1, 1, 2)
        dst = np.float32([feat_b["sq_pts"][m.trainIdx] for m in good]).reshape(-1, 1, 2)
        M_sq, mask = cv2.estimateAffine2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0, maxIters=3000, confidence=0.99
        )
        if M_sq is None or mask is None:
            continue
        idx_in = np.where(mask.ravel() > 0)[0]
        n_in = int(len(idx_in))
        if n_in < min_inliers:
            continue
        in_src = src[idx_in, 0, :]
        in_dst = dst[idx_in, 0, :]
        if not (_spatial_spread_ok(in_src, int(sq), int(sq)) and _spatial_spread_ok(in_dst, int(sq), int(sq))):
            continue

        # Convert linear 2x2 from square coords back to original image pixel coords
        sx_a = sq / float(max(1, feat_a["orig_w"]))
        sy_a = sq / float(max(1, feat_a["orig_h"]))
        sx_b = float(max(1, feat_b["orig_w"])) / sq
        sy_b = float(max(1, feat_b["orig_h"])) / sq
        A_orig = np.array([[sx_b, 0.0], [0.0, sy_b]], dtype=np.float64) @ M_sq[:, :2] @ np.array(
            [[sx_a, 0.0], [0.0, sy_a]], dtype=np.float64
        )
        U, S, Vt = np.linalg.svd(A_orig)
        s1, s2 = float(S[0]), float(S[1])
        if s2 < 0.12 or s1 > 6.5:
            continue
        anisotropy = s1 / max(s2, 1e-6)
        if anisotropy > 5.0:
            continue
        det = float(np.linalg.det(A_orig))
        if det < 0 and not mirrored:
            continue

        # Extract dominant rotation from orthogonal polar factor R = U @ Vt
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        angle = float(math.degrees(math.atan2(R[1, 0], R[0, 0])))
        scale = float(math.sqrt(max(1e-6, s1 * s2)))
        ratio = float(n_in) / float(max(1, len(good)))
        if ratio < 0.25 and n_in < max(min_inliers * 2, 24):
            continue

        # Map square inlier points back to work coords
        pts_a_w = in_src.copy()
        if mirrored:
            pts_a_w[:, 0] = (sq - 1.0) - pts_a_w[:, 0]
        pts_a_w[:, 0] *= feat_a["work_w"] / sq
        pts_a_w[:, 1] *= feat_a["work_h"] / sq

        pts_b_w = in_dst.copy()
        pts_b_w[:, 0] *= feat_b["work_w"] / sq
        pts_b_w[:, 1] *= feat_b["work_h"] / sq

        cand = {
            "matcher": "square_affine2d",
            "verified_kind": "local_geom",
            "mirrored": bool(mirrored),
            "inliers": n_in,
            "good": len(good),
            "inlier_ratio": round(ratio, 3),
            "scale": round(scale, 2),
            "angle": round(angle, 1),
            "anisotropy": round(anisotropy, 2),
            "inlier_pts_a": pts_a_w,
            "inlier_pts_b": pts_b_w,
        }
        if best is None or cand["inliers"] > best["inliers"]:
            best = cand
    return best


def match_clahe_grad_ncc(
    feat_a: Dict[str, Any], feat_b: Dict[str, Any], threshold: float = 0.82
) -> Optional[Dict[str, Any]]:
    """Path 3: Offline 8-pose CLAHE + Sobel gradient magnitude NCC for low-texture WB / dark plots."""
    import numpy as np

    if feat_a["grad_energy"] < 4.0 or feat_b["grad_energy"] < 4.0:
        return None
    if feat_a["gray_std"] < 4.5 or feat_b["gray_std"] < 4.5:
        return None

    ga = feat_a["grad96"]
    gb = feat_b["grad96"]

    gb_n = (gb - float(gb.mean())) / (float(gb.std()) + 1e-6)
    best_ncc = -1.0
    best_k = 0
    best_angle = 0.0
    best_mirrored = False

    for mirrored in (False, True):
        base = np.fliplr(ga) if mirrored else ga
        for k in range(4):
            rot = np.rot90(base, k)
            ra_n = (rot - float(rot.mean())) / (float(rot.std()) + 1e-6)
            ncc = float(np.mean(ra_n * gb_n))
            if ncc > best_ncc:
                best_ncc = ncc
                best_k = k
                best_angle = float((k * 90) % 360)
                if best_angle > 180.0:
                    best_angle -= 360.0
                best_mirrored = mirrored

    if best_ncc < threshold:
        return None

    # Local 2x2 patch-level verification on the aligned gradient maps to reject unrelated WB/gel lanes
    # that merely share a single global horizontal band structure
    base_best = np.fliplr(ga) if best_mirrored else ga
    rot_best = np.rot90(base_best, best_k)
    gh, gw = rot_best.shape[:2]
    mh, mw = gh // 2, gw // 2
    active_quads = 0
    matched_quads = 0
    for qy0, qy1 in ((0, mh), (mh, gh)):
        for qx0, qx1 in ((0, mw), (mw, gw)):
            qa = rot_best[qy0:qy1, qx0:qx1]
            qb = gb[qy0:qy1, qx0:qx1]
            if float(qa.std()) < 2.0 and float(qb.std()) < 2.0:
                continue
            active_quads += 1
            qa_n = (qa - float(qa.mean())) / (float(qa.std()) + 1e-6)
            qb_n = (qb - float(qb.mean())) / (float(qb.std()) + 1e-6)
            if float(np.mean(qa_n * qb_n)) >= 0.72:
                matched_quads += 1
    if active_quads >= 2 and matched_quads < max(2, active_quads - 1):
        return None

    # Build pose-mapped guide points (rendered as orange dashed lines, NOT local SIFT inliers)
    grid_r, grid_c = 3, 4
    pts_a_list: List[List[float]] = []
    pts_b_list: List[List[float]] = []
    wa, ha = float(feat_a["work_w"]), float(feat_a["work_h"])
    wb, hb = float(feat_b["work_w"]), float(feat_b["work_h"])

    for ri in range(grid_r):
        y0 = int(ri * gh / grid_r)
        y1 = int((ri + 1) * gh / grid_r)
        for ci in range(grid_c):
            x0 = int(ci * gw / grid_c)
            x1 = int((ci + 1) * gw / grid_c)
            cell = ga[y0:y1, x0:x1]
            if cell.size == 0 or float(cell.max()) < float(ga.mean()):
                continue
            loc = np.unravel_index(int(np.argmax(cell)), cell.shape)
            gy_i = y0 + int(loc[0])
            gx_i = x0 + int(loc[1])
            u_a = (gx_i + 6.5) / 96.0
            v_a = (gy_i + 6.5) / 96.0
            u_t = (1.0 - u_a) if best_mirrored else u_a
            v_t = v_a
            for _ in range(best_k):
                u_t, v_t = v_t, 1.0 - u_t
            pts_a_list.append([u_a * wa, v_a * ha])
            pts_b_list.append([u_t * wb, v_t * hb])

    pts_a_arr = np.array(pts_a_list, dtype=np.float32) if pts_a_list else None
    pts_b_arr = np.array(pts_b_list, dtype=np.float32) if pts_b_list else None

    return {
        "matcher": "clahe_grad_ncc",
        "verified_kind": "global_ncc",
        "mirrored": bool(best_mirrored),
        "inliers": 0,
        "good": 0,
        "inlier_ratio": round(best_ncc, 3),
        "scale": 1.0,
        "angle": round(best_angle, 1),
        "anisotropy": 1.0,
        "ncc": round(best_ncc, 3),
        "inlier_pts_a": pts_a_arr,
        "inlier_pts_b": pts_b_arr,
    }


def classify_inter_relation(match: Dict[str, Any], dino_sim: float) -> Tuple[str, float]:
    """Return (relation_label, unified_score_pct) following spec §1.3 & §3.7."""
    matcher = match["matcher"]
    mirrored = bool(match.get("mirrored", False))
    angle = abs(float(match.get("angle", 0.0)))
    scale = float(match.get("scale", 1.0))
    aniso = float(match.get("anisotropy", 1.0))
    inliers = int(match.get("inliers", 0))
    ratio = float(match.get("inlier_ratio", 0.0))

    if matcher == "clahe_grad_ncc":
        ncc = float(match.get("ncc", ratio))
        relation = "low_texture_match"
        if mirrored:
            relation = "mirrored"
        elif angle >= 15.0:
            relation = "rotated"
        score = round(min(99.8, max(dino_sim * 100.0, ncc * 100.0)), 1)
        return relation, score

    if matcher == "square_affine2d" and aniso >= 1.45:
        relation = "anisotropic_stretch"
    elif mirrored:
        relation = "mirrored"
    elif angle >= 15.0:
        relation = "rotated"
    elif scale >= 1.28 or scale <= 0.78:
        relation = "magnification"
    elif dino_sim < 0.72 and inliers >= 18:
        relation = "cross_channel"
    elif inliers >= 80 and ratio >= 0.75 and 0.90 <= scale <= 1.10:
        relation = "near_dup"
    else:
        relation = "overlap"

    if inliers >= 1000 and ratio >= 0.92:
        geom = 99.5
    elif inliers >= 200 and ratio >= 0.80:
        geom = 94.0 + min(5.2, math.log10(inliers) * 1.6)
    elif inliers >= 50:
        geom = 87.0 + min(8.0, ratio * 7.5)
    elif inliers >= 18:
        geom = 82.0 + min(10.0, ratio * 9.5)
    else:
        geom = 74.0 + min(10.0, ratio * 9.5)

    if relation == "anisotropic_stretch":
        score = max(dino_sim * 100.0, min(96.8, geom))
    elif relation == "magnification":
        score = max(dino_sim * 100.0, min(94.8, geom * 0.96))
    else:
        score = max(dino_sim * 100.0, min(99.5, geom))
    return relation, round(min(99.8, score), 1)
