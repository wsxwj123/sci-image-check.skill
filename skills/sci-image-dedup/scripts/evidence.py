"""Evidence image rendering for inter-image pairs and 1:1 unobstructed Copy-Move inspection."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


def _fit_box(img, max_w: int, max_h: int):
    import cv2

    h, w = img.shape[:2]
    s = min(float(max_w) / max(1, w), float(max_h) / max(1, h))
    nw = max(1, int(round(w * s)))
    nh = max(1, int(round(h * s)))
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img, (nw, nh), interpolation=interp), s


def _draw_dashed_line(img, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int], dash: int = 10, gap: int = 6) -> None:
    import cv2
    import math

    x1, y1 = pt1
    x2, y2 = pt2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    step = dash + gap
    n_seg = int(dist // step) + 1
    dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
    for i in range(n_seg):
        s0 = i * step
        s1 = min(dist, s0 + dash)
        if s0 >= dist:
            break
        p0 = (int(round(x1 + dx * s0)), int(round(y1 + dy * s0)))
        p1 = (int(round(x1 + dx * s1)), int(round(y1 + dy * s1)))
        cv2.line(img, p0, p1, color, 1, cv2.LINE_AA)


def render_inter_evidence(
    crop_a,
    crop_b,
    match: Dict[str, Any],
    a_uid: str,
    b_uid: str,
    score_pct: float,
    relation: str,
    page_a=None,
    bbox_a: Optional[list] = None,
    page_b=None,
    bbox_b: Optional[list] = None,
    same_fig: bool = False,
):
    """Render side-by-side inter-image evidence with inlier lines and figure context."""
    import cv2
    import numpy as np

    W_tot = 1080
    top_h = 340
    is_global_ncc = (match.get("matcher") == "clahe_grad_ncc" or match.get("verified_kind") == "global_ncc")
    hdr_h = 56 if is_global_ncc else 38
    half_w = (W_tot - 48) // 2

    va, sa = _fit_box(crop_a, half_w, top_h - 34)
    vb, sb = _fit_box(crop_b, half_w, top_h - 34)

    top_canvas = np.full((hdr_h + top_h, W_tot, 3), (20, 25, 33), dtype=np.uint8)
    title = (
        f"Inter-Image Match: {a_uid} <-> {b_uid}  |  Score={score_pct:.1f}%  |  "
        f"{relation} ({match.get('matcher')})"
    )
    cv2.putText(
        top_canvas, title[:112], (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 237, 243), 1, cv2.LINE_AA
    )
    if is_global_ncc:
        cv2.putText(
            top_canvas,
            "[Global Pose Guide - Non-SIFT: Orange Dashed Lines Indicate Pose Mapping Only, Verify Local Bands]",
            (16, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (40, 175, 255),
            1,
            cv2.LINE_AA,
        )

    ax0 = 16 + (half_w - va.shape[1]) // 2
    ay0 = hdr_h + 24 + (top_h - 34 - va.shape[0]) // 2
    bx0 = W_tot // 2 + 8 + (half_w - vb.shape[1]) // 2
    by0 = hdr_h + 24 + (top_h - 34 - vb.shape[0]) // 2

    cv2.putText(top_canvas, f"A: {a_uid}", (16, hdr_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 110, 255), 1, cv2.LINE_AA)
    cv2.putText(top_canvas, f"B: {b_uid}", (W_tot // 2 + 8, hdr_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 210, 70), 1, cv2.LINE_AA)

    top_canvas[ay0 : ay0 + va.shape[0], ax0 : ax0 + va.shape[1]] = va
    top_canvas[by0 : by0 + vb.shape[0], bx0 : bx0 + vb.shape[1]] = vb
    cv2.rectangle(top_canvas, (ax0 - 1, ay0 - 1), (ax0 + va.shape[1], ay0 + va.shape[0]), (80, 90, 255), 2)
    cv2.rectangle(top_canvas, (bx0 - 1, by0 - 1), (bx0 + vb.shape[1], by0 + vb.shape[0]), (255, 200, 50), 2)

    # Draw up to 45 correspondence lines: solid green for local SIFT/Affine inliers, orange dashed for global NCC pose guides
    pts_a = match.get("inlier_pts_a")
    pts_b = match.get("inlier_pts_b")
    work_scale_a = float(match.get("work_scale_a", 1.0))
    work_scale_b = float(match.get("work_scale_b", 1.0))
    if pts_a is not None and pts_b is not None and len(pts_a) > 0:
        step = max(1, len(pts_a) // 45)
        line_color = (40, 165, 255) if is_global_ncc else (60, 220, 120)
        dot_color = (40, 175, 255) if is_global_ncc else (60, 230, 120)
        for idx in range(0, len(pts_a), step):
            pxa = int(round(ax0 + (float(pts_a[idx][0]) / work_scale_a) * sa))
            pya = int(round(ay0 + (float(pts_a[idx][1]) / work_scale_a) * sa))
            pxb = int(round(bx0 + (float(pts_b[idx][0]) / work_scale_b) * sb))
            pyb = int(round(by0 + (float(pts_b[idx][1]) / work_scale_b) * sb))
            cv2.circle(top_canvas, (pxa, pya), 3, dot_color, -1)
            cv2.circle(top_canvas, (pxb, pyb), 3, dot_color, -1)
            if is_global_ncc:
                _draw_dashed_line(top_canvas, (pxa, pya), (pxb, pyb), line_color)
            else:
                cv2.line(top_canvas, (pxa, pya), (pxb, pyb), line_color, 1, cv2.LINE_AA)

    # Bottom panel: merged single context for same_fig, or side-by-side context for cross_fig
    if page_a is None or bbox_a is None or bbox_b is None:
        return top_canvas

    bot_h = 260
    bot_canvas = np.full((bot_h + 28, W_tot, 3), (13, 17, 23), dtype=np.uint8)

    def _crop_ctx(pg, box, color, peer_box=None):
        PH, PW = pg.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        if peer_box is not None:
            px1, py1, px2, py2 = [int(v) for v in peer_box]
            ux1, uy1 = min(x1, px1), min(y1, py1)
            ux2, uy2 = max(x2, px2), max(y2, py2)
        else:
            ux1, uy1, ux2, uy2 = x1, y1, x2, y2
        uw, uh = max(1, ux2 - ux1), max(1, uy2 - uy1)
        cx1 = max(0, ux1 - int(uw * 0.35))
        cy1 = max(0, uy1 - int(uh * 0.45))
        cx2 = min(PW, ux2 + int(uw * 0.35))
        cy2 = min(PH, uy2 + int(uh * 0.45))
        ctx = pg[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(ctx, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), color, 4)
        if peer_box is not None:
            cv2.rectangle(ctx, (px1 - cx1, py1 - cy1), (px2 - cx1, py2 - cy1), (255, 200, 40), 4)
        return ctx

    if same_fig:
        ctx = _crop_ctx(page_a, bbox_a, (60, 70, 255), peer_box=bbox_b)
        vc, _ = _fit_box(ctx, W_tot - 32, bot_h - 8)
        cv2.putText(
            bot_canvas, "Same-Figure Context (Red=A, Cyan=B)", (16, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 160, 175), 1, cv2.LINE_AA
        )
        ox = (W_tot - vc.shape[1]) // 2
        oy = 28 + (bot_h - 8 - vc.shape[0]) // 2
        bot_canvas[oy : oy + vc.shape[0], ox : ox + vc.shape[1]] = vc
    else:
        ctx_a = _crop_ctx(page_a, bbox_a, (60, 70, 255))
        ctx_b = _crop_ctx(page_b if page_b is not None else page_a, bbox_b, (255, 200, 40))
        vca, _ = _fit_box(ctx_a, half_w, bot_h - 8)
        vcb, _ = _fit_box(ctx_b, half_w, bot_h - 8)
        cv2.putText(bot_canvas, "Context A (Red Box)", (16, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 160, 175), 1, cv2.LINE_AA)
        cv2.putText(bot_canvas, "Context B (Cyan Box)", (W_tot // 2 + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 160, 175), 1, cv2.LINE_AA)
        oxa = 16 + (half_w - vca.shape[1]) // 2
        oya = 28 + (bot_h - 8 - vca.shape[0]) // 2
        oxb = W_tot // 2 + 8 + (half_w - vcb.shape[1]) // 2
        oyb = 28 + (bot_h - 8 - vcb.shape[0]) // 2
        bot_canvas[oya : oya + vca.shape[0], oxa : oxa + vca.shape[1]] = vca
        bot_canvas[oyb : oyb + vcb.shape[0], oxb : oxb + vcb.shape[1]] = vcb

    return np.vstack([top_canvas, bot_canvas])


def render_copymove_evidence(
    crop_bgr,
    page_bgr,
    unit_bbox: list,
    box_a: list,
    box_b: list,
    uid: str,
    fig_id: str,
    method: str,
    patch_ncc: float,
):
    """Render Copy-Move evidence >=900x500 with top 1:1 unobstructed 3-way zoom + diff and bottom context."""
    import cv2
    import numpy as np

    ch, cw = crop_bgr.shape[:2]
    ax1, ay1, ax2, ay2 = [int(v) for v in box_a]
    bx1, by1, bx2, by2 = [int(v) for v in box_b]
    w = max(8, min(ax2 - ax1, bx2 - bx1, cw - ax1, cw - bx1))
    h = max(8, min(ay2 - ay1, by2 - by1, ch - ay1, ch - by1))

    patch_a = crop_bgr[ay1 : ay1 + h, ax1 : ax1 + w].copy()
    patch_b = crop_bgr[by1 : by1 + h, bx1 : bx1 + w].copy()

    diff = np.mean(np.abs(patch_a.astype(np.float32) - patch_b.astype(np.float32)), axis=2)
    diff_u8 = np.clip(diff * 3.0, 0, 255).astype(np.uint8)
    diff_color = cv2.applyColorMap(diff_u8, cv2.COLORMAP_INFERNO)

    target_h = 220
    scale_p = min(4.5, max(1.5, target_h / float(max(1, h))))
    pw = int(round(w * scale_p))
    ph = int(round(h * scale_p))
    if pw > 300:
        scale_p = 300.0 / float(max(1, w))
        pw = 300
        ph = max(60, int(round(h * scale_p)))
    ph = max(90, ph)
    pw = max(120, pw)

    interp = cv2.INTER_NEAREST if scale_p >= 2.0 else cv2.INTER_CUBIC
    pa_vis = cv2.resize(patch_a, (pw, ph), interpolation=interp)
    pb_vis = cv2.resize(patch_b, (pw, ph), interpolation=interp)
    pd_vis = cv2.resize(diff_color, (pw, ph), interpolation=interp)

    pad = 16
    hdr = 30
    box_w = pw + 8
    box_h = ph + 8 + hdr
    W_tot = max(1020, box_w * 3 + pad * 4)
    top_h = max(270, box_h + pad * 2 + 34)
    top_canvas = np.full((top_h, W_tot, 3), (22, 27, 34), dtype=np.uint8)

    cv2.putText(
        top_canvas,
        f"1:1 Unobstructed Copy-Move Zoom  |  {method}  |  Patch NCC = {patch_ncc * 100:.1f}%  |  Size = {w}x{h} px",
        (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 237, 243), 1, cv2.LINE_AA
    )

    start_x = (W_tot - (box_w * 3 + pad * 2)) // 2
    panels = [
        ("Source Patch (Red)", pa_vis, (80, 80, 255)),
        ("Target Patch (Blue)", pb_vis, (255, 165, 60)),
        ("Pixel Diff |Src - Dst|", pd_vis, (80, 220, 140)),
    ]
    for i, (lbl, im, col) in enumerate(panels):
        ox = start_x + i * (box_w + pad)
        oy = 40
        cv2.rectangle(top_canvas, (ox, oy), (ox + box_w, oy + box_h), col, 2)
        cv2.putText(top_canvas, lbl, (ox + 6, oy + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        top_canvas[oy + hdr + 4 : oy + hdr + 4 + ph, ox + 4 : ox + 4 + pw] = im

    # Bottom half: annotated unit + figure context
    sub_annot = crop_bgr.copy()
    cv2.rectangle(sub_annot, (ax1, ay1), (ax1 + w, ay1 + h), (40, 40, 255), 2)
    cv2.rectangle(sub_annot, (bx1, by1), (bx1 + w, by1 + h), (255, 150, 30), 2)
    cv2.arrowedLine(
        sub_annot,
        (ax1 + w // 2, ay1 + h // 2),
        (bx1 + w // 2, by1 + h // 2),
        (0, 235, 255), 2, tipLength=0.14
    )

    ux1, uy1, ux2, uy2 = [int(v) for v in unit_bbox]
    if page_bgr is not None:
        PH, PW = page_bgr.shape[:2]
        uw, uh = max(1, ux2 - ux1), max(1, uy2 - uy1)
        cx1 = max(0, ux1 - int(uw * 0.7))
        cy1 = max(0, uy1 - int(uh * 0.9))
        cx2 = min(PW, ux2 + int(uw * 0.7))
        cy2 = min(PH, uy2 + int(uh * 0.9))
        ctx = page_bgr[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(ctx, (ux1 - cx1, uy1 - cy1), (ux2 - cx1, uy2 - cy1), (0, 210, 255), 3)
    else:
        ctx = sub_annot

    bot_h = 280
    half_w = (W_tot - 48) // 2
    left_im, _ = _fit_box(sub_annot, half_w, bot_h - 36)
    right_im, _ = _fit_box(ctx, half_w, bot_h - 36)

    bot_canvas = np.full((bot_h, W_tot, 3), (13, 17, 23), dtype=np.uint8)
    cv2.putText(bot_canvas, f"Unit: {uid} (Red -> Blue Copy Vector)", (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (150, 160, 175), 1, cv2.LINE_AA)
    cv2.putText(bot_canvas, f"Figure Context: {fig_id}", (W_tot // 2 + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (150, 160, 175), 1, cv2.LINE_AA)

    ly = 32 + (bot_h - 36 - left_im.shape[0]) // 2
    lx = 16 + (half_w - left_im.shape[1]) // 2
    bot_canvas[ly : ly + left_im.shape[0], lx : lx + left_im.shape[1]] = left_im

    ry = 32 + (bot_h - 36 - right_im.shape[0]) // 2
    rx = W_tot // 2 + 8 + (half_w - right_im.shape[1]) // 2
    bot_canvas[ry : ry + right_im.shape[0], rx : rx + right_im.shape[1]] = right_im

    return np.vstack([top_canvas, bot_canvas])
