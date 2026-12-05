"""Local EMBO/panel_detection panelization with overlap merge and low-coverage fallback."""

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
from setup_env import resolve_embo_model, verify_embo_file


def _box_iou(a: List[int], b: List[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _overlap_min_ratio(a: List[int], b: List[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(min(area_a, area_b))


def _merge_overlapping_boxes(boxes: List[List[int]], merge_iou: float) -> List[List[int]]:
    if not boxes:
        return []
    cur = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        used = [False] * len(cur)
        nxt: List[List[int]] = []
        for i in range(len(cur)):
            if used[i]:
                continue
            bx = list(cur[i])
            used[i] = True
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                if (
                    _box_iou(bx, cur[j]) >= merge_iou
                    or _overlap_min_ratio(bx, cur[j]) >= max(0.55, merge_iou)
                ):
                    bx = [
                        min(bx[0], cur[j][0]),
                        min(bx[1], cur[j][1]),
                        max(bx[2], cur[j][2]),
                        max(bx[3], cur[j][3]),
                    ]
                    used[j] = True
                    changed = True
            nxt.append(bx)
        cur = nxt
    return cur


def _union_coverage_ratio(boxes: List[List[int]], w: int, h: int) -> float:
    import numpy as np

    if not boxes or w <= 0 or h <= 0:
        return 0.0
    scale = min(1.0, 512.0 / max(w, h))
    mw = max(1, int(round(w * scale)))
    mh = max(1, int(round(h * scale)))
    mask = np.zeros((mh, mw), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        sx1 = max(0, min(mw - 1, int(round(x1 * scale))))
        sy1 = max(0, min(mh - 1, int(round(y1 * scale))))
        sx2 = max(sx1 + 1, min(mw, int(round(x2 * scale))))
        sy2 = max(sy1 + 1, min(mh, int(round(y2 * scale))))
        mask[sy1:sy2, sx1:sx2] = 1
    return float(mask.sum()) / float(mw * mh)


def _sort_reading_order(boxes: List[List[int]]) -> List[List[int]]:
    if not boxes:
        return []
    med_h = sorted([max(1, b[3] - b[1]) for b in boxes])[len(boxes) // 2]
    row_band = max(40, int(med_h * 0.45))
    return sorted(boxes, key=lambda b: (b[1] // row_band, b[0]))


def _pad_box(box: List[int], w: int, h: int, pad: int = 8) -> List[int]:
    return [
        max(0, int(box[0]) - pad),
        max(0, int(box[1]) - pad),
        min(w, int(box[2]) + pad),
        min(h, int(box[3]) + pad),
    ]


def _find_uncovered_content_boxes(
    bgr, covered_boxes: List[List[int]], min_area_ratio: float = 0.03
) -> Tuple[List[List[int]], float]:
    """Locate non-blank content regions outside EMBO panel boxes and compute true uncovered foreground ratio."""
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    fg_all = (gray < 235).astype(np.uint8)
    total_fg = int(fg_all.sum())
    fg = fg_all.copy()
    for x1, y1, x2, y2 in covered_boxes:
        fg[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 0
    uncovered_fg_ratio = round(float(fg.sum()) / float(max(1, total_fg)), 3) if total_fg > 0 else 0.0

    # Dilate moderately to merge nearby sub-figures / plots in the uncovered area into coarse panels
    k = max(15, min(45, int(min(h, w) * 0.02)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    min_area = max(20000, int(w * h * min_area_ratio))
    extras: List[List[int]] = []
    for lbl in range(1, num_l):
        x, y, bw, bh, _ = [int(v) for v in stats[lbl]]
        if bw < 80 or bh < 80 or (bw * bh) < min_area:
            continue
        roi_fg = fg[y : y + bh, x : x + bw]
        if float(roi_fg.mean()) < 0.08:
            continue
        extras.append([x, y, x + bw, y + bh])
    return extras, uncovered_fg_ratio


def run_panelize(
    manifest_path: str,
    out_dir: str,
    embo_model: Optional[str] = None,
    model_dir: Optional[str] = None,
    conf: float = 0.25,
    merge_iou: float = 0.30,
    small_max_side: int = 1200,
    min_coverage: float = 0.70,
) -> Dict[str, Any]:
    if not (0.0 < conf <= 1.0):
        raise ExitError(f"非法 --conf={conf}（范围应为 (0, 1]）", code=2)
    if not (0.0 <= merge_iou <= 1.0):
        raise ExitError(f"非法 --merge-iou={merge_iou}（范围应为 [0, 1]）", code=2)
    if small_max_side < 16:
        raise ExitError(f"非法 --small-max-side={small_max_side}（必须 >= 16）", code=2)
    if not (0.0 <= min_coverage <= 1.0):
        raise ExitError(f"非法 --min-coverage={min_coverage}（范围应为 [0, 1]）", code=2)

    m_path = Path(manifest_path).expanduser().resolve()
    manifest = load_json_file(m_path, label="manifest.json")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("figures"), list):
        raise ExitError("manifest.json 缺少有效的 figures 列表", code=2)

    weight_path, searched = resolve_embo_model(embo_model=embo_model, model_dir=model_dir)
    if weight_path is None:
        raise ExitError(
            "未找到本地 EMBO Panel 检测权重 embo_panel_no_labels.pt（绝不静默联网下载）。\n"
            f"已查找路径: {searched}\n"
            "请先经用户确认后执行: python skills/sci-image-dedup/scripts/sci_dedup.py setup --only embo",
            code=2,
        )

    ok_hash, hash_msg = verify_embo_file(weight_path)
    if not ok_hash:
        raise ExitError(
            f"EMBO 权重加载前 SHA-256 安全校验未通过，拒绝反序列化 ({weight_path}): {hash_msg}。\n"
            "请重新执行 setup --only embo --force 下载官方权重。",
            code=2,
        )

    try:
        from ultralytics import YOLO
    except (ImportError, OSError) as exc:
        raise ExitError(
            f"缺少 ultralytics 依赖，无法加载 EMBO 权重: {exc}。请先运行 doctor 检查环境。",
            code=2,
        ) from exc

    m_base = m_path.parent
    out_root = Path(out_dir).expanduser().resolve()
    panels_dir = safe_join(out_root, "panels")
    panels_dir.mkdir(parents=True, exist_ok=True)
    same_dir = (out_root == m_base.resolve())

    model = YOLO(str(weight_path))
    out_figures: List[Dict[str, Any]] = []

    for fig in manifest["figures"]:
        if not isinstance(fig, dict):
            raise ExitError("manifest.json 中 figure 条目格式错误", code=2)
        fig_id = validate_safe_id(fig.get("fig_id"), "fig_id")
        img_rel_norm, src_img_path = validate_rel_path(
            fig.get("image_rel"), m_base, field_name="image_rel"
        )
        bgr = read_image_bgr(src_img_path)
        h, w = bgr.shape[:2]

        # If panelize outputs to a separate directory, mirror figure & web preview so panels.json is self-contained
        if same_dir:
            fig_image_rel = img_rel_norm
            web_rel_raw = fig.get("web_rel")
            if web_rel_raw:
                fig_web_rel, web_p = validate_rel_path(web_rel_raw, m_base, field_name="web_rel")
                if not web_p.is_file():
                    write_image_bgr(safe_join(out_root, fig_web_rel), make_web_preview(bgr, 1600), quality=88)
            else:
                fig_web_rel = f"figures_web/{fig_id}_web.jpg"
                write_image_bgr(safe_join(out_root, fig_web_rel), make_web_preview(bgr, 1600), quality=88)
        else:
            fig_image_rel = f"figures/{fig_id}.png"
            fig_web_rel = f"figures_web/{fig_id}_web.jpg"
            dst_fig = safe_join(out_root, fig_image_rel)
            dst_fig.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img_path, dst_fig)
            write_image_bgr(safe_join(out_root, fig_web_rel), make_web_preview(bgr, 1600), quality=88)

        fallback_reason: Optional[str] = None
        panel_boxes: List[List[int]] = []
        uncovered_ratio = 0.0
        supplemented_count = 0

        if max(w, h) <= small_max_side:
            fallback_reason = "small_image"
            panel_boxes = [[0, 0, w, h]]
        else:
            preds = model.predict(source=bgr, conf=conf, verbose=False, device="cpu")
            raw_boxes: List[List[int]] = []
            if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
                xyxy = preds[0].boxes.xyxy.cpu().numpy()
                for row in xyxy:
                    x1 = max(0, min(w - 1, int(round(float(row[0])))))
                    y1 = max(0, min(h - 1, int(round(float(row[1])))))
                    x2 = max(x1 + 1, min(w, int(round(float(row[2])))))
                    y2 = max(y1 + 1, min(h, int(round(float(row[3])))))
                    if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                        raw_boxes.append([x1, y1, x2, y2])

            merged = _merge_overlapping_boxes(raw_boxes, merge_iou=merge_iou)
            cov_ratio = _union_coverage_ratio(merged, w, h) if merged else 0.0
            uncovered_ratio = 0.0
            supplemented_count = 0
            if not merged:
                fallback_reason = "no_detection"
                panel_boxes = [[0, 0, w, h]]
            elif len(merged) <= 2 and cov_ratio < min_coverage:
                fallback_reason = "low_coverage"
                panel_boxes = [[0, 0, w, h]]
            else:
                # Always inspect uncovered non-blank regions regardless of coverage threshold (catches e.g. 1 missed cell in 3x3)
                extras, uncovered_ratio = _find_uncovered_content_boxes(bgr, merged)
                if extras:
                    supplemented_count = len(extras)
                    merged = merged + extras
                    fallback_reason = "supplemented_uncovered"
                    import sys
                    sys.stderr.write(
                        f"[warn] {fig_id}: 检测到框外未覆盖非空白区域（前景占比 {uncovered_ratio:.1%}），已自动补充 {supplemented_count} 个 Panel\n"
                    )
                panel_boxes = [_pad_box(b, w, h, pad=8) for b in _sort_reading_order(merged)]

        panel_entries: List[Dict[str, Any]] = []
        for idx, bbox in enumerate(panel_boxes, start=1):
            x1, y1, x2, y2 = bbox
            panel_id = f"{fig_id}_P{idx:02d}"
            validate_safe_id(panel_id, "panel_id")
            p_rel = f"panels/{panel_id}.png"
            crop = bgr[y1:y2, x1:x2]
            write_image_bgr(safe_join(out_root, p_rel), crop)
            panel_entries.append(
                {
                    "panel_id": panel_id,
                    "fig_id": fig_id,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "width": int(x2 - x1),
                    "height": int(y2 - y1),
                    "image_rel": p_rel,
                }
            )

        out_figures.append(
            {
                "fig_id": fig_id,
                "title": str(fig.get("title") or fig_id),
                "source_file": str(fig.get("source_file") or ""),
                "width": int(w),
                "height": int(h),
                "image_rel": fig_image_rel,
                "web_rel": fig_web_rel,
                "fallback_reason": fallback_reason,
                "uncovered_ratio": uncovered_ratio,
                "supplemented_panels": supplemented_count,
                "panels": panel_entries,
            }
        )

    result = {
        "schema_version": "1.0",
        "manifest_file": m_path.name,
        "figures": out_figures,
    }
    atomic_write_json(safe_join(out_root, "panels.json"), result)
    return result
