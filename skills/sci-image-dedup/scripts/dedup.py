"""Strictly offline deduplication orchestrator (DINOv2 + 3-path inter-match + 2-path Copy-Move)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dedup_cm import detect_copymove
from dedup_matchers import (
    classify_inter_relation,
    extract_sift_features,
    match_clahe_grad_ncc,
    match_sift_pair,
    match_square_affine2d,
)
from evidence import render_copymove_evidence, render_inter_evidence
from io_utils import (
    ExitError,
    atomic_write_json,
    configure_pil_limits,
    load_json_file,
    read_image_bgr,
    safe_join,
    utc_now_iso,
    validate_rel_path,
    validate_safe_id,
    write_image_bgr,
)
from setup_env import DINOV2_MODEL_ID, find_dinov2_cache

THRESHOLDS = [50, 60, 70, 80, 90, 95, 99]


def _bbox_iom(a: List[int], b: List[int]) -> float:
    """Intersection over Minimum area for two [x1, y1, x2, y2] boxes."""
    if not a or not b or len(a) != 4 or len(b) != 4:
        return 0.0
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(min(aa, ab))


def _is_same_fig_self_overlap(ua: Dict[str, Any], ub: Dict[str, Any], thr: float = 0.50) -> bool:
    return ua["fig_id"] == ub["fig_id"] and _bbox_iom(ua.get("bbox", []), ub.get("bbox", [])) >= thr


def _encode_dinov2_streaming(crop_paths: List[Path], batch_size: int = 32):
    """Stream-encode all unit crops with local DINOv2-small cache (0° + 90°).
    Sets HF_HUB_OFFLINE before importing timm/huggingface_hub so cached weights load immediately without network stalls.
    """
    if find_dinov2_cache() is None:
        raise ExitError(
            "未检测到本地 DINOv2-small 模型缓存。\n"
            "请先经用户确认后执行: python skills/sci-image-dedup/scripts/sci_dedup.py setup --only dinov2",
            code=2,
        )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import numpy as np
    import timm
    import torch
    from PIL import Image

    configure_pil_limits()

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"

    try:
        model = timm.create_model(DINOV2_MODEL_ID, pretrained=True, num_classes=0)
    except Exception as exc:
        raise ExitError(
            f"加载本地 DINOv2-small 缓存失败: {exc}。请先运行 setup --only dinov2 完成缓存。",
            code=2,
        ) from exc

    model.eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)
    tf = timm.data.create_transform(**cfg, is_training=False)

    f0_chunks, f90_chunks = [], []
    with torch.no_grad():
        for start in range(0, len(crop_paths), batch_size):
            batch_paths = crop_paths[start : start + batch_size]
            t0_list, t90_list = [], []
            for cp in batch_paths:
                with Image.open(cp) as pil_im:
                    rgb = pil_im.convert("RGB")
                    t0_list.append(tf(rgb))
                    t90_list.append(tf(rgb.rotate(90, expand=True)))
            b0 = torch.stack(t0_list).to(device)
            b90 = torch.stack(t90_list).to(device)
            e0 = torch.nn.functional.normalize(model(b0), dim=-1).cpu().numpy()
            e90 = torch.nn.functional.normalize(model(b90), dim=-1).cpu().numpy()
            f0_chunks.append(e0)
            f90_chunks.append(e90)

    f0 = np.vstack(f0_chunks)
    f90 = np.vstack(f90_chunks)
    sim = np.maximum(f0 @ f0.T, np.maximum(f0 @ f90.T, f90 @ f0.T))
    return np.clip(sim, 0.0, 1.0)


def _stratified_visual_candidates(
    visual_pool: List[Tuple[float, int, int]],
    flat_units: List[Dict[str, Any]],
    max_candidates: int,
) -> List[Dict[str, Any]]:
    if max_candidates <= 0 or not visual_pool:
        return []

    visual_pool.sort(key=lambda x: x[0], reverse=True)
    if len(visual_pool) <= max_candidates:
        selected = visual_pool
    else:
        # Stratified selection across score bands to keep 50..99% slider responsive without DOM bloat
        bands = [(95.0, 101.0), (90.0, 95.0), (80.0, 90.0), (70.0, 80.0), (60.0, 70.0), (50.0, 60.0)]
        per_band = max(1, max_candidates // len(bands))
        selected = []
        used_idx: set[Tuple[int, int]] = set()
        for lo, hi in bands:
            cand = [x for x in visual_pool if lo <= x[0] < hi]
            mod_cap: Dict[Tuple[str, str, bool], int] = {}
            picked = 0
            for item in cand:
                s_pct, i, j = item
                ui, uj = flat_units[i], flat_units[j]
                same_fig = ui["fig_id"] == uj["fig_id"]
                bkey = (ui["modality"], uj["modality"], same_fig)
                cap = max(3, per_band // 4) if (ui["modality"] == "flow_cytometry" and same_fig) else max(6, per_band // 2)
                if mod_cap.get(bkey, 0) >= cap:
                    continue
                mod_cap[bkey] = mod_cap.get(bkey, 0) + 1
                selected.append(item)
                used_idx.add((i, j))
                picked += 1
                if picked >= per_band:
                    break
        # Backfill up to max_candidates with highest remaining scores
        if len(selected) < max_candidates:
            for item in visual_pool:
                if (item[1], item[2]) not in used_idx:
                    selected.append(item)
                    if len(selected) >= max_candidates:
                        break

    selected.sort(key=lambda x: x[0], reverse=True)
    out: List[Dict[str, Any]] = []
    for idx, (s_pct, i, j) in enumerate(selected, start=1):
        ui, uj = flat_units[i], flat_units[j]
        same_fig = ui["fig_id"] == uj["fig_id"]
        out.append(
            {
                "id": f"V_{idx:03d}",
                "a_uid": ui["uid"],
                "b_uid": uj["uid"],
                "a_fig": ui["fig_id"],
                "b_fig": uj["fig_id"],
                "same_fig": same_fig,
                "scope": "same_fig" if same_fig else "cross_fig",
                "dino_sim": round(s_pct / 100.0, 3),
                "score_pct": round(s_pct, 1),
            }
        )
    return out


def run_dedup(
    units_path: str,
    out_dir: str,
    dino_thr: float = 0.50,
    top_k: int = 15,
    min_inliers: int = 12,
    max_visual_candidates: int = 500,
    mask_corners: bool = True,
    enable_copymove: bool = True,
) -> Dict[str, Any]:
    if not (0.0 <= dino_thr <= 1.0):
        raise ExitError(f"非法 --dino-thr={dino_thr}（范围应为 [0.0, 1.0]）", code=2)
    if top_k < 1:
        raise ExitError(f"非法 --top-k={top_k}（必须 >= 1）", code=2)
    if min_inliers < 4:
        raise ExitError(f"非法 --min-inliers={min_inliers}（必须 >= 4）", code=2)
    if max_visual_candidates < 0:
        raise ExitError(f"非法 --max-visual-candidates={max_visual_candidates}（必须 >= 0）", code=2)

    u_path = Path(units_path).expanduser().resolve()
    units_doc = load_json_file(u_path, label="units.json")
    if not isinstance(units_doc, dict) or not isinstance(units_doc.get("figures"), list):
        raise ExitError("units.json 缺少有效的 figures 列表", code=2)

    u_base = u_path.parent
    out_root = Path(out_dir).expanduser().resolve()
    ev_dir = safe_join(out_root, "evidence")
    ev_dir.mkdir(parents=True, exist_ok=True)

    # Validate & flatten units
    flat_units: List[Dict[str, Any]] = []
    fig_img_paths: Dict[str, Path] = {}
    for fig in units_doc["figures"]:
        fig_id = validate_safe_id(fig.get("fig_id"), "fig_id")
        _, f_abs = validate_rel_path(fig.get("image_rel"), u_base, field_name="figure.image_rel")
        fig_img_paths[fig_id] = f_abs
        for u in fig.get("units", []):
            uid = validate_safe_id(u.get("uid"), "uid")
            _, crop_abs = validate_rel_path(u.get("crop_rel"), u_base, field_name="unit.crop_rel")
            if not crop_abs.is_file():
                raise ExitError(f"单元裁片文件不存在: {u.get('crop_rel')}", code=2)
            flat_units.append(
                {
                    "uid": uid,
                    "fig_id": fig_id,
                    "modality": str(u.get("modality") or "other"),
                    "bbox": u.get("bbox", [0, 0, int(u.get("width", 1)), int(u.get("height", 1))]),
                    "crop_abs": crop_abs,
                }
            )

    N = len(flat_units)
    total_pairs_checked = 0
    total_pairs_above: Dict[str, int] = {str(t): 0 for t in THRESHOLDS}
    inter_hits: List[Dict[str, Any]] = []
    cm_hits: List[Dict[str, Any]] = []
    visual_candidates: List[Dict[str, Any]] = []

    # Lazy page image cache (max 4 figures in RAM to bound memory)
    _page_cache: Dict[str, Any] = {}

    def _get_page(fid: str):
        if fid not in _page_cache:
            if len(_page_cache) >= 4:
                _page_cache.pop(next(iter(_page_cache)))
            p = fig_img_paths.get(fid)
            _page_cache[fid] = read_image_bgr(p) if (p and p.is_file()) else None
        return _page_cache[fid]

    # Always verify offline DINOv2 cache before running when N >= 2
    if N >= 2:
        sim_mat = _encode_dinov2_streaming([u["crop_abs"] for u in flat_units])
    else:
        sim_mat = None

    # Pre-extract lightweight SIFT/gradient features per unit (do not keep all RGB crops in RAM)
    feats: List[Dict[str, Any]] = []
    for u in flat_units:
        crop_bgr = read_image_bgr(u["crop_abs"])
        feats.append(extract_sift_features(crop_bgr, u["modality"], mask_corners=mask_corners))

        if enable_copymove:
            raw_cms = detect_copymove(crop_bgr, modality=u["modality"])
            for cm in raw_cms:
                cm_id = f"CM_{len(cm_hits) + 1:03d}"
                ev_rel = f"evidence/cm_{cm_id}.jpg"
                ev_img = render_copymove_evidence(
                    crop_bgr=crop_bgr,
                    page_bgr=_get_page(u["fig_id"]),
                    unit_bbox=u["bbox"],
                    box_a=cm["box_a"],
                    box_b=cm["box_b"],
                    uid=u["uid"],
                    fig_id=u["fig_id"],
                    method=cm["method"],
                    patch_ncc=cm["patch_ncc"],
                )
                write_image_bgr(safe_join(out_root, ev_rel), ev_img, quality=91)
                cm_entry = {
                    "id": cm_id,
                    "uid": u["uid"],
                    "fig_id": u["fig_id"],
                    "modality": u["modality"],
                    "method": cm["method"],
                    "box_a": cm["box_a"],
                    "box_b": cm["box_b"],
                    "cluster": int(cm["cluster"]),
                    "area": int(cm["area"]),
                    "patch_ncc": float(cm["patch_ncc"]),
                    "score_pct": float(cm["score_pct"]),
                    "evidence_rel": ev_rel,
                }
                cm_hits.append(cm_entry)

    # Inter-image candidate selection + 3-path verification
    if N >= 2 and sim_mat is not None:
        refine_pairs: set[Tuple[int, int]] = set()
        if N <= 80:
            for i in range(N):
                for j in range(i + 1, N):
                    if _is_same_fig_self_overlap(flat_units[i], flat_units[j]):
                        continue
                    if float(sim_mat[i, j]) >= 0.35 or (
                        flat_units[i]["modality"] in {"western_blot", "gel"}
                        and flat_units[j]["modality"] in {"western_blot", "gel"}
                    ):
                        refine_pairs.add((i, j))
        else:
            import numpy as np

            for i in range(N):
                row = sim_mat[i].copy()
                row[i] = -1.0
                top_idx = np.argsort(row)[::-1][:top_k]
                for j in top_idx:
                    if float(row[j]) >= 0.45:
                        a, b = (i, int(j)) if i < int(j) else (int(j), i)
                        refine_pairs.add((a, b))
            # Ensure same-modality WB/low-texture pairs are also checked
            wb_ids = [idx for idx, u in enumerate(flat_units) if u["modality"] in {"western_blot", "gel"}]
            for p_i in range(len(wb_ids)):
                for p_j in range(p_i + 1, len(wb_ids)):
                    i, j = wb_ids[p_i], wb_ids[p_j]
                    if float(sim_mat[i, j]) >= 0.35:
                        refine_pairs.add((i, j))

        verified_pair_scores: Dict[Tuple[int, int], float] = {}

        for i, j in sorted(refine_pairs):
            if _is_same_fig_self_overlap(flat_units[i], flat_units[j]):
                continue
            fa, fb = feats[i], feats[j]
            dino_s = float(sim_mat[i, j])
            mod_a = str(fa.get("modality") or "other").lower()
            mod_b = str(fb.get("modality") or "other").lower()
            both_flow = (mod_a == "flow_cytometry" and mod_b == "flow_cytometry")

            m1 = match_sift_pair(fa, fb, min_inliers=min_inliers)
            m2 = None if both_flow else match_square_affine2d(fa, fb, min_inliers=min_inliers)

            best_m: Optional[Dict[str, Any]] = None
            if m1 is not None and m2 is not None:
                # Prefer square_affine2d when clear anisotropic stretch is detected and it captures substantially more inliers
                if m2["anisotropy"] >= 1.45 and m2["inliers"] >= max(m1["inliers"], min_inliers):
                    best_m = m2
                else:
                    best_m = m1
            elif m1 is not None:
                best_m = m1
            elif m2 is not None:
                best_m = m2
            else:
                # Path 3: offline 8-pose CLAHE-Grad NCC strictly for low-texture WB/gel/in_vivo
                # (exclude framed flow_cytometry & round dish brightfield silhouettes)
                low_tex_mods = {"western_blot", "gel", "in_vivo"}
                excl_mods = {"flow_cytometry", "brightfield"}
                n_kp_a = 0 if fa["des"] is None else len(fa["des"])
                n_kp_b = 0 if fb["des"] is None else len(fb["des"])
                allow_ncc = (
                    mod_a not in excl_mods
                    and mod_b not in excl_mods
                    and (
                        (mod_a in low_tex_mods and mod_b in low_tex_mods)
                        or (n_kp_a < 80 and n_kp_b < 80)
                    )
                )
                if allow_ncc:
                    m3 = match_clahe_grad_ncc(fa, fb, threshold=0.82)
                    if m3 is not None:
                        best_m = m3

            if best_m is None:
                continue

            relation, score_pct = classify_inter_relation(best_m, dino_s)
            hit_id = f"G_{len(inter_hits) + 1:03d}"
            ev_rel = f"evidence/inter_{hit_id}.jpg"
            ui, uj = flat_units[i], flat_units[j]
            same_fig = ui["fig_id"] == uj["fig_id"]

            best_m["work_scale_a"] = fa["work_scale"]
            best_m["work_scale_b"] = fb["work_scale"]
            ev_img = render_inter_evidence(
                crop_a=read_image_bgr(ui["crop_abs"]),
                crop_b=read_image_bgr(uj["crop_abs"]),
                match=best_m,
                a_uid=ui["uid"],
                b_uid=uj["uid"],
                score_pct=score_pct,
                relation=relation,
                page_a=_get_page(ui["fig_id"]),
                bbox_a=ui["bbox"],
                page_b=_get_page(uj["fig_id"]),
                bbox_b=uj["bbox"],
                same_fig=same_fig,
            )
            write_image_bgr(safe_join(out_root, ev_rel), ev_img, quality=90)

            inter_hits.append(
                {
                    "id": hit_id,
                    "a_uid": ui["uid"],
                    "b_uid": uj["uid"],
                    "a_fig": ui["fig_id"],
                    "b_fig": uj["fig_id"],
                    "same_fig": same_fig,
                    "scope": "same_fig" if same_fig else "cross_fig",
                    "relation": relation,
                    "matcher": best_m["matcher"],
                    "verified_kind": best_m.get("verified_kind", "local_geom"),
                    "mirrored": bool(best_m["mirrored"]),
                    "angle": float(best_m["angle"]),
                    "scale": float(best_m["scale"]),
                    "anisotropy": float(best_m["anisotropy"]),
                    "inliers": int(best_m["inliers"]),
                    "inlier_ratio": float(best_m["inlier_ratio"]),
                    "dino_sim": round(dino_s, 3),
                    "score_pct": float(score_pct),
                    "evidence_rel": ev_rel,
                }
            )
            verified_pair_scores[(i, j)] = score_pct

        # Unified threshold statistics: count only valid non-self-overlapping inter-unit pairs
        visual_pool: List[Tuple[float, int, int]] = []
        min_vis_pct = dino_thr * 100.0
        for i in range(N):
            for j in range(i + 1, N):
                if _is_same_fig_self_overlap(flat_units[i], flat_units[j]):
                    continue
                total_pairs_checked += 1
                if (i, j) in verified_pair_scores:
                    sc = verified_pair_scores[(i, j)]
                else:
                    sc = round(float(sim_mat[i, j]) * 100.0, 1)
                    if sc >= min_vis_pct:
                        visual_pool.append((sc, i, j))
                for t in THRESHOLDS:
                    if sc >= t:
                        total_pairs_above[str(t)] += 1

        visual_candidates = _stratified_visual_candidates(
            visual_pool, flat_units, max_candidates=max_visual_candidates
        )

    inter_hits.sort(key=lambda x: (-x["score_pct"], -x["inliers"]))
    cm_hits.sort(key=lambda x: -x["score_pct"])

    result = {
        "schema_version": "1.0",
        "generated_at": utc_now_iso(),
        "units_file": u_path.name,
        "total_units": N,
        "total_pairs_checked": total_pairs_checked,
        "thresholds": THRESHOLDS,
        "total_pairs_above": total_pairs_above,
        "inter_hits": inter_hits,
        "cm_hits": cm_hits,
        "visual_candidates": visual_candidates,
    }
    atomic_write_json(safe_join(out_root, "dedup_results.json"), result)
    return result
