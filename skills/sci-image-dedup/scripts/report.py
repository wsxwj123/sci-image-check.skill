"""Offline two-tab HTML report generator (stdlib only, XSS-safe, portable asset bundling)."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from io_utils import (
    ALLOWED_REPORT_IMAGE_EXTS,
    ExitError,
    atomic_write_text,
    load_json_file,
    safe_join,
    validate_rel_path,
    validate_safe_id,
)

ALLOWED_VERDICTS = {"high_risk", "needs_check", "normal_homologous", "false_positive"}


def _safe_json_for_script(obj: Any) -> str:
    """Escape characters that could break out of <script> or JS string parsing."""
    raw = json.dumps(obj, ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _load_reviews(reviews_path: Optional[str]) -> Dict[str, Any]:
    by_id: Dict[str, Dict[str, str]] = {}
    by_pair: Dict[Tuple[str, str], Dict[str, str]] = {}
    by_uid: Dict[str, Dict[str, str]] = {}

    if not reviews_path:
        return {"by_id": by_id, "by_pair": by_pair, "by_uid": by_uid}

    doc = load_json_file(Path(reviews_path).expanduser().resolve(), label="reviews.json")
    if not isinstance(doc, dict) or not isinstance(doc.get("reviews"), list):
        raise ExitError("reviews.json 缺少有效的 reviews 列表", code=2)

    for idx, item in enumerate(doc["reviews"]):
        if not isinstance(item, dict):
            raise ExitError(f"reviews.json 第 {idx + 1} 条必须为对象", code=2)
        verdict = str(item.get("verdict") or "").strip()
        if verdict not in ALLOWED_VERDICTS:
            raise ExitError(
                f"reviews.json 第 {idx + 1} 条含未知 verdict={verdict!r}（仅支持 {sorted(ALLOWED_VERDICTS)}）",
                code=2,
            )
        reason = str(item.get("reason") or "")
        rec_id = item.get("record_id")
        a_uid = item.get("a_uid")
        b_uid = item.get("b_uid")
        uid = item.get("uid")

        has_key = False
        payload = {"verdict": verdict, "reason": reason}
        if isinstance(rec_id, str) and rec_id.strip():
            by_id[rec_id.strip()] = payload
            has_key = True
        if isinstance(a_uid, str) and a_uid.strip() and isinstance(b_uid, str) and b_uid.strip():
            pair = tuple(sorted([a_uid.strip(), b_uid.strip()]))
            by_pair[pair] = payload
            has_key = True
        if isinstance(uid, str) and uid.strip():
            by_uid[uid.strip()] = payload
            has_key = True

        if not has_key:
            raise ExitError(
                f"reviews.json 第 {idx + 1} 条缺失全部匹配键（至少提供 record_id、(a_uid+b_uid) 或 uid）",
                code=2,
            )

    return {"by_id": by_id, "by_pair": by_pair, "by_uid": by_uid}


def run_report(
    units_path: str,
    dedup_path: str,
    out_path: str,
    reviews_path: Optional[str] = None,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    u_path = Path(units_path).expanduser().resolve()
    d_path = Path(dedup_path).expanduser().resolve()
    out_file = Path(out_path).expanduser().resolve()

    units_doc = load_json_file(u_path, label="units.json")
    dedup_doc = load_json_file(d_path, label="dedup_results.json")
    reviews = _load_reviews(reviews_path)

    if not isinstance(units_doc, dict) or not isinstance(units_doc.get("figures"), list):
        raise ExitError("units.json 缺少有效的 figures 列表", code=2)
    if not isinstance(dedup_doc, dict) or not isinstance(dedup_doc.get("inter_hits"), list):
        raise ExitError("dedup_results.json 缺少有效的 inter_hits 列表", code=2)

    u_base = u_path.parent
    d_base = d_path.parent
    out_dir = out_file.parent
    need_bundle = (out_dir.resolve() != u_base.resolve()) or (out_dir.resolve() != d_base.resolve())
    assets_dir_name = f"{out_file.stem}_assets"
    copied_cache: Dict[Path, str] = {}

    def _resolve_asset(rel_str: Any, src_base: Path, subdir: str, field_name: str) -> str:
        posix_rel, src_abs = validate_rel_path(
            rel_str, src_base, field_name=field_name, allowed_exts=ALLOWED_REPORT_IMAGE_EXTS
        )
        if not need_bundle:
            return posix_rel
        if src_abs in copied_cache:
            return copied_cache[src_abs]
        dst_rel = f"{assets_dir_name}/{subdir}/{src_abs.name}"
        dst_abs = safe_join(out_dir, dst_rel)
        if src_abs.is_file():
            dst_abs.parent.mkdir(parents=True, exist_ok=True)
            if not dst_abs.exists() or dst_abs.stat().st_size != src_abs.stat().st_size:
                shutil.copy2(src_abs, dst_abs)
        copied_cache[src_abs] = dst_rel
        return dst_rel

    # Build figure + unit lookup
    figures_out: List[Dict[str, Any]] = []
    unit_info_map: Dict[str, Dict[str, Any]] = {}

    for fig in units_doc["figures"]:
        fig_id = validate_safe_id(fig.get("fig_id"), "fig_id")
        img_rel = _resolve_asset(fig.get("image_rel"), u_base, "figures", "figure.image_rel")
        web_rel_raw = fig.get("web_rel")
        web_rel = (
            _resolve_asset(web_rel_raw, u_base, "figures_web", "figure.web_rel")
            if web_rel_raw
            else img_rel
        )

        units_out: List[Dict[str, Any]] = []
        for u in fig.get("units", []):
            uid = validate_safe_id(u.get("uid"), "uid")
            crop_rel = _resolve_asset(u.get("crop_rel"), u_base, "crops", "unit.crop_rel")
            u_obj = {
                "uid": uid,
                "short_id": str(u.get("short_id") or uid),
                "fig_id": fig_id,
                "modality": str(u.get("modality") or "other"),
                "bbox": [int(v) for v in u.get("bbox", [0, 0, 1, 1])],
                "width": int(u.get("width", 0)),
                "height": int(u.get("height", 0)),
                "crop_rel": crop_rel,
            }
            units_out.append(u_obj)
            unit_info_map[uid] = u_obj

        figures_out.append(
            {
                "fig_id": fig_id,
                "title": str(fig.get("title") or fig_id),
                "source_file": str(fig.get("source_file") or ""),
                "width": int(fig.get("width", 1)),
                "height": int(fig.get("height", 1)),
                "image_rel": img_rel,
                "web_rel": web_rel,
                "unit_count": len(units_out),
                "units": units_out,
            }
        )

    def _match_review(rec_id: str, a_uid: str, b_uid: str, is_cm: bool) -> Optional[Dict[str, str]]:
        if rec_id in reviews["by_id"]:
            return reviews["by_id"][rec_id]
        if not is_cm:
            pair = tuple(sorted([a_uid, b_uid]))
            if pair in reviews["by_pair"]:
                return reviews["by_pair"][pair]
        if is_cm and a_uid in reviews["by_uid"]:
            return reviews["by_uid"][a_uid]
        return None

    records: List[Dict[str, Any]] = []

    for h in dedup_doc.get("inter_hits", []):
        rec_id = validate_safe_id(h.get("id"), "inter_hit.id")
        a_uid = validate_safe_id(h.get("a_uid"), "inter_hit.a_uid")
        b_uid = validate_safe_id(h.get("b_uid"), "inter_hit.b_uid")
        ev_rel = (
            _resolve_asset(h.get("evidence_rel"), d_base, "evidence", "inter_hit.evidence_rel")
            if h.get("evidence_rel")
            else None
        )
        rev = _match_review(rec_id, a_uid, b_uid, is_cm=False)
        verdict = rev["verdict"] if rev else "needs_check"
        matcher_name = str(h.get("matcher") or "sift")
        verified_kind = str(h.get("verified_kind") or ("global_ncc" if matcher_name == "clahe_grad_ncc" else "local_geom"))
        default_reason = (
            f"低纹理全局姿态 NCC 对照命中（{matcher_name}，关系={h.get('relation')}，非局部 SIFT 内点），请结合橙色虚线核对局部条带/组织细节。"
            if verified_kind == "global_ncc"
            else f"本地几何算法确证（{matcher_name}，关系={h.get('relation')}，内点={h.get('inliers')}），建议核对原图分组标签以确认是否为正常同源或不当复用。"
        )
        reason = rev["reason"] if (rev and rev["reason"]) else default_reason
        ua = unit_info_map.get(a_uid, {})
        ub = unit_info_map.get(b_uid, {})
        records.append(
            {
                "id": rec_id,
                "kind": "inter_ncc" if verified_kind == "global_ncc" else "inter_verified",
                "verified_kind": verified_kind,
                "scope": str(h.get("scope") or ("same_fig" if h.get("same_fig") else "cross_fig")),
                "verdict": verdict,
                "verified": verified_kind != "global_ncc",
                "score_pct": float(h.get("score_pct", 0.0)),
                "dino_sim": float(h.get("dino_sim", 0.0)),
                "a_uid": a_uid,
                "b_uid": b_uid,
                "a_fig": str(h.get("a_fig") or ua.get("fig_id", "")),
                "b_fig": str(h.get("b_fig") or ub.get("fig_id", "")),
                "modality": str(ua.get("modality") or "other"),
                "relation": str(h.get("relation") or "overlap"),
                "matcher": matcher_name,
                "inliers": int(h.get("inliers", 0)),
                "inlier_ratio": float(h.get("inlier_ratio", 0.0)),
                "scale": float(h.get("scale", 1.0)),
                "angle": float(h.get("angle", 0.0)),
                "anisotropy": float(h.get("anisotropy", 1.0)),
                "reason": reason,
                "evidence_rel": ev_rel,
                "a_crop": ua.get("crop_rel", ""),
                "b_crop": ub.get("crop_rel", ""),
            }
        )

    for cm in dedup_doc.get("cm_hits", []):
        rec_id = validate_safe_id(cm.get("id"), "cm_hit.id")
        uid = validate_safe_id(cm.get("uid"), "cm_hit.uid")
        ev_rel = (
            _resolve_asset(cm.get("evidence_rel"), d_base, "evidence", "cm_hit.evidence_rel")
            if cm.get("evidence_rel")
            else None
        )
        rev = _match_review(rec_id, uid, uid, is_cm=True)
        verdict = rev["verdict"] if rev else "needs_check"
        reason = rev["reason"] if (rev and rev["reason"]) else (
            f"本地图内 Copy-Move 检出（{cm.get('method')}，局部块 NCC={float(cm.get('patch_ncc', 0))*100:.1f}%），请直接核对顶部 1:1 放大对比与差值热图。"
        )
        u_info = unit_info_map.get(uid, {})
        records.append(
            {
                "id": rec_id,
                "kind": "copymove",
                "scope": "intra_unit",
                "verdict": verdict,
                "verified": True,
                "score_pct": float(cm.get("score_pct", 0.0)),
                "dino_sim": float(cm.get("patch_ncc", 0.0)),
                "a_uid": uid,
                "b_uid": uid,
                "a_fig": str(cm.get("fig_id") or u_info.get("fig_id", "")),
                "b_fig": str(cm.get("fig_id") or u_info.get("fig_id", "")),
                "modality": str(cm.get("modality") or u_info.get("modality", "other")),
                "method": str(cm.get("method") or "sift_pixel_cm"),
                "cluster": int(cm.get("cluster", 0)),
                "area": int(cm.get("area", 0)),
                "patch_ncc": float(cm.get("patch_ncc", 0.0)),
                "reason": reason,
                "evidence_rel": ev_rel,
                "a_crop": u_info.get("crop_rel", ""),
                "b_crop": u_info.get("crop_rel", ""),
            }
        )

    for v in dedup_doc.get("visual_candidates", []):
        rec_id = validate_safe_id(v.get("id"), "visual_candidate.id")
        a_uid = validate_safe_id(v.get("a_uid"), "visual_candidate.a_uid")
        b_uid = validate_safe_id(v.get("b_uid"), "visual_candidate.b_uid")
        ua = unit_info_map.get(a_uid, {})
        ub = unit_info_map.get(b_uid, {})
        mod_a = str(ua.get("modality") or "other")
        mod_b = str(ub.get("modality") or "other")
        records.append(
            {
                "id": rec_id,
                "kind": "visual_candidate",
                "scope": str(v.get("scope") or ("same_fig" if v.get("same_fig") else "cross_fig")),
                "verdict": "visual_only",
                "verified": False,
                "score_pct": float(v.get("score_pct", 0.0)),
                "dino_sim": float(v.get("dino_sim", 0.0)),
                "a_uid": a_uid,
                "b_uid": b_uid,
                "a_fig": str(v.get("a_fig") or ua.get("fig_id", "")),
                "b_fig": str(v.get("b_fig") or ub.get("fig_id", "")),
                "modality": mod_a if mod_a == mod_b else f"{mod_a}↔{mod_b}",
                "reason": "仅在 DINOv2 全局视觉特征上达到该相似度阈值，未通过局部 SIFT/仿射几何或像素自相关验证（调低阈值时供人工排雷）。",
                "evidence_rel": None,
                "a_crop": ua.get("crop_rel", ""),
                "b_crop": ub.get("crop_rel", ""),
            }
        )

    v_order = {"high_risk": 0, "needs_check": 1, "normal_homologous": 2, "false_positive": 3, "visual_only": 4}
    records.sort(key=lambda r: (v_order.get(r["verdict"], 9), -r["score_pct"]))

    unit_alerts: Dict[str, Dict[str, Any]] = {}
    prio = {"high_risk": 3, "needs_check": 2, "normal_homologous": 1}
    for r in records:
        if r["verdict"] not in prio:
            continue
        for uid in (r["a_uid"], r["b_uid"]):
            cur = unit_alerts.get(uid)
            if cur is None or prio[r["verdict"]] > prio[cur["verdict"]]:
                unit_alerts[uid] = {
                    "verdict": r["verdict"],
                    "record_id": r["id"],
                    "score_pct": r["score_pct"],
                }

    report_title = title or "SCI 学术图像切分对照与查重审查报告"
    payload = {
        "schema_version": "1.0",
        "title": report_title,
        "generated_at": dedup_doc.get("generated_at", ""),
        "total_figures": len(figures_out),
        "total_units": int(dedup_doc.get("total_units", len(unit_info_map))),
        "total_pairs_checked": int(dedup_doc.get("total_pairs_checked", 0)),
        "thresholds": dedup_doc.get("thresholds", [50, 60, 70, 80, 90, 95, 99]),
        "total_pairs_above": dedup_doc.get("total_pairs_above", {}),
        "figures": figures_out,
        "unit_alerts": unit_alerts,
        "records": records,
    }

    tpl_path = Path(__file__).resolve().parent / "templates" / "report.html"
    if not tpl_path.is_file():
        raise ExitError(f"HTML 模板文件缺失: {tpl_path}", code=1)
    template = tpl_path.read_text(encoding="utf-8")
    rendered = template.replace("__REPORT_TITLE__", html.escape(report_title, quote=True))
    rendered = rendered.replace("__REPORT_JSON__", _safe_json_for_script(payload))

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_file, rendered)
    return {
        "out_html": str(out_file),
        "bundled_assets": need_bundle,
        "total_figures": len(figures_out),
        "total_records": len(records),
    }
