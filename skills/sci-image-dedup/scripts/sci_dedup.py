#!/usr/bin/env python3
"""Unified cross-platform CLI for sci-image-dedup skill (Windows + macOS)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

# Ensure sibling modules in scripts/ are importable regardless of cwd
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from io_utils import ExitError, configure_console_utf8, parse_bool, sanitize_text


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sci_dedup.py",
        description="SCI 学术论文图像切分、查重、Copy-Move 检测与离线报告工具链（Windows / macOS 通用）",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. doctor
    p_doc = sub.add_parser("doctor", help="开场只读自检：检测依赖与本地小模型就位状态")
    p_doc.add_argument("--embo-model", default=None, help="显式指定 EMBO 权重路径")
    p_doc.add_argument("--model-dir", default=None, help="显式指定模型目录")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 格式输出")

    # 2. setup
    p_set = sub.add_parser("setup", help="显式安装本地小模型（EMBO SHA-256 校验 + DINOv2 缓存）")
    p_set.add_argument("--model-dir", default=None, help="安装目标目录（默认 ~/.cache/sci-image-dedup/models）")
    p_set.add_argument("--only", default="all", help="all | embo | dinov2")
    p_set.add_argument("--force", action="store_true", help="强制重新下载校验")
    p_set.add_argument("--timeout", type=int, default=120, help="单次网络超时秒数（默认 120）")
    p_set.add_argument("--dry-run", action="store_true", help="不联网，仅输出下载计划 JSON")

    # 3. extract
    p_ext = sub.add_parser("extract", help="解析多格式论文/图片（PDF/PNG/JPG/TIFF/SVG/目录）")
    p_ext.add_argument("inputs", nargs="+", help="1 个或多个输入文件或目录（支持池子模式）")
    p_ext.add_argument("--out-dir", required=True, help="输出工作目录")
    p_ext.add_argument("--dpi", type=int, default=300, help="PDF 渲染与 SVG 光栅化 DPI（72..600）")
    p_ext.add_argument("--min-size", type=int, default=120, help="PDF 嵌入图最小边长过滤（>=16）")
    p_ext.add_argument("--pdf-mode", default="auto", help="auto | embedded | render")

    # 4. panelize
    p_pan = sub.add_parser("panelize", help="使用本地 EMBO 权重拆出独立 Panel（含重叠合并与低覆盖回退）")
    p_pan.add_argument("--manifest", required=True, help="extract 产出的 manifest.json")
    p_pan.add_argument("--out-dir", required=True, help="输出目录")
    p_pan.add_argument("--embo-model", default=None, help="显式指定 EMBO 权重路径")
    p_pan.add_argument("--model-dir", default=None, help="显式指定模型目录")
    p_pan.add_argument("--conf", type=float, default=0.25, help="置信度阈值 (0, 1]")
    p_pan.add_argument("--merge-iou", type=float, default=0.30, help="重叠合并 IoU 阈值 [0, 1]")
    p_pan.add_argument("--small-max-side", type=int, default=1200, help="小图整图回退边长阈值 (>=16)")
    p_pan.add_argument("--min-coverage", type=float, default=0.70, help="低覆盖整图回退阈值 [0, 1]")

    # 5. vlm-split
    p_vlm = sub.add_parser("vlm-split", help="可选外部视觉 API 1-Panel-1-Call 粗切后端")
    p_vlm.add_argument("--panels", required=True, help="panels.json 路径")
    p_vlm.add_argument("--out", required=True, help="输出 raw_boxes.json 路径")
    p_vlm.add_argument("--provider", default="openrouter", help="openrouter | gemini")
    p_vlm.add_argument("--model", default=None, help="模型 ID（可选）")
    p_vlm.add_argument("--base-url", default=None, help="覆盖 API 端点（仅限 https://）")
    p_vlm.add_argument("--timeout", type=int, default=60, help="超时秒数 (>0)")
    p_vlm.add_argument("--max-retries", type=int, default=2, help="可重试错误最大重试次数 (>=0)")
    p_vlm.add_argument("--dry-run", action="store_true", help="不联网不验 Key，输出调用计划")

    # 5b. yolo-propose (optional local sub-panel YOLO fast proposal + numbered review preview)
    p_yp = sub.add_parser(
        "yolo-propose",
        help="可选本地专用小模型初切：快速产出带编号红框预览图与 raw_boxes.json，供多模态大模型一眼复核纠偏",
    )
    p_yp.add_argument("--manifest", required=True, help="extract 产出的 manifest.json")
    p_yp.add_argument("--model", required=True, help="本地子图检测 YOLO 权重路径（如 subpanel_yolo11m_v1.pt）")
    p_yp.add_argument("--out-dir", required=True, help="输出工作目录（与 extract 共用）")
    p_yp.add_argument("--sha256", default=None, help="可选：权重 SHA-256 校验值")
    p_yp.add_argument("--conf", type=float, default=0.25, help="置信度阈值 (0, 1]（默认 0.25）")
    p_yp.add_argument("--imgsz", type=int, default=1024, help="推理尺寸（默认 1024）")
    p_yp.add_argument("--nms-iou", type=float, default=0.65, help="去重 NMS IoU 阈值 [0, 1]")
    p_yp.add_argument("--min-side", type=int, default=18, help="最小单元边长像素（>=8）")

    # 6. snap-crop
    p_snp = sub.add_parser("snap-crop", help="白缝 + 零缝三级像素锁边并裁出最小实验单元")
    p_snp.add_argument("--panels", required=True, help="panels.json 路径")
    p_snp.add_argument("--boxes", required=True, help="raw_boxes.json 路径")
    p_snp.add_argument("--out-dir", required=True, help="输出目录")
    p_snp.add_argument("--skip-charts", default="true", help="是否跳过纯统计图表 true|false")
    p_snp.add_argument("--nms-iou", type=float, default=0.65, help="去重 NMS IoU 阈值 [0, 1]")
    p_snp.add_argument("--min-side", type=int, default=15, help="最小单元边长像素 (>=1)")

    # 7. dedup
    p_ded = sub.add_parser("dedup", help="本地缓存优先三路图间查重 + 双路图内 Copy-Move 检测")
    p_ded.add_argument("--units", required=True, help="units.json 路径")
    p_ded.add_argument("--out-dir", required=True, help="输出目录")
    p_ded.add_argument("--dino-thr", type=float, default=0.50, help="视觉候选统计最低阈值 [0, 1]")
    p_ded.add_argument("--top-k", type=int, default=15, help="大库每单元精排近邻上限 (>=1)")
    p_ded.add_argument("--min-inliers", type=int, default=12, help="SIFT/仿射最小内点数 (>=4)")
    p_ded.add_argument("--max-visual-candidates", type=int, default=500, help="分层视觉候选上限 (>=0)")
    p_ded.add_argument("--mask-corners", default="true", help="屏蔽角标与流式框线 true|false")
    p_ded.add_argument("--enable-copymove", default="true", help="启用图内 Copy-Move 检测 true|false")

    # 8. report
    p_rep = sub.add_parser("report", help="生成双选项卡零 CDN 离线交互报告 report.html")
    p_rep.add_argument("--units", required=True, help="units.json 路径")
    p_rep.add_argument("--dedup", required=True, help="dedup_results.json 路径")
    p_rep.add_argument("--reviews", default=None, help="可选多模态终审 reviews.json 路径")
    p_rep.add_argument("--out", required=True, help="输出 report.html 路径")
    p_rep.add_argument("--title", default=None, help="自定义报告标题")
    p_rep.add_argument("--open", action="store_true", dest="open_browser", help="生成后自动在系统默认浏览器中打开报告")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    configure_console_utf8()
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        cmd = args.command
        if cmd == "doctor":
            from setup_env import build_doctor_report, format_doctor_human

            rep = build_doctor_report(embo_model=args.embo_model, model_dir=args.model_dir)
            if args.as_json:
                print(json.dumps(rep, ensure_ascii=False, indent=2))
            else:
                print(format_doctor_human(rep))
            return 0

        if cmd == "setup":
            from setup_env import run_setup

            res = run_setup(
                model_dir=args.model_dir,
                only=args.only,
                force=args.force,
                timeout=args.timeout,
                dry_run=args.dry_run,
            )
            if args.dry_run:
                print(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                print(f"setup 完成（目录: {res['model_dir']}）：" + "；".join(res.get("installed", [])))
            return 0

        if cmd == "extract":
            from extract import run_extract

            res = run_extract(
                inputs=args.inputs,
                out_dir=args.out_dir,
                dpi=args.dpi,
                min_size=args.min_size,
                pdf_mode=args.pdf_mode,
            )
            print(f"extract 完成：共提取 {len(res['figures'])} 张大 Figure -> {Path(args.out_dir) / 'manifest.json'}")
            return 0

        if cmd == "panelize":
            from panelize import run_panelize

            res = run_panelize(
                manifest_path=args.manifest,
                out_dir=args.out_dir,
                embo_model=args.embo_model,
                model_dir=args.model_dir,
                conf=args.conf,
                merge_iou=args.merge_iou,
                small_max_side=args.small_max_side,
                min_coverage=args.min_coverage,
            )
            tot_p = sum(len(f["panels"]) for f in res["figures"])
            print(f"panelize 完成：{len(res['figures'])} 张 Figure 共拆出 {tot_p} 个 Panel -> {Path(args.out_dir) / 'panels.json'}")
            return 0

        if cmd == "vlm-split":
            from vlm_split import run_vlm_split

            res = run_vlm_split(
                panels_path=args.panels,
                out_path=args.out,
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
                timeout=args.timeout,
                max_retries=args.max_retries,
                dry_run=args.dry_run,
            )
            if args.dry_run:
                print(f"vlm-split dry-run 完成：{res['panel_count']} 个 Panel 计划已写入 {args.out}")
            else:
                tot_b = sum(len(p["boxes"]) for p in res["panels"])
                print(f"vlm-split 完成：{len(res['panels'])} 个 Panel 共识别 {tot_b} 个粗框 -> {args.out}")
            return 0

        if cmd == "yolo-propose":
            from yolo_propose import run_yolo_propose

            res = run_yolo_propose(
                manifest_path=args.manifest,
                model_path=args.model,
                out_dir=args.out_dir,
                expected_sha256=args.sha256,
                conf=args.conf,
                imgsz=args.imgsz,
                nms_iou=args.nms_iou,
                min_side=args.min_side,
            )
            print(
                f"yolo-propose 完成：{res['figure_count']} 张 Figure 共初切 {res['total_boxes']} 框 → "
                f"{res['raw_boxes_json']}（复核预览图: {len(res['previews'])} 张位于 proposals/）"
            )
            return 0

        if cmd == "snap-crop":
            from snap_crop import run_snap_crop

            res = run_snap_crop(
                panels_path=args.panels,
                boxes_path=args.boxes,
                out_dir=args.out_dir,
                skip_charts=parse_bool(args.skip_charts, "--skip-charts"),
                nms_iou=args.nms_iou,
                min_side=args.min_side,
            )
            st = res["stats"]
            print(
                f"snap-crop 完成：输入 {st['input_boxes']} 框 → 保留 {st['kept_units']} 最小单元"
                f"（过滤 图表={st['skipped_chart']} 过小={st['skipped_small']} 空白={st['skipped_blank']} NMS={st['skipped_nms']}）"
                f" -> {Path(args.out_dir) / 'units.json'}"
            )
            return 0

        if cmd == "dedup":
            from dedup import run_dedup

            res = run_dedup(
                units_path=args.units,
                out_dir=args.out_dir,
                dino_thr=args.dino_thr,
                top_k=args.top_k,
                min_inliers=args.min_inliers,
                max_visual_candidates=args.max_visual_candidates,
                mask_corners=parse_bool(args.mask_corners, "--mask-corners"),
                enable_copymove=parse_bool(args.enable_copymove, "--enable-copymove"),
            )
            print(
                f"dedup 完成：{res['total_units']} 单元（{res['total_pairs_checked']} 对）→ "
                f"图间几何命中 {len(res['inter_hits'])} 对，图内 Copy-Move {len(res['cm_hits'])} 处，"
                f"视觉候选 {len(res['visual_candidates'])} 条 -> {Path(args.out_dir) / 'dedup_results.json'}"
            )
            return 0

        if cmd == "report":
            from report import run_report

            res = run_report(
                units_path=args.units,
                dedup_path=args.dedup,
                out_path=args.out,
                reviews_path=args.reviews,
                title=args.title,
            )
            print(
                f"report 完成：{res['total_figures']} 张 Figure / {res['total_records']} 条记录 -> {res['out_html']}"
                + ("（已自动打包独立 _assets）" if res["bundled_assets"] else "")
            )
            if args.open_browser:
                import webbrowser

                uri = Path(res["out_html"]).resolve().as_uri()
                try:
                    opened = webbrowser.open(uri)
                    if opened:
                        print(f"已在默认浏览器中打开报告: {uri}")
                    else:
                        print(f"[提示] 未能自动唤起浏览器，请手动打开: {res['out_html']}", file=sys.stderr)
                except Exception as exc:
                    print(f"[提示] 自动打开浏览器失败（{sanitize_text(str(exc))}），请手动打开: {res['out_html']}", file=sys.stderr)
            return 0

        raise ExitError(f"未知子命令: {cmd}", code=2)

    except ExitError as exc:
        print(f"[错误] {sanitize_text(exc.message)}", file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        print("[中断] 用户已取消操作", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[内部异常] {sanitize_text(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
