"""Multi-format figure extraction (PDF / PNG / JPG / TIFF / BMP / WEBP / SVG / dirs)."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

from io_utils import (
    ExitError,
    atomic_write_json,
    configure_pil_limits,
    make_web_preview,
    safe_join,
    utc_now_iso,
    write_image_bgr,
)

SUPPORTED_EXTS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".svg"
}
MAX_RENDER_PIXELS = 64_000_000


def _collect_inputs(inputs: Sequence[str]) -> List[Path]:
    collected: List[Path] = []
    for raw in inputs:
        p = Path(raw).expanduser()
        if not p.exists():
            raise ExitError(f"输入路径不存在: {raw}", code=2)
        if p.is_file():
            if p.suffix.lower() not in SUPPORTED_EXTS:
                raise ExitError(
                    f"不支持的文件格式: {p.name}（支持: {', '.join(sorted(SUPPORTED_EXTS))}）",
                    code=2,
                )
            collected.append(p.resolve())
        elif p.is_dir():
            dir_files: List[tuple[str, Path]] = []
            root = p.resolve()
            for cur_root, dirnames, filenames in os.walk(root, followlinks=False):
                # Skip hidden dirs and symlink dirs
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if not d.startswith(".") and not (Path(cur_root) / d).is_symlink()
                )
                for fn in sorted(filenames):
                    if fn.startswith("."):
                        continue
                    fp = Path(cur_root) / fn
                    if fp.is_symlink():
                        continue
                    if fp.suffix.lower() in SUPPORTED_EXTS:
                        rel_posix = fp.relative_to(root).as_posix()
                        dir_files.append((rel_posix, fp))
            dir_files.sort(key=lambda item: item[0])
            if not dir_files:
                raise ExitError(f"输入目录中未找到任何支持的图片或 PDF 文件: {raw}", code=2)
            collected.extend([fp for _, fp in dir_files])
        else:
            raise ExitError(f"输入路径既非文件也非目录: {raw}", code=2)

    if not collected:
        raise ExitError("未收集到任何有效输入文件", code=2)
    return collected


def _pixmap_to_bgr(pix):
    import cv2
    import fitz
    import numpy as np

    if pix.colorspace is None or pix.n - pix.alpha != 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.alpha and pix.n == 4:
        # PyMuPDF Pixmap stores premultiplied RGB with alpha; composite over pure white: C_out = C_premul + 255*(1 - a)
        rgb = arr[:, :, :3].astype(np.float32)
        alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
        comp = np.clip(rgb + 255.0 * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)
    if pix.n == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _render_pdf_page_bgr(page, dpi: int):
    rect = page.rect
    w_pt = max(1.0, float(rect.width))
    h_pt = max(1.0, float(rect.height))
    eff_dpi = float(dpi)
    est_px = (w_pt * eff_dpi / 72.0) * (h_pt * eff_dpi / 72.0)
    if est_px > MAX_RENDER_PIXELS:
        scale = (MAX_RENDER_PIXELS / est_px) ** 0.5
        eff_dpi = max(72.0, eff_dpi * scale)
    pix = page.get_pixmap(dpi=int(round(eff_dpi)), alpha=False)
    return _pixmap_to_bgr(pix)


def _stitch_pdf_page_strips(
    placed_imgs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Detect and losslessly stitch PDF Strip-Tiled images (e.g. Word/AI horizontal bands)."""
    import cv2
    import numpy as np

    if len(placed_imgs) <= 1:
        return placed_imgs

    # Union-Find over adjacent aligned strips on the same page
    n = len(placed_imgs)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    tol_pt = 2.5

    def _px_density(it: Dict[str, Any], axis: str) -> float:
        r = it["rect"]
        if axis == "x":
            return it["bgr"].shape[1] / max(1.0, r[2] - r[0])
        return it["bgr"].shape[0] / max(1.0, r[3] - r[1])

    for i in range(n):
        ax0, ay0, ax1, ay1 = placed_imgs[i]["rect"]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = placed_imgs[j]["rect"]
            # Vertical stack of horizontal strips: aligned x, truly adjacent non-overlapping y, consistent pixel density
            same_x = abs(ax0 - bx0) <= tol_pt and abs(ax1 - bx1) <= tol_pt
            touch_y = (
                (abs(ay1 - by0) <= tol_pt and ay0 < by0 - tol_pt and by1 > ay1 + tol_pt)
                or (abs(by1 - ay0) <= tol_pt and by0 < ay0 - tol_pt and ay1 > by1 + tol_pt)
            )
            # Horizontal stack of vertical strips: aligned y, truly adjacent non-overlapping x, consistent pixel density
            same_y = abs(ay0 - by0) <= tol_pt and abs(ay1 - by1) <= tol_pt
            touch_x = (
                (abs(ax1 - bx0) <= tol_pt and ax0 < bx0 - tol_pt and bx1 > ax1 + tol_pt)
                or (abs(bx1 - ax0) <= tol_pt and bx0 < ax0 - tol_pt and ax1 > bx1 + tol_pt)
            )
            if same_x and touch_y:
                dx_a, dx_b = _px_density(placed_imgs[i], "x"), _px_density(placed_imgs[j], "x")
                if max(dx_a, dx_b) / max(1e-6, min(dx_a, dx_b)) <= 1.35:
                    union(i, j)
            elif same_y and touch_x:
                dy_a, dy_b = _px_density(placed_imgs[i], "y"), _px_density(placed_imgs[j], "y")
                if max(dy_a, dy_b) / max(1e-6, min(dy_a, dy_b)) <= 1.35:
                    union(i, j)

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for idx, item in enumerate(placed_imgs):
        groups.setdefault(find(idx), []).append(item)

    stitched_out: List[Dict[str, Any]] = []
    # Sort groups in reading order (top-to-bottom, left-to-right)
    ordered_groups = sorted(
        groups.values(),
        key=lambda g: (min(it["rect"][1] for it in g), min(it["rect"][0] for it in g)),
    )

    for grp in ordered_groups:
        if len(grp) == 1:
            stitched_out.append(grp[0])
            continue

        # Determine if purely vertical stack or horizontal stack or 2D grid
        xs0 = [it["rect"][0] for it in grp]
        ys0 = [it["rect"][1] for it in grp]
        x_span_var = max(xs0) - min(xs0)
        y_span_var = max(ys0) - min(ys0)

        if x_span_var <= tol_pt * 2:
            # Vertical stack of horizontal strips (bounded by MAX_RENDER_PIXELS)
            grp.sort(key=lambda it: it["rect"][1])
            target_w = max(it["bgr"].shape[1] for it in grp)
            est_h = sum(it["bgr"].shape[0] for it in grp)
            scale = (MAX_RENDER_PIXELS / float(max(1, target_w * est_h))) ** 0.5 if target_w * est_h > MAX_RENDER_PIXELS else 1.0
            out_w = max(1, int(round(target_w * scale)))
            aligned = []
            for it in grp:
                im = it["bgr"]
                out_h = max(1, int(round(im.shape[0] * scale)))
                if im.shape[1] != out_w or im.shape[0] != out_h:
                    im = cv2.resize(im, (out_w, out_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
                aligned.append(im)
            merged_bgr = np.vstack(aligned)
        elif y_span_var <= tol_pt * 2:
            # Horizontal stack of vertical strips (bounded by MAX_RENDER_PIXELS)
            grp.sort(key=lambda it: it["rect"][0])
            target_h = max(it["bgr"].shape[0] for it in grp)
            est_w = sum(it["bgr"].shape[1] for it in grp)
            scale = (MAX_RENDER_PIXELS / float(max(1, est_w * target_h))) ** 0.5 if est_w * target_h > MAX_RENDER_PIXELS else 1.0
            out_h = max(1, int(round(target_h * scale)))
            aligned = []
            for it in grp:
                im = it["bgr"]
                out_w = max(1, int(round(im.shape[1] * scale)))
                if im.shape[0] != out_h or im.shape[1] != out_w:
                    im = cv2.resize(im, (out_w, out_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
                aligned.append(im)
            merged_bgr = np.hstack(aligned)
        else:
            # General 2D tile assembly onto unified canvas proportional to PDF points (OOM & bounds guarded)
            min_x = min(it["rect"][0] for it in grp)
            min_y = min(it["rect"][1] for it in grp)
            max_x = max(it["rect"][2] for it in grp)
            max_y = max(it["rect"][3] for it in grp)
            scales = [
                it["bgr"].shape[1] / max(1.0, it["rect"][2] - it["rect"][0]) for it in grp
            ]
            px_per_pt = float(np.median(scales))
            cw = max(1, int(round((max_x - min_x) * px_per_pt)))
            ch = max(1, int(round((max_y - min_y) * px_per_pt)))
            if cw * ch > MAX_RENDER_PIXELS:
                down = (MAX_RENDER_PIXELS / float(cw * ch)) ** 0.5
                px_per_pt *= down
                cw = max(1, int(round((max_x - min_x) * px_per_pt)))
                ch = max(1, int(round((max_y - min_y) * px_per_pt)))
            merged_bgr = np.full((ch, cw, 3), 255, dtype=np.uint8)
            for it in grp:
                rx0 = max(0, min(cw - 1, int(round((it["rect"][0] - min_x) * px_per_pt))))
                ry0 = max(0, min(ch - 1, int(round((it["rect"][1] - min_y) * px_per_pt))))
                rx1 = max(rx0 + 1, min(cw, int(round((it["rect"][2] - min_x) * px_per_pt))))
                ry1 = max(ry0 + 1, min(ch, int(round((it["rect"][3] - min_y) * px_per_pt))))
                tw, th = rx1 - rx0, ry1 - ry0
                tile = cv2.resize(it["bgr"], (tw, th), interpolation=cv2.INTER_LINEAR)
                merged_bgr[ry0:ry1, rx0:rx1] = tile

        first = grp[0]
        stitched_out.append(
            {
                "bgr": merged_bgr,
                "rect": (
                    min(it["rect"][0] for it in grp),
                    min(it["rect"][1] for it in grp),
                    max(it["rect"][2] for it in grp),
                    max(it["rect"][3] for it in grp),
                ),
                "source_file": first["source_file"],
                "source_type": "pdf_embedded",
                "page": first["page"],
                "xref": first["xref"],
                "stitched_count": len(grp),
            }
        )

    return stitched_out


def _extract_pdf_with_fitz(
    pdf_path: Path, pdf_mode: str, dpi: int, min_size: int
) -> List[Dict[str, Any]]:
    import sys
    import fitz

    items: List[Dict[str, Any]] = []
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise ExitError(f"无法打开 PDF 文件 {pdf_path.name}: {exc}", code=2) from exc

    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1
            page_items: List[Dict[str, Any]] = []

            if pdf_mode in {"auto", "embedded"}:
                smask_map = {int(info[0]): (int(info[1]) if len(info) > 1 else 0) for info in page.get_images(full=True)}
                placed_infos = page.get_image_info(xrefs=True)
                raw_placed: List[Dict[str, Any]] = []
                page_seen_rects: set[tuple[int, int, int, int, int]] = set()

                for pinfo in placed_infos:
                    xref = int(pinfo.get("xref", 0))
                    if xref <= 0:
                        continue
                    bbox = pinfo.get("bbox")
                    if not bbox or len(bbox) != 4:
                        continue
                    rect_key = (
                        xref,
                        int(round(bbox[0])),
                        int(round(bbox[1])),
                        int(round(bbox[2])),
                        int(round(bbox[3])),
                    )
                    if rect_key in page_seen_rects:
                        continue
                    page_seen_rects.add(rect_key)
                    smask = smask_map.get(xref, 0)
                    try:
                        base_pix = fitz.Pixmap(doc, xref)
                        if smask > 0:
                            mask_pix = fitz.Pixmap(doc, smask)
                            if base_pix.width == mask_pix.width and base_pix.height == mask_pix.height:
                                if base_pix.colorspace is None or base_pix.n - base_pix.alpha != 3:
                                    base_pix = fitz.Pixmap(fitz.csRGB, base_pix)
                                base_pix = fitz.Pixmap(base_pix, mask_pix)
                        # Allow narrow strips (>= 32 px) before stitching; filter small non-stitched after
                        if min(base_pix.width, base_pix.height) < min(32, min_size):
                            continue
                        bgr = _pixmap_to_bgr(base_pix)
                        raw_placed.append(
                            {
                                "bgr": bgr,
                                "rect": (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                                "source_file": pdf_path.name,
                                "source_type": "pdf_embedded",
                                "page": page_num,
                                "xref": xref,
                                "stitched_count": 1,
                            }
                        )
                    except Exception as exc:
                        sys.stderr.write(
                            f"[warn] 跳过无法解码的 PDF 嵌入图 {pdf_path.name} p{page_num} xref={xref}: {exc}\n"
                        )
                        continue

                stitched = _stitch_pdf_page_strips(raw_placed)
                emb_idx = 0
                for st in stitched:
                    bgr = st["bgr"]
                    if min(bgr.shape[0], bgr.shape[1]) < min_size:
                        continue
                    # Do NOT deduplicate by xref across pages or distinct placements:
                    # reusing the same embedded XObject in two Figures is a primary duplication signal.
                    emb_idx += 1
                    suffix = f"p{page_num:02d}_fig{emb_idx:02d}" if st.get("stitched_count", 1) > 1 else f"p{page_num:02d}_emb{emb_idx:02d}"
                    page_items.append(
                        {
                            "bgr": bgr,
                            "title": f"{pdf_path.name} · {suffix}",
                            "source_file": pdf_path.name,
                            "source_type": "pdf_embedded",
                            "page": page_num,
                            "xref": st["xref"],
                        }
                    )

            if pdf_mode == "render" or (pdf_mode == "auto" and not page_items):
                bgr = _render_pdf_page_bgr(page, dpi=dpi)
                page_items.append(
                    {
                        "bgr": bgr,
                        "title": f"{pdf_path.name} · p{page_num:02d}_render",
                        "source_file": pdf_path.name,
                        "source_type": "pdf_render",
                        "page": page_num,
                        "xref": None,
                    }
                )
            items.extend(page_items)
    finally:
        doc.close()
    return items


def _extract_pdf_with_poppler(
    pdf_path: Path, pdf_mode: str, dpi: int, min_size: int
) -> List[Dict[str, Any]]:
    from io_utils import read_image_bgr

    abs_pdf = str(pdf_path.resolve())
    items: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="sci_dedup_pdf_") as td:
        td_path = Path(td)
        if pdf_mode in {"auto", "embedded"} and shutil.which("pdfimages"):
            prefix = str(td_path / "emb")
            res = subprocess.run(
                ["pdfimages", "-png", abs_pdf, prefix],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                check=False,
            )
            if res.returncode == 0:
                for idx, png in enumerate(sorted(td_path.glob("emb-*.png")), start=1):
                    bgr = read_image_bgr(png)
                    if min(bgr.shape[0], bgr.shape[1]) < min_size:
                        continue
                    items.append(
                        {
                            "bgr": bgr,
                            "title": f"{pdf_path.name} · emb{idx:02d}",
                            "source_file": pdf_path.name,
                            "source_type": "pdf_embedded",
                            "page": None,
                            "xref": None,
                        }
                    )

        if (pdf_mode == "render" or (pdf_mode == "auto" and not items)) and shutil.which("pdftoppm"):
            prefix = str(td_path / "page")
            res = subprocess.run(
                ["pdftoppm", "-png", "-r", str(dpi), abs_pdf, prefix],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                check=False,
            )
            if res.returncode != 0:
                raise ExitError(f"pdftoppm 渲染 PDF 失败: {res.stderr.strip()}", code=2)
            for idx, png in enumerate(sorted(td_path.glob("page-*.png")), start=1):
                bgr = read_image_bgr(png)
                items.append(
                    {
                        "bgr": bgr,
                        "title": f"{pdf_path.name} · p{idx:02d}_render",
                        "source_file": pdf_path.name,
                        "source_type": "pdf_render",
                        "page": idx,
                        "xref": None,
                    }
                )
    return items


def _extract_svg(svg_path: Path, dpi: int) -> List[Dict[str, Any]]:
    import cv2
    import numpy as np

    raw = svg_path.read_bytes()
    # Prefer cross-platform PyMuPDF native SVG rasterizer
    try:
        import fitz

        doc = fitz.open(stream=raw, filetype="svg")
        try:
            if len(doc) == 0:
                raise ExitError(f"SVG 文件无有效页面: {svg_path.name}", code=2)
            bgr = _render_pdf_page_bgr(doc[0], dpi=dpi)
            return [
                {
                    "bgr": bgr,
                    "title": svg_path.name,
                    "source_file": svg_path.name,
                    "source_type": "svg",
                    "page": 1,
                    "xref": None,
                }
            ]
        finally:
            doc.close()
    except ExitError:
        raise
    except Exception:
        pass

    # Secondary cross-platform fallback: cairosvg
    try:
        import cairosvg

        png_bytes = cairosvg.svg2png(bytestring=raw, dpi=dpi)
        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ExitError(f"cairosvg 光栅化 SVG 后无法解码: {svg_path.name}", code=2)
        return [
            {
                "bgr": bgr,
                "title": svg_path.name,
                "source_file": svg_path.name,
                "source_type": "svg",
                "page": 1,
                "xref": None,
            }
        ]
    except ExitError:
        raise
    except (ImportError, OSError) as exc:
        raise ExitError(
            f"无法解析 SVG ({svg_path.name})：PyMuPDF 与 cairosvg 均不可用 ({exc})。"
            "请安装 PyMuPDF 或 cairosvg。",
            code=2,
        ) from exc
    except Exception as exc:
        raise ExitError(f"SVG 文件损坏或无法光栅化 ({svg_path.name}): {exc}", code=2) from exc


def _extract_raster(img_path: Path) -> List[Dict[str, Any]]:
    import cv2
    import numpy as np
    from PIL import Image

    configure_pil_limits()
    raw = img_path.read_bytes()
    if not raw:
        raise ExitError(f"图像文件为空: {img_path.name}", code=2)

    ext = img_path.suffix.lower()
    if ext in {".tif", ".tiff"}:
        try:
            frames: List[Dict[str, Any]] = []
            with Image.open(io.BytesIO(raw)) as pil_im:
                n_frames = getattr(pil_im, "n_frames", 1)
                for idx in range(n_frames):
                    pil_im.seek(idx)
                    rgb = pil_im.convert("RGB")
                    bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
                    title = (
                        f"{img_path.name} · f{idx + 1:02d}"
                        if n_frames > 1
                        else img_path.name
                    )
                    frames.append(
                        {
                            "bgr": bgr,
                            "title": title,
                            "source_file": img_path.name,
                            "source_type": "tiff_frame" if n_frames > 1 else "image",
                            "page": idx + 1,
                            "xref": None,
                        }
                    )
            return frames
        except Exception as exc:
            raise ExitError(f"TIFF 文件损坏或无法解码 ({img_path.name}): {exc}", code=2) from exc

    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        try:
            with Image.open(io.BytesIO(raw)) as pil_im:
                bgr = cv2.cvtColor(np.array(pil_im.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ExitError(f"图像损坏或无法解码 ({img_path.name}): {exc}", code=2) from exc
    return [
        {
            "bgr": bgr,
            "title": img_path.name,
            "source_file": img_path.name,
            "source_type": "image",
            "page": 1,
            "xref": None,
        }
    ]


def run_extract(
    inputs: Sequence[str],
    out_dir: str,
    dpi: int = 300,
    min_size: int = 120,
    pdf_mode: str = "auto",
) -> Dict[str, Any]:
    if not inputs:
        raise ExitError("extract 至少需要 1 个输入文件或目录", code=2)
    if not (72 <= dpi <= 600):
        raise ExitError(f"非法 --dpi={dpi}（范围应为 72..600）", code=2)
    if min_size < 16:
        raise ExitError(f"非法 --min-size={min_size}（必须 >= 16）", code=2)
    if pdf_mode not in {"auto", "embedded", "render"}:
        raise ExitError(f"非法 --pdf-mode={pdf_mode!r}（仅支持 auto|embedded|render）", code=2)

    files = _collect_inputs(inputs)
    extracted: List[Dict[str, Any]] = []

    for fp in files:
        ext = fp.suffix.lower()
        if ext == ".pdf":
            try:
                import fitz  # noqa: F401
                has_fitz = True
            except (ImportError, OSError):
                has_fitz = False

            if has_fitz:
                extracted.extend(_extract_pdf_with_fitz(fp, pdf_mode, dpi, min_size))
            elif shutil.which("pdfimages") or shutil.which("pdftoppm"):
                extracted.extend(_extract_pdf_with_poppler(fp, pdf_mode, dpi, min_size))
            else:
                raise ExitError(
                    f"无法解析 PDF ({fp.name})：缺少 PyMuPDF (fitz) 且系统未安装 pdfimages/pdftoppm。"
                    "请安装 pip install PyMuPDF。",
                    code=2,
                )
        elif ext == ".svg":
            extracted.extend(_extract_svg(fp, dpi=dpi))
        else:
            extracted.extend(_extract_raster(fp))

    if not extracted:
        raise ExitError(
            f"未能提取到任何有效图像（pdf_mode={pdf_mode}, min_size={min_size}）",
            code=2,
        )

    out_root = Path(out_dir).expanduser().resolve()
    fig_dir = safe_join(out_root, "figures")
    web_dir = safe_join(out_root, "figures_web")
    fig_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)

    figures_meta: List[Dict[str, Any]] = []
    for idx, item in enumerate(extracted, start=1):
        fig_id = f"fig_{idx:03d}"
        bgr = item["bgr"]
        h, w = bgr.shape[:2]
        img_rel = f"figures/{fig_id}.png"
        web_rel = f"figures_web/{fig_id}_web.jpg"
        write_image_bgr(safe_join(out_root, img_rel), bgr)
        write_image_bgr(safe_join(out_root, web_rel), make_web_preview(bgr, 1600), quality=88)
        figures_meta.append(
            {
                "fig_id": fig_id,
                "title": item["title"],
                "source_file": item["source_file"],
                "source_type": item["source_type"],
                "page": item["page"],
                "xref": item["xref"],
                "width": int(w),
                "height": int(h),
                "image_rel": img_rel,
                "web_rel": web_rel,
            }
        )

    manifest = {
        "schema_version": "1.0",
        "generated_at": utc_now_iso(),
        "inputs": [Path(p).name for p in inputs],
        "figures": figures_meta,
    }
    atomic_write_json(safe_join(out_root, "manifest.json"), manifest)
    return manifest
