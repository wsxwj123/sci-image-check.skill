"""Cross-platform I/O, path safety, UTF-8 atomic writes, and image utilities."""

from __future__ import annotations

import datetime
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence
from urllib.parse import urlsplit, urlunsplit

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}
ALLOWED_REPORT_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
PIL_MAX_PIXELS = 300_000_000
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_URL_CRED_RE = re.compile(r"(https?://)([^/\s@]+)@", re.IGNORECASE)


class ExitError(Exception):
    """Structured CLI error mapped to deterministic exit codes."""

    def __init__(self, message: str, code: int = 2) -> None:
        super().__init__(message)
        self.message = message
        self.code = int(code)


def configure_console_utf8() -> None:
    """Safely configure stdout/stderr to UTF-8 on Windows and macOS."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_bool(value: Any, name: str = "option") -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"true", "1", "yes", "y", "on"}:
        return True
    if s in {"false", "0", "no", "n", "off"}:
        return False
    raise ExitError(f"非法布尔参数 {name}={value!r}（仅支持 true/false/1/0/yes/no）", code=2)


def validate_safe_id(value: Any, field_name: str = "id") -> str:
    """Validate fig_id / panel_id / uid against path traversal & Windows device names."""
    if not isinstance(value, str) or not value:
        raise ExitError(f"非法标识符 {field_name}: 必须为非空字符串", code=2)
    if not SAFE_ID_RE.match(value):
        raise ExitError(f"非法标识符 {field_name}={value!r}: 仅允许字母数字及 ._-", code=2)
    if ".." in value or value.endswith("."):
        raise ExitError(f"非法标识符 {field_name}={value!r}: 禁止包含 '..' 或以 '.' 结尾", code=2)
    stem = value.split(".", 1)[0].upper()
    if stem in WIN_RESERVED_NAMES:
        raise ExitError(
            f"非法标识符 {field_name}={value!r}: 命中 Windows 保留设备名 {stem}", code=2
        )
    return value


def safe_join(base_dir: Path, *parts: str) -> Path:
    """Join path segments under base_dir and reject any directory traversal."""
    base_res = Path(base_dir).resolve()
    joined = base_res
    for p in parts:
        if not isinstance(p, str) or not p:
            raise ExitError("路径片段不能为空", code=2)
        if p.startswith(("/", "\\")) or _DRIVE_RE.match(p):
            raise ExitError(f"禁止绝对路径或盘符: {p!r}", code=2)
        segs = re.split(r"[/\\]+", p)
        if any(seg == ".." for seg in segs):
            raise ExitError(f"检测到路径穿越 '..': {p!r}", code=2)
        joined = joined.joinpath(*[s for s in segs if s and s != "."])
    target_res = joined.resolve()
    try:
        target_res.relative_to(base_res)
    except ValueError as exc:
        raise ExitError(f"路径越界拒绝访问: {target_res} 不在 {base_res} 内", code=2) from exc
    return target_res


def validate_rel_path(
    rel_value: Any,
    base_dir: Path,
    field_name: str = "path",
    allowed_exts: Optional[Sequence[str]] = None,
) -> tuple[str, Path]:
    """Validate a relative path read from input JSON; return (posix_rel, resolved_path)."""
    if not isinstance(rel_value, str) or not rel_value.strip():
        raise ExitError(f"非法相对路径字段 {field_name}: 必须为非空字符串", code=2)
    raw = rel_value.strip()
    low = raw.lower()
    if (
        "://" in raw
        or low.startswith(("javascript:", "data:", "file:", "vbscript:"))
        or _DRIVE_RE.match(raw)
        or _SCHEME_RE.match(raw)
    ):
        raise ExitError(f"字段 {field_name} 含非法协议或盘符: {raw!r}", code=2)
    if raw.startswith(("/", "\\")):
        raise ExitError(f"字段 {field_name} 不允许绝对路径: {raw!r}", code=2)
    segs = re.split(r"[/\\]+", raw)
    if any(seg == ".." for seg in segs):
        raise ExitError(f"字段 {field_name} 含非法穿越段 '..': {raw!r}", code=2)
    clean_segs = [s for s in segs if s and s != "."]
    if not clean_segs:
        raise ExitError(f"字段 {field_name} 路径为空: {raw!r}", code=2)
    for seg in clean_segs:
        if seg.endswith("."):
            raise ExitError(f"字段 {field_name} 路径段不能以 '.' 结尾: {raw!r}", code=2)
        if seg.split(".", 1)[0].upper() in WIN_RESERVED_NAMES:
            raise ExitError(f"字段 {field_name} 含 Windows 保留设备名: {raw!r}", code=2)

    base_res = Path(base_dir).resolve()
    resolved = base_res.joinpath(*clean_segs).resolve()
    try:
        resolved.relative_to(base_res)
    except ValueError as exc:
        raise ExitError(f"字段 {field_name} 越界逃逸出基准目录: {raw!r}", code=2) from exc

    if allowed_exts is not None:
        ext_set = {e.lower() for e in allowed_exts}
        if resolved.suffix.lower() not in ext_set:
            raise ExitError(
                f"字段 {field_name} 文件扩展名不在允许白名单 {sorted(ext_set)} 内: {raw!r}",
                code=2,
            )
    return "/".join(clean_segs), resolved


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write bytes via random temp file in same directory."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp_path = target.parent / tmp_name
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        raise


def atomic_write_text(target: Path, content: str) -> None:
    atomic_write_bytes(target, content.encode("utf-8"))


def atomic_write_json(target: Path, obj: Any, indent: int = 2) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=indent) + "\n"
    atomic_write_text(target, text)


def load_json_file(path: Path, label: str = "JSON") -> Any:
    p = Path(path)
    if not p.is_file():
        raise ExitError(f"{label} 文件不存在: {p}", code=2)
    try:
        raw = p.read_text(encoding="utf-8")
        return json.loads(raw)
    except UnicodeDecodeError as exc:
        raise ExitError(f"{label} 非有效 UTF-8 编码 ({p}): {exc}", code=2) from exc
    except json.JSONDecodeError as exc:
        raise ExitError(f"{label} 语法非法 ({p}): {exc}", code=2) from exc


def sanitize_text(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Strip credentials from URLs and mask any provided secret tokens."""
    out = _URL_CRED_RE.sub(r"\1***@", str(text))
    for sec in extra_secrets:
        if sec and len(sec) >= 4:
            out = out.replace(sec, "***")
    return out


def validate_https_url(url: str, name: str = "url") -> str:
    parts = urlsplit(url.strip())
    if parts.scheme.lower() != "https" or not parts.netloc:
        raise ExitError(f"参数 {name} 必须为合法 https:// 地址: {sanitize_text(url)}", code=2)
    return url.strip()


def mask_url_credentials(url: str) -> str:
    parts = urlsplit(url)
    if parts.username or parts.password:
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        return urlunsplit((parts.scheme, f"***@{host}", parts.path, parts.query, parts.fragment))
    return url


def read_image_bgr(path: Path):
    """Cross-platform (Windows non-ASCII path safe) BGR image reader."""
    import cv2
    import numpy as np

    p = Path(path)
    if not p.is_file():
        raise ExitError(f"图像文件不存在: {p}", code=2)
    raw = p.read_bytes()
    if not raw:
        raise ExitError(f"图像文件为空: {p}", code=2)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        # Fallback via Pillow (e.g. exotic TIFF/16-bit modes)
        from PIL import Image
        import io

        Image.MAX_IMAGE_PIXELS = PIL_MAX_PIXELS
        try:
            with Image.open(io.BytesIO(raw)) as pil_im:
                rgb = pil_im.convert("RGB")
                img = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ExitError(f"无法解码图像文件 {p}: {exc}", code=2) from exc
    return img


def write_image_bgr(path: Path, img_bgr, quality: int = 90) -> None:
    """Cross-platform (Windows non-ASCII path safe) atomic image writer."""
    import cv2

    p = Path(path)
    ext = p.suffix.lower() or ".png"
    params = []
    if ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext, img_bgr, params)
    if not ok:
        raise ExitError(f"图像编码失败: {p}", code=1)
    atomic_write_bytes(p, buf.tobytes())


def make_web_preview(img_bgr, max_side: int = 1600):
    import cv2

    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img_bgr
    scale = float(max_side) / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def configure_pil_limits() -> None:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = PIL_MAX_PIXELS
