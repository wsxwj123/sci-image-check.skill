"""Environment doctor and supply-chain-verified model setup (stdlib top-level)."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import secrets
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from io_utils import ExitError, mask_url_credentials, sanitize_text

EMBO_FILENAME = "embo_panel_no_labels.pt"
EMBO_MODEL_URL = (
    "https://huggingface.co/EMBO/panel_detection/resolve/main/"
    "panel_detection_model_no_labels.pt"
)
EMBO_MODEL_SIZE = 64046523
EMBO_MODEL_SHA256 = (
    "e47c3ff61de4307c4a58ae2b9cf4a1ce8b7a14fd8e42af288a414aa6df006721"
)
DINOV2_MODEL_ID = "vit_small_patch14_dinov2.lvd142m"
DINOV2_REPO_DIR = "models--timm--vit_small_patch14_dinov2.lvd142m"

REQUIRED_MODULES = [
    ("cv2", True, "opencv-python"),
    ("numpy", True, "numpy"),
    ("PIL", True, "pillow"),
    ("torch", True, "torch"),
    ("timm", True, "timm"),
    ("ultralytics", True, "ultralytics"),
    ("fitz", True, "PyMuPDF"),
    ("cairosvg", False, "cairosvg"),
]


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject any downgrade redirect away from https://."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme.lower() != "https":
            raise ExitError(
                f"拒绝非 HTTPS 重定向目标: {mask_url_credentials(newurl)}", code=3
            )
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and urlsplit(newurl).netloc.lower() != urlsplit(req.full_url).netloc.lower():
            sensitive = {"authorization", "x-goog-api-key"}
            for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                for k in list(hdr_dict.keys()):
                    if k.lower() in sensitive:
                        hdr_dict.pop(k, None)
        return new_req


def skill_root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def default_cache_model_dir() -> Path:
    return Path.home() / ".cache" / "sci-image-dedup" / "models"


def resolve_setup_target_dir(model_dir: Optional[str] = None) -> Path:
    """Global priority for setup target dir: --model-dir > SCI_DEDUP_MODEL_DIR > ~/.cache/..."""
    if model_dir:
        return Path(model_dir).expanduser().resolve()
    env_dir = os.environ.get("SCI_DEDUP_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return default_cache_model_dir().resolve()


def resolve_embo_model(
    embo_model: Optional[str] = None,
    model_dir: Optional[str] = None,
) -> Tuple[Optional[Path], List[str]]:
    """Unified multi-level EMBO lookup shared by doctor and panelize.

    Priority:
      --embo-model > --model-dir > SCI_DEDUP_MODEL_DIR > <skill>/models/
      > ~/.cache/sci-image-dedup/models/
    (Never scans untrusted user working directories for pickle .pt files.)
    """
    candidates: List[Path] = []
    if embo_model:
        p = Path(embo_model).expanduser()
        candidates.append(p)
        searched = [str(p)]
        return (p.resolve() if p.is_file() else None), searched

    if model_dir:
        md = Path(model_dir).expanduser()
        candidates.append(md / EMBO_FILENAME)
        # When explicit --model-dir is provided, honor it as the primary lookup
        searched = [str(candidates[0])]
        return (candidates[0].resolve() if candidates[0].is_file() else None), searched

    env_dir = os.environ.get("SCI_DEDUP_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / EMBO_FILENAME)

    candidates.append(skill_root_dir() / "models" / EMBO_FILENAME)
    candidates.append(default_cache_model_dir() / EMBO_FILENAME)

    seen: set[str] = set()
    searched_list: List[str] = []
    for c in candidates:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        searched_list.append(key)
        if c.is_file() and c.stat().st_size > 0:
            return c.resolve(), searched_list
    return None, searched_list


def _hf_hub_cache_dirs() -> List[Path]:
    """Match huggingface_hub precedence: HF_HUB_CACHE > HF_HOME/hub > ~/.cache/huggingface/hub."""
    hf_hub = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub:
        return [Path(hf_hub).expanduser()]
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return [Path(hf_home).expanduser() / "hub"]
    return [Path.home() / ".cache" / "huggingface" / "hub"]


def find_dinov2_cache() -> Optional[Path]:
    """Verify non-empty DINOv2 snapshot weights (compatible with symlink-free Windows caches)."""
    for hub_dir in _hf_hub_cache_dirs():
        repo_dir = hub_dir / DINOV2_REPO_DIR
        snap_root = repo_dir / "snapshots"
        if not snap_root.is_dir():
            continue
        for snap in sorted(snap_root.iterdir()):
            if not snap.is_dir():
                continue
            for fname in ("model.safetensors", "pytorch_model.bin"):
                wf = snap / fname
                try:
                    if wf.is_file() and wf.stat().st_size > 1_000_000:
                        return wf.resolve()
                except OSError:
                    continue
    return None


def _proxy_configured() -> bool:
    return any(
        bool(os.environ.get(k, "").strip())
        for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")
    )


def _probe_modules() -> Tuple[Dict[str, Dict[str, Any]], str]:
    """Controlled real import probe (catches missing Windows DLLs via OSError)."""
    results: Dict[str, Dict[str, Any]] = {}
    device = "cpu"
    for mod_name, required, _pip_name in REQUIRED_MODULES:
        info: Dict[str, Any] = {"available": False, "required": required, "version": None}
        try:
            mod = importlib.import_module(mod_name)
            info["available"] = True
            ver = getattr(mod, "__version__", None)
            if mod_name == "fitz" and ver is None:
                doc_ver = getattr(mod, "version", None)
                if isinstance(doc_ver, (tuple, list)) and doc_ver:
                    ver = str(doc_ver[0])
            info["version"] = str(ver) if ver is not None else "unknown"
            if mod_name == "torch":
                try:
                    if hasattr(mod, "cuda") and mod.cuda.is_available():
                        device = "cuda"
                    elif (
                        hasattr(mod, "backends")
                        and hasattr(mod.backends, "mps")
                        and mod.backends.mps.is_available()
                    ):
                        device = "mps"
                except Exception:
                    device = "cpu"
        except (ImportError, OSError) as exc:
            info["available"] = False
            info["error"] = sanitize_text(str(exc))
        results[mod_name] = info
    return results, device


def build_doctor_report(
    embo_model: Optional[str] = None,
    model_dir: Optional[str] = None,
) -> Dict[str, Any]:
    modules, device = _probe_modules()
    embo_path, searched_paths = resolve_embo_model(
        embo_model=embo_model, model_dir=model_dir
    )
    dinov2_path = find_dinov2_cache()

    missing_modules = [
        m for m, req, _ in REQUIRED_MODULES if req and not modules[m]["available"]
    ]
    missing_models: List[str] = []
    if embo_path is None:
        missing_models.append("embo")
    if dinov2_path is None:
        missing_models.append("dinov2")

    hints: List[str] = []
    if missing_modules:
        pip_pkgs = [
            pip_name
            for mod_name, req, pip_name in REQUIRED_MODULES
            if req and mod_name in missing_modules
        ]
        hints.append(f"请先安装缺失依赖: pip install {' '.join(pip_pkgs)}")
    if missing_models:
        only_arg = "all" if len(missing_models) == 2 else missing_models[0]
        script_rel = "skills/sci-image-dedup/scripts/sci_dedup.py"
        extra = f" --model-dir \"{model_dir}\"" if model_dir else ""
        hints.append(
            f"请经用户确认后执行小模型安装: python {script_rel} setup --only {only_arg}{extra}"
        )

    ready = (len(missing_modules) == 0) and (len(missing_models) == 0)
    return {
        "schema_version": "1.0",
        "ready": ready,
        "os": platform.system(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "device": device,
        "modules": modules,
        "models": {
            "embo": {
                "found": embo_path is not None,
                "path": str(embo_path) if embo_path else None,
                "size_mb_approx": 64,
                "expected_sha256": EMBO_MODEL_SHA256,
                "searched_paths": searched_paths,
            },
            "dinov2": {
                "found": dinov2_path is not None,
                "model_id": DINOV2_MODEL_ID,
                "cache_path": str(dinov2_path) if dinov2_path else None,
                "size_mb_approx": 88,
            },
        },
        "missing_modules": missing_modules,
        "missing_models": missing_models,
        "install_hint": "；".join(hints),
        "api_keys_present": {
            "OPENROUTER_API_KEY": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
            "GEMINI_API_KEY": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        },
    }


def format_doctor_human(report: Dict[str, Any]) -> str:
    lines = [
        f"SCI 图像查重环境自检（OS={report['os']} · Python {report['python_version']} · 设备={report['device']}）",
        f"整体就绪状态: {'已就绪 (ready)' if report['ready'] else '未就绪（需安装缺失项）'}",
        "",
        "1. Python 核心依赖：",
    ]
    for mod_name, req, _ in REQUIRED_MODULES:
        m = report["modules"][mod_name]
        tag = "必需" if req else "可选"
        st = f"OK ({m['version']})" if m["available"] else "缺失"
        lines.append(f"   - {mod_name:<12} [{tag}]: {st}")
    lines.append("")
    lines.append("2. 本地小模型权重：")
    embo = report["models"]["embo"]
    dino = report["models"]["dinov2"]
    lines.append(
        f"   - EMBO Panel 检测 (~{embo['size_mb_approx']} MB): "
        + (f"就绪 ({embo['path']})" if embo["found"] else "缺失")
    )
    lines.append(
        f"   - DINOv2-small 特征 (~{dino['size_mb_approx']} MB): "
        + (f"就绪 ({dino['cache_path']})" if dino["found"] else "缺失")
    )
    if report["install_hint"]:
        lines.append("")
        lines.append(f"下一步建议：{report['install_hint']}")
    return "\n".join(lines)


def verify_embo_file(path: Path) -> Tuple[bool, str]:
    """Verify EMBO pickle weight size, Zip header, and SHA-256 before loading."""
    return _verify_embo_file(path)


def _verify_embo_file(path: Path) -> Tuple[bool, str]:
    if not path.is_file():
        return False, "文件不存在"
    size = path.stat().st_size
    if size != EMBO_MODEL_SIZE:
        return False, f"字节数不匹配（实测 {size}，期望 {EMBO_MODEL_SIZE}）"
    h = hashlib.sha256()
    with path.open("rb") as f:
        head = f.read(4)
        if head[:2] != b"PK":
            return False, "文件头非有效 PyTorch/Zip 归档"
        h.update(head)
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    if digest != EMBO_MODEL_SHA256:
        return False, f"SHA-256 校验不匹配（实测 {digest}，期望 {EMBO_MODEL_SHA256}）"
    return True, digest


def _download_embo_verified(dest: Path, timeout: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{dest.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp_path = dest.parent / tmp_name

    if urlsplit(EMBO_MODEL_URL).scheme.lower() != "https":
        raise ExitError("EMBO 下载地址必须为 https://", code=3)

    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    req = urllib.request.Request(
        EMBO_MODEL_URL,
        headers={"User-Agent": "sci-image-dedup/1.0"},
    )
    hasher = hashlib.sha256()
    total_bytes = 0
    first_chunk = b""

    try:
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status < 200 or status >= 300:
                raise ExitError(f"下载 EMBO 模型失败: HTTP {status}", code=3)
            final_url = resp.geturl()
            if urlsplit(final_url).scheme.lower() != "https":
                raise ExitError(
                    f"拒绝非 HTTPS 最终响应地址: {mask_url_credentials(final_url)}", code=3
                )
            with tmp_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    if not first_chunk:
                        first_chunk = chunk[:4]
                    out_f.write(chunk)
                    hasher.update(chunk)
                    total_bytes += len(chunk)

        if first_chunk[:2] != b"PK":
            raise ExitError("下载文件头非有效 PyTorch/Zip 归档，已删除临时文件", code=3)
        if total_bytes != EMBO_MODEL_SIZE:
            raise ExitError(
                f"下载字节数不匹配（实际 {total_bytes}，期望 {EMBO_MODEL_SIZE}），已删除临时文件",
                code=3,
            )
        digest = hasher.hexdigest()
        if digest != EMBO_MODEL_SHA256:
            raise ExitError(
                f"SHA-256 校验失败（实际 {digest}，期望 {EMBO_MODEL_SHA256}），拒绝安装并已删除临时文件",
                code=3,
            )
        os.replace(tmp_path, dest)
    except ExitError:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise ExitError(
            f"下载 EMBO 模型网络失败: {sanitize_text(str(exc))}。"
            "若处于受限网络，请配置 HTTPS_PROXY 后重试。",
            code=3,
        ) from exc


def run_setup(
    model_dir: Optional[str] = None,
    only: str = "all",
    force: bool = False,
    timeout: int = 120,
    dry_run: bool = False,
) -> Dict[str, Any]:
    if only not in {"all", "embo", "dinov2"}:
        raise ExitError(f"非法 --only 参数: {only!r}（仅支持 all|embo|dinov2）", code=2)
    if timeout <= 0:
        raise ExitError(f"非法 --timeout={timeout}（必须 > 0）", code=2)

    target_dir = resolve_setup_target_dir(model_dir)
    embo_dest = target_dir / EMBO_FILENAME
    embo_exists = embo_dest.is_file() and embo_dest.stat().st_size == EMBO_MODEL_SIZE
    dino_cached = find_dinov2_cache() is not None

    downloads: List[Dict[str, Any]] = []
    if only in {"all", "embo"}:
        downloads.append(
            {
                "name": "embo",
                "url": EMBO_MODEL_URL,
                "dest": str(embo_dest),
                "size_mb_approx": 64,
                "expected_size_bytes": EMBO_MODEL_SIZE,
                "expected_sha256": EMBO_MODEL_SHA256,
                "already_exists": embo_exists,
            }
        )
    if only in {"all", "dinov2"}:
        downloads.append(
            {
                "name": "dinov2",
                "model_id": DINOV2_MODEL_ID,
                "size_mb_approx": 88,
                "already_cached": dino_cached,
            }
        )

    plan = {
        "schema_version": "1.0",
        "dry_run": bool(dry_run),
        "only": only,
        "model_dir": str(target_dir),
        "proxy_configured": _proxy_configured(),
        "downloads": downloads,
    }
    if dry_run:
        return plan

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExitError(f"模型目录不可写 ({target_dir}): {exc}", code=2) from exc

    installed: List[str] = []
    if only in {"all", "embo"}:
        need_dl = force or not _verify_embo_file(embo_dest)[0]
        if need_dl:
            _download_embo_verified(embo_dest, timeout=timeout)
            installed.append(f"embo -> {embo_dest}")
        else:
            installed.append(f"embo (已就绪校验通过: {embo_dest})")

    if only in {"all", "dinov2"}:
        try:
            import timm
        except (ImportError, OSError) as exc:
            raise ExitError(
                f"下载 DINOv2 需要 timm 依赖，但导入失败: {sanitize_text(str(exc))}。"
                "请先安装 pip install timm torch",
                code=2,
            ) from exc

        if force or not find_dinov2_cache():
            old_hf_off = os.environ.pop("HF_HUB_OFFLINE", None)
            old_tr_off = os.environ.pop("TRANSFORMERS_OFFLINE", None)
            try:
                timm.create_model(DINOV2_MODEL_ID, pretrained=True, num_classes=0)
            except Exception as exc:
                raise ExitError(
                    f"下载 DINOv2 缓存失败: {sanitize_text(str(exc))}。"
                    "请检查网络或配置 HTTPS_PROXY 后重试。",
                    code=3,
                ) from exc
            finally:
                if old_hf_off is not None:
                    os.environ["HF_HUB_OFFLINE"] = old_hf_off
                if old_tr_off is not None:
                    os.environ["TRANSFORMERS_OFFLINE"] = old_tr_off

        cache_file = find_dinov2_cache()
        if cache_file is None:
            raise ExitError("DINOv2 下载后未检测到非空快照权重文件", code=3)
        installed.append(f"dinov2 -> {cache_file}")

    return {
        "schema_version": "1.0",
        "dry_run": False,
        "only": only,
        "model_dir": str(target_dir),
        "installed": installed,
    }
