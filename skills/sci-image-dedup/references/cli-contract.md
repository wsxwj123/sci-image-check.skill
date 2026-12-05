# `sci_dedup.py` CLI 接口与退出码速查手册

统一入口（Windows PowerShell/cmd 与 macOS zsh 通用）：
```bash
python skills/sci-image-dedup/scripts/sci_dedup.py <subcommand> [options]
```

## 退出码契约
| 退出码 | 含义 |
| :--- | :--- |
| `0` | 执行成功（含 `doctor` 就绪或未就绪、`snap-crop` 0 单元、`dedup` 0/1 单元、`report` 0 命中空态） |
| `2` | 用户输入错误、参数越界、路径穿越/Windows 保留名、缺失依赖或本地模型/离线缓存、非法 JSON、缺失 API 密钥、非 `https://` 端点、API HTTP 400/401/403 |
| `3` | 外部网络故障、非 HTTPS 重定向、EMBO SHA-256/字节数校验失败、`vlm-split` 429/5xx/超时/部分失败 |
| `1` | 未预期内部异常 |

## 全局统一模型查找优先级（`doctor` / `panelize` / `setup` 一致）
1. `--embo-model <PATH>`（仅 `doctor`/`panelize`）
2. `--model-dir <DIR>`
3. 环境变量 `SCI_DEDUP_MODEL_DIR`
4. `<skill>/models/embo_panel_no_labels.pt`
5. `~/.cache/sci-image-dedup/models/embo_panel_no_labels.pt`（`setup` 默认落点）
6. 当前工作目录及向上最多 3 级父目录的 `models/embo_panel_no_labels.pt`

EMBO 固化安全校验值：
- 精确字节数：`64046523`
- SHA-256：`e47c3ff61de4307c4a58ae2b9cf4a1ce8b7a14fd8e42af288a414aa6df006721`

## 全 8 个子命令速查

1. **`doctor`**（只读自检，绝不联网）
   ```bash
   sci_dedup.py doctor [--embo-model PATH] [--model-dir DIR] [--json]
   ```
2. **`setup`**（显式下载小模型，EMBO 强校验 SHA-256 + DINOv2 官方缓存）
   ```bash
   sci_dedup.py setup [--model-dir DIR] [--only all|embo|dinov2] [--force] [--timeout 120] [--dry-run]
   ```
3. **`extract`**（多格式池子解包，支持 PDF/PNG/JPG/TIFF/BMP/WEBP/SVG/目录）
   ```bash
   sci_dedup.py extract <inputs...> --out-dir DIR [--dpi 300] [--min-size 120] [--pdf-mode auto|embedded|render]
   ```
4. **`panelize`**（EMBO Panel 检测 + 重叠合并 + 小图/低覆盖回退）
   ```bash
   sci_dedup.py panelize --manifest manifest.json --out-dir DIR [--embo-model PATH] [--model-dir DIR] [--conf 0.25] [--merge-iou 0.30] [--small-max-side 1200] [--min-coverage 0.70]
   ```
5. **`vlm-split`**（可选外部 OpenRouter/Gemini API 1-Panel-1-Call 后端）
   ```bash
   sci_dedup.py vlm-split --panels panels.json --out raw_boxes.json [--provider openrouter|gemini] [--model MODEL] [--base-url HTTPS_URL] [--timeout 60] [--max-retries 2] [--dry-run]
   ```
6. **`snap-crop`**（白缝 + 零缝三级像素锁边与裁切）
   ```bash
   sci_dedup.py snap-crop --panels panels.json --boxes raw_boxes.json --out-dir DIR [--skip-charts true|false] [--nms-iou 0.65] [--min-side 15]
   ```
7. **`dedup`**（本地缓存优先 `HF_HUB_OFFLINE=1`，三路图间精排 + 双路 Copy-Move）
   ```bash
   sci_dedup.py dedup --units units.json --out-dir DIR [--dino-thr 0.50] [--top-k 15] [--min-inliers 12] [--max-visual-candidates 500] [--mask-corners true|false] [--enable-copymove true|false]
   ```
8. **`report`**（双选项卡零 CDN 离线 HTML 报告，跨目录自动打包 `<stem>_assets/`，加 `--open` 自动用默认浏览器打开）
   ```bash
   sci_dedup.py report --units units.json --dedup dedup_results.json [--reviews reviews.json] --out report.html [--title TITLE] [--open]
   ```
