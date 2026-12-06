# SCI图片查重技能（`sci-image-dedup`）

Windows + macOS 双平台通用、跨任意 AI Agent（Claude Code / Codex / OpenCode / Antigravity 及独立命令行）的 **SCI 学术论文图片查重与篡改检测技能**。

面向单篇论文投稿前自查、审稿复核与多文件“池子模式”交叉查重，支持 PDF、PNG、JPEG、多帧 TIFF、BMP、WEBP、SVG 与目录批量输入。

## 核心特性

1. **开场自检 + 安全显式安装（Step 0）**
   - 任何 Agent 启动技能后先执行只读自检 `doctor --json`，自动核查 Python 依赖（支持多 Python 环境回退探测）与两个本地轻量模型（`EMBO/panel_detection` ~64 MB、`DINOv2-small` ~88 MB）。
   - 未经用户确认绝不静默联网下载；执行 `setup` 时强制仅走 `https://` 并对 EMBO `.pt` 权重执行流式 **SHA-256 + 精确字节数** 双重校验。
2. **三段式像素级贴边最小实验单元切分**
   - `EMBO/panel_detection` 本地粗拆 Panel（含小图与低覆盖网格整图回退） → 严格 **1 Panel 1 调用** 多模态视觉精切 → **白缝 + 0 px 零缝三级像素锁边**（白底稀疏外边保护 `>60%`、完整黑框 `>72%` 锁定、紧贴零缝 LAB 色差+法向梯度峰值与行列中位传导）。
   - 覆盖荧光显微镜、病理切片（H&E / IHC）、SEM / TEM、Western Blot、凝胶电泳、活体成像（PET-CT / IVIS）与流式细胞散点图，自动过滤统计柱状/折线图与纯白漂移框。
3. **纯离线全变体图间查重 + 双路图内 Copy-Move**
   - 硬性纯离线（`HF_HUB_OFFLINE=1`）：`DINOv2-small`（0° + 90° 流式编码）粗筛 + 角标/流式框线屏蔽掩码。
   - **三路图间精排**：常规 + 显式水平镜像 SIFT、`384×384` 正方形归一化 SIFT + 完整仿射 `Affine2D`（抗 ≥2× 非等比例压扁拉伸 + 旋转）、离线 8 姿态 `CLAHE + Sobel 梯度幅值 NCC`（专救低纹理 WB / 凝胶 / 活体成像）。
   - **双路图内 Copy-Move**：高纹理 `sift_pixel_cm` + Western Blot 泳道自相关 `wb_lane_ncc`，证据图顶部内置 **1:1 无框源/目标并排放大 + 逐像素差值热图 `|Src - Dst|`**。
4. **零 CDN 双选项卡离线交互 HTML 报告**
   - **选项卡 1「大 Figure 切分对照」**：按 Figure 切换，左栏原图叠加矢量 SVG 切分框与编号，右栏棋盘格底衬小图网格，单击任一侧双向黄色锁定高亮并自动滚动居中。
   - **选项卡 2「相似度查重比对」**：单对聚焦左右翻页（按钮 / 窗口化跳页条 / 键盘 `←` `→`）、`50% / 60% / 70% / 80% / 90% / 95% / 99%` 快捷挡位 + 精细滑块自由切换，每对下方并排展示两张小图各自所在的大 Figure 整图并高亮定位。

## 目录结构

```text
skills/sci-image-dedup/
├── SKILL.md                         # 跨平台、跨任意 Agent 技能主指令
├── references/
│   ├── panel-split-prompt.md        # 1-Panel-1-Call 视觉精切提示词（含防视觉注入声明）
│   ├── review-rubric.md             # 证据图四档学术诚信终审规范
│   └── cli-contract.md              # 全 8 个 CLI 子命令与退出码速查
└── scripts/
    ├── sci_dedup.py                 # 统一跨平台 CLI 入口
    ├── io_utils.py                  # UTF-8 原子写、中文路径安全 I/O、路径穿越与设备名防线
    ├── setup_env.py                 # doctor 自检 + SHA-256 校验 setup 安装
    ├── extract.py                   # PDF / SVG / 多帧 TIFF / 图片池子解包
    ├── panelize.py                  # EMBO YOLOv10x Panel 检测与低覆盖回退
    ├── vlm_split.py                 # 可选外部 OpenRouter / Gemini API 后端
    ├── yolo_propose.py              # 可选本地专用小模型初切与编号复核预览图生成
    ├── snap_crop.py                 # 白缝 + 零缝三级像素锁边
    ├── dedup.py                     # 纯离线查重编排器
    ├── dedup_matchers.py            # 三路图间精排算法
    ├── dedup_cm.py                  # 双路图内 Copy-Move 算法
    ├── evidence.py                  # 图间与 1:1 差值 Copy-Move 证据图渲染
    ├── report.py                    # 跨目录打包搬运与防 XSS 报告生成
    └── templates/report.html        # 双选项卡零 CDN 离线交互前端
```

## 快速安装

### 1. 克隆本仓库
```bash
git clone https://github.com/wsxwj123/sci-image-check.skill.git
cd sci-image-check.skill
```

### 2. 安装 Python 依赖（Python 3.10+）
```bash
pip install opencv-python numpy pillow torch timm ultralytics PyMuPDF
```

### 3. 安装到你的 AI Agent 技能目录

- **macOS / Linux**（软链一份源码，支持 Claude Code / Codex / OpenCode / Antigravity）：
  ```bash
  mkdir -p "$HOME/.agents/skills" "$HOME/.claude/skills" "$HOME/.gemini/config/skills"
  ln -sfn "$PWD/skills/sci-image-dedup" "$HOME/.agents/skills/sci-image-dedup"
  ln -sfn "$PWD/skills/sci-image-dedup" "$HOME/.claude/skills/sci-image-dedup"
  ln -sfn "$PWD/skills/sci-image-dedup" "$HOME/.gemini/config/skills/sci-image-dedup"
  ```
- **Windows PowerShell**（无需管理员权限，创建目录联接 Junction 或直接复制）：
  ```powershell
  New-Item -ItemType Directory -Force "$env:USERPROFILE\.agents\skills" | Out-Null
  New-Item -ItemType Junction -Path "$env:USERPROFILE\.agents\skills\sci-image-dedup" -Target "$PWD\skills\sci-image-dedup"
  ```

### 4. 自检与安装小模型
```bash
python skills/sci-image-dedup/scripts/sci_dedup.py doctor
# 若提示缺少小模型，经确认后执行一次安装（自动校验 SHA-256）：
python skills/sci-image-dedup/scripts/sci_dedup.py setup --only all
```

### 5. 可选：下载专用子图切分小模型（加速路径 C）
如需开启 `yolo-propose` 本地 0.3 秒/图初切 + 编号红框预览复核，可从本仓库 Releases 下载专用权重（38.7 MB）：
- **Release 页面**：https://github.com/wsxwj123/sci-image-check.skill/releases/tag/v1.1.0-subpanel-model
- **模型直链**：https://github.com/wsxwj123/sci-image-check.skill/releases/download/v1.1.0-subpanel-model/subpanel_yolo11m_v1.pt
- **SHA-256**：`8b926c99c4627800997afed69b26ea5836298abc6f2a06d7d2b05e512977af36`

```bash
python skills/sci-image-dedup/scripts/sci_dedup.py yolo-propose \
  --manifest ./out/manifest.json \
  --model ./subpanel_yolo11m_v1.pt \
  --sha256 8b926c99c4627800997afed69b26ea5836298abc6f2a06d7d2b05e512977af36 \
  --out-dir ./out
```

安装完成后，在任意支持 Agent Skills 的工具中直接说“帮我查一下这篇 PDF / 这几张论文图片有没有重复或造假”，即可自动触发全流程并交付离线 `report.html`。

## 独立命令行用法

完整 8 个子命令参数详见 [cli-contract.md](skills/sci-image-dedup/references/cli-contract.md)。核心流水线：

```bash
python skills/sci-image-dedup/scripts/sci_dedup.py extract paper.pdf --out-dir ./out
python skills/sci-image-dedup/scripts/sci_dedup.py panelize --manifest ./out/manifest.json --out-dir ./out
# 由任意多模态 Agent 按 panel-split-prompt.md 生成 ./out/raw_boxes.json（或调用 vlm-split）
python skills/sci-image-dedup/scripts/sci_dedup.py snap-crop --panels ./out/panels.json --boxes ./out/raw_boxes.json --out-dir ./out
python skills/sci-image-dedup/scripts/sci_dedup.py dedup --units ./out/units.json --out-dir ./out
# 可选：由多模态 Agent 审阅 ./out/evidence/*.jpg 生成 ./out/reviews.json
python skills/sci-image-dedup/scripts/sci_dedup.py report --units ./out/units.json --dedup ./out/dedup_results.json --out ./out/report.html
```

## License

MIT License. 引用的本地 Panel 检测权重遵循其上游许可协议（`EMBO/panel_detection`, CC-BY-4.0）。
