---
name: pcb-art
description: Use when the user asks to turn 1 or 2 illustrations into a double-sided PCB art board (彩印沉金、白板黑线 OSP、阻焊字符+沉金、异形PCB、立创EDA .epro 工程、Gerber 包) using the built-in GoldTrace PCB Art Studio v2.1.0 / Studio 4.13.1 plugin. Supports dual-channel AI lineart (default built-in Nano Banana image-generator, or optional browser Gemini via gemini.google.com with automatic corner watermark stripping), shaped-board focus fitting with thin-web reinforcement, character keep-zone protection, lineart-locked cel_duo/halftone/hatching shading, and mandatory goldtrace_review visual inspection.
---

# GoldTrace PCB Art Studio v2.1.0（Antigravity 自包含插件 · Studio 4.13.1）

本插件运行在独立端口 **`http://127.0.0.1:8782`**（`GOLDTRACE_PLUGIN_MODE=antigravity`），默认折叠「可选：外置 API / 本地提线」面板（展开即可使用与独立版一致的多平台 API / 网页直连 / 本地提线）；对旧版 `8781`（Studio `4.13.1`–`4.13.1`）及其他历史端口保持只读兼容与副本升级。

- 插件根目录：`%USERPROFILE%\.gemini\config\plugins\goldtrace-pcb-art`
- 本地工作室地址：`http://127.0.0.1:8782/`
- MCP 工具前缀：`goldtrace_studio`（若刚更新插件尚未加载 MCP 工具，可直接用 `python -B goldtrace.py call <tool_name>` 通过标准输入传 JSON 参数调用同名工具）

---

## 一、双通道 AI 提线策略（无需任何外置提线服务 / Key）

### 通道 A（默认主力）：Antigravity 内置 `image-generator`（Nano Banana）
零配置、无登录态、无右下角水印，可正反面**并行**委派 `image-generator`：
- **输入**：原画绝对路径。
- **提示词原则（简短、克制、像素级 1:1 对位）**：
  > Redraw the exact anime character/scene from `<ABS_IMAGE_PATH>` as clean, pure black `#000000` anime genga ink lineart on a pure white `#FFFFFF` background, preserving the exact pose, framing, aspect ratio, face, eyes/eyelashes, hair strands, garment/armor folds, and handheld props 1:1 with zero drift or cropping. Draw crisp, unbroken, delicate black ink lines (tapered hair tips, clean chains/scrollwork, open breathable spacing). Omit gradients, grey washes, shading fills, sparks/smoke, textures, and border frames.
- **已有成品黑白线稿**：直接把该面原图路径同时作为 `front_path` 和 `lineart_path`，跳过重绘。

### 通道 B（可选浏览器通道）：`browser` 子代理调用 `https://gemini.google.com/app`
当用户**明确要求用浏览器里的 Gemini 生成线稿**，或想对比两个模型线稿效果时使用：
1. 将原画拷贝到当前会话沙箱上传目录：
   `<Artifact Directory Path>/browser_sandbox/uploads/<single_segment_filename>`（仅单层文件名）。
2. 委派 `browser` 子代理（默认 `Model="flash"`）：
   - 打开 `https://gemini.google.com/app`；若遇到 Google 登录页，暂停并提示用户在内置浏览器面板完成一次登录后，再通过 `send_message` 续跑同一标签页。
   - 上传 `<single_segment_filename>`，发送上述 1:1 纯白底黑线清稿提示词。
   - 等待生成完成并下载原尺寸图片到浏览器下载目录，返回下载路径。
3. **自动水印清理 + 弹性配准**：
   把下载的线稿直接交给 `goldtrace_create` / `goldtrace_apply`——后端 `_codex_line_mask(..., strip_watermark=True)` 会自动调用 `source_guard.strip_corner_watermark()` 仅清除右下角 `8.5% × 8.5%` 区域内与主画面完全断开的孤立小水印（如 Gemini 四角星），再通过 `comb8` 弹性配准消除细微漂移。

---

## 二、审图与 Agent 驱动参数决策（异形 · 人物 · 阴影 · 分层）

收到原画后，**先用 `read_file` 查看每一张原图**，主动判断以下参数，无需让用户手动框选：

1. **人物保护与焦点框（`front_focus_rect` / `back_focus_rect` & `front_zones` / `back_zones`）**
   - `focus_rect`：`[x0, y0, x1, y1]`（未旋转、未镜像原图左上角归一化到 `0..1`），框住人物脸部与核心五官。传入后：
     - `shape_fit.py` 自动加权提升该区域权重，并将其内芯强制并入保护掩膜，防止 `circle_badge`、`torii_gate`、`gothic_arch`、`work_badge` 等板型的挂孔/槽口/拱顶切到脸。
     - `region_polish.py` 自动将该区域设为无阴影禁区，保证面部光洁。
   - `zones`（每面最多 12 个）：
     - `{"kind": "keep", "rect": [...]}`：眼睛、手指、表情等关键区，同时锁定无阴影与保护线条。
     - `{"kind": "contour", "rect": [...]}`：自然外轮廓易偏移区域（如手部/发梢）。
     - `{"kind": "simplify", "rect": [...]}`：重复密集装饰内线，适度精简避免糊团。
2. **异形板适配（`board_shape`）**
   支持 13 种板型：`rounded_rect`、`auto_silhouette`、`popout_frame`、`torii_gate`、`gothic_arch`、`circle_badge`、`standee`、`arknights_pass`、`work_badge`、`portrait_frame`、`open_frame`、`chamfer_card`、`custom_mask`（配 `shape_mask_path`）。
   - 异形轮廓统一经过 `_reinforce_thin_webs()` 细颈加固（自动补强 `< 2.6 mm` 脆弱连接桥并保持镂空窗有效）。
   - `lanyard_ear: true` 可为异形板自动添加顶部挂绳耳与 `3.2 mm` 钻孔。
   - 双孔工牌（`work_badge`）自动评估顺时针旋转 90° 收益并同步旋转 `focus_rect` 与 `ink_zones`。
3. **无彩印阴影（`shading_mode` + `shading_strength` 0–100）**
   - **`cel_duo`（无彩印板默认推荐）**：赛璐璐阶梯影，**线稿封闭区锁影**（不跨黑线溢色），中阶阴影走阻焊盖铜浮雕，深阶阴影走清晰矢量丝印。
   - `four_tone`：四阶分色（盖铜 + 网点 + 少量沉金高光）。
   - `halftone`：整圆 45° 漫画网点（已升级为线稿锁影 + 高强度深部铜浮雕托底）。
   - `hatching`：单向 `+45°` 平行斜排线（已升级为线稿锁影）。
   - `none`：纯线稿无阴影。
4. **多层工艺增强（分层）**
   - **彩印沉金 SSR**（`mode="color"`）：支持 `enable_copper_emboss: true`（35µm 铜浮雕底纹）+ 可选生成语义局部烫金掩膜传入 `front_spot_gold_path` / `back_spot_gold_path`（王冠、武器、饰品等大片金属沉金）。
   - **无彩印阻焊/字符板**（`mode="osp"` / `mode="enig"`，配 `mask_color` / `silk_color`）：可选生成语义白/彩填色掩膜传入 `front_silk_mask_path` / `back_silk_mask_path`。
   - 单图自动正背同稿（镜像）；双图按顺序独立正背面（自动 `contain` + `0.8 mm` 留边，并在双孔工牌上自动判断是否顺时针旋转 90°）。

---

## 三、标准执行流程（MCP 工具链）

1. **检查/启动工作室**：调用 `goldtrace_status`，确认返回 `http://127.0.0.1:8782/` 与 `version: "4.13.1"`。
2. **复用预检（仅完全同图同工艺时）**：若确认此前用同一组原文件、顺序和工艺做完且本次无重绘/改参数需求，先调一次 `goldtrace_reuse`；命中则直接复用母稿并跳过出图。
3. **逐面出线稿**：用通道 A（默认）或通道 B（用户指定浏览器 Gemini）生成 1:1 白底黑线稿，并用 `read_file` 目视确认五官、手指、衣纹连续无崩坏。
4. **一次性创建工程**：调用 `goldtrace_create`：
   - 必填：`front_path`、`lineart_path`
   - 双图增加：`back_path`、`back_lineart_path`
   - 可选：`mode`（`osp` / `enig` / `color`）、`board_shape`、`mask_color`、`silk_color`、`shading_mode`、`shading_strength`、`lanyard_ear`、`enable_copper_emboss`、`front_focus_rect`、`back_focus_rect`、`front_zones`、`back_zones`、`front_spot_gold_path`、`back_spot_gold_path`、`front_silk_mask_path`、`back_silk_mask_path`、`shape_mask_path`。
5. **旧工程/已有链接修稿**：
   - 先用 `goldtrace_source` 取全幅原图。
   - 双图按「先正面 → 再用返回的新 `back` 链接导入背面」顺序调 `goldtrace_apply`（绝不要写回旧背面链接）。
   - `8781`（Studio `4.13.1`–`4.13.1`）等旧端口链接会自动只读升级复制到 `8782`（`4.13.1`）新副本。
6. **强制目视校样**：调用 `goldtrace_review`（一次读取正反面 `proof_layers` 中全部原尺寸 PNG）：
   - 逐项核对 `detail`（局部放大对比原画/重绘/校正）、`lines`（断线/缺笔）、`overlay`（五官/手指/细饰叠色对位）或 `auto`。
   - 核对 `frame_clearance`、`board_clearance` 和 `checks`；局部检查不等于嘉立创官方 DRC 通过。
   - 若仅发现明确且有限的彩印金线偏移（且 `alignment.remaining > 0`），按需调 `goldtrace_align` 追加少量纠偏点后再次 `goldtrace_review`。
7. **交付结果**：给出同一最终工程、同一 `revision` 的「正面编辑」和「背面编辑」可点击链接（`http://127.0.0.1:8782/?session=...&view=top|bottom&revision=...`），提示可在工作室中使用图文旋转 `artRotate`、保存 `.gtpcb`，或导出纯层无缝 `.epro` 到立创 EDA 专业版手动运行官方 DRC 后再下单；导入低分辨率或缩略图时工作室会弹窗并在预检中提示「原图分辨率检查」。

### CLI 兜底调用（MCP 工具尚未刷新时）
```powershell
Set-Location "$env:USERPROFILE\.gemini\config\plugins\goldtrace-pcb-art"
'{}' | python -B goldtrace.py call goldtrace_status
```
其余工具（`goldtrace_create`、`goldtrace_review` 等）同样通过 UTF-8 stdin 传 JSON 参数给 `python -B goldtrace.py call <tool_name>`。

---

## 四、硬性边界
- 未经用户明确授权，绝不自动上传工程到外部平台或下单。
- 绝不通过关闭检查、放宽 DRC 规则或删除用户要求的金框来掩盖间距告警。
- 不修改或关闭用户可能同时在 `8781` 运行的独立版 Studio `4.13.1`。
