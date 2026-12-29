# GoldTrace · 本机独立 AI 艺术 PCB 工作室（v0.4.7）

**Windows 本机独立运行的 PCB 艺术板制作软件（无需 Codex 或任何 AI 客户端）**。双击 `启动GoldTrace.cmd` 即可把一张或两张插画转换为可继续编辑的 PCB 艺术板，支持白板黑线 OSP、普通沉金、阻焊字符与彩印沉金，并可导出 Gerber 与嘉立创 EDA 专业版 `.epro` 工程；同时向下兼容可选的 Codex 插件模式。

本仓库同时提供**完整干净源码**与打包好的独立安装包：

**[下载 GoldTrace 0.4.7 独立安装包](https://github.com/changzhiqiang07-stack/GoldTrace/raw/main/GoldTrace-0.4.7.zip)**　·　[Releases v0.4.7](https://github.com/changzhiqiang07-stack/GoldTrace/releases/tag/v0.4.7)　·　[校验值](SHA256SUMS.txt)　·　[安装和使用说明](安装说明.md)

## 三步独立启动

1. 安装 Windows 64 位 Python 3.10 或更新版本，勾选 `Add Python to PATH`。
2. 克隆本仓库，或下载上面的 `GoldTrace-0.4.7.zip` 并解压到任意可写目录（保留 `.agents` 等隐藏目录）。
3. 双击 **`启动GoldTrace.cmd`**。首次运行会自动创建 `%LOCALAPPDATA%\GoldTrace\venv` 并安装依赖，启动后自动打开 `http://127.0.0.1:8781`。
   - 支持直接将图片（PNG / JPG / JPEG / WebP）或 `.gtpcb` 工程文件拖到 `启动GoldTrace.cmd` 上打开；
   - 支持命令行直接出板：`启动GoldTrace.cmd --cli 图片路径`。

## 多通道 AI 提线（支持自定义 API / 网页直连 / 本地免网）

在工作室右侧「**独立高精提线**」面板即可自由切换提线方式，所有云端出图都会在本机通过 `comb8` 与原图轮廓贴合：

| 通道 | 默认模型 / 说明 | 费用与配置 |
| --- | --- | --- |
| **魔搭 ModelScope** | `Qwen-Image-Edit-2511` | 国内直连免翻墙、免费额度，填入 Access Token |
| **NVIDIA NIM** | `FLUX.1-Kontext-Dev` | 免费高配额（40 次/分），填入 NVIDIA API Key |
| **Hugging Face ZeroGPU** | `FLUX.1-Kontext-Dev` | 可留空匿名试用，或填入免费 HF Token |
| **Google Gemini API** | `gemini-2.5-flash-image`（Nano Banana） | 可在「高级设置」自定义模型 ID（如新模型），填入 Gemini API Key |
| **OpenAI / 自定义兼容 API** | GPT Image / 任意 OpenAI 兼容中转站 | 支持自定义 **Base URL** 与**模型 ID**，填入对应 API Key |
| **网页会员直连（免 API 费）** | Gemini（Nano Banana）/ ChatGPT 网页版 | 一键复制提线提示词连同原图发给网页版，出图后回到工作室 `Ctrl+V` 粘贴/导入自动贴合 |
| **内置本地提线（免网免 Token）** | 内置本地算法 | 适合已有黑白线稿或简单平涂图直接提取 |

> 填写的 API Key / Token 仅保存在本机 `%USERPROFILE%\.goldtrace\lineart_providers.json`，不会随仓库或工程文件传播；`.cache/` 推理缓存、模型权重与个人 `.gtpcb` 工程也已通过 `.gitignore` 排除。

## v0.4.7 / Studio 4.12.3 核心特性与更新

- **彻底独立化 + 多平台自定义 API 提线**：不再依赖 Codex 客户端，支持 5 种云端 API（含自定义 Base URL 与模型 ID）、网页会员直连与内置本地提线。
- **文字 / 图案旋转角度**：图文与区域编辑器新增 `artRotate` 旋转角度滑块（`-180°` 至 `180°`）与 `0° 横排 / 90° 竖排 / -90° / 180°` 快捷方向按钮，实时预览并合并到当前面。
- **立创 EDA `.epro` 导出修复**：圆角矩形或带孔板在单图外框跨越板边/钻孔时，不再混放 `IMAGE` 与 `FILL` 或横切 5 段留缝，改为逐组件输出无缝 `FILL` 区域（保留嵌套实心小岛、板边与焊盘净距合规，彻底消除 `IMAGE` 外接矩形框引发的 `copperThickness1oz` 碰撞报错）；外框安全时仍保留单个原生三次贝塞尔 `IMAGE`。
- **双孔工牌自动转向修复**：按板面实际可见面积评估竖图在 `WORK_BADGE` 上的收益，自动顺时针旋转 90° 避开顶部挂孔并消除大面积侧边模糊留白。
- **低分辨率 / 缩略图导入提醒**：上传单图、批量双图或替换正背面图时，若检测到短边 `< 500 px`、长边 `< 720 px` 或 `_square1200` / `thumb` 等缩略图特征，自动弹出提示并在本地预检常驻告警。
- **无彩印阴影与线稿质量优化**：完善漫画网点（完整圆点防半圆裁切）、`+45°` 单向平行斜排线、四阶分色与人脸肤色保护；默认 `frame_style=none`（无金框），恢复完整 4× Real-ESRGAN 原稿预锐化并加入内存 LRU 缓存提速。
- **从旧版 `0.4.6` 平滑升级**：插件版本升至 `0.4.7`、工作室版本升至 `4.12.3`，并在环境检查中补上 `onnxruntime`。独立使用前请先关闭仍在后台运行的旧版 `4.12.2` 工作室窗口，再双击新版 `启动GoldTrace.cmd` 即可自动补装依赖并启动。

## 发图和导出

| 输入 | 默认行为 |
| --- | --- |
| 一张原画 | 正面和背面使用同一份图稿，背面随正面镜像 |
| 两张独立原画 | 第一张正面，第二张背面，同一块板 |
| 一张彩图和它的配套黑白稿 | 选择「导入线稿」导入配套黑白稿，可叠加「彩印沉金」 |
| 已有白底黑线稿 | 直接使用线稿 |

- **保存项目**：下载 `.gtpcb`，包含原图与全部可编辑参数。
- **下载嘉立创工程 .epro**：在立创 EDA 专业版手动导入，下单前请运行官方 DRC 并核对板框、槽孔、背面方向及工艺层。

## 可选：作为 Codex 插件安装与升级

如果你同时使用 Windows 版 Codex，也可在解压目录运行 **`启动GoldTrace.cmd --install-codex`** 将其注册为本地插件（详见 [安装说明.md](安装说明.md)）。

- 已安装旧版 `0.4.6` 插件的用户：请将新版 `GoldTrace-0.4.7.zip` **解压覆盖到原来的插件目录**，再运行 `启动GoldTrace.cmd --install-codex`，即可自动升级至 `0.4.7`（不会跳过）。

## 源码目录

- `plugins/goldtrace/studio/`：GoldTrace Studio 4.12.3 后端（`src/pcb_art/`，含多平台 API 提线 `standalone_lineart.py`）与前端（`web/`）源码
- `plugins/goldtrace/`：工作室运行器 `runtime.py` 与可选 Codex 插件入口、技能定义
- `PCB-Studio/`：可选制板工作区说明
- `启动GoldTrace.cmd`、`install.py`：独立一键启动器与可选插件安装脚本
