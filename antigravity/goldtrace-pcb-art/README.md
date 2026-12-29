# GoldTrace PCB Art Studio Plugin (Antigravity v2.1.0 / Studio 4.13.1)

自包含的 Antigravity 原生 PCB 艺术板插件，与独立版（v0.4.8）和 Codex 插件版（v0.4.8）共享同一套 **`Studio 4.13.1`** 核心引擎，运行在独立本地端口 **`http://127.0.0.1:8782`**。

## v2.1.0 主要升级
- **全版本功能对齐**：共享 `Studio 4.13.1` 引擎，同步纯 `FILL` 无缝 0-DRC 立创 `.epro` 导出、文字/图案旋转 `artRotate`、低分辨率/缩略图上传告警、以及 `WORK_BADGE` 自动转向与同步旋转保护框（`focus_rect` / `ink_zones`）。
- **可折叠外置 API / 本地提线面板**：默认保持界面清爽收起，点击展开即可 100% 使用独立版同款多平台自定义 API（ModelScope / NVIDIA NIM / HF ZeroGPU / Gemini API / OpenAI 兼容）、网页会员直连和内置本地提线。
- **双通道原生 AI 提线**：默认使用内置 `image-generator`（Nano Banana），可选 `browser` 子代理调用 `https://gemini.google.com/app` 并自动清理右下角孤立星标水印。
- **跨端口只读升级兼容**：可读取 `8781`（Studio `4.12.2` / `4.12.3` / `4.13.0` / `4.13.1`）工程链接并只读复制到 `8782` 新副本继续编辑。
- **可移植安装**：`mcp_config.json` 使用通用 `python` 命令，无个人路径硬编码，附带一键安装器 `安装Antigravity插件.cmd`。

## 安装与目录
双击 `安装Antigravity插件.cmd` 即可自动安装到 `%USERPROFILE%\.gemini\config\plugins\goldtrace-pcb-art`，并准备 `%LOCALAPPDATA%\GoldTrace\venv` 环境。
