# GoldTrace · AI 艺术 PCB 工作室（v0.4.8 / Studio 4.13.1）

同一套 **`Studio 4.13.1`** 核心引擎，提供**三种下载形态（两个插件版 + 一个独立版）**，核心制板能力完全对齐：

## 下载选择（v0.4.8）

| 版本 | 适合谁 | 一键入口 | 提线方式 | 下载链接 |
| --- | --- | --- | --- | --- |
| **独立软件版** | 不想装任何 AI 客户端，双击直接用 | `启动GoldTrace.cmd` | **多平台云端 API** + 网页会员直连 | [GoldTrace-Standalone-0.4.8.zip](https://github.com/changzhiqiang07-stack/GoldTrace/releases/download/v0.4.8/GoldTrace-Standalone-0.4.8.zip) |
| **Codex 插件版** | 使用 Windows 版 Codex 对话制板（优化升级自 `0.4.6`） | `安装插件.cmd` | **Codex 内置 `image_gen`** + 可展开云端 API | [GoldTrace-Codex-0.4.8.zip](https://github.com/changzhiqiang07-stack/GoldTrace/releases/download/v0.4.8/GoldTrace-Codex-0.4.8.zip) |
| **Antigravity 插件版** | 使用 Antigravity 对话制板（v2.1.0） | `安装Antigravity插件.cmd` | **Nano Banana / 浏览器 Gemini（自动去角标）** + 可展开云端 API | [GoldTrace-Antigravity-0.4.8.zip](https://github.com/changzhiqiang07-stack/GoldTrace/releases/download/v0.4.8/GoldTrace-Antigravity-0.4.8.zip) |

全部安装包与校验值见 [Releases v0.4.8](https://github.com/changzhiqiang07-stack/GoldTrace/releases/tag/v0.4.8) · [SHA256SUMS.txt](SHA256SUMS.txt) · [安装和使用说明](安装说明.md)。

> [!IMPORTANT]
> **使用建议（必读）**
> - **板型建议**：目前人物剪影、立牌、破框、立绘越框等自动异形效果仍不够稳定，**不推荐使用**；推荐优先使用**规则方形板型**（圆角卡 / 切角横卡等，或导入现成的 Gerber / GKO 轮廓）。
> - **阴影建议**：无彩印黑白阴影（`cel_duo` / 四阶分色 / 漫画网点 / 45° 斜排线）目前效果不佳，**不推荐使用**；无彩印板建议保持默认「无阴影」纯线稿，想要明暗层次请直接选用**彩印沉金**工艺。
> - **提线建议**：内置本地算法提线质量有限，**不推荐使用**；独立版强烈建议配置**云端 API**（ModelScope / NVIDIA NIM / Gemini API / OpenAI 兼容 API）或网页会员直连，插件版直接使用 Codex / Antigravity 原生 AI 提线。

## 三版本功能对齐清单（Studio 4.13.1）

| 功能 | 独立版 `0.4.8` | Codex 插件版 `0.4.8` | Antigravity 插件版 `2.1.0` | 状态 / 建议 |
| --- | :---: | :---: | :---: | --- |
| 规则方形板（圆角卡 / 切角横卡）+ 彩印沉金 / 纯线稿白板黑线 | ✅ | ✅ | ✅ | **✅ 推荐主力** |
| 云端 API 提线（ModelScope / NVIDIA NIM / HF ZeroGPU / Gemini / OpenAI 兼容）+ 网页直连 | ✅ 默认展开 | ✅ 默认折叠可展开 | ✅ 默认折叠可展开 | **✅ 推荐** |
| AI 原生提线 + 自动角标清理（`strip_corner_watermark`） | — | Codex `image_gen` | Nano Banana / 浏览器 Gemini | **✅ 推荐** |
| 彩印沉金 35µm 铜浮雕 + 局部烫金 / 字符掩膜 | ✅ | ✅ | ✅ | ✅ 可用 |
| 文字 / 图案旋转角度 **`artRotate`**（`-180°..180°` + 快捷方向） | ✅ | ✅ | ✅ | ✅ 可用 |
| 嘉立创 EDA `.epro` 纯层无缝导出（0 横切缝、0 `copperThickness1oz` 重叠报错） | ✅ | ✅ | ✅ | ✅ 可用 |
| 低分辨率 / `_square1200` 缩略图导入提醒 + 预检常驻告警 | ✅ | ✅ | ✅ | ✅ 可用 |
| 自动异形板（人物剪影 / 立牌 / 破框 / 立绘越框等） | ⚠️ | ⚠️ | ⚠️ | **⚠️ 实验性 / 暂不推荐** |
| 无彩印黑白阴影（`cel_duo` / 四阶分色 / 网点 / 斜排线） | ⚠️ | ⚠️ | ⚠️ | **⚠️ 实验性 / 暂不推荐** |
| 内置本地算法提线 | ⚠️ | ⚠️ | ⚠️ | **⚠️ 不推荐（建议走 API）** |
| 本地端口 | `8781` | `8781` | `8782`（只读升级 `8781` 副本） | — |

## 仓库源码结构

- `plugins/goldtrace/studio/`：三版本共用的唯一规范 **`Studio 4.13.1`** 后端与前端源码
- `plugins/goldtrace/`：Codex 插件入口（`goldtrace.py`、`runtime.py`、`skills/goldtrace-pcb/SKILL.md`）
- `antigravity/`：Antigravity 插件覆盖层（`goldtrace-pcb-art/`）与一键安装器（`install_antigravity.py`、`安装Antigravity插件.cmd`）
- `启动GoldTrace.cmd`、`安装插件.cmd`、`打开制板项目.cmd`、`install.py`：独立版与 Codex 版启动/安装脚本
- `build_releases.py`：从统一源码打包全部 3 个发行 ZIP 并执行密钥/隐私/缓存审计
