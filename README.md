# GoldTrace · AI 艺术 PCB 工作室（v4.14.1）

**MIT 开源许可** · **Windows / macOS / Linux** · 全版本统一版本号 **`v4.14.1`**，提供**三种下载形态（独立版 + Codex 插件版 + Antigravity 插件版）**，核心制板能力完全对齐：

## 下载选择（v4.14.1）

| 版本 | 适合谁 | Windows / macOS·Linux 入口 | 提线方式 | 下载链接 |
| --- | --- | --- | --- | --- |
| **独立软件版** | 不想装任何 AI 客户端，双击或命令行直接用 | `启动GoldTrace.cmd` / `./start_goldtrace.sh` | **多平台云端 API** + 网页会员直连 | [GoldTrace-Standalone-4.14.1.zip](https://github.com/changzhiqiang07-stack/GoldTrace/releases/download/v4.14.1/GoldTrace-Standalone-4.14.1.zip) |
| **Codex 插件版** | 使用 Codex 对话制板 | `安装插件.cmd` / `./install_codex.sh` | **Codex 内置 `image_gen`** + 可展开云端 API | [GoldTrace-Codex-4.14.1.zip](https://github.com/changzhiqiang07-stack/GoldTrace/releases/download/v4.14.1/GoldTrace-Codex-4.14.1.zip) |
| **Antigravity 插件版** | 使用 Antigravity 对话制板 | `安装Antigravity插件.cmd` / `./install_antigravity.sh` | **Nano Banana / 浏览器 Gemini（自动去角标）** + 可展开云端 API | [GoldTrace-Antigravity-4.14.1.zip](https://github.com/changzhiqiang07-stack/GoldTrace/releases/download/v4.14.1/GoldTrace-Antigravity-4.14.1.zip) |

全部安装包与校验值见 [Releases v4.14.1](https://github.com/changzhiqiang07-stack/GoldTrace/releases/tag/v4.14.1) · [SHA256SUMS.txt](SHA256SUMS.txt) · [安装和使用说明](安装说明.md) · [MIT LICENSE](LICENSE)。

> [!IMPORTANT]
> **使用建议（必读）**
> - **板型建议**：目前人物剪影、立牌、破框、立绘越框等自动异形效果仍不够稳定，**不推荐使用**；推荐优先使用**规则方形板型**（圆角卡 / 切角横卡等，或导入现成的 Gerber / GKO 轮廓）。
> - **阴影建议**：无彩印黑白阴影（`cel_duo` / 四阶分色 / 漫画网点 / 45° 斜排线）目前效果不佳，**不推荐使用**；无彩印板建议保持默认「无阴影」纯线稿，想要明暗层次请直接选用**彩印沉金**工艺。
> - **提线建议**：内置本地算法提线质量有限，**不推荐使用**；独立版强烈建议配置**云端 API**（ModelScope / NVIDIA NIM / Gemini API / OpenAI 兼容 API）或网页会员直连，插件版直接使用 Codex / Antigravity 原生 AI 提线。

## v4.14.1 关键修复与改进

- **修复 CLI 导出后崩溃**：修正 `cli.py` 中不存在的 `eff_cfg.min_spacing_mm` → `eff_cfg.min_copper_spacing_mm`。
- **优化彩印大图 > 2 MB 压缩策略**：`print_ink.py:color_png()` 改为自适应量化档位探测，避免每次都线性重压 `(1 -> 2 -> 4 -> 6)` 多遍。
- **补齐自动化测试**：在 `plugins/goldtrace/studio/tests/` 新增 `pytest` 回归测试（CLI 出包、大图压缩次数、水印清理、`WORK_BADGE` 旋转保护框、`.epro` 校验、版本号一致性、缩略图提醒）。
- **统一版本号**：告别并行多套版本号，核心引擎、独立版、Codex 插件版与 Antigravity 插件版全部统一为 **`v4.14.1`**。
- **跨平台入口**：新增 `start_goldtrace.sh`、`install_codex.sh`、`open_studio_project.sh`、`antigravity/install_antigravity.sh`（macOS / Linux 均可直接运行），并跨平台适配 `install.py` 与 `install_antigravity.py`。
- **开源许可**：新增标准 **MIT License**（`LICENSE`），允许自由使用、修改与分发。

## 功能对齐清单（v4.14.1）

| 功能 | 独立版 | Codex 插件版 | Antigravity 插件版 | 状态 / 建议 |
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

## 开发与测试

```bash
cd plugins/goldtrace/studio
python3 -m pip install -e ".[test]"   # 或在已创建的 GoldTrace venv 中安装 pytest
pytest -v
```
