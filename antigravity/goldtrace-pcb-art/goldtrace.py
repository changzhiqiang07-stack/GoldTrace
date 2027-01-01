"""GoldTrace local MCP transport. The host owns image generation, the Studio owns PCB geometry."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from runtime import HOST, PORT, STUDIO_VERSION, URL, start_studio

MAX_FILE = 48 * 1024 * 1024
MAX_RESPONSE = 128 * 1024 * 1024
LEGACY_STUDIOS = {8774: ("4.7.0",), 8775: ("4.8.0",), 8776: ("4.9.0",), 8777: ("4.10.0",), 8778: ("4.11.0",), 8779: ("4.12.0",), 8780: ("4.12.1",), 8781: ("4.12.2", "4.12.3", "4.13.0", "4.13.1", "4.14.1", "4.14.1")}
DETAIL_PORTS = (8777, 8778, 8779, 8780, 8781, PORT)
PROOF_HINT_PORTS = (8776, *DETAIL_PORTS)
STUDIO_HOSTS = {f"{HOST}:{port}" for port in (PORT, *LEGACY_STUDIOS)}
MODES = ("osp", "enig", "color", "keep")
PROOF_LAYERS = ("auto", "detail", "lines", "overlay")
MAX_MOVES = 24
MAX_ZONES = 12
ZONE_KINDS = ("contour", "keep", "simplify")
FORMATS = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
           ".webp": "image/webp", ".bmp": "image/bmp"}


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties,
                            "required": required, "additionalProperties": False},
            "annotations": {"destructiveHint": False, "openWorldHint": False}}


def field(label: str) -> dict:
    return {"type": "string", "description": label, "minLength": 1}


LINK = field("GoldTrace 本机画稿链接，包含 session、view、revision。4.9 至 4.14 可附加 proof=lines 或 proof=overlay。")
INK = field("与该面原图对应的白底黑线母稿绝对路径。彩色画稿先由 Antigravity 内置图像生成（或可选浏览器 Gemini）逐面精绘。已有成品线稿可直接传该面原图路径。")
MODE = {"type": "string", "enum": list(MODES), "description": "osp 白板黑线，enig 白板金线，color 彩印沉金，keep 保留工艺。"}
ZONES = {
    "type": "array", "maxItems": MAX_ZONES,
    "description": "可选。默认自动保护。Antigravity 根据该面原画独立选区，不要求用户手动框选。"
                   "contour 核对自然外轮廓，keep 保护五官等关键线，simplify 适度简化密集装饰。"
                   "rect=[左,上,右,下]，以未旋转、未镜像原画左上角为原点，各轴归一化到 0 至 1。",
    "items": {
        "type": "object", "additionalProperties": False, "required": ["kind", "rect"],
        "properties": {
            "kind": {"type": "string", "enum": list(ZONE_KINDS)},
            "rect": {"type": "array", "minItems": 4, "maxItems": 4,
                     "items": {"type": "number", "minimum": 0, "maximum": 1}},
        },
    },
}
MOVES = {
    "type": "array", "minItems": 1, "maxItems": MAX_MOVES,
    "items": {"type": "array", "minItems": 4, "maxItems": 4,
              "items": {"type": "number", "minimum": 0, "maximum": 1}},
    "description": "按顺序给出 [x1,y1,x2,y2]，从当前金线位置移到目标轮廓。按未旋转原图的宽高归一化，"
                   "左上角为原点，向右、向下递增。每次不超过原图长边的 5%，每面累计最多 24 处。",
}
TOOLS = [
    tool("goldtrace_status", "启动或检查本机 GoldTrace 工作室，不下载模型。", {}, []),
    tool("goldtrace_reuse",
         "仅在确认此前已用同一组原图制作完成且本次未请求重绘、改画、新参数或选区时使用。首次制板直接精绘。"
         "只读取当前给出的原图，发给当前本机工作室的是文件摘要和工艺。命中则复制成品并先发编辑链接，"
         "说明复用了已有精绘稿，继续校验。未命中时进入正常精绘。",
         {"front_path": field("本机正面原文件绝对路径。"),
          "back_path": field("仅独立双图时传本机背面原文件绝对路径。"),
          "mode": {"type": "string", "enum": ["osp", "color", "enig"], "default": "osp",
                   "description": "与上次相同的工艺，默认 osp。"}},
         ["front_path"]),
    tool("goldtrace_create",
         "用户在普通对话选中 GoldTrace 或在 PCB-Studio 中只发画稿即请求制板。"
         "一张图正背同稿，两张图按发送顺序独立制作正背面。彩色原图先用 Antigravity 内置 image-generator（或可选浏览器 Gemini）分别精绘，已有黑白线稿直接用。"
         "支持指定异形板型、人物焦点框、阻焊/字符色、阴影模式（含 cel_duo 赛璐璐阶梯影）、铜浮雕以及局部烫金/字符/自定义异形轮廓掩膜。"
         "工程建好先给出正反面编辑链接，随后用 goldtrace_review 一次检查两面。仅发现明确错误时重绘对应面。",
         {"front_path": field("第一张原图的本机绝对路径，保留彩色原图。"), "lineart_path": INK,
          "back_path": field("仅双图时传第二张原图的本机绝对路径，与 back_lineart_path 一起传。"),
          "back_lineart_path": INK, "mode": MODE, "front_zones": ZONES, "back_zones": ZONES,
          "board_shape": {"type": "string", "enum": [
              "rounded_rect", "auto_silhouette", "popout_frame", "torii_gate",
              "gothic_arch", "circle_badge", "standee", "arknights_pass",
              "work_badge", "portrait_frame", "open_frame", "chamfer_card", "custom_mask"
          ], "description": "可选。板型，默认 rounded_rect。"},
          "mask_color": {"type": "string", "enum": ["white", "black", "blue", "green", "red", "purple", "yellow"],
                         "description": "可选。阻焊底色。"},
          "silk_color": {"type": "string", "enum": ["white", "black", "blue", "red", "yellow"],
                         "description": "可选。字符油墨颜色。"},
          "shading_mode": {"type": "string", "enum": ["none", "cel_duo", "four_tone", "halftone", "hatching"],
                           "description": "可选。无彩印阴影模式。推荐 cel_duo（线稿锁影+铜浮雕/丝印双层）。"},
          "shading_strength": {"type": "integer", "minimum": 0, "maximum": 100,
                               "description": "可选。阴影强度 0-100。"},
          "lanyard_ear": {"type": "boolean", "description": "可选。是否为异形板添加顶部挂绳耳。"},
          "enable_copper_emboss": {"type": "boolean", "description": "可选。彩印沉金模式下是否启用 35µm 铜浮雕底纹。"},
          "front_focus_rect": {"type": "array", "minItems": 4, "maxItems": 4,
                               "items": {"type": "number", "minimum": 0, "maximum": 1},
                               "description": "可选。正面人物脸部/核心保护区 [x0,y0,x1,y1]，防异形孔位裁切与阴影污染。"},
          "back_focus_rect": {"type": "array", "minItems": 4, "maxItems": 4,
                              "items": {"type": "number", "minimum": 0, "maximum": 1},
                              "description": "可选。背面人物脸部/核心保护区 [x0,y0,x1,y1]。"},
          "front_spot_gold_path": field("可选。正面局部大片沉金/烫金语义掩膜（黑白 PNG）。"),
          "back_spot_gold_path": field("可选。背面局部大片沉金/烫金语义掩膜（黑白 PNG）。"),
          "front_silk_mask_path": field("可选。正面语义白/彩字符填色掩膜（黑白 PNG）。"),
          "back_silk_mask_path": field("可选。背面语义白/彩字符填色掩膜（黑白 PNG）。"),
          "shape_mask_path": field("可选。custom_mask 板型所需的黑白异形轮廓掩膜 PNG。")},
         ["front_path", "lineart_path"]),
    tool("goldtrace_source", "读取选定工作室画稿的完整原始图作为 Antigravity 精绘输入，不含预览裁切。", {"link": LINK}, ["link"]),
    tool("goldtrace_apply", "仅用于已有工作室链接。将指定面的黑白母稿导入副本，默认 keep 保留原工艺。"
         "双图先导入正面，再用返回的新 back 链接导入背面。旧工作室链接仅读取，在新版创建副本。按最终 proof_layers 核对两面。",
         {"link": LINK, "lineart_path": INK, "mode": MODE, "zones": ZONES}, ["link", "lineart_path"]),
    tool("goldtrace_review", "一次读取同一工程两面 proof_layers 中的全部原尺寸校样。传任一面链接，忽略单层提示。"
         "按 review_images 顺序对应 PNG，先正面再背面。核对细节、线条和叠色，并查看 frame_clearance 与 board_clearance。"
         "本地验证不代表官方 DRC 通过。", {"link": LINK}, ["link"]),
    tool("goldtrace_proof", "按需查看单层校样。整板核对优先用 goldtrace_review。先看列出的 detail 局部核对图，"
         "看指尖数量、姿态、遮挡和断线。彩印沉金继续检查 lines 和 overlay，其他工艺查看 auto。"
         "局部报告只覆盖选区。frame_clearance 给出本地图稿与金框净距检查，缺失时为 null。仍需嘉立创官方 DRC，禁止放宽间距规则。",
         {"link": LINK, "layer": {"type": "string", "enum": list(PROOF_LAYERS),
                                 "description": "detail 放大对照原画、重绘稿与校正稿，lines 看矢量线条，overlay 叠加彩印，auto 按工艺选择。"
                                                "显式 layer（含 auto）优先于链接中的 proof。两者均省略时按 auto 处理。"}},
         ["link"]),
    tool("goldtrace_align", "在 GoldTrace 4.14 新副本中微调指定面的彩印沉金对位，保留原工程。"
         "仅当用户需要，且可以从最新 overlay 校样明确辨认金线位置、目标和 alignment 坐标时使用。"
         "仅移动线条，不补线。处理后重新校验新副本正背面的单独金线与叠色。",
         {"link": LINK, "moves": MOVES}, ["link", "moves"]),
]
SCHEMAS = {item["name"]: item["inputSchema"] for item in TOOLS}


def _parse_studio_link(link: str) -> tuple[str, str, int, int, str]:
    if any(char in link for char in "\r\n\t#"):
        raise ValueError("画稿链接含无效字符。")
    parts = urlsplit(link)
    if (parts.scheme, parts.path, parts.fragment) != ("http", "/", "") or parts.netloc not in STUDIO_HOSTS:
        raise ValueError("只支持 GoldTrace 4.7 至 4.14 的本机画稿链接。")
    query = parse_qs(parts.query, strict_parsing=True, keep_blank_values=True, max_num_fields=4)
    if any(len(values) != 1 for values in query.values()):
        raise ValueError("画稿链接中不能有重复参数。")
    layer = "auto"
    if "proof" in query:
        layer = query.pop("proof")[0]
        if parts.port not in PROOF_HINT_PORTS or layer not in ("lines", "overlay"):
            raise ValueError("只有 4.9 至 4.14 工作室支持 proof=lines 或 proof=overlay。")
    if set(query) != {"session", "view", "revision"}:
        raise ValueError("请使用工作室的「复制 Antigravity 精绘请求」，链接需包含原稿版本。")
    key, face, version = (query[k][0] for k in ("session", "view", "revision"))
    if not re.fullmatch("[a-f0-9]{16}", key) or face not in ("top", "bottom") or not re.fullmatch("[1-9][0-9]{0,14}", version):
        raise ValueError("画稿链接或版本不正确。")
    return key, face, int(version), parts.port, layer


def parse_link(link: str) -> tuple[str, str, int]:
    """Return the editable session identity, independent of the proof view."""
    key, face, revision, _, _ = _parse_studio_link(link)
    return key, face, revision


def artwork(value: str) -> tuple[Path, bytes]:
    path = Path(value)
    if not path.is_absolute() or str(path).startswith(("\\\\", "//")):
        raise ValueError("只能使用本机图片的绝对路径。")
    path = path.resolve(strict=True)
    if str(path).startswith(("\\\\", "//")) or path.suffix.lower() not in FORMATS or not path.is_file():
        raise ValueError("请选择本机的 PNG、JPEG、WebP 或 BMP 图片文件。")
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise ValueError("单张图片上限 48 MiB。")
    if not (data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"BM")) or
            (data.startswith(b"RIFF") and data[8:12] == b"WEBP")):
        raise ValueError("无效的图片内容。")
    return path, data


def _part_header(marker: str, field_name: str, filename: str, mime: str) -> bytes:
    name = re.sub(r'[\x00-\x1f"\\/:*?<>|]', "_", filename)[-180:]
    return (f'--{marker}\r\nContent-Disposition: form-data; name="{field_name}"; filename="{name}"\r\n'
            f'Content-Type: {mime}\r\n\r\n').encode()


def _creation_body(files: dict[str, str], headers: dict[str, str]):
    """Validate all local inputs first and stream them without a second full copy."""
    allowed_opt = {"front_spot_gold", "back_spot_gold", "front_silk_mask", "back_silk_mask", "shape_mask"}
    base = set(files) - allowed_opt
    if base not in ({"front", "front_ink"}, {"front", "front_ink", "back", "back_ink"}):
        raise ValueError("每面都需同时提供原画和母稿。")
    marker = secrets.token_hex(24)
    chunks = []
    loaded = {}
    for name, filename in files.items():
        if filename not in loaded:
            loaded[filename] = artwork(filename)
        path, data = loaded[filename]
        chunks.extend((_part_header(marker, name, path.name, FORMATS[path.suffix.lower()]), data, b"\r\n"))
    chunks.append(f"--{marker}--\r\n".encode())
    headers["Content-Type"] = "multipart/form-data; boundary=" + marker
    headers["Content-Length"] = str(sum(map(len, chunks)))
    return iter(chunks)


def request(route: str, file: str | None = None, *, png: bool = False, port: int = PORT,
            project: bytes | None = None, config: dict | None = None, files: dict[str, str] | None = None,
            reuse: dict | None = None):
    # No proxy, remote URLs or redirects. The origin and route are fixed by this plugin.
    writing = any(value is not None for value in (file, project, config, files, reuse))
    if port != PORT and (port not in LEGACY_STUDIOS or writing):
        raise ValueError("仅可读取旧工作室。")
    headers = {"Origin": f"http://{HOST}:{port}"}
    body = None
    if reuse is not None:
        if route != "/api/codex-reuse" or any(value is not None for value in (file, project, config, files)):
            raise ValueError("原图摘要仅可提交到当前本机工作室的成品复用接口。")
        headers["Content-Type"] = "application/json"
        body = json.dumps(reuse, allow_nan=False).encode("utf-8")
    elif files is not None:
        if (file is not None or project is not None or config is not None
                or route.partition("?")[0] != "/api/codex-create"):
            raise ValueError("多图上传仅用于创建新版工作室工程。")
        body = _creation_body(files, headers)
    elif config is not None:
        if file is not None or project is not None or not re.fullmatch(r"/api/session/[a-f0-9]{16}/process", route):
            raise ValueError("只允许将对位参数提交至当前工作室的新副本。")
        headers["Content-Type"] = "application/json"
        body = json.dumps(config, allow_nan=False).encode("utf-8")
    elif file is not None or project is not None:
        if project is None:
            path, data = artwork(file)
            name = path.name
            mime = FORMATS[path.suffix.lower()]
        else:
            name, mime, data = "GoldTrace.gtpcb", "application/octet-stream", project
        marker = secrets.token_hex(24)
        headers["Content-Type"] = "multipart/form-data; boundary=" + marker
        body = _part_header(marker, "file", name, mime) + data + f"\r\n--{marker}--\r\n".encode()
    connection = HTTPConnection(HOST, port, timeout=160)
    try:
        connection.request("GET" if body is None else "POST", route, body=body, headers=headers)
        response = connection.getresponse()
        payload = response.read(MAX_RESPONSE + 1)
        if len(payload) > MAX_RESPONSE:
            raise ValueError("工作室返回图片过大。")
        if response.status == 404:
            raise ValueError("本机会话已失效，请重新打开工作室并复制精绘请求。")
        if response.status != 200:
            try:
                detail = json.loads(payload)["detail"]
            except (ValueError, TypeError, KeyError):
                detail = "工作室请求失败"
            raise ValueError(f"HTTP {response.status} {str(detail)[:300]}")
        if body is None and route.endswith("/project"):
            if not payload.startswith(b"PK\x03\x04"):
                raise ValueError("工作室返回的工程格式无效。")
            return payload
        if png:
            if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("工作室未返回 PNG。")
            return payload
        return json.loads(payload)
    finally:
        connection.close()


def face_craft(cfg: dict, side: str) -> str:
    back = cfg.get("back_craft_mode", "same")
    if side == "bottom" and cfg.get("back_mode") != "single_image" and back != "same":
        return back
    return cfg["craft_mode"]


def summary(state: dict, side: str, port: int = PORT) -> dict:
    cfg = state["config"]
    supports_guard = port in DETAIL_PORTS and state.get("supports_ink_guard") is True
    drc_checks = state["drc_report"]["checks"]
    frame_check = next((item for item in drc_checks if item["name"] == "图稿与金框净距"), None)
    board_check = next((item for item in drc_checks if item["name"] == "板框与铜图外框净距"), None)

    def report(face: str) -> dict | None:
        if not supports_guard or (face == "bottom" and state["mirrored_back"]):
            return None
        value = state.get(f"{face}_ink_report")
        return value if isinstance(value, dict) else None

    reports = {"front": report("top"), "back": report("bottom")}

    def link(face: str) -> str:
        return f"http://{HOST}:{port}/?" + urlencode({"session": state["session_id"], "view": face, "revision": state["revision"]})

    def layers(face: str) -> list[str]:
        # Require both checks even when an expected layer failed to render.
        checks = []
        local = reports["front" if face == "top" else "back"]
        if local and local.get("checked") is True:
            checks.append("detail")
        color_gold = face_craft(cfg, face) == "color_silk_enig" and cfg["surface_finish"] == "enig"
        if color_gold or (state[f"has_{face}_proof"] and state[f"has_{face}_color"]):
            return checks + ["lines", "overlay"]
        return checks + ["auto"]

    return {
        "link": link(side), "front": link("top"), "back": link("bottom"),
        "width_mm": state["board"]["width_mm"], "height_mm": state["board"]["height_mm"],
        "front_curves": state["top_curve_count"], "back_curves": state["bottom_curve_count"],
        "mirrored": state["mirrored_back"], "craft": cfg["craft_mode"], "finish": cfg["surface_finish"],
        "shape_fit": cfg["shape_fit"], "shape_margin_mm": cfg["shape_margin_mm"],
        "shape_auto_rotate": cfg.get("shape_auto_rotate", True),
        "studio_elapsed_ms": state.get("elapsed_ms"),
        "front_master": state["has_top_gold_mask"], "back_master": state["has_bottom_gold_mask"],
        "supports_ink_guard": supports_guard,
        "ink_reports": reports,
        "ink_notice": "局部核对只覆盖报告中的区域。请逐处对照原画和重绘稿，再检查整面校样。" if supports_guard else "",
        "proof_layers": {"front": layers("top"), "back": layers("bottom")},
        "notice": state.get("codex_notice", ""),
        "frame_clearance": frame_check,
        "board_clearance": board_check,
        "checks": [c["name"] for c in drc_checks if c["status"] != "pass"],
    }


def validate_zones(zones: list) -> None:
    if not isinstance(zones, list) or len(zones) > MAX_ZONES:
        raise ValueError(f"每面请提供不超过 {MAX_ZONES} 个局部核对区域。")
    for zone in zones:
        if not isinstance(zone, dict) or set(zone) != {"kind", "rect"} or zone["kind"] not in ZONE_KINDS:
            raise ValueError("区域仅含 kind 和 rect，kind 可选 contour、keep 或 simplify。")
        rect = zone["rect"]
        if (not isinstance(rect, list) or len(rect) != 4
                or not all(type(v) in (int, float) and 0 <= v <= 1 and math.isfinite(v) for v in rect)
                or rect[0] >= rect[2] or rect[1] >= rect[3]):
            raise ValueError("rect 依次为左、上、右、下四个归一化坐标，须在 0 至 1 内且宽高为正。")


def apply_ink(sid: str, side: str, revision: int, mode: str, path: str, zones: list | None = None) -> dict:
    params = {"side": side, "revision": revision, "mode": mode}
    if zones:
        params["zones"] = json.dumps(zones, allow_nan=False, separators=(",", ":"))
    return request(f"/api/session/{sid}/codex-lineart?{urlencode(params)}", path)


def reuse_board(args: dict) -> dict:
    """Hash only the supplied originals, keeping order and one/two-face identity."""
    front = hashlib.sha256(artwork(args["front_path"])[1]).hexdigest()
    back = None
    if "back_path" in args:
        back = hashlib.sha256(artwork(args["back_path"])[1]).hexdigest()
    reply = request("/api/codex-reuse", reuse={
        "front_sha256": front, "back_sha256": back, "mode": args.get("mode", "osp"),
    })
    if not isinstance(reply, dict) or type(reply.get("hit")) is not bool:
        raise ValueError("无法确认工作室成品复用结果。")
    if not reply["hit"]:
        return {"hit": False}
    state = reply.get("state")
    if not isinstance(state, dict):
        raise ValueError("工作室没有返回可复用的工程。")
    _check_faces(state, back is not None)
    return {"hit": True, **summary(state, "top")}


def create(args: dict) -> dict:
    two = "back_path" in args
    if two != ("back_lineart_path" in args):
        raise ValueError("双图请同时提供背面原画和背面精绘稿。")
    if not two and args.get("back_zones"):
        raise ValueError("单图背面随正面镜像，只需提供 front_zones。")
    params: dict[str, str] = {"mode": args.get("mode", "osp")}
    for key in ("front_zones", "back_zones", "front_focus_rect", "back_focus_rect"):
        if args.get(key) is not None:
            params[key] = json.dumps(args[key], allow_nan=False, separators=(",", ":"))
    for key in ("board_shape", "mask_color", "silk_color", "shading_mode"):
        if args.get(key) is not None:
            params[key] = str(args[key])
    if args.get("shading_strength") is not None:
        params["shading_strength"] = str(int(args["shading_strength"]))
    for key in ("lanyard_ear", "enable_copper_emboss"):
        if args.get(key) is not None:
            params[key] = "true" if args[key] else "false"
    files = {"front": args["front_path"], "front_ink": args["lineart_path"]}
    if two:
        files.update(back=args["back_path"], back_ink=args["back_lineart_path"])
    for arg_key, form_key in (
        ("front_spot_gold_path", "front_spot_gold"),
        ("back_spot_gold_path", "back_spot_gold"),
        ("front_silk_mask_path", "front_silk_mask"),
        ("back_silk_mask_path", "back_silk_mask"),
        ("shape_mask_path", "shape_mask"),
    ):
        if args.get(arg_key):
            files[form_key] = args[arg_key]
    state = request("/api/codex-create?" + urlencode(params), files=files)
    _check_faces(state, two)
    if two and (state["config"]["shape_fit"] != "contain" or state["config"]["shape_margin_mm"] != 0.8):
        raise ValueError("工作室未对新双图应用完整容纳和 0.8 mm 留边，请检查工作室版本。")
    return summary(state, "top")


def _check_faces(state: dict, two: bool) -> None:
    if two:
        if state["mirrored_back"] or not state["has_custom_back"] or not state["has_bottom_gold_mask"]:
            raise ValueError("未能确认独立背面原图和母稿，请检查双图导入。")
    elif not state["mirrored_back"]:
        raise ValueError("单图背面未跟随正面，请检查工作室版本。")
    if not state["has_top_gold_mask"]:
        raise ValueError("未能确认正面母稿，请检查线稿导入。")


def alignment(info: dict, side: str) -> dict | None:
    cfg = info["config"]
    frame = info.get(f"{side}_artwork_frame")
    pins = cfg.get(f"{side}_color_line_pins")
    if (face_craft(cfg, side) != "color_silk_enig" or cfg["surface_finish"] != "enig"
            or cfg.get(f"{side}_color_line_mode") != "registered"
            or not info[f"has_{side}_gold_mask"] or not info[f"has_{side}_proof"] or not info[f"has_{side}_color"]
            or not isinstance(pins, list) or not isinstance(frame, list)
            or not (len(frame) == 4 or (len(frame) == 5 and frame[4] == 90))):
        return None
    if side == "bottom" and (info["mirrored_back"] or not info["has_custom_back"] or cfg.get("back_mode") == "single_image"):
        return None
    width, height = info["board"]["width_mm"], info["board"]["height_mm"]
    if (not all(type(v) in (int, float) and math.isfinite(v) for v in (*frame, width, height))
            or min(frame[2], frame[3], width, height) <= 0):
        return None
    direction = "原图坐标为 (v,1-u)。" if len(frame) == 5 else "原图坐标为 (u,v)。"
    return {
        "side": side, "frame": frame, "remaining": MAX_MOVES - len(pins),
        "coordinates": "全板叠色图左上为原点，向右、向下为正，背面勿再次镜像。板面归一化坐标 (X,Y)，"
                       "frame 前四项为 (左,上,宽,高)。u=(X-左)/宽，v=(Y-上)/高。" + direction,
    }


def validate_moves(moves: list) -> None:
    if not isinstance(moves, list) or not 1 <= len(moves) <= MAX_MOVES:
        raise ValueError("请提供 1 至 24 组对位坐标。")
    for move in moves:
        if (not isinstance(move, list) or len(move) != 4
                or not all(type(v) in (int, float) and 0 <= v <= 1 and math.isfinite(v) for v in move)):
            raise ValueError("每组对位坐标必须是四个介于 0 和 1 的有限数字。")


def align(info: dict, side: str, moves: list) -> dict:
    placement = alignment(info, side)
    if not placement:
        raise ValueError("当前面无法独立微调。请确认已启用彩印沉金对位，并先检查叠色校样。")
    if len(moves) > placement["remaining"]:
        raise ValueError("超出当前面累计 24 处的微调上限。")
    frame = placement["frame"]
    left, top, w, h = frame[:4]
    width, height = info["board"]["width_mm"], info["board"]["height_mm"]
    limit = .05 * max(w * width, h * height)

    def position(x: float, y: float) -> tuple[float, float]:
        if len(frame) == 5:
            x, y = 1 - y, x
        u, v = left + x * w, top + y * h
        if not (0 <= u <= 1 and 0 <= v <= 1):
            raise ValueError("微调起点和落点必须位于当前板面可见范围内。")
        return u * width, v * height

    for x1, y1, x2, y2 in moves:
        distance = math.dist(position(x1, y1), position(x2, y2))
        if not 0 < distance <= limit + 1e-9:
            raise ValueError("起点和落点需不同，单次移动不能超过原图长边的 5%。")

    source = info["session_id"]
    route = f"/api/session/{source}"
    project = request(route + "/project")
    checked = request(route)
    if checked["session_id"] != source or checked["revision"] != info["revision"]:
        raise ValueError("复制期间原工程已变更，请刷新链接并重新检查叠色校样。")
    copy = request("/api/project", project=project)
    sid = copy["session_id"]
    if (sid == source or not re.fullmatch(r"[a-f0-9]{16}", sid) or copy["revision"] != 1
            or copy["config"] != info["config"] or alignment(copy, side) != placement):
        raise ValueError("无法确认新副本的身份、工艺和画面位置，已停止微调。")
    key = f"{side}_color_line_pins"
    config = {**copy["config"], key: copy["config"][key] + moves}
    result = request(f"/api/session/{sid}/process", config=config)
    if result["session_id"] != sid or result["revision"] != 2 or result["config"] != config:
        raise ValueError("未能确认新副本的对位结果，请重新检查校样。")
    return {**summary(result, side), "applied_moves": len(moves)}


def _read_proof(route: str, port: int, info: dict, side: str, layer: str) -> tuple[dict, bytes]:
    meta = summary(info, side, port)
    if layer == "detail":
        face = "front" if side == "top" else "back"
        if "detail" not in meta["proof_layers"][face]:
            raise ValueError("当前面没有独立的局部核对图，请检查所列的 proof_layers。")
        query = urlencode({"side": side, "revision": info["revision"]})
        image = request(route + "/ink-check.png?" + query, png=True, port=port)
        meta["proof_layer"] = layer
        meta["ink_report"] = meta["ink_reports"][face]
    elif not info[f"has_{side}_proof"]:
        if layer != "auto":
            raise ValueError("当前面没有矢量线稿，无法生成单独线稿或彩印叠色校样。")
        image = request(route + "/render?view=composite&side=" + side, png=True, port=port)
        meta["proof_layer"] = "composite"
    else:
        color = info[f"has_{side}_color"]
        if layer == "overlay" and not color:
            raise ValueError("当前面没有彩印底图。请选择 lines 查看线稿或 auto 查看当前工艺。")
        if layer == "auto":
            if color:
                layer = "overlay"
            elif info[side + "_silk_lineart"] or face_craft(info["config"], side) == "mask_silk_enig":
                layer = "materials"
            else:
                layer = "lines"
        query = {"side": side, "x0": 0, "y0": 0, "x1": meta["width_mm"], "y1": meta["height_mm"],
                 "width": min(1600, max(1, int(2000 * meta["width_mm"] / meta["height_mm"])))}
        if layer == "overlay":
            query["color"] = "true"
            meta["alignment"] = alignment(info, side) if port == PORT else None
        elif layer == "materials":
            query["materials"] = "true"
        image = request(route + "/proof.png?" + urlencode(query), png=True, port=port)
        meta["proof_layer"] = layer
    return meta, image


def _check_revision(route: str, port: int, info: dict) -> None:
    current = request(route, port=port)
    if current["session_id"] != info["session_id"] or current["revision"] != info["revision"]:
        raise ValueError("校样期间画稿已变化，请刷新版本。")


def proof(route: str, port: int, info: dict, side: str, layer: str) -> tuple[dict, bytes]:
    result = _read_proof(route, port, info, side, layer)
    _check_revision(route, port, info)
    return result


def review(route: str, port: int, info: dict, side: str) -> tuple[dict, list[bytes]]:
    """Bracket all full-size PNG reads with a single revision check per end."""
    meta = summary(info, side, port)
    tasks = [(face, view, layer) for face, view in (("front", "top"), ("back", "bottom"))
             for layer in meta["proof_layers"][face]]

    def fetch(task: tuple[str, str, str]) -> tuple[dict, bytes]:
        face, view, layer = task
        part, image = _read_proof(route, port, info, view, layer)
        entry = {"face": face, "side": view, "layer": layer, "proof_layer": part["proof_layer"]}
        if "alignment" in part:
            entry["alignment"] = part["alignment"]
        return entry, image

    # Bound the peak working set of the local renderer. map yields the
    # requested face/layer order regardless of completion order.
    images = []
    order = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for index, (entry, image) in enumerate(pool.map(fetch, tasks), start=1):
            order.append({"index": index, **entry})
            images.append(image)
    _check_revision(route, port, info)
    return {**meta, "review_images": order}, images


def execute(name: str, args: dict) -> tuple[dict, bytes | list[bytes] | None]:
    start = time.perf_counter()
    meta, result = _execute(name, args)
    return {**meta, "tool_elapsed_ms": round((time.perf_counter() - start) * 1000, 2)}, result


def _execute(name: str, args: dict) -> tuple[dict, bytes | list[bytes] | None]:
    schema = SCHEMAS.get(name)
    if not schema or not isinstance(args, dict) or not set(schema["required"]) <= set(args) <= set(schema["properties"]):
        raise ValueError("工具名称或参数不正确。")
    for key in ("front_zones", "back_zones", "zones"):
        if key in args:
            validate_zones(args[key])
    for key in ("front_focus_rect", "back_focus_rect"):
        if key in args:
            rect = args[key]
            if (not isinstance(rect, list) or len(rect) != 4
                    or not all(type(v) in (int, float) and 0 <= v <= 1 and math.isfinite(v) for v in rect)
                    or rect[0] >= rect[2] or rect[1] >= rect[3]):
                raise ValueError(f"{key} 必须为 [x0,y0,x1,y1] 归一化矩形。")
    if (not all(isinstance(v, str) and v.strip() for k, v in args.items()
                if schema["properties"][k].get("type") == "string") or args.get("mode", "keep") not in MODES):
        raise ValueError("请核对路径、链接与工艺选项。")
    if "shading_strength" in args:
        val = args["shading_strength"]
        if type(val) is not int or not 0 <= val <= 100:
            raise ValueError("shading_strength 必须为 0 至 100 的整数。")
    if args.get("layer", "auto") not in PROOF_LAYERS:
        raise ValueError("校样图层只支持 auto、detail、lines 或 overlay。")
    if name == "goldtrace_reuse" and args.get("mode", "osp") not in ("osp", "color", "enig"):
        raise ValueError("成品复用仅支持 osp、color 或 enig。")
    port = PORT
    if "link" in args:
        sid, side, revision, port, link_layer = _parse_studio_link(args["link"])
        if name == "goldtrace_align":
            if port != PORT:
                raise ValueError("局部微调仅支持 GoldTrace 4.14 工作室。")
            validate_moves(args["moves"])
        if port in LEGACY_STUDIOS:
            if args.get("layer") == "detail" and port not in DETAIL_PORTS:
                raise ValueError("旧工程仅支持原有校样。请先在 GoldTrace 4.14 副本中导入母稿并核对。")
            health = request("/api/health", port=port)
            if health.get("service") != "goldtrace-local" or health.get("version") not in LEGACY_STUDIOS[port]:
                raise ValueError("旧链接的工作室版本不符，请打开保存的工程。")
    if port == PORT or name == "goldtrace_apply":
        os.environ.setdefault("GOLDTRACE_PLUGIN_MODE", "antigravity")
        start_studio()
    if name == "goldtrace_status":
        return {"studio": URL + "/", **request("/api/health")}, None
    if name == "goldtrace_create":
        return create(args), None
    if name == "goldtrace_reuse":
        return reuse_board(args), None
    if name == "goldtrace_align":
        health = request("/api/health")
        if health.get("service") != "goldtrace-local" or health.get("version") != STUDIO_VERSION:
            raise ValueError("当前工作室版本不支持局部微调。")
    route = f"/api/session/{sid}"
    if name == "goldtrace_apply":
        if port in LEGACY_STUDIOS:
            # Keep the old server and both originals intact. A changed revision
            # invalidates the snapshot before it is uploaded to this Studio.
            if request(route, port=port)["revision"] != revision:
                raise ValueError("旧工程已修改，请重新复制精绘请求。")
            project = request(route + "/project", port=port)
            if request(route, port=port)["revision"] != revision:
                raise ValueError("复制时旧工程已修改，请重新复制精绘请求。")
            copy = request("/api/project", project=project)
            sid, revision = copy["session_id"], copy["revision"]
        new = apply_ink(sid, side, revision, args.get("mode", "keep"), args["lineart_path"], args.get("zones"))
        return summary(new, side), None
    info = request(route, port=port)
    if info["session_id"] != sid or info["revision"] != revision:
        raise ValueError("画稿在精绘期间已变更，请复制新的精绘请求。")
    if name == "goldtrace_align":
        return align(info, side, args["moves"]), None
    if name == "goldtrace_review":
        return review(route, port, info, side)
    if name == "goldtrace_source":
        result = request(route + f"/codex-source.png?side={side}&revision={revision}", png=True, port=port)
        return summary(info, side, port), result
    return proof(route, port, info, side, args.get("layer", link_layer))


def dispatch(method: str, params: dict) -> dict:
    if method == "initialize":
        version = params.get("protocolVersion")
        if version not in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"):
            version = "2025-06-18"
        return {"protocolVersion": version, "capabilities": {"tools": {}},
                "serverInfo": {"name": "goldtrace", "version": "4.14.1"}}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "ping":
        return {}
    if method != "tools/call":
        raise LookupError("Method not found")
    try:
        meta, result = execute(params["name"], params.get("arguments", {}))
    except (OSError, RuntimeError, KeyError, ValueError, TypeError, HTTPException) as error:
        return {"isError": True, "content": [{"type": "text", "text": str(error)}]}
    content = [{"type": "text", "text": json.dumps(meta, ensure_ascii=False)}]
    images = result if isinstance(result, list) else ([result] if result else [])
    for image in images:
        content.append({"type": "image", "mimeType": "image/png", "data": base64.b64encode(image).decode("ascii")})
    return {"content": content}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    if len(sys.argv) == 3 and sys.argv[1] == "call":
        params = {"name": sys.argv[2], "arguments": json.loads(sys.stdin.buffer.read().decode("utf-8-sig") or "{}")}
        result = dispatch("tools/call", params)
        for item in result["content"]:
            print(item.get("text") or item["data"])
        sys.exit(1 if result.get("isError") else 0)
    for raw in sys.stdin.buffer:
        reply = {"jsonrpc": "2.0", "id": None}
        try:
            message = json.loads(raw)
            if not isinstance(message, dict) or "method" not in message:
                raise ValueError("Invalid request")
            if "id" not in message:
                continue
            reply["id"] = message["id"]
            reply["result"] = dispatch(message["method"], message.get("params") or {})
        except LookupError:
            reply["error"] = {"code": -32601, "message": "Method not found"}
        except (TypeError, ValueError, AttributeError):
            reply["error"] = {"code": -32600, "message": "Invalid request"}
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
