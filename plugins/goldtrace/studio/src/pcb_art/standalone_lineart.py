"""Dual-Engine Standalone Line-Art Extraction for GoldTrace (Zero Codex Required).

Engine 1 (optional, hidden from primary UI): local_offline
  - 100% local, zero account registration, unlimited images.
  - Uses lightweight Informative Drawings Anime ONNX (~8.3 MB, auto-downloaded on first run
    from public Hugging Face mirrors without any token) + Multi-Scale Edge-Preserving Surface
    Flattening & Structural Consensus for ultra-clean, 1:1 pixel-aligned black-on-white line art.
  - Runs via onnxruntime on CPU, automatically accelerating with CUDA or DirectML if available.

Primary engine (default): zerogpu
  - Calls Hugging Face ZeroGPU black-forest-labs/FLUX.1-Kontext-Dev + local comb8
    two-stage non-rigid edge alignment.
  - Hugging Face Token is OPTIONAL: leave blank for anonymous ZeroGPU trial, or configure a
    free HF Token for ~5 min/day dedicated quota.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from urllib.parse import urlparse
import urllib.request
from typing import Any, Literal, Optional

import cv2
import numpy as np
from PIL import Image

LineartEngine = Literal["builtin", "local_offline", "zerogpu", "modelscope", "nvidia_nim", "gemini", "openai_compat"]

KONTEXT_SPACE = "black-forest-labs/FLUX.1-Kontext-Dev"
KONTEXT_PROMPT = (
    "Convert this anime illustration into ultra-clean pure black-and-white manga line art on a pure white background. "
    "Preserve the exact original composition, framing, aspect ratio, character pose, facial expression, eyes, hair strands, outfit details, folds, and background elements 1:1 with zero drift or cropping. "
    "Draw only crisp, smooth, continuous, unbroken black ink outlines with clean tapered line weights like professional Japanese anime genga line art. "
    "Remove all colors, shading, gradients, lighting, glow, shadows, textures, and screentones completely. Do not invent or add any extra objects or border lines."
)

MODELSCOPE_LINEART_PROMPT = (
    "将原图严格1:1转换为纯白底黑线的日漫精细线稿（原画清稿）。"
    "严禁改变原图构图、视角、缩放、裁剪比例、人物位置、五官比例、头发走向和任何元素大小，所有线条必须与原图轮廓像素级重合、零漂移。"
    "只保留清晰、流畅、连贯不断线的纯黑墨水线条，完全去除所有色彩、光影、渐变、发光特效、阴影、网点和背景色块，绝对不要在画面四周画任何矩形边框、分镜框线、页边距线或原图没有的多余物体与线条。"
)

LOCAL_ONNX_FILENAME = "informative_anime.onnx"
LOCAL_ONNX_URLS = (
    "https://huggingface.co/ipsilondev/informative-drawings-onnx/resolve/main/anime.onnx",
    "https://huggingface.co/rocca/informative-drawings-line-art-onnx/resolve/main/model.onnx",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CACHE_ROOT = Path(os.environ.get("GOLDTRACE_CACHE_DIR") or (_REPO_ROOT / ".cache")).expanduser()
_EXTRACT_LOCK = threading.Lock()
_ONNX_SESSION: Any = None
_ONNX_SESSION_PATH: Optional[str] = None


def _app_data_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local/share")
    return Path(base) / "GoldTrace"


def token_file_path() -> Path:
    return _app_data_dir() / "hf_token.txt"


def engine_pref_path() -> Path:
    return _app_data_dir() / "lineart_engine.txt"


def local_model_path() -> Path:
    override = os.environ.get("GOLDTRACE_LOCAL_ONNX", "").strip()
    if override:
        return Path(override).expanduser()
    return _app_data_dir() / "models" / LOCAL_ONNX_FILENAME


def load_engine_pref() -> LineartEngine:
    env = normalize_provider(os.environ.get("GOLDTRACE_LINEART_ENGINE", "").strip())
    if env in ALL_LINEART_ENGINES:
        return env  # type: ignore[return-value]
    p = engine_pref_path()
    try:
        if p.is_file():
            saved = normalize_provider(p.read_text(encoding="utf-8-sig").strip())
            if saved in ALL_LINEART_ENGINES:
                return saved  # type: ignore[return-value]
    except OSError:
        pass
    selected = load_selected_provider()
    if selected in ALL_LINEART_ENGINES:
        return selected  # type: ignore[return-value]
    return "zerogpu"


def save_engine_pref(engine: LineartEngine) -> LineartEngine:
    if engine not in ALL_LINEART_ENGINES:
        raise ValueError("不支持的提线引擎。")
    p = engine_pref_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(engine + "\n", encoding="utf-8")
    return engine


def _candidate_token_files() -> tuple[Path, ...]:
    candidates = [
        token_file_path(),
        _REPO_ROOT / "hf_token.txt",
        _REPO_ROOT.parents[2] / "hf_token.txt" if len(_REPO_ROOT.parents) > 2 else _REPO_ROOT / "hf_token.txt",
        Path.cwd() / "hf_token.txt",
        Path.cwd() / ".hf_token",
    ]
    seen: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.append(path)
    return tuple(seen)


def load_hf_token(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and explicit.strip():
        return explicit.strip()
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    for path in _candidate_token_files():
        try:
            if path.is_file():
                tok = path.read_text(encoding="utf-8-sig").strip()
                if tok:
                    return tok
        except OSError:
            continue
    return None


def save_hf_token(token: str) -> Path:
    path = token_file_path()
    clean = token.strip()
    if not clean:
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(clean + "\n", encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return path


def mask_token(token: Optional[str]) -> str:
    if not token:
        return ""
    if len(token) <= 8:
        return "****"
    return f"{token[:3]}****{token[-4:]}"


def gradio_client_available() -> bool:
    try:
        import gradio_client  # noqa: F401
        return True
    except ImportError:
        return False


def onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def standalone_status() -> dict[str, Any]:
    token = load_hf_token()
    mpath = local_model_path()
    mready = mpath.is_file() and mpath.stat().st_size > 1_000_000
    msize_mb = round(mpath.stat().st_size / (1024 * 1024), 1) if mready else 0.0
    return {
        "engine": load_engine_pref(),
        "local_model_ready": mready,
        "local_model_path": str(mpath),
        "local_model_size_mb": msize_mb,
        "onnx_ready": onnxruntime_available(),
        "configured": bool(token),
        "masked": mask_token(token),
        "gradio_ready": gradio_client_available(),
        "token_path": str(token_file_path()),
        "space": KONTEXT_SPACE,
    }


def _ensure_rgb_u8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] == 4:
        return arr[:, :, :3]
    return arr


def _ensure_gray_u8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def cleanup_lineart_levels(gray: np.ndarray) -> np.ndarray:
    g = _ensure_gray_u8(gray).astype(np.float32)
    bg = float(np.percentile(g, 98))
    white_point = min(250.0, max(235.0, bg - 2.0))
    black_point = 8.0
    denom = max(white_point - black_point, 1.0)
    y = np.clip((g - black_point) / denom, 0.0, 1.0)
    y = np.where(y > 0.96, 1.0, y)
    return np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _cache_file(rgb: np.ndarray, namespace: str, tag: str, cache_dir: Optional[Path]) -> Path:
    h, w = rgb.shape[:2]
    digest = hashlib.sha256(f"{namespace}:{tag}:{h}x{w}:".encode("utf-8"))
    digest.update(np.ascontiguousarray(rgb))
    root = cache_dir if cache_dir is not None else (_CACHE_ROOT / namespace)
    return root / (digest.hexdigest()[:24] + ".png")


# ---------------------------------------------------------------------------
# Engine 1: Local Offline Anime Line-Art (Informative Drawings ONNX)
# ---------------------------------------------------------------------------

def ensure_local_onnx_model() -> Path:
    """Ensure the public Informative Drawings Anime ONNX model is present locally (zero login)."""
    target = local_model_path()
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".onnx.part")
    last_err: Optional[Exception] = None
    for url in LOCAL_ONNX_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "GoldTrace-Studio/4.12"})
            with urllib.request.urlopen(req, timeout=90) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if tmp.stat().st_size > 1_000_000:
                tmp.replace(target)
                return target
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    raise RuntimeError(
        f"自动下载本地离线提线模型失败（约 8.3 MB，无需账号）：{last_err}。"
        f"请检查网络连接，或手动将 anime.onnx 放置到 {target}。"
    )


def _get_onnx_session() -> Any:
    global _ONNX_SESSION, _ONNX_SESSION_PATH
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "未安装可选依赖 onnxruntime，无法使用 local_offline 离线 ONNX 引擎。"
            "建议改用内置本地提线（builtin）或云端引擎（魔搭 ModelScope / NVIDIA NIM / ZeroGPU），"
            "或手动执行 pip install onnxruntime 后再试。"
        ) from exc

    mpath = str(ensure_local_onnx_model())
    if _ONNX_SESSION is not None and _ONNX_SESSION_PATH == mpath:
        return _ONNX_SESSION

    avail = set(ort.get_available_providers())
    providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
    if not providers:
        providers = ["CPUExecutionProvider"]

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _ONNX_SESSION = ort.InferenceSession(mpath, sess_options=opts, providers=providers)
    _ONNX_SESSION_PATH = mpath
    return _ONNX_SESSION


def _flatten_multiscale(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    mild = cv2.bilateralFilter(bgr, d=7, sigmaColor=18, sigmaSpace=7)
    mild = cv2.bilateralFilter(mild, d=7, sigmaColor=18, sigmaSpace=7)

    strong = bgr.copy()
    for _ in range(3):
        strong = cv2.bilateralFilter(strong, d=9, sigmaColor=38, sigmaSpace=9)
    strong = cv2.edgePreservingFilter(strong, flags=cv2.RECURS_FILTER, sigma_s=50, sigma_r=0.24)
    return cv2.cvtColor(mild, cv2.COLOR_BGR2RGB), cv2.cvtColor(strong, cv2.COLOR_BGR2RGB)


def _run_onnx_pass(sess: Any, rgb_u8: np.ndarray) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    nh = int(np.ceil(h / 8.0)) * 8
    nw = int(np.ceil(w / 8.0)) * 8
    if nh != h or nw != w:
        inp = cv2.copyMakeBorder(rgb_u8, 0, nh - h, 0, nw - w, cv2.BORDER_REFLECT_101)
    else:
        inp = rgb_u8
    x = (inp.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: x})[0][0, 0]
    y = np.clip(out[:h, :w], 0.0, 1.0).astype(np.float32)
    if float(np.median(y)) < 0.5:
        y = 1.0 - y
    return y


def _clean_local_postprocess(
    y_float: np.ndarray,
    *,
    white_pt: float = 0.895,
    black_pt: float = 0.36,
    gamma: float = 2.05,
) -> np.ndarray:
    d = 1.0 - np.clip(y_float, 0.0, 1.0)
    low = 1.0 - white_pt
    high = 1.0 - black_pt
    d = np.clip((d - low) / max(1e-5, high - low), 0.0, 1.0)
    d = 1.0 - np.power(1.0 - d, gamma)

    mask = (d > 0.06).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_lbl > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        major_lut = np.zeros(n_lbl, dtype=np.uint8)
        major_lut[1:] = (areas[1:] >= 550).astype(np.uint8)
        major = major_lut[labels]
        near_major = cv2.dilate(major, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (77, 77)))
        near_hit = np.bincount(labels[near_major > 0], minlength=n_lbl) > 0
        max_d = np.zeros(n_lbl, dtype=np.float32)
        np.maximum.at(max_d, labels, d)
        idx = np.arange(n_lbl)
        keep_lbl = (idx == 0) | (areas >= 550) | (near_hit & ~((areas <= 10) & (max_d < 0.60)))
        d = np.where(keep_lbl[labels], d, 0.0)
    return np.clip((1.0 - d) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def extract_local_offline_lineart(
    rgb: np.ndarray,
    *,
    max_edge: int = 1280,
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
) -> np.ndarray:
    """100% local offline neural anime line-art extraction (exact 1:1 alignment, zero account)."""
    src_rgb = _ensure_rgb_u8(rgb)
    h0, w0 = src_rgb.shape[:2]
    cache_path = _cache_file(src_rgb, "local_offline_onnx", f"m{max_edge}", cache_dir)

    if use_cache and cache_path.is_file():
        try:
            with Image.open(cache_path) as cached_im:
                if cached_im.size == (w0, h0):
                    return np.asarray(cached_im.convert("L"), dtype=np.uint8)
        except OSError:
            pass

    with _EXTRACT_LOCK:
        sess = _get_onnx_session()
        if max_edge > 0 and max(h0, w0) > max_edge:
            ratio = float(max_edge) / float(max(h0, w0))
            work = cv2.resize(src_rgb, (int(round(w0 * ratio)), int(round(h0 * ratio))), interpolation=cv2.INTER_AREA)
        else:
            work = src_rgb

        mild_rgb, strong_rgb = _flatten_multiscale(work)
        y_mild = _run_onnx_pass(sess, mild_rgb)
        y_strong = _run_onnx_pass(sess, strong_rgb)

        d_mild = 1.0 - y_mild
        d_strong = 1.0 - y_strong
        support = np.clip(cv2.dilate(d_strong, np.ones((5, 5), np.float32)) * 3.6, 0.0, 1.0)

        lum = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        lum_s = cv2.GaussianBlur(lum, (0, 0), 3.0)
        dark_pen = np.clip((0.32 - lum_s) / 0.22, 0.0, 1.0)
        crisp_self = np.clip((d_mild - (0.23 + 0.22 * dark_pen)) / 0.16, 0.0, 1.0)
        d_cons = d_mild * np.maximum(support, crisp_self)

        out = _clean_local_postprocess(1.0 - d_cons)
        if out.shape[:2] != (h0, w0):
            out = cv2.resize(out, (w0, h0), interpolation=cv2.INTER_CUBIC)
        out = cleanup_lineart_levels(out)

        if use_cache:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_out = cache_path.with_suffix(".tmp.png")
                Image.fromarray(out).save(tmp_out)
                tmp_out.replace(cache_path)
            except OSError:
                pass
        return out


# ---------------------------------------------------------------------------
# Engine 2: ZeroGPU High-Precision (FLUX.1-Kontext-Dev, optional HF Token)
# ---------------------------------------------------------------------------


def _detect_system_proxy() -> str | None:
    """Detect active HTTP(S) proxy from environment or OS settings without mutating os.environ."""
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    try:
        proxies = urllib.request.getproxies() or {}
    except Exception:
        return None
    raw = (proxies.get("https") or proxies.get("http") or "").strip()
    if not raw:
        return None
    if "://" not in raw:
        raw = f"http://{raw}"
    return raw


@contextmanager
def _scoped_proxy_env(proxy_url: str | None):
    """Temporarily set proxy env vars for libraries that only read os.environ (e.g. gradio_client)."""
    if not proxy_url:
        yield
        return
    keys = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")
    prev = {k: os.environ.get(k) for k in keys}
    try:
        os.environ.setdefault("HTTP_PROXY", proxy_url)
        os.environ.setdefault("HTTPS_PROXY", proxy_url)
        no_proxy = (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").strip()
        if "127.0.0.1" not in no_proxy:
            os.environ["NO_PROXY"] = f"{no_proxy},127.0.0.1,localhost".lstrip(",")
        yield
    finally:
        for k, val in prev.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def _validate_base_url(url: str) -> str:
    """Allow only HTTPS URLs (no creds/metadata IP) or loopback HTTP URLs."""
    text = (url or "").strip().rstrip("/")
    if not text:
        return ""
    parsed = urlparse(text)
    if parsed.username or parsed.password:
        raise ValueError("接口地址不允许包含用户名或密码。")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("接口地址缺少有效主机名。")
    if host in ("169.254.169.254", "metadata.google.internal"):
        raise ValueError("不允许使用云元数据地址作为接口地址。")
    scheme = (parsed.scheme or "").lower()
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    if scheme == "https":
        return text
    if scheme == "http" and is_loopback:
        return text
    raise ValueError("接口地址必须使用 https://，本机调试仅允许 http://127.0.0.1 或 http://localhost。")


def _check_override_key_isolation(provider: str, api_key: Optional[str], base_url: Optional[str]) -> None:
    """Prevent forwarding a saved API key to an ad-hoc base_url pointing at a different host."""
    if not (base_url and base_url.strip()):
        return
    req_url = _validate_base_url(base_url)
    if api_key and api_key.strip():
        return
    if not load_provider_key(provider):
        return
    saved_url = load_provider_base_url(provider)
    p_req = urlparse(req_url)
    p_sav = urlparse(saved_url)
    if (p_req.scheme.lower(), p_req.netloc.lower()) != (p_sav.scheme.lower(), p_sav.netloc.lower()):
        raise ValueError("更换接口地址时请同时提供对应 API Key，或先保存新地址后再提线。")


def _prune_cache_dir(root: Path, max_bytes: int = 300 * 1024 * 1024) -> None:
    try:
        if not root.is_dir():
            return
        files: list[tuple[float, int, Path]] = []
        total = 0
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if p.name.endswith(".tmp.png") or ".tmp." in p.name:
                if time.time() - st.st_mtime > 600:
                    p.unlink(missing_ok=True)
                continue
            files.append((st.st_mtime, st.st_size, p))
            total += st.st_size
        if total <= max_bytes:
            return
        files.sort(key=lambda item: item[0])
        for _, sz, p in files:
            if total <= max_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total -= sz
            except OSError:
                pass
    except OSError:
        pass


def _save_cache_png_atomic(cache_path: Path, arr: np.ndarray) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = cache_path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}.png")
        Image.fromarray(arr).save(tmp_out, format="PNG")
        os.replace(tmp_out, cache_path)
        _prune_cache_dir(cache_path.parent)
    except OSError:
        pass


def _ensure_system_proxy_env() -> str | None:
    """Backward-compatible alias that returns detected proxy without mutating global env."""
    return _detect_system_proxy()


def _first_path(value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if value.get("path"):
            return str(value["path"])
        for key in ("image", "value"):
            if key in value:
                found = _first_path(value[key])
                if found:
                    return found
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _first_path(item)
            if found:
                return found
    return None


def extract_zerogpu_lineart(
    rgb: np.ndarray,
    *,
    token: Optional[str] = None,
    seed: int = 0,
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
) -> np.ndarray:
    """Call Hugging Face ZeroGPU FLUX.1-Kontext-Dev (HF Token is optional; blank = anonymous trial)."""
    src_rgb = _ensure_rgb_u8(rgb)
    h, w = src_rgb.shape[:2]
    cache_path = _cache_file(src_rgb, "zerogpu_kontext", f"s{seed}", cache_dir)

    if use_cache and cache_path.is_file():
        try:
            with Image.open(cache_path) as cached_im:
                if cached_im.size == (w, h):
                    return np.asarray(cached_im.convert("L"), dtype=np.uint8)
        except OSError:
            pass

    hf_token = load_hf_token(token)
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:
        raise RuntimeError(
            "缺少 gradio_client 依赖。请重新运行「启动GoldTrace.cmd」自动补齐依赖。"
        ) from exc

    with _EXTRACT_LOCK:
        if use_cache and cache_path.is_file():
            try:
                with Image.open(cache_path) as cached_im:
                    if cached_im.size == (w, h):
                        return np.asarray(cached_im.convert("L"), dtype=np.uint8)
            except OSError:
                pass

        with tempfile.TemporaryDirectory(prefix="goldtrace_zerogpu_") as tmp:
            src_png = Path(tmp) / "input.png"
            Image.fromarray(src_rgb).save(src_png)
            proxy_used = _detect_system_proxy()
            try:
                with _scoped_proxy_env(proxy_used):
                    client = Client(KONTEXT_SPACE, token=hf_token, verbose=False) if hf_token else Client(KONTEXT_SPACE, verbose=False)
                    result = client.predict(
                        handle_file(str(src_png)),
                        KONTEXT_PROMPT,
                        int(seed),
                        False,
                        2.5,
                        28,
                        api_name="/infer",
                    )
            except Exception as exc:
                raw_msg = str(exc)
                if hf_token:
                    raw_msg = raw_msg.replace(hf_token, "<redacted>")
                lower = raw_msg.lower()
                if "quota" in lower or "zerogpu" in lower or "unauthenticated" in lower:
                    if not hf_token:
                        raise RuntimeError(
                            "ZeroGPU 匿名免费额度已用完。请在工作室右侧「ZeroGPU 高精提线」填入免费 Hugging Face Token"
                            "（https://huggingface.co/settings/tokens，每天约 5 分钟免费额度）。"
                        ) from exc
                    raise RuntimeError(
                        "Hugging Face 免费 ZeroGPU 今日额度已用完（免费账号每天约 5 分钟，次日自动重置）。"
                        "请稍后重试，或更换一个免费 Hugging Face Token。"
                    ) from exc
                if "401" in lower or "unauthorized" in lower or ("invalid" in lower and "token" in lower):
                    raise RuntimeError(
                        "Hugging Face Token 无效或已失效，请重新填写有效 Token，或清空 Token 后匿名试跑。"
                    ) from exc
                if "10060" in raw_msg or "timed out" in lower or "connecttimeout" in lower or "connecterror" in lower:
                    proxy_note = f"（已读取系统代理 {proxy_used}）" if proxy_used else "（未检测到系统代理）"
                    raise RuntimeError(
                        f"连接 Hugging Face 超时{proxy_note}。请确认代理软件已开启「系统代理」或「TUN 模式」后重试。"
                    ) from exc
                raise RuntimeError(f"ZeroGPU 高精引擎调用失败：{raw_msg[:300]}") from exc

            out_path = _first_path(result)
            if not out_path or not os.path.isfile(out_path):
                raise RuntimeError("ZeroGPU 未返回线稿图像，请稍后重试。")

            with Image.open(out_path) as out_im:
                out_im = out_im.convert("RGB")
                if out_im.size != (w, h):
                    out_im = out_im.resize((w, h), Image.Resampling.LANCZOS)
                cleaned = cleanup_lineart_levels(np.asarray(out_im.convert("L"), dtype=np.uint8))

        if use_cache:
            _save_cache_png_atomic(cache_path, cleaned)
        return cleaned


# ---------------------------------------------------------------------------
# Local comb8 non-rigid edge alignment (used for ZeroGPU Kontext)
# ---------------------------------------------------------------------------

def _ink_of(gray: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - gray.astype(np.float32) / 255.0, 0.0, 1.0)


def _color_edges_rgb(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(_ensure_rgb_u8(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = cv2.bilateralFilter(lab, 7, 25, 7)
    sq_sum = np.zeros(lab.shape[:2], dtype=np.float32)
    for c in range(3):
        gx = cv2.Scharr(lab[:, :, c], cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(lab[:, :, c], cv2.CV_32F, 0, 1)
        sq_sum += gx * gx + gy * gy
    mag = np.sqrt(sq_sum)
    norm = float(np.percentile(mag, 99.5)) + 1e-6
    return np.clip(mag / norm, 0.0, 1.0)


def _soft_dt(mask: np.ndarray, sigma: float) -> np.ndarray:
    dist = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 5)
    return np.exp(-(dist * dist) / (2.0 * sigma * sigma)).astype(np.float32)


def _block_shift_field(
    src_ink: np.ndarray,
    tgt_edges: np.ndarray,
    *,
    bs: int = 96,
    step: int = 32,
    search: int = 8,
    sigma: float = 3.0,
    min_mass: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = src_ink.shape
    tb = (tgt_edges > 0.25).astype(np.uint8)
    tsoft = _soft_dt(tb, sigma)
    pad = search + 2
    tpad = cv2.copyMakeBorder(tsoft, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    srcpad = cv2.copyMakeBorder(src_ink, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)

    ys = list(range(0, h, step))
    xs = list(range(0, w, step))
    fx = np.zeros((len(ys), len(xs)), dtype=np.float32)
    fy = np.zeros((len(ys), len(xs)), dtype=np.float32)
    conf = np.zeros((len(ys), len(xs)), dtype=np.float32)

    def _para(sm: float, s0: float, sp: float) -> float:
        den = sm - 2.0 * s0 + sp
        if abs(den) < 1e-8:
            return 0.0
        return float(np.clip(0.5 * (sm - sp) / den, -0.6, 0.6))

    d_range = np.arange(-search, search + 1, dtype=np.float32)
    dx_grid, dy_grid = np.meshgrid(d_range, d_range)
    penalty = (0.0015 * (dx_grid * dx_grid + dy_grid * dy_grid)).astype(np.float32)
    tpad_f32 = np.ascontiguousarray(tpad, dtype=np.float32)
    srcpad_f32 = np.ascontiguousarray(srcpad, dtype=np.float32)
    side_len = 2 * search + 1

    for iy, y in enumerate(ys):
        y0, y1 = y, min(h, y + bs)
        for ix, x in enumerate(xs):
            x0, x1 = x, min(w, x + bs)
            patch = np.ascontiguousarray(srcpad_f32[y0 + pad:y1 + pad, x0 + pad:x1 + pad])
            mass = float(patch.sum())
            if mass < min_mass:
                continue
            t_win = np.ascontiguousarray(
                tpad_f32[y0 + pad - search:y1 + pad + search, x0 + pad - search:x1 + pad + search]
            )
            cc = cv2.matchTemplate(t_win, patch, cv2.TM_CCORR)
            scores = cc * (1.0 / (mass + 1e-6)) - penalty
            flat_idx = int(np.argmax(scores))
            by_idx, bx_idx = divmod(flat_idx, side_len)
            best = float(scores[by_idx, bx_idx])
            bdx = bx_idx - search
            bdy = by_idx - search
            ox = oy = 0.0
            if 0 < bx_idx < side_len - 1:
                ox = _para(float(scores[by_idx, bx_idx - 1]), best, float(scores[by_idx, bx_idx + 1]))
            if 0 < by_idx < side_len - 1:
                oy = _para(float(scores[by_idx - 1, bx_idx]), best, float(scores[by_idx + 1, bx_idx]))
            fx[iy, ix] = bdx + ox
            fy[iy, ix] = bdy + oy
            zero = float(scores[search, search])
            conf[iy, ix] = max(0.0, best - zero) * min(1.0, mass / 80.0) + 0.05

    w_u = cv2.resize(conf, (w, h), interpolation=cv2.INTER_LINEAR)
    dx_u = cv2.resize(fx * conf, (w, h), interpolation=cv2.INTER_LINEAR) / (w_u + 1e-6)
    dy_u = cv2.resize(fy * conf, (w, h), interpolation=cv2.INTER_LINEAR) / (w_u + 1e-6)
    return dx_u.astype(np.float32), dy_u.astype(np.float32)


def _smooth_cap(dx: np.ndarray, dy: np.ndarray, sigma: float, cap: float) -> tuple[np.ndarray, np.ndarray]:
    dx_s = cv2.GaussianBlur(dx, (0, 0), sigma)
    dy_s = cv2.GaussianBlur(dy, (0, 0), sigma)
    mag = np.sqrt(dx_s * dx_s + dy_s * dy_s)
    scale = np.minimum(1.0, cap / (mag + 1e-6))
    return (dx_s * scale).astype(np.float32), (dy_s * scale).astype(np.float32)


def _warp_by_shift(img: np.ndarray, dx: np.ndarray, dy: np.ndarray, *, border: int = 255) -> np.ndarray:
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(
        img, gx - dx, gy - dy, cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=border,
    )


def overlap_metrics(line_gray: np.ndarray, target_edges: np.ndarray) -> dict[str, float]:
    ink = _ink_of(line_gray) > 0.35
    edges = (target_edges > 0.22).astype(np.uint8)
    dist = cv2.distanceTransform((1 - edges).astype(np.uint8), cv2.DIST_L2, 5)
    n = int(ink.sum())
    if n == 0:
        return {"n": 0, "within1": 0.0, "within2": 0.0, "within4": 0.0, "median": 0.0, "mean": 0.0}
    d = dist[ink]
    return {
        "n": n,
        "within1": round(float((d <= 1.0).mean()) * 100.0, 2),
        "within2": round(float((d <= 2.0).mean()) * 100.0, 2),
        "within4": round(float((d <= 4.0).mean()) * 100.0, 2),
        "median": round(float(np.median(d)), 2),
        "mean": round(float(d.mean()), 2),
    }


def _strip_outer_frame_lines(gray: np.ndarray) -> np.ndarray:
    """Remove artificial straight rectangular manga-panel border lines drawn by diffusion models near image edges."""
    out = gray.copy()
    h, w = out.shape[:2]
    if h < 64 or w < 64:
        return out
    ink = (out < 210).astype(np.uint8)
    margin_y = max(6, int(round(h * 0.045)))
    margin_x = max(6, int(round(w * 0.045)))

    # Clear horizontal frame lines in top/bottom 4.5% bands where a row has >= 42% ink coverage
    for band_rows in (range(0, margin_y), range(h - margin_y, h)):
        rows = list(band_rows)
        cov = ink[rows, :].mean(axis=1)
        hit = np.where(cov >= 0.42)[0]
        if hit.size:
            for idx in hit:
                r = rows[int(idx)]
                r0, r1 = max(0, r - 2), min(h, r + 3)
                # Only wipe pixels that belong to long horizontal runs (>= 22% of width)
                seg_ink = (out[r0:r1, :] < 210).any(axis=0).astype(np.uint8)
                # Bridge small 6px gaps along the border line
                bridged = cv2.morphologyEx(seg_ink.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, 13), np.uint8)).ravel()
                num, labels, stats, _ = cv2.connectedComponentsWithStats(bridged.reshape(1, -1), connectivity=8)
                for cid in range(1, num):
                    if stats[cid, cv2.CC_STAT_WIDTH] >= int(w * 0.22):
                        cols = np.where(labels.ravel() == cid)[0]
                        out[r0:r1, cols] = 255

    # Clear vertical frame lines in left/right 4.5% bands where a col has >= 42% ink coverage
    ink = (out < 210).astype(np.uint8)
    for band_cols in (range(0, margin_x), range(w - margin_x, w)):
        cols = list(band_cols)
        cov = ink[:, cols].mean(axis=0)
        hit = np.where(cov >= 0.42)[0]
        if hit.size:
            for idx in hit:
                c = cols[int(idx)]
                c0, c1 = max(0, c - 2), min(w, c + 3)
                seg_ink = (out[:, c0:c1] < 210).any(axis=1).astype(np.uint8)
                bridged = cv2.morphologyEx(seg_ink.reshape(-1, 1), cv2.MORPH_CLOSE, np.ones((13, 1), np.uint8)).ravel()
                num, labels, stats, _ = cv2.connectedComponentsWithStats(bridged.reshape(-1, 1), connectivity=8)
                for cid in range(1, num):
                    if stats[cid, cv2.CC_STAT_HEIGHT] >= int(h * 0.22):
                        rws = np.where(labels.ravel() == cid)[0]
                        out[rws, c0:c1] = 255
    return out


def _crop_ai_letterbox(source_rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """If the diffusion model padded blank white letterbox strips at top/bottom/left/right
    while the source image has active edges near those borders, crop the blank margins off
    before resizing so line art extends all the way to the board edge."""
    gh, gw = gray.shape[:2]
    sh, sw = source_rgb.shape[:2]
    if gh < 64 or gw < 64 or sh < 64 or sw < 64:
        return gray
    ink = gray < 220
    row_has = ink.mean(axis=1) > 0.002
    col_has = ink.mean(axis=0) > 0.002
    if not np.any(row_has) or not np.any(col_has):
        return gray
    r0 = int(np.argmax(row_has))
    r1 = int(gh - 1 - np.argmax(row_has[::-1]))
    c0 = int(np.argmax(col_has))
    c1 = int(gw - 1 - np.argmax(col_has[::-1]))

    # Check source edge activity near borders
    src_edges = _color_edges_rgb(cv2.resize(source_rgb, (min(512, sw), min(512, sh)), interpolation=cv2.INTER_AREA))
    eh, ew = src_edges.shape[:2]
    top_src = float(src_edges[: max(4, eh // 20), :].mean()) > 0.02
    bot_src = float(src_edges[eh - max(4, eh // 20) :, :].mean()) > 0.02
    lft_src = float(src_edges[:, : max(4, ew // 20)].mean()) > 0.02
    rgt_src = float(src_edges[:, ew - max(4, ew // 20) :].mean()) > 0.02

    max_pad_y = int(round(gh * 0.14))
    max_pad_x = int(round(gw * 0.14))
    y0 = r0 if (top_src and 3 <= r0 <= max_pad_y) else 0
    y1 = (r1 + 1) if (bot_src and 3 <= (gh - 1 - r1) <= max_pad_y) else gh
    x0 = c0 if (lft_src and 3 <= c0 <= max_pad_x) else 0
    x1 = (c1 + 1) if (rgt_src and 3 <= (gw - 1 - c1) <= max_pad_x) else gw

    if (y0 > 0 or y1 < gh or x0 > 0 or x1 < gw) and (y1 - y0) >= int(gh * 0.72) and (x1 - x0) >= int(gw * 0.72):
        return gray[y0:y1, x0:x1]
    return gray


def _global_ecc_prealign(
    work_gray: np.ndarray,
    edges_smooth: np.ndarray,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Optional Stage-0 global affine ECC pre-alignment to remove uniform shift/zoom drift."""
    wh, ww = work_gray.shape[:2]
    scale = min(1.0, 512.0 / float(max(wh, ww)))
    ew = max(64, int(round(ww * scale)))
    eh = max(64, int(round(wh * scale)))
    tpl = cv2.GaussianBlur(cv2.resize(edges_smooth, (ew, eh), interpolation=cv2.INTER_AREA), (0, 0), 2.5)
    mov = cv2.GaussianBlur(cv2.resize(_ink_of(work_gray), (ew, eh), interpolation=cv2.INTER_AREA), (0, 0), 2.5)
    if float(tpl.max()) < 1e-4 or float(mov.max()) < 1e-4:
        return work_gray, None
    tpl = (tpl / float(tpl.max())).astype(np.float32)
    mov = (mov / float(mov.max())).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
    try:
        cv2.findTransformECC(tpl, mov, warp, cv2.MOTION_AFFINE, crit, None, 5)
    except cv2.error:
        return work_gray, None
    # Guard against wild warps: allow at most +-4% scale/shear and +-5% translation
    if (
        abs(float(warp[0, 0]) - 1.0) > 0.045
        or abs(float(warp[1, 1]) - 1.0) > 0.045
        or abs(float(warp[0, 1])) > 0.03
        or abs(float(warp[1, 0])) > 0.03
        or abs(float(warp[0, 2])) > ew * 0.05
        or abs(float(warp[1, 2])) > eh * 0.05
    ):
        return work_gray, None
    # Scale warp translation to work_gray resolution
    warp_w = warp.copy()
    warp_w[0, 2] /= scale
    warp_w[1, 2] /= scale
    cand = cv2.warpAffine(
        work_gray,
        warp_w,
        (ww, wh),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    m_before = overlap_metrics(work_gray, edges_smooth)
    m_after = overlap_metrics(cand, edges_smooth)
    if m_after["within2"] >= m_before["within2"] + 0.5 and m_after["median"] <= m_before["median"] + 0.05:
        return cand, warp_w
    return work_gray, None


def align_lineart_comb8(
    source_rgb: np.ndarray,
    lineart_gray: np.ndarray,
    *,
    max_shift: float = 14.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    src_rgb = _ensure_rgb_u8(source_rgb)
    h, w = src_rgb.shape[:2]
    # Do not strip edge bands or crop blank margins: both delete real artwork lines near the board edge.
    gray = _ensure_gray_u8(lineart_gray)
    if gray.shape[:2] != (h, w):
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_LANCZOS4)

    long_edge = max(h, w)
    work_scale = min(1.0, 1280.0 / float(long_edge))
    if work_scale < 0.999:
        ww, wh = max(64, int(round(w * work_scale))), max(64, int(round(h * work_scale)))
        work_rgb = cv2.resize(src_rgb, (ww, wh), interpolation=cv2.INTER_AREA)
        work_gray = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA)
    else:
        ww, wh = w, h
        work_rgb = src_rgb
        work_gray = gray

    work_cap = max(3.0, float(max_shift) * work_scale)
    edges = _color_edges_rgb(work_rgb)
    edges_smooth = cv2.GaussianBlur(edges, (0, 0), 0.8)
    before = overlap_metrics(work_gray, edges_smooth)

    # Stage 0: Global affine ECC pre-alignment (removes global translation / slight zoom drift)
    work_gray0, ecc_warp = _global_ecc_prealign(work_gray, edges_smooth)

    # Stage 1: Coarse block shift
    ink0 = _ink_of(work_gray0)
    dx1, dy1 = _block_shift_field(
        ink0, edges_smooth, bs=96, step=32, search=max(5, int(round(work_cap))), sigma=3.0, min_mass=22.0,
    )
    dx1, dy1 = _smooth_cap(dx1, dy1, sigma=20.0, cap=work_cap)
    warped1 = _warp_by_shift(work_gray0, dx1, dy1)

    # Stage 2: Medium block shift
    ink1 = _ink_of(warped1)
    dx2, dy2 = _block_shift_field(
        ink1, edges_smooth, bs=48, step=16, search=max(3, int(round(work_cap * 0.5))), sigma=2.0, min_mass=10.0,
    )
    dx2, dy2 = _smooth_cap(dx2, dy2, sigma=10.0, cap=work_cap * 0.55)

    gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(wh, dtype=np.float32))
    dx12 = cv2.remap(dx1, gx - dx2, gy - dy2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + dx2
    dy12 = cv2.remap(dy1, gx - dx2, gy - dy2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + dy2
    warped2 = _warp_by_shift(work_gray0, dx12, dy12)

    # Stage 3: Fine local edge snap (snaps residual 2-5px parallel offsets onto crisp outlines)
    ink2 = _ink_of(warped2)
    dx3, dy3 = _block_shift_field(
        ink2, edges_smooth, bs=24, step=8, search=max(2, min(5, int(round(work_cap * 0.35)))), sigma=1.2, min_mass=6.0,
    )
    dx3, dy3 = _smooth_cap(dx3, dy3, sigma=5.0, cap=min(5.0, work_cap * 0.4))

    dx_total = cv2.remap(dx12, gx - dx3, gy - dy3, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + dx3
    dy_total = cv2.remap(dy12, gx - dx3, gy - dy3, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + dy3
    dx_total, dy_total = _smooth_cap(dx_total, dy_total, sigma=4.5, cap=work_cap)

    work_aligned = cleanup_lineart_levels(_warp_by_shift(work_gray0, dx_total, dy_total))
    after = overlap_metrics(work_aligned, edges_smooth)

    base_full = gray
    if ecc_warp is not None:
        warp_full = ecc_warp.copy()
        warp_full[0, 2] /= work_scale
        warp_full[1, 2] /= work_scale
        base_full = cv2.warpAffine(
            gray,
            warp_full,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )

    if work_scale < 0.999:
        dx_full = cv2.resize(dx_total, (w, h), interpolation=cv2.INTER_LINEAR) / work_scale
        dy_full = cv2.resize(dy_total, (w, h), interpolation=cv2.INTER_LINEAR) / work_scale
        aligned_full = cleanup_lineart_levels(_warp_by_shift(base_full, dx_full, dy_full))
    else:
        aligned_full = work_aligned

    max_disp = float(np.sqrt(dx_total * dx_total + dy_total * dy_total).max() / work_scale)
    info = {
        "before_within2": before["within2"],
        "after_within2": after["within2"],
        "before_median_px": before["median"],
        "after_median_px": after["median"],
        "max_disp_px": round(max_disp, 2),
    }
    return aligned_full, info


def render_gold_overlay(source_rgb: np.ndarray, lineart_gray: np.ndarray) -> np.ndarray:
    src = _ensure_rgb_u8(source_rgb).astype(np.float32)
    h, w = src.shape[:2]
    gray = _ensure_gray_u8(lineart_gray)
    if gray.shape[:2] != (h, w):
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_LANCZOS4)
    alpha = np.clip((245.0 - gray.astype(np.float32)) / 215.0, 0.0, 1.0)[..., None]
    gold_rgb = np.array([232.0, 194.0, 92.0], dtype=np.float32).reshape(1, 1, 3)
    out = src * (1.0 - alpha) + gold_rgb * alpha
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)



# ---------------------------------------------------------------------------
# Upgraded Built-In Local Line-Art Extractor (Zero External AI / Zero Network)
# ---------------------------------------------------------------------------

def _remove_small_ink_components(ink_bin: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return ink_bin
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink_bin.astype(np.uint8), connectivity=8)
    if n <= 1:
        return ink_bin
    keep = np.zeros(n, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_area).astype(np.uint8)
    return keep[labels]


def extract_builtin_local_lineart(rgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Upgraded built-in local line-art extractor (no external AI, no network).

    Auto-detects input style:
      - Case A (B&W line art / sketch / logo on light background): illumination-normalized
        soft thresholding + micro-speckle removal to preserve razor-sharp original ink.
      - Case B (simple / flat / cel-shaded illustration or colored graphic): multi-pass
        edge-preserving bilateral smoothing + Lab chrominance/luminance color-boundary edges
        + clean XDoG structural lines + speckle cleanup + 1-px micro-gap closing.
    """
    src = _ensure_rgb_u8(rgb)
    h, w = src.shape[:2]
    hsv = cv2.cvtColor(src, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)

    mean_sat = float(sat.mean())
    p90_sat = float(np.percentile(sat, 90))
    light_ratio = float(np.mean(gray >= 200))
    dark_ratio = float(np.mean(gray < 140))

    # Case A: Already clean B&W line art / sketch / logo on light background
    if mean_sat < 22.0 and p90_sat < 52.0 and light_ratio >= 0.52 and dark_ratio >= 0.004:
        bg_sigma = max(13.0, min(h, w) / 28.0)
        bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), bg_sigma)
        norm = np.clip(gray.astype(np.float32) * 255.0 / np.maximum(bg, 32.0), 0.0, 255.0)
        # Preserve original stroke darkness while whitening paper background cleanly
        ink = np.clip((232.0 - norm) / 145.0, 0.0, 1.0)
        ink = np.where(ink < 0.14, 0.0, np.clip((ink - 0.14) / 0.52, 0.0, 1.0))
        bin_mask = (ink > 0.25).astype(np.uint8)
        bin_mask = _remove_small_ink_components(bin_mask, max(4, int(round((h * w) / 260000.0))))
        cleaned = np.where(bin_mask > 0, np.clip((1.0 - ink) * 255.0, 0.0, 255.0), 255.0).astype(np.uint8)
        cleaned = cleanup_lineart_levels(cleaned)
        return cleaned, {
            "engine": "builtin",
            "detected_type": "bw_lineart",
            "mean_sat": round(mean_sat, 2),
            "aligned": True,
        }

    # Case B: Colored simple / flat / cel-shaded illustration or graphic
    long_edge = max(h, w)
    target_long = int(np.clip(long_edge, 800, 1400))
    scale = float(target_long) / float(long_edge)
    if abs(scale - 1.0) > 0.03:
        ww, wh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        work = cv2.resize(src, (ww, wh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4)
    else:
        ww, wh = w, h
        work = src

    # Multi-pass edge-preserving smoothing to flatten gradients & JPEG noise
    sm = cv2.bilateralFilter(work, 9, 42, 9)
    sm = cv2.bilateralFilter(sm, 7, 26, 7)

    # 1) Lab color-boundary edges (boost chrominance so flat color shifts read clearly)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)
    gx_l = cv2.Scharr(lab[:, :, 0], cv2.CV_32F, 1, 0) / 32.0
    gy_l = cv2.Scharr(lab[:, :, 0], cv2.CV_32F, 0, 1) / 32.0
    gx_a = cv2.Scharr(lab[:, :, 1], cv2.CV_32F, 1, 0) / 32.0
    gy_a = cv2.Scharr(lab[:, :, 1], cv2.CV_32F, 0, 1) / 32.0
    gx_b = cv2.Scharr(lab[:, :, 2], cv2.CV_32F, 1, 0) / 32.0
    gy_b = cv2.Scharr(lab[:, :, 2], cv2.CV_32F, 0, 1) / 32.0
    lab_grad = np.sqrt(
        (gx_l * gx_l + gy_l * gy_l)
        + 1.65 * (gx_a * gx_a + gy_a * gy_a + gx_b * gx_b + gy_b * gy_b)
    )
    g_p98 = float(np.percentile(lab_grad, 98.5)) + 1e-6
    color_edge = np.clip(lab_grad / max(g_p98 * 0.72, 10.0), 0.0, 1.0)
    # Suppress low-level gradient fuzz cleanly
    color_edge = np.where(color_edge < 0.24, 0.0, np.clip((color_edge - 0.24) / 0.42, 0.0, 1.0))

    # 2) Clean XDoG structural lines on smoothed luminance
    lum = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(lum, (0, 0), 0.85)
    g2 = cv2.GaussianBlur(lum, (0, 0), 1.45)
    dog = g1 - 0.98 * g2
    # Negative response = dark ink line on lighter surround
    xdog_ink = np.clip((-dog - 0.016) / 0.055, 0.0, 1.0)

    # 3) Combine & suppress isolated micro-speckles + bridge 1-px gaps
    combined = np.maximum(xdog_ink, color_edge * 0.92)
    # Thin slightly to avoid overly fat double-edges on color boundaries
    ink_bin = (combined >= 0.34).astype(np.uint8)
    k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    ink_closed = cv2.morphologyEx(ink_bin, cv2.MORPH_CLOSE, k_cross, iterations=1)
    min_comp = max(10, int(round((ww * wh) / 95000.0)))
    ink_clean = _remove_small_ink_components(ink_closed, min_comp)

    # Reconstruct crisp anti-aliased black-on-white strokes
    soft = cv2.GaussianBlur(combined, (3, 3), 0.55)
    out_ink = np.where(ink_clean > 0, np.clip(np.maximum(soft, 0.68), 0.0, 1.0), 0.0)
    out_gray = np.clip((1.0 - out_ink) * 255.0, 0.0, 255.0).astype(np.uint8)

    if (ww, wh) != (w, h):
        out_gray = cv2.resize(out_gray, (w, h), interpolation=cv2.INTER_AREA if ww > w else cv2.INTER_LANCZOS4)
    out_gray = cleanup_lineart_levels(out_gray)
    return out_gray, {
        "engine": "builtin",
        "detected_type": "color_illustration",
        "mean_sat": round(mean_sat, 2),
        "aligned": True,
    }



# ---------------------------------------------------------------------------
# Multi-provider cloud line-art engines (ModelScope / NVIDIA NIM / Gemini /
# OpenAI-compatible) + Gemini/GPT web-membership bridge.
# Every cloud or external result goes through cleanup_lineart_levels + comb8.
# ---------------------------------------------------------------------------

import base64
import io
import json
import time

CLOUD_PROVIDERS: tuple[str, ...] = ("modelscope", "nvidia_nim", "zerogpu", "gemini", "openai_compat")
ALL_LINEART_ENGINES: tuple[str, ...] = ("builtin", "local_offline") + CLOUD_PROVIDERS

BRIDGE_PROMPT = (
    "请把这张图转换成干净的纯黑白线稿：纯白背景、只保留黑色清晰连续的轮廓线，"
    "严格保持原图的构图、人物姿势、五官、发型、服装细节和背景位置 1:1 不变，不要裁剪、不要改变比例、不要添加文字或签名。"
    "去掉所有颜色、阴影、渐变、光效、纹理和网点。输出与原图相同比例的图片。\n"
    "Convert this image into clean pure black-and-white line art on a pure white background. "
    "Keep the exact composition, pose, facial features, hair, clothing details and background positions 1:1; "
    "do not crop, rescale, add text or signatures. Remove all colors, shading, gradients, lighting, textures and screentones. "
    "Output an image with the same aspect ratio as the input."
)

PROVIDER_META: dict[str, dict[str, Any]] = {
    "modelscope": {
        "label": "魔搭 ModelScope · Qwen-Image-Edit-2511（国内免翻墙免费）",
        "short": "魔搭 ModelScope",
        "default_model": "Qwen/Qwen-Image-Edit-2511",
        "default_base_url": "https://api-inference.modelscope.cn/v1",
        "doc_url": "https://modelscope.cn/my/myaccesstoken",
        "key_hint": "粘贴魔搭 Access Token（ms-…）",
        "note": "国内直连；需绑定已实名的阿里云账号，每天有免费魔粒额度。",
        "needs_key": True,
    },
    "nvidia_nim": {
        "label": "NVIDIA NIM · FLUX.1-Kontext-Dev（免费 40次/分）",
        "short": "NVIDIA NIM",
        "default_model": "black-forest-labs/flux.1-kontext-dev",
        "default_base_url": "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-kontext-dev",
        "doc_url": "https://build.nvidia.com/black-forest-labs/flux_1-kontext-dev",
        "key_hint": "粘贴 NVIDIA API Key（nvapi-…）",
        "note": "与 ZeroGPU 同款 FLUX.1-Kontext-Dev；免费额度仅限个人测试/非商用，国内通常需要代理。",
        "needs_key": True,
    },
    "zerogpu": {
        "label": "Hugging Face ZeroGPU · FLUX.1-Kontext-Dev",
        "short": "ZeroGPU",
        "default_model": KONTEXT_SPACE,
        "default_base_url": "",
        "doc_url": "https://huggingface.co/settings/tokens",
        "key_hint": "可选：粘贴免费 HF Token（留空可匿名试跑）",
        "note": "Token 可选；免费账号每天约 5 分钟额度，国内通常需要代理。",
        "needs_key": False,
    },
    "gemini": {
        "label": "Google Gemini API · Nano Banana / 图像编辑",
        "short": "Gemini API",
        "default_model": "gemini-2.5-flash-image",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "doc_url": "https://aistudio.google.com/apikey",
        "key_hint": "粘贴 Gemini API Key（AIza…）",
        "note": "模型 ID 可改成 gemini-nano-banana-3 等新模型；国内通常需要代理。",
        "needs_key": True,
    },
    "openai_compat": {
        "label": "OpenAI / 自定义兼容 API（GPT Image / 中转站）",
        "short": "OpenAI 兼容",
        "default_model": "gpt-image-1",
        "default_base_url": "https://api.openai.com/v1",
        "doc_url": "https://platform.openai.com/api-keys",
        "key_hint": "粘贴 OpenAI 或中转站 API Key（sk-…）",
        "note": "调用 {Base URL}/images/edits；可填任意兼容中转站。DeepSeek 官方暂无图生图接口。",
        "needs_key": True,
    },
}

_PROVIDER_KEY_ENV = {
    "modelscope": ("MODELSCOPE_API_TOKEN", "MODELSCOPE_SDK_TOKEN"),
    "nvidia_nim": ("NVIDIA_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai_compat": ("OPENAI_API_KEY",),
}


def provider_config_path() -> Path:
    override = os.environ.get("GOLDTRACE_PROVIDER_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".goldtrace" / "lineart_providers.json"


def _read_provider_config() -> dict[str, Any]:
    path = provider_config_path()
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                data.setdefault("providers", {})
                if not isinstance(data["providers"], dict):
                    data["providers"] = {}
                return data
    except (OSError, ValueError):
        pass
    return {"provider": "", "providers": {}}


def _write_provider_config(data: dict[str, Any]) -> None:
    path = provider_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    tmp.replace(path)
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def normalize_provider(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    v = str(value).strip().lower().replace("-", "_")
    aliases = {
        "nvidia": "nvidia_nim", "nim": "nvidia_nim", "hf": "zerogpu", "huggingface": "zerogpu",
        "modelscope_cn": "modelscope", "openai": "openai_compat", "gpt": "openai_compat",
        "google": "gemini", "builtin_local": "builtin",
    }
    v = aliases.get(v, v)
    return v if v in ALL_LINEART_ENGINES else None


def load_selected_provider() -> str:
    chosen = normalize_provider(_read_provider_config().get("provider"))
    if chosen in CLOUD_PROVIDERS:
        return chosen  # type: ignore[return-value]
    return "zerogpu"


def _provider_entry(provider: str) -> dict[str, Any]:
    entry = _read_provider_config()["providers"].get(provider)
    return dict(entry) if isinstance(entry, dict) else {}


def load_provider_key(provider: str, explicit: Optional[str] = None) -> Optional[str]:
    if explicit and explicit.strip():
        return explicit.strip()
    if provider == "zerogpu":
        return load_hf_token()
    stored = str(_provider_entry(provider).get("api_key") or "").strip()
    if stored:
        return stored
    for env_key in _PROVIDER_KEY_ENV.get(provider, ()):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return None


def load_provider_model(provider: str, explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    stored = str(_provider_entry(provider).get("model") or "").strip()
    return stored or str(PROVIDER_META.get(provider, {}).get("default_model", ""))


def load_provider_base_url(provider: str, explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    stored = str(_provider_entry(provider).get("base_url") or "").strip()
    return stored or str(PROVIDER_META.get(provider, {}).get("default_base_url", ""))


def mask_provider_key(provider: str, key: Optional[str]) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "****"
    prefixes = {"modelscope": "ms-", "nvidia_nim": "nvapi-", "gemini": "AIza", "openai_compat": "sk-", "zerogpu": "hf_"}
    prefix = prefixes.get(provider, "")
    head = prefix if prefix and key.startswith(prefix) else key[:3]
    return f"{head}****{key[-4:]}"


def save_provider_config(
    provider: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    clear_key: bool = False,
) -> dict[str, Any]:
    data = _read_provider_config()
    chosen = normalize_provider(provider) if provider else None
    if provider and chosen not in CLOUD_PROVIDERS:
        raise ValueError("不支持的提线引擎。")
    if chosen:
        data["provider"] = chosen
    target = chosen or load_selected_provider()
    entry = data["providers"].get(target)
    entry = dict(entry) if isinstance(entry, dict) else {}
    if clear_key:
        entry.pop("api_key", None)
        if target == "zerogpu":
            save_hf_token("")
    elif api_key is not None and api_key.strip():
        entry["api_key"] = api_key.strip()
        if target == "zerogpu":
            save_hf_token(api_key.strip())
    if model is not None:
        if model.strip():
            entry["model"] = model.strip()
        else:
            entry.pop("model", None)
    if base_url is not None:
        if base_url.strip():
            entry["base_url"] = _validate_base_url(base_url)
        else:
            entry.pop("base_url", None)
    data["providers"][target] = entry
    _write_provider_config(data)
    return provider_status()


def provider_status() -> dict[str, Any]:
    status = standalone_status()
    selected = load_selected_provider()
    providers = []
    for pid in CLOUD_PROVIDERS:
        meta = PROVIDER_META[pid]
        key = load_provider_key(pid)
        providers.append({
            "id": pid,
            "label": meta["label"],
            "short": meta["short"],
            "default_model": meta["default_model"],
            "model": load_provider_model(pid),
            "default_base_url": meta["default_base_url"],
            "base_url": load_provider_base_url(pid),
            "has_key": bool(key),
            "masked_key": mask_provider_key(pid, key),
            "doc_url": meta["doc_url"],
            "key_hint": meta["key_hint"],
            "note": meta["note"],
            "needs_key": meta["needs_key"],
        })
    status.update({
        "provider": selected,
        "providers": providers,
        "bridge_prompt": BRIDGE_PROMPT,
    })
    return status


def _png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_ensure_rgb_u8(rgb)).save(buf, format="PNG")
    return buf.getvalue()


def _png_data_uri(rgb: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(rgb)).decode("ascii")


def _decode_image_bytes(data: bytes, label: str) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, rgba)
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise RuntimeError(f"{label}返回的内容不是有效图片。") from exc


def _b64_to_bytes(value: str) -> bytes:
    text = value.strip()
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    return base64.b64decode(text)


def _redact(text: str, *secrets: Optional[str]) -> str:
    out = str(text)
    for s in secrets:
        if s and len(s) >= 6:
            out = out.replace(s, "<redacted>")
    return out


def _http_error_message(provider_label: str, status: int, body: str, key: Optional[str], proxy_used: Optional[str]) -> str:
    snippet = _redact(body, key).strip().replace("\n", " ")
    if len(snippet) > 220:
        snippet = snippet[:220] + "…"
    if status in (401, 403):
        return f"{provider_label} 拒绝了请求（HTTP {status}）：API Key 无效、无权限或额度受限。{snippet}"
    if status == 402:
        return f"{provider_label} 额度不足（HTTP 402）。{snippet}"
    if status == 404:
        return f"{provider_label} 接口或模型不存在（HTTP 404），请检查模型 ID / Base URL。{snippet}"
    if status == 429:
        return f"{provider_label} 请求过于频繁或今日额度已用完（HTTP 429），请稍后重试。{snippet}"
    return f"{provider_label} 调用失败（HTTP {status}）。{snippet}"


def _network_error_message(provider_label: str, exc: Exception, proxy_used: Optional[str], key: Optional[str]) -> str:
    raw = _redact(str(exc), key)
    proxy_note = f"（已读取系统代理 {proxy_used}）" if proxy_used else "（未检测到系统代理）"
    return f"连接 {provider_label} 失败{proxy_note}：{raw[:200]}。如该服务需要代理，请开启代理软件的「系统代理」或「TUN 模式」后重试。"


def _post_json(client: Any, url: str, *, headers: dict[str, str], payload: dict[str, Any], label: str,
               key: Optional[str], proxy_used: Optional[str]) -> Any:
    import httpx
    try:
        resp = client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise RuntimeError(_network_error_message(label, exc, proxy_used, key)) from exc
    if resp.status_code >= 400:
        raise RuntimeError(_http_error_message(label, resp.status_code, resp.text, key, proxy_used))
    try:
        return resp.json()
    except ValueError as exc:
        raise RuntimeError(f"{label} 返回了无法解析的响应。") from exc


def _download_bytes(client: Any, url: str, label: str) -> bytes:
    import httpx
    try:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.content
    except httpx.HTTPError as exc:
        raise RuntimeError(f"下载 {label} 生成的线稿失败：{str(exc)[:160]}") from exc


def _prepare_cloud_input(rgb: np.ndarray, max_side: int = 1536) -> np.ndarray:
    src = _ensure_rgb_u8(rgb)
    h, w = src.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_side:
        return src
    scale = max_side / float(long_edge)
    return cv2.resize(src, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def _cloud_prompt() -> str:
    return KONTEXT_PROMPT


# ---- ModelScope ----------------------------------------------------------------

def _modelscope_size(rgb: np.ndarray) -> str:
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return "1024x1024"
    scale = (1024.0 * 1024.0 / float(w * h)) ** 0.5
    ow = max(512, min(1536, int(round(w * scale / 16.0)) * 16))
    oh = max(512, min(1536, int(round(h * scale / 16.0)) * 16))
    return f"{ow}x{oh}"


def build_modelscope_request(
    rgb: np.ndarray,
    *,
    model: str,
    seed: int = 0,
    list_image_url: Optional[bool] = None,
    include_size: bool = True,
) -> dict[str, Any]:
    uri = _png_data_uri(_prepare_cloud_input(rgb))
    use_list = list_image_url if list_image_url is not None else any(tag in model for tag in ("2509", "2511", "2512"))
    body: dict[str, Any] = {
        "model": model,
        "prompt": MODELSCOPE_LINEART_PROMPT,
        "image_url": [uri] if use_list else uri,
        "seed": int(seed) % (2 ** 31 - 1),
    }
    if include_size:
        body["size"] = _modelscope_size(rgb)
    return body


def parse_modelscope_task(data: Any) -> tuple[str, Optional[str]]:
    """Return (status, image_ref). image_ref is a URL or base64 string when finished."""
    if not isinstance(data, dict):
        return "UNKNOWN", None
    status = str(data.get("task_status") or data.get("status") or "").upper()
    images = data.get("output_images")
    ref = None
    if isinstance(images, list) and images:
        first = images[0]
        ref = first if isinstance(first, str) else (first.get("url") if isinstance(first, dict) else None)
    if not ref and isinstance(data.get("outputs"), dict):
        ref = data["outputs"].get("url")
    if ref and not status:
        status = "SUCCEED"
    return status or "UNKNOWN", ref


def extract_modelscope_lineart(rgb: np.ndarray, *, api_key: Optional[str] = None, model: Optional[str] = None,
                               base_url: Optional[str] = None, seed: int = 0, timeout_s: float = 300.0) -> np.ndarray:
    import httpx
    label = "魔搭 ModelScope"
    _check_override_key_isolation("modelscope", api_key, base_url)
    key = load_provider_key("modelscope", api_key)
    if not key:
        raise RuntimeError("请先填写魔搭 ModelScope Access Token（https://modelscope.cn/my/myaccesstoken）。")
    model_id = load_provider_model("modelscope", model)
    if not (model and model.strip()) and model_id == "Qwen/Qwen-Image-Edit":
        model_id = "Qwen/Qwen-Image-Edit-2511"
    root = _validate_base_url(load_provider_base_url("modelscope", base_url))
    if root.endswith("/images/generations"):
        root = root[: -len("/images/generations")]
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = build_modelscope_request(rgb, model=model_id, seed=seed, include_size=True)
    ms_proxy = os.environ.get("GOLDTRACE_MODELSCOPE_PROXY", "").strip() or None
    client_kw: dict[str, Any] = {
        "timeout": httpx.Timeout(120.0, connect=30.0),
        "follow_redirects": False,
        "trust_env": False,
    }
    if ms_proxy:
        client_kw["proxy"] = ms_proxy
    with httpx.Client(**client_kw) as client:
        data = None
        last_err: Optional[RuntimeError] = None
        attempts = [
            payload,
            build_modelscope_request(rgb, model=model_id, seed=seed, list_image_url=isinstance(payload["image_url"], list), include_size=False),
            build_modelscope_request(rgb, model=model_id, seed=seed, list_image_url=not isinstance(payload["image_url"], list), include_size=True),
            build_modelscope_request(rgb, model=model_id, seed=seed, list_image_url=not isinstance(payload["image_url"], list), include_size=False),
        ]
        for idx, cand in enumerate(attempts):
            try:
                data = _post_json(client, f"{root}/images/generations", headers={**headers, "X-ModelScope-Async-Mode": "true"},
                                  payload=cand, label=label, key=key, proxy_used=None)
                break
            except RuntimeError as exc:
                last_err = exc
                err_l = str(exc).lower()
                if not any(tok in err_l for tok in ("400", "422", "image_url", "size", "invalid")):
                    raise
        if data is None and last_err is not None:
            raise last_err
        status, ref = parse_modelscope_task(data)
        task_id = data.get("task_id") if isinstance(data, dict) else None
        deadline = time.monotonic() + timeout_s
        while not ref and task_id and status not in ("FAILED", "CANCELED"):
            if time.monotonic() > deadline:
                raise RuntimeError("魔搭 ModelScope 生成超时，请稍后重试。")
            time.sleep(2.0)
            try:
                resp = client.get(f"{root}/tasks/{task_id}", headers={**headers, "X-ModelScope-Task-Type": "image_generation"})
            except httpx.HTTPError as exc:
                raise RuntimeError(_network_error_message(label, exc, None, key)) from exc
            if resp.status_code >= 400:
                raise RuntimeError(_http_error_message(label, resp.status_code, resp.text, key, None))
            try:
                data = resp.json()
            except ValueError as exc:
                raise RuntimeError("魔搭 ModelScope 返回了无法解析的任务状态。") from exc
            status, ref = parse_modelscope_task(data)
        if not ref:
            detail = ""
            if isinstance(data, dict):
                detail = _redact(json.dumps(data.get("errors") or data.get("message") or "", ensure_ascii=False), key)[:200]
            if not task_id and isinstance(data, dict) and (data.get("message") or data.get("errors")):
                raise RuntimeError(f"魔搭 ModelScope 未接受任务：{detail}")
            raise RuntimeError(f"魔搭 ModelScope 生成失败（{status}）。{detail}")
        if ref.startswith("http://") or ref.startswith("https://"):
            raw = _download_bytes(client, ref, label)
        else:
            raw = _b64_to_bytes(ref)
    return _decode_image_bytes(raw, label)


# ---- NVIDIA NIM ----------------------------------------------------------------

def build_nvidia_request(rgb: np.ndarray, *, seed: int = 0) -> dict[str, Any]:
    return {
        "prompt": _cloud_prompt(),
        "image": _png_data_uri(_prepare_cloud_input(rgb, max_side=1280)),
        "aspect_ratio": "match_input_image",
        "steps": 30,
        "cfg_scale": 3.5,
        "seed": max(0, int(seed)),
    }


def parse_nvidia_response(data: Any) -> bytes:
    if isinstance(data, dict):
        arts = data.get("artifacts")
        if isinstance(arts, list) and arts and isinstance(arts[0], dict):
            reason = str(arts[0].get("finishReason") or "SUCCESS").upper()
            b64 = arts[0].get("base64")
            if reason == "CONTENT_FILTERED" or not b64:
                raise RuntimeError(f"NVIDIA NIM 未返回图像（{reason}）。")
            return _b64_to_bytes(str(b64))
        items = data.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict) and items[0].get("b64_json"):
            return _b64_to_bytes(str(items[0]["b64_json"]))
        if isinstance(data.get("image"), str) and data["image"]:
            return _b64_to_bytes(data["image"])
    raise RuntimeError("NVIDIA NIM 返回结果中没有图像。")


def extract_nvidia_lineart(rgb: np.ndarray, *, api_key: Optional[str] = None, base_url: Optional[str] = None,
                           seed: int = 0) -> np.ndarray:
    import httpx
    label = "NVIDIA NIM"
    _check_override_key_isolation("nvidia_nim", api_key, base_url)
    key = load_provider_key("nvidia_nim", api_key)
    if not key:
        raise RuntimeError("请先填写 NVIDIA API Key（https://build.nvidia.com/black-forest-labs/flux_1-kontext-dev）。")
    url = _validate_base_url(load_provider_base_url("nvidia_nim", base_url))
    proxy_used = _detect_system_proxy()
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json", "Content-Type": "application/json"}
    client_kw: dict[str, Any] = {
        "timeout": httpx.Timeout(240.0, connect=30.0),
        "follow_redirects": False,
        "trust_env": False,
    }
    if proxy_used:
        client_kw["proxy"] = proxy_used
    with httpx.Client(**client_kw) as client:
        data = _post_json(client, url, headers=headers, payload=build_nvidia_request(rgb, seed=seed),
                          label=label, key=key, proxy_used=proxy_used)
    return _decode_image_bytes(parse_nvidia_response(data), label)


# ---- Google Gemini -------------------------------------------------------------

def build_gemini_request(rgb: np.ndarray) -> dict[str, Any]:
    b64 = base64.b64encode(_png_bytes(_prepare_cloud_input(rgb))).decode("ascii")
    return {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": _cloud_prompt()},
                {"inline_data": {"mime_type": "image/png", "data": b64}},
            ],
        }],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
    }


def build_gemini_interactions_request(rgb: np.ndarray, *, model: str) -> dict[str, Any]:
    b64 = base64.b64encode(_png_bytes(_prepare_cloud_input(rgb))).decode("ascii")
    return {
        "model": model,
        "input": [
            {"type": "text", "text": _cloud_prompt()},
            {"type": "image", "mime_type": "image/png", "data": b64},
        ],
    }


def _walk_image_b64(node: Any, found: list[str]) -> None:
    if isinstance(node, dict):
        for k in ("inlineData", "inline_data"):
            inline = node.get(k)
            if isinstance(inline, dict) and inline.get("data"):
                mime = str(inline.get("mimeType") or inline.get("mime_type") or "image/")
                if mime.startswith("image/"):
                    found.append(str(inline["data"]))
        if node.get("type") == "image" and isinstance(node.get("data"), str) and node["data"]:
            found.append(node["data"])
        out_img = node.get("output_image")
        if isinstance(out_img, dict) and isinstance(out_img.get("data"), str):
            found.append(out_img["data"])
        for k, v in node.items():
            if k in ("inlineData", "inline_data", "output_image"):
                continue
            _walk_image_b64(v, found)
    elif isinstance(node, list):
        for item in node:
            _walk_image_b64(item, found)


def parse_gemini_response(data: Any) -> bytes:
    found: list[str] = []
    _walk_image_b64(data, found)
    if not found:
        text = ""
        if isinstance(data, dict):
            try:
                cands = data.get("candidates") or []
                parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
                text = " ".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
                if not text and data.get("promptFeedback"):
                    text = json.dumps(data["promptFeedback"], ensure_ascii=False)
            except Exception:
                text = ""
        raise RuntimeError("Gemini 没有返回图片" + (f"：{text[:160]}" if text else "，请换一个图像模型 ID 后重试。"))
    return _b64_to_bytes(found[-1])


def extract_gemini_lineart(rgb: np.ndarray, *, api_key: Optional[str] = None, model: Optional[str] = None,
                           base_url: Optional[str] = None) -> np.ndarray:
    import httpx
    from urllib.parse import quote
    label = "Google Gemini"
    _check_override_key_isolation("gemini", api_key, base_url)
    key = load_provider_key("gemini", api_key)
    if not key:
        raise RuntimeError("请先填写 Gemini API Key（https://aistudio.google.com/apikey），或改用下方网页会员直连。")
    model_id = load_provider_model("gemini", model)
    if model_id.startswith("models/"):
        model_id = model_id[len("models/"):]
    root = _validate_base_url(load_provider_base_url("gemini", base_url))
    proxy_used = _detect_system_proxy()
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    client_kw: dict[str, Any] = {
        "timeout": httpx.Timeout(240.0, connect=30.0),
        "follow_redirects": False,
        "trust_env": False,
    }
    if proxy_used:
        client_kw["proxy"] = proxy_used
    with httpx.Client(**client_kw) as client:
        url = f"{root}/models/{quote(model_id, safe='-_.')}:generateContent"
        try:
            resp = client.post(url, headers=headers, json=build_gemini_request(rgb))
        except httpx.HTTPError as exc:
            raise RuntimeError(_network_error_message(label, exc, proxy_used, key)) from exc
        if resp.status_code in (404, 405) or (resp.status_code == 400 and "legacy" in resp.text.lower()):
            # Newer Gemini API surface: Interactions API.
            data = _post_json(client, f"{root}/interactions", headers={**headers, "Api-Revision": "2026-05-20"},
                              payload=build_gemini_interactions_request(rgb, model=model_id),
                              label=label, key=key, proxy_used=proxy_used)
        elif resp.status_code >= 400:
            raise RuntimeError(_http_error_message(label, resp.status_code, resp.text, key, proxy_used))
        else:
            try:
                data = resp.json()
            except ValueError as exc:
                raise RuntimeError("Gemini 返回了无法解析的响应。") from exc
    return _decode_image_bytes(parse_gemini_response(data), label)


# ---- OpenAI / compatible -------------------------------------------------------

def openai_edits_url(base_url: str) -> str:
    root = (base_url or PROVIDER_META["openai_compat"]["default_base_url"]).strip().rstrip("/")
    if root.endswith("/images/edits"):
        return root
    return root + "/images/edits"


def build_openai_form(*, model: str, size: Optional[str] = None) -> dict[str, str]:
    form = {"model": model, "prompt": _cloud_prompt(), "n": "1"}
    if size:
        form["size"] = size
    return form


def _openai_size_for(rgb: np.ndarray, model: str) -> Optional[str]:
    h, w = rgb.shape[:2]
    ratio = w / float(h)
    if "dall-e-2" in model:
        return "1024x1024"
    if ratio > 1.2:
        return "1536x1024"
    if ratio < 0.83:
        return "1024x1536"
    return "1024x1024"


def parse_openai_response(data: Any) -> tuple[Optional[bytes], Optional[str]]:
    if isinstance(data, dict):
        items = data.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict):
            first = items[0]
            if first.get("b64_json"):
                return _b64_to_bytes(str(first["b64_json"])), None
            if first.get("url"):
                return None, str(first["url"])
        if isinstance(data.get("b64_json"), str):
            return _b64_to_bytes(data["b64_json"]), None
    raise RuntimeError("图像编辑接口返回结果中没有图像。")


def extract_openai_lineart(rgb: np.ndarray, *, api_key: Optional[str] = None, model: Optional[str] = None,
                           base_url: Optional[str] = None) -> np.ndarray:
    import httpx
    label = "OpenAI / 兼容接口"
    _check_override_key_isolation("openai_compat", api_key, base_url)
    key = load_provider_key("openai_compat", api_key)
    model_id = load_provider_model("openai_compat", model)
    url = openai_edits_url(_validate_base_url(load_provider_base_url("openai_compat", base_url)))
    if not key and "api.openai.com" in url:
        raise RuntimeError("请先填写 OpenAI API Key，或改用下方网页会员直连。")
    proxy_used = _detect_system_proxy()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    src = _prepare_cloud_input(rgb)
    png = _png_bytes(src)

    def _call(client: Any, form: dict[str, str]) -> Any:
        try:
            return client.post(url, headers=headers, data=form, files={"image": ("input.png", png, "image/png")})
        except httpx.HTTPError as exc:
            raise RuntimeError(_network_error_message(label, exc, proxy_used, key)) from exc

    client_kw: dict[str, Any] = {
        "timeout": httpx.Timeout(300.0, connect=30.0),
        "follow_redirects": False,
        "trust_env": False,
    }
    if proxy_used:
        client_kw["proxy"] = proxy_used
    with httpx.Client(**client_kw) as client:
        resp = _call(client, build_openai_form(model=model_id, size=_openai_size_for(src, model_id)))
        if resp.status_code == 400 and "size" in resp.text.lower():
            resp = _call(client, build_openai_form(model=model_id))
        if resp.status_code >= 400:
            raise RuntimeError(_http_error_message(label, resp.status_code, resp.text, key, proxy_used))
        try:
            data = resp.json()
        except ValueError as exc:
            raise RuntimeError("图像编辑接口返回了无法解析的响应。") from exc
        raw, link = parse_openai_response(data)
        if raw is None and link:
            raw = _download_bytes(client, link, label)
    if raw is None:
        raise RuntimeError("图像编辑接口返回结果中没有图像。")
    return _decode_image_bytes(raw, label)


# ---- Shared finishing ----------------------------------------------------------

def _fit_to_source(src_rgb: np.ndarray, out_rgb: np.ndarray) -> np.ndarray:
    """Resize a generated image onto the source canvas (letterbox on white if aspect differs a lot)."""
    h, w = src_rgb.shape[:2]
    oh, ow = out_rgb.shape[:2]
    if (oh, ow) == (h, w):
        return out_rgb
    src_ratio, out_ratio = w / float(h), ow / float(oh)
    if abs(src_ratio - out_ratio) / src_ratio <= 0.04:
        interp = cv2.INTER_AREA if ow > w else cv2.INTER_LANCZOS4
        return cv2.resize(out_rgb, (w, h), interpolation=interp)
    scale = min(w / float(ow), h / float(oh))
    nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
    resized = cv2.resize(out_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _fix_lineart_polarity(gray: np.ndarray) -> np.ndarray:
    """External tools sometimes return white lines on black; flip to black-on-white."""
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]).astype(np.float32)
    if float(np.median(border)) < 110.0 and float(np.mean(gray)) < 128.0:
        return (255 - gray).astype(np.uint8)
    return gray


def finish_external_lineart(src_rgb: np.ndarray, line_rgb: np.ndarray, *, align: bool = True,
                            max_shift: float = 8.0) -> tuple[np.ndarray, dict[str, Any]]:
    src = _ensure_rgb_u8(src_rgb)
    fitted = _fit_to_source(src, _ensure_rgb_u8(line_rgb))
    gray = _fix_lineart_polarity(_ensure_gray_u8(fitted))
    cleaned = cleanup_lineart_levels(gray)
    if not align:
        return cleaned, {"aligned": False}
    aligned, metrics = align_lineart_comb8(src, cleaned, max_shift=max_shift)
    return aligned, {"aligned": True, **metrics}


def import_external_lineart_and_align(source_rgb: np.ndarray, external_rgb: np.ndarray, *, align: bool = True,
                                      max_shift: float = 8.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Web-membership bridge: align a line art made in Gemini / ChatGPT web onto the source image."""
    lineart, info = finish_external_lineart(source_rgb, external_rgb, align=align, max_shift=max_shift)
    return lineart, {"engine": "web_bridge", "source": "external", **info}


def extract_cloud_lineart(
    rgb: np.ndarray,
    provider: str,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    seed: int = 0,
    align: bool = True,
    max_shift: float = 8.0,
    cache_dir: Optional[Path] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    src = _ensure_rgb_u8(rgb)
    model_id = load_provider_model(provider, model)
    cache_path = _cache_file(src, f"cloud_{provider}", f"{model_id}:s{seed}", cache_dir)
    h, w = src.shape[:2]
    raw_rgb: Optional[np.ndarray] = None
    if cache_path.is_file():
        try:
            with Image.open(cache_path) as im:
                if im.size == (w, h):
                    raw_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except OSError:
            raw_rgb = None
    if raw_rgb is None:
        if provider == "modelscope":
            raw_rgb = extract_modelscope_lineart(src, api_key=api_key, model=model, base_url=base_url, seed=seed)
        elif provider == "nvidia_nim":
            raw_rgb = extract_nvidia_lineart(src, api_key=api_key, base_url=base_url, seed=seed)
        elif provider == "gemini":
            raw_rgb = extract_gemini_lineart(src, api_key=api_key, model=model, base_url=base_url)
        elif provider == "openai_compat":
            raw_rgb = extract_openai_lineart(src, api_key=api_key, model=model, base_url=base_url)
        else:
            raise RuntimeError(f"不支持的提线引擎：{provider}")
        raw_rgb = _fit_to_source(src, raw_rgb)
        _save_cache_png_atomic(cache_path, raw_rgb)
    lineart, info = finish_external_lineart(src, raw_rgb, align=align, max_shift=max_shift)
    return lineart, {"engine": provider, "source": model_id, **info}

def extract_standalone_lineart(
    rgb: np.ndarray,
    *,
    engine: Optional[LineartEngine] = None,
    token: Optional[str] = None,
    seed: int = 0,
    align: bool = True,
    max_shift: float = 8.0,
    precomputed_lineart: Optional[np.ndarray] = None,
    cache_dir: Optional[Path] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run standalone line-art extraction (builtin / local_offline / ZeroGPU / cloud providers)."""
    src_rgb = _ensure_rgb_u8(rgb)
    requested = normalize_provider(provider) or normalize_provider(engine)
    if requested is None:
        requested = load_engine_pref()
    chosen = requested

    if precomputed_lineart is not None:
        raw_gray = cleanup_lineart_levels(_ensure_gray_u8(precomputed_lineart))
        if align:
            aligned, metrics = align_lineart_comb8(src_rgb, raw_gray, max_shift=max_shift)
            return aligned, {"engine": chosen, "source": "precomputed", "aligned": True, **metrics}
        return raw_gray, {"engine": chosen, "source": "precomputed", "aligned": False}

    if chosen == "builtin":
        return extract_builtin_local_lineart(src_rgb)

    if chosen == "local_offline":
        out = extract_local_offline_lineart(src_rgb, cache_dir=cache_dir)
        return out, {"engine": "local_offline", "source": LOCAL_ONNX_FILENAME, "aligned": True}

    if chosen in ("modelscope", "nvidia_nim", "gemini", "openai_compat"):
        return extract_cloud_lineart(
            src_rgb, chosen, api_key=api_key or token, model=model, base_url=base_url,
            seed=seed, align=align, max_shift=max_shift, cache_dir=cache_dir,
        )

    raw_gray = extract_zerogpu_lineart(src_rgb, token=token or api_key, seed=seed, cache_dir=cache_dir)
    if align:
        aligned, metrics = align_lineart_comb8(src_rgb, raw_gray, max_shift=max_shift)
        return aligned, {"engine": "zerogpu", "source": KONTEXT_SPACE, "aligned": True, **metrics}
    return raw_gray, {"engine": "zerogpu", "source": KONTEXT_SPACE, "aligned": False}

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="GoldTrace Standalone Line-Art Extractor"
    )
    parser.add_argument("input", type=Path, help="Input colored illustration")
    parser.add_argument("output", type=Path, help="Output pure black-on-white lineart PNG")
    parser.add_argument("--engine", default="zerogpu", choices=list(ALL_LINEART_ENGINES))
    parser.add_argument("--hf-token", default=None, help="Optional API Key / HF Token")
    parser.add_argument("--model", default=None, help="Optional model override for cloud providers")
    parser.add_argument("--base-url", default=None, help="Optional base URL override for cloud providers")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-align", action="store_true", help="Skip comb8 alignment")
    parser.add_argument("--max-shift", type=float, default=8.0)
    parser.add_argument("--precomputed", type=Path, default=None)
    parser.add_argument("--gold-preview", type=Path, default=None)
    args = parser.parse_args(argv)

    with Image.open(args.input) as im:
        src_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    pre = None
    if args.precomputed is not None:
        with Image.open(args.precomputed) as pim:
            pre = np.asarray(pim.convert("L"), dtype=np.uint8)

    lineart, info = extract_standalone_lineart(
        src_rgb,
        engine=args.engine,
        token=args.hf_token,
        api_key=args.hf_token,
        model=args.model,
        base_url=args.base_url,
        seed=args.seed,
        align=not args.no_align,
        max_shift=args.max_shift,
        precomputed_lineart=pre,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lineart).save(args.output)
    print(f"[GoldTrace Standalone] Saved {args.output} ({lineart.shape[1]}x{lineart.shape[0]}) | {info}")

    if args.gold_preview is not None:
        overlay = render_gold_overlay(src_rgb, lineart)
        args.gold_preview.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(args.gold_preview)
        print(f"[GoldTrace Standalone] Saved gold proof {args.gold_preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
