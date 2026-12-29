"""Standalone CPU-tiled Real-ESRGAN x4plus_anime_6B worker for cross-venv invocation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from spandrel import ModelLoader


@torch.no_grad()
def run_tiled_4x(weight_path: Path, in_png: Path, out_png: Path, tile: int = 256, overlap: int = 16) -> None:
    rgb_u8 = np.asarray(Image.open(in_png).convert("RGB"), dtype=np.uint8)
    device = torch.device("cpu")
    model = ModelLoader().load_from_file(weight_path).to(device).eval()
    h, w = rgb_u8.shape[:2]
    scale = 4
    out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    wgt = np.zeros((h * scale, w * scale, 1), dtype=np.float32)
    t_img = torch.from_numpy(rgb_u8).permute(2, 0, 1).float().div(255.0)
    step = tile - overlap * 2
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            y1 = min(h, y0 + tile)
            x1 = min(w, x0 + tile)
            ys = max(0, y1 - tile)
            xs = max(0, x1 - tile)
            patch = t_img[:, ys:y1, xs:x1].unsqueeze(0).to(device)
            pred = model(patch).squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            ph, pw = pred.shape[:2]
            wy = np.ones(ph, dtype=np.float32)
            wx = np.ones(pw, dtype=np.float32)
            ov = overlap * scale
            if ys > 0:
                wy[:ov] = np.linspace(0.05, 1.0, ov)
            if y1 < h:
                wy[-ov:] = np.linspace(1.0, 0.05, ov)
            if xs > 0:
                wx[:ov] = np.linspace(0.05, 1.0, ov)
            if x1 < w:
                wx[-ov:] = np.linspace(1.0, 0.05, ov)
            mask = (wy[:, None] * wx[None, :])[..., None]
            out[ys * scale:y1 * scale, xs * scale:x1 * scale] += pred * mask
            wgt[ys * scale:y1 * scale, xs * scale:x1 * scale] += mask
    res = np.clip((out / np.maximum(wgt, 1e-6)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(res).save(out_png)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Usage: esrgan_worker.py <weights.pth> <in.png> <out.png>")
    run_tiled_4x(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
