"""Standalone CPU AniLines CNN lineart worker for cross-venv pixel-exact extraction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance


def _predict_tiles(model: torch.nn.Module, pixels: torch.Tensor) -> torch.Tensor:
    """Keep U-Net activations bounded and discard patch borders with incomplete context."""
    height, width = pixels.shape[-2:]
    # The four pooling stages require all internal tile origins to align on 16 px.
    core = 448
    halo = 112
    if max(height, width) <= core + 2 * halo:
        return model(pixels)
    prediction = pixels.new_empty((1, 1, height, width))
    for y in range(0, height, core):
        top = max(0, y - halo)
        bottom = min(height, y + core + halo)
        y_end = min(height, y + core)
        for x in range(0, width, core):
            left = max(0, x - halo)
            right = min(width, x + core + halo)
            x_end = min(width, x + core)
            result = model(pixels[:, :, top:bottom, left:right])
            prediction[:, :, y:y_end, x:x_end] = result[
                :, :, y - top:y_end - top, x - left:x_end - left
            ]
    return prediction


@torch.no_grad()
def run_anilines_2x(repo_dir: Path, weight_path: Path, in_png: Path, out_png: Path) -> None:
    repo_str = str(repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from network.line_extractor import LineExtractor

    rgb_im = Image.open(in_png).convert("RGB")
    w, h = rgb_im.size
    up_im = rgb_im.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
    sharp_u8 = np.array(ImageEnhance.Sharpness(up_im).enhance(6.0), dtype=np.uint8)

    device = torch.device("cpu")
    model = LineExtractor(3, 1, True).to(device)
    model.load_state_dict(torch.load(str(weight_path), map_location=device, weights_only=True))
    model.eval()

    x_in = torch.from_numpy(sharp_u8).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    _, _, hh, ww = x_in.shape
    pad_h = (8 - hh % 8) % 8
    pad_w = (8 - ww % 8) % 8
    padded = F.pad(x_in, (0, pad_w, 0, pad_h), mode="reflect")
    pred = _predict_tiles(model, padded)[:, :, :hh, :ww]
    gray = np.clip(pred[0, 0].cpu().numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(gray).save(out_png)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("Usage: anilines_worker.py <anilines_repo_dir> <anilines_basic.pth> <in.png> <out.png>")
    run_anilines_2x(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
