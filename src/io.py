"""Image I/O exactly as configs/protocol.yaml `image_io`."""
from pathlib import Path

import numpy as np
from PIL import Image

ALLOWED_HW = {(800, 1200), (1200, 800)}


def read_rgb(path, allowed_hw=ALLOWED_HW):
    """uint8 RGB (H,W,3). Rejects alpha (DEVIATIONS.md #1) and wrong sizes. Never rotates."""
    with Image.open(path) as im:
        if im.mode != "RGB":
            raise ValueError(f"{path}: mode {im.mode}, expected RGB (alpha/other modes rejected)")
        x = np.asarray(im, dtype=np.uint8)
    if allowed_hw is not None and x.shape[:2] not in allowed_hw:
        raise ValueError(f"{path}: size {x.shape[:2]} not in {allowed_hw}")
    return x


def header_size(path):
    """(W,H) from the file header only; pixels are not decoded (used for E hazy files)."""
    with Image.open(path) as im:
        return im.size


def to_float(x):
    return x.astype(np.float32) / 255.0


def to_uint8(x):
    return np.round(255 * np.clip(x, 0, 1)).astype(np.uint8)


def save_png(x, path):
    """float [0,1] or uint8 -> lossless PNG."""
    if x.dtype != np.uint8:
        x = to_uint8(x)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(x, "RGB").save(path, format="PNG")
