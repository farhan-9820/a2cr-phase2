"""Unit tests from brief section 6.G (synthetic arrays only). Run: python -I tests/test_core.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile

import numpy as np
from PIL import Image

from src import io, metrics, scores
from src.blend import blend

rng = np.random.default_rng(0)
H, W = 800, 1200


def test_psnr():
    x = rng.random((H, W, 3), dtype=np.float32)
    assert metrics.psnr(x, x) == 100.0
    g = np.full((H, W, 3), 0.5, np.float32)
    assert abs(metrics.psnr(g + 0.1, g) - 20.0) < 1e-4


def test_blend():
    J = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    I = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    assert np.array_equal(blend(J, I, 0.0), I)
    assert np.array_equal(blend(J, I, 1.0), J)


def test_s2():
    assert abs(scores.s2(np.ones((H, W, 3), np.float32)) - 1.0) < 1e-6
    x = np.ones((H, W, 3), np.float32)
    x[::7, ::7, 0] = 0  # stride 7 < 8 => every 15x15 window (incl. clipped border windows) has a black pixel
    assert scores.s2(x) == 0.0


def test_s1():
    m = rng.random((H, W)).astype(np.float32)
    assert scores.s1(m) == float(np.percentile(m, 95))
    assert scores.s1(np.arange(101, dtype=np.float32)) == 95.0


def test_s3():
    f = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    assert scores.s3(f, f[:, ::-1]) == 0.0


def test_reader():
    with tempfile.TemporaryDirectory() as d:
        for name, shape, mode in [("ok.png", (H, W, 3), "RGB"), ("tall.png", (W, H, 3), "RGB")]:
            Image.fromarray(np.zeros(shape, np.uint8), mode).save(f"{d}/{name}")
            assert io.read_rgb(f"{d}/{name}").shape == shape
        bad = [("size.png", np.zeros((100, 100, 3), np.uint8), "RGB"),
               ("alpha.png", np.zeros((H, W, 4), np.uint8), "RGBA")]
        for name, arr, mode in bad:
            Image.fromarray(arr, mode).save(f"{d}/{name}")
            try:
                io.read_rgb(f"{d}/{name}")
            except ValueError:
                continue
            raise AssertionError(f"{name} not rejected")


def test_save_roundtrip():
    x = rng.random((H, W, 3), dtype=np.float32)
    with tempfile.TemporaryDirectory() as d:
        io.save_png(x, f"{d}/x.png")
        assert np.array_equal(io.read_rgb(f"{d}/x.png"), io.to_uint8(x))


def test_metrics_smoke():
    g = rng.random((256, 256, 3), dtype=np.float32)
    m = metrics.all_metrics(g, g, with_lpips=False)
    assert m["ssim"] > 0.9999 and m["ciede"] < 1e-6
    h = metrics.harm({"psnr": 30, "ssim": .9, "ciede": 2}, {"psnr": 25, "ssim": .9, "ciede": 2})
    assert h["label"] == "improved" and h["delta_psnr"] == 5


def test_lpips():  # runs where lpips+torch are installed (Kaggle)
    try:
        import lpips  # noqa: F401
    except ImportError:
        print("skip lpips (not installed)"); return
    x = rng.random((H, W, 3), dtype=np.float32)
    assert metrics.lpips(x, x) < 1e-6 and metrics.lpips(x, 1 - x) > 0.1


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
