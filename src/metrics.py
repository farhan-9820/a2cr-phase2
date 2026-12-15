"""Metrics and harm labels exactly as configs/protocol.yaml `metrics` / `harm`.
All inputs are float32 [0,1] HxWx3 arrays decoded from saved PNGs."""
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

PSNR_CAP = 100.0


def psnr(x, y):
    mse = float(np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2))
    return PSNR_CAP if mse == 0 else min(PSNR_CAP, 10 * np.log10(1.0 / mse))


def ssim(x, y):
    return float(structural_similarity(x, y, data_range=1.0, channel_axis=2,
                                       gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


def ciede2000(x, y):
    return float(deltaE_ciede2000(rgb2lab(x), rgb2lab(y)).mean())


_lpips_net = None


def lpips(x, y, device=None):
    """lpips v0.1, AlexNet, inputs scaled to [-1,1], full resolution."""
    global _lpips_net
    import lpips as lp
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if _lpips_net is None:
        _lpips_net = lp.LPIPS(net="alex", version="0.1", verbose=False).to(device).eval()
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].to(device) * 2 - 1
    with torch.no_grad():
        return float(_lpips_net(t(x), t(y)).item())


def all_metrics(Y, G, with_lpips=True):
    m = {"psnr": psnr(Y, G), "ssim": ssim(Y, G), "ciede": ciede2000(Y, G)}
    if with_lpips:
        m["lpips"] = lpips(Y, G)
    return m


def harm(mY, mI):
    """mY, mI: all_metrics() of output Y and hazy input I against GT G."""
    d = mY["psnr"] - mI["psnr"]
    out = {"delta_psnr": d,
           "label": "degraded" if d < -0.5 else "improved" if d > 0.5 else "neutral",
           "flag_ciede": mY["ciede"] - mI["ciede"] > 1.0,
           "flag_ssim": mY["ssim"] - mI["ssim"] < -0.01}
    if "lpips" in mY:
        out["flag_lpips"] = mY["lpips"] - mI["lpips"] > 0.02
    return out
