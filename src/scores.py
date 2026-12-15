"""Scores S1-S3 exactly as configs/protocol.yaml `scores`."""
import numpy as np
from scipy.ndimage import minimum_filter


def s1(sigma_D_map):
    """95th percentile of the raw A2CR optical-depth std map; no smoothing/normalisation."""
    return float(np.percentile(sigma_D_map, 95))


def s2(I):
    """Mean dark channel of the hazy input I (float [0,1], HxWx3): min over RGB, then 15x15 min-filter.
    Border mode 'nearest' (DEVIATIONS.md #2)."""
    return float(minimum_filter(I.min(axis=2), size=15, mode="nearest").mean())


def s3(f_I, f_flipI):
    """mean |f(I) - flip(f(flip(I)))|. Both args are saved uint8 outputs; f_flipI is f(flip(I)), unflipped.
    flip = horizontal (DEVIATIONS.md #3)."""
    a = f_I.astype(np.float32) / 255.0
    b = f_flipI[:, ::-1].astype(np.float32) / 255.0
    return float(np.abs(a - b).mean())
