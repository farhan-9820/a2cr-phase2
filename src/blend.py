"""alpha-blend exactly as configs/protocol.yaml `actions`."""
import numpy as np

from src.io import to_float, to_uint8

ALPHAS = {"full": 1.0, "weaker": 0.5, "none": 0.0}


def blend(J_u8, I_u8, alpha):
    """Y = alpha*J + (1-alpha)*I in float32 from saved uint8 files; returns uint8 (to be saved as PNG)."""
    a = np.float32(alpha)
    return to_uint8(a * to_float(J_u8) + (np.float32(1) - a) * to_float(I_u8))
