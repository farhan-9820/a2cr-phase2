"""Step D: compare every T GT with every E GT by pHash Hamming distance."""
import numpy as np


def compare(T_hash, E_hash, thr, k=20):
    """T_hash/E_hash: {gt_key: bool(64)}. Returns (flagged [(d,t,e)], closest k [(d,t,e)], all distances)."""
    tk, ek = sorted(T_hash), sorted(E_hash)
    A = np.stack([T_hash[t] for t in tk])
    B = np.stack([E_hash[e] for e in ek])
    D = (A[:, None, :] != B[None, :, :]).sum(2)  # ~(1200 x 600 x 64) bools: fine
    order = np.argsort(D, axis=None, kind="stable")
    pairs = [(int(D.flat[o]), tk[o // len(ek)], ek[o % len(ek)]) for o in order]
    return [p for p in pairs if p[0] <= thr], pairs[:k], D.ravel()
