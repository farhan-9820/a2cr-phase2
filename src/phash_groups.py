"""Step B: scene grouping. Same GT sha256 -> same scene; then pHash (protocol.yaml `phash`) + union-find
on Hamming <= 6, per split separately. Only GT images are decoded here."""
import imagehash
import numpy as np
from PIL import Image, ImageDraw

from src.io import read_rgb

THUMB = (240, 160)


def phash_bits(path):
    """64-bit pHash as a bool array: RGB -> 'L' -> 256x256 LANCZOS -> imagehash.phash(hash_size=8)."""
    im = Image.fromarray(read_rgb(path)).convert("L").resize((256, 256), Image.LANCZOS)
    return imagehash.phash(im, hash_size=8).hash.flatten()


def hamming_rows(A, B):
    """Yields (i, distances of A[i] to every row of B). A, B: (n,64) bool."""
    for i in range(len(A)):
        yield i, (A[i] != B).sum(1)


def union_find_groups(H, thr):
    """H: (n,64) bool hashes. Returns component label per row (connected via Hamming <= thr)."""
    parent = list(range(len(H)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, d in hamming_rows(H, H):
        for j in np.nonzero(d <= thr)[0]:
            if j > i:
                parent[find(j)] = find(i)
    return [find(i) for i in range(len(H))]


def contact_sheet(rows, out, thumb=THUMB):
    """rows: list of (label, [paths]). One row per entry, thumbnails left to right."""
    ncol = max(len(p) for _, p in rows)
    lab_w = 260
    sheet = Image.new("RGB", (lab_w + ncol * thumb[0], len(rows) * (thumb[1] + 4)), "white")
    d = ImageDraw.Draw(sheet)
    for r, (label, paths) in enumerate(rows):
        y = r * (thumb[1] + 4)
        d.text((4, y + 4), label, fill="black")
        for c, p in enumerate(paths):
            im = Image.fromarray(read_rgb(p))
            im.thumbnail(thumb)
            sheet.paste(im, (lab_w + c * thumb[0], y))
    sheet.save(out)
