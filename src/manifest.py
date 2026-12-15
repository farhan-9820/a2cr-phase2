"""Step A: download LMHaze, hash archives, extract, write data/manifest.csv, check counts/sizes/pairing.

python -I src/manifest.py --data /kaggle/working/lmhaze --dl /tmp/lmhaze_dl
E hazy files: size read from header only, pixels never decoded (DEVIATIONS.md #4).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import csv
import zipfile
from collections import Counter, defaultdict

from src.io import ALLOWED_HW, header_size
from src.runlog import ROOT, RunLog, sha256_file

ARCHIVES = {"train": "10BiQF9oTexwo3EdRKeyqhY39Q_qAAAc2", "test": "1V-PwHbLfNgg1nF64bPK9HHUlc93bDSGs"}
EXPECTED_PAIRS = {"train": 3925, "test": 1115}
ROLES = {"gt": "gt", "hazy": "hazy", "logit": "logit"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def download(split, dl_root):
    import gdown
    d = Path(dl_root) / split
    d.mkdir(parents=True, exist_ok=False)  # own new, empty folder (brief 8.1)
    return Path(gdown.download(id=ARCHIVES[split], output=str(d) + "/", quiet=False))


def role_of(rel):
    for part in rel.parts[:-1]:
        if part.lower() in ROLES:
            return ROLES[part.lower()]
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="extract root (becomes notebook output)")
    ap.add_argument("--dl", required=True, help="temp dir for archives (deleted after)")
    ap.add_argument("--keep-zips", action="store_true")
    a = ap.parse_args()
    rows, problems = [], []
    with RunLog("stage1_manifest") as log:
        for split in ARCHIVES:
            z = download(split, a.dl)
            rows.append({"split": split, "path": z.name, "role": "archive", "sha256": sha256_file(z),
                         "width": "", "height": ""})
            out = Path(a.data) / split
            out.mkdir(parents=True, exist_ok=False)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out)  # stdlib strips absolute / '..' member paths
            if not a.keep_zips:
                z.unlink()
            for p in sorted(x for x in out.rglob("*") if x.is_file()):
                rel = p.relative_to(a.data)
                r = {"split": split, "path": str(rel), "role": role_of(rel), "sha256": sha256_file(p),
                     "width": "", "height": ""}
                if p.suffix.lower() in IMG_EXT and r["role"] in ("hazy", "gt"):
                    r["width"], r["height"] = header_size(p)
                    if (r["height"], r["width"]) not in ALLOWED_HW:
                        problems.append(f"size {r['width']}x{r['height']}: {rel}")
                rows.append(r)

        (ROOT / "data").mkdir(exist_ok=True)
        with open(ROOT / "data/manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        # report: counts, pairing by identical file name, name samples
        report = []
        for split in ARCHIVES:
            by_role = defaultdict(list)
            for r in rows:
                if r["split"] == split:
                    by_role[r["role"]].append(Path(r["path"]))
            report.append(f"## {split}: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_role.items())))
            if len(by_role["hazy"]) != EXPECTED_PAIRS[split]:
                problems.append(f"{split}: {len(by_role['hazy'])} hazy files, expected {EXPECTED_PAIRS[split]}")
            hz, gt = {p.name for p in by_role["hazy"]}, {p.name for p in by_role["gt"]}
            report.append(f"hazy names without same-name GT: {len(hz - gt)}; GT names without hazy: {len(gt - hz)}")
            report.append("extensions: " + str(Counter(p.suffix for v in by_role.values() for p in v)))
            for role, ps in sorted(by_role.items()):
                report.append(f"{role} sample: " + ", ".join(str(p) for p in ps[:15]))
            if by_role["other"]:
                problems.append(f"{split}: {len(by_role['other'])} files outside GT/hazy/logit")
        report.append("## PROBLEMS\n" + ("\n".join(problems[:200]) if problems else "none"))
        text = "\n".join(report)
        print(text)
        (ROOT / "logs").mkdir(exist_ok=True)
        (ROOT / "logs/stage1_report.md").write_text(text)
        log["problems"] = len(problems)
    if problems:
        sys.exit("STOP: counts/sizes/layout differ from brief - report to Farhan")


if __name__ == "__main__":
    main()
