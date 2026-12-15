import json, sys
def nb(path, cells):
    json.dump({"cells": [{"cell_type": t, "metadata": {}, "source": s, **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
               "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
               "nbformat": 4, "nbformat_minor": 5}, open(path, "w"), indent=1)

CLONE = """# Settings: Internet ON. Add-ons > Secrets: GITHUB_TOKEN (read access to the private repo).
REPO = "github.com/farhan-9820/a2cr-phase2.git"   # <-- set once
from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
import subprocess
subprocess.run(["git", "clone", f"https://x-access-token:{tok}@{REPO}", "/kaggle/working/a2cr-phase2"], check=True)
%cd /kaggle/working/a2cr-phase2
!git remote set-url origin https://{REPO} && git log -1 --format='%H %s'"""
PIP = """# Only libraries Kaggle lacks; everything else pinned to Kaggle's preinstalled versions (requirements.txt).
!pip install -q imagehash==4.3.1 lpips==0.1.4 gdown
!python -I -c "import sys; sys.path.insert(0,'.'); from src.runlog import versions; [print(f'{k}=={v}') for k,v in versions().items() if k!='python']" | tee requirements.txt
!python -I tests/test_core.py"""

nb("notebooks/01_manifest.ipynb", [
 ("markdown", "# Stage 1 (G0): download LMHaze, hash, extract, manifest\nAccelerator: None (CPU). Internet: ON. Output (~11 GB extracted images) is attached as input to notebook 02.\nE (test) hazy images: only hashed; size read from header. Never displayed."),
 ("code", CLONE), ("code", PIP),
 ("code", "!python -I src/manifest.py --data /kaggle/working/lmhaze --dl /tmp/lmhaze_dl"),
 ("code", "# Download this zip and send it back (manifest, report, logs, pinned versions)\n!zip -qr /kaggle/working/stage1_results.zip data logs requirements.txt && ls -la /kaggle/working"),
])

nb("notebooks/01b_eda.ipynb", [
 ("markdown", "# Stage 1b (G0): exploratory data analysis, before splits are drawn\nAccelerator: None (CPU). Input: output of notebook 01 (Add data -> Notebook output).\nTrain: pixel statistics on all train pairs. Test: manifest metadata and file sizes only, no pixels decoded (DEVIATIONS.md #9)."),
 ("code", CLONE), ("code", PIP),
 ("code", """import glob, os, shutil
if not os.path.exists('data/manifest.csv'):
    shutil.copy(glob.glob('/kaggle/input/*/a2cr-phase2/data/manifest.csv')[0], 'data/')
DATA = glob.glob('/kaggle/input/*/lmhaze')[0]; print(DATA)
!python -I src/eda.py --data {DATA}"""),
 ("code", """from IPython.display import Image, display
for p in sorted(glob.glob('analysis/eda/*.png')):
    print(p); display(Image(p))
print(open('analysis/eda/summary.md').read())"""),
 ("code", "!zip -qr /kaggle/working/eda_results.zip analysis metrics logs && ls -la /kaggle/working"),
])

nb("notebooks/02_splits.ipynb", [
 ("markdown", "# Stage 2 (G0): scene grouping, splits, leakage check\nAccelerator: None. Input: output of notebook 01 (Add data -> Notebook output). Repo must already contain data/manifest.csv from stage 1.\nOnly GT images are decoded (pHash). Contact sheets: TRAIN only, plus the 20 closest T-E GT pairs."),
 ("code", CLONE), ("code", PIP + "\n!python -I tests/test_splits.py | tail -3"),
 ("code", "import glob; DATA = glob.glob('/kaggle/input/*/lmhaze')[0]; print(DATA)\n!python -I src/splits.py --data {DATA}"),
 ("code", "!zip -qr /kaggle/working/stage2_results.zip data logs && ls -la /kaggle/working"),
])

nb("notebooks/03_ridcp_smoke.ipynb", [
 ("markdown", "# Stage F (G0): RIDCP setup + smoke test on the repo's own demo images (NO LMHaze)\nAccelerator: GPU T4. Internet: ON. Input: your private Kaggle Dataset with the 3 RIDCP .pth files from Baidu."),
 ("code", CLONE), ("code", PIP),
 ("code", """RIDCP_COMMIT = "23c9b046fdd3c2a70df342d105dea07769c441e2"
!git clone -q https://github.com/RQ-Wu/RIDCP_dehazing /kaggle/working/RIDCP_dehazing && git -C /kaggle/working/RIDCP_dehazing checkout -q {RIDCP_COMMIT} && git -C /kaggle/working/RIDCP_dehazing log -1 --format=%H
# upstream requirements minus torch/torchvision (keep Kaggle's), tb-nightly and pyiqa (training only); ninja for the JIT DCN build
!pip install -q addict future lmdb yapf einops ninja
!nvcc --version | tail -1; nvidia-smi --query-gpu=name,memory.total --format=csv"""),
 ("code", """import glob, os; CKPT = os.path.dirname(glob.glob('/kaggle/input/**/pretrained_RIDCP.pth', recursive=True)[0]); print(CKPT)
!mkdir -p /kaggle/working/demo && cd /kaggle/working/RIDCP_dehazing/examples && cp canon_input.png cityscape_input.png BJ_Baidu_544.jpeg /kaggle/working/demo/
!python -I methods/ridcp/run_ridcp.py --ridcp /kaggle/working/RIDCP_dehazing --ckpt {CKPT} --inputs /kaggle/working/demo --out /kaggle/working/demo_out --flip --any-size"""),
 ("code", """# Look at the demo results (non-LMHaze images only) + S3 sanity value
import sys; sys.path.insert(0, '.')
from src.io import read_rgb; from src.scores import s3; from PIL import Image; from IPython.display import display
for p in sorted(glob.glob('/kaggle/working/demo_out/*.png')):
    a, b = read_rgb(p, None), read_rgb(p.replace('demo_out', 'demo_out_flip'), None)
    print(os.path.basename(p), 'S3 =', round(s3(a, b), 4))
    display(Image.open(p).reduce(3))"""),
 ("code", "!zip -qr /kaggle/working/stage3_results.zip logs /kaggle/working/demo_out && ls -la /kaggle/working"),
])

SHOW = """from IPython.display import Image as Show, display, Markdown
import glob
for p in sorted(glob.glob(f'analysis/results_{TAG}/*.png')):
    display(Markdown(f'**{p}**')); display(Show(p))"""

nb("notebooks/04_results.ipynb", [
 ("markdown", "# Stage H/I: tables, rule freeze, results charts\nAccelerator: GPU T4 (RIDCP + LPIPS). Each section only runs when its gate is set below.\n"
  "- **Demo** (always): synthetic numbers, every chart watermarked SYNTHETIC.\n- **G1** (Farhan said 'G1 open'): RIDCP on T, tables for both methods on T, rule freeze -> show JSON + SHA-256 to Farhan, STOP.\n"
  "- **G2** (freeze posted in Discord): RIDCP on E, tables on E, report + charts. Run once.\n\n"
  "Inputs: notebook 01 output (LMHaze), RIDCP checkpoint dataset, A2CR outputs from Maksim as a Kaggle dataset containing `a2cr_outputs/<split>/` (X.png, X_sigmaD.npy)."),
 ("code", "GATE = ''   # '' (demo only), 'G1' or 'G2' -- set ONLY after Farhan opens the gate"),
 ("code", CLONE), ("code", PIP + "\n!python -I tests/test_rules.py"),
 ("code", "# Demo: synthetic data only\n!python -I src/results.py report --synthetic\nTAG = 'synthetic'\n" + SHOW),
 ("code", """import glob, os
if GATE in ('G1', 'G2'):
    SPLIT = 'T' if GATE == 'G1' else 'E'
    DATA = glob.glob('/kaggle/input/*/lmhaze')[0]
    CKPT = os.path.dirname(glob.glob('/kaggle/input/**/pretrained_RIDCP.pth', recursive=True)[0])
    A2CR = glob.glob(f'/kaggle/input/**/a2cr_outputs/{SPLIT}', recursive=True)[0]  # Maksim's flat folder: X.png, X_sigmaD.npy (methods/a2cr/README.md)
    OUT = '/kaggle/working/outputs'
    !git clone -q https://github.com/RQ-Wu/RIDCP_dehazing /kaggle/working/RIDCP_dehazing && git -C /kaggle/working/RIDCP_dehazing checkout -q 23c9b046fdd3c2a70df342d105dea07769c441e2
    !pip install -q addict future lmdb yapf einops ninja
    !python -I methods/ridcp/run_ridcp.py --ridcp /kaggle/working/RIDCP_dehazing --ckpt {CKPT} --inputs data/splits/{SPLIT}.txt --root {DATA} --out {OUT}/ridcp/{SPLIT}/full --flip
    !mkdir -p {OUT}/a2cr/{SPLIT}/full {OUT}/a2cr/{SPLIT}/sigmaD && cp {A2CR}/*.png {OUT}/a2cr/{SPLIT}/full/ && cp {A2CR}/*_sigmaD.npy {OUT}/a2cr/{SPLIT}/sigmaD/
    for m in ('ridcp', 'a2cr'):
        !python -I src/build_table.py --method {m} --split {SPLIT} --gate {GATE} --data {DATA} --outputs {OUT}"""),
 ("code", """if GATE == 'G1':
    !python -I src/results.py freeze --gate G1   # STOP here: send rules/*.json + SHA-256 to Farhan
elif GATE == 'G2':
    !python -I src/results.py report --split E --gate G2
    TAG = 'E'
""" + "\n".join("    " + l for l in SHOW.splitlines())),
 ("code", "!zip -qr /kaggle/working/results.zip analysis metrics rules logs && ls -la /kaggle/working"),
])
