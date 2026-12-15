import json, sys
def nb(path, cells):
    json.dump({"cells": [{"cell_type": t, "metadata": {}, "source": s, **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
               "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
               "nbformat": 4, "nbformat_minor": 5}, open(path, "w"), indent=1)

SETUP = """# Code comes from the private Kaggle dataset a2cr-phase2-code (git archive of the repo + COMMIT file).
import glob, os, shutil
def find(pattern):  # inputs are mounted at varying depths under /kaggle/input; never use ** (data tree is huge)
    for d in range(1, 6):
        hits = sorted(glob.glob('/kaggle/input/' + '*/' * d + pattern))
        if hits: return hits[0]
    raise FileNotFoundError(pattern)
CODE = os.path.dirname(find('A2CR_CODE_COMMIT'))
shutil.copytree(CODE, '/tmp/a2cr-phase2', dirs_exist_ok=True)
for t in glob.glob('/tmp/a2cr-phase2/*.tar'):  # dataset uploaded with --dir-mode tar, in case Kaggle kept the tars
    d = t[:-4]
    shutil.unpack_archive(t, d if not os.path.isdir(d) else d + '_x'); os.remove(t)
    if os.path.isdir(os.path.join(d, os.path.basename(d))):  # tar contained the folder name itself
        shutil.copytree(os.path.join(d, os.path.basename(d)), d, dirs_exist_ok=True); shutil.rmtree(os.path.join(d, os.path.basename(d)))
print(sorted(os.listdir('/tmp/a2cr-phase2')), os.listdir('/tmp/a2cr-phase2/src'))
%cd /tmp/a2cr-phase2
print('code commit', open('A2CR_CODE_COMMIT').read())
def keep(*dirs):  # copy results to /kaggle/working/results (notebook output)
    for d in dirs:
        if os.path.exists(d):
            (shutil.copytree if os.path.isdir(d) else shutil.copy)(d, f'/kaggle/working/results/{d}', **({'dirs_exist_ok': True} if os.path.isdir(d) else {}))
    os.makedirs('/kaggle/working/results', exist_ok=True)
os.makedirs('/kaggle/working/results', exist_ok=True)"""
PIP = """# Only libraries Kaggle lacks; everything else pinned to Kaggle's preinstalled versions (requirements.txt).
!pip install -q imagehash==4.3.1 lpips==0.1.4 gdown
!python -I -c "import sys; sys.path.insert(0,'.'); from src.runlog import versions; [print(f'{k}=={v}') for k,v in versions().items() if k!='python']" | tee requirements.txt
!python -I tests/test_core.py"""

nb("notebooks/01_manifest.ipynb", [
 ("markdown", "# Stage 1 (G0): download LMHaze, hash, extract, manifest\nAccelerator: None (CPU). Internet: ON. Output (~11 GB extracted images) is attached as input to notebook 02.\nE (test) hazy images: only hashed; size read from header. Never displayed."),
 ("code", SETUP), ("code", PIP),
 ("code", "!python -I src/manifest.py --data /kaggle/working/lmhaze --dl /tmp/lmhaze_dl"),
 ("code", "keep('data', 'logs', 'requirements.txt')\n!ls -R /kaggle/working/results | head -50"),
])

nb("notebooks/01b_eda.ipynb", [
 ("markdown", "# Stage 1b (G0): exploratory data analysis, before splits are drawn\nAccelerator: None (CPU). Input: output of notebook 01 (Add data -> Notebook output).\nTrain: pixel statistics on all train pairs. Test: manifest metadata and file sizes only, no pixels decoded (DEVIATIONS.md #9)."),
 ("code", SETUP), ("code", PIP),
 ("code", """import glob, os, shutil
shutil.copy(find('results/data/manifest.csv'), 'data/manifest.csv')
DATA = os.path.dirname(find('lmhaze/train')); print(DATA)
!python -I src/eda.py --data {DATA}"""),
 ("code", """from IPython.display import Image, display
for p in sorted(glob.glob('analysis/eda/*.png')):
    print(p); display(Image(p))
print(open('analysis/eda/summary.md').read())"""),
 ("code", "keep('analysis', 'metrics', 'logs')\n!ls -R /kaggle/working/results | head -50"),
])

nb("notebooks/02_splits.ipynb", [
 ("markdown", "# Stage 2 (G0): scene grouping, splits, leakage check\nAccelerator: None. Input: output of notebook 01 (Add data -> Notebook output). Repo must already contain data/manifest.csv from stage 1.\nOnly GT images are decoded (pHash). Contact sheets: TRAIN only, plus the 20 closest T-E GT pairs."),
 ("code", SETUP), ("code", PIP),
 ("code", "shutil.copy(find('results/data/manifest.csv'), 'data/manifest.csv')\nDATA = os.path.dirname(find('lmhaze/train')); print(DATA)\n!python -I src/splits.py --data {DATA}"),
 ("code", "from IPython.display import Image, display\nfor p in ['data/leakage_closest20.png'] + sorted(glob.glob('data/scene_sheets/*.png')):\n    print(p); display(Image(p))\nprint(open('data/leakage_report.md').read())"),
 ("code", "keep('data', 'logs')\n!ls -R /kaggle/working/results | head -50"),
])

nb("notebooks/03_ridcp_smoke.ipynb", [
 ("markdown", "# Stage F (G0): RIDCP setup + smoke test on the repo's own demo images (NO LMHaze)\nAccelerator: GPU T4. Internet: ON. Input: your private Kaggle Dataset with the 3 RIDCP .pth files from Baidu."),
 ("code", SETUP), ("code", PIP),
 ("code", """RIDCP_COMMIT = "23c9b046fdd3c2a70df342d105dea07769c441e2"
!git clone -q https://github.com/RQ-Wu/RIDCP_dehazing /kaggle/working/RIDCP_dehazing && git -C /kaggle/working/RIDCP_dehazing checkout -q {RIDCP_COMMIT} && git -C /kaggle/working/RIDCP_dehazing log -1 --format=%H
# upstream requirements minus torch/torchvision (keep Kaggle's), tb-nightly and pyiqa (training only); ninja for the JIT DCN build
!pip install -q addict future lmdb yapf einops ninja
!nvcc --version | tail -1; nvidia-smi --query-gpu=name,memory.total --format=csv"""),
 ("code", """CKPT = os.path.dirname(find('pretrained_RIDCP.pth')); print(CKPT)
!mkdir -p /kaggle/working/demo && cd /kaggle/working/RIDCP_dehazing/examples && cp canon_input.png cityscape_input.png BJ_Baidu_544.jpeg /kaggle/working/demo/
!python -I methods/ridcp/run_ridcp.py --ridcp /kaggle/working/RIDCP_dehazing --ckpt {CKPT} --inputs /kaggle/working/demo --out /kaggle/working/demo_out --flip --any-size"""),
 ("code", """# Look at the demo results (non-LMHaze images only) + S3 sanity value
import sys; sys.path.insert(0, '.')
from src.io import read_rgb; from src.scores import s3; from PIL import Image; from IPython.display import display
for p in sorted(glob.glob('/kaggle/working/demo_out/*.png')):
    a, b = read_rgb(p, None), read_rgb(p.replace('demo_out', 'demo_out_flip'), None)
    print(os.path.basename(p), 'S3 =', round(s3(a, b), 4))
    display(Image.open(p).reduce(3))"""),
 ("code", "keep('logs')\n!cp -r /kaggle/working/demo_out /kaggle/working/results/ && ls -R /kaggle/working/results | head"),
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
 ("code", SETUP), ("code", PIP + "\n!python -I tests/test_rules.py"),
 ("code", "# Demo: synthetic data only\n!python -I src/results.py report --synthetic\nTAG = 'synthetic'\n" + SHOW),
 ("code", """import glob, os
if GATE in ('G1', 'G2'):
    SPLIT = 'T' if GATE == 'G1' else 'E'
    DATA = os.path.dirname(find('lmhaze/train'))
    CKPT = os.path.dirname(find('pretrained_RIDCP.pth'))
    A2CR = find(f'a2cr_outputs/{SPLIT}')  # Maksim's flat folder: X.png, X_sigmaD.npy (methods/a2cr/README.md)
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
 ("code", "keep('analysis', 'metrics', 'rules', 'logs')\n!ls -R /kaggle/working/results | head -50"),
])
