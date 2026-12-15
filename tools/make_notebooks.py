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
 ("markdown", "# Stage 1 (G0): download LMHaze, hash it, extract, build the manifest\n\nAccelerator: none (CPU only). Internet: on. The output (~11 GB of extracted images) is attached as input to notebook 02.\n\nFor the E (test) split, hazy images are only hashed; their size comes from the file header. They are never displayed."),
 ("code", SETUP), ("code", PIP),
 ("code", "!python -I src/manifest.py --data /kaggle/working/lmhaze --dl /tmp/lmhaze_dl"),
 ("code", "keep('data', 'logs', 'requirements.txt')\n!ls -R /kaggle/working/results | head -50"),
])

nb("notebooks/01b_eda.ipynb", [
 ("markdown", "# Stage 1b (G0): exploratory data analysis, before any splits are drawn\n\nAccelerator: none (CPU only). Input: the output of notebook 01 (Add data -> Notebook output).\n\nFor train, we compute pixel statistics on every train pair. For test, we only look at manifest metadata and file sizes; no test pixels are decoded (DEVIATIONS.md #9)."),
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
 ("markdown", "# Stage 2 (G0): scene grouping, splits, leakage check\n\nAccelerator: none. Input: the output of notebook 01 (Add data -> Notebook output); the repo must already contain data/manifest.csv from stage 1.\n\nOnly GT images are decoded (pHash). Contact sheets are made for TRAIN only, plus the 20 closest T-E GT pairs."),
 ("code", SETUP), ("code", PIP),
 ("code", "shutil.copy(find('results/data/manifest.csv'), 'data/manifest.csv')\nDATA = os.path.dirname(find('lmhaze/train')); print(DATA)\n!python -I src/splits.py --data {DATA}"),
 ("code", "from IPython.display import Image, display\nfor p in ['data/leakage_closest20.png'] + sorted(glob.glob('data/scene_sheets/*.png')):\n    print(p); display(Image(p))\nprint(open('data/leakage_report.md').read())"),
 ("code", "keep('data', 'logs')\n!ls -R /kaggle/working/results | head -50"),
])

nb("notebooks/03_ridcp_smoke.ipynb", [
 ("markdown", "# Stage F (G0): RIDCP setup and a smoke test on the repo's own demo images (NO LMHaze)\n\nAccelerator: GPU T4. Internet: on. Input: your private Kaggle Dataset with the 3 RIDCP .pth files from Baidu."),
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

# ---------------- CORUN+ (replaces RIDCP, DEVIATIONS.md #11) ----------------
CORUN_COMMIT = "3c63f88c6529483f4dd3d9fde02b25104ced9bd4"
CORUN_SHA256 = "a29786c71a2f802ba7ec856426be50c8055938e21b04af0afba79616d81c140d"
CORUN_ENV = f"""# Separate Python 3.9 + PyTorch 2.1.2 (CUDA 12.1) environment, as the CORUN repo targets (DEVIATIONS.md #11).
# uv downloads a standalone CPython 3.9, so this works on Kaggle and Colab whatever their own Python is.
!pip install -q uv
!uv venv -q --seed -p 3.9 /tmp/corun-env   # --seed: pip + setuptools, needed by setup.py develop
!git clone -q https://github.com/cnyvfang/CORUN-Colabator /tmp/CORUN && git -C /tmp/CORUN checkout -q {CORUN_COMMIT} && git -C /tmp/CORUN log -1 --format='CORUN commit %H %cd'
TORCH = '--index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match'
!uv pip install -q -p /tmp/corun-env {{TORCH}} torch==2.1.2 torchvision==0.16.2 "setuptools<70" wheel cython -r /tmp/CORUN/basicsr_modified/requirements.txt -r /tmp/CORUN/requirements.txt imagehash pandas
!cd /tmp/CORUN/basicsr_modified && /tmp/corun-env/bin/python setup.py -q develop
!cd /tmp/CORUN && /tmp/corun-env/bin/python setup.py -q develop
# init_modules.py is skipped: it only downloads metric/loss weights used for training and evaluation.
!/tmp/corun-env/bin/python -c "import sys, torch; print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
CORUN_PY = '/tmp/corun-env/bin/python -I'"""
CHECK_W = f"""import hashlib
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
got = sha256(WEIGHTS); print(WEIGHTS, got)
assert got == '{CORUN_SHA256}', 'CORUN+ weights SHA-256 mismatch - stop'"""
DEMO = """# NON-LMHaze smoke-test images: real hazy web photos shipped in the RIDCP repo's examples/ folder
!mkdir -p /tmp/demo && cd /tmp/demo && for f in canon_input.png cityscape_input.png BJ_Baidu_544.jpeg; do wget -q https://raw.githubusercontent.com/RQ-Wu/RIDCP_dehazing/23c9b046fdd3c2a70df342d105dea07769c441e2/examples/$f; done; ls -la /tmp/demo"""

nb("notebooks/05_corun_smoke.ipynb", [
 ("markdown", "# Step F (G0): CORUN+ setup and a smoke test on NON-LMHaze images\n\nAccelerator: GPU T4. Internet: on. Inputs: the code dataset and the `corun-pretrained-weights` dataset.\n\nNo LMHaze image is touched here."),
 ("code", SETUP), ("code", CORUN_ENV),
 ("code", "WEIGHTS = find('CORUN*.pth')  # Kaggle stores CORUN+.pth as CORUN.pth; content checked by SHA-256 below\n" + CHECK_W), ("code", DEMO),
 ("code", """# Official-pipeline channel order (RGB), with the flip pass used by S3; then simple_test.py order (BGR) for comparison
!{CORUN_PY} methods/corun/run_corun.py --corun /tmp/CORUN --weights "{WEIGHTS}" --inputs /tmp/demo --out /tmp/smoke/rgb --flip --any-size
!{CORUN_PY} methods/corun/run_corun.py --corun /tmp/CORUN --weights "{WEIGHTS}" --inputs /tmp/demo --out /tmp/smoke/bgr --any-size --bgr"""),
 ("code", """import sys; sys.path.insert(0, '.')
from src.io import read_rgb; from src.scores import s3
import matplotlib.pyplot as plt, numpy as np
names = sorted(os.listdir('/tmp/smoke/rgb'))
fig, ax = plt.subplots(len(names), 3, figsize=(15, 4 * len(names)), squeeze=False)
for r, n in enumerate(names):
    src = [p for p in glob.glob('/tmp/demo/*') if os.path.splitext(os.path.basename(p))[0] == os.path.splitext(n)[0]][0]
    a, af, b = read_rgb(f'/tmp/smoke/rgb/{n}', None), read_rgb(f'/tmp/smoke/rgb_flip/{n}', None), read_rgb(f'/tmp/smoke/bgr/{n}', None)
    print(n, 'S3 =', round(s3(a, af), 4), ' mean |RGB-BGR output| =', round(float(np.abs(a / 255. - b / 255.).mean()), 4))
    for c, (im, t) in enumerate([(read_rgb(src, None), 'hazy input'), (a, 'CORUN+ (RGB, official pipeline)'), (b, 'CORUN+ (BGR, simple_test.py)')]):
        ax[r, c].imshow(im); ax[r, c].set_title(f'{n}: {t}'); ax[r, c].axis('off')
plt.tight_layout(); os.makedirs('analysis/corun_smoke', exist_ok=True); plt.savefig('analysis/corun_smoke/smoke.png', dpi=80); plt.show()"""),
 ("code", "keep('logs', 'analysis')\n!ls -R /kaggle/working/results | head"),
])

nb("notebooks/corun_colab.ipynb", [
 ("markdown", "# CORUN+ on Google Colab (Runtime > Change runtime type > T4 GPU)\n\nInstalls the repo's environment (Python 3.9, PyTorch 2.1.2, CUDA 12.1), downloads the CORUN+ weights, checks their SHA-256, then runs on a folder.\n\n"
  "**Gate rule:** until Farhan writes 'G1 open', INPUT_DIR must NOT contain LMHaze images (it defaults to 3 RIDCP demo photos)."),
 ("code", """# Our repo (private): add a Colab secret GITHUB_TOKEN (key icon on the left) with read access.
from google.colab import userdata
import subprocess, os, glob
tok = userdata.get('GITHUB_TOKEN')
subprocess.run(['git', 'clone', '-q', f'https://x-access-token:{tok}@github.com/farhan-9820/a2cr-phase2.git', '/content/a2cr-phase2'], check=True)
%cd /content/a2cr-phase2
!git remote set-url origin https://github.com/farhan-9820/a2cr-phase2.git && git log -1 --format='code commit %H'"""),
 ("code", CORUN_ENV),
 ("code", """# CORUN+ weights from the Google Drive link in the CORUN README -> ./pretrained_weights/
!pip install -q gdown
!mkdir -p pretrained_weights && gdown -q 18afbgAOLYYr8Ef4JsUtz8WNl9xzQ3cd9 -O pretrained_weights/CORUN+.pth
WEIGHTS = 'pretrained_weights/CORUN+.pth'
""" + CHECK_W),
 ("code", DEMO + "\nINPUT_DIR = '/tmp/demo'   # a folder of hazy images (NOT LMHaze before G1)\nOUT_DIR = '/content/corun_out'"),
 ("code", "!{CORUN_PY} methods/corun/run_corun.py --corun /tmp/CORUN --weights {WEIGHTS} --inputs {INPUT_DIR} --out {OUT_DIR} --flip --any-size"),
 ("code", "from IPython.display import Image, display\nfor p in sorted(glob.glob(f'{OUT_DIR}/*.png')):\n    print(p); display(Image(p, width=600))"),
])

nb("notebooks/06_runtime50_handoff.ipynb", [
 ("markdown", "# Step E (G0): package the runtime-check images for Maksim\n\nAccelerator: none. Input: notebook 01 output. This only copies files, nothing is decoded. Download `runtime50_for_maksim.zip` and put it in the shared Drive folder."),
 ("code", SETUP),
 ("code", """import zipfile
DATA = os.path.dirname(find('lmhaze/train'))
ids = open('data/splits/runtime50.txt').read().split()
z = '/kaggle/working/results/runtime50_for_maksim.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_STORED) as zf:
    for i in ids:
        zf.write(os.path.join(DATA, i), 'runtime50/' + os.path.basename(i))
    zf.write('data/splits/runtime50.txt', 'runtime50.txt')
    zf.write('methods/a2cr/runtime_check_README.md', 'README.md')
    zf.write('methods/a2cr/README.md', 'delivery_format_PROPOSAL.md')
print(len(ids), 'images ->', z, os.path.getsize(z) // 2**20, 'MB')"""),
])

SHOW = """from IPython.display import Image as Show, display, Markdown
import glob
for p in sorted(glob.glob(f'analysis/results_{TAG}/*.png')):
    display(Markdown(f'**{p}**')); display(Show(p))"""

nb("notebooks/04_results.ipynb", [
 ("markdown", "# Stage H/I: tables, rule freeze, results charts\n\nAccelerator: GPU T4 (needed for CORUN+ and LPIPS). Each section below only runs once its gate is set.\n\n"
  "- **Demo** (always runs): synthetic numbers, every chart watermarked SYNTHETIC.\n- **G1** (once Farhan says 'G1 open'): CORUN+ on T, tables for both methods on T, then the rule freeze -> show the JSON and its SHA-256 to Farhan, and stop.\n"
  "- **G2** (once the freeze is posted in Discord): CORUN+ on E, tables on E, report + charts. Run once.\n\n"
  "Inputs: notebook 01's output (LMHaze), the CORUN+ weights dataset, and Maksim's A2CR outputs as a Kaggle dataset containing `a2cr_outputs/<split>/` (X.png, X_sigmaD.npy)."),
 ("code", "GATE = ''   # '' (demo only), 'G1' or 'G2' -- set ONLY after Farhan opens the gate"),
 ("code", SETUP), ("code", PIP + "\n!python -I tests/test_rules.py"),
 ("code", "if GATE in ('G1', 'G2'):\n" + "\n".join("    " + l for l in CORUN_ENV.splitlines())),
 ("code", "# Demo: synthetic data only\n!python -I src/results.py report --synthetic\nTAG = 'synthetic'\n" + SHOW),
 ("code", """import glob, os
if GATE in ('G1', 'G2'):
    SPLIT = 'T' if GATE == 'G1' else 'E'
    DATA = os.path.dirname(find('lmhaze/train'))
    WEIGHTS = find('CORUN*.pth')  # Kaggle stores CORUN+.pth as CORUN.pth; content checked by SHA-256 below
    A2CR = find(f'a2cr_outputs/{SPLIT}')  # Maksim's flat folder: X.png, X_sigmaD.npy (methods/a2cr/README.md)
    OUT = '/kaggle/working/outputs'
    !{CORUN_PY} methods/corun/run_corun.py --corun /tmp/CORUN --weights "{WEIGHTS}" --inputs data/splits/{SPLIT}.txt --root {DATA} --out {OUT}/corun/{SPLIT}/full --flip
    !mkdir -p {OUT}/a2cr/{SPLIT}/full {OUT}/a2cr/{SPLIT}/sigmaD && cp {A2CR}/*.png {OUT}/a2cr/{SPLIT}/full/ && cp {A2CR}/*_sigmaD.npy {OUT}/a2cr/{SPLIT}/sigmaD/
    for m in ('corun', 'a2cr'):
        !python -I src/build_table.py --method {m} --split {SPLIT} --gate {GATE} --data {DATA} --outputs {OUT}"""),
 ("code", """if GATE == 'G1':
    !python -I src/results.py freeze --gate G1   # STOP here: send rules/*.json + SHA-256 to Farhan
elif GATE == 'G2':
    !python -I src/results.py report --split E --gate G2
    TAG = 'E'
""" + "\n".join("    " + l for l in SHOW.splitlines())),
 ("code", "keep('analysis', 'metrics', 'rules', 'logs')\n!ls -R /kaggle/working/results | head -50"),
])

