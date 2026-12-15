# RIDCP provenance

## Repo and commit

- Repo: https://github.com/RQ-Wu/RIDCP_dehazing
- Default branch: `master`
- Latest commit as checked: `23c9b046fdd3c2a70df342d105dea07769c441e2`
  (2023-06-02, "Update README.md")
- Commit actually used for our runs: **TO FILL** after clone on Kaggle.

## Checkpoints

| File | What it is | Used for |
|---|---|---|
| `pretrained_HQPs.pth` | VQGAN high-quality-prior codebook | prior for the dehazing network |
| `pretrained_RIDCP.pth` | dehazing network | used for inference |
| `weight_for_matching_dehazing_Flickr.pth` | matching weight | used together with `--use_weight` |

- Source: Baidu Disk, https://pan.baidu.com/s/1ps9dPmerWyXILxb6lkHihQ
  (password: `huea`). The README's Google Drive links are broken /
  "TBD" (see repo issue #23).
- Obtained by Farhan, uploaded to a private Kaggle Dataset for use in the
  pilot (so the Kaggle notebooks don't depend on Baidu access at run time).
- SHA-256 of each checkpoint:

| File | SHA-256 |
|---|---|
| `pretrained_HQPs.pth` | TO FILL |
| `pretrained_RIDCP.pth` | TO FILL |
| `weight_for_matching_dehazing_Flickr.pth` | TO FILL |

## Inference command

```
python inference_ridcp.py -i <in> -w pretrained_models/pretrained_RIDCP.pth -o <out> --use_weight --alpha -21.25
```

Note: the README itself shows `--use weight` (a space), which is a typo for
the actual argparse flag `--use_weight`.

- Precision: FP32.
- Batch size: 1.
- `max_size`: default 1500. Images where `h*w > 1500^2` are downscaled
  internally before processing. Our images are 1200x800 (`h*w = 960,000`),
  which is under that threshold, so no internal downscaling happens.

## Padding

- Padding factor `m = 32`.
- Reflect-style padding, applied to the bottom and right edges only.
- Handled internally by `VQWeightDehazeNet.test()` in
  `basicsr/archs/dehaze_vq_weight_arch.py`; output is cropped back to the
  original size after inference. See `DEVIATIONS.md` #7 — we rely on this
  built-in padding rather than adding our own.

## Install note

Installing needs the DCNv2 CUDA extension to be built, via:

```
BASICSR_EXT=True python setup.py develop
```

See repo issue #13.

## Training data

- VQGAN / HQP codebook: pretrained on DIV2K + Flickr2K (per README).
- Dehazing network: trained on hazy images synthesised by the authors'
  phenomenological pipeline, applied to `rgb_500` (500 clean images), using
  depth estimated by RA-Depth (per `options/RIDCP.yml`,
  `HazeOnlineDataset`).
- Exact origin of the 500 clean images in `rgb_500`: **TO CONFIRM** from
  the paper's data section.

## Evaluation-only sets (paper)

The paper uses O-HAZE, I-HAZE, NH-HAZE, Dense-Haze, RTTS and Fattal's
dataset for evaluation only, not for training. On that basis, there is no
training overlap found with I-HAZE, O-HAZE, Dense-Haze or NH-HAZE. This is
from a secondary source — **to double-check in the PDF**.

## LMHaze

RIDCP (CVPR 2023, arXiv 2304.03994) predates LMHaze (arXiv 2410.16095,
2024). So LMHaze cannot be in RIDCP's training data.

## Hardware

- Kaggle, T4 GPU, FP32, batch size 1.
- Smoke test timings (2-3 non-LMHaze demo images): **TO FILL**.
