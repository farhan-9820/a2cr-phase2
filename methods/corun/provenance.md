# CORUN+ provenance

Status: neural baseline replacing RIDCP — **pending co-author (Maksim) approval** (DEVIATIONS.md #11).

## Code and weights

| Item | Value |
|---|---|
| Paper | Fang et al., "Real-world Image Dehazing with Coherence-based Pseudo Labeling and Cooperative Unfolding Network", NeurIPS 2024, arXiv 2406.07966 (v6 read) |
| Repo | https://github.com/cnyvfang/CORUN-Colabator |
| Commit used | `3c63f88c6529483f4dd3d9fde02b25104ced9bd4` (2026-07-23, "Update README.md") |
| Weight file | `CORUN+.pth` (150,048,606 bytes; keys `params`, `params_ema`; 18.67 M parameters) |
| SHA-256 | `a29786c71a2f802ba7ec856426be50c8055938e21b04af0afba79616d81c140d` |
| Download link | https://drive.google.com/file/d/18afbgAOLYYr8Ef4JsUtz8WNl9xzQ3cd9 (from the repo README), fetched 2026-12-15 with gdown |
| Our copy | private Kaggle dataset `farhanzarif98/corun-pretrained-weights` (with `SHA256SUMS`, `SOURCE.txt`); Kaggle renamed the file to `CORUN.pth` (no "+" allowed), same SHA-256 |
| Release date | README: "**2024-10-26:** Our results and pre-trained weights have been released!" — consistent with NeurIPS 2024. The Drive file's modification time is 2024-10-23. |
| DA-CLIP weights | **not downloaded.** DA-CLIP is the haze-density evaluator inside Colabator (training-time pseudo-label selection, paper §3.2/§4.1); the CORUN network used at inference (`network_g: type CORUN, depth 4`) contains no CLIP component. |
| Licence | The README says: "The codes are based on BasicSR. Please also follow their licenses." No separate licence file for CORUN-Colabator itself; BasicSR is Apache-2.0 (`basicsr_modified/LICENSE.txt`). |

## Inference settings (ours)

- Separate env: Python 3.9, PyTorch 2.1.2, torchvision 0.16.2, CUDA 12.1 wheels (repo's stated versions), installed with `uv` inside the notebook. `basicsr_modified` and the repo installed with `setup.py develop`; `init_modules.py` skipped (downloads metric/loss weights for training/evaluation only).
- `methods/corun/run_corun.py` mirrors the official validation path (`dehazing_options/valid_corun.sh` -> `Colabator.test()`): `CORUN(depth=4)`, `params_ema`, strict load, RGB in [0,1], FP32, batch 1, full resolution, output = last stage `net(x)[0]`, clamp to [0,1], saved with our rounding rule.
- **Padding m = 16**: reflect-pad bottom/right to a multiple of 16 (`val.window_size: 16`, `pad_test()`), crop back. 1200x800 is already a multiple of 16, so LMHaze images are not padded. (`simple_test.py` uses m = 8 — same result for LMHaze.)
- **Channel-order discrepancy in the repo:** the official validation/training data loaders convert to RGB (`img2tensor(..., bgr2rgb=True)`), but `corun_colabator/simple_test.py` feeds OpenCV's BGR array directly. We follow the official pipeline (RGB). The smoke test runs both and reports the difference.

## Training data (paper §4.1 and repo option files)

- **Stage 1, synthetic pretraining:** RIDCP500 — "500 clear images with depth maps estimated by [RA-Depth]", hazy images generated online "the same way of RIDCP" (`train_corun_by_depth.yml`: `RIDCP/rgb_500`, `RIDCP/depth_500`, `HazeOnlineDataset`).
- **Stage 2, Colabator fine-tuning:** URHI subset of RESIDE ("4,807 real hazy images") for pseudo-labels (`train_corun_with_colabator_by_depth.yml`: `UnannotatedHazyImages-cleaned`, `SemiHazeOnlineDataset`). The README offers a "Duplicate Removed URHI" download; how duplicates were removed is not described.
- **RTTS:** used as the validation set during training (both option files) and for evaluation (paper §4.1/4.2, plus Fattal's 31 images for visual comparison). Note: RTTS is real hazy images without ground truth; it is used for model selection, not as training input.
- Auxiliary pretrained models at training time only: DA-CLIP (haze density), MUSIQ (quality), VGG19 perceptual loss.

## Overlap check with our evaluation data

| Dataset | In paper (train or eval)? | In repo option files / README? |
|---|---|---|
| LMHaze | not found | not found |
| I-HAZE | not found | not found |
| O-HAZE | not found | not found |
| Dense-Haze | not found | not found |
| NH-HAZE | not found | not found |

- CORUN+ (released 2024-10-26) and LMHaze (arXiv 2410.16095, Oct 2024) are almost simultaneous, but LMHaze appears nowhere in CORUN's paper, options or README, and the training sets (RIDCP500, URHI, RTTS) are web/outdoor collections unrelated to LMHaze's own captures.
- **Unclear:** the source of the 500 clean images in RIDCP500 is not named in the RIDCP paper (arXiv 2304.03994). Dense-Haze and NH-HAZE appear there only as citations, not as data sources, so there is no evidence of overlap — but it cannot be ruled out from the text alone.

## Smoke test (non-LMHaze, Kaggle T4)

Run 2026-12-15 on a Kaggle **Tesla T4**, Python 3.9.25, PyTorch 2.1.2+cu121, weights SHA-256 verified in the notebook. Images: 3 real hazy web photos from the RIDCP repo's `examples/` (not LMHaze). Logs: `logs/corun_rgb_*.json`, `logs/corun_bgr_*.json`; figure: `analysis/corun_smoke/smoke.png`.

| Image | Size | Seconds (forward pass, RGB) | S3 (flip disagreement) | mean abs(RGB - BGR output) |
|---|---|---|---|---|
| BJ_Baidu_544.jpeg | 690x436 | 1.34 (first image includes GPU warm-up) | 0.0133 | 0.0109 |
| canon_input.png | 600x524 | 0.95 | 0.0115 | 0.0278 |
| cityscape_input.png | 400x600 | 0.72 | 0.0125 | 0.0317 |

Peak GPU memory 0.57 GB. These images are ~0.3 megapixels; a 1200x800 LMHaze image is ~0.96 MP, so expect roughly 2-3 s and ~2 GB per image (estimate, not measured). Both channel orders give visibly dehazed results; RGB (official pipeline) is slightly warmer/more saturated, BGR (simple_test.py) slightly cooler. We use RGB.
