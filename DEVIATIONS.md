# Deviations from the brief

Every entry below is a place where we did something different from, or more
specific than, `AGENT_BRIEF_phase2.md`. Format for each entry:

- **Date:** when the change was made.
- **Change:** what we did differently.
- **Reason:** why.
- **E seen?:** whether the evaluation set E had been looked at (opened,
  viewed, scored, or run through any method) when this decision was made.
  This must stay "no" until Farhan says in writing that the freeze has been
  posted (gate G2).

All approvals below are by Farhan.

---

## #1 Image reader rejects non-RGB images instead of dropping alpha

- **Date:** 2026-12-15
- **Change:** The reader in `src/io.py` **rejects** (raises an error on) any
  image that has an alpha channel or is not plain RGB, instead of silently
  dropping the alpha channel.
- **Reason:** Brief section 4 (`image_io.read`) says "drop alpha", but
  section 6.G's test list says the reader should "reject ... an alpha
  channel". Farhan chose reject, so a bad input file is caught loudly
  instead of being silently fixed.
- **E seen?:** no
- **Approved by:** Farhan

## #2 S2 dark-channel min-filter border mode

- **Date:** 2026-12-15
- **Change:** The 15x15 min-filter used for score S2 (dark channel) uses
  `scipy.ndimage.minimum_filter` with `mode='nearest'`.
- **Reason:** The brief gives the filter size (15x15) but does not say how
  to handle the image border. `mode='nearest'` was chosen as a plain,
  standard default.
- **E seen?:** no
- **Approved by:** Farhan

## #3 S3 flip direction

- **Date:** 2026-12-15
- **Change:** The flip used for score S3 (RIDCP flip-consistency) is a
  horizontal flip (left-right).
- **Reason:** The brief defines S3 as `mean |f(I) - flip(f(flip(I)))|` but
  does not say which flip. Horizontal (left-right) was chosen.
- **E seen?:** no
- **Approved by:** Farhan

## #4 E hazy image width/height read from file header only

- **Date:** 2026-12-15
- **Change:** For E hazy images, width and height for the manifest are read
  from the file header only (PIL lazy `Image.open`, which reads header
  metadata without decoding pixel data). Pixels are never decoded.
- **Reason:** Brief section 3 forbids decoding, displaying, cropping or
  scoring E images before G2. Reading only the header keeps the manifest
  step (which needs width/height) inside that rule.
- **E seen?:** no
- **Approved by:** Farhan

## #5 LMHaze has no indoor/outdoor labels

- **Date:** 2026-12-15
- **Change:** LMHaze does not label individual scenes as indoor or outdoor;
  the paper only gives dataset-wide totals (3,545 outdoor pairs, 1,495
  indoor pairs). So:
  - `data/scenes.csv` uses `unlabelled` for every scene's indoor/outdoor
    field.
  - The draw of T (section 6.C.2) is done **without** stratification by
    indoor/outdoor, as the brief allows when labels are missing.
  - The indoor/outdoor breakdown in step I (section 6.I.3) is dropped, since
    there is no label to break down by.
- **Reason:** No per-image or per-scene indoor/outdoor label exists in the
  dataset as distributed; only aggregate counts appear in the paper.
- **E seen?:** no
- **Approved by:** Farhan

## #6 RIDCP "default settings" interpreted as the README's official command

- **Date:** 2026-12-15
- **Change:** "Default settings" for RIDCP inference (brief section 6.F.4)
  is interpreted as the exact command shown in the RIDCP README:
  `--use_weight --alpha -21.25`, together with the checkpoint
  `weight_for_matching_dehazing_Flickr.pth`. This is not the same as the
  bare argparse defaults, which would give `alpha=1.0` with no
  `--use_weight` flag.
- **Reason:** The README presents `--use_weight --alpha -21.25` as the
  official way to run the released model, so that is treated as "default
  settings" for this pilot rather than the argparse code defaults.
- **E seen?:** no
- **Approved by:** Farhan

## #7 RIDCP padding: relying on the network's own internal padding

- **Date:** 2026-12-15
- **Change:** We do not add our own reflect-padding before calling RIDCP.
  RIDCP's own `VQWeightDehazeNet.test()` already reflect-pads the bottom and
  right edges to a multiple of m=32 (always adding at least one extra block,
  i.e. size becomes `(h//32 + 1) * 32`) and crops the output back to the
  original size. We rely on this built-in behaviour instead of padding
  ourselves. At 1200x800, the image is below the model's `max_size` of
  1500x1500 (no internal downscaling happens).
- **Reason:** Padding is already handled correctly inside the RIDCP code; a
  second, outer padding step would be redundant and could interact badly
  with the crop-back step.
- **Status:** pending smoke-test verification.
- **E seen?:** no
- **Approved by:** Farhan

## #8 Library versions pinned to Kaggle's preinstalled versions

- **Date:** 2026-12-15
- **Change:** `requirements.txt` (generated in notebook 01) pins
  every library to whatever version comes preinstalled on Kaggle, rather
  than picking versions independently. The only libraries installed on top
  of the Kaggle image are `imagehash==4.3.1`, `lpips==0.1.4`, and `gdown`.
- **Reason:** Running on Kaggle (section 6.F.4, since RIDCP needs a CUDA
  GPU Farhan's PC does not have) means the base environment is fixed by
  Kaggle; pinning to what's already there avoids fighting the preinstalled
  stack, and only the packages actually missing were added.
- **E seen?:** no
- **Approved by:** Farhan

## #9 EDA on all train pixels before the split; test EDA from metadata only

- **Date:** 2026-12-15
- **Change:** `src/eda.py` (notebook 01b) computes pixel statistics on
  **all** train images, before the splits are drawn. This includes images
  that later go to `unused`. The brief says `unused` is never inspected
  again *after* the split; the EDA happens before, so that rule still holds.
  For the test split (E), EDA uses only manifest metadata (counts, sha256,
  width, height) and file sizes from `os.stat`; scene sizes for test come
  from identical GT sha256 only. No test pixels are decoded. The per-image
  hazy-vs-GT metrics (PSNR, SSIM, CIEDE2000) saved to
  `metrics/train_input_vs_gt.csv` are reused in step H for the T rows
  (LPIPS is computed later). **No rule-search score (S1, S2, S3) is computed
  in the EDA**: scores on T are only allowed after G1. `eda.py` refuses to
  run once `data/splits/*.txt` exist (run order 01 -> 01b -> 02). The
  example-scene grid uses rng seed 0, unrelated to `seed_T_draw`.
- **Reason:** Understand the data (haze levels, scene structure) before
  drawing the splits, without touching E or previewing the rule scores.
- **E seen?:** no
- **Approved by:** Farhan

## #10 LMHaze has 40 train / 14 test scenes, not <=8 frames per scene: T = 10 whole scenes

- **Date:** 2026-12-15
- **Change:** `n_T_scenes` 150 -> **10** (whole train scenes, drawn with seed 20261205 as before; ~25% of train images). runtime50 unchanged in rule (whole non-T scenes until >= 50 images), so it is one or two scenes of 42-169 frames. The scene-level bootstrap is kept, with only 14 E scenes, so CIs will be wide. The "haze level" breakdown uses within-scene **quintiles** of PSNR(I,G) (1 = lightest 20%) instead of the raw rank.
- **Reason:** Notebook 01 found 3,925/1,115 pairs as expected but only 40 distinct train GTs and 14 distinct test GTs (byte-identical GT copies), with 42-169 hazy frames per GT. 150 scenes cannot be drawn.
- **E seen?:** no (E counted from manifest sha256 only)
- **Approved by:** Farhan

## #11 Neural baseline RIDCP -> CORUN+ — PENDING CO-AUTHOR APPROVAL

- **Date:** 2026-12-15
- **Change:** The neural baseline is CORUN+ (Fang et al., NeurIPS 2024; https://github.com/cnyvfang/CORUN-Colabator at commit 3c63f88c6529483f4dd3d9fde02b25104ced9bd4, weights `CORUN+.pth`, SHA-256 a29786c71a2f802ba7ec856426be50c8055938e21b04af0afba79616d81c140d) instead of RIDCP. Everywhere the brief says RIDCP, read CORUN+; S3 (flip disagreement) is computed on CORUN+ outputs. RIDCP code (`methods/ridcp/`, notebook 03) is kept but unused. Entries #6 and #7 (RIDCP settings) no longer apply.
- **Details:** CORUN+ runs in a separate Python 3.9 + PyTorch 2.1.2 / CUDA 12.1 environment (the repo's stated versions) inside the Kaggle/Colab notebook. Inference mirrors the repo's official validation path (`valid_corun.sh`): RGB input, `params_ema`, reflect-pad bottom/right to a multiple of m = 16, last-stage output. The repo's `simple_test.py` instead feeds OpenCV's BGR order; the smoke test runs both orders for comparison. `run_corun.py` imports only the network file (`corun_colabator/archs/corun_arch.py`): the package `__init__` files import all training modules (pyiqa, CLIP, ...), which break on install and are not used by the network, so they are bypassed with empty package stubs; network code and weights are unchanged. DA-CLIP weights are not downloaded: the CORUN network does not use them at inference (only Colabator training does).
- **Reason:** RIDCP's weights are only available from a Baidu share that needs a login; no other copy exists.
- **E seen?:** no
- **Approved by:** Farhan — **pending co-author (Maksim) approval**
