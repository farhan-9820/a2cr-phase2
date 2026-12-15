# EDA summary

Train: pixel statistics on all train pairs (before splits). Test: manifest metadata and file sizes only (no pixels decoded).

- Files per split/role: test: gt=1115, hazy=1115; train: gt=3925, hazy=3925
- Resolutions (hazy+GT): test: 1200x800 landscape=2230; train: 1200x800 landscape=7850
- Median file size (MB): train hazy 0.79; train gt 1.56; test hazy 0.75; test gt 1.47
- train: 3925 GT files, 40 distinct sha256; copies per distinct GT {42: 1, 51: 1, 60: 2, 63: 3, 65: 1, 66: 1, 68: 1, 70: 1, 78: 3, 83: 1, 84: 2, 87: 2, 92: 1, 93: 1, 96: 1, 103: 2, 104: 1, 106: 1, 113: 1, 115: 1, 116: 1, 119: 1, 120: 1, 123: 1, 130: 1, 135: 1, 145: 1, 146: 1, 147: 1, 152: 1, 168: 1, 169: 1}
- test: 1115 GT files, 14 distinct sha256; copies per distinct GT {20: 1, 41: 1, 44: 1, 45: 1, 64: 1, 76: 2, 87: 1, 97: 1, 100: 1, 106: 1, 118: 1, 119: 1, 122: 1}
- train: 40 scenes (scenes = sha256 + pHash union-find); size distribution {42: 1, 51: 1, 60: 2, 63: 3, 65: 1, 66: 1, 68: 1, 70: 1, 78: 3, 83: 1, 84: 2, 87: 2, 92: 1, 93: 1, 96: 1, 103: 2, 104: 1, 106: 1, 113: 1, 115: 1, 116: 1, 119: 1, 120: 1, 123: 1, 130: 1, 135: 1, 145: 1, 146: 1, 147: 1, 152: 1, 168: 1, 169: 1}
- test: 14 scenes (scenes = identical GT sha256 only (no pHash, no pixels)); size distribution {20: 1, 41: 1, 44: 1, 45: 1, 64: 1, 76: 2, 87: 1, 97: 1, 100: 1, 106: 1, 118: 1, 119: 1, 122: 1}
- Train pairs measured: 3925 -> metrics/train_input_vs_gt.csv
- PSNR(I,G) dB: median 13.9 (5-95%: 11-18.4)
- SSIM(I,G): median 0.583 (5-95%: 0.389-0.772)
- CIEDE2000(I,G): median 16.6 (5-95%: 9.93-24.4)
- Mean brightness: hazy 0.529 vs GT 0.492; hazy > GT in 71% of images
- Mean contrast: hazy 0.089 vs GT 0.211; hazy > GT in 0% of images
- Mean saturation: hazy 0.112 vs GT 0.195; hazy > GT in 13% of images

## Figures (analysis/eda/)

- `counts_per_split_role.png`: file counts per split and role
- `resolution_orientation.png`: resolution and orientation counts
- `file_size_hist.png`: file size histograms, hazy vs GT, per split (os.stat)
- `gt_duplication.png`: GT duplication (files per distinct GT sha256)
- `scene_sizes.png`: scene-size histograms (test: GT sha256 only)
- `input_vs_gt_metrics_hist.png`: PSNR / SSIM / CIEDE2000 of hazy input vs GT (train)
- `brightness_contrast_saturation.png`: brightness (mean luminance), RMS contrast (std luminance), mean HSV saturation: hazy vs GT
- `rgb_hist_hazy_vs_gt.png`: pooled RGB histograms, hazy vs GT, 200 random train pairs
- `ladder_psnr_vs_rank.png`: PSNR(I,G) (dB) vs within-scene rank (40 scenes with >= 2 images)
- `ladder_contrast_I_vs_rank.png`: RMS contrast of hazy input vs within-scene rank (40 scenes with >= 2 images)
- `example_scenes.png`: 6 random train scenes (rng seed 0), GT then hazy images by PSNR desc
