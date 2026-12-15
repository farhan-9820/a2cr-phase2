# A²CR B8 runtime check (step E) — for Maksim

This folder holds the **runtime-check images**: one whole LMHaze *train* scene (93 hazy images, 1200x800 PNG),
drawn with seed 20261215 from train scenes that are **not** in the tuning set T and not in the test set E
(`runtime50.txt` lists them; whole scenes are kept, so it is 93 rather than 50 — see DEVIATIONS.md #10).

Please:
1. Run A²CR **B8** on these images (no other settings changed).
2. Report the **seconds per 1200x800 image** (mean, and min/max if easy) and your **hardware** (CPU/GPU model, RAM).
3. Optional but useful: send back the outputs in the proposed format of `methods/a2cr/README.md`
   (`X.png`, `X_sigmaD.npy`, `run_log.csv`), so we can check the loader before G1.

Farhan records your answer in `logs/a2cr_runtime_check.md`.
