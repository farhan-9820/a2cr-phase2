# LMHaze data notes

- Source: https://github.com/wangzrk/LMHaze, Google Drive `train.zip` (id 10BiQF9oTexwo3EdRKeyqhY39Q_qAAAc2, 8.7 GB) and `test.zip` (id 1V-PwHbLfNgg1nF64bPK9HHUlc93bDSGs, 2.4 GB). Archive SHA-256 in `manifest.csv` (role `archive`).
- Actual layout (notebook 01, 2026-12-15): `<split>/<split>/{GT,hazy}/_G5I####.png`, all PNG 1200x800 or 800x1200; no `logit/` folder in the archives.
- **Pairing rule (confirmed):** `hazy/<name>` pairs with `GT/<name>` (same file name); 0 unmatched files in either split. The GT file is a byte-identical copy per hazy image.
- **Counts (confirmed):** train 3,925 pairs, test 1,115 pairs (matches brief). **But only 40 distinct train GTs and 14 distinct test GTs** (42-169 hazy images per GT): see logs/stage1_report.md and the open question to Farhan.
- Scene rule: identical GT SHA-256, then pHash Hamming <= 6 union-find, per split (`src/splits.py`).
- Indoor/outdoor: not provided by LMHaze -> `unlabelled` (DEVIATIONS.md #5).
