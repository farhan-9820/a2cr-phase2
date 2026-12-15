# LMHaze data notes

- Source: https://github.com/wangzrk/LMHaze, Google Drive `train.zip` (id 10BiQF9oTexwo3EdRKeyqhY39Q_qAAAc2, 8.7 GB) and `test.zip` (id 1V-PwHbLfNgg1nF64bPK9HHUlc93bDSGs, 2.4 GB). Archive SHA-256 in `manifest.csv` (role `archive`).
- Expected layout (from the LMHaze repo's training config): `<split>/{GT,hazy,logit}`.
- **Pairing rule: PENDING** — to be confirmed from notebook 01 output (`logs/stage1_report.md`). Working assumption in `src/splits.py::gt_of`: `hazy/<name>` pairs with `GT/<name>`.
- Scene rule: identical GT SHA-256, then pHash Hamming <= 6 union-find, per split (`src/splits.py`).
- Indoor/outdoor: not provided by LMHaze -> `unlabelled` (DEVIATIONS.md #5).
