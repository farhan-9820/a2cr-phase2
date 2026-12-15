# Leakage report (step D)

- pHash: imagehash.phash(img, hash_size=8) after RGB -> grayscale (PIL 'L') -> resize 256x256 (LANCZOS); flag if Hamming <= 6
- T GTs (distinct sha256): 10; E GTs (distinct sha256): 14; pairs compared: 140
- T: 10 scenes / 983 images; runtime50: 1 scenes / 93 images; unused: 29 scenes / 2849 images; E: 14 scenes / 1115 images
- Train scenes with any GT within 6 of an E GT: 1 (all excluded from T and runtime50)
- Flagged pairs in final T: 0 
- Scenes removed from T (in draw order): ['train_s0000']; flagged pairs: [(0, 'train_s0000', 'test_s0013')]
- Replacements (next in rng order): ['train_s0038']
- Hamming distance over final T x E: min 22, 1st percentile 22.0, median 32.0
- 20 closest pairs: data/leakage_closest20.png

| rank | d | T scene | E scene |
|---|---|---|---|
| 1 | 22 | train_s0027 | test_s0012 |
| 2 | 22 | train_s0039 | test_s0003 |
| 3 | 22 | train_s0001 | test_s0001 |
| 4 | 22 | train_s0038 | test_s0012 |
| 5 | 22 | train_s0025 | test_s0005 |
| 6 | 24 | train_s0003 | test_s0009 |
| 7 | 24 | train_s0027 | test_s0001 |
| 8 | 24 | train_s0027 | test_s0004 |
| 9 | 24 | train_s0027 | test_s0008 |
| 10 | 24 | train_s0027 | test_s0009 |
| 11 | 24 | train_s0039 | test_s0007 |
| 12 | 24 | train_s0019 | test_s0006 |
| 13 | 24 | train_s0019 | test_s0013 |
| 14 | 26 | train_s0003 | test_s0008 |
| 15 | 26 | train_s0003 | test_s0005 |
| 16 | 26 | train_s0003 | test_s0010 |
| 17 | 26 | train_s0010 | test_s0006 |
| 18 | 26 | train_s0039 | test_s0012 |
| 19 | 26 | train_s0001 | test_s0012 |
| 20 | 26 | train_s0038 | test_s0003 |

## Farhan's visual verdict on the 20 closest pairs

_(to be filled by Farhan)_

## Scene grouping

- train: 40 scenes; size distribution {42: 1, 51: 1, 60: 2, 63: 3, 65: 1, 66: 1, 68: 1, 70: 1, 78: 3, 83: 1, 84: 2, 87: 2, 92: 1, 93: 1, 96: 1, 103: 2, 104: 1, 106: 1, 113: 1, 115: 1, 116: 1, 119: 1, 120: 1, 123: 1, 130: 1, 135: 1, 145: 1, 146: 1, 147: 1, 152: 1, 168: 1, 169: 1}
- test: 14 scenes; size distribution {20: 1, 41: 1, 44: 1, 45: 1, 64: 1, 76: 2, 87: 1, 97: 1, 100: 1, 106: 1, 118: 1, 119: 1, 122: 1}
