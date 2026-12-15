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

## Preliminary notes (not the verdict)

Notes from a first look at the contact sheet on 2026-12-15, for reference only; the verdict above is Farhan's.

- **Impression: no duplicate or near-duplicate scenes among the 20 closest T-E pairs (d = 22-26).** Every pair shows a different camera position, framing and main objects. Several T scenes recur in the list (train_s0027 x5, train_s0003 x4) because their GTs are generically similar, not because they match one E scene.
- **Caveat 1, shared locations and props:** LMHaze was shot at a few sites with the same colour chart on the same wooden easel. Some T-E pairs show the same place from a different view with different objects: train_s0039 vs test_s0003/test_s0007 (bottled-water storage area; scooter vs yellow bicycle/ladder), train_s0019 vs test_s0006 (water-bottle stacks). The blue safety sign in train_s0003 also appears, fully visible, in test_s0013. That is the same location, not the same scene, so it is not flagged under the agreed rule.
- **Caveat 2, rotated test GTs:** several E GTs (test_s0004, test_s0008, test_s0009) have sideways content, with text and easels at 90 degrees, although they are stored as 1200x800. They are left as stored, following the brief's "never rotate" rule.
- The one real leak (train_s0000 = test_s0013 at d = 0) was already removed from T automatically (see above).

## Scene grouping

- train: 40 scenes; size distribution {42: 1, 51: 1, 60: 2, 63: 3, 65: 1, 66: 1, 68: 1, 70: 1, 78: 3, 83: 1, 84: 2, 87: 2, 92: 1, 93: 1, 96: 1, 103: 2, 104: 1, 106: 1, 113: 1, 115: 1, 116: 1, 119: 1, 120: 1, 123: 1, 130: 1, 135: 1, 145: 1, 146: 1, 147: 1, 152: 1, 168: 1, 169: 1}
- test: 14 scenes; size distribution {20: 1, 41: 1, 44: 1, 45: 1, 64: 1, 76: 2, 87: 1, 97: 1, 100: 1, 106: 1, 118: 1, 119: 1, 122: 1}
