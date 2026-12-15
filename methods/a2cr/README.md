# A²CR delivery format

**Status: PROPOSAL — not yet confirmed by Maksim/Farhan.**

This is what we are asking Maksim to send back for A²CR (variant B8). It is
a proposal, not a final spec. If Maksim sends something different, we adapt
our loader to read what he actually sends — we do not ask him to redo his
output — and we record the change in `DEVIATIONS.md`.

## Per hazy input file `X.png`

- `X.png` — the dehazed output. 8-bit sRGB PNG, same size and same file
  name as the input.
- `X_sigmaD.npy` — the raw optical-depth standard-deviation map. float32,
  shape H×W, no smoothing and no normalisation.

## Per batch

- One `run_log.csv` per batch, with columns:
  - `file`
  - `a2cr_commit`
  - `variant` (always `B8` for this pilot)
  - `hardware`
  - `seconds`

## Where these go

Shared Google Drive folder, under `a2cr_outputs/<split>/` (e.g.
`a2cr_outputs/T/`, `a2cr_outputs/E/`, `a2cr_outputs/runtime50/`).

## Runtime check (section 6.E of the brief)

Before the full T/E runs, we are asking Maksim for a runtime check on the
~50 images in `splits/runtime50.txt` (drawn from the unused part of the
official train split, never from T or E):

- Report **B8 seconds per 1200x800 image**, and **state his hardware**.
- This gets recorded in `logs/a2cr_runtime_check.md`.
