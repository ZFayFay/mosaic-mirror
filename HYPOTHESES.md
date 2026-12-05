# Hypotheses and pass/fail rules

Written and committed **before** any experiment code was run.
The experiment script must not change these rules. If a rule fails, the failure is reported.

## What is tested

A photomosaic rebuilds a picture out of small tile images.
Five design choices in this project are claims. Each one gets a test.

## Setup (fixed in advance)

- **Tiles:** 2,048 public-domain artworks from the Art Institute of Chicago (CC0). Real images.
- **Targets:** 100 other artworks from the same source, never used as tiles (held out). Real images. Cropped to 16:9.
- **Grid:** 128 x 72 fine cells. A tile covers 1x1, 2x2 or 4x4 fine cells.
- **Baseline:** uniform grid of 2x2 tiles (64 x 36 = 2,304 tiles), exact nearest tile by mean color in CIELAB.
- **Seed:** 7 for every random step.

## Metrics

- **Error (main metric):** mean CIEDE2000 colour difference between the mosaic and the target,
  both box-averaged to 2 pixels per fine cell (256 x 144). This mimics looking from a distance. Lower is better.
- **SSIM:** structural similarity on the same two images (secondary).
- **Adjacent-duplicate rate:** share of side-by-side tile pairs that are the same artwork.
- **Flicker:** share of tiles that change between two consecutive video frames.

All differences are paired per target image. Intervals are 95% bootstrap intervals over the 100 targets (10,000 resamples).
"Relative change" means (variant - baseline) / baseline on the mean.

## Hypotheses

| # | Claim | Pass rule |
|---|-------|-----------|
| H1 | Matching in CIELAB beats matching in RGB | Error drops by at least 3% and the interval excludes 0 |
| H2 | Variable tile sizes (quadtree: small tiles where there is detail) beat the uniform grid **at the same tile count** (2,304 +/- 2%) | Error drops by at least 5% and the interval excludes 0 |
| H3 | A repeat penalty (pick among the 8 best tiles, skip tiles already used within 2 cells) removes repetition cheaply | Adjacent-duplicate rate drops by at least 80% **and** error rises by at most 5% |
| H4 | A colour lookup table (32x32x32 RGB bins, 8 candidates per bin, re-ranked in CIELAB) is as good as the exact search | Error rises by at most 2% (upper end of the interval at most 2%) |
| H5 | Hysteresis (keep the previous tile unless the new one is better by more than 3 CIELAB units) stops flicker cheaply | Flicker drops by at least 80% **and** error rises by at most 3% |

H5 uses a **simulated** video: a still target plus random sensor noise.
- Assumption 1: noise is Gaussian with standard deviation 2 (on the 0-255 scale) per fine cell and channel.
- Assumption 2: 30 frames per target.
No real webcam footage is used in the experiment.

## Robustness checks (reported whatever the result)

1. Repeat H1-H4 with smaller tile libraries: 512 and 1,024 tiles (random subsets, seed 7).
2. Repeat H1-H4 on real photographs bundled with scikit-image (small sample, the count is reported).
3. Repeat H5 with noise standard deviation 1 and 4.
4. Describe error versus library size (256 to 2,048 tiles). No pass rule.

## Not tested here

- Speed in the browser is measured separately on a fake camera feed and reported as a description, not a hypothesis.
- How good the mosaic looks to people. The metrics are proxies.
