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

---

# Round 2: pattern matching, tiles chosen with words, each artwork once

Written and committed on 2026-12-05, **before** any round-2 code was written or run.
Round 1 above is unchanged. Round-2 results go to `results/results_round2.json`.

## Shared setup

- Same 2,048 tiles, same 100 held-out targets, seed 7, 95% paired bootstrap over targets (10,000 resamples).
- **Shipped pipeline** = quadtree at a matched tile count + colour lookup table + repeat penalty (round 1).
- **Error** (main) = mean CIEDE2000 at 2 px per fine cell (256 x 144), as in round 1.
- **Fine error** (secondary) = the same at 4 px per fine cell (512 x 288), where texture inside tiles shows more.

## The new matching rule

- Each tile gets a **pattern**: the mean CIELAB colour of each of its 4 quarters (2 x 2).
- Each slot gets the same: the 4 quarters of the slot, read from the target at 2 px per fine cell.
- **Pattern distance** = square root of the mean, over the 4 quarters, of the squared CIELAB distance.
- **Pattern shortcut**: take the 32 tiles nearest by mean colour from the lookup table, re-rank them by pattern distance.
  The repeat penalty then walks this ranked list.

| # | Claim | Pass rule |
|---|-------|-----------|
| H6 | Pattern matching beats mean-colour matching, both in the shipped pipeline at 2,304 +/- 2% tiles | Error drops by at least 5% and the interval excludes 0 |
| H7 | The pattern shortcut is as good as an exact pattern search over all 2,048 tiles (uniform grid, no penalty) | Upper end of the error interval at most +2% |
| H8 | With pattern matching, the quadtree beats the uniform grid at the same tile count (round 1's H2 failed with mean colours) | Error lower and the interval excludes 0 |

## Tiles chosen with words

- Model: CLIP ViT-B/32 (`Xenova/clip-vit-base-patch32`, quantized ONNX), run with transformers.js, the same model the browser uses.
- Museum tile embeddings come from the 200 px thumbnails. Prompt text: `a painting of {prompt}`.
- **Weak labels**: a tile counts as matching a prompt if its title contains one of the prompt's keywords
  (whole word, any case). Titles miss many true matches, so this measures lift, not true precision.
- **Lift** = share of keyword tiles among the 50 tiles closest to the prompt / share among all 2,048 tiles.
- Prompts with fewer than 10 keyword tiles are left out and listed.

| Prompt | Title keywords |
|---|---|
| the sea | sea, ocean, coast, harbor, harbour, beach, waves, marine, seascape, bay, shore |
| a horse | horse, horses, horseman, rider, riders, cavalry, equestrian |
| flowers | flower, flowers, bouquet, rose, roses, lily, lilies, tulip, tulips, peonies, chrysanthemum, chrysanthemums, floral, blossom, blossoms |
| a portrait of a woman | woman, lady, madame, mrs, queen, princess |
| a dog | dog, dogs, hound, hounds, puppy, spaniel, terrier |
| a ship | ship, ships, boat, boats, sailboat, vessel, steamer, frigate, schooner, yacht |
| mountains | mountain, mountains, mount, alps, peak, hills, valley |
| a church | church, cathedral, chapel, abbey, mosque, temple |
| a cat | cat, cats, kitten |
| trees | tree, trees, forest, woods, oak, pine, grove |
| birds | bird, birds, crane, cranes, heron, owl, parrot, hawk, eagle, duck, ducks, rooster, sparrow |
| a city street | street, city, town, square, boulevard, avenue, paris, london, venice |

| # | Claim | Pass rule |
|---|-------|-----------|
| H9 | CLIP finds tiles that match the words | Median lift at least 3 over the prompts kept |
| H10 | A word-chosen set of 512 tiles still builds a recognisable mosaic | Error of the shipped pipeline (with pattern matching) on the top-512 tiles, averaged over the 12 prompts, rises by at most 15% versus a random 512 tiles |

## Each artwork used once

- Quadtree at 2,000 +/- 2% slots, so every slot can get a different artwork. Cost = pattern distance.
- **Optimal**: the assignment with the lowest total cost (`scipy.optimize.linear_sum_assignment`).
- **Greedy unique**: slots in drawing order, each takes the nearest artwork not used yet.
- **Shipped**: repeats allowed, with the repeat penalty, same slots.

| # | Claim | Pass rule |
|---|-------|-----------|
| H11 | Optimal beats greedy unique | Error drops by at least 10% and the interval excludes 0 |
| H12 | Using each artwork once is affordable | Optimal error is at most 20% above the shipped pipeline |

The browser solver is tested separately: it must reach the same total cost as scipy (within 1e-6, relative). Its speed is reported as a description.

## Robustness checks (reported whatever the result)

1. H6 and H8 with a 1,024-tile library, and on the bundled real photographs (no interval if fewer than 20).
2. H6 and H8 on the fine error.
3. H9 with the prompt text `a photo of {prompt}`.
4. H11 and H12 with a 512-tile library (each artwork used at most 4 times).

## Real vs simulated

All tiles and targets are real images. The keyword labels are weak labels from titles. Nothing is simulated in round 2.
