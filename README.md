# Mosaic Mirror

**Write-up:** [I rebuilt an Art Basel photo booth. Eight of my twelve ideas survived.](https://medium.com/@faycal.zouine.usa/i-rebuilt-an-art-basel-photo-booth-eight-of-my-twelve-ideas-survived-a9635b48c2a8) (Medium)

A mirror that rebuilds you out of 2,048 artworks.

**Original work:** the idea comes from **UNK x YOU** by Jeremy Michael Taylor ([UNKANIVALI](https://www.unkanivali.com), [@unkanivali](https://www.instagram.com/unkanivali/)), the live photomosaic booth I saw during Art Basel week in Miami, December 2026. All credit for the concept goes to him. This repo is my independent rebuild.

Point your webcam at yourself. Every part of the picture is replaced by a small painting, print or textile whose colour matches. From far away you see yourself. Up close you see the art.

![Target, uniform grid, and the full method](results/examples.jpg)

*Left: the target. Middle: same-size tiles. Right: this project, with the same number of tiles (small ones where there is detail).*

![The booth screen: tiny tiles inside the print frame, bigger ones toward the edges (demo picture, colour shift on)](results/app.jpg)

## Try it

**In the browser** (after GitHub Pages is turned on for the `docs/` folder): https://zfayfay.github.io/mosaic-mirror/

**On your computer:**

```bash
git clone https://github.com/ZFayFay/mosaic-mirror.git
cd mosaic-mirror/docs
python3 -m http.server 8000
# open http://localhost:8000
```

On a Mac you can also double-click `start.command` (the first time: right-click, Open). It picks a free port and opens the page.

No install, no account. The picture is built on your device. Nothing is uploaded.
The word feature downloads a 64 MB model the first time (90 MB more for your own photos). The browser keeps it for next time.

The screen works like a photo booth: the whole window is the mosaic. Inside the gold frame (your print) the tiles are tiny; they grow in steps of two toward the edges, where single artworks are shown large and sharp. Every small picture is recoloured toward the colour it stands for (the museum's art is mostly muted, so this is what lets bright clothes stay bright).

What you can do:

- **Snap** (or Return) freezes the frame and zooms to your print. Zoom in further and tap any tile to see which artwork it is.
- **Solo / Group** picks a portrait or a landscape print.
- **Download print** saves the print at about 4,000 pixels on the long side.
- **Each artwork once** (after Snap) gives every tile of the print a different artwork, placed as well as mathematically possible. Tile sizes stay the same. It takes a few seconds. If the print has more tiles than there are artworks, each one is used as few times as possible.
- **The bar at the bottom** holds the settings and your own photos (**More** has the rest):
  - **Made of…** picks the tiles with words. Type "the sea" and the mosaic is built only from the 512 artworks that look most like the sea to an AI model (a quarter of the collection, so not all of them are seascapes). Works with your own photos too.
  - **Tiles** picks the picture set: **Museum art** (2,048 CC0 artworks from the Art Institute of Chicago), **NASA space** (2,048 images from the NASA Image and Video Library: nebulas, planets, Earth from orbit, launches), or **My photos**. NASA images are far more colourful: they cover about twice as much of the colour space (`results/tilesets.json`).
  - **My photos (folder)** swaps the museum for your own pictures: every photo in the folder and its subfolders (up to 4,096; from a bigger folder, 4,096 taken evenly across it). You can also drag a folder onto the page, or pick photos one by one. Photos are read on your device and never uploaded.
    Apple Photos keeps its library in a package that a browser can't open as a folder: select photos in Photos, choose File > Export, and pick the export folder. HEIC photos open in Safari; in Chrome, export them as JPEG.
  - **Detail, Colour match, Vivid, Colour shift, Grout, Sharper.** Vivid stretches the contrast and boosts colour before matching (webcam pictures are flat), so an orange bag, a blue shirt and skin stay different colours. Colour shift (off by default) slowly rotates every colour together, as an effect. Sharper matches the four quarters of each tile, not only its average colour.
  - **Record 10 s**, **Full screen**, **Change source**.
- No camera? Use a photo, or watch the demo.

## Python version

```bash
pip install -r requirements.txt
python -m mosaic photo.jpg                      # -> photo_mosaic.png
python -m mosaic photo.jpg --tiles my_photos/   # your own tiles
python -m mosaic photo.jpg --unique             # each artwork once
python -m mosaic photo.jpg --words "the sea"    # only sea paintings (needs: cd tools && npm install)
python -m mosaic --webcam                       # live window, needs: pip install opencv-python
```

The Python code (`mosaic/core.py`) and the browser code (`docs/engine.js`) do the same steps.
Two tests feed both the same frames (a still, then a second noisy frame) and check they pick the same tiles.
The Python version always crops to 16:9. The browser also handles portrait cameras.

## How it works

1. **Shrink.** The frame becomes a grid of 128 x 72 cells, one colour each.
2. **Split.** Flat areas get big tiles (4x4 cells). Busy areas, like a face, get small ones (1x1). This is a quadtree.
3. **Match.** Each slot and each tile are described by the colours of their four quarters, so a tile that is dark on top and light below goes where the picture is dark on top and light below. Colours are compared in CIELAB, a colour space built to follow what the eye sees.
4. **Go fast.** A lookup table (32x32x32 colour bins) gives 32 candidates by average colour. Only those are compared quarter by quarter.
5. **Avoid repeats.** A tile is skipped if the same artwork already sits next door.
6. **Stay steady.** On video, a tile is kept unless a new one is clearly better. Without this, camera noise makes the tiles flicker.
7. **Draw.** One WebGL shader draws every tile from an atlas image. Big tiles come from a second atlas of 256 artworks at 256 px, so they stay sharp. The shader also recolours each tile (it moves the tile's average colour toward the colour it stands for, keeping its detail) and draws the grout.
8. **Words.** CLIP, a model that puts pictures and text in the same space, runs in the page. The museum tiles' vectors are precomputed; your own photos are read on your device. The 512 tiles closest to your words become the library.
9. **Each artwork once.** This is the assignment problem: up to 2,048 slots and 2,048 artworks, lowest total mismatch. It is solved exactly in the browser (shortest augmenting paths, in a Web Worker), and checked against scipy.
10. **Booth layout.** Allowed tile sizes depend on where a tile sits: the two smallest sizes inside the print frame, bigger steps farther out, with a little randomness. Within those limits, detail decides. The colour shift is a slow hue rotation plus a saturation boost, applied to the camera picture before matching.

## Does each idea help? The tests

Two rounds. Each round's rules were committed before its code.

Steps 2 to 6 are claims, so each one was tested.
The hypotheses and the pass/fail rules were written and committed **before** the experiment was run: see [`HYPOTHESES.md`](HYPOTHESES.md) and the first commit.

Results, with intervals: round 1 [`results/RESULTS.md`](results/RESULTS.md), round 2 [`results/RESULTS_round2.md`](results/RESULTS_round2.md).

**Not everything passed.** Three claims passed their rule and two failed. The quadtree is one of the failures: by the colour-error metric it is worse than a plain grid with the same number of tiles. It stays in the app because of how it looks, not because the number supports it. The results file explains each verdict.

**Round 2** (5 of 7 passed):

- Matching the four quarters of each tile cuts the error by 15% (12% at a finer scale). It is now the default.
- Word search finds the right artworks: tiles whose titles match the words are about 10 times more common among the top 50 than in the collection.
- "Each artwork once" places artworks 14% better than a simple greedy method, and 25% better than a stronger one. But using every artwork once more than doubles the error versus allowing repeats. It is a choice for prints, not the default.
- Variable tile sizes failed again, even with the better matching.

![Target, mean colour, quarter matching, each artwork once, made of "the sea"](results/examples_round2.jpg)

*Left to right: target, round-1 matching, quarter matching, each artwork once, made of "the sea". All with about 2,000 tiles.*
Every number there is written by `experiments/run_experiment.py` into `results/results.json`.

```bash
python -m experiments.run_experiment   # round 1, about 10 minutes
cd tools && npm install && cd ..       # CLIP for round 2 (same model as the browser)
python -m experiments.run_round2       # round 2, about 30 minutes
python -m pytest tests -q
python tests/browser_check.py          # opens the app in headless Chrome with a fake camera
```

**Real vs simulated.** Tiles and test targets are real museum images. The video used to test flicker is simulated (a still image plus noise). Browser speed was measured on a fake camera in headless Chrome, not on a real device.

## The tiles

**NASA set.** Built with `python -m mosaic.build_nasa` from images.nasa.gov. NASA material is generally not under copyright in the United States; each tile keeps its credit line, shown when you tap it. This project is not endorsed by NASA. To keep the set about space rather than people, and within NASA's media guidelines, the builder searches only space and Earth-science topics, drops images whose text mentions people, portraits, logos or patches, then looks at each image: CLIP drops photos of people, charts, diagrams, text slides and logos, and the YuNet face detector drops anything with a face left (`results/nasa_filter_report.json` counts what was removed). Filters can miss; a few tiles may still show a small figure or a logo on a rocket.

**Museum set.**

All 2,048 tiles are works the Art Institute of Chicago marks as public domain and releases under CC0.
See their [open access page](https://www.artic.edu/open-access/open-access-images). `docs/tiles/tiles.json` holds the title, artist and date of every tile.
Rebuild the set with `python -m mosaic.build_tiles`.

Museum art is mostly brown, cream and blue. Strong greens and purples are rare, so those colours match less well. The **Tint** slider helps.

## Limits

- The match uses one mean colour per tile. It ignores the shapes inside a tile.
- Dark, low-contrast scenes look muddy: the texture inside the tiles is stronger than the picture.
- Not tested on real webcam footage or on real phones yet.
- The Python live window is slow (a few frames per second). The browser is the real-time version.
- The app recolours tiles (65% by default) and boosts contrast and colour (Vivid); the experiments use neither. The booth layout and the colour effects are visual choices; they were not tested as hypotheses.

## Credits

Original concept: **UNK x YOU** by Jeremy Michael Taylor, the generative artist behind UNKANIVALI (Miami Beach). Website: [unkanivali.com](https://www.unkanivali.com). Instagram: [@unkanivali](https://www.instagram.com/unkanivali/). I saw the booth at his stand during Art Basel week in Miami, December 2026.
This is an independent rebuild. It uses no code, images or branding from that work.

Code: MIT licence. Tile images: CC0, Art Institute of Chicago.
