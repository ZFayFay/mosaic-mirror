# Mosaic Mirror

A mirror that rebuilds you out of 2,048 artworks.

Point your webcam at yourself. Every part of the picture is replaced by a small painting, print or textile whose colour matches. From far away you see yourself. Up close you see the art.

![Target, uniform grid, and the full method](results/examples.jpg)

*Left: the target. Middle: same-size tiles. Right: this project, with the same number of tiles (small ones where there is detail).*

![The app: a frozen print, zoomed in, with the credit of the tapped tile](results/app.jpg)

## Try it

**In the browser** (after GitHub Pages is turned on for the `docs/` folder): https://zfayfay.github.io/mosaic-mirror/

**On your computer:**

```bash
git clone https://github.com/ZFayFay/mosaic-mirror.git
cd mosaic-mirror/docs
python -m http.server 8000
# open http://localhost:8000
```

No install, no account. The picture is built on your device. Nothing is uploaded.

What you can do:

- **Snap** freezes the frame. Then zoom in, and tap any tile to see which artwork it is.
- **Download print** saves a large image (4,096 pixels on the long side).
- **Record 10 s** saves a short video.
- **Full screen** turns the whole screen into the mirror. Press Enter to snap.
- **Use my photos as tiles** swaps the museum for your own pictures (a trip, your cats, your friends).
- No camera? Use a photo, or watch the demo.

## Python version

```bash
pip install -r requirements.txt
python -m mosaic photo.jpg                      # -> photo_mosaic.png
python -m mosaic photo.jpg --tiles my_photos/   # your own tiles
python -m mosaic --webcam                       # live window, needs: pip install opencv-python
```

The Python code (`mosaic/core.py`) and the browser code (`docs/engine.js`) do the same steps.
Two tests feed both the same frames (a still, then a second noisy frame) and check they pick the same tiles.
The Python version always crops to 16:9. The browser also handles portrait cameras.

## How it works

1. **Shrink.** The frame becomes a grid of 128 x 72 cells, one colour each.
2. **Split.** Flat areas get big tiles (4x4 cells). Busy areas, like a face, get small ones (1x1). This is a quadtree.
3. **Match.** Each slot gets the tile with the closest mean colour. Distance is measured in CIELAB, a colour space built to follow what the eye sees.
4. **Go fast.** Colours are looked up in a table (32x32x32 bins, 8 candidates each) instead of searching all 2,048 tiles.
5. **Avoid repeats.** A tile is skipped if the same artwork already sits next door.
6. **Stay steady.** On video, a tile is kept unless a new one is clearly better. Without this, camera noise makes the tiles flicker.
7. **Draw.** One WebGL shader draws every tile from a single atlas image.

## Does each idea help? The tests

Steps 2 to 6 are claims, so each one was tested.
The hypotheses and the pass/fail rules were written and committed **before** the experiment was run: see [`HYPOTHESES.md`](HYPOTHESES.md) and the first commit.

Results, with intervals: [`results/RESULTS.md`](results/RESULTS.md).

**Not everything passed.** Three claims passed their rule and two failed. The quadtree is one of the failures: by the colour-error metric it is worse than a plain grid with the same number of tiles. It stays in the app because of how it looks, not because the number supports it. The results file explains each verdict.
Every number there is written by `experiments/run_experiment.py` into `results/results.json`.

```bash
python -m experiments.run_experiment   # about 10 minutes
python -m pytest tests -q
python tests/browser_check.py          # opens the app in headless Chrome with a fake camera
```

**Real vs simulated.** Tiles and test targets are real museum images. The video used to test flicker is simulated (a still image plus noise). Browser speed was measured on a fake camera in headless Chrome, not on a real device.

## The tiles

All 2,048 tiles are works the Art Institute of Chicago marks as public domain and releases under CC0.
See their [open access page](https://www.artic.edu/open-access/open-access-images). `docs/tiles/tiles.json` holds the title, artist and date of every tile.
Rebuild the set with `python -m mosaic.build_tiles`.

Museum art is mostly brown, cream and blue. Strong greens and purples are rare, so those colours match less well. The **Tint** slider helps.

## Limits

- The match uses one mean colour per tile. It ignores the shapes inside a tile.
- Dark, low-contrast scenes look muddy: the texture inside the tiles is stronger than the picture.
- Not tested on real webcam footage or on real phones yet.
- The Python live window is slow (a few frames per second). The browser is the real-time version.
- The app's default 10% tint blends a little of the true colour into each tile. The experiment uses no tint.

## Credits

Inspired by the "UNK x YOU" photo booth (unkanivali.com) seen during Art Basel week in Miami, December 2026.
This is an independent rebuild. It uses no code, images or branding from that work.

Code: MIT licence. Tile images: CC0, Art Institute of Chicago.
