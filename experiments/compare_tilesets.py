"""How much of the colour space each tile set covers. Descriptive, added after the fact (not pre-registered).

Targets are not used here on purpose: the 100 held-out targets are museum paintings, which would favour the museum set.
Run:  python -m experiments.compare_tilesets      Writes results/tilesets.json
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import data

from mosaic.core import TileLibrary, rgb_to_lab

ROOT = Path(__file__).resolve().parent.parent


def coverage(points_lab: np.ndarray, tiles_lab: np.ndarray, radius: float) -> float:
    """Share of colours that have a tile mean within `radius` CIELAB units."""
    hit = np.zeros(len(points_lab), bool)
    for i in range(0, len(points_lab), 4096):
        d = np.sqrt(((points_lab[i:i + 4096, None] - tiles_lab[None]) ** 2).sum(-1)).min(1)
        hit[i:i + 4096] = d <= radius
    return float(hit.mean())


def main():
    rng = np.random.default_rng(7)
    grid = rgb_to_lab(rng.uniform(0, 255, (20000, 3)))                       # every displayable colour, evenly
    photos = np.concatenate([np.asarray(Image.fromarray(getattr(data, n)()).convert("RGB").resize((128, 128))).reshape(-1, 3)
                             for n in ("astronaut", "chelsea", "coffee", "rocket")]).astype(float)
    photo_lab = rgb_to_lab(photos)
    out = {}
    for name, folder in (("museum art", ROOT / "docs" / "tiles"), ("NASA", ROOT / "docs" / "tiles" / "nasa")):
        lib = TileLibrary.load(folder)
        lab = lib.lab
        chroma = np.hypot(lab[:, 1], lab[:, 2])
        out[name] = {
            "tiles": len(lib),
            "median_chroma": float(np.median(chroma)), "chroma_p90": float(np.percentile(chroma, 90)),
            "tiles_with_chroma_over_40": int((chroma > 40).sum()),
            "all_colours_within_10": coverage(grid, lab, 10), "all_colours_within_20": coverage(grid, lab, 20),
            "photo_pixels_within_10": coverage(photo_lab, lab, 10),
        }
    out["note"] = "Chroma = colourfulness in CIELAB. Coverage = share of colours with a tile mean colour within 10 or 20 CIELAB units."
    (ROOT / "results" / "tilesets.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
