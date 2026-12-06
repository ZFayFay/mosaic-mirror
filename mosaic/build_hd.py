"""High-resolution tiles for the big tiles at the edges of the booth screen.

Big tiles are drawn up to ~400 screen pixels wide, so the 64 px atlas looks blurry there.
This picks 256 colour-diverse tiles from the 2,048 and saves them at 256 px in one 4096 x 4096 atlas.

Run:  python -m mosaic.build_hd        (after python -m mosaic.build_tiles)
Writes docs/tiles/atlas_hd.jpg and docs/tiles/hd.json (the atlas index of each HD tile, in HD order).
"""
from __future__ import annotations

import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .build_tiles import CACHE, IIIF, RAW, _get, _round_robin, center_crop
from .core import TileLibrary

ROOT = Path(__file__).resolve().parent.parent
N_HD, SIZE, COLS = 256, 256, 16
SEED = 7


def main() -> None:
    lib = TileLibrary.load()
    image_ids = {c["id"]: c["image_id"] for c in json.loads((CACHE / "candidates.json").read_text())}
    rng = random.Random(SEED)
    # colour-diverse pick: one tile per CIELAB bin (12 units) in turn
    bins = {i: tuple(int(v) for v in np.floor(lab / 12)) for i, lab in enumerate(lib.lab)}
    pick = _round_robin(list(range(len(lib))), lambda i: bins[i], N_HD + 40, rng)   # a few spares

    folder = RAW / "hd"
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(i: int):
        tid = lib.meta[i]["id"]
        path = folder / f"{tid}.jpg"
        if not path.exists():
            try:
                raw = _get(f"{IIIF}/{image_ids[tid]}/full/600,/0/default.jpg")
                Image.open(io.BytesIO(raw)).verify()
                path.write_bytes(raw)
            except Exception:
                return None
        return i, path

    with ThreadPoolExecutor(6) as ex:
        got = [r for r in ex.map(fetch, pick) if r][:N_HD]
    if len(got) < N_HD:
        raise SystemExit(f"only {len(got)} HD tiles downloaded")
    got.sort(key=lambda r: (lib.lab[r[0]][0], r[0]))             # dark to light

    atlas = Image.new("RGB", (COLS * SIZE, COLS * SIZE))
    for k, (i, path) in enumerate(got):
        im = center_crop(Image.open(path).convert("RGB"), 1.0).resize((SIZE, SIZE), Image.LANCZOS)
        atlas.paste(im, ((k % COLS) * SIZE, (k // COLS) * SIZE))
    out = ROOT / "docs" / "tiles"
    atlas.save(out / "atlas_hd.jpg", quality=80, subsampling=0, optimize=True, progressive=True)
    (out / "hd.json").write_text(json.dumps({"tile": SIZE, "cols": COLS, "ids": [i for i, _ in got]}))
    print(f"wrote atlas_hd.jpg ({(out / 'atlas_hd.jpg').stat().st_size / 1e6:.1f} MB) and hd.json ({len(got)} tiles)")


if __name__ == "__main__":
    main()
