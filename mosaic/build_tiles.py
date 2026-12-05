"""Build the default tile set from the Art Institute of Chicago open-access collection.

Every image used here is flagged `is_public_domain` by the museum and released under CC0.
https://www.artic.edu/open-access/open-access-images

Run:  python -m mosaic.build_tiles

Writes
  docs/tiles/atlas.jpg     all tiles in one image (64 columns x 32 rows, 64 px each)
  docs/tiles/tiles.json    one credit line and one mean colour per tile
  data/targets/*.jpg       100 held-out artworks used only as experiment targets
  data/targets/targets.json
"""
from __future__ import annotations

import io
import json
import random
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .core import rgb_to_lab

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
RAW = ROOT / "data" / "raw"
SEED = 7
N_TILES = 2048          # 64 x 32 atlas
N_TARGETS = 100
N_DOWNLOAD = 3600       # candidates downloaded before the final colour-balanced pick
TILE = 64
COLS, ROWS = 64, 32

API = "https://api.artic.edu/api/v1/artworks/search"
IIIF = "https://www.artic.edu/iiif/2"
HEADERS = {"User-Agent": "mosaic-mirror/0.1 (open-source photomosaic)"}
FIELDS = ["id", "title", "artist_title", "date_display", "image_id", "color", "artwork_type_title"]

# (artwork type, results kept per 30-degree hue slice, minimum saturation of the dominant colour)
SLICES = [("Painting", 1000, 0), ("Print", 300, 25), ("Textile", 150, 25), ("Drawing and Watercolor", 150, 25)]


def _get(url: str, tries: int = 4) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))
    raise RuntimeError("unreachable")


def fetch_candidates() -> list[dict]:
    """Ask the museum API for public-domain artworks, sliced by type and hue.

    The API returns at most 1,000 results per query, so each query is one type and one hue slice.
    """
    out = CACHE / "candidates.json"
    if out.exists():
        return json.loads(out.read_text())
    seen: dict[int, dict] = {}
    for kind, keep, min_sat in SLICES:
        for h0 in range(0, 360, 30):
            got, page = 0, 1
            while got < keep:
                limit = min(100, keep - got)
                params = {
                    "query": {"bool": {"filter": [
                        {"term": {"is_public_domain": True}},
                        {"term": {"artwork_type_title.keyword": kind}},
                        {"exists": {"field": "image_id"}},
                        {"range": {"color.h": {"gte": h0, "lt": h0 + 30}}},
                        {"range": {"color.s": {"gte": min_sat}}},
                    ]}},
                    "fields": FIELDS, "limit": limit, "page": page,
                }
                data = json.loads(_get(API + "?params=" + urllib.parse.quote(json.dumps(params))))["data"]
                for d in data:
                    if d.get("image_id") and d.get("color"):
                        seen[d["id"]] = d
                got += len(data)
                page += 1
                if len(data) < limit:
                    break
                time.sleep(0.15)
            print(f"  {kind:24s} hue {h0:3d}-{h0 + 30:3d}: {got}")
    cands = list(seen.values())
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cands))
    return cands


def _round_robin(items: list, key, n: int, rng: random.Random) -> list:
    """Take items one bin at a time so that rare colours are kept and common ones are thinned."""
    bins: dict = {}
    for it in items:
        bins.setdefault(key(it), []).append(it)
    for b in bins.values():
        rng.shuffle(b)
    order = sorted(bins)
    rng.shuffle(order)
    picked = []
    while len(picked) < n and any(bins[k] for k in order):
        for k in order:
            if bins[k] and len(picked) < n:
                picked.append(bins[k].pop())
    return picked


def _download(item: dict, width: int, folder: Path) -> Path | None:
    path = folder / f"{item['id']}.jpg"
    if path.exists() and path.stat().st_size > 500:
        return path
    try:
        raw = _get(f"{IIIF}/{item['image_id']}/full/{width},/0/default.jpg")
        Image.open(io.BytesIO(raw)).verify()
        path.write_bytes(raw)
        return path
    except Exception:
        return None


def _download_all(items: list[dict], width: int, folder: Path) -> dict[int, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        paths = list(ex.map(lambda it: _download(it, width, folder), items))
    return {it["id"]: p for it, p in zip(items, paths) if p}


def center_crop(img: Image.Image, ratio: float) -> Image.Image:
    """Largest centred crop with width / height = ratio."""
    w, h = img.size
    if w / h > ratio:
        nw = round(h * ratio)
        x = (w - nw) // 2
        return img.crop((x, 0, x + nw, h))
    nh = round(w / ratio)
    y = (h - nh) // 2
    return img.crop((0, y, w, y + nh))


def credit(item: dict) -> dict:
    return {"id": item["id"], "t": (item.get("title") or "Untitled")[:120],
            "a": item.get("artist_title") or "Artist unknown", "d": item.get("date_display") or ""}


def main() -> None:
    rng = random.Random(SEED)
    print("1/4 asking the museum API for candidates")
    cands = sorted(fetch_candidates(), key=lambda d: d["id"])
    print(f"    {len(cands)} candidates")

    # Hold out the experiment targets first: paintings only, never used as tiles.
    paintings = [c for c in cands if c["artwork_type_title"] == "Painting"]
    targets = rng.sample(paintings, N_TARGETS + 30)          # a few spares in case a download fails
    target_ids = {t["id"] for t in targets}
    pool = [c for c in cands if c["id"] not in target_ids]

    # First pass: balance on the museum's own dominant colour, so we do not download 9,000 images.
    key_api = lambda c: (c["color"]["h"] // 30, c["color"]["l"] // 20, c["color"]["s"] // 34)
    chosen = _round_robin(pool, key_api, N_DOWNLOAD, rng)

    print(f"2/4 downloading {len(chosen)} thumbnails and {len(targets)} targets")
    thumbs = _download_all(chosen, 200, RAW / "thumbs")
    tpaths = _download_all(targets, 843, RAW / "targets")
    print(f"    {len(thumbs)} thumbnails, {len(tpaths)} targets")

    print("3/4 cropping tiles and measuring colours")
    tiles = []
    for c in chosen:
        if c["id"] not in thumbs:
            continue
        try:
            im = center_crop(Image.open(thumbs[c["id"]]).convert("RGB"), 1.0).resize((TILE, TILE), Image.LANCZOS)
        except Exception:
            continue
        arr = np.asarray(im)
        tiles.append((c, arr, arr.reshape(-1, 3).mean(0)))
    # Second pass: balance on the measured mean colour in CIELAB (bins of 6 units).
    labs = rgb_to_lab(np.array([t[2] for t in tiles]))
    for t, lab in zip(tiles, labs):
        t[0]["_bin"] = tuple(int(v) for v in np.floor(lab / 6))
        t[0]["_L"] = float(lab[0])
    by_id = {t[0]["id"]: t for t in tiles}
    final = _round_robin([t[0] for t in tiles], lambda c: c["_bin"], N_TILES, rng)
    if len(final) < N_TILES:
        raise SystemExit(f"only {len(final)} usable tiles, need {N_TILES}")
    final.sort(key=lambda c: (c["_L"], c["id"]))                 # dark to light, just so the atlas looks tidy

    print("4/4 writing atlas, credits and targets")
    atlas = np.zeros((ROWS * TILE, COLS * TILE, 3), np.uint8)
    meta = []
    for i, c in enumerate(final):
        _, arr, _ = by_id[c["id"]]
        r, col = divmod(i, COLS)
        atlas[r * TILE:(r + 1) * TILE, col * TILE:(col + 1) * TILE] = arr
        meta.append(credit(c))
    out = ROOT / "docs" / "tiles"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(atlas).save(out / "atlas.jpg", quality=82, subsampling=0)
    # Mean colours are measured on the saved JPEG so Python and the browser see the same pixels.
    saved = np.asarray(Image.open(out / "atlas.jpg").convert("RGB"))
    means = saved.reshape(ROWS, TILE, COLS, TILE, 3).mean((1, 3)).reshape(-1, 3)
    quarters = saved.reshape(ROWS, TILE, COLS, TILE, 3).swapaxes(1, 2).reshape(-1, 2, TILE // 2, 2, TILE // 2, 3).mean((2, 4))
    for m, rgb, q in zip(meta, means, quarters.reshape(-1, 12)):
        m["rgb"] = [round(float(v), 2) for v in rgb]
        m["q"] = [round(float(v), 2) for v in q]          # quarter colours for pattern matching (TL, TR, BL, BR)
    (out / "tiles.json").write_text(json.dumps({
        "tile": TILE, "cols": COLS, "rows": ROWS,
        "source": "Art Institute of Chicago, open access (CC0)",
        "source_url": "https://www.artic.edu/open-access/open-access-images",
        "artwork_url": "https://www.artic.edu/artworks/",
        "tiles": meta}, separators=(",", ":")))

    tdir = ROOT / "data" / "targets"
    tdir.mkdir(parents=True, exist_ok=True)
    tmeta = []
    for t in targets:
        if t["id"] not in tpaths or len(tmeta) == N_TARGETS:
            continue
        im = center_crop(Image.open(tpaths[t["id"]]).convert("RGB"), 16 / 9).resize((512, 288), Image.LANCZOS)
        im.save(tdir / f"{t['id']}.jpg", quality=90)
        tmeta.append(credit(t))
    (tdir / "targets.json").write_text(json.dumps(tmeta, indent=1))
    assert not ({m["id"] for m in meta} & {m["id"] for m in tmeta}), "a target leaked into the tiles"
    print(f"done: {len(meta)} tiles, {len(tmeta)} targets, atlas {atlas.shape[1]}x{atlas.shape[0]}")


if __name__ == "__main__":
    main()
