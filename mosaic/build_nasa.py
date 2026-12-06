"""Build the NASA tile set from the NASA Image and Video Library (images.nasa.gov).

NASA images are generally not under copyright in the United States (they may be used without permission;
the credit line is shown for each tile). This set is not endorsed by NASA.
https://www.nasa.gov/nasa-brand-center/images-and-media/

To stay within NASA's media guidelines and keep the set about space, not people, it:
- searches only space and Earth-science topics (no astronaut or crew searches),
- drops any image whose title, keywords or description mention people, portraits, logos, insignia or patches,
- then looks at each image: CLIP (the model the word search uses) drops photos of people, charts, diagrams, maps
  with colour scales, text slides and logos, and the YuNet face detector (OpenCV) drops any image with a face left.

Run:  python -m mosaic.build_nasa
Writes docs/tiles/nasa/{atlas.jpg, tiles.json, atlas_hd.jpg, hd.json, clip.bin} and data/raw/nasa/filter_report.json.
Needs: cd tools && npm install (CLIP).
"""
from __future__ import annotations

import io
import json
import random
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import subprocess

import cv2
import numpy as np
from PIL import Image

from .build_tiles import _get, _round_robin, center_crop
from .core import rgb_to_lab
from .words import text_vectors

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "nasa"
OUT = ROOT / "docs" / "tiles" / "nasa"
SEED = 7
N_TILES, TILE, COLS, ROWS = 2048, 64, 64, 32
N_HD, HD, HD_COLS = 256, 256, 16
N_POOL = 5200                   # colour-balanced candidates looked at by the visual filter

# CLIP zero-shot: an image is kept only when its best "keep" label beats its best "drop" label by MARGIN.
MARGIN = 0.02
MARGIN_WHITE = 0.05             # stricter for near-white images, where drawings and text slides hide
DROP_LABELS = ["a photo of people", "a photo of a person", "a portrait of a person", "a group of people in a room",
               "a person wearing a spacesuit", "a scientist working in a lab", "a crowd of people",
               "a chart", "a graph with axes", "a diagram with labels", "a map with a color scale", "a slide with text",
               "a logo", "a poster with text", "a screenshot", "a table of numbers",
               "a weather map with a color scale", "a scientific data visualization", "a technical drawing on a white background",
               "an illustration on a white background", "a NASA logo", "a person in a clean room", "people wearing white suits", "text"]
KEEP_LABELS = ["a photo of a nebula", "a photo of a galaxy", "a photo of stars", "a photo of a planet",
               "a photo of the moon", "a photo of the sun", "a photo of Earth from space", "a satellite photo of land",
               "a photo of clouds from orbit", "a photo of a rocket launch", "a photo of a spacecraft",
               "a photo of a rocky landscape", "an artist's illustration of a planet", "a photo of an aurora",
               "a photo of the ocean from space", "a photo of a desert from above"]
API = "https://images-api.nasa.gov/search"

QUERIES = [
    "nebula", "galaxy", "star cluster", "supernova", "spiral galaxy", "planetary nebula", "Hubble", "James Webb",
    "Spitzer", "Chandra", "Jupiter", "Saturn", "Mars surface", "Mars rover", "Venus", "Mercury planet", "Neptune",
    "Uranus", "Pluto", "moon surface", "lunar", "Sun", "solar flare", "aurora", "comet", "asteroid",
    "Earth from space", "Earth observatory", "hurricane", "volcano", "desert", "glacier", "coral reef",
    "phytoplankton bloom", "city lights", "rocket launch", "Space Shuttle launch", "International Space Station",
    "satellite", "artist concept", "exoplanet", "Cassini", "Juno", "Voyager", "Apollo landscape",
    "sunset from orbit", "river delta", "wildfire smoke", "sand dunes Mars", "ice", "clouds", "thunderstorm",
    "galaxy cluster", "black hole", "star forming region",
]
PAGES = 4                       # up to 400 results per query
EXCLUDE = re.compile(
    r"\b(astronauts?|crew|crews|cosmonauts?|portraits?|people|person|persons|team|teams|ceremony|ceremonies|"
    r"press|conference|briefing|administrator|visits?|visitors?|employees?|students?|interns?|awards?|"
    r"logos?|insignia|patch|patches|emblem|meatball|worm|signs?|signing|speaks?|speech|speaker|panel|"
    r"interview|family|families|children|kids|selfie|headshot|official photo|suit|spacesuit|egress|training|"
    r"mr\.|mrs\.|ms\.|dr\.)\b", re.I)


def search() -> list[dict]:
    cache = RAW / "search.json"
    if cache.exists():
        return json.loads(cache.read_text())
    items: dict[str, dict] = {}
    for q in QUERIES:
        for page in range(1, PAGES + 1):
            url = f"{API}?{urllib.parse.urlencode({'q': q, 'media_type': 'image', 'page': page, 'page_size': 100})}"
            try:
                data = json.loads(_get(url))["collection"]
            except Exception:
                break
            for it in data.get("items", []):
                d = (it.get("data") or [{}])[0]
                thumb = next((l["href"] for l in it.get("links", []) if l.get("href", "").endswith("~thumb.jpg")), None)
                text = " ".join([d.get("title", ""), " ".join(d.get("keywords") or []), d.get("description", "")[:600]])
                if not thumb or not d.get("nasa_id") or EXCLUDE.search(text):
                    continue
                items[d["nasa_id"]] = {"id": d["nasa_id"], "t": d.get("title", "")[:120],
                                       "a": d.get("secondary_creator") or d.get("photographer") or f"NASA {d.get('center', '')}".strip(),
                                       "d": (d.get("date_created") or "")[:4], "thumb": thumb}
            if len(data.get("items", [])) < 100:
                break
            time.sleep(0.1)
        print(f"  {q:24s} -> {len(items)} kept so far")
    RAW.mkdir(parents=True, exist_ok=True)
    out = sorted(items.values(), key=lambda x: x["id"])
    cache.write_text(json.dumps(out))
    return out


def download(item: dict) -> Path | None:
    path = RAW / "thumbs" / f"{item['id']}.jpg"
    if path.exists() and path.stat().st_size > 500:
        return path
    try:
        raw = _get(item["thumb"].replace(" ", "%20"), tries=2)
        Image.open(io.BytesIO(raw)).verify()
        path.write_bytes(raw)
        return path
    except Exception:
        return None


YUNET = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def face_detector():
    """YuNet face detector (OpenCV model zoo, MIT licence), downloaded once into data/cache."""
    path = ROOT / "data" / "cache" / "face_detection_yunet_2023mar.onnx"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(YUNET))
    return cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold=0.75)


def visual_filter(pool: list[str], by_id: dict, light: dict):
    """CLIP labels and a face detector. Returns {id: unit CLIP vector} for the images kept, and a report."""
    listing, out = RAW / "pool.txt", RAW / "pool_clip.bin"
    text = "\n".join(str(by_id[i][1]) for i in pool)
    if not (out.exists() and listing.exists() and listing.read_text() == text and out.stat().st_size == len(pool) * 512 * 4):
        listing.write_text(text)
        subprocess.run(["node", str(ROOT / "tools" / "clip.mjs"), "files", str(listing), str(out)], cwd=ROOT / "tools", check=True)
    v = np.fromfile(out, dtype=np.float32).reshape(len(pool), 512).astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    drop_t, keep_t = text_vectors(DROP_LABELS), text_vectors(KEEP_LABELS)
    drop_s, keep_s = (v @ drop_t.T).max(1), (v @ keep_t.T).max(1)
    faces = face_detector()
    kept, n_clip, n_face = {}, 0, 0
    for k, i in enumerate(pool):
        if keep_s[k] - drop_s[k] <= (MARGIN_WHITE if light[i] > 85 else MARGIN):
            n_clip += 1
            continue
        img = cv2.cvtColor(np.asarray(Image.open(by_id[i][1]).convert("RGB")), cv2.COLOR_RGB2BGR)
        faces.setInputSize((img.shape[1], img.shape[0]))
        _, found = faces.detect(img)
        if found is not None and len(found):
            n_face += 1
            continue
        kept[i] = v[k]
    report = {"pool": len(pool), "margin": MARGIN, "margin_white": MARGIN_WHITE, "dropped_by_clip": n_clip, "dropped_by_face_detector": n_face, "kept": len(kept),
              "drop_labels": DROP_LABELS, "keep_labels": KEEP_LABELS}
    print(f"    visual filter: {report}")
    return kept, report


def main() -> None:
    rng = random.Random(SEED)
    print("1/4 searching the NASA library")
    items = search()
    print(f"    {len(items)} images after the people/logo filter")
    (RAW / "thumbs").mkdir(parents=True, exist_ok=True)
    print("2/4 downloading")
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(download, items))
    got = [(it, p) for it, p in zip(items, paths) if p]
    print(f"    {len(got)} downloaded")

    print("3/4 measuring colours, then filtering out people, charts and logos by looking at the images")
    tiles = []
    for it, p in got:
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        if min(im.size) < 120:
            continue
        sq = center_crop(im, 1.0)
        small = np.asarray(sq.resize((TILE, TILE), Image.LANCZOS))
        if small.std() < 6:                                   # nearly blank frames
            continue
        tiles.append((it, p, small))                         # keep the path, not the big image (memory)
    labs = rgb_to_lab(np.array([t[2].reshape(-1, 3).mean(0) for t in tiles]))
    key = {t[0]["id"]: tuple(int(v) for v in np.floor(lab / 6)) for t, lab in zip(tiles, labs)}
    light = {t[0]["id"]: float(lab[0]) for t, lab in zip(tiles, labs)}
    by_id = {t[0]["id"]: t for t in tiles}
    pool = _round_robin([t[0]["id"] for t in tiles], lambda i: key[i], N_POOL, rng)
    vec, report = visual_filter(pool, by_id, light)
    kept = [i for i in pool if i in vec]
    pick = _round_robin(kept, lambda i: key[i], N_TILES, random.Random(SEED))
    if len(pick) < N_TILES:
        raise SystemExit(f"only {len(pick)} usable images, need {N_TILES}")
    report["picked"] = len(pick)
    (ROOT / "results" / "nasa_filter_report.json").write_text(json.dumps(report, indent=1))
    pick.sort(key=lambda i: (light[i], i))

    print("4/4 writing atlases")
    OUT.mkdir(parents=True, exist_ok=True)
    atlas = np.zeros((ROWS * TILE, COLS * TILE, 3), np.uint8)
    for k, i in enumerate(pick):
        r, c = divmod(k, COLS)
        atlas[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = by_id[i][2]
    Image.fromarray(atlas).save(OUT / "atlas.jpg", quality=82, subsampling=0)
    saved = np.asarray(Image.open(OUT / "atlas.jpg").convert("RGB")).astype(np.float64)
    px = saved.reshape(ROWS, TILE, COLS, TILE, 3).swapaxes(1, 2).reshape(-1, TILE, TILE, 3)
    means, quarters = px.mean((1, 2)), px.reshape(-1, 2, TILE // 2, 2, TILE // 2, 3).mean((2, 4)).reshape(-1, 12)
    meta = []
    for k, i in enumerate(pick):
        it = by_id[i][0]
        meta.append({"id": it["id"], "t": it["t"] or "Untitled", "a": it["a"], "d": it["d"],
                     "rgb": [round(float(v), 2) for v in means[k]], "q": [round(float(v), 2) for v in quarters[k]]})
    (OUT / "tiles.json").write_text(json.dumps({
        "tile": TILE, "cols": COLS, "rows": ROWS, "name": "NASA",
        "source": "NASA Image and Video Library (not endorsed by NASA)",
        "source_url": "https://images.nasa.gov/", "artwork_url": "https://images.nasa.gov/details/",
        "link_text": "See it in the NASA library", "prompt": "a photo of ", "tiles": meta}, separators=(",", ":")))

    # HD copies for the big tiles: colour-diverse 256 of the 2,048
    bins = {k: tuple(int(v) for v in np.floor(rgb_to_lab(means[k]) / 12)) for k in range(len(pick))}
    hd_pick = _round_robin(list(range(len(pick))), lambda k: bins[k], N_HD, rng)
    hd_pick.sort(key=lambda k: (light[pick[k]], k))
    hd = Image.new("RGB", (HD_COLS * HD, HD_COLS * HD))
    for j, k in enumerate(hd_pick):
        big = center_crop(Image.open(by_id[pick[k]][1]).convert("RGB"), 1.0).resize((HD, HD), Image.LANCZOS)
        hd.paste(big, ((j % HD_COLS) * HD, (j // HD_COLS) * HD))
    hd.save(OUT / "atlas_hd.jpg", quality=80, subsampling=0, optimize=True, progressive=True)
    (OUT / "hd.json").write_text(json.dumps({"tile": HD, "cols": HD_COLS, "ids": hd_pick}))
    # CLIP vectors for the word search, same int8 format as the museum set
    clip = np.zeros((len(pick), 512), np.int8)
    for k, i in enumerate(pick):
        v = vec[i]
        clip[k] = np.round(v / (np.abs(v).max() or 1) * 127).astype(np.int8)
    clip.tofile(OUT / "clip.bin")
    print(f"done: {len(meta)} tiles, {len(hd_pick)} HD tiles in {OUT}")


if __name__ == "__main__":
    main()
