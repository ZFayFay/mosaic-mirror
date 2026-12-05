"""Command line.

  python -m mosaic photo.jpg                     -> photo_mosaic.png
  python -m mosaic photo.jpg --tiles my_photos/  -> use your own pictures as tiles
  python -m mosaic photo.jpg --unique            -> each tile used once (best possible placement)
  python -m mosaic photo.jpg --words "the sea"   -> only tiles that look like the words (needs: cd tools && npm install)
  python -m mosaic --webcam                      -> live window (needs: pip install opencv-python)
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from . import core


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m mosaic", description="Turn a picture or a webcam feed into a photomosaic.")
    ap.add_argument("image", nargs="?", help="picture to rebuild")
    ap.add_argument("-o", "--out", help="output file (default: <name>_mosaic.png)")
    ap.add_argument("--tiles", help="folder of your own pictures to use as tiles (default: the museum tiles)")
    ap.add_argument("--detail", type=float, default=5.0, help="lower = more small tiles (default 5)")
    ap.add_argument("--cell", type=int, default=16, choices=[2, 4, 8, 16], help="pixels per fine cell (default 16 -> 2048 px wide)")
    ap.add_argument("--unique", action="store_true", help="use each tile once (or as few times as possible)")
    ap.add_argument("--words", help="keep only the tiles that best match these words (museum tiles only)")
    ap.add_argument("--keep", type=int, default=512, help="how many tiles --words keeps (default 512)")
    ap.add_argument("--no-pattern", action="store_true", help="match mean colour only (round-1 method)")
    ap.add_argument("--webcam", action="store_true", help="live mode")
    a = ap.parse_args()
    lib = core.TileLibrary.from_folder(a.tiles) if a.tiles else core.TileLibrary.load()
    if a.words:
        if a.tiles:
            ap.error("--words works with the museum tiles; the browser app also handles your own photos")
        from .words import top_tiles
        lib = lib.subset(top_tiles(a.words, a.keep))
        print(f"kept the {len(lib)} tiles closest to '{a.words}'")
    pattern = not a.no_pattern
    lut = core.build_lut(lib, k=core.TOP_K_PATTERN if pattern else core.TOP_K)
    if a.webcam:
        return webcam(lib, lut, a.detail, pattern)
    if not a.image:
        ap.error("give a picture, or use --webcam")
    out = Path(a.out) if a.out else Path(a.image).with_name(Path(a.image).stem + "_mosaic.png")
    core.mosaic(Image.open(a.image), lib, threshold=a.detail, cell_px=a.cell, lut=lut, pattern=pattern, unique=a.unique).save(out)
    print(f"saved {out} ({len(lib)} tiles in the library)")


def webcam(lib, lut, detail: float, pattern: bool = True) -> None:
    import cv2                                    # optional dependency
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("no camera found")
    prev, shot = {}, 0
    print("space = save a print, q = quit")
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)          # mirror, like a mirror
        grid2, grid = core.to_grids(Image.fromarray(rgb))
        slots, tiles, prev = core.live_step(grid, lib, lut, prev, detail, grid2=grid2 if pattern else None)
        cv2.imshow("Mosaic Mirror", cv2.cvtColor(core.render(slots, tiles, lib, grid.shape[:2], 8), cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(1) & 255
        if key == ord("q"):
            break
        if key == ord(" "):
            shot += 1
            Image.fromarray(core.render(slots, tiles, lib, grid.shape[:2], 16)).save(f"mosaic_print_{shot}.png")
            print(f"saved mosaic_print_{shot}.png")
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
