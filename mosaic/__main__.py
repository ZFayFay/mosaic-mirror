"""Command line.

  python -m mosaic photo.jpg                     -> photo_mosaic.png
  python -m mosaic photo.jpg --tiles my_photos/  -> use your own pictures as tiles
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
    ap.add_argument("--webcam", action="store_true", help="live mode")
    a = ap.parse_args()
    lib = core.TileLibrary.from_folder(a.tiles) if a.tiles else core.TileLibrary.load()
    lut = core.build_lut(lib)
    if a.webcam:
        return webcam(lib, lut, a.detail)
    if not a.image:
        ap.error("give a picture, or use --webcam")
    out = Path(a.out) if a.out else Path(a.image).with_name(Path(a.image).stem + "_mosaic.png")
    core.mosaic(Image.open(a.image), lib, threshold=a.detail, cell_px=a.cell, lut=lut).save(out)
    print(f"saved {out} ({len(lib)} tiles in the library)")


def webcam(lib, lut, detail: float) -> None:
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
        grid = core.to_grid(Image.fromarray(rgb))
        slots, tiles, prev = core.live_step(grid, lib, lut, prev, detail)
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
