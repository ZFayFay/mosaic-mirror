"""Open the app in headless Chrome with a fake camera and check that every feature really runs.

Run:  python tests/browser_check.py        (needs: pip install playwright, and Chrome)
Writes results/browser_check.json and screenshots in results/screens/.
The camera is Chrome's built-in fake device, not a real webcam, and the GPU is a software one.
Speed here is a description, not a benchmark. The word tests download the CLIP model (internet needed).
"""
import functools
import http.server
import json
import threading
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "screens"
OUT.mkdir(parents=True, exist_ok=True)
PRINT_MAX_LEVEL = """(() => { const e = __mosaic.engine, f = __mosaic.frame; let m = 0;
  for (let c = 0; c < e.count; c++) { const x = e.slots[3*c], y = e.slots[3*c+1], l = e.slots[3*c+2], s = 1 << l;
    if (x < f.x + f.w && x + s > f.x && y < f.y + f.h && y + s > f.y) m = Math.max(m, l); } return m; })()"""
LEVELS = "(() => { const e = __mosaic.engine, lv = [0, 0, 0, 0, 0]; for (let c = 0; c < e.count; c++) lv[e.slots[3 * c + 2]]++; return lv; })()"


def serve():
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT / "docs")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    srv = serve()
    url = f"http://127.0.0.1:{srv.server_address[1]}/index.html"
    report = {"errors": []}
    targets = sorted((ROOT / "data" / "targets").glob("*.jpg"))
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        ctx = browser.new_context(viewport={"width": 1512, "height": 900}, accept_downloads=True)
        page = ctx.new_page()
        page.on("console", lambda m: report["errors"].append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: report["errors"].append(str(e)))

        page.goto(url)
        page.wait_for_function("window.__mosaic && window.__mosaic.museum")
        page.screenshot(path=str(OUT / "1_start.png"))
        report["tiles_loaded"] = page.evaluate("window.__mosaic.museum.n")

        # camera path (fake device)
        page.click("#camBtn")
        page.wait_for_function("window.__mosaic.mode === 'live' && window.__mosaic.stats.frames > 40", timeout=90000)
        page.wait_for_function("window.__mosaic.museum.hd", timeout=60000)
        report["camera"] = page.evaluate("({kind: __mosaic.kind, grid: [__mosaic.gw, __mosaic.gh], ...__mosaic.stats})")
        report["camera"]["levels"] = page.evaluate(LEVELS)
        page.screenshot(path=str(OUT / "2_camera.png"))

        # demo: live wall, snap, zoom, tile credit, each artwork once, print, solo
        page.goto(url + "?demo&debug")
        page.wait_for_function("window.__mosaic.mode === 'live' && window.__mosaic.museum.hd && window.__mosaic.stats.frames > 60", timeout=90000)
        report["demo"] = page.evaluate("({kind: __mosaic.kind, grid: [__mosaic.gw, __mosaic.gh], ...__mosaic.stats})")
        report["demo"]["levels"] = page.evaluate(LEVELS)
        report["print_max_tile_level"] = page.evaluate(PRINT_MAX_LEVEL)
        report["canvas_covers_window"] = page.evaluate("(() => { const r = document.getElementById('view').getBoundingClientRect(); return r.width >= innerWidth - 1 && r.height >= innerHeight - 1; })()")
        page.screenshot(path=str(OUT / "3_demo_live.png"))
        page.click("#snap")
        page.wait_for_function("window.__mosaic.mode === 'frozen'")
        page.wait_for_timeout(600)
        page.screenshot(path=str(OUT / "4_frozen.png"))
        box = page.locator("#view").bounding_box()
        cx, cy = 1512 / 2, 900 / 2
        page.mouse.move(cx, cy)
        page.mouse.wheel(0, -900)
        page.mouse.click(cx, cy)
        page.wait_for_selector("#credit:not([hidden])")
        report["credit"] = page.inner_text("#credit")
        report["zoom_view_w"] = page.evaluate("__mosaic.view.w")
        page.screenshot(path=str(OUT / "5_zoom_credit.png"))
        page.click("#unique")
        page.wait_for_function("document.querySelector('#frame span').textContent.startsWith('EACH')", timeout=180000)
        report["unique"] = page.evaluate("""(() => { const e = __mosaic.engine, f = __mosaic.frame, seen = new Map();
            for (let c = 0; c < e.count; c++) { const x = e.slots[3*c], y = e.slots[3*c+1], s = 1 << e.slots[3*c+2];
              if (x < f.x + f.w && x + s > f.x && y < f.y + f.h && y + s > f.y) seen.set(e.tiles[c], (seen.get(e.tiles[c]) || 0) + 1); }
            return { print_slots: __mosaic.uniqueInfo.slots, max_use: Math.max(...seen.values()), allowed: __mosaic.uniqueInfo.uses,
                     ms: Math.round(__mosaic.uniqueInfo.ms), badge: document.querySelector('#frame span').textContent }; })()""")
        page.screenshot(path=str(OUT / "6_unique.png"))
        snap_tiles = page.evaluate("[...__mosaic.snapped.tiles].join(',')")
        page.click("#unique")
        report["unique_off_restores_snap"] = page.evaluate("[...__mosaic.engine.tiles.slice(0, __mosaic.engine.count)].join(',')") == snap_tiles
        with page.expect_download() as dl:
            page.click("#save")
        path = OUT / "7_print.png"
        dl.value.save_as(str(path))
        report["print_size"] = list(Image.open(path).size)
        page.click("#back")
        page.click("#solo")
        page.wait_for_timeout(400)
        report["solo_frame"] = page.evaluate("({...__mosaic.frame, ratio: __mosaic.frame.w / __mosaic.frame.h})")
        page.screenshot(path=str(OUT / "8_solo.png"))
        page.click("#group")

        # photo as the subject
        page.goto(url)
        page.wait_for_function("window.__mosaic && window.__mosaic.museum")
        page.set_input_files("#photoIn", str(targets[0]))
        page.wait_for_function("window.__mosaic.kind === 'photo' && window.__mosaic.stats.tiles > 0")
        report["photo"] = page.evaluate("({kind: __mosaic.kind, tiles: __mosaic.stats.tiles})")
        page.screenshot(path=str(OUT / "9_photo.png"))

        # studio: own pictures as tiles, words with them, then museum words
        page.click("#studioBtn")
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT / "10_studio.png"))
        page.click("#studioClose")
        report["bar_visible"] = page.evaluate("!document.getElementById('bar').hidden && document.getElementById('folderIn').closest('label').getBoundingClientRect().width > 0")
        page.set_input_files("#folderIn", str(ROOT / "data" / "targets"))      # a whole folder (it also holds a .json file, which is skipped)
        page.wait_for_function("window.__mosaic.lib.kind === 'custom'", timeout=120000)
        report["folder_tiles"] = page.evaluate("({n: __mosaic.lib.n, skipped: __mosaic.lib.skipped, hd: __mosaic.lib.hd.ids.length})")
        page.click("#studioBtn")
        page.set_input_files("#tilesIn", [str(m) for m in targets[:60]])
        page.wait_for_function("window.__mosaic.lib.kind === 'custom' && window.__mosaic.lib.n === 60", timeout=60000)
        report["custom_tiles"] = page.evaluate("({n: __mosaic.lib.n, hd: __mosaic.lib.hd.ids.length})")
        page.fill("#words", "a portrait")
        page.click("#wordsGo")
        page.wait_for_function("window.__mosaic.subset && window.__mosaic.lib.kind === 'custom'", timeout=400000)
        report["words_custom"] = page.evaluate("({kept: __mosaic.subset.length, of: __mosaic.lib.n})")
        page.click("#studioClose")
        page.select_option("#tileset", "art")
        page.wait_for_function("window.__mosaic.lib.set === 'art'")
        page.fill("#words", "the sea")
        page.click("#wordsGo")
        page.wait_for_function("window.__mosaic.subset && window.__mosaic.subset.length === 512", timeout=240000)
        page.wait_for_timeout(800)
        report["words_museum"] = page.evaluate("""(() => { const ids = new Set(__mosaic.subset);
            return { kept: ids.size, all_used_tiles_in_subset: [...__mosaic.engine.tiles.slice(0, __mosaic.engine.count)].every((t) => ids.has(t)) }; })()""")
        page.screenshot(path=str(OUT / "11_words_sea.png"))
        page.click("#wordsClear")
        page.wait_for_function("window.__mosaic.subset === null")
        # NASA tile set, with words and a tile credit
        page.select_option("#tileset", "nasa")
        page.wait_for_function("window.__mosaic.lib.set === 'nasa' && window.__mosaic.lib.hd", timeout=60000)
        page.wait_for_timeout(800)
        report["nasa"] = page.evaluate("({n: __mosaic.lib.n, hd: __mosaic.lib.hd.ids.length, hint: document.getElementById('hint').textContent})")
        page.screenshot(path=str(OUT / "11b_nasa.png"))
        page.fill("#words", "a planet")
        page.click("#wordsGo")
        page.wait_for_function("window.__mosaic.subset && window.__mosaic.lib.set === 'nasa'", timeout=120000)
        report["nasa_words"] = page.evaluate("[...__mosaic.subset].slice(0, 400).filter((_, i) => i % 40 === 0).map((i) => __mosaic.lib.meta[i].t.slice(0, 40))")
        page.click("#wordsClear")
        page.wait_for_function("window.__mosaic.subset === null")
        page.select_option("#tileset", "mine")
        page.wait_for_function("window.__mosaic.lib.kind === 'custom'")
        report["back_to_my_photos"] = page.evaluate("document.getElementById('tileset').value")
        page.click("#studioBtn")
        page.click("#home")
        page.wait_for_selector("#start:not([hidden])")
        page.click("#demoBtn")
        page.wait_for_function("window.__mosaic.kind === 'demo' && window.__mosaic.stats.tiles > 0")
        report["source_switch_ok"] = True

        # phone-sized screen
        phone = browser.new_context(viewport={"width": 390, "height": 780}, device_scale_factor=2)
        pp = phone.new_page()
        pp.goto(url + "?demo")
        pp.wait_for_function("window.__mosaic.mode === 'live' && window.__mosaic.stats.frames > 30", timeout=90000)
        pp.screenshot(path=str(OUT / "12_phone.png"))
        report["phone"] = pp.evaluate("({grid: [__mosaic.gw, __mosaic.gh], overflow_px: document.documentElement.scrollWidth - innerWidth})")
        report["phone"]["print_max_tile_level"] = pp.evaluate(PRINT_MAX_LEVEL)
        pp.click("#snap")
        pp.wait_for_timeout(700)
        report["phone"]["frozen_frame_fits"] = pp.evaluate("(() => { const r = document.getElementById('frame').getBoundingClientRect(); return r.left >= -1 && r.right <= innerWidth + 1 && r.top >= -1 && r.bottom <= innerHeight + 1; })()")
        pp.screenshot(path=str(OUT / "13_phone_frozen.png"))
        browser.close()
    report["note"] = "headless Chrome, fake camera, software GPU; real devices will differ"
    (ROOT / "results" / "browser_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    assert not report["errors"], report["errors"]


if __name__ == "__main__":
    main()
