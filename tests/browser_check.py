"""Open the app in headless Chrome with a fake camera and check that it really runs.

Run:  python tests/browser_check.py        (needs: pip install playwright, and Chrome)
Writes results/browser_check.json and screenshots in results/screens/.
The camera is Chrome's built-in fake device, not a real webcam. Speed here is a description, not a benchmark.
"""
import functools
import http.server
import json
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "screens"
OUT.mkdir(parents=True, exist_ok=True)


def serve():
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    handler = functools.partial(Quiet, directory=str(ROOT / "docs"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    srv = serve()
    url = f"http://127.0.0.1:{srv.server_address[1]}/index.html"
    report = {"errors": []}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        ctx = browser.new_context(viewport={"width": 1280, "height": 860}, accept_downloads=True)
        page = ctx.new_page()
        page.on("console", lambda m: report["errors"].append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: report["errors"].append(str(e)))

        page.goto(url)
        page.wait_for_function("window.__mosaic && window.__mosaic.museum")
        page.screenshot(path=str(OUT / "1_start.png"))
        report["tiles_loaded"] = page.evaluate("window.__mosaic.museum.n")

        # camera path (fake device)
        page.click("#camBtn")
        page.wait_for_function("window.__mosaic.mode === 'live' && window.__mosaic.stats.frames > 40", timeout=60000)
        report["camera"] = page.evaluate("({kind: __mosaic.kind, grid: [__mosaic.gw, __mosaic.gh], ...__mosaic.stats})")
        page.screenshot(path=str(OUT / "2_camera.png"))

        # demo path, then freeze, zoom, tile credit, download
        page.goto(url + "?demo&debug")
        page.wait_for_function("window.__mosaic.mode === 'live' && window.__mosaic.stats.frames > 60", timeout=60000)
        report["demo"] = page.evaluate("({kind: __mosaic.kind, ...__mosaic.stats})")
        page.screenshot(path=str(OUT / "3_demo_live.png"))
        page.click("#snap")
        page.wait_for_function("window.__mosaic.mode === 'frozen'")
        box = page.locator("#view").bounding_box()
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(cx, cy)
        page.mouse.wheel(0, -1200)
        page.mouse.click(cx, cy)
        page.wait_for_selector("#credit:not([hidden])")
        report["zoom"] = page.evaluate("__mosaic.view.z")
        # each artwork once
        page.click("#unique")
        page.wait_for_function("document.getElementById('badge').textContent.startsWith('Each')", timeout=120000)
        report["unique"] = page.evaluate("""(() => { const e = __mosaic.engine, t = [...e.tiles.slice(0, e.count)];
            return { slots: e.count, distinct: new Set(t).size, ms: Math.round(__mosaic.uniqueInfo.ms), badge: document.getElementById('badge').textContent }; })()""")
        page.screenshot(path=str(OUT / "4b_unique.png"))
        before = report["unique"]["slots"]
        page.click("#unique")                                    # off again: the snapped print comes back
        report["unique_off_restores_snap"] = page.evaluate("__mosaic.engine.count") != before and page.evaluate("!document.getElementById('detail').disabled")
        report["credit"] = page.inner_text("#credit")
        page.screenshot(path=str(OUT / "4_frozen_zoom.png"))
        with page.expect_download() as dl:
            page.click("#save")
        path = OUT / "5_print.png"
        dl.value.save_as(str(path))
        from PIL import Image
        report["print_size"] = list(Image.open(path).size)

        # photo path
        page.goto(url)
        page.wait_for_function("window.__mosaic && window.__mosaic.museum")
        target = sorted((ROOT / "data" / "targets").glob("*.jpg"))[0]
        page.set_input_files("#photoIn", str(target))
        page.wait_for_function("window.__mosaic.kind === 'photo' && window.__mosaic.stats.tiles > 0")
        report["photo"] = page.evaluate("({kind: __mosaic.kind, tiles: __mosaic.stats.tiles})")
        page.screenshot(path=str(OUT / "6_photo.png"))

        # own pictures as tiles
        mine = sorted((ROOT / "data" / "targets").glob("*.jpg"))[:60]
        page.set_input_files("#tilesIn", [str(m) for m in mine])
        page.wait_for_function("window.__mosaic.lib.kind === 'custom'", timeout=60000)
        page.wait_for_timeout(500)
        report["custom_tiles"] = page.evaluate("__mosaic.lib.n")
        # words with your own photos (downloads the picture model and looks at each photo, on the device)
        page.fill("#words", "a portrait")
        page.click("#wordsGo")
        page.wait_for_function("window.__mosaic.subset && window.__mosaic.lib.kind === 'custom'", timeout=400000)
        report["words_custom"] = page.evaluate("({kept: __mosaic.subset.length, of: __mosaic.lib.n, first: [...__mosaic.subset].slice(0, 5).map(i => __mosaic.lib.meta[i].t)})")
        page.click("#home")
        page.wait_for_selector("#start:not([hidden])")
        page.click("#demoBtn")
        page.wait_for_function("window.__mosaic.kind === 'demo' && window.__mosaic.stats.tiles > 0")
        report["source_switch_ok"] = True
        # words, museum tiles (downloads the text model the first time)
        page.click("#museum")
        page.fill("#words", "the sea")
        page.click("#wordsGo")
        page.wait_for_function("window.__mosaic.subset && window.__mosaic.subset.length === 512", timeout=240000)
        page.wait_for_timeout(800)
        report["words_museum"] = page.evaluate("""(() => { const L = __mosaic.lib, ids = [...__mosaic.subset];
            const used = new Set([...__mosaic.engine.tiles.slice(0, __mosaic.engine.count)]);
            return { kept: ids.length, all_used_tiles_in_subset: [...used].every((t) => ids.includes(t)),
                     sample_titles: ids.slice(0, 400).filter((_, i) => i % 50 === 0).map((i) => L.meta[i].t.slice(0, 40)) }; })()""")
        page.screenshot(path=str(OUT / "7b_words_sea.png"))
        page.click("#wordsClear")
        page.wait_for_function("window.__mosaic.subset === null")
        page.click("#full")
        page.wait_for_function("document.fullscreenElement && __mosaic.stats.frames > 0")
        page.wait_for_timeout(600)
        r = page.evaluate("(() => { const b = document.getElementById('view').getBoundingClientRect(); return [b.width / b.height, __mosaic.gw / __mosaic.gh]; })()")
        report["fullscreen_aspect_ok"] = abs(r[0] - r[1]) < 0.02
        page.screenshot(path=str(OUT / "9_fullscreen.png"))
        page.evaluate("document.exitFullscreen()")
        page.screenshot(path=str(OUT / "7_custom_tiles.png"))

        # phone-sized screen
        phone = browser.new_context(viewport={"width": 390, "height": 780}, device_scale_factor=2)
        pp = phone.new_page()
        pp.goto(url + "?demo")
        pp.wait_for_function("window.__mosaic.mode === 'live' && window.__mosaic.stats.frames > 30", timeout=60000)
        pp.screenshot(path=str(OUT / "8_phone.png"))
        report["phone_overflow_px"] = pp.evaluate("document.documentElement.scrollWidth - innerWidth")
        browser.close()
    report["note"] = "headless Chrome, fake camera, software or virtual GPU; real devices will differ"
    (ROOT / "results" / "browser_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    assert not report["errors"], report["errors"]


if __name__ == "__main__":
    main()
