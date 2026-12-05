// Runs the browser engine in Node on one frame and prints its choices. Used by tests/test_core.py.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { Engine } from '../docs/engine.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const info = JSON.parse(readFileSync(join(root, 'docs/tiles/tiles.json'), 'utf8'));
const rgb = new Float64Array(info.tiles.length * 3);
info.tiles.forEach((t, i) => rgb.set(t.rgb, 3 * i));
const gw = 128, gh = 72;
function load(path) {                                                     // 72 x 128 x 3 numbers -> RGBA bytes
  const flat = JSON.parse(readFileSync(path, 'utf8')), rgba = new Uint8ClampedArray(gw * gh * 4);
  for (let i = 0; i < gw * gh; i++) { rgba[4 * i] = flat[3 * i]; rgba[4 * i + 1] = flat[3 * i + 1]; rgba[4 * i + 2] = flat[3 * i + 2]; rgba[4 * i + 3] = 255; }
  return rgba;
}
const rgba = load(process.argv[2]);
const t0 = performance.now();
const e = new Engine(gw, gh, rgb);
const t1 = performance.now();
const count = e.analyze(rgba, { threshold: 9, penalty: true, hysteresis: true });
const t2 = performance.now();
const out = { count, slots: [...e.slots.slice(0, count * 3)], tiles: [...e.tiles.slice(0, count)], lutMs: t1 - t0, analyzeMs: t2 - t1 };
if (process.argv[3]) {                                                    // a second frame, to check hysteresis
  const c2 = e.analyze(load(process.argv[3]), { threshold: 9, penalty: true, hysteresis: true });
  out.slots2 = [...e.slots.slice(0, c2 * 3)]; out.tiles2 = [...e.tiles.slice(0, c2)];
}
console.log(JSON.stringify(out));
