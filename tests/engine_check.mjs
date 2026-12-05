// Runs the browser engine in Node and prints its choices. Used by tests/test_core.py.
//   node tests/engine_check.mjs frame1.json [frame2.json] [--mean]
// A frame is 144 x 256 x 3 numbers (2 px per fine cell).
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { Engine } from '../docs/engine.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const info = JSON.parse(readFileSync(join(root, 'docs/tiles/tiles.json'), 'utf8'));
const rgb = new Float64Array(info.tiles.length * 3), quarters = new Float64Array(info.tiles.length * 12);
info.tiles.forEach((t, i) => { rgb.set(t.rgb, 3 * i); quarters.set(t.q, 12 * i); });
const args = process.argv.slice(2), pattern = !args.includes('--mean'), files = args.filter((a) => !a.startsWith('--'));
const gw = 128, gh = 72;
function load(path) {
  const flat = JSON.parse(readFileSync(path, 'utf8')), n = 4 * gw * gh, rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) { rgba[4 * i] = flat[3 * i]; rgba[4 * i + 1] = flat[3 * i + 1]; rgba[4 * i + 2] = flat[3 * i + 2]; rgba[4 * i + 3] = 255; }
  return rgba;
}
const t0 = performance.now();
const e = new Engine(gw, gh, { rgb, quarters });
const t1 = performance.now();
const opts = { threshold: 9, pattern, penalty: true, hysteresis: true };
const count = e.analyze(load(files[0]), opts);
const t2 = performance.now();
const out = { count, slots: [...e.slots.slice(0, count * 3)], tiles: [...e.tiles.slice(0, count)],
              quarters: [...e.slotQLab.slice(0, 12 * Math.min(count, 50))], lutMs: t1 - t0, analyzeMs: t2 - t1 };
if (files[1]) {                                     // a second frame, to check hysteresis
  const c2 = e.analyze(load(files[1]), opts);
  out.slots2 = [...e.slots.slice(0, c2 * 3)]; out.tiles2 = [...e.tiles.slice(0, c2)];
}
console.log(JSON.stringify(out));
