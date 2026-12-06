// CLIP helpers, run in Node with the same model and settings the browser uses (docs/words.js).
//
//   node tools/clip.mjs tiles            -> docs/tiles/clip.bin (one int8 vector of 512 numbers per tile)
//   node tools/clip.mjs text "a cat" ... -> prints the text vectors as JSON (used by the experiment)
//   node tools/clip.mjs files list.txt out.bin -> float32 image vectors for a list of files (NASA set filter)
//
// Setup once:  cd tools && npm install
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  AutoTokenizer, CLIPTextModelWithProjection, AutoProcessor, CLIPVisionModelWithProjection, RawImage,
} from '@huggingface/transformers';

export const MODEL = 'Xenova/clip-vit-base-patch32';
export const DTYPE = 'q8';                       // quantized ONNX: 64 MB text model, 89 MB image model
const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');

// int8 with one scale per vector. Only the direction matters for ranking, so the scale is not stored.
export function toInt8(vec) {
  let m = 0;
  for (const v of vec) m = Math.max(m, Math.abs(v));
  const out = new Int8Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = Math.round((vec[i] / (m || 1)) * 127);
  return out;
}

// Unit-length image vectors for a list of files (one path per line) -> float32 file. Used to filter the NASA set.
async function embedFiles(listPath, outPath) {
  const paths = readFileSync(listPath, 'utf8').split('\n').filter(Boolean);
  const proc = await AutoProcessor.from_pretrained(MODEL);
  const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: DTYPE });
  const D = 512, out = new Float32Array(paths.length * D), B = 16;
  for (let i = 0; i < paths.length; i += B) {
    const images = await Promise.all(paths.slice(i, i + B).map((p) => RawImage.read(p)));
    const { image_embeds } = await model(await proc(images));
    out.set(image_embeds.data, i * D);
    if (i % 512 === 0) console.error(`  ${i} / ${paths.length}`);
  }
  writeFileSync(outPath, Buffer.from(out.buffer));
}

async function embedTiles() {
  const info = JSON.parse(readFileSync(join(ROOT, 'docs/tiles/tiles.json'), 'utf8'));
  const proc = await AutoProcessor.from_pretrained(MODEL);
  const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: DTYPE });
  const D = 512, out = new Int8Array(info.tiles.length * D);
  const B = 16;
  for (let i = 0; i < info.tiles.length; i += B) {
    const batch = info.tiles.slice(i, i + B);
    const images = await Promise.all(batch.map((t) => {
      const p = join(ROOT, 'data/raw/thumbs', `${t.id}.jpg`);
      if (!existsSync(p)) throw new Error(`missing thumbnail ${p}: run python -m mosaic.build_tiles first`);
      return RawImage.read(p);
    }));
    const { image_embeds } = await model(await proc(images));
    const data = image_embeds.data;
    batch.forEach((_, j) => out.set(toInt8(data.subarray(j * D, (j + 1) * D)), (i + j) * D));
    if (i % 256 === 0) console.error(`  ${i} / ${info.tiles.length}`);
  }
  writeFileSync(join(ROOT, 'docs/tiles/clip.bin'), out);
  console.error(`wrote docs/tiles/clip.bin (${info.tiles.length} x ${D} int8)`);
}

async function embedText(prompts) {
  const tok = await AutoTokenizer.from_pretrained(MODEL);
  const model = await CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: DTYPE });
  // One prompt at a time, exactly like the browser: with a quantized model, batching with padding
  // changes the numbers slightly, and so the ranking.
  const out = [];
  for (const p of prompts) {
    const { text_embeds } = await model(tok([p], { padding: true, truncation: true }));
    out.push(Array.from(text_embeds.data));
  }
  console.log(JSON.stringify(out));
}

const [mode, ...rest] = process.argv.slice(2);
if (mode === 'tiles') await embedTiles();
else if (mode === 'files') await embedFiles(rest[0], rest[1]);
else if (mode === 'text') await embedText(rest);
else { console.error('usage: node tools/clip.mjs tiles | text "prompt" ...'); process.exit(1); }
