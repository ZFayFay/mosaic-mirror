// Choose tiles with words. CLIP (ViT-B/32, quantized) runs in this page with transformers.js.
// The built-in sets' image vectors are precomputed (clip.bin, made in Node with the same model).
// Your own photos are embedded here, on your device, the first time you use words with them.
// Only the model files are downloaded (once, then cached by the browser). No text or picture leaves the page.

const LIB_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';
const MODEL = 'Xenova/clip-vit-base-patch32';
const DTYPE = 'q8';
const D = 512;

let lib = null, textModel = null, visionModel = null;
async function transformers() { return (lib ||= await import(LIB_URL)); }

function progressReporter(label, onProgress) {
  const files = new Map();
  return (p) => {
    if (p.status === 'progress' && p.total) {
      files.set(p.file, [p.loaded, p.total]);
      let a = 0, b = 0;
      for (const [l, t] of files.values()) { a += l; b += t; }
      onProgress(`${label}… ${Math.round(a / 1e6)} of ${Math.round(b / 1e6)} MB (first time only)`);
    }
  };
}

function normalize(v) {
  let s = 0;
  for (const x of v) s += x * x;
  s = Math.sqrt(s) || 1;
  return Float32Array.from(v, (x) => x / s);
}

// Unit vector for a piece of text.
export async function textVector(text, onProgress = () => {}) {
  const T = await transformers();
  if (!textModel) {
    const cb = progressReporter('Loading the word model', onProgress);
    textModel = {
      tok: await T.AutoTokenizer.from_pretrained(MODEL, { progress_callback: cb }),
      model: await T.CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: DTYPE, progress_callback: cb }),
    };
  }
  const { text_embeds } = await textModel.model(textModel.tok([text], { padding: true, truncation: true }));
  return normalize(text_embeds.data);
}

// Unit vectors for a built-in tile set (its clip.bin): n * 512 numbers.
export async function setVectors(dir, n) {
  const buf = new Int8Array(await (await fetch(dir + 'clip.bin?v7')).arrayBuffer());
  const out = new Float32Array(n * D);
  for (let i = 0; i < n; i++) out.set(normalize(buf.subarray(i * D, (i + 1) * D)), i * D);
  return out;
}

// Unit vectors for your own photos, read from the tile atlas canvas (64 px each).
export async function photoVectors(atlas, n, cols, tile, onProgress = () => {}) {
  const T = await transformers();
  if (!visionModel) {
    const cb = progressReporter('Loading the picture model', onProgress);
    visionModel = {
      proc: await T.AutoProcessor.from_pretrained(MODEL, { progress_callback: cb }),
      model: await T.CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: DTYPE, progress_callback: cb }),
    };
  }
  const ctx = atlas.getContext('2d', { willReadFrequently: true });
  const out = new Float32Array(n * D), B = 8;
  for (let i = 0; i < n; i += B) {
    const images = [];
    for (let j = i; j < Math.min(n, i + B); j++) {
      const d = ctx.getImageData((j % cols) * tile, Math.floor(j / cols) * tile, tile, tile);
      images.push(new T.RawImage(d.data, tile, tile, 4).rgb());
    }
    const { image_embeds } = await visionModel.model(await visionModel.proc(images));
    images.forEach((_, k) => out.set(normalize(image_embeds.data.subarray(k * D, (k + 1) * D)), (i + k) * D));
    onProgress(`Looking at your photos… ${Math.min(n, i + B)} of ${n}`);
  }
  return out;
}

// Indices of the `keep` tiles closest to the text vector, in library order.
export function closest(vectors, n, text, keep) {
  const score = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = 0; k < D; k++) s += vectors[i * D + k] * text[k];
    score[i] = s;
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => score[b] - score[a] || a - b);
  return Int32Array.from(order.slice(0, keep)).sort();
}
