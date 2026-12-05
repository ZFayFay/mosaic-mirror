"""Choose tiles with words, using the CLIP vectors in docs/tiles/clip.bin.

The text vector is computed by tools/clip.mjs (transformers.js in Node): same model, same quantization,
one prompt at a time, as in the browser (docs/words.js). tests/test_words.py checks they agree.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = "a painting of {}"


def tile_vectors() -> np.ndarray:
    """(2048, 512) unit vectors, one per museum tile."""
    v = np.fromfile(ROOT / "docs" / "tiles" / "clip.bin", dtype=np.int8).reshape(-1, 512).astype(np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def text_vectors(texts: list[str]) -> np.ndarray:
    out = subprocess.run(["node", str(ROOT / "tools" / "clip.mjs"), "text", *texts],
                         capture_output=True, text=True, check=True, cwd=ROOT / "tools")
    v = np.array(json.loads(out.stdout))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def similarity(words: str, template: str = TEMPLATE) -> np.ndarray:
    """Cosine similarity of every tile to the words."""
    return tile_vectors() @ text_vectors([template.format(words)])[0]


def top_tiles(words: str, keep: int = 512, template: str = TEMPLATE) -> np.ndarray:
    """Indices of the `keep` tiles closest to the words, in library order."""
    return np.sort(np.argsort(-similarity(words, template), kind="stable")[:keep])
