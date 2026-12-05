"""Word search: Node embeds each prompt alone, like the browser, so a prompt's vector does not depend on the others."""
import numpy as np
import pytest

from mosaic import words


def test_prompt_vector_does_not_depend_on_batch():
    both = words.text_vectors(["a painting of the sea", "a painting of a horse"])
    alone = words.text_vectors(["a painting of a horse"])
    assert np.allclose(both[1], alone[0], atol=1e-6)


def test_tile_vectors_shape():
    v = words.tile_vectors()
    assert v.shape == (2048, 512) and np.allclose(np.linalg.norm(v, axis=1), 1)
