import numpy as np

from ohmr.data.generator import generate_random_sample
from ohmr.data.kern_tokens import tokens_to_kern
from ohmr.data.render import render_kern_to_image


def test_render_shape_and_content():
    rng = np.random.default_rng(7)
    for i in range(10):
        tokens = generate_random_sample(rng)
        kern = tokens_to_kern(tokens)
        arr = render_kern_to_image(kern, target_height=128)

        assert arr.dtype == np.uint8, f"sample {i}: expected uint8, got {arr.dtype}"
        assert arr.ndim == 2, f"sample {i}: expected 2-D array, got shape {arr.shape}"
        assert arr.shape[0] == 128, f"sample {i}: height {arr.shape[0]} != 128"
        assert arr.shape[1] > 128, f"sample {i}: width {arr.shape[1]} not > 128"
        assert arr.min() < 100, f"sample {i}: no dark pixels (min={arr.min()})"
        assert arr.max() > 200, f"sample {i}: no light pixels (max={arr.max()})"
