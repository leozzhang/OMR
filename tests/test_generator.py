import numpy as np
import verovio

from ohmr.data.generator import generate_random_sample
from ohmr.data.kern_tokens import tokens_to_kern


def test_generator_sequence_structure():
    rng = np.random.default_rng(0)
    for _ in range(20):
        tokens = generate_random_sample(rng)
        assert tokens[0] == "<sos>"
        assert tokens[1] == "clef-G2"
        assert tokens[2].startswith("keysig-")
        assert tokens[3].startswith("timesig-")
        assert tokens[-1] == "<eos>"
        assert tokens[-2] != "barline", "Last token before <eos> must not be a barline"


def test_generator_samples_render_nonempty_svg():
    rng = np.random.default_rng(42)
    tk = verovio.toolkit()
    tk.setInputFrom("humdrum")

    for _ in range(100):
        tokens = generate_random_sample(rng)
        kern = tokens_to_kern(tokens)
        tk.loadData(kern)
        svg = tk.renderToSVG(1)
        assert len(svg) > 200, f"SVG unexpectedly short for kern:\n{kern}"


def test_measure_count():
    rng = np.random.default_rng(7)
    for _ in range(50):
        tokens = generate_random_sample(rng)
        barlines = tokens.count("barline")
        # n_measures is 4-8, so barlines between measures = n_measures - 1 = 3-7
        assert 3 <= barlines <= 7, f"Unexpected barline count: {barlines}"
