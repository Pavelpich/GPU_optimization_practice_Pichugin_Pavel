import numpy as np

import config
import generate


def test_image_size_and_type():
    img, strength = generate.make_page(123, 1)
    assert img.shape == (config.IMG_H, config.IMG_W)
    assert img.dtype == np.uint8
    assert config.STRENGTH_MIN <= strength <= config.STRENGTH_MAX


def test_label_follows_index():
    for i in range(14):
        _, label, strength, seed = generate.sample("val", i)
        assert label == i % config.NUM_CLASSES
        assert seed == config.SPLIT_SEED["val"] + i
        assert (strength == 0.0) == (label == 0)


def test_same_seed_same_image():
    a = generate.sample("test", 5)[0]
    b = generate.sample("test", 5)[0]
    assert generate.image_hash(a) == generate.image_hash(b)


def test_splits_do_not_overlap():
    sizes = config.SPLIT_SIZES
    ranges = sorted((config.SPLIT_SEED[s], config.SPLIT_SEED[s] + sizes[s] * config.NUM_CLASSES) for s in sizes)
    for (a0, a1), (b0, b1) in zip(ranges, ranges[1:]):
        assert a1 <= b0
