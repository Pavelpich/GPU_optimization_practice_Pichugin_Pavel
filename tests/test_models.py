import pytest
import torch

import config
import models


@pytest.mark.parametrize("name", models.MODEL_NAMES)
def test_forward_shape(name):
    model = models.build_model(name).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, config.IMG_H, config.IMG_W))
    assert out.shape == (2, config.NUM_CLASSES)
    assert torch.isfinite(out).all()
