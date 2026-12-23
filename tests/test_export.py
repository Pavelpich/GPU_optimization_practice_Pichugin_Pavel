import numpy as np
import torch

import config
import export
import generate
import models


def test_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = models.build_model("resnet18").eval()
    path = str(tmp_path / "model.onnx")
    export.export_onnx(model, path, config.IMG_H, config.IMG_W)
    images = np.stack([generate.sample("test", i)[0] for i in range(32)])
    max_diff, agreement = export.check_onnx(model, path, images)
    assert max_diff < 1e-3
    assert agreement == 1.0
