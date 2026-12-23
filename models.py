"""Модели классификации: ResNet-18 и две лёгкие сети из torchvision.

Обучение с нуля (weights=None), вход 1 канал, выход 7 классов.
"""
import torch
from torch import nn
from torchvision import models as tvm

import config

MODEL_NAMES = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]


def _first_conv_to_gray(conv):
    return nn.Conv2d(1, conv.out_channels, kernel_size=conv.kernel_size, stride=conv.stride,
                     padding=conv.padding, bias=conv.bias is not None)


def build_model(name, num_classes=config.NUM_CLASSES):
    if name == "resnet18":
        model = tvm.resnet18(weights=None, num_classes=num_classes)
        model.conv1 = _first_conv_to_gray(model.conv1)
    elif name == "mobilenet_v3_small":
        model = tvm.mobilenet_v3_small(weights=None, num_classes=num_classes)
        model.features[0][0] = _first_conv_to_gray(model.features[0][0])
    elif name == "efficientnet_b0":
        model = tvm.efficientnet_b0(weights=None, num_classes=num_classes)
        model.features[0][0] = _first_conv_to_gray(model.features[0][0])
    else:
        raise ValueError("неизвестная модель: %s" % name)
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint["model"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint
