import sys
import torch

sys.path.insert(0, "/mnt/c/Dev/skin-lesion-ensemble")

from models import seg_model

names = [
    "unet_resnet34",
    "unetpp_effb0",
    "deeplab_resnet50",
]

for name in names:
    model = seg_model(name, pretrained=False)

    conv_layers = [
        layer for layer in model.segmentation_head.modules()
        if isinstance(layer, torch.nn.Conv2d)
    ]

    channels = conv_layers[-1].out_channels

    print(f"{name}: output_channels={channels}")
    assert channels == 1, f"{name} must output one channel"

    del model

print("SEGMENTATION ARCHITECTURES PASS")
