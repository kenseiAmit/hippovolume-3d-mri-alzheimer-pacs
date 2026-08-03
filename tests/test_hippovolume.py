import json
from pathlib import Path
import numpy as np
import torch
from hippovolume.networks.RecursiveUNet import UNet
from hippovolume.utils.volume_stats import Dice3d, DiceClass3d, Jaccard3d, Sensitivity3d, Specificity3d

ROOT = Path(__file__).resolve().parents[1]


def test_recursive_unet_forward_shape():
    model = UNet(num_classes=3, in_channels=1, initial_filter_size=16, num_downs=4)
    x = torch.randn(2, 1, 64, 64)
    out = model(x)
    assert out.shape == (2, 3, 64, 64)
    assert torch.isfinite(out).all()


def test_volumetric_3d_metrics():
    gt = np.zeros((16, 16, 16), dtype=np.uint8)
