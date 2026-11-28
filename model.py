"""
Lightweight backbones for morph attack detection (bona fide vs morph).

All models output ONE logit per image (use BCEWithLogitsLoss; logit > 0 => morph).

    from model import build_model
    net = build_model("mobilenetv3_large", pretrained=True)

Choices (all small enough for a 6 GB GPU at 224x224):
    mobilenetv3_small  ~1.5M params   fastest, weakest
    mobilenetv3_large  ~4.2M params   default baseline
    mobilenetv2        ~2.2M params   older reference point
Run `python model.py` to print params and GFLOPs for each (needed for the paper later).
"""
import torch
import torch.nn as nn
from torchvision import models

_BUILDERS = {
    "mobilenetv3_small": (models.mobilenet_v3_small, "mobilenet_v3_small"),
    "mobilenetv3_large": (models.mobilenet_v3_large, "mobilenet_v3_large"),
    "mobilenetv2": (models.mobilenet_v2, "mobilenet_v2"),
}


def build_model(name: str = "mobilenetv3_large", pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    if name not in _BUILDERS:
        raise ValueError(f"unknown model '{name}'. choose from {list(_BUILDERS)}")
    fn, tv_name = _BUILDERS[name]
    weights = models.get_model_weights(tv_name).DEFAULT if pretrained else None  # downloads once, then cached
    net = fn(weights=weights)

    # swap the 1000-class ImageNet head for a single-logit head
    last = net.classifier[-1]
    net.classifier[-1] = nn.Linear(last.in_features, 1)
    for m in net.classifier:
        if isinstance(m, nn.Dropout):
            m.p = dropout
    return _Wrap(net)


class _Wrap(nn.Module):
    """Makes forward() return shape (B,) instead of (B, 1)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).squeeze(1)


def count_params(net: nn.Module) -> float:
    return sum(p.numel() for p in net.parameters()) / 1e6


def count_gflops(net: nn.Module, size: int = 224) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    net.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(torch.zeros(1, 3, size, size))
    return fc.get_total_flops() / 2 / 1e9      # FLOPs counter counts 2 per MAC; report GMACs-style number


if __name__ == "__main__":
    for n in _BUILDERS:
        net = build_model(n, pretrained=False)
        out = net(torch.zeros(2, 3, 224, 224))
        print(f"{n:18s} out={tuple(out.shape)}  params={count_params(net):.2f}M  ~{count_gflops(net):.2f} GMACs")
