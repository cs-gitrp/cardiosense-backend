"""ECG classifiers trained from scratch (PyTorch), following the PTB-XL benchmark families.

  xresnet1d101  - 1D XResNet (bottleneck, [3, 4, 23, 3]); strongest on most PTB-XL tasks
  inception1d   - InceptionTime-style; strongest on form statements
  resnet1d_wang - small 3-block ResNet (Wang et al.); a fast, light baseline
  ecgfounder    - Net1D from ECGFounder (NEJM AI 2025), fine-tuned from its checkpoint

All take [batch, 12, time] and return logits [batch, n_classes].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConcatPoolHead(nn.Module):
    """Average + max pooling over time, then a small MLP (fastai create_head1d style)."""

    def __init__(self, n_in: int, n_classes: int, hidden: int = 128, p: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(2 * n_in), nn.Dropout(p / 2), nn.Linear(2 * n_in, hidden), nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden), nn.Dropout(p), nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(torch.cat([x.mean(-1), x.amax(-1)], dim=1))


def conv_bn(c_in, c_out, k, stride=1, act=True, zero_bn=False):
    bn = nn.BatchNorm1d(c_out)
    if zero_bn:
        nn.init.zeros_(bn.weight)
    layers = [nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class XBlock(nn.Module):
    expansion = 4

    def __init__(self, c_in, width, stride, k=5):
        super().__init__()
        c_out = width * self.expansion
        self.convs = nn.Sequential(
            conv_bn(c_in, width, 1), conv_bn(width, width, k, stride=stride),
            conv_bn(width, c_out, 1, act=False, zero_bn=True),
        )
        short = []
        if stride != 1:
            short.append(nn.AvgPool1d(2, ceil_mode=True))
        if c_in != c_out:
            short.append(conv_bn(c_in, c_out, 1, act=False))
        self.short = nn.Sequential(*short)

    def forward(self, x):
        return F.relu(self.convs(x) + self.short(x))


class XResNet1d(nn.Module):
    def __init__(self, layers=(3, 4, 23, 3), n_classes=5, c_in=12, k=5):
        super().__init__()
        stem = [conv_bn(c_in, 32, k, stride=2), conv_bn(32, 32, k), conv_bn(32, 64, k)]
        self.stem = nn.Sequential(*stem, nn.MaxPool1d(3, stride=2, padding=1))
        blocks, c = [], 64
        for i, (n, w) in enumerate(zip(layers, (64, 128, 256, 512))):
            for j in range(n):
                blocks.append(XBlock(c, w, stride=2 if (j == 0 and i > 0) else 1, k=k))
                c = w * XBlock.expansion
        self.blocks = nn.Sequential(*blocks)
        self.head = ConcatPoolHead(c, n_classes)

    def features(self, x):
        return self.blocks(self.stem(x))

    def forward(self, x):
        return self.head(self.features(x))


class InceptionBlock(nn.Module):
    def __init__(self, c_in, nf=32, kernels=(39, 19, 9), bottleneck=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(c_in, bottleneck, 1, bias=False) if c_in > 1 else nn.Identity()
        b = bottleneck if c_in > 1 else c_in
        self.convs = nn.ModuleList(nn.Conv1d(b, nf, k, padding=k // 2, bias=False) for k in kernels)
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(c_in, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(nf * (len(kernels) + 1))

    def forward(self, x):
        b = self.bottleneck(x)
        return F.relu(self.bn(torch.cat([c(b) for c in self.convs] + [self.pool(x)], dim=1)))


class Inception1d(nn.Module):
    def __init__(self, n_classes=5, c_in=12, depth=6, nf=32):
        super().__init__()
        c_out = nf * 4
        self.blocks = nn.ModuleList(InceptionBlock(c_in if d == 0 else c_out, nf) for d in range(depth))
        self.shortcuts = nn.ModuleList(conv_bn(c_in if d == 0 else c_out, c_out, 1, act=False) for d in range(depth // 3))
        self.head = ConcatPoolHead(c_out, n_classes)

    def features(self, x):
        res = x
        for d, block in enumerate(self.blocks):
            x = block(x)
            if d % 3 == 2:
                x = F.relu(x + self.shortcuts[d // 3](res))
                res = x
        return x

    def forward(self, x):
        return self.head(self.features(x))


class ResNet1dWang(nn.Module):
    def __init__(self, n_classes=5, c_in=12, nf=(64, 128, 128), kernels=(8, 5, 3)):
        super().__init__()
        blocks, c = [], c_in
        for f in nf:
            convs = nn.Sequential(*[conv_bn(c if i == 0 else f, f, k, act=i < 2) for i, k in enumerate(kernels)])
            short = conv_bn(c, f, 1, act=False) if c != f else nn.Identity()
            blocks.append(nn.ModuleDict({"convs": convs, "short": short}))
            c = f
        self.blocks = nn.ModuleList(blocks)
        self.head = ConcatPoolHead(c, n_classes)

    def features(self, x):
        for b in self.blocks:
            out = b["convs"](x)
            x = F.relu(out[..., : x.shape[-1]] + b["short"](x))
        return x

    def forward(self, x):
        return self.head(self.features(x))


ECGFOUNDER_KW = dict(
    in_channels=12, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
    m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16,
    verbose=False, use_bn=False, use_do=False,
)


def ecgfounder(n_classes: int, checkpoint: str | None = None) -> nn.Module:
    from .net1d import Net1D

    model = Net1D(n_classes=n_classes, **ECGFOUNDER_KW)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        state = {k: v for k, v in state.items() if not k.startswith("dense.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"
        assert all(k.startswith("dense.") for k in missing), f"missing keys: {missing[:5]}"
    return model


def build(arch: str, n_classes: int, checkpoint: str | None = None, c_in: int = 12) -> nn.Module:
    """c_in = 24 for lead-presence-aware models: 12 signal channels + 12 channels marking where each lead has data."""
    if arch == "xresnet1d101":
        return XResNet1d((3, 4, 23, 3), n_classes, c_in=c_in)
    if arch == "xresnet1d50":
        return XResNet1d((3, 4, 6, 3), n_classes, c_in=c_in)
    if arch == "inception1d":
        return Inception1d(n_classes, c_in=c_in)
    if arch == "resnet1d_wang":
        return ResNet1dWang(n_classes, c_in=c_in)
    if arch == "ecgfounder":
        if c_in != 12:
            raise ValueError("ECGFounder takes exactly 12 leads")
        return ecgfounder(n_classes, checkpoint)
    raise ValueError(f"unknown arch {arch}")
