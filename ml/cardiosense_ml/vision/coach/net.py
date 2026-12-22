"""The coach network: MobileNetV3-small on the 320 px frame, plus (variant "detail") a small branch on the detail
patches; its losses, training step and ONNX export. Torch only; the product runs the exported ONNX.

Outputs, in this order in the ONNX graph:
- `layout` [N, 6]: logits over layouts.CLASSES ("none" = no ECG page);
- `turn` [N, 4]: logits, how far the page is turned clockwise (0, 90, 180, 270);
- `quad` [N, 8]: the 12-lead block's corners (the page's own TL, TR, BR, BL), x then y, in fractions of the square;
- `snr` [N, 12]: expected Challenge SNR per lead (dB), were this picture sent to the digitiser.
"""
from __future__ import annotations

import numpy as np

from ...io.ecg import LEADS
from .layouts import CLASSES, LAYOUTS

SNR_MIN, SNR_MAX = -5.0, 25.0        # the target is clipped here: below is all "unusable", above is all "perfect"
PRINTED = np.array([[l in next(v for v in LAYOUTS.values() if v.cls == c).leads for l in LEADS] if c != "none"
                    else [False] * 12 for c in CLASSES])   # [6, 12]: leads a class prints
TURNS = (0, 90, 180, 270)


def page_score(layout_logits: np.ndarray, snr: np.ndarray) -> np.ndarray:
    """The coach's one number per picture: the mean predicted SNR over the leads its own predicted layout prints;
    SNR_MIN when it sees no ECG page. This is what the browser computes (src/lib/coach/score.ts)."""
    cls = np.argmax(layout_logits, 1)
    m = PRINTED[cls]
    s = np.where(m.any(1), (snr * m).sum(1) / np.maximum(m.sum(1), 1), SNR_MIN)
    return np.clip(s, SNR_MIN, SNR_MAX)


def build(detail: bool, pretrained: bool = True):
    import torch
    from torch import nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    class Coach(nn.Module):
        def __init__(self):
            super().__init__()
            w = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            self.body = mobilenet_v3_small(weights=w).features     # [N, 576, 10, 10]
            self.squeeze = nn.Sequential(nn.Conv2d(576, 48, 1, bias=False), nn.BatchNorm2d(48), nn.Hardswish())
            self.where = nn.Sequential(nn.Linear(48 * 100, 192), nn.Hardswish(), nn.Dropout(0.2))
            self.what = nn.Sequential(nn.Linear(576, 128), nn.Hardswish(), nn.Dropout(0.2))
            n = 320
            self.detail = None
            if detail:
                def block(i, o, s):
                    return [nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.Hardswish()]
                # strides keep the patches separate (96 -> 6 cells each); the mean over them is orderless
                self.detail = nn.Sequential(*block(1, 16, 2), *block(16, 24, 2), *block(24, 48, 2), *block(48, 96, 2))
                n += 192
            self.layout = nn.Linear(n, len(CLASSES))
            self.turn = nn.Linear(n, 4)
            self.quad = nn.Linear(n, 8)
            self.snr = nn.Sequential(nn.Linear(n, 128), nn.Hardswish(), nn.Dropout(0.1), nn.Linear(128, 12))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, frame, detail=None):
            """frame [N, 3, 320, 320], detail [N, 1, 192, 288], both 0 to 1."""
            f = self.body((frame - self.mean) / self.std)
            z = [self.where(self.squeeze(f).flatten(1)), self.what(f.mean((2, 3)))]
            if self.detail is not None:
                d = self.detail((detail - 0.5) * 4.0)
                z += [d.mean((2, 3)), d.amax((2, 3))]
            z = torch.cat(z, 1)
            return self.layout(z), self.turn(z), self.quad(z) + 0.5, self.snr(z) * 10.0

    return Coach()


def loss(out, b: dict) -> tuple:
    """b: layout [N], turn [N], quad [N, 8], has_page [N] (float), snr [N, 12] (NaN = no label). Returns (total, parts).

    Every picture trains the layout; pages train turn and corners; only digitised pictures train the SNR. SNR terms:
    per-lead Huber (3 dB) plus the same on the page mean, which is what the capture decision uses.
    """
    import torch
    import torch.nn.functional as F

    layout, turn, quad, snr = out
    pg = b["has_page"]
    npg = pg.sum().clamp(min=1)
    l_layout = F.cross_entropy(layout, b["layout"], label_smoothing=0.05)
    l_turn = (F.cross_entropy(turn, b["turn"], reduction="none") * pg).sum() / npg
    l_quad = (F.smooth_l1_loss(quad, b["quad"], beta=0.02, reduction="none").mean(1) * pg).sum() / npg
    m = torch.isfinite(b["snr"])
    t = torch.where(m, b["snr"], torch.zeros_like(b["snr"])).clamp(SNR_MIN, SNR_MAX)
    h = F.huber_loss(snr / 10, t / 10, delta=0.3, reduction="none") * m
    lab = m.any(1)
    n_leads = m.sum(1).clamp(min=1)
    if lab.any():
        l_lead = (h.sum(1) / n_leads)[lab].mean()
        l_page = F.huber_loss(((snr * m).sum(1) / n_leads)[lab] / 10, ((t * m).sum(1) / n_leads)[lab] / 10, delta=0.3)
    else:
        l_lead = l_page = snr.sum() * 0
    total = 0.3 * l_layout + 0.3 * l_turn + 10.0 * l_quad + 10.0 * l_lead + 10.0 * l_page
    return total, {"layout": l_layout.detach(), "turn": l_turn.detach(), "quad": l_quad.detach(),
                   "lead": l_lead.detach(), "page": l_page.detach()}


def export(model, path: str, detail: bool) -> None:
    import torch

    model = model.cpu().eval()
    args = (torch.zeros(1, 3, 320, 320),) + ((torch.zeros(1, 1, 192, 288),) if detail else ())
    names = ["frame"] + (["detail"] if detail else [])
    torch.onnx.export(model, args, path, input_names=names, output_names=["layout", "turn", "quad", "snr"],
                      opset_version=17, dynamo=False)


def quantise(src: str, dst: str, calib: list[dict]) -> None:
    """Static int8 (QDQ, per-channel weights), calibrated on `calib` ({input name: array [1, ...]})."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            return next(self.it, None)

    pre = dst + ".pre.onnx"
    quant_pre_process(src, pre)
    quantize_static(pre, dst, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"])
    import os

    os.remove(pre)
