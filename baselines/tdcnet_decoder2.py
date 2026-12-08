"""PTARNet's TDCNet Decoder2 baseline adapter.

Put the upstream IVPLabs/TDCNet checkout on PYTHONPATH. The reference revision is
https://github.com/IVPLabs/TDCNet/tree/3ba17c7b377a6fc85a95395bb7e2fa83ad2ce1e8
The optional network_factory argument accepts the upstream TDCNetwork class
when import paths must be managed by the caller.

The forward path accepts two separate windows: GIM-prealigned and raw
grayscale tensors, both [B, 5, 1, H, W] ordered oldest to newest, normalized
by the caller. This adapter does not run GIM, fall back to raw frames, or
bundle upstream code, weights, or training data. Output logits are at stride
two; probability() returns probabilities at original resolution.
"""

import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM_COMMIT = "3ba17c7b377a6fc85a95395bb7e2fa83ad2ce1e8"


class _MaskHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Conv2d(128, 1, kernel_size=1)

    def forward(self, features):
        if len(features) != 1:
            raise ValueError("Official fusion must supply exactly one feature map")
        return self.logits(features[0])


class SegmentationDecoder2(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.up1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.up2 = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.logits = nn.Conv2d(32, 1, 1)

    def forward(self, features):
        if len(features) != 1 or features[0].shape[1] != 128:
            raise ValueError("Expected the unchanged official 128-channel fused feature")
        x = self.pre(features[0])
        x = self.up1(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        x = self.up2(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        return self.logits(x)


class TDCNetDecoder2(nn.Module):
    """Official TDCNet backbone with our one-channel segmentation decoder."""

    history_length = 5

    def __init__(self, network_factory=None):
        super().__init__()
        if network_factory is None:
            from model.TDCNet.TDCNetwork import TDCNetwork

            network_factory = TDCNetwork
        self.network = network_factory(num_classes=1, fp16=False, num_frame=5)
        # Preserve the original adapter's RNG consumption before the decoder swap.
        self.network.head = _MaskHead()
        self.network.head = SegmentationDecoder2()

    def forward(self, aligned, raw):
        if aligned.shape != raw.shape:
            raise ValueError("GIM-aligned and raw windows must have identical dimensions")
        if raw.ndim != 5 or raw.shape[1:3] != (5, 1):
            raise ValueError(f"Expected two [B,5,1,H,W] windows; got {tuple(raw.shape)}")
        if any(size % 32 for size in raw.shape[-2:]):
            raise ValueError("Official FPN requires spatial dimensions divisible by 32")
        paired = torch.cat((aligned.transpose(1, 2), raw.transpose(1, 2)), dim=2)
        logits = self.network(paired.repeat(1, 3, 1, 1, 1))
        if logits.shape[-2:] != (raw.shape[-2] // 2, raw.shape[-1] // 2):
            raise RuntimeError("Decoder output does not have the declared stride two")
        return logits

    def probability(self, aligned, raw):
        logits = self(aligned, raw)
        return F.interpolate(logits, size=raw.shape[-2:], mode="nearest").sigmoid()


def causal_windows(sequence):
    """Return current-and-past-only windows, repeating the clip's first frame."""
    if sequence.ndim != 5 or sequence.shape[1] < 1 or sequence.shape[2] != 1:
        raise ValueError("Expected a nonempty grayscale sequence [B,T,1,H,W]")
    return tuple(torch.stack([sequence[:, max(0, t + delta)] for delta in range(-4, 1)], dim=1)
                 for t in range(sequence.shape[1]))
