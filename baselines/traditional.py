"""Paper-faithful single-frame traditional infrared target baselines."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


GAUSSIAN_3X3 = torch.tensor(
    [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
    dtype=torch.float32,
) / 16.0


def _check_grayscale(x: torch.Tensor) -> None:
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"Expected [B,1,H,W] grayscale input, got {tuple(x.shape)}")
    if not torch.is_floating_point(x):
        raise TypeError("Traditional baselines expect floating-point raw grayscale values.")


def _reflect_pad(x: torch.Tensor, pad: int) -> torch.Tensor:
    if pad <= 0:
        return x
    if x.shape[-2] <= pad or x.shape[-1] <= pad:
        raise ValueError(f"Reflect padding {pad} is invalid for shape {tuple(x.shape)}")
    return F.pad(x, (pad, pad, pad, pad), mode="reflect")


class WhiteTopHat(nn.Module):
    """White Top-Hat with a fixed square structuring element and reflect border."""

    def __init__(self, kernel_size: int = 9):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        self.kernel_size = int(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_grayscale(x)
        pad = self.kernel_size // 2
        eroded = -F.max_pool2d(
            _reflect_pad(-x, pad),
            kernel_size=self.kernel_size,
            stride=1,
        )
        opened = F.max_pool2d(
            _reflect_pad(eroded, pad),
            kernel_size=self.kernel_size,
            stride=1,
        )
        return (x - opened).clamp_min(0.0)


class MaxMedian(nn.Module):
    """Directional Max-Median background suppression filter.

    The background estimate is the maximum of the horizontal, vertical and
    two diagonal medians through each pixel. Bright-target saliency is the
    positive residual between the input and that estimate.
    """

    DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

    def __init__(self, window_size: int = 15):
        super().__init__()
        if window_size <= 0 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer")
        self.window_size = int(window_size)

    def _directional_median(self, padded: torch.Tensor, dy: int, dx: int):
        pad = self.window_size // 2
        height = padded.shape[-2] - 2 * pad
        width = padded.shape[-1] - 2 * pad
        samples = []
        for offset in range(-pad, pad + 1):
            y0 = pad + offset * dy
            x0 = pad + offset * dx
            samples.append(padded[:, :, y0 : y0 + height, x0 : x0 + width])
        return torch.stack(samples, dim=2).median(dim=2).values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_grayscale(x)
        pad = self.window_size // 2
        padded = _reflect_pad(x, pad)
        background = None
        for dy, dx in self.DIRECTIONS:
            median = self._directional_median(padded, dy, dx)
            background = median if background is None else torch.maximum(background, median)
        return (x - background).clamp_min(0.0)


class WSLCM(nn.Module):
    """Weighted Strengthened Local Contrast Measure.

    This follows Han et al., IEEE GRSL 2021, equations (1)-(11), with the
    user-specified scales. Each nested cell uses the mean of its nine largest
    pixels (K=9), and the output is the pixelwise maximum across scales.
    """

    DIRECTIONS = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )

    def __init__(
        self,
        scales=(3, 5, 7, 9),
        xi: float = 5.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        scales = tuple(int(scale) for scale in scales)
        if not scales or any(scale < 3 or scale % 2 == 0 for scale in scales):
            raise ValueError("WSLCM scales must be odd integers >= 3")
        if xi <= 0:
            raise ValueError("xi must be positive")
        self.scales = scales
        self.xi = float(xi)
        self.eps = float(eps)
        self.register_buffer("gaussian", GAUSSIAN_3X3.view(1, 1, 3, 3))

    @staticmethod
    def _nested_cell_statistics(x: torch.Tensor, scale: int):
        """Return top-nine means and means for center plus eight neighbors."""
        batch, _, height, width = x.shape
        half = scale // 2
        outer_pad = scale + half
        patches = F.unfold(
            _reflect_pad(x, outer_pad),
            kernel_size=scale,
            stride=1,
        )
        extended_h = height + 2 * scale
        extended_w = width + 2 * scale
        expected = extended_h * extended_w
        if patches.shape[-1] != expected:
            raise RuntimeError("Unexpected WSLCM unfold geometry")

        top_mean = patches.topk(k=9, dim=1, largest=True, sorted=False).values.mean(
            dim=1
        )
        cell_mean = patches.mean(dim=1)
        top_mean = top_mean.view(batch, extended_h, extended_w)
        cell_mean = cell_mean.view(batch, extended_h, extended_w)
        del patches

        def crop(field: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
            y0 = scale + dy * scale
            x0 = scale + dx * scale
            return field[:, y0 : y0 + height, x0 : x0 + width]

        top_cells = [crop(top_mean, 0, 0)]
        mean_cells = [crop(cell_mean, 0, 0)]
        for dy, dx in WSLCM.DIRECTIONS:
            top_cells.append(crop(top_mean, dy, dx))
            mean_cells.append(crop(cell_mean, dy, dx))
        return torch.stack(top_cells, dim=1), torch.stack(mean_cells, dim=1)

    def _single_scale(self, raw: torch.Tensor, gaussian: torch.Tensor, scale: int):
        top_cells, mean_cells = self._nested_cell_statistics(raw, scale)
        center_top = top_cells[:, 0]
        surround_top = top_cells[:, 1:]
        background = surround_top.amax(dim=1)

        difference = (gaussian[:, 0] - background).clamp_min(0.0)
        slcm = difference * gaussian[:, 0] / background.clamp_min(self.eps)

        iril = (top_cells - mean_cells).clamp_min(0.0)
        target_iril = iril[:, 0]
        surround_iril = iril[:, 1:]
        weight_target = target_iril
        weight_difference = (
            target_iril.unsqueeze(1) - surround_iril
        ).amin(dim=1).clamp_min(0.0)
        weight_background = surround_iril.std(dim=1, unbiased=True)
        weight = (
            weight_target
            * weight_difference
            / weight_background.clamp_min(self.xi)
        )
        return (weight * slcm).unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_grayscale(x)
        gaussian = F.conv2d(_reflect_pad(x, 1), self.gaussian, stride=1)
        saliency = torch.zeros_like(x)
        for scale in self.scales:
            saliency = torch.maximum(
                saliency,
                self._single_scale(x, gaussian, scale),
            )
        return saliency


def build_traditional_baseline(name: str) -> nn.Module:
    normalized = str(name).strip().lower().replace("-", "_")
    if normalized in {"top_hat", "tophat"}:
        return WhiteTopHat(kernel_size=9)
    if normalized == "wslcm":
        return WSLCM(scales=(3, 5, 7, 9), xi=5.0)
    if normalized in {"max_median", "maxmedian", "maxmed"}:
        return MaxMedian(window_size=15)
    raise ValueError(f"Unknown traditional baseline: {name}")
