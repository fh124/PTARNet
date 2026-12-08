"""Fast CMES from PTARNet, independent of the detector and dataset.

Provide current/previous feature maps [B, C, H, W] and the corresponding
four-channel, pixel-unshuffled grayscale maps [B, 4, H, W]. The default
radius of 3 searches 49 integer (dy, dx) shifts on the feature grid using
zero padding. Supply consecutive frames; the caller handles first-frame
initialization. The result contains the suppressed residual and optional
diagnostics as named fields.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F


def shift2d_zero(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    if dy == 0 and dx == 0:
        return x
    b, c, h, w = x.shape
    out = x.new_zeros((b, c, h, w))
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        out[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = x[:, :, src_y0:src_y1, src_x0:src_x1]
    return out


def global_integer_dirs(radius: int = 1):
    radius = int(radius)
    if radius < 0:
        raise ValueError("radius must be non-negative.")
    return tuple(
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
    )


def select_global_integer_shift(
    score_current: torch.Tensor,
    score_previous: torch.Tensor,
    radius: int = 1,
):
    if score_current.shape != score_previous.shape or score_current.dim() != 4:
        raise ValueError(
            "select_global_integer_shift expects matching [B,C,H,W] tensors."
        )
    scores = []
    for dy, dx in global_integer_dirs(radius):
        shifted = shift2d_zero(score_previous, dy, dx)
        scores.append(
            (score_current - shifted).abs().mean(dim=(1, 2, 3))
        )
    scores = torch.stack(scores, dim=1)
    return torch.argmin(scores, dim=1), scores


def integer_shift_base_index(
    height: int,
    width: int,
    device,
    radius: int = 1,
) -> torch.Tensor:
    radius = int(radius)
    if radius < 0:
        raise ValueError("radius must be non-negative.")
    padded_width = width + 2 * radius
    rows = torch.arange(height, device=device, dtype=torch.long) + radius
    columns = torch.arange(width, device=device, dtype=torch.long) + radius
    return rows[:, None] * padded_width + columns[None, :]


def apply_selected_integer_shift(
    feature: torch.Tensor,
    direction_index: torch.Tensor,
    base_index: torch.Tensor = None,
    radius: int = 1,
) -> torch.Tensor:
    if feature.dim() != 4:
        raise ValueError("apply_selected_integer_shift expects feature [B,C,H,W].")
    if direction_index.shape != (feature.shape[0],):
        raise ValueError(
            "direction_index must have shape [B], got "
            f"{tuple(direction_index.shape)} for batch {feature.shape[0]}."
        )
    if direction_index.dtype != torch.long:
        raise ValueError("direction_index must use torch.long dtype.")
    radius = int(radius)
    if radius < 0:
        raise ValueError("radius must be non-negative.")
    batch, channels, height, width = feature.shape
    if base_index is None:
        base_index = integer_shift_base_index(
            height,
            width,
            feature.device,
            radius=radius,
        )
    if base_index.shape != (height, width) or base_index.device != feature.device:
        raise ValueError("base_index shape or device does not match feature.")

    side = 2 * radius + 1
    padded_width = width + 2 * radius
    dy = torch.div(direction_index, side, rounding_mode="floor") - radius
    dx = torch.remainder(direction_index, side) - radius
    linear_offset = -dy * padded_width - dx
    selected_index = (
        base_index.unsqueeze(0) + linear_offset.view(batch, 1, 1)
    ).reshape(batch, 1, height * width)
    selected_index = selected_index.expand(-1, channels, -1)
    padded = F.pad(
        feature,
        (radius, radius, radius, radius),
        mode="constant",
        value=0.0,
    )
    shifted = torch.gather(
        padded.flatten(2),
        dim=2,
        index=selected_index,
    )
    return shifted.reshape(batch, channels, height, width)


class CMESResult(NamedTuple):
    suppressed_difference: torch.Tensor
    compensated_abs: torch.Tensor
    explainability: torch.Tensor
    suppression_scale: torch.Tensor
    direction_index: torch.Tensor
    direction_scores: torch.Tensor
    shifted_previous: torch.Tensor


def fast_cmes(
    feature_current: torch.Tensor,
    feature_previous: torch.Tensor,
    patch_current: torch.Tensor,
    patch_previous: torch.Tensor,
    *,
    radius: int = 3,
    alpha: float = 2.0,
    eps: float = 1e-6,
    base_index: torch.Tensor = None,
) -> CMESResult:
    """Suppress raw feature differences explained by a shared background shift."""
    if feature_current.ndim != 4 or feature_previous.shape != feature_current.shape:
        raise ValueError("Expected matching feature tensors [B, C, H, W].")
    batch, _, height, width = feature_current.shape
    patch_shape = (batch, 4, height, width)
    if patch_current.shape != patch_shape or patch_previous.shape != patch_shape:
        raise ValueError("Expected aligned pixel-unshuffled tensors [B, 4, H, W].")
    if eps <= 0 or alpha < 0:
        raise ValueError("eps must be positive and alpha must be nonnegative.")

    direction_index, direction_scores = select_global_integer_shift(
        patch_current, patch_previous, radius=radius,
    )
    shifted_previous = apply_selected_integer_shift(
        feature_previous, direction_index, base_index=base_index, radius=radius,
    )
    raw_difference = feature_current - feature_previous
    compensated_abs = (feature_current - shifted_previous).abs()
    raw_abs = raw_difference.abs()
    explainability = torch.clamp(
        (raw_abs - compensated_abs) / (raw_abs + eps), min=0.0, max=1.0,
    )
    suppression_scale = torch.exp(-alpha * explainability.square())
    return CMESResult(
        raw_difference * suppression_scale,
        compensated_abs,
        explainability,
        suppression_scale,
        direction_index,
        direction_scores,
        shifted_previous,
    )
