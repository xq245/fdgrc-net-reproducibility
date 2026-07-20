"""Dynamic full-depth temperature-gradient mask generation."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch


def interval_gradients(profile: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    """Map absolute interval gradients back to the original depth levels."""
    profile = np.asarray(profile, dtype=np.float32).reshape(-1)
    depth = np.asarray(depth_m, dtype=np.float32).reshape(-1)
    if profile.shape[0] != depth.shape[0]:
        raise ValueError("profile and depth_m must have the same length.")
    dz = np.diff(depth)
    if np.any(dz <= 0):
        raise ValueError("depth_m must be strictly increasing.")
    interval = np.abs(np.diff(profile) / dz)
    level_grad = np.empty_like(profile, dtype=np.float32)
    level_grad[0] = interval[0]
    level_grad[-1] = interval[-1]
    if profile.shape[0] > 2:
        level_grad[1:-1] = 0.5 * (interval[:-1] + interval[1:])
    return level_grad


def gaussian_smooth_1d(values: np.ndarray, sigma_levels: float = 1.0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if sigma_levels <= 0:
        return values
    radius = max(1, int(math.ceil(3.0 * float(sigma_levels))))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / float(sigma_levels)) ** 2)
    kernel /= max(float(kernel.sum()), 1e-8)
    return np.convolve(values, kernel, mode="same").astype(np.float32)


def dynamic_full_depth_gradient_mask(
    previous_temperature,
    depth_m,
    search_min_m: float | None = None,
    search_max_m: float | None = None,
    tau: float = 0.4,
    gamma: float = 1.0,
    smoothing_sigma_levels: float = 1.0,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Create the full-depth FDGRC dynamic mask.

    Args:
        previous_temperature: Either a 1-D regional mean temperature profile
            [D], or a 3-D temperature field [D,H,W]. If 3-D, the horizontal
            mean profile is computed with nanmean.
        depth_m: 1-D physical depth vector in meters.
        search_min_m/search_max_m: Normalization range. If omitted, all depth
            levels are used.
        tau: Soft-mask threshold. Values are scaled as grad / tau.
        gamma: Optional exponent applied after tau scaling.
        smoothing_sigma_levels: Gaussian smoothing width in depth-level units.

    Returns:
        torch.FloatTensor with shape [D] and values in [0, 1].
    """
    depth = np.asarray(depth_m, dtype=np.float32).reshape(-1)
    temp = np.asarray(previous_temperature, dtype=np.float32)
    if temp.ndim == 3:
        profile = np.nanmean(temp, axis=(1, 2))
    elif temp.ndim == 1:
        profile = temp
    else:
        raise ValueError("previous_temperature must be [D] or [D,H,W].")
    grad = interval_gradients(profile, depth)
    grad = gaussian_smooth_1d(grad, smoothing_sigma_levels)
    lo = float(np.min(depth) if search_min_m is None else search_min_m)
    hi = float(np.max(depth) if search_max_m is None else search_max_m)
    search = (depth >= lo) & (depth <= hi)
    if not np.any(search):
        raise ValueError("The normalization range selects no depth levels.")
    peak = float(np.nanmax(grad[search])) if np.any(np.isfinite(grad[search])) else 0.0
    if not math.isfinite(peak) or peak <= 0:
        mask = np.zeros_like(depth, dtype=np.float32)
    else:
        normalized = grad / max(peak, epsilon)
        normalized[~search] = 0.0
        mask = np.clip(normalized / max(float(tau), epsilon), 0.0, 1.0) ** float(gamma)
    mask[~np.isfinite(mask)] = 0.0
    return torch.as_tensor(np.clip(mask, 0.0, 1.0).astype(np.float32))


def dynamic_full_depth_gradient_mask_batch(previous_temperatures: Iterable[np.ndarray], depth_m, **kwargs) -> torch.Tensor:
    masks = [dynamic_full_depth_gradient_mask(temp, depth_m, **kwargs).numpy() for temp in previous_temperatures]
    return torch.as_tensor(np.stack(masks, axis=0), dtype=torch.float32)

