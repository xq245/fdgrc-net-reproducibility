"""FDGRC-Net residual correction module.

This module is intentionally checkpoint-agnostic. A full FDGRC-Net inference
pipeline consists of:

1. A frozen base predictor, such as ConvLSTM60dBackbone.
2. A dynamic full-depth gradient mask from mask_generator.py.
3. This residual corrector and mask-gated residual application.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FDGRCResidualCorrector(nn.Module):
    """Full-depth gradient-guided residual corrector.

    Args:
        depth_m: 1-D physical depth vector in meters.
        hidden_channels: Width of the residual correction network.

    Inputs:
        pred_base: [B, D, H, W] base prediction.
        last_day_ssp: [B, D, H, W] most recent input sound-speed field.
        mask_depth_vector: [D] or [B, D] full-depth dynamic mask.
    """

    def __init__(self, depth_m, hidden_channels: int = 24):
        super().__init__()
        depth = torch.as_tensor(depth_m, dtype=torch.float32)
        if depth.ndim != 1:
            raise ValueError("depth_m must be a 1-D depth vector.")
        depth_norm = 2.0 * (depth - depth.min()) / torch.clamp(depth.max() - depth.min(), min=1e-6) - 1.0
        self.register_buffer("depth_m", depth)
        self.register_buffer("depth_channel", depth_norm.view(1, 1, -1, 1, 1))
        mid_channels = max(hidden_channels // 2, 8)
        self.net = nn.Sequential(
            nn.Conv3d(6, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4 if hidden_channels % 4 == 0 else 1, hidden_channels),
            nn.GELU(),
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4 if hidden_channels % 4 == 0 else 1, hidden_channels),
            nn.GELU(),
            nn.Conv3d(hidden_channels, mid_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(mid_channels, 1, kernel_size=1),
        )

    def forward(self, pred_base: torch.Tensor, last_day_ssp: torch.Tensor, mask_depth_vector: torch.Tensor) -> torch.Tensor:
        if pred_base.ndim != 4 or last_day_ssp.ndim != 4:
            raise ValueError("pred_base and last_day_ssp must be [B,D,H,W].")
        if pred_base.shape != last_day_ssp.shape:
            raise ValueError("pred_base and last_day_ssp must have identical shapes.")
        if mask_depth_vector.ndim == 1:
            mask_depth_vector = mask_depth_vector.view(1, -1)
        mask_depth_vector = mask_depth_vector.to(device=pred_base.device, dtype=pred_base.dtype)
        if mask_depth_vector.shape[1] != pred_base.shape[1]:
            raise ValueError("mask_depth_vector depth dimension does not match pred_base.")
        b, d, h, w = pred_base.shape
        grad_base = torch.zeros_like(pred_base)
        grad_base[:, 1:-1] = 0.5 * torch.abs(pred_base[:, 2:] - pred_base[:, :-2])
        grad_base[:, 0] = torch.abs(pred_base[:, 1] - pred_base[:, 0])
        grad_base[:, -1] = torch.abs(pred_base[:, -1] - pred_base[:, -2])
        depth_channel = self.depth_channel.to(pred_base.device).expand(b, -1, -1, h, w)
        mask_channel = mask_depth_vector.view(b, 1, d, 1, 1).expand(b, -1, -1, h, w)
        delta_base = pred_base - last_day_ssp
        features = torch.cat(
            [
                pred_base.unsqueeze(1),
                last_day_ssp.unsqueeze(1),
                delta_base.unsqueeze(1),
                grad_base.unsqueeze(1),
                depth_channel,
                mask_channel,
            ],
            dim=1,
        )
        return self.net(features).squeeze(1)

    def apply(self, pred_base: torch.Tensor, residual: torch.Tensor, mask_depth_vector: torch.Tensor) -> torch.Tensor:
        if mask_depth_vector.ndim == 1:
            mask_depth_vector = mask_depth_vector.view(1, -1)
        mask_depth_vector = mask_depth_vector.to(device=pred_base.device, dtype=pred_base.dtype)
        return pred_base + residual * mask_depth_vector.view(pred_base.shape[0], -1, 1, 1)


class FDGRCNet(nn.Module):
    """Convenience wrapper combining a base predictor with FDGRC correction."""

    def __init__(self, base_predictor: nn.Module, depth_m, hidden_channels: int = 24):
        super().__init__()
        self.base_predictor = base_predictor
        self.corrector = FDGRCResidualCorrector(depth_m, hidden_channels=hidden_channels)

    def forward(self, x: torch.Tensor, mask_depth_vector: torch.Tensor) -> torch.Tensor:
        base = self.base_predictor(x).squeeze(1)
        last_day = x[:, -1, 0]
        residual = self.corrector(base, last_day, mask_depth_vector)
        corrected = self.corrector.apply(base, residual, mask_depth_vector)
        return corrected.unsqueeze(1)

