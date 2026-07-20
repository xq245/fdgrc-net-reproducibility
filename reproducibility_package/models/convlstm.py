"""Minimal 3-D ConvLSTM backbone used for sound-speed prediction.

Input shape:
    x: [batch, time, channels=2, depth, latitude, longitude]

The first channel is the normalized sound-speed field and the second channel is
an ocean-valid mask. The model predicts the next-day normalized sound-speed
field with shape [batch, 1, depth, latitude, longitude].
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLSTM3DCell(nn.Module):
    """Single 3-D ConvLSTM cell."""

    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = int(hidden_channels)
        self.gates = nn.Conv3d(
            input_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h, c = state
        gates = self.gates(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, chunks=4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTM3DStack(nn.Module):
    """Stack of 3-D ConvLSTM cells."""

    def __init__(self, input_channels: int, hidden_channels: int, num_layers: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.cells = nn.ModuleList()
        for layer_idx in range(int(num_layers)):
            in_ch = input_channels if layer_idx == 0 else hidden_channels
            self.cells.append(ConvLSTM3DCell(in_ch, hidden_channels, kernel_size))

    def init_states(self, batch_size: int, spatial_shape: tuple[int, int, int], device, dtype):
        d, h, w = spatial_shape
        states = []
        for _ in self.cells:
            h0 = torch.zeros(batch_size, self.hidden_channels, d, h, w, device=device, dtype=dtype)
            c0 = torch.zeros_like(h0)
            states.append((h0, c0))
        return states

    def step(self, x: torch.Tensor, states: list[tuple[torch.Tensor, torch.Tensor]]):
        next_states = []
        layer_input = x
        for cell, state in zip(self.cells, states):
            h, c = cell(layer_input, state)
            next_states.append((h, c))
            layer_input = h
        return next_states


class ConvLSTM60dBackbone(nn.Module):
    """ConvLSTM-60d next-day sound-speed predictor."""

    def __init__(
        self,
        output_shape: tuple[int, int, int] = (40, 49, 49),
        encoder_channels: int = 16,
        hidden_channels: int = 16,
        num_layers: int = 1,
        kernel_size: int = 3,
        detach_interval: int = 30,
    ):
        super().__init__()
        self.output_shape = tuple(output_shape)
        self.detach_interval = int(detach_interval)
        self.encoder = nn.Sequential(
            nn.Conv3d(2, encoder_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4 if encoder_channels % 4 == 0 else 1, encoder_channels),
            nn.GELU(),
            nn.Conv3d(encoder_channels, hidden_channels, kernel_size=3, stride=(2, 2, 2), padding=1),
            nn.GroupNorm(4 if hidden_channels % 4 == 0 else 1, hidden_channels),
            nn.GELU(),
        )
        self.temporal = ConvLSTM3DStack(hidden_channels, hidden_channels, num_layers, kernel_size)
        self.decoder = nn.Sequential(
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_channels, max(hidden_channels // 2, 4), kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(max(hidden_channels // 2, 4), 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 6:
            raise ValueError(f"Expected [B,T,2,D,H,W], got {tuple(x.shape)}")
        batch_size, steps, channels, d, h, w = x.shape
        if channels != 2:
            raise ValueError("The channel dimension must contain [sound_speed, valid_mask].")
        last_sound = x[:, -1, :1]
        states = None
        for step in range(steps):
            encoded = self.encoder(x[:, step])
            if states is None:
                states = self.temporal.init_states(batch_size, encoded.shape[-3:], encoded.device, encoded.dtype)
            states = self.temporal.step(encoded, states)
            if self.detach_interval > 0 and (step + 1) % self.detach_interval == 0 and step + 1 < steps:
                states = [(h_state.detach(), c_state.detach()) for h_state, c_state in states]
        hidden = states[-1][0]
        delta = self.decoder(hidden)
        delta = F.interpolate(delta, size=(d, h, w), mode="trilinear", align_corners=False)
        return last_sound + delta

