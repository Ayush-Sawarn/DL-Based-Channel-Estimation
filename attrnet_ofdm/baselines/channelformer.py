"""Offline Channelformer port for compact rectangular OFDM pilot grids.

The implementation follows the attention encoder, convolutional pre-network,
residual convolutional decoder, and shared sequence expansion described by
Luan and Thompson. The project's pilot-time count determines the attention
head count; the full-grid sequence expansion maps to 72 x 14.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class SequenceLayerNorm(nn.Module):
    """Layer normalization over sequence positions, shared over other axes."""

    def __init__(self, sequence_length: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(sequence_length))
        self.bias = nn.Parameter(torch.zeros(sequence_length))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=2, keepdim=True)
        variance = (x - mean).square().mean(dim=2, keepdim=True)
        normalized = (x - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight.view(1, 1, -1, 1) + self.bias.view(1, 1, -1, 1)


class AttentionPreprocessor(nn.Module):
    """Channel-former attention followed by its convolutional pre-network."""

    def __init__(self, sequence_length: int, num_heads: int, encoder_features: int) -> None:
        super().__init__()
        if sequence_length % num_heads:
            raise ValueError("Pilot count must be divisible by the number of attention heads")
        self.sequence_length = sequence_length
        self.num_heads = num_heads
        self.head_length = sequence_length // num_heads
        self.qkv = nn.Linear(sequence_length, 3 * sequence_length)
        self.attention_projection = nn.Linear(sequence_length, sequence_length)
        self.attention_norm = SequenceLayerNorm(sequence_length)
        # MATLAB's even-kernel "same" convention pads the lower/right sides.
        self.pre_pad = nn.ZeroPad2d((0, 1, 0, 1))
        self.pre_conv1 = nn.Conv2d(1, encoder_features, kernel_size=2)
        self.pre_conv2 = nn.Conv2d(encoder_features, 1, kernel_size=2)
        self.pre_norm = SequenceLayerNorm(sequence_length)

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        # Official implementation applies FC projections along the flattened
        # pilot-sequence axis, separately to real and imaginary components.
        projected = self.qkv(x.transpose(1, 2)).reshape(
            x.shape[0], 2, 3, self.num_heads, self.head_length
        )
        projected = projected.permute(2, 0, 3, 4, 1)  # [QKV, B, heads, seq/head, RI]
        query, key, value = projected.unbind(dim=0)

        # The reference MATLAB code forms K^T Q and applies softmax over its
        # first matrix axis, then mixes the two RI components of V.
        scores = torch.matmul(key.transpose(-2, -1), query) / (self.head_length ** 0.5)
        weights = torch.softmax(scores, dim=-2)
        attended = torch.matmul(value, weights)
        attended = attended.permute(0, 2, 1, 3).reshape(x.shape[0], self.sequence_length, 2)
        projected = self.attention_projection(attended.transpose(1, 2)).transpose(1, 2)
        return projected

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, pilot_count, 2]
        x_image = x.unsqueeze(1)  # [B, 1, pilot_count, 2]
        attended = self._attention(x)
        attended_image = attended.unsqueeze(1)
        normalized = self.attention_norm(x_image + attended_image)
        pre = self.pre_conv2(self.pre_pad(F.gelu(self.pre_conv1(self.pre_pad(normalized)), approximate="tanh")))
        return self.pre_norm(normalized + pre)


class ResidualDecoderBlock(nn.Module):
    def __init__(self, features: int, sequence_length: int, kernel_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(features, features, kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(features, features, kernel_size, padding=padding)
        self.norm = SequenceLayerNorm(sequence_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv2(F.relu(self.conv1(x)))
        return self.norm(x + residual)


class Channelformer(nn.Module):
    """Offline estimator mapping compact LS pilots to the complete channel.

    Input ``[B,2,Pf,Pt]``; output ``[B,2,72,14]``. Pilots are flattened
    time-column first so each attention head receives one pilot-time column.
    """

    def __init__(
        self,
        input_shape: Sequence[int],
        output_shape: Sequence[int] = (72, 14),
        num_heads: int | None = None,
        encoder_features: int = 5,
        decoder_features: int = 12,
        num_res_blocks: int = 3,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        if len(input_shape) != 2 or len(output_shape) != 2:
            raise ValueError("input_shape and output_shape must each have two dimensions")
        pf, pt = (int(v) for v in input_shape)
        nf, nt = (int(v) for v in output_shape)
        if (nf, nt) != (72, 14):
            raise ValueError("This Channelformer adaptation expects a 72x14 output grid")
        if min(pf, pt, encoder_features, decoder_features, num_res_blocks) <= 0:
            raise ValueError("Model dimensions and layer counts must be positive")
        if kernel_size <= 0 or kernel_size % 2 != 1:
            raise ValueError("Decoder kernel_size must be a positive odd number")
        self.input_shape = (pf, pt)
        self.output_shape = (nf, nt)
        self.sequence_length = pf * pt
        self.num_heads = int(num_heads or pt)
        if self.sequence_length % self.num_heads:
            raise ValueError("Pilot count must be divisible by num_heads")

        self.encoder = AttentionPreprocessor(self.sequence_length, self.num_heads, encoder_features)
        self.decoder_input = nn.Conv2d(1, decoder_features, kernel_size, padding=kernel_size // 2)
        self.decoder_blocks = nn.Sequential(*(
            ResidualDecoderBlock(decoder_features, self.sequence_length, kernel_size)
            for _ in range(num_res_blocks)
        ))
        # The paper's FC expansion is shared across decoder feature maps.
        self.sequence_upsample = nn.Linear(self.sequence_length, nf * nt)
        self.output_conv = nn.Conv2d(decoder_features, 1, kernel_size, padding=kernel_size // 2)

    def forward(self, compact_ls: torch.Tensor) -> torch.Tensor:
        if compact_ls.ndim != 4 or compact_ls.shape[1] != 2:
            raise ValueError(f"Expected [B,2,Pf,Pt] pilot input, got {tuple(compact_ls.shape)}")
        if tuple(compact_ls.shape[-2:]) != self.input_shape:
            raise ValueError(f"Expected pilot grid {self.input_shape}, got {tuple(compact_ls.shape[-2:])}")

        batch = compact_ls.shape[0]
        # MATLAB's column-major flattening groups each pilot-time column's
        # frequency pilots together; preserve that order for head splitting.
        sequence = compact_ls.permute(0, 3, 2, 1).reshape(batch, self.sequence_length, 2)
        encoded = self.encoder(sequence)
        decoded = self.decoder_blocks(self.decoder_input(encoded))
        resized = self.sequence_upsample(decoded.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
        estimate = self.output_conv(resized).squeeze(1)  # [B, 1008, 2]
        return estimate.reshape(batch, self.output_shape[1], self.output_shape[0], 2).permute(0, 3, 2, 1)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
