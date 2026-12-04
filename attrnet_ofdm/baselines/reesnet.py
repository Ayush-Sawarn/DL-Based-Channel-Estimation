"""PyTorch ReEsNet for compact pilot-grid OFDM channel estimation.

The architecture follows Li et al.'s residual super-resolution network:
16-channel stem, four two-convolution residual blocks, a post-block
convolution and global feature skip, transposed-convolution upsampling,
and a two-channel output convolution. The paper does not specify the
transposed-convolution geometry. The CeBed reference uses an 11x11 kernel;
this port adapts padding/output_padding to produce the project's dimensions.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with an intervening ReLU and identity skip."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.relu(self.conv1(x)))


class ReEsNet(nn.Module):
    """Residual learning network that maps LS pilots to a full channel grid.

    Args:
        input_shape: Compact pilot image ``(pilot_frequency, pilot_time)``.
        output_shape: Full OFDM grid ``(subcarriers, OFDM_symbols)``.
        num_filters: Feature channels. Reference architecture uses 16.
        num_res_blocks: Number of two-convolution residual blocks. Reference
            architecture uses four.

    Inputs and outputs are real tensors in NCHW layout, with axis 1 holding
    real and imaginary components: ``[B, 2, Pf, Pt]`` to ``[B, 2, F, T]``.
    """

    def __init__(
        self,
        input_shape: Sequence[int],
        output_shape: Sequence[int] = (72, 14),
        *,
        num_filters: int = 16,
        num_res_blocks: int = 4,
    ) -> None:
        super().__init__()
        if len(input_shape) != 2 or len(output_shape) != 2:
            raise ValueError("input_shape and output_shape must each have two dimensions")
        pf, pt = (int(v) for v in input_shape)
        nf, nt = (int(v) for v in output_shape)
        if min(pf, pt, nf, nt, num_filters, num_res_blocks) <= 0:
            raise ValueError("All dimensions, num_filters, and num_res_blocks must be positive")
        self.input_shape = (pf, pt)
        self.output_shape = (nf, nt)
        self.num_filters = int(num_filters)
        self.num_res_blocks = int(num_res_blocks)
        # The 4 pilot-bearing symbols do not evenly divide the 14-symbol
        # output. Use ceil stride and the smallest legal output padding to
        # produce the requested dimensions with one transposed convolution.
        self.upsample_stride = (math.ceil(nf / pf), math.ceil(nt / pt))
        kernel_size, padding = 11, 5
        base_shape = tuple(
            (in_size - 1) * stride - 2 * padding + kernel_size
            for in_size, stride in zip(self.input_shape, self.upsample_stride)
        )
        self.upsample_output_padding = tuple(
            out_size - base_size for out_size, base_size in zip(self.output_shape, base_shape)
        )
        if any(
            pad < 0 or pad >= stride
            for pad, stride in zip(self.upsample_output_padding, self.upsample_stride)
        ):
            raise ValueError(
                "This pilot/output geometry cannot be produced by the adapted "
                f"transposed convolution: input={self.input_shape}, output={self.output_shape}"
            )

        self.input_conv = nn.Conv2d(2, num_filters, kernel_size=3, padding=1)
        self.residual_blocks = nn.Sequential(
            *(ResidualBlock(num_filters) for _ in range(num_res_blocks))
        )
        self.post_blocks_conv = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.upsampling = nn.ConvTranspose2d(
            num_filters,
            num_filters,
            kernel_size=11,
            stride=self.upsample_stride,
            padding=5,
            output_padding=self.upsample_output_padding,
        )
        self.output_conv = nn.Conv2d(num_filters, 2, kernel_size=3, padding=1)

    def forward(self, pilot_grid: torch.Tensor) -> torch.Tensor:
        if pilot_grid.ndim != 4 or pilot_grid.shape[1] != 2:
            raise ValueError(f"Expected pilot input [B,2,Pf,Pt], received {tuple(pilot_grid.shape)}")
        if tuple(pilot_grid.shape[-2:]) != self.input_shape:
            raise ValueError(
                f"Model expects pilot grid {self.input_shape}, received {tuple(pilot_grid.shape[-2:])}"
            )
        features = self.input_conv(pilot_grid)
        residual = self.residual_blocks(features)
        residual = self.post_blocks_conv(residual)
        features = features + residual
        estimate = self.output_conv(self.upsampling(features))
        if tuple(estimate.shape[-2:]) != self.output_shape:
            raise RuntimeError(
                f"ReEsNet produced {tuple(estimate.shape[-2:])}, expected {self.output_shape}"
            )
        return estimate


def parameter_count(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
