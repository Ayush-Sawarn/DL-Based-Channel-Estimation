"""ChannelNet's interpolated-image SRCNN -> DnCNN channel estimator.

The architecture follows Soltani et al. and the public Keras reference:
RBF interpolation of sparse LS pilots, a three-layer SRCNN super-resolution
stage, then a 20-layer residual DnCNN restoration stage. Real and imaginary
components are processed as separate grayscale images and recombined at output.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from scipy.interpolate import Rbf
from torch import nn


class SRCNN(nn.Module):
    """Three-layer SRCNN: 9x9/64, 1x1/32, and 5x5/1 convolutions."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class DnCNN(nn.Module):
    """20-layer residual noise-prediction DnCNN for one-channel images."""

    def __init__(self, depth: int = 20, features: int = 64) -> None:
        super().__init__()
        if depth != 20:
            raise ValueError("The reference ChannelNet DnCNN uses 20 convolutional layers")
        layers: list[nn.Module] = [nn.Conv2d(1, features, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(18):
            layers.extend([
                nn.Conv2d(features, features, 3, padding=1),
                nn.BatchNorm2d(features, eps=1e-3),
                nn.ReLU(inplace=True),
            ])
        layers.append(nn.Conv2d(features, 1, 3, padding=1))
        self.noise_estimator = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.noise_estimator(x)


def rbf_interpolation_matrix(
    pilot_coords: Sequence[Sequence[int]], output_shape: tuple[int, int] = (72, 14)
) -> np.ndarray:
    """Build the exact linear map induced by the reference Gaussian RBF.

    The source code fits a Gaussian RBF independently for every image and
    component. RBF interpolation is linear in the observed values, so fitting
    one basis response per pilot gives an equivalent fixed matrix and avoids
    thousands of repeated SciPy solves during training.
    """
    coords = np.asarray(pilot_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0:
        raise ValueError("pilot_coords must be a non-empty [N,2] array of (frequency,time) pairs")
    nf, nt = output_shape
    grid_f, grid_t = np.meshgrid(np.arange(nf), np.arange(nt), indexing="ij")
    points = np.eye(len(coords), dtype=np.float64)
    matrix = np.empty((nf * nt, len(coords)), dtype=np.float64)
    for index in range(len(coords)):
        interpolator = Rbf(coords[:, 0], coords[:, 1], points[:, index], function="gaussian")
        matrix[:, index] = np.asarray(interpolator(grid_f, grid_t)).reshape(-1)
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Gaussian RBF pilot interpolation produced non-finite weights")
    return matrix.astype(np.float32)


class ChannelNet(nn.Module):
    """Full estimator accepting compact LS pilots and returning complex channel RI.

    Input: ``[B,2,Pf,Pt]`` compact LS pilots.
    Output: ``[B,2,72,14]`` full-grid estimate.
    """

    def __init__(
        self,
        pilot_coords: Sequence[Sequence[int]],
        input_shape: Sequence[int],
        output_shape: Sequence[int] = (72, 14),
    ) -> None:
        super().__init__()
        self.input_shape = tuple(int(v) for v in input_shape)
        self.output_shape = tuple(int(v) for v in output_shape)
        self.pilot_coords = np.asarray(pilot_coords, dtype=np.int64)
        if self.pilot_coords.shape != (self.input_shape[0] * self.input_shape[1], 2):
            raise ValueError("pilot coordinate count must equal Pf * Pt in the compact LS grid")
        if self.output_shape != (72, 14):
            raise ValueError("This ChannelNet adaptation expects a 72x14 target grid")
        matrix = rbf_interpolation_matrix(self.pilot_coords, self.output_shape)
        self.register_buffer("rbf_weights", torch.from_numpy(matrix), persistent=True)
        self.srcnn = SRCNN()
        self.dncnn = DnCNN()

    def interpolate(self, compact_ls: torch.Tensor) -> torch.Tensor:
        if compact_ls.ndim != 4 or compact_ls.shape[1] != 2:
            raise ValueError(f"Expected compact LS input [B,2,Pf,Pt], got {tuple(compact_ls.shape)}")
        if tuple(compact_ls.shape[-2:]) != self.input_shape:
            raise ValueError(f"Expected pilot grid {self.input_shape}, got {tuple(compact_ls.shape[-2:])}")
        batch = compact_ls.shape[0]
        values = compact_ls.reshape(batch, 2, -1)
        upsampled = torch.einsum("bcn,gn->bcg", values, self.rbf_weights)
        return upsampled.reshape(batch, 2, *self.output_shape)

    def scalar_images(self, complex_ri: torch.Tensor) -> torch.Tensor:
        return complex_ri.reshape(-1, 1, *self.output_shape)

    def forward(self, compact_ls: torch.Tensor) -> torch.Tensor:
        batch = compact_ls.shape[0]
        interpolated = self.scalar_images(self.interpolate(compact_ls))
        restored = self.dncnn(self.srcnn(interpolated))
        return restored.reshape(batch, 2, *self.output_shape)


def parameter_count(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
