from __future__ import annotations

import math

import torch
from torch import nn


class HybridFeatureEmbedding(nn.Module):
    def __init__(self, input_dim: int, fourier_dim: int = 8, taylor_order: int = 3) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.fourier_dim = fourier_dim
        self.taylor_order = taylor_order

        self.sin_scale = nn.Parameter(torch.ones(input_dim, fourier_dim))
        self.cos_scale = nn.Parameter(torch.ones(input_dim, fourier_dim))
        self.sin_freq = nn.Parameter(torch.randn(input_dim, fourier_dim))
        self.cos_freq = nn.Parameter(torch.randn(input_dim, fourier_dim))
        self.sin_phase = nn.Parameter(torch.zeros(input_dim, fourier_dim))
        self.cos_phase = nn.Parameter(torch.zeros(input_dim, fourier_dim))
        self.poly_scale = nn.Parameter(torch.ones(input_dim, taylor_order))

    @property
    def output_dim(self) -> int:
        return self.input_dim * (2 * self.fourier_dim + self.taylor_order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coords = x.unsqueeze(-1)
        sin_features = self.sin_scale * torch.sin(2.0 * math.pi * (coords * self.sin_freq + self.sin_phase))
        cos_features = self.cos_scale * torch.cos(2.0 * math.pi * (coords * self.cos_freq + self.cos_phase))

        poly_terms = []
        for order in range(1, self.taylor_order + 1):
            scale = self.poly_scale[:, order - 1].view(1, self.input_dim)
            poly_terms.append(scale * torch.pow(x, order))
        poly_features = torch.stack(poly_terms, dim=-1)

        return torch.cat(
            [
                sin_features.reshape(x.shape[0], -1),
                cos_features.reshape(x.shape[0], -1),
                poly_features.reshape(x.shape[0], -1),
            ],
            dim=1,
        )
