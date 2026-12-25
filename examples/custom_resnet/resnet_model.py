from __future__ import annotations

import torch
import torch.nn as nn


def _match_layer_dtype(x: torch.Tensor, layer: nn.Module) -> torch.Tensor:
    """Align activation dtype to dense/norm weights, or FP16 for packed subbit layers."""
    weight = getattr(layer, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.is_floating_point():
        return x.to(dtype=weight.dtype)
    return x.to(dtype=torch.float16)


class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block compatible with FP32 training, FP16, and subbit linear layers."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1: nn.Module = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2: nn.Module = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(_match_layer_dtype(x, self.norm))
        h = self.act(self.fc1(_match_layer_dtype(h, self.fc1)))
        h = self.fc2(_match_layer_dtype(h, self.fc2))
        return x.to(dtype=h.dtype) + h


class TabularResNet(nn.Module):
    """Reference custom PyTorch architecture for deltavram pipelines."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.in_proj: nn.Module = nn.Linear(feature_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head: nn.Module = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(_match_layer_dtype(x, self.in_proj))
        for block in self.blocks:
            h = block(h)
        h = self.out_norm(_match_layer_dtype(h, self.out_norm))
        return self.head(_match_layer_dtype(h, self.head))


def build_tabular_resnet(
    *,
    feature_dim: int,
    hidden_dim: int,
    output_dim: int,
) -> nn.Module:
    """Factory referenced in pipeline.yaml via `resnet_model:build_tabular_resnet`."""
    return TabularResNet(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        num_blocks=2,
    )
