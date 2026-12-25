from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from deltavram.pipeline.config import ModelConfig
from deltavram.pipeline.manifest import ModelManifest, compute_file_sha256


class DenseMLP(nn.Module):
    """Reference dense-vector MLP compatible with FP32 training, FP16, and sub-1-bit hidden layers."""

    def __init__(self, feature_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.fc1: nn.Module = nn.Linear(feature_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2: nn.Module = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.fc1, "weight") and isinstance(self.fc1.weight, torch.Tensor):
            x = x.to(dtype=self.fc1.weight.dtype)
        else:
            x = x.to(dtype=torch.float16)
        h = self.act(self.fc1(x))
        if hasattr(self.fc2, "weight") and isinstance(self.fc2.weight, torch.Tensor):
            h = h.to(dtype=self.fc2.weight.dtype)
        else:
            h = h.to(dtype=torch.float16)
        return self.fc2(h)


def build_model(model_cfg: ModelConfig, feature_dim: int) -> nn.Module:
    arch = model_cfg.architecture.strip()
    if arch.lower() == "mlp":
        return DenseMLP(
            feature_dim=feature_dim,
            hidden_dim=model_cfg.hidden_dim,
            output_dim=model_cfg.output_dim,
        )

    if ":" not in arch:
        raise ValueError(
            f"Unsupported model.architecture={arch!r}. Use 'mlp' or 'package.module:factory_fn'."
        )
    mod_name, attr_name = arch.split(":", 1)
    module = importlib.import_module(mod_name)
    factory = getattr(module, attr_name)
    model = factory(
        feature_dim=feature_dim,
        hidden_dim=model_cfg.hidden_dim,
        output_dim=model_cfg.output_dim,
    )
    if not isinstance(model, nn.Module):
        raise TypeError(f"Model factory {arch!r} must return an nn.Module, got {type(model).__name__}.")
    return model


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent: nn.Module = root
    for part in parts[:-1]:
        if isinstance(parent, (nn.ModuleList, nn.Sequential)) and part.isdigit():
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)
    leaf = parts[-1]
    if isinstance(parent, (nn.ModuleList, nn.Sequential)) and leaf.isdigit():
        parent[int(leaf)] = new_module
    else:
        setattr(parent, leaf, new_module)


def _is_subbit_eligible(layer: nn.Linear) -> bool:
    return (
        layer.in_features >= 32
        and layer.out_features >= 32
        and layer.in_features % 32 == 0
        and layer.out_features % 32 == 0
    )


def compress_model_subbit(
    model: nn.Module,
    *,
    rank: int,
    subbit_mode: str = "nanoquant",
) -> tuple[nn.Module, dict[str, dict[str, Any]]]:
    """
    Replace eligible dense nn.Linear layers (dims >= 32 and multiples of 32) with
    subbit-runtime FactorizedBinaryLinear via SVD, keeping small heads in FP16.
    """
    try:
        from subbit.layers import FactorizedBinaryLinear
    except ImportError as exc:
        raise RuntimeError(
            "model.compression='subbit' requires 'subbit-runtime' to be installed."
        ) from exc

    compressed_meta: dict[str, dict[str, Any]] = {}
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and _is_subbit_eligible(module)
    ]
    if not targets:
        raise ValueError(
            "No nn.Linear layers were eligible for subbit compression "
            "(requires in_features and out_features >= 32 and divisible by 32)."
        )

    for name, linear in targets:
        packed = FactorizedBinaryLinear.from_dense_svd(linear, rank=rank, mode=subbit_mode)
        _set_submodule(model, name, packed)
        compressed_meta[name] = {
            "in_features": int(packed.in_features),
            "out_features": int(packed.out_features),
            "rank": int(packed.rank),
            "mode": str(packed.mode),
            "bias": packed.bias is not None,
        }

    # Cast remaining uncompressed layers (e.g., scalar output head) to FP16
    for _, module in model.named_modules():
        if isinstance(module, nn.Linear):
            module.to(dtype=torch.float16)

    model.eval()
    return model, compressed_meta


def save_model_safetensors(model: nn.Module, path: str | Path) -> tuple[Path, str]:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")

    tensors = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in model.state_dict().items()
    }
    save_file(tensors, str(tmp_path))
    os.replace(tmp_path, dest)
    return dest, compute_file_sha256(dest)


def load_model_from_manifest(
    manifest: ModelManifest,
    model_path: str | Path,
    device: str | torch.device,
) -> nn.Module:
    target_device = torch.device(device)
    model_cfg = ModelConfig(
        architecture=manifest.architecture,
        hidden_dim=manifest.hidden_dim,
        output_dim=manifest.output_dim,
        compression=manifest.compression,
        rank=manifest.rank,
    )
    model = build_model(model_cfg, feature_dim=manifest.feature_dim)

    compressed_layers: dict[str, dict[str, Any]] = dict(manifest.extra.get("compressed_layers", {}))
    if manifest.compression == "subbit" and compressed_layers:
        try:
            from subbit.layers import FactorizedBinaryLinear
        except ImportError as exc:
            raise RuntimeError(
                "Manifest requires 'subbit-runtime' to load compressed FactorizedBinaryLinear weights."
            ) from exc

        for name, meta in compressed_layers.items():
            packed = FactorizedBinaryLinear(
                in_features=int(meta["in_features"]),
                out_features=int(meta["out_features"]),
                rank=int(meta["rank"]),
                mode=str(meta["mode"]),
                bias=bool(meta["bias"]),
                device=str(target_device),
                init_random=False,
            )
            _set_submodule(model, name, packed)

    state = load_file(str(model_path), device=str(target_device))

    # Move all submodules (including LayerNorm, BatchNorm, and buffers) to target_device
    # and match each tensor's dtype to the verified safetensors artifact before strict load.
    model.to(device=target_device)
    for name, param in model.named_parameters():
        if name in state and param.dtype != state[name].dtype:
            param.data = param.data.to(device=target_device, dtype=state[name].dtype)
    for name, buf in model.named_buffers():
        if buf is not None and name in state and buf.dtype != state[name].dtype:
            buf.data = buf.data.to(device=target_device, dtype=state[name].dtype)

    model.load_state_dict(state, strict=True)
    model.eval()
    return model
