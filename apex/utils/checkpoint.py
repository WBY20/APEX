"""Checkpoint/config loading without embedding local weight paths in source."""

from dataclasses import fields
from pathlib import Path

import torch

from apex.models.acp import APEXACP
from apex.models.common.layers import APEXConfig
from apex.models.tox import APEXTox


def config_from_dict(values: dict, device: torch.device, esmc_checkpoint: str) -> APEXConfig:
    config = APEXConfig()
    valid_fields = {field.name for field in fields(APEXConfig)}
    for key, value in values.items():
        if key not in valid_fields or key in {"device", "esmc_ckpt_path"}:
            continue
        if key == "motif_kernel_sizes" and isinstance(value, list):
            value = tuple(int(item) for item in value)
        setattr(config, key, value)
    config.device = device
    config.esmc_ckpt_path = str(esmc_checkpoint)
    return config


def load_model(
    checkpoint_path: str | Path,
    device: torch.device,
    esmc_checkpoint: str,
    task: str,
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" not in checkpoint or "config" not in checkpoint:
        raise ValueError("Checkpoint must contain model_state_dict and config")
    config = config_from_dict(checkpoint["config"], device=device, esmc_checkpoint=esmc_checkpoint)
    if task not in {"acp", "tox"}:
        raise ValueError(f"Unsupported task: {task}")
    model_class = APEXACP if task == "acp" else APEXTox
    model = model_class(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, config, checkpoint
