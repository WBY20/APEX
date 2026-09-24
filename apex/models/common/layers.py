from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import backbone


ESMCEncoder = backbone.ESMCEncoder
AttentionPooling = backbone.AttentionPooling
mean_pool = backbone.mean_pool
cls_pool = backbone.cls_pool
masked_max_pool = backbone.masked_max_pool


class MultiViewPoolingBranch(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, gate_hidden_dim: int, dropout: float):
        super().__init__()
        self.attn_pool = AttentionPooling(d_model, dropout=dropout)
        self.view_projectors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(4)
            ]
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden_dim, 4),
        )

    def forward(self, H: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        pooled = [
            cls_pool(H),
            mean_pool(H, key_padding_mask),
            masked_max_pool(H, key_padding_mask),
            self.attn_pool(H, key_padding_mask),
        ]
        views = [proj(z) for proj, z in zip(self.view_projectors, pooled)]
        gate_input = torch.cat(views, dim=-1)
        weights = torch.softmax(self.gate(gate_input), dim=-1)
        stacked = torch.stack(views, dim=1)
        return (weights.unsqueeze(-1) * stacked).sum(dim=1)


def _masked_mean_1d(x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
    valid = (~key_padding_mask).to(x.dtype)
    denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (x * valid.unsqueeze(-1)).sum(dim=1) / denom


def _masked_max_1d(x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
    fill = torch.finfo(x.dtype).min
    masked = x.masked_fill(key_padding_mask.unsqueeze(-1), fill)
    pooled = masked.max(dim=1).values
    all_pad = key_padding_mask.all(dim=1)
    if all_pad.any():
        pooled[all_pad] = 0.0
    return pooled


class MotifAwareAdapterBranch(nn.Module):
    def __init__(
        self,
        d_model: int,
        motif_dim: int,
        hidden_dim: int,
        gate_hidden_dim: int,
        kernel_sizes: Tuple[int, ...],
        dropout: float,
        use_gated_conv: bool,
    ):
        super().__init__()
        self.kernel_sizes = tuple(kernel_sizes)
        self.use_gated_conv = bool(use_gated_conv)
        self.input_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, motif_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    motif_dim,
                    motif_dim,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in self.kernel_sizes
            ]
        )
        self.gate_convs = nn.ModuleList(
            [
                nn.Conv1d(
                    motif_dim,
                    motif_dim,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in self.kernel_sizes
            ]
        )
        self.attn_pool = AttentionPooling(motif_dim, dropout=dropout)
        self.kernel_projectors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(motif_dim * 3),
                    nn.Linear(motif_dim * 3, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in self.kernel_sizes
            ]
        )
        self.kernel_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * len(self.kernel_sizes)),
            nn.Linear(hidden_dim * len(self.kernel_sizes), gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden_dim, len(self.kernel_sizes)),
        )

    def forward(self, H: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(H).transpose(1, 2)
        features = []
        for conv, gate_conv, projector in zip(self.convs, self.gate_convs, self.kernel_projectors):
            y = conv(x)
            if self.use_gated_conv:
                y = torch.tanh(y) * torch.sigmoid(gate_conv(x))
            else:
                y = F.gelu(y)
            y = y.transpose(1, 2)
            y = y.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
            z = torch.cat(
                [
                    _masked_mean_1d(y, key_padding_mask),
                    _masked_max_1d(y, key_padding_mask),
                    self.attn_pool(y, key_padding_mask),
                ],
                dim=-1,
            )
            features.append(projector(z))
        gate_input = torch.cat(features, dim=-1)
        weights = torch.softmax(self.kernel_gate(gate_input), dim=-1)
        stacked = torch.stack(features, dim=1)
        return (weights.unsqueeze(-1) * stacked).sum(dim=1)


class GatedMoEFusion(nn.Module):
    def __init__(self, hidden_dim: int, gate_hidden_dim: int, dropout: float):
        super().__init__()
        self.global_expert = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.motif_expert = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden_dim, 2),
        )

    def forward(self, global_repr: torch.Tensor, motif_repr: torch.Tensor) -> torch.Tensor:
        g = self.global_expert(global_repr)
        m = self.motif_expert(motif_repr)
        weights = torch.softmax(self.gate(torch.cat([g, m], dim=-1)), dim=-1)
        return weights[:, 0:1] * g + weights[:, 1:2] * m


class APEXClassifier(nn.Module):
    """
    Shared single-task APEX classifier:
      ESM-C -> multi-view pooling branch
            -> motif-aware Conv1D adapter branch
            -> gated MoE fusion -> task-specific tower.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = ESMCEncoder(config)
        d_model = self.encoder.d_model
        self.global_branch = MultiViewPoolingBranch(
            d_model=d_model,
            hidden_dim=config.hidden_dim,
            gate_hidden_dim=config.pool_gate_hidden_dim,
            dropout=config.dropout,
        )
        self.motif_branch = MotifAwareAdapterBranch(
            d_model=d_model,
            motif_dim=config.motif_dim,
            hidden_dim=config.hidden_dim,
            gate_hidden_dim=config.motif_gate_hidden_dim,
            kernel_sizes=config.motif_kernel_sizes,
            dropout=config.dropout,
            use_gated_conv=config.use_gated_conv,
        )
        self.fusion = GatedMoEFusion(
            hidden_dim=config.hidden_dim,
            gate_hidden_dim=config.fusion_gate_hidden_dim,
            dropout=config.dropout,
        )
        self.contrast_projector = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.contrast_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.contrast_dropout),
            nn.Linear(config.contrast_hidden_dim, config.contrast_dim),
        )
        self.tower = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.tower_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.tower_hidden_dim, max(64, config.tower_hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(max(64, config.tower_hidden_dim // 2), 1),
        )

    def forward(self, sequences: List[str]) -> torch.Tensor:
        H, key_padding_mask = self.encoder(sequences)
        global_repr = self.global_branch(H, key_padding_mask)
        motif_repr = self.motif_branch(H, key_padding_mask)
        fused = self.fusion(global_repr, motif_repr)
        return self.tower(fused).squeeze(-1)


@dataclass
class APEXConfig:
    esmc_ckpt_path: str = ""
    esmc_d_model: int = 1152
    esmc_n_heads: int = 18
    esmc_n_layers: int = 36
    max_seq_length: int = 64
    n_unfreeze: int = 0

    hidden_dim: int = 512
    motif_dim: int = 256
    tower_hidden_dim: int = 512
    pool_gate_hidden_dim: int = 256
    motif_gate_hidden_dim: int = 256
    fusion_gate_hidden_dim: int = 128
    dropout: float = 0.15
    motif_kernel_sizes: Tuple[int, ...] = (3, 5, 7, 11)
    use_gated_conv: bool = True

    contrast_hidden_dim: int = 512
    contrast_dim: int = 256
    contrast_dropout: float = 0.10

    batch_size: int = 32
    device: torch.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
