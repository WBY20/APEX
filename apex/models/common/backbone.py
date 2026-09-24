"""ESM-C encoding and pooling components used for APEX prediction."""

import os
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers


_ESMC_SD_CACHE: Dict[str, Dict[str, torch.Tensor]] = {}


def load_esmc_state_dict_cached(path: str):
    if not path:
        raise ValueError("ESM-C weights path is required; pass --esmc-checkpoint or set ESMC_CHECKPOINT.")
    key = os.path.abspath(path)
    if key not in _ESMC_SD_CACHE:
        _ESMC_SD_CACHE[key] = torch.load(path, weights_only=True, map_location="cpu")
    return _ESMC_SD_CACHE[key]


class ESMCEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device
        self.max_seq_length = config.max_seq_length
        self.tokenizer = get_esmc_model_tokenizers()
        self.pad_id = self.tokenizer.pad_token_id
        self.model = self._load_model()
        self.d_model = config.esmc_d_model

    def _load_model(self):
        model = ESMC(
            d_model=self.config.esmc_d_model,
            n_heads=self.config.esmc_n_heads,
            n_layers=self.config.esmc_n_layers,
            tokenizer=self.tokenizer,
        )
        model.load_state_dict(load_esmc_state_dict_cached(self.config.esmc_ckpt_path))
        for parameter in model.parameters():
            parameter.requires_grad = False
        total_blocks = len(model.transformer.blocks)
        n_unfreeze = int(min(self.config.n_unfreeze, total_blocks))
        if n_unfreeze > 0:
            for index in range(total_blocks - n_unfreeze, total_blocks):
                for parameter in model.transformer.blocks[index].parameters():
                    parameter.requires_grad = True
        return model.to(self.device)

    @torch.no_grad()
    def _encode_batch(self, sequences: List[str]) -> torch.Tensor:
        token_seqs = []
        for sequence in sequences:
            ids = self.tokenizer.encode(sequence)
            if len(ids) > self.max_seq_length:
                ids = ids[: self.max_seq_length]
            else:
                ids = ids + [self.pad_id] * (self.max_seq_length - len(ids))
            token_seqs.append(torch.tensor(ids, dtype=torch.long))
        return torch.stack(token_seqs, dim=0)

    def forward(self, sequences: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        input_ids = self._encode_batch(sequences).to(self.device)
        key_padding_mask = input_ids == self.pad_id
        outputs = self.model(input_ids)
        return outputs.embeddings, key_padding_mask


def mean_pool(H: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
    valid = (~key_padding_mask).to(H.dtype)
    denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (H * valid.unsqueeze(-1)).sum(dim=1) / denom


def cls_pool(H: torch.Tensor) -> torch.Tensor:
    return H[:, 0, :]


def masked_max_pool(H: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
    fill = torch.finfo(H.dtype).min
    masked = H.masked_fill(key_padding_mask.unsqueeze(-1), fill)
    pooled = masked.max(dim=1).values
    all_pad = key_padding_mask.all(dim=1)
    if all_pad.any():
        pooled[all_pad] = 0.0
    return pooled


class AttentionPooling(nn.Module):
    def __init__(self, d_in: int, dropout: float = 0.1):
        super().__init__()
        hidden = max(32, d_in // 2)
        self.scorer = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, H: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        score = self.scorer(H).squeeze(-1)
        score = score.masked_fill(key_padding_mask, -1e4)
        attention = torch.softmax(score, dim=1)
        attention = attention * (~key_padding_mask).to(H.dtype)
        attention = attention / attention.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return torch.bmm(attention.unsqueeze(1), H).squeeze(1)
