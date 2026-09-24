"""Shared prediction path for APEX checkpoints."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from apex.data.io import SequenceDataset


@torch.no_grad()
def predict_frame(
    model,
    frame: pd.DataFrame,
    batch_size: int,
    device: torch.device,
    threshold: float = 0.5,
) -> pd.DataFrame:
    loader = DataLoader(
        SequenceDataset(frame, seq_col="Sequence"),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
    )
    model.eval()
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scores = []
    for sequences in loader:
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(list(sequences))
        else:
            logits = model(list(sequences))
        scores.append(torch.sigmoid(logits.float()).cpu().numpy())
    probabilities = np.concatenate(scores) if scores else np.empty(0, dtype=float)
    output = frame.copy()
    output["probability"] = probabilities
    output["prediction"] = (probabilities >= float(threshold)).astype(int)
    return output
