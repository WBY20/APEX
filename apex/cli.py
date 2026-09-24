"""Prediction CLI shared by the task-specific APEX entry points."""

import argparse
import os
from pathlib import Path

import torch

from apex.data.io import load_sequence_csv
from apex.runtime import predict_frame
from apex.utils.checkpoint import load_model


def _esmc_path(value: str | None) -> str:
    path = value or os.environ.get("ESMC_CHECKPOINT", "")
    if not path:
        raise ValueError("Provide --esmc-checkpoint or set ESMC_CHECKPOINT")
    if not Path(path).is_file():
        raise FileNotFoundError(f"ESM-C checkpoint not found: {path}")
    return path


def predict_cli(task: str, default_output: str) -> None:
    model_name = "APEX-ACP" if task == "acp" else "APEX-Tox"
    parser = argparse.ArgumentParser(description=f"Predict with {model_name}")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="CSV containing Sequence")
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--esmc-checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    device = torch.device(args.device)
    model, config, _ = load_model(
        args.checkpoint,
        device=device,
        esmc_checkpoint=_esmc_path(args.esmc_checkpoint),
        task=task,
    )
    frame = load_sequence_csv(args.input)
    output = predict_frame(
        model,
        frame,
        args.batch_size or config.batch_size,
        device,
        threshold=args.threshold,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
