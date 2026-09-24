"""Sequence input validation for APEX prediction."""

from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, seq_col: str = "Sequence"):
        self.sequences = frame[seq_col].astype(str).tolist()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return self.sequences[index]


def normalize_sequence(value: object) -> str:
    return "".join(str(value).split()).upper()


def load_sequence_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing input CSV: {path}")
    frame = pd.read_csv(path)
    if "Sequence" not in frame.columns:
        raise ValueError(f"{path} is missing required column: Sequence")
    frame = frame.copy()
    frame["Sequence"] = frame["Sequence"].map(normalize_sequence)
    return frame.loc[frame["Sequence"].str.len().gt(0)].reset_index(drop=True)
