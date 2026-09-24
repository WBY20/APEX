#!/usr/bin/env python3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from apex.cli import predict_cli


if __name__ == "__main__":
    predict_cli("tox", str(ROOT / "outputs/tox/predictions.csv"))
