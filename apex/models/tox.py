"""Public model entry point for peptide toxicity prediction."""

from apex.models.common.layers import APEXClassifier, APEXConfig


class APEXTox(APEXClassifier):
    """APEX classifier configured for peptide toxicity prediction."""


__all__ = ["APEXTox", "APEXConfig"]
