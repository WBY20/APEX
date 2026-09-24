"""Public model entry point for anticancer peptide prediction."""

from apex.models.common.layers import APEXClassifier, APEXConfig


class APEXACP(APEXClassifier):
    """APEX classifier configured for anticancer peptide prediction."""


__all__ = ["APEXACP", "APEXConfig"]
