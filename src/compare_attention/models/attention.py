"""Сборка механизма внимания по конфигу."""

from torch import nn

from compare_attention.models.classic import ClassicAttention
from compare_attention.models.config import GPT2Config
from compare_attention.models.longnet import LongNetAttention


def build_attention(config: GPT2Config, layer_idx: int = 0) -> nn.Module:
    if config.attention == "classic":
        return ClassicAttention(config)
    if config.attention == "moba":
        # pylint: disable-next=import-outside-toplevel
        from compare_attention.models._moba_turing import require_extension

        # pylint: disable-next=import-outside-toplevel
        from compare_attention.models.moba import MoBAAttention

        require_extension()
        return MoBAAttention(config)
    if config.attention == "longnet":
        return LongNetAttention(config)
    # Optional CUDA backend is loaded only when selected; model math is unchanged.
    from compare_attention.models.deltanet import DeltaNet  # pylint: disable=import-outside-toplevel

    return DeltaNet(config, layer_idx)
