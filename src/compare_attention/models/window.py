"""Sliding-window causal SDPA с тем же контейнером параметров, что и ClassicAttention."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from compare_attention.models.config import GPT2Config


class WindowAttention(nn.Module):
    """Локальное причинное внимание: позиция i видит [max(0, i - W + 1), i]."""

    _mask: Tensor

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        if config.window_size is None:
            raise ValueError("window_size is required for WindowAttention")
        self.window_size = config.window_size
        self.layer = nn.MultiheadAttention(
            embed_dim=config.n_embd,
            num_heads=config.n_head,
            dropout=config.dropout,
            bias=config.bias,
            batch_first=True,
        )
        self.resid_dropout = nn.Dropout(config.dropout)
        positions = torch.arange(config.block_size)
        distance = positions.unsqueeze(1) - positions.unsqueeze(0)
        mask = (distance >= 0) & (distance < self.window_size)
        self.register_buffer("_mask", mask, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        layer = self.layer
        if (
            not layer._qkv_same_embed_dim  # pylint: disable=protected-access
            or layer.bias_k is not None
            or layer.bias_v is not None
            or layer.add_zero_attn
            or not layer.batch_first
        ):
            raise ValueError("Direct SDPA requires the repository self-attention contract")
        batch, length, width = x.shape
        if length > self._mask.size(0):
            raise ValueError(f"sequence length {length} exceeds block_size {self._mask.size(0)}")
        heads = layer.num_heads
        dimension = width // heads
        q, k, v = F.linear(x, layer.in_proj_weight, layer.in_proj_bias).chunk(3, dim=-1)
        q = q.reshape(batch, length, heads, dimension).transpose(1, 2)
        k = k.reshape(batch, length, heads, dimension).transpose(1, 2)
        v = v.reshape(batch, length, heads, dimension).transpose(1, 2)
        dropout = layer.dropout if self.training else 0.0
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=self._mask[:length, :length], dropout_p=dropout, is_causal=False
        )
        output = output.transpose(1, 2).contiguous().reshape(batch, length, width)
        return self.resid_dropout(layer.out_proj(output))
