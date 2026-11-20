"""Causal LongNet attention with shared GPT-2 projections."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from compare_attention.models import _longnet_torchscale
from compare_attention.models.config import GPT2Config


class LongNetAttention(nn.Module):
    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.scales = config.longnet_scales
        # GPT-2 initializes this parameter container through its standard MHA path.
        self.layer = nn.MultiheadAttention(
            embed_dim=config.n_embd,
            num_heads=config.n_head,
            dropout=config.dropout,
            bias=config.bias,
            batch_first=True,
        )
        self.resid_dropout = nn.Dropout(config.dropout)

    def _project_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, time, width = x.shape
        heads = self.layer.num_heads
        projected = F.linear(x, self.layer.in_proj_weight, self.layer.in_proj_bias)
        q, k, v = projected.reshape(batch, time, 3, heads, width // heads).unbind(dim=2)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def _project_output(self, output: Tensor) -> Tensor:
        batch, heads, time, dimension = output.shape
        output = output.transpose(1, 2).reshape(batch, time, heads * dimension)
        return self.resid_dropout(self.layer.out_proj(output))

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self._project_qkv(x)
        if q.size(2) == 0:
            return self._project_output(q)

        with torch.autocast(device_type=x.device.type, enabled=False):
            branches = [
                _longnet_torchscale.attend_scale(q, k, v, segment, stride)
                for segment, stride in self.scales
            ]
            outputs, normalizers = zip(*branches, strict=True)
            with torch.no_grad():
                weights = torch.stack(normalizers).softmax(dim=0).unsqueeze(-1)
            output = (torch.stack(outputs) * weights).sum(dim=0)
        return self._project_output(output.to(v.dtype))
