"""Causal LongNet attention with shared GPT-2 projections."""

from collections.abc import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from compare_attention.models import _longnet_torchscale
from compare_attention.models.config import GPT2Config


def _group_indices(
    time: int, heads: int, segment: int, stride: int, device: torch.device
) -> Iterator[tuple[Tensor, Tensor]]:
    full, tail = divmod(time, segment)
    for start, count, width in ((0, full, segment), (full * segment, 1, tail)):
        if count == 0 or width == 0:
            continue
        short, remainder = divmod(width, stride)
        for size, low, high in ((short + 1, 0, remainder), (short, remainder, stride)):
            head_ids = [head for head in range(heads) if low <= head % stride < high]
            if size == 0 or not head_ids:
                continue

            # Batch all heads and segments with this group length, without padding.
            selected = torch.tensor(head_ids, device=device)
            starts = start + torch.arange(count, device=device) * segment
            steps = torch.arange(size, device=device) * stride
            positions = (selected % stride)[:, None, None] + starts[:, None] + steps
            yield selected[:, None, None], positions


class LongNetAttention(nn.Module):
    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.scales = config.longnet_scales
        self.backend = config.longnet_backend
        self.detach_scale_weights = (
            config.longnet_detach_scale_weights or self.backend == "torchscale"
        )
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

        output_dtype = v.dtype
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        # Keep scores, reductions and scale mixing in the accumulation dtype under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.backend == "torchscale":
                attend = _longnet_torchscale.attend_scale
            else:
                q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
                attend = self._attend_scale
            branches = [attend(q, k, v, segment, stride) for segment, stride in self.scales]
            outputs, normalizers = zip(*branches, strict=True)
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.detach_scale_weights):
                weights = torch.stack(normalizers).softmax(dim=0).unsqueeze(-1)
            output = (torch.stack(outputs) * weights).sum(dim=0)
        return self._project_output(output.to(output_dtype))

    def _attend_scale(
        self, q: Tensor, k: Tensor, v: Tensor, segment: int, stride: int
    ) -> tuple[Tensor, Tensor]:
        batch, heads, time, dimension = q.shape
        output = q.new_zeros(batch, heads * time, dimension)
        normalizer = q.new_full((batch, heads * time), -torch.inf)
        dropout = self.layer.dropout if self.training else 0.0

        for head_index, positions in _group_indices(time, heads, segment, stride, q.device):
            group_q = q[:, head_index, positions]
            group_k = k[:, head_index, positions]
            group_v = v[:, head_index, positions]

            scores = (group_q @ group_k.transpose(-2, -1)) * dimension**-0.5
            steps = torch.arange(positions.size(-1), device=q.device)
            future = steps[:, None] < steps
            scores = scores.masked_fill(future, -torch.inf)
            lse = scores.logsumexp(dim=-1)
            probabilities = (scores - lse.unsqueeze(-1)).exp()
            group_output = F.dropout(probabilities, p=dropout, training=self.training) @ group_v

            indices = (head_index * time + positions).reshape(-1)
            output = output.index_copy(
                1, indices, group_output.reshape(batch, indices.numel(), dimension)
            )
            normalizer = normalizer.index_copy(1, indices, lse.reshape(batch, indices.numel()))

        return output.reshape_as(q), normalizer.reshape(batch, heads, time)
