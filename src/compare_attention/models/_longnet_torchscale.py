# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see _longnet_torchscale.LICENSE for details]
"""TorchScale LongNet layout adapted to GPT-2 and the project's head offsets.

Source: https://github.com/microsoft/torchscale/blob/4d1e0e82e5adf86dd424f1463192635b73fc8efc/torchscale/component/dilated_attention.py
"""

import torch
from torch import Tensor
from torch.nn import functional as F

from compare_attention.models._longnet_cutlass import cutlass_attention


def _pack(x: Tensor, segment: int, stride: int) -> Tensor:
    batch, heads, time, dim = x.shape
    segments = (time + segment - 1) // segment
    length = (segment + stride - 1) // stride
    head_groups = (heads + stride - 1) // stride
    x = F.pad(
        x.transpose(1, 2), (0, 0, 0, head_groups * stride - heads, 0, segments * segment - time)
    )
    x = x.reshape(batch * segments, segment, head_groups * stride, dim)
    if stride == 1:
        return x.contiguous()
    x = F.pad(x, (0, 0, 0, 0, 0, length * stride - segment))
    # Pair position r with head % stride == r. Upstream uses contiguous head buckets.
    x = x.reshape(batch * segments, length, stride, head_groups, stride, dim)
    x = x.diagonal(dim1=2, dim2=4).transpose(-1, -2)
    return x.reshape(batch * segments, length, head_groups * stride, dim)[:, :, :heads].contiguous()


def _unpack(x: Tensor, shape: torch.Size, segment: int, stride: int) -> Tensor:
    batch, heads, time, _ = shape
    groups, length, _, dim = x.shape
    if stride > 1:
        head_groups = (heads + stride - 1) // stride
        x = F.pad(x, (0, 0, 0, head_groups * stride - heads))
        x = x.reshape(groups, length, head_groups, stride, dim).transpose(-1, -2)
        x = torch.diag_embed(x).permute(0, 1, 4, 2, 5, 3)
        x = x.reshape(groups, length * stride, head_groups * stride, dim)
    x = x[:, :segment, :heads]
    return x.reshape(batch, -1, heads, dim)[:, :time].transpose(1, 2)


def attend_scale(
    q: Tensor, k: Tensor, v: Tensor, segment: int, stride: int
) -> tuple[Tensor, Tensor]:
    segment = min(segment, q.size(2))
    packed = tuple(_pack(x, segment, stride) for x in (q, k, v))
    output, lse = cutlass_attention(*packed)
    output = _unpack(output, q.shape, segment, stride)
    with torch.no_grad():
        heads, time = q.shape[1:3]
        lse = lse[:, :, : packed[0].size(1)].transpose(1, 2).unsqueeze(-1)
        lse = _unpack(lse, q.shape, segment, stride).squeeze(-1)
        offsets = torch.arange(heads, device=q.device) % stride
        positions = torch.arange(time, device=q.device) % segment % stride
        lse = lse.float().masked_fill(positions != offsets[:, None], -torch.inf)
    return output, lse
