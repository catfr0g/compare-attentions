"""Optional xFormers CUTLASS forward/LSE and backward for TorchScale LongNet."""

from functools import cache

import torch
from torch.autograd.function import once_differentiable


@cache
def _fmha():
    try:
        from xformers.ops import fmha  # pylint: disable=import-outside-toplevel
    except (ImportError, OSError) as exc:
        raise RuntimeError("TorchScale LongNet requires xFormers CUDA with CUTLASS") from exc
    forward, backward = fmha.MemoryEfficientAttentionCutlassOp
    if not (forward.is_available() and backward.is_available()):
        raise RuntimeError("TorchScale LongNet requires xFormers CUTLASS forward and backward")
    return fmha


class _CutlassAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        fmha = _fmha()
        output, lse = fmha.memory_efficient_attention_forward_requires_grad(
            q,
            k,
            v,
            attn_bias=fmha.LowerTriangularMask(),
            op=fmha.MemoryEfficientAttentionCutlassOp[0],
        )
        ctx.save_for_backward(q, k, v, output, lse)
        ctx.mark_non_differentiable(lse)
        return output, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, _grad_lse):
        fmha = _fmha()
        q, k, v, output, lse = ctx.saved_tensors
        return fmha.memory_efficient_attention_backward(
            grad_output.contiguous(),
            output,
            lse,
            q,
            k,
            v,
            attn_bias=fmha.LowerTriangularMask(),
            op=fmha.MemoryEfficientAttentionCutlassOp[1],
        )


@torch.compiler.disable
def cutlass_attention(q, k, v):
    # Keep the extension call opaque to Dynamo. Layout and mixing can still compile.
    if q.device.type != "cuda" or q.dtype != torch.float16 or q.size(-1) != 32:
        raise ValueError("TorchScale LongNet requires CUDA, float16 and head_dim 32")
    return _CutlassAttention.apply(q, k, v)
