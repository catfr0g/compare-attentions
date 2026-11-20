"""Optional xFormers CUTLASS forward/LSE and backward for TorchScale LongNet."""

from functools import cache

import torch
from torch import Tensor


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


@torch.library.custom_op("compare_attention::longnet_cutlass_forward", mutates_args=())
def _cutlass_forward(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    fmha = _fmha()
    return fmha.memory_efficient_attention_forward_requires_grad(
        q,
        k,
        v,
        attn_bias=fmha.LowerTriangularMask(),
        op=fmha.MemoryEfficientAttentionCutlassOp[0],
    )


@_cutlass_forward.register_fake
def _fake_forward(q, _k, v):
    batch, length, heads, _ = q.shape
    # CUTLASS pads its FP32 logsumexp to 32 queries for backward.
    padded = ((length + 31) // 32) * 32
    return (
        q.new_empty((batch, length, heads, v.size(-1))),
        q.new_empty((batch, heads, padded), dtype=torch.float32),
    )


@torch.library.custom_op("compare_attention::longnet_cutlass_backward", mutates_args=())
def _cutlass_backward(
    grad: Tensor, output: Tensor, lse: Tensor, q: Tensor, k: Tensor, v: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    fmha = _fmha()
    return fmha.memory_efficient_attention_backward(
        grad.contiguous(),
        output,
        lse,
        q,
        k,
        v,
        attn_bias=fmha.LowerTriangularMask(),
        op=fmha.MemoryEfficientAttentionCutlassOp[1],
    )


@_cutlass_backward.register_fake
def _fake_backward(_grad, _output, _lse, q, k, v):
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)


def _setup_context(ctx, inputs, output):
    out, lse = output
    ctx.save_for_backward(*inputs, out, lse)
    ctx.mark_non_differentiable(lse)


def _backward(ctx, grad_output, _grad_lse):
    q, k, v, output, lse = ctx.saved_tensors
    return _cutlass_backward(grad_output, output, lse, q, k, v)


_cutlass_forward.register_autograd(_backward, setup_context=_setup_context)


def cutlass_attention(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    if q.device.type != "cuda" or q.dtype != torch.float16 or q.size(-1) != 32:
        raise ValueError("TorchScale LongNet requires CUDA, float16 and head_dim 32")
    return _cutlass_forward(q, k, v)
