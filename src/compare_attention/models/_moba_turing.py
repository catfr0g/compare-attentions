"""Packed attention bridge to the pinned FlashAttention Turing extension."""

from importlib import import_module

import torch
from torch import Tensor
from torch.nn.functional import pad

from compare_attention.models.config import MOBA_HEAD_DIMS


def require_extension():
    try:
        extension = import_module("flash_attn_turing")
    except ImportError as exc:
        raise RuntimeError("Install the MoBA Turing extension using docs/moba-turing.md") from exc
    if not (
        getattr(extension, "uses_current_stream", False)
        and callable(getattr(extension, "varlen_fwd", None))
        and callable(getattr(extension, "varlen_bwd", None))
    ):
        raise RuntimeError("MoBA requires the stream-patched extension in docs/moba-turing.md")
    return extension


def validate_tensors(q: Tensor, k: Tensor, v: Tensor) -> None:
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (7, 5):
        raise ValueError("MoBA requires CUDA compute capability 7.5 (Turing/T4)")
    if any(t.device != q.device or t.dtype != torch.float16 for t in (q, k, v)):
        raise ValueError("MoBA requires FP16 Q/K/V tensors on the same CUDA device")
    if q.shape[-1] not in MOBA_HEAD_DIMS:
        raise ValueError(f"MoBA requires head_dim in {MOBA_HEAD_DIMS}")


def validate_offsets(offsets: Tensor, tensor: Tensor, max_length: int) -> None:
    if (
        offsets.ndim != 1
        or offsets.numel() < 2
        or offsets.dtype != torch.int32
        or offsets.device != tensor.device
    ):
        raise ValueError("MoBA sequence offsets must be 1D int32 tensors on the Q/K/V device")
    lengths = offsets.diff()
    valid = (offsets[0] == 0) & (offsets[-1] == tensor.size(0))
    if not bool(valid & ((lengths > 0) & (lengths <= max_length)).all()):
        raise ValueError(
            "MoBA sequence offsets must cover the packed tokens and stay within max length"
        )


def _token_coordinates(offsets: Tensor, tokens: int) -> tuple[Tensor, Tensor]:
    positions = torch.arange(tokens, dtype=torch.int32, device=offsets.device)
    group = torch.searchsorted(offsets[1:], positions, right=True)
    return group, (positions - offsets[group]).long()


def _pack_lse(lse: Tensor, offsets: Tensor, tokens: int) -> Tensor:
    group, within_group = _token_coordinates(offsets, tokens)
    return lse[group, :, within_group].T.contiguous()


def _unpack_lse(lse: Tensor, offsets: Tensor, max_length: int) -> Tensor:
    group, within_group = _token_coordinates(offsets, lse.size(1))
    padded = lse.new_zeros((offsets.numel() - 1, max_length, lse.size(0)))
    padded[group, within_group] = lse.T
    return padded.transpose(1, 2).contiguous()


def _kernel_input(tensor: Tensor) -> Tensor:
    if tensor.size(-1) == 32:
        return pad(tensor, (0, 32))
    return tensor.contiguous()


def varlen_forward(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal
):
    validate_tensors(q, k, v)
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("MoBA Q and K must have the same number of groups")
    validate_offsets(cu_seqlens_q, q, max_seqlen_q)
    validate_offsets(cu_seqlens_k, k, max_seqlen_k)
    with torch.cuda.device(q.device):
        out, lse = require_extension().varlen_fwd(
            _kernel_input(q),
            _kernel_input(k),
            _kernel_input(v),
            cu_seqlens_q.contiguous(),
            cu_seqlens_k.contiguous(),
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            causal,
        )
    if q.size(-1) == 32:
        out = out[..., :32].contiguous()
    return out, _pack_lse(lse, cu_seqlens_q, q.size(0))


def varlen_backward(
    dout,
    q,
    k,
    v,
    out,
    softmax_lse,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale,
    causal,
):
    with torch.cuda.device(q.device):
        gradients = require_extension().varlen_bwd(
            _kernel_input(q),
            _kernel_input(k),
            _kernel_input(v),
            _kernel_input(out),
            _unpack_lse(softmax_lse, cu_seqlens_q, max_seqlen_q),
            _kernel_input(dout),
            cu_seqlens_q.contiguous(),
            cu_seqlens_k.contiguous(),
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            causal,
        )
    if q.size(-1) == 32:
        return tuple(gradient[..., :32].contiguous() for gradient in gradients)
    return gradients


class CausalAttention(torch.autograd.Function):
    """Whole-sequence causal attention for batches with no routed blocks."""

    @staticmethod
    def forward(ctx, q, k, v, offsets, max_length):
        ctx.max_length = max_length
        ctx.scale = q.size(-1) ** -0.5
        out, lse = varlen_forward(
            q, k, v, offsets, offsets, max_length, max_length, ctx.scale, True
        )
        ctx.save_for_backward(q, k, v, out, lse, offsets)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, offsets = ctx.saved_tensors
        dq, dk, dv = varlen_backward(
            dout,
            q,
            k,
            v,
            out,
            lse,
            offsets,
            offsets,
            ctx.max_length,
            ctx.max_length,
            ctx.scale,
            True,
        )
        return dq, dk, dv, None, None
