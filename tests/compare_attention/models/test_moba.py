"""CPU checks for the GPT-2 wrapper and the optional backend boundary."""

import sys
from contextlib import nullcontext
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from compare_attention.models import _moba_turing as turing
from compare_attention.models._moba_turing import _pack_lse, _unpack_lse, validate_offsets
from compare_attention.models.attention import build_attention
from compare_attention.models.moba import MoBAAttention
from tests.compare_attention.models.factories import gpt2_config


@pytest.mark.parametrize("bias", [False, True])
def test_moba_packs_qkv_and_projects_output(monkeypatch, bias: bool) -> None:
    config = gpt2_config(n_embd=8, n_head=2, bias=bias, dropout=1.0, moba_top_k=1)
    attention = MoBAAttention(config).eval()
    assert (attention.qkv_proj.bias is not None) == bias
    assert (attention.out_proj.bias is not None) == bias

    name = "compare_attention.models._moba_moonshot"
    backend = ModuleType(name)
    kernel = Mock(side_effect=lambda q, k, v, **_: q + 2 * k + 3 * v)
    backend.moba_attn_varlen = kernel
    monkeypatch.setitem(sys.modules, name, backend)

    x = torch.randn(2, 5, 8, requires_grad=True)
    output = attention(x)
    call = kernel.call_args
    q, k, v = attention.qkv_proj(x).chunk(3, dim=-1)
    for packed, projected in zip(call.args, (q, k, v), strict=True):
        assert packed.is_contiguous()
        torch.testing.assert_close(packed, projected.reshape(10, 2, 4))
    torch.testing.assert_close(
        call.kwargs["cu_seqlens"], torch.tensor([0, 5, 10], dtype=torch.int32, device=x.device)
    )
    assert call.kwargs["max_seqlen"] == 5
    assert call.kwargs["moba_chunk_size"] == 64
    assert call.kwargs["moba_topk"] == 1
    torch.testing.assert_close(output, attention.out_proj(q + 2 * k + 3 * v))
    output.sum().backward()
    assert x.grad is not None
    assert all(parameter.grad is not None for parameter in attention.parameters())

    attention.train()
    torch.testing.assert_close(attention(x), torch.zeros_like(x))


def test_turing_lse_adapter_handles_padding_and_multiple_heads():
    padded = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    offsets = torch.tensor([0, 3, 4, 6], dtype=torch.int32)
    packed = _pack_lse(padded, offsets, 6)
    expected = torch.cat((padded[0, :, :3], padded[1, :, :1], padded[2, :, :2]), dim=1)
    torch.testing.assert_close(packed, expected)
    unpacked = _unpack_lse(packed, offsets, 4)
    padding = torch.arange(4) >= offsets.diff()[:, None, None]
    torch.testing.assert_close(unpacked, padded.masked_fill(padding, 0))
    assert unpacked.is_contiguous()
    with pytest.raises(ValueError, match="within max length"):
        validate_offsets(offsets, packed.T, 2)


def test_factory_selects_moba_and_requires_the_extension(monkeypatch):
    require = Mock()
    monkeypatch.setattr("compare_attention.models._moba_turing.require_extension", require)
    build_attention(gpt2_config())
    require.assert_not_called()
    assert isinstance(
        build_attention(gpt2_config(attention="moba", n_head=4, n_embd=128)), MoBAAttention
    )
    require.assert_called_once_with()


def test_turing_head_dim_32_pads_only_kernel_inputs(monkeypatch):
    offsets = torch.tensor([0, 3], dtype=torch.int32)
    q, k, v, dout = torch.randn(4, 3, 4, 32, dtype=torch.float16).unbind()
    extension = Mock()
    extension.varlen_fwd.return_value = torch.ones(3, 4, 64), torch.ones(1, 4, 3)
    extension.varlen_bwd.return_value = tuple(torch.ones(3, 4, 64) for _ in range(3))
    monkeypatch.setattr(turing, "validate_tensors", Mock())
    monkeypatch.setattr(turing, "require_extension", lambda: extension)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())

    args = offsets, offsets, 3, 3, 32**-0.5, True
    out, lse = turing.varlen_forward(q, k, v, *args)
    gradients = turing.varlen_backward(dout, q, k, v, out, lse, *args)

    forward = extension.varlen_fwd.call_args.args
    backward = extension.varlen_bwd.call_args.args
    for padded, original in zip(
        (*forward[:3], *backward[:4], backward[5]), (q, k, v, q, k, v, out, dout), strict=True
    ):
        assert padded.shape == (3, 4, 64) and padded.is_contiguous()
        torch.testing.assert_close(padded[..., :32], original)
        assert torch.count_nonzero(padded[..., 32:]) == 0
    assert forward[-2] == backward[-2] == 32**-0.5
    assert out.shape == q.shape and out.is_contiguous()
    assert all(grad.shape == q.shape and grad.is_contiguous() for grad in gradients)
