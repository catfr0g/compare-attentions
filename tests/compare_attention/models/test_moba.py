"""CPU checks for the GPT-2 wrapper and the optional backend boundary."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from compare_attention.models.moba import MoBAAttention
from tests.compare_attention.models.factories import gpt2_config


@pytest.mark.parametrize("bias", [False, True])
def test_moba_packs_qkv_and_projects_output(monkeypatch, bias: bool) -> None:
    config = gpt2_config(n_embd=8, n_head=2, bias=bias, dropout=1.0, moba_top_k=1)
    attention = MoBAAttention(config).eval()
    assert (attention.qkv_proj.bias is not None) == bias
    assert (attention.out_proj.bias is not None) == bias

    name = "compare_attention.models._moba_moonshot"
    assert name not in sys.modules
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
