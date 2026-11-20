import pytest
import torch
from torch.nn import functional as F

from compare_attention.models import _longnet_torchscale
from compare_attention.models._longnet_cutlass import (
    _cutlass_backward,
    _cutlass_forward,
    cutlass_attention,
)
from compare_attention.models.config import GPT2Config
from compare_attention.models.longnet import LongNetAttention


def _reference_attention(q, k, v):
    length = q.size(1)
    scores = q.transpose(1, 2) @ k.permute(0, 2, 3, 1) * q.size(-1) ** -0.5
    scores = scores.masked_fill(
        torch.ones(length, length, device=q.device).triu(1).bool(), -torch.inf
    )
    return (scores.softmax(-1) @ v.transpose(1, 2)).transpose(1, 2), scores.logsumexp(-1)


def _reference_scale(q, k, v, segment, stride):
    batch, heads, time, _ = q.shape
    output = torch.zeros_like(q)
    lse = q.new_full((batch, heads, time), -torch.inf)
    for start in range(0, time, segment):
        stop = min(start + segment, time)
        for head in range(heads):
            positions = slice(start + head % stride, stop, stride)
            if positions.start >= stop:
                continue
            pairs = (x[:, head, positions].unsqueeze(2) for x in (q, k, v))
            group_output, group_lse = _reference_attention(*pairs)
            output[:, head, positions] = group_output.squeeze(2)
            lse[:, head, positions] = group_lse.squeeze(1)
    return output, lse


def _reference_block(x, layer, scales):
    batch, time, width = x.shape
    heads = layer.num_heads
    projected = F.linear(x, layer.in_proj_weight, layer.in_proj_bias)
    qkv = projected.reshape(batch, time, 3, heads, width // heads).float()
    with torch.autocast(device_type=x.device.type, enabled=False):
        q, k, v = (part.transpose(1, 2) for part in qkv.unbind(dim=2))
        outputs, lses = zip(
            *(_reference_scale(q, k, v, segment, stride) for segment, stride in scales),
            strict=True,
        )
        weights = torch.stack(lses).detach().softmax(dim=0).unsqueeze(-1)
        output = (torch.stack(outputs) * weights).sum(dim=0)
    return layer.out_proj(output.transpose(1, 2).reshape(batch, time, width).to(projected.dtype))


def _compare_scale(attend, device, dtype, time, heads, segment, stride):
    torch.manual_seed(42)
    inputs = [torch.randn(2, heads, time, 32, device=device, dtype=dtype) for _ in range(3)]
    # The first valid query in each group has lse=0 exactly.
    inputs[0].zero_()
    for x in inputs:
        x.requires_grad_()
    expected_inputs = [x.float().detach().requires_grad_() for x in inputs]
    expected, expected_lse = _reference_scale(*expected_inputs, segment, stride)
    output, lse = attend(*inputs, segment, stride)
    assert torch.equal(lse.isneginf(), expected_lse.isneginf())
    assert (lse == 0).any()
    torch.testing.assert_close(lse, expected_lse, atol=0.003, rtol=0.003)
    torch.testing.assert_close(output.float(), expected, atol=0.003, rtol=0.003)
    grad = torch.randn_like(output)
    for index, (actual, reference) in enumerate(
        zip(
            torch.autograd.grad(output, inputs, grad),
            torch.autograd.grad(expected, expected_inputs, grad.float()),
            strict=True,
        )
    ):
        print(f"dQKV[{index}] max_abs={(actual.float() - reference).abs().max().item():.6g}")
        torch.testing.assert_close(actual.float(), reference, atol=0.004, rtol=0.004)


@pytest.mark.parametrize("time,heads,segment,stride", [(11, 4, 5, 3), (5, 3, 8, 7), (1, 3, 5, 1)])
def test_torchscale_layout(monkeypatch, time, heads, segment, stride):
    monkeypatch.setattr(_longnet_torchscale, "cutlass_attention", _reference_attention)
    _compare_scale(
        _longnet_torchscale.attend_scale, "cpu", torch.float32, time, heads, segment, stride
    )


def test_torchscale_block_with_reference_kernel(monkeypatch):
    monkeypatch.setattr(_longnet_torchscale, "cutlass_attention", _reference_attention)
    scales = ((3, 1), (5, 3), (7, 4), (5, 3))
    config = GPT2Config(attention="longnet", longnet_scales=scales, n_head=4, n_embd=128)
    attention = LongNetAttention(config)
    x = torch.randn(2, 11, 128, requires_grad=True)
    actual = attention(x)
    expected = _reference_block(x, attention.layer, scales)
    torch.testing.assert_close(actual, expected)
    gradient = torch.randn_like(actual)
    inputs = (x, *attention.parameters())
    for value, ref in zip(
        torch.autograd.grad(actual, inputs, gradient),
        torch.autograd.grad(expected, inputs, gradient),
        strict=True,
    ):
        torch.testing.assert_close(value, ref)


@pytest.fixture
def t4():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires Turing CUDA")
    pytest.importorskip("xformers")
    return torch.device("cuda")


@pytest.mark.parametrize("length", [64, 128])
def test_cutlass_forward_backward(t4, length):
    torch.manual_seed(42)
    inputs = [
        torch.randn(2, length, 4, 32, device=t4, dtype=torch.float16).requires_grad_()
        for _ in range(3)
    ]
    expected_inputs = [x.float().detach().requires_grad_() for x in inputs]
    actual, lse = cutlass_attention(*inputs)
    expected, expected_lse = _reference_attention(*expected_inputs)
    assert not lse.requires_grad
    gradient = torch.randn_like(actual)
    for name, value, ref in (
        ("out", actual, expected),
        ("lse", lse, expected_lse),
        *zip(
            ("dQ", "dK", "dV"),
            torch.autograd.grad(actual, inputs, gradient),
            torch.autograd.grad(expected, expected_inputs, gradient.float()),
            strict=True,
        ),
    ):
        print(f"{length} {name} max_abs={(value.float() - ref).abs().max().item():.6g}")
        torch.testing.assert_close(value.float(), ref, atol=0.004, rtol=0.004)


def test_torchscale_matches_dense_reference_and_is_causal(t4):
    _compare_scale(_longnet_torchscale.attend_scale, t4, torch.float16, 73, 5, 67, 3)
    config = GPT2Config(
        attention="longnet", longnet_scales=((64, 1), (256, 2), (512, 4)), n_head=4, n_embd=128
    )
    fused = LongNetAttention(config).to(t4)
    x = torch.randn(2, 267, 128, device=t4, requires_grad=True)
    ref_x = x.detach().requires_grad_()
    with torch.autocast("cuda", dtype=torch.float16):
        actual, expected = fused(x), _reference_block(ref_x, fused.layer, config.longnet_scales)
        changed = x.detach().clone()
        changed[:, 260:] = torch.randn_like(changed[:, 260:])
        with torch.no_grad():
            torch.testing.assert_close(actual[:, :260], fused(changed)[:, :260], atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)
    grad = torch.randn_like(actual)
    for value, ref in zip(
        torch.autograd.grad(actual, (x, *fused.parameters()), grad),
        torch.autograd.grad(expected, (ref_x, *fused.parameters()), grad),
        strict=True,
    ):
        torch.testing.assert_close(value, ref, atol=0.03, rtol=0.01)


def test_cutlass_operator_contract_with_padded_lse(t4):
    tensors = tuple(
        torch.randn(2, 65, 4, 32, device=t4, dtype=torch.float16).requires_grad_() for _ in range(3)
    )
    torch.library.opcheck(_cutlass_forward, tensors)
    with torch.no_grad():
        output, lse = cutlass_attention(*tensors)
        args = (torch.randn_like(output), output, lse, *(tensor.detach() for tensor in tensors))
    torch.library.opcheck(_cutlass_backward, args)


def test_torchscale_block_fullgraph_training(t4):
    torch.manual_seed(42)
    config = GPT2Config(
        attention="longnet",
        longnet_scales=((64, 1), (256, 2), (512, 4)),
        n_head=4,
        n_embd=128,
    )
    eager = LongNetAttention(config).to(t4)
    compiled = torch.compile(eager, fullgraph=True, backend="inductor")
    x = torch.randn(2, 267, 128, device=t4, requires_grad=True)
    compiled_x = x.detach().requires_grad_()
    with torch.autocast("cuda", dtype=torch.float16):
        expected = eager(x)
        actual = compiled(compiled_x)
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)
    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad(expected, (x, *eager.parameters()), grad)
    actual_grads = torch.autograd.grad(actual, (compiled_x, *eager.parameters()), grad)
    for value, ref in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(value, ref, atol=0.03, rtol=0.01)
