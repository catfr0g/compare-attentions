import pytest
import torch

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


def _compare_scale(attend, device, dtype, time, heads, segment, stride):
    torch.manual_seed(42)
    inputs = [torch.randn(2, heads, time, 32, device=device, dtype=dtype) for _ in range(3)]
    # The first valid query in each group has lse=0 exactly.
    inputs[0].zero_()
    for x in inputs:
        x.requires_grad_()
    expected_inputs = [x.float().detach().requires_grad_() for x in inputs]
    config = GPT2Config(n_head=heads, n_embd=heads * 32)
    expected, expected_lse = LongNetAttention(config)._attend_scale(
        *expected_inputs, segment, stride
    )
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


def test_torchscale_matches_detached_pytorch_and_is_causal(t4):
    _compare_scale(_longnet_torchscale.attend_scale, t4, torch.float16, 73, 5, 67, 3)
    config = dict(
        attention="longnet", longnet_scales=((64, 1), (256, 2), (512, 4)), n_head=4, n_embd=128
    )
    reference = LongNetAttention(GPT2Config(**config, longnet_detach_scale_weights=True)).to(t4)
    fused = LongNetAttention(GPT2Config(**config, longnet_backend="torchscale")).to(t4)
    fused.load_state_dict(reference.state_dict())
    x = torch.randn(2, 267, 128, device=t4, requires_grad=True)
    ref_x = x.detach().requires_grad_()
    with torch.autocast("cuda", dtype=torch.float16):
        actual, expected = fused(x), reference(ref_x)
        changed = x.detach().clone()
        changed[:, 260:] = torch.randn_like(changed[:, 260:])
        with torch.no_grad():
            torch.testing.assert_close(actual[:, :260], fused(changed)[:, :260], atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)
    grad = torch.randn_like(actual)
    for value, ref in zip(
        torch.autograd.grad(actual, (x, *fused.parameters()), grad),
        torch.autograd.grad(expected, (ref_x, *reference.parameters()), grad),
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
        longnet_backend="torchscale",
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
