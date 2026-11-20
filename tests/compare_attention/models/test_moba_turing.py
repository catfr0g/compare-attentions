"""Acceptance comparisons for the stream-patched Turing extension."""

import hashlib
import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from compare_attention.models import _moba_moonshot as moba
from compare_attention.models import _moba_turing as turing

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Turing CUDA")
BLOCK = 16
TOP_K = 3
HEADS = 2
OUT_TOLERANCE = {"atol": 0.006, "rtol": 0.025}
GRAD_TOLERANCE = {"atol": 0.012, "rtol": 0.04}


@pytest.fixture(params=["default", "separate"])
def cuda_stream(request):
    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires compute capability 7.5")
    if request.param == "default":
        return torch.cuda.default_stream()
    return torch.cuda.Stream()


def _inputs(lengths, head_dim):
    generator = torch.Generator(device="cuda").manual_seed(1903)
    # Generate in FP32, then use exactly the same FP16-rounded values in both paths.
    return tuple(
        torch.randn(sum(lengths), HEADS, head_dim, device="cuda", generator=generator)
        .half()
        .requires_grad_()
        for _ in range(3)
    )


def _offsets(lengths):
    return torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )


def _report(name, actual, expected, tolerance):
    actual = actual.float()
    print(f"{name}: max_abs={(actual - expected).abs().max().item():.8g}")
    torch.testing.assert_close(actual, expected, **tolerance)


def _load_naive():
    path = Path(os.environ["MOBA_NAIVE_SOURCE"])
    expected = "508a71e961b82e970e9e9039bee8eb37b8f9b455f98b18d852d27ab69ddd88a1"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location("moonshot_moba_naive", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.moba_attn_varlen_naive


@pytest.mark.parametrize("head_dim", [32, 64])
def test_full_moba_cuda(cuda_stream, head_dim):
    lengths = (79, 51)
    naive = _load_naive()
    naive_routes = []
    topk = torch.topk

    def capture_gate(gate, k, **kwargs):
        if k < gate.size(-1):
            ranked = gate.sort(dim=-1, descending=True).values
            frontier = ranked[..., k]
            assert not ((ranked[..., k - 1] == frontier) & frontier.isfinite()).any()
        values, indices = topk(gate, k, **kwargs)
        naive_routes.append(
            torch.zeros_like(gate, dtype=torch.bool).scatter_(-1, indices, values.isfinite())
        )
        return values, indices

    with torch.cuda.stream(cuda_stream), torch.no_grad():
        q, k, v = _inputs(lengths, head_dim)
        offsets = _offsets(lengths)
        with patch.object(torch, "topk", side_effect=capture_gate):
            expected = naive(q, k, v, offsets, max(lengths), BLOCK, TOP_K)
        selected = []
        select = moba._select_blocks  # pylint: disable=protected-access

        def capture_route(*args):
            selected.append(select(*args))
            return selected[-1]

        with patch.object(moba, "_select_blocks", side_effect=capture_route):
            actual = moba.moba_attn_varlen(q, k, v, offsets, max(lengths), BLOCK, TOP_K)
        (route,) = selected
        expected_route = torch.zeros_like(route)
        tokens = blocks = 0
        for length, per_sequence in zip(lengths, naive_routes, strict=True):
            candidates = (length - 1) // BLOCK
            expected_route[blocks : blocks + candidates, :, tokens : tokens + length] = (
                per_sequence[..., :candidates].permute(2, 0, 1)
            )
            tokens += length
            blocks += candidates
        assert route.sum(dim=0).max().item() == TOP_K - 1
    cuda_stream.synchronize()
    torch.testing.assert_close(route, expected_route)
    _report("full MoBA output", actual, expected.float(), OUT_TOLERANCE)


def _fixed_route(lengths, causal_only):
    mask = torch.zeros(HEADS, sum(lengths), sum(lengths), dtype=torch.bool)
    groups = {}
    for start, length in zip((0, lengths[0]), lengths, strict=True):
        for token in range(start, start + length):
            block = (token - start) // BLOCK
            self_start = start if causal_only else start + block * BLOCK
            mask[:, token, self_start : token + 1] = True
            if causal_only:
                continue
            for head in range(HEADS):
                past = [i for i in range(block) if (i + token + head) % 3 != 0][-2:]
                for index in past:
                    key_start = start + index * BLOCK
                    mask[head, token, key_start : key_start + BLOCK] = True
                    groups.setdefault((key_start, head), []).append(token)
    return mask.cuda(), sorted(groups.items())


def _mixed(q, k, v, lengths, groups):
    device = q.device
    block_lengths = [
        min(BLOCK, length - start) for length in lengths for start in range(0, length, BLOCK)
    ]
    hdim = q.size(-1)
    selected_rows = torch.tensor(
        [token * HEADS + head for (_, head), tokens in groups for token in tokens], device=device
    )
    packed_q = q.reshape(-1, hdim)[selected_rows].unsqueeze(1)
    starts = torch.tensor([start for (start, _), _ in groups], device=device)
    heads = torch.tensor([head for (_, head), _ in groups], device=device)
    keys = starts[:, None] + torch.arange(BLOCK, device=device)
    kv = torch.stack((k[keys, heads[:, None]], v[keys, heads[:, None]]), dim=2)
    packed_kv = kv.reshape(-1, 2, 1, hdim)
    return moba.MixedAttention.apply(
        q,
        k,
        v,
        _offsets(block_lengths),
        packed_q,
        packed_kv,
        _offsets([len(tokens) for _, tokens in groups]),
        _offsets([BLOCK] * len(groups)),
        max(lengths),
        BLOCK,
        selected_rows,
    )


@pytest.mark.parametrize(
    ("path", "head_dim"),
    [
        ("routed", 32),
        ("routed", 64),
        ("routed", 96),
        ("routed", 128),
        ("top_1", 32),
        ("top_1", 64),
        ("single_block", 64),
    ],
)
def test_fixed_route_cuda(cuda_stream, path, head_dim):
    lengths = (81, 51) if path != "single_block" else (15, 11)
    causal_only = path != "routed"
    extension = turing.require_extension()
    with torch.cuda.stream(cuda_stream):
        inputs = _inputs(lengths, head_dim)
        mask, groups = _fixed_route(lengths, causal_only)
        with (
            patch.object(extension, "varlen_fwd", wraps=extension.varlen_fwd) as fwd,
            patch.object(extension, "varlen_bwd", wraps=extension.varlen_bwd) as bwd,
        ):
            if causal_only:
                actual = moba.moba_attn_varlen(
                    *inputs, _offsets(lengths), max(lengths), BLOCK, 1 if path == "top_1" else TOP_K
                )
            else:
                actual = _mixed(*inputs, lengths, groups)
            dout = torch.randn(
                actual.shape,
                generator=torch.Generator(device="cuda").manual_seed(73),
                device="cuda",
            ).half()
            grads = torch.autograd.grad(actual, inputs, dout)
        expected_causal = [True] if causal_only else [True, False]
        assert [call.args[-1] for call in fwd.call_args_list] == expected_causal
        assert [call.args[-1] for call in bwd.call_args_list] == expected_causal
        reference_inputs = [value.detach().float().requires_grad_() for value in inputs]
        q, k, v = reference_inputs
        scores = torch.einsum("shd,thd->hst", q, k) * head_dim**-0.5
        probs = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        reference = torch.einsum("hst,thd->shd", probs, v)
        reference_grads = torch.autograd.grad(reference, reference_inputs, dout.float())
    cuda_stream.synchronize()
    _report(f"{path} hdim={head_dim} out", actual, reference, OUT_TOLERANCE)
    for name, value, expected in zip(("dQ", "dK", "dV"), grads, reference_grads, strict=True):
        _report(f"{path} hdim={head_dim} {name}", value, expected, GRAD_TOLERANCE)
