"""Sliding-window causal attention: config, locality, equivalence, and FLOPs."""

from pathlib import Path

import pytest
import torch

from compare_attention.cli.train import load_experiment, parse_train_args
from compare_attention.data.config import KVRetrievalConfig
from compare_attention.models.attention import build_attention
from compare_attention.models.classic import ClassicAttention
from compare_attention.models.config import GPT2Config
from compare_attention.models.gpt2 import GPT2
from compare_attention.models.window import WindowAttention
from compare_attention.train.config import Schedule, TrainConfig
from compare_attention.train.flops import estimate_step
from tests.compare_attention.models.factories import gpt2_config


def test_window_config_validation_and_serialization() -> None:
    classic = gpt2_config(attention="classic")
    assert "window_size" not in classic.model_dump()

    window = gpt2_config(attention="window", window_size=4)
    assert window.model_dump()["window_size"] == 4

    with pytest.raises(ValueError, match="window_size is required"):
        gpt2_config(attention="window")
    with pytest.raises(ValueError, match="only supported"):
        gpt2_config(attention="classic", window_size=4)
    with pytest.raises(ValueError, match="window_size"):
        gpt2_config(attention="window", window_size=0)


def test_build_attention_selects_window() -> None:
    module = build_attention(gpt2_config(attention="window", window_size=4))
    assert isinstance(module, WindowAttention)


def test_window_causality_and_strict_locality() -> None:
    torch.manual_seed(0)
    config = gpt2_config(block_size=16, n_embd=16, n_head=4, attention="window", window_size=3)
    attn = WindowAttention(config).eval()
    x = torch.randn(2, 10, 16)

    # Future tokens never affect past outputs.
    future = x.clone()
    future[:, 5:] += 5.0
    with torch.no_grad():
        base = attn(x)
        after_future = attn(future)
    torch.testing.assert_close(base[:, :5], after_future[:, :5], rtol=0.0, atol=1e-6)

    # Position 0 is outside the window [i-2, i] for i >= 3, but inside for i <= 2.
    past = x.clone()
    past[:, 0] += 5.0
    with torch.no_grad():
        after_past = attn(past)
    torch.testing.assert_close(base[:, 3:], after_past[:, 3:], rtol=0.0, atol=1e-6)
    assert not torch.allclose(base[:, 2], after_past[:, 2])


def test_full_window_matches_classic_forward_and_gradients() -> None:
    torch.manual_seed(42)
    classic_cfg = gpt2_config(block_size=16, n_embd=32, n_head=4, attention="classic")
    window_cfg = gpt2_config(block_size=16, n_embd=32, n_head=4, attention="window", window_size=16)
    classic = ClassicAttention(classic_cfg).eval()
    window = WindowAttention(window_cfg).eval()
    window.load_state_dict(classic.state_dict())

    x_c = torch.randn(2, 12, 32, requires_grad=True)
    x_w = x_c.detach().clone().requires_grad_(True)
    y_c = classic(x_c)
    y_w = window(x_w)
    torch.testing.assert_close(y_w, y_c, rtol=1e-5, atol=3e-6)

    cotangent = torch.randn_like(y_c)
    grad_c = torch.autograd.grad(y_c, [x_c, *classic.parameters()], grad_outputs=cotangent)
    grad_w = torch.autograd.grad(y_w, [x_w, *window.parameters()], grad_outputs=cotangent)
    for first, second in zip(grad_w, grad_c, strict=True):
        torch.testing.assert_close(first, second, rtol=2e-5, atol=3e-6)


def test_gpt2_window_parameter_count_matches_classic() -> None:
    classic = GPT2(gpt2_config(vocab_size=64, block_size=16, n_layer=2, n_head=4, n_embd=32))
    window = GPT2(
        gpt2_config(
            vocab_size=64,
            block_size=16,
            n_layer=2,
            n_head=4,
            n_embd=32,
            attention="window",
            window_size=8,
        )
    )
    assert sum(p.numel() for p in window.parameters()) == sum(
        p.numel() for p in classic.parameters()
    )
    tokens = torch.randint(0, 64, (2, 12))
    logits = window(tokens)
    assert logits.shape == (2, 12, 64)
    assert torch.isfinite(logits).all()


def test_window_flops_band_scaling_and_full_window_equivalence() -> None:
    def make(attention: str, window_size: int | None = None) -> TrainConfig:
        model = GPT2Config(
            vocab_size=17,
            block_size=16,
            n_embd=8,
            n_head=2,
            n_layer=2,
            attention=attention,
            window_size=window_size,
        )
        dataset = KVRetrievalConfig(vocab_size=17, input_seq_len=8, num_kv_pairs=2)
        return TrainConfig.model_construct(
            data=Path("unused"),
            model=model,
            dataset=dataset,
            schedule=Schedule(train_flops=1, batch_size=2, compile=False),
        )

    classic = estimate_step(make("classic"))
    full_window = estimate_step(make("window", window_size=8))
    half_window = estimate_step(make("window", window_size=4))

    assert full_window.total == classic.total
    assert half_window.breakdown["attention.qk"]["forward"] == (
        classic.breakdown["attention.qk"]["forward"] // 2
    )
    assert half_window.breakdown["attention.av"]["forward"] == (
        classic.breakdown["attention.av"]["forward"] // 2
    )
    assert half_window.metadata["attention"] == "window"
    assert half_window.metadata["causal_convention"] == "sliding_window_band"
    assert half_window.metadata["window_size"] == 4


def test_cli_parses_window_attention_flags() -> None:
    args = parse_train_args(
        [
            "--data",
            "data/kv_retrieval",
            "--train-flops",
            "1000",
            "--attention",
            "window",
            "--window-size",
            "64",
        ]
    )
    assert args.model.attention == "window"
    assert args.model.window_size == 64


def test_window_experiment_configs_parse() -> None:
    root = Path(__file__).resolve().parents[3] / "experiments" / "window"
    paths = sorted(root.glob("*/*.yaml"))
    assert len(paths) == 12
    for path in paths:
        args = load_experiment(path)
        assert args.model.attention == "window"
        assert args.model.window_size == 64
        assert args.schedule.train_flops == 5_000_000_000_000_000
        assert args.schedule.seed in (202, 303, 404)


def test_window_hybrid_interleaving_config_and_flops() -> None:
    cfg = gpt2_config(
        vocab_size=64,
        block_size=16,
        n_layer=4,
        n_head=4,
        n_embd=32,
        attention="window_hybrid",
        window_size=4,
        global_every=4,
    )
    assert cfg.model_dump()["window_size"] == 4
    assert cfg.model_dump()["global_every"] == 4

    with pytest.raises(ValueError, match="global_every is required"):
        gpt2_config(attention="window_hybrid", window_size=4)
    with pytest.raises(ValueError, match="global_every is only supported"):
        gpt2_config(attention="window", window_size=4, global_every=4)

    model = GPT2(cfg)
    types = [type(block.attn) for block in model.blocks]
    assert types == [WindowAttention, WindowAttention, WindowAttention, ClassicAttention]

    dataset = KVRetrievalConfig(vocab_size=64, input_seq_len=16, num_kv_pairs=2)
    classic_cost = estimate_step(
        TrainConfig.model_construct(
            data=Path("unused"),
            model=gpt2_config(vocab_size=64, block_size=16, n_layer=4, n_head=4, n_embd=32),
            dataset=dataset,
            schedule=Schedule(train_flops=1, batch_size=2, compile=False),
        )
    )
    hybrid_cost = estimate_step(
        TrainConfig.model_construct(
            data=Path("unused"),
            model=cfg,
            dataset=dataset,
            schedule=Schedule(train_flops=1, batch_size=2, compile=False),
        )
    )
    # 3 layers * W=4 + 1 layer * T=16 = 28 vs Classic 4 * 16 = 64 -> ratio 28/64 = 7/16
    assert (
        hybrid_cost.breakdown["attention.qk"]["forward"] * 16
        == classic_cost.breakdown["attention.qk"]["forward"] * 7
    )
    assert hybrid_cost.metadata["global_every"] == 4
    assert hybrid_cost.metadata["causal_convention"] == (
        "interleaved_sliding_window_and_dense_square"
    )


def test_window_hybrid_experiment_configs_parse() -> None:
    root = Path(__file__).resolve().parents[3] / "experiments" / "window_hybrid"
    paths = sorted(root.glob("*/*.yaml"))
    assert len(paths) == 12
    for path in paths:
        args = load_experiment(path)
        assert args.model.attention == "window_hybrid"
        assert args.model.window_size == 64
        assert args.model.global_every == 4
        assert args.schedule.train_flops == 5_000_000_000_000_000
        assert args.schedule.seed in (202, 303, 404)
