"""LongNet matches a causal dense reference with repeated keys across scales."""

import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from compare_attention.cli.train import parse_train_args
from compare_attention.data.config import KVRetrievalConfig
from compare_attention.evaluation_checkpoint import load_evaluation_model
from compare_attention.models.attention import build_attention
from compare_attention.models.config import GPT2Config
from compare_attention.models.gpt2 import GPT2
from compare_attention.train.config import Schedule, TrainConfig
from compare_attention.train.flops import estimate_step
from compare_attention.train.identity import parameter_fingerprint, verify_fp16_checkpoint

SCALES = ((3, 1), (5, 3), (7, 4), (5, 3))
EXPERIMENT = Path("experiments/fp16_k8_small/full/longnet/seed_42.yaml")


def _config(attention="longnet", scales=SCALES):
    return GPT2Config(
        attention=attention,
        longnet_scales=scales,
        n_layer=1,
        n_head=4,
        n_embd=12,
        vocab_size=17,
        block_size=16,
    )


def _dense_reference(x, layer, scales):
    batch, time, width = x.shape
    heads = layer.num_heads
    head_dim = width // heads
    projections = F.linear(x, layer.in_proj_weight, layer.in_proj_bias).chunk(3, dim=-1)
    q, k, v = (projection.reshape(batch, time, heads, head_dim) for projection in projections)
    rows = []
    for query in range(time):
        outputs = []
        for head in range(heads):
            keys = []
            for segment, stride in scales:
                start = query // segment * segment
                offset = head % stride
                if (query - start) % stride == offset:
                    keys.extend(range(start + offset, query + 1, stride))
            scores = (q[:, query, head, None] * k[:, keys, head]).sum(dim=-1) * head_dim**-0.5
            outputs.append((scores.softmax(dim=-1).unsqueeze(-1) * v[:, keys, head]).sum(dim=1))
        rows.append(torch.cat(outputs, dim=-1))
    return layer.out_proj(torch.stack(rows, dim=1))


@pytest.mark.parametrize("time", [1, 8, 11])
def test_longnet_matches_dense_reference_outputs_and_gradients(time):
    # Unequal groups, head offsets, repeated keys and tails shorter than the stride.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        attention = build_attention(_config()).double()
        x = torch.randn(2, time, 12, dtype=torch.float64, requires_grad=True)
        actual = attention(x)
        expected = _dense_reference(x, attention.layer, SCALES)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        upstream = torch.randn_like(actual)
        inputs = (x, *attention.parameters())
        for result, reference in zip(
            torch.autograd.grad(actual, inputs, upstream),
            torch.autograd.grad(expected, inputs, upstream),
            strict=True,
        ):
            torch.testing.assert_close(result, reference, atol=1e-12, rtol=1e-12)


def test_longnet_future_tokens_do_not_change_prefix():
    attention = build_attention(_config()).eval()
    x = torch.randn(2, 11, 12)
    changed = x.clone()
    changed[:, 6:] = torch.randn_like(changed[:, 6:])
    torch.testing.assert_close(attention(x)[:, :6], attention(changed)[:, :6])


def test_longnet_one_full_scale_matches_classic():
    classic = build_attention(_config("classic", ())).double().eval()
    longnet = build_attention(_config(scales=((11, 1),))).double().eval()
    longnet.load_state_dict(classic.state_dict())
    x = torch.randn(2, 11, 12, dtype=torch.float64)
    torch.testing.assert_close(longnet(x), classic(x), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("scales", [(), [(2, 2)], [(3, 1), (2, 3)], [(3, 0)], [(0, 1)]])
def test_invalid_longnet_scales_are_rejected(scales):
    with pytest.raises(ValueError, match="longnet_scales"):
        _config(scales=scales)


def test_longnet_experiment_yaml_and_json_roundtrip():
    config = parse_train_args(["--config", str(EXPERIMENT)])
    assert config.model.attention == "longnet"
    assert config.model.longnet_scales == ((64, 1), (256, 2), (512, 4))
    assert GPT2Config.model_validate_json(config.model.model_dump_json()) == config.model

    override = parse_train_args(
        ["--config", str(EXPERIMENT), "--longnet-scales", "5", "1", "8", "3"]
    )
    assert override.model.longnet_scales == ((5, 1), (8, 3))


@pytest.mark.parametrize("attention", ["classic", "longnet"])
def test_checkpoint_compatibility(tmp_path, attention):
    config = _config(attention, SCALES if attention == "longnet" else ())
    serialized = config.model_dump(mode="json")
    assert ("longnet_scales" in serialized) == (attention == "longnet")
    model = GPT2(config).eval()
    initial = parameter_fingerprint(model)
    x = torch.randint(config.vocab_size, (2, 7))
    optimizer = torch.optim.AdamW(model.parameters())
    model(x).square().mean().backward()
    optimizer.step()
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    identity = {
        "attention": attention,
        "config": {"model": serialized},
        "initial_parameters_sha256": initial,
        "final_parameters_sha256": parameter_fingerprint(model),
    }
    (tmp_path / "run_identity.json").write_text(json.dumps(identity), encoding="utf-8")

    assert verify_fp16_checkpoint(tmp_path, identity) == identity["final_parameters_sha256"]
    restored, _ = load_evaluation_model(checkpoint)
    assert restored.config == config
    torch.testing.assert_close(restored.eval()(x), model(x), atol=0, rtol=0)


def test_torchscale_is_selectable_from_cli_and_checkpoint_config():
    args = parse_train_args(["--config", str(EXPERIMENT), "--longnet-backend", "torchscale"])
    assert args.model.longnet_backend == "torchscale"
    rebuilt = GPT2Config.model_validate_json(args.model.model_dump_json())
    assert rebuilt == args.model
    assert GPT2(rebuilt).blocks[0].attn.detach_scale_weights


def test_longnet_backends_share_cost_for_incomplete_groups():
    model = GPT2Config(
        vocab_size=17,
        block_size=4,
        n_embd=64,
        n_head=2,
        n_layer=1,
        attention="longnet",
        longnet_scales=((3, 1), (3, 2)),
    )
    config = TrainConfig.model_construct(
        data=Path("unused"),
        model=model,
        dataset=KVRetrievalConfig(vocab_size=17, input_seq_len=4, num_kv_pairs=1),
        schedule=Schedule(train_flops=1, batch_size=2, compile=False, dtype="float16"),
    )
    # Stride 1 contributes 2*(3²+1²). Stride 2 contributes 2²+1²+1²+0².
    ref = estimate_step(config)
    assert ref.metadata["longnet_group_length_squared_sum"] == 26
    assert (
        ref.breakdown["attention.qk"]
        == ref.breakdown["attention.av"]
        == {
            "forward": 3328,
            "backward": 6656,
        }
    )
    for variant in ({"longnet_backend": "torchscale"}, {"longnet_detach_scale_weights": True}):
        model = config.model.model_copy(update=variant)
        assert estimate_step(config.model_copy(update={"model": model})) == ref
