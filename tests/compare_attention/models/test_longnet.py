"""LongNet configuration and checkpoint contracts."""

import json
from pathlib import Path

import pytest
import torch

from compare_attention.cli.train import parse_train_args
from compare_attention.evaluation_checkpoint import load_evaluation_model
from compare_attention.models.config import GPT2Config
from compare_attention.models.gpt2 import GPT2
from compare_attention.train.identity import parameter_fingerprint, verify_fp16_checkpoint

SCALES = ((3, 1), (5, 3), (7, 4), (5, 3))
EXPERIMENT = Path("experiments/fp16_k8_small/full/longnet/seed_42.yaml")


def _config(attention="longnet", scales=SCALES):
    return GPT2Config(
        attention=attention,
        longnet_scales=scales,
        n_layer=1,
        n_head=4,
        n_embd=128,
        vocab_size=17,
        block_size=16,
    )


@pytest.mark.parametrize("scales", [(), [(2, 2)], [(3, 1), (2, 3)], [(3, 0)], [(0, 1)]])
def test_invalid_longnet_scales_are_rejected(scales):
    with pytest.raises(ValueError, match="longnet_scales"):
        _config(scales=scales)


def test_longnet_experiment_yaml_and_json_roundtrip():
    config = parse_train_args(["--config", str(EXPERIMENT)])
    assert config.model.attention == "longnet"
    assert config.model.longnet_backend == "torchscale"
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
    assert ("longnet_backend" in serialized) == (attention == "longnet")
    model = GPT2(config).eval()
    initial = parameter_fingerprint(model)
    with torch.no_grad():
        next(model.parameters()).add_(1)
    fingerprint = parameter_fingerprint(model)
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    identity = {
        "attention": attention,
        "config": {"model": serialized},
        "initial_parameters_sha256": initial,
        "final_parameters_sha256": fingerprint,
    }
    (tmp_path / "run_identity.json").write_text(json.dumps(identity), encoding="utf-8")

    assert verify_fp16_checkpoint(tmp_path, identity) == identity["final_parameters_sha256"]
    restored, _ = load_evaluation_model(checkpoint)
    assert restored.config == config
    assert parameter_fingerprint(restored) == fingerprint

    if attention == "longnet":
        serialized.pop("longnet_backend")
        (tmp_path / "run_identity.json").write_text(json.dumps(identity), encoding="utf-8")
        with pytest.raises(ValueError, match="requires the TorchScale backend"):
            load_evaluation_model(checkpoint)
        with pytest.raises(ValueError, match="requires the TorchScale backend"):
            verify_fp16_checkpoint(tmp_path, identity)


@pytest.mark.parametrize("changes", [{"n_embd": 64}, {"dropout": 0.1}])
def test_longnet_requires_head_dim_32_and_zero_dropout(changes):
    with pytest.raises(ValueError, match="head_dim 32 and zero dropout"):
        GPT2Config.model_validate({**_config().model_dump(), **changes})


def test_longnet_rejects_the_old_backend():
    with pytest.raises(ValueError, match="longnet_backend"):
        GPT2Config.model_validate({**_config().model_dump(), "longnet_backend": "torch"})
