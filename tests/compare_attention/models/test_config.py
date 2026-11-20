"""Параметры GPT-2."""

import pytest

from tests.compare_attention.models.factories import gpt2_config


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"vocab_size": 0}, "vocab_size"),
        ({"block_size": 0}, "block_size"),
        ({"n_layer": 0}, "n_layer"),
        ({"n_head": 0}, "n_head"),
        ({"n_embd": 0}, "n_embd"),
        ({"dropout": -0.1}, "dropout"),
        ({"attention": "mamba"}, "attention"),
        ({"attention": "moba"}, "head_dim"),
        ({"attention": "moba", "n_head": 2, "n_embd": 128, "dropout": 0.1}, "dropout"),
        ({"moba_block_size": 0}, "moba_block_size"),
        ({"moba_top_k": -1}, "moba_top_k"),
        ({"n_embd": 7, "n_head": 2}, "n_head"),
    ],
)
def test_invalid_config_is_rejected(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        gpt2_config(**overrides)


def test_moba_defaults_keep_existing_checkpoint_config_compatible() -> None:
    config = gpt2_config()
    assert config.moba_block_size == 64
    assert config.moba_top_k == 3
    legacy = config.model_dump(exclude={"moba_block_size", "moba_top_k"})
    assert config.model_dump(mode="json") == legacy
    assert type(config).model_validate(legacy) == config

    custom = gpt2_config(moba_block_size=16, moba_top_k=1)
    assert type(custom).model_validate_json(custom.model_dump_json()) == custom
