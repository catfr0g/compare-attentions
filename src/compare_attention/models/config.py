"""Размер GPT-2 и выбор механизма внимания."""

from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

AttentionName = Literal["classic", "deltanet", "moba"]
MOBA_HEAD_DIMS = (32, 64, 96, 128)
_MOBA_BLOCK_SIZE = 64
_MOBA_TOP_K = 3


class GPT2Config(BaseModel):
    """Каркас GPT-2. ``attention`` подменяет только блок внимания."""

    model_config = ConfigDict(frozen=True)

    vocab_size: int = Field(default=8192, ge=1)
    block_size: int = Field(default=512, ge=1)
    n_layer: int = Field(default=12, ge=1)
    n_head: int = Field(default=12, ge=1)
    n_embd: int = Field(default=768, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    bias: bool = True
    attention: AttentionName = "classic"
    moba_block_size: int = Field(default=_MOBA_BLOCK_SIZE, ge=1)
    moba_top_k: int = Field(default=_MOBA_TOP_K, ge=1, description="Includes the current block")

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        payload = handler(self)
        # Keep the config stored in existing checkpoints comparable on resume.
        if info.mode == "json" and self.attention != "moba":
            if payload.get("moba_block_size") == _MOBA_BLOCK_SIZE:
                payload.pop("moba_block_size")
            if payload.get("moba_top_k") == _MOBA_TOP_K:
                payload.pop("moba_top_k")
        return payload

    @model_validator(mode="after")
    def _heads_divide_width(self) -> GPT2Config:
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.attention == "moba":
            if self.n_embd // self.n_head not in MOBA_HEAD_DIMS:
                raise ValueError(f"MoBA requires head_dim in {MOBA_HEAD_DIMS}")
            if self.dropout != 0:
                raise ValueError("MoBA requires zero attention dropout")
        return self


CHECKPOINT_OPTIONAL_MODEL_FIELDS = {
    "moba_block_size",
    "moba_top_k",
}
