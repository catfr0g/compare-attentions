"""Размер GPT-2 и выбор механизма внимания."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

AttentionName = Literal["classic", "deltanet", "moba", "longnet", "window", "window_hybrid"]
_PositiveInt = Annotated[int, Field(strict=True, ge=1)]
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
    longnet_scales: tuple[tuple[_PositiveInt, _PositiveInt], ...] = Field(
        default=(), exclude_if=lambda scales: not scales
    )
    # Keep the backend marker in serialized LongNet checkpoints.
    longnet_backend: Literal["torchscale"] | None = Field(
        default=None, validate_default=True, exclude_if=lambda backend: backend is None
    )
    window_size: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    global_every: int | None = Field(default=None, ge=2, exclude_if=lambda value: value is None)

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

    @field_validator("longnet_backend", mode="before")
    @classmethod
    def _longnet_backend(cls, backend: object, info: ValidationInfo) -> object:
        if backend is None and info.data.get("attention") == "longnet":
            return "torchscale"
        return backend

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

    @model_validator(mode="after")
    def _validate_longnet(self) -> GPT2Config:
        if self.attention != "longnet":
            if self.longnet_scales or self.longnet_backend is not None:
                raise ValueError("longnet_scales and longnet_backend require attention='longnet'")
            return self
        if any(stride > segment for segment, stride in self.longnet_scales):
            raise ValueError("longnet_scales require stride <= segment length")
        if not any(stride == 1 for _, stride in self.longnet_scales):
            raise ValueError("longnet_scales require at least one scale with stride 1")
        if self.n_embd // self.n_head != 32 or self.dropout != 0:
            raise ValueError("TorchScale LongNet requires head_dim 32 and zero dropout")
        return self

    @model_validator(mode="after")
    def _validate_window(self) -> GPT2Config:
        if self.attention == "window":
            if self.window_size is None:
                raise ValueError("window_size is required when attention is 'window'")
            if self.global_every is not None:
                raise ValueError("global_every is only supported when attention is 'window_hybrid'")
        elif self.attention == "window_hybrid":
            if self.window_size is None:
                raise ValueError("window_size is required when attention is 'window_hybrid'")
            if self.global_every is None:
                raise ValueError("global_every is required when attention is 'window_hybrid'")
        else:
            if self.window_size is not None:
                raise ValueError("window_size is only supported for window attention variants")
            if self.global_every is not None:
                raise ValueError("global_every is only supported when attention is 'window_hybrid'")
        return self

    @classmethod
    def from_checkpoint(cls, config: dict) -> GPT2Config:
        if config.get("attention") == "longnet" and config.get("longnet_backend") != "torchscale":
            raise ValueError("LongNet checkpoint requires the TorchScale backend")
        return cls.model_validate(config)


CHECKPOINT_OPTIONAL_MODEL_FIELDS = {
    "longnet_scales",
    "longnet_backend",
    "moba_block_size",
    "moba_top_k",
    "window_size",
    "global_every",
}
