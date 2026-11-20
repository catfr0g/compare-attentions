"""Размер GPT-2 и выбор механизма внимания."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

AttentionName = Literal["classic", "deltanet", "longnet"]
_LongNetBackend = Literal["torch", "torchscale"]
_PositiveInt = Annotated[int, Field(strict=True, ge=1)]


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
    longnet_scales: tuple[tuple[_PositiveInt, _PositiveInt], ...] = Field(
        default=(), exclude_if=lambda scales: not scales
    )
    longnet_backend: _LongNetBackend = Field(
        default="torch", exclude_if=lambda backend: backend == "torch"
    )
    longnet_detach_scale_weights: bool = Field(default=False, exclude_if=lambda detach: not detach)

    @model_validator(mode="after")
    def _heads_divide_width(self) -> GPT2Config:
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        return self

    @model_validator(mode="after")
    def _validate_longnet(self) -> GPT2Config:
        if self.attention != "longnet":
            if self.longnet_scales or self.longnet_backend != "torch":
                raise ValueError("longnet_scales and longnet_backend require attention='longnet'")
            if self.longnet_detach_scale_weights:
                raise ValueError("longnet_detach_scale_weights requires attention='longnet'")
            return self
        if any(stride > segment for segment, stride in self.longnet_scales):
            raise ValueError("longnet_scales require stride <= segment length")
        if not any(stride == 1 for _, stride in self.longnet_scales):
            raise ValueError("longnet_scales require at least one scale with stride 1")
        if self.longnet_backend == "torchscale":
            if self.n_embd // self.n_head != 32 or self.dropout != 0:
                raise ValueError("TorchScale LongNet requires head_dim 32 and zero dropout")
        return self


CHECKPOINT_OPTIONAL_MODEL_FIELDS = {
    "longnet_scales",
    "longnet_backend",
    "longnet_detach_scale_weights",
}
