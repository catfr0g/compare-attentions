"""Versioned algorithmic training cost; no model construction or execution."""

from dataclasses import asdict, dataclass

from compare_attention.data.config import KVRetrievalConfig
from compare_attention.data.permutation import PermutationConfig
from compare_attention.data.selective_count import SelectiveCountConfig
from compare_attention.data.sorting import SortingConfig
from compare_attention.data.tiny_shakespeare import CharacterLMConfig
from compare_attention.data.tracking import RulerConfig, StateRecallConfig
from compare_attention.models.config import GPT2Config
from compare_attention.train.config import (
    DELTA_CHUNKED_ABOVE,
    ComparisonAxis,
    Schedule,
    TrainConfig,
)
from compare_attention.train.flops_delta import delta_attention_cost

POLICY = "algorithmic_matmul_conv_v2"
MOBA_POLICY = "algorithmic_matmul_conv_moba_v1"


@dataclass(frozen=True)
class StepFlops:
    """Count of included operations in one complete training batch."""

    policy: str
    forward: int
    backward: int
    total: int
    breakdown: dict[str, dict[str, int]]
    metadata: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        """Return a detached JSON-compatible schema, including policy identity."""
        return asdict(self)


def _validate(config: TrainConfig) -> None:
    """Revalidate even model_copy/model_construct inputs without reading data."""
    # Exact types reject architecture subclasses whose added operations are not modeled.
    # pylint: disable=unidiomatic-typecheck
    if type(config) is not TrainConfig:
        raise NotImplementedError("only the repository TrainConfig GPT2 architecture is supported")
    for value, kind in (
        (config.model, GPT2Config),
        (config.schedule, Schedule),
    ):
        if type(value) is not kind:
            raise NotImplementedError(f"unsupported configuration type: {type(value).__name__}")
        kind.model_validate(value.model_dump(), strict=True)
    if type(config.dataset) not in (
        KVRetrievalConfig,
        CharacterLMConfig,
        SelectiveCountConfig,
        PermutationConfig,
        RulerConfig,
        StateRecallConfig,
        SortingConfig,
    ):
        raise NotImplementedError(f"unsupported dataset type: {type(config.dataset).__name__}")
    type(config.dataset).model_validate(config.dataset.model_dump(), strict=True)
    model, schedule, dataset = config.model, config.schedule, config.dataset
    if schedule.axis != ComparisonAxis.TRAIN_FLOPS:
        raise NotImplementedError("only train_flops is supported")
    if model.vocab_size != dataset.vocab_size:
        raise ValueError("vocab_size must match the dataset")
    if model.block_size < dataset.input_seq_len:
        raise ValueError("block_size must cover the dataset sequence")
    if schedule.batch_size > dataset.n_train:
        raise ValueError("batch_size must not exceed the training split")
    if model.attention == "moba" and schedule.dtype != "float16":
        raise ValueError("MoBA training requires dtype float16")
    if model.attention == "longnet" and schedule.dtype != "float16":
        raise ValueError("TorchScale LongNet training requires dtype float16")
    if (
        model.attention == "deltanet"
        and dataset.input_seq_len > DELTA_CHUNKED_ABOVE
        and schedule.dtype not in ("bfloat16", "float16")
    ):
        raise ValueError("deltanet sequences longer than 64 require bfloat16 or float16")


def _moba_attention_cost(batch: int, time: int, model: GPT2Config):
    block_size = model.moba_block_size
    past_candidates = (time - 1) // block_size
    past_top_k = model.moba_top_k - 1
    routed = past_candidates > 0 and past_top_k > 0
    contraction = 2 * batch * model.n_embd * model.n_layer
    gate = 0
    pairs = time * time
    if routed:
        # The gate is dense over every token and all nonfinal blocks in the batch.
        gate = contraction * time * batch * past_candidates
        pairs = sum(
            length * (length + min(block, past_top_k) * block_size)
            for block, start in enumerate(range(0, time, block_size))
            for length in (min(block_size, time - start),)
        )
    qk = contraction * pairs
    return {
        "attention.routing": {"forward": gate, "backward": 0},
        "attention.qk": {"forward": qk, "backward": 2 * qk},
        "attention.av": {"forward": qk, "backward": 2 * qk},
        "attention.qk_recompute": {"forward": 0, "backward": 2 * qk},
    }, {
        "block_size": block_size,
        "top_k_including_current": model.moba_top_k,
        "path": "routed" if routed else "whole_sequence_causal",
    }


def _longnet_group_squares(model: GPT2Config, time: int) -> int:
    squares = 0
    for segment, stride in model.longnet_scales:
        full, tail = divmod(time, segment)
        for head in range(model.n_head):
            offset = head % stride
            length = (segment + stride - 1 - offset) // stride
            tail_length = (tail + stride - 1 - offset) // stride
            squares += full * length**2 + tail_length**2
    return squares


def _window_attention_span(model: GPT2Config, time: int) -> int:
    if model.window_size is None:
        raise ValueError("window_size is required for window attention variants")
    n_global = (
        model.n_layer // model.global_every
        if model.attention == "window_hybrid" and model.global_every is not None
        else 0
    )
    return (model.n_layer - n_global) * min(time, model.window_size) + n_global * time


def _build_metadata(
    model: GPT2Config,
    global_batch: int,
    time: int,
    routing: dict[str, object] | None,
    group_squares: int,
) -> tuple[str, dict[str, object]]:
    metadata: dict[str, object] = {
        "schema_version": 1,
        "shape": {
            "batch_size": global_batch,
            "sequence_length": time,
            "hidden_size": model.n_embd,
            "num_heads": model.n_head,
            "num_layers": model.n_layer,
            "vocab_size": model.vocab_size,
        },
        "attention": model.attention,
        "architecture": "repository_gpt2_v1",
        "included": (
            ["dense_matmul"]
            if model.attention == "classic"
            else ["dense_matmul", "convolution", "delta_core_contractions"]
        ),
        "mac_flops": 2,
        "causal_convention": (
            "dense_square" if model.attention == "classic" else "fla_causal_recurrence_or_chunk64"
        ),
        "padding_convention": "logical_tokens_no_kernel_padding",
        "recompute": ("none" if model.attention == "classic" else "fla_default_backward_recompute"),
        "excluded": [
            "optimizer",
            "non_contraction_elementwise",
            "non_contraction_reductions",
            "embedding_gather_scatter",
            "loss",
            "validation",
            "kernel_padding",
            "hardware_instructions",
        ],
    }
    policy = POLICY
    if routing is not None:
        policy = MOBA_POLICY
        metadata.update(
            included=["dense_matmul", "moba_routing_matmul", "moba_block_matmul"],
            causal_convention="dense_square_within_causal_group",
            recompute="ssiu_qk_recomputed_in_each_backward_kernel",
            routing=routing,
        )
    elif model.attention == "longnet":
        metadata.update(
            included=["dense_matmul"],
            causal_convention="dense_square",
            recompute="none",
            longnet_scales=[list(scale) for scale in model.longnet_scales],
            longnet_group_length_squared_sum=group_squares,
            longnet_matmul_forward_formula="2 * batch_size * head_dim * num_layers * sum(g^2)",
        )
    elif model.attention == "window":
        metadata.update(
            included=["dense_matmul"],
            causal_convention="sliding_window_band",
            recompute="none",
            window_size=model.window_size,
        )
    elif model.attention == "window_hybrid":
        metadata.update(
            included=["dense_matmul"],
            causal_convention="interleaved_sliding_window_and_dense_square",
            recompute="none",
            window_size=model.window_size,
            global_every=model.global_every,
        )
    return policy, metadata


def _attention_breakdown(
    model: GPT2Config, batch: int, time: int
) -> tuple[dict[str, dict[str, int]], dict[str, object] | None, int]:
    width = model.n_embd
    breakdown: dict[str, dict[str, int]] = {}
    routing = None
    group_squares = 0
    if model.attention in ("classic", "moba", "longnet", "window", "window_hybrid"):
        for name, outputs in (("attention.qkv", 3 * width), ("attention.output", width)):
            forward = 2 * batch * time * width * outputs * model.n_layer
            breakdown[name] = {"forward": forward, "backward": 2 * forward}
    if model.attention in ("classic", "longnet"):
        group_squares = (
            _longnet_group_squares(model, time)
            if model.attention == "longnet"
            else model.n_head * time**2
        )
        for name in ("attention.qk", "attention.av"):
            forward = 2 * batch * (width // model.n_head) * model.n_layer * group_squares
            breakdown[name] = {"forward": forward, "backward": 2 * forward}
    elif model.attention in ("window", "window_hybrid"):
        span = _window_attention_span(model, time)
        for name in ("attention.qk", "attention.av"):
            forward = 2 * batch * time * width * span
            breakdown[name] = {"forward": forward, "backward": 2 * forward}
    elif model.attention == "moba":
        moba_cost, routing = _moba_attention_cost(batch, time, model)
        breakdown.update(moba_cost)
    else:
        breakdown.update(
            {
                f"attention.{name}": {key: value * model.n_layer for key, value in term.items()}
                for name, term in delta_attention_cost(batch, time, width, model.n_head).items()
            }
        )
    return breakdown, routing, group_squares


def _add_mlp_and_head(
    breakdown: dict[str, dict[str, int]], model: GPT2Config, tokens: int
) -> None:
    width = model.n_embd
    for name, inputs, outputs, layers in (
        ("mlp.expand", width, 4 * width, model.n_layer),
        ("mlp.contract", 4 * width, width, model.n_layer),
        ("lm_head", width, model.vocab_size, 1),
    ):
        forward = 2 * tokens * inputs * outputs * layers
        breakdown[name] = {"forward": forward, "backward": 2 * forward}


def estimate_step(config: TrainConfig, *, world_size: int = 1) -> StepFlops:
    """Price one optimizer step across equally sized data-parallel ranks."""
    _validate(config)
    model = config.model
    global_batch = config.schedule.batch_size
    if world_size < 1 or global_batch % world_size:
        raise ValueError("global batch must be divisible by a positive world_size")
    batch = global_batch // world_size
    time = config.dataset.input_seq_len
    breakdown, routing, group_squares = _attention_breakdown(model, batch, time)
    _add_mlp_and_head(breakdown, model, batch * time)
    # Evaluate nonlinear operators on the rank-local shape before summing work.
    for term in breakdown.values():
        term["forward"] *= world_size
        term["backward"] *= world_size
    forward = sum(term["forward"] for term in breakdown.values())
    backward = sum(term["backward"] for term in breakdown.values())
    policy, metadata = _build_metadata(model, global_batch, time, routing, group_squares)
    return StepFlops(policy, forward, backward, forward + backward, breakdown, metadata)
