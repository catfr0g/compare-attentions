"""Benchmark LongNet attention and GPT-2 training on a single Tesla T4."""

import argparse
import gc
import json
import statistics
import time
from contextlib import nullcontext
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from compare_attention.data.config import IGNORE_INDEX, KVRetrievalConfig
from compare_attention.data.sampling import gap_probabilities, generate_split
from compare_attention.models import _longnet_torchscale
from compare_attention.models._longnet_cutlass import cutlass_attention
from compare_attention.models.attention import build_attention
from compare_attention.models.config import GPT2Config
from compare_attention.models.gpt2 import GPT2
from compare_attention.models.longnet import _group_indices
from compare_attention.train.compiler import compilation_phase, compile_model
from compare_attention.train.precision import Precision

EXPERIMENT = Path("experiments/fp16_k8_small/full/longnet/seed_42.yaml")
VARIANTS = (
    ("torch", False),
    ("torchscale", False),
    ("torch", True),
)


def _measure(step, warmup, steps, tokens):
    for index in range(warmup):
        step(index)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for index in range(warmup, warmup + steps):
        start = time.perf_counter()
        step(index)
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    seconds = statistics.median(samples)
    return {
        "median_step_ms": 1000 * seconds,
        "tokens_per_second": tokens / seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "samples_ms": [sample * 1000 for sample in samples],
    }


def _attention_step(module, x, upstream, _index):
    module.zero_grad(set_to_none=True)
    x.grad = None
    with torch.autocast("cuda", dtype=torch.float16):
        output = module(x)
    output.backward(upstream)


def _training_step(module, optimizer, precision, data, index):
    optimizer.zero_grad(set_to_none=True)
    x, y = data
    with compilation_phase("training"), precision.autocast():
        logits = module(x[index])
        loss = F.cross_entropy(logits.flatten(0, 1), y[index].flatten(), ignore_index=IGNORE_INDEX)
    precision.backward_step(loss, optimizer)


def _batches(experiment, count):
    model, schedule = experiment["model"], experiment["schedule"]
    config = KVRetrievalConfig(
        vocab_size=model["vocab_size"],
        input_seq_len=model["block_size"],
        num_kv_pairs=experiment["kv"]["num_kv_pairs"],
    )
    rng = np.random.default_rng(schedule["seed"])
    probs = gap_probabilities(config.input_seq_len, config.num_kv_pairs, config.power_a)
    arrays = generate_split(
        rng, count * schedule["batch_size"], config, probs, set(), split_name="benchmark"
    )
    return tuple(
        torch.from_numpy(array).cuda().reshape(count, -1, config.input_seq_len) for array in arrays
    )


def _indexed_scale(q, k, v, segment, stride):
    """Measure the same CUTLASS kernels with the baseline's grouped indexing."""
    batch, heads, time, dim = q.shape
    output = q.new_zeros(batch, heads * time, dim)
    lse = q.new_full((batch, heads * time), -torch.inf, dtype=torch.float32)
    for head_index, positions in _group_indices(time, heads, segment, stride, q.device):
        selected, segments, length = positions.shape
        packed = tuple(
            x[:, head_index, positions]
            .permute(0, 2, 3, 1, 4)
            .reshape(batch * segments, length, selected, dim)
            .contiguous()
            for x in (q, k, v)
        )
        attended, normalizers = cutlass_attention(*packed)
        attended = attended.reshape(batch, segments, length, selected, dim).permute(0, 3, 1, 2, 4)
        indices = (head_index * time + positions).reshape(-1)
        output = output.index_copy(1, indices, attended.reshape(batch, indices.numel(), dim))
        normalizers = normalizers[..., :length].reshape(batch, segments, selected, length)
        normalizers = normalizers.transpose(1, 2).reshape(batch, indices.numel())
        lse = lse.index_copy(1, indices, normalizers)
    return output.reshape_as(q), lse.reshape(batch, heads, time)


def _profile_layout(module, x, upstream):
    # Profile separately from the timings, with the CUDA allocator already warmed up.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        _attention_step(module, x, upstream, 0)
        torch.cuda.synchronize()
    return profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=20)


def _run(experiment, weights, data, synthetic, args, variant, compiled, scope):
    backend, detach = variant
    indexed = backend == "cutlass_indexed"
    backend = "torchscale" if indexed else backend
    config = dict(experiment["model"])
    if backend == "classic":
        config["attention"] = "classic"
        config.pop("longnet_scales")
        config.pop("longnet_backend", None)
        config.pop("longnet_detach_scale_weights", None)
    else:
        config.update(longnet_backend=backend, longnet_detach_scale_weights=detach)
    model_config = GPT2Config.model_validate(config)
    compiler = {}
    precision = None
    if scope == "attention":
        module = build_attention(model_config).cuda()
        module.load_state_dict(
            {
                key.removeprefix("blocks.0.attn."): value
                for key, value in weights.items()
                if key.startswith("blocks.0.attn.")
            }
        )
        x, upstream = synthetic
        runner = compile_model(module, compiled, compiler)

        def step(index):
            with compilation_phase("training"):
                _attention_step(runner, x, upstream, index)
    else:
        module = GPT2(model_config).cuda()
        module.load_state_dict(weights)
        optim = experiment["optim"]
        optimizer = torch.optim.AdamW(
            module.parameters(), lr=optim["learning_rate"], weight_decay=optim["weight_decay"]
        )
        precision = Precision(
            torch.device("cuda"), max_scale=experiment["schedule"]["amp_max_scale"]
        )
        runner = compile_model(module, compiled, compiler)
        step = partial(_training_step, runner, optimizer, precision, data)

    layout = (
        patch.object(_longnet_torchscale, "attend_scale", _indexed_scale)
        if indexed
        else nullcontext()
    )
    with layout:
        timings = _measure(step, args.warmup, args.steps, data[0][0].numel())
        if args.profile and scope == "attention" and backend == "torchscale" and not compiled:
            profile = _profile_layout(module, *synthetic)
        else:
            profile = None
    row = dict(
        timings,
        scope=scope,
        backend=variant[0],
        detach_scale_weights=(detach or backend == "torchscale"),
        compiled=compiled,
        compiler=compiler,
    )
    if compiled and not compiler["successful_training_backend_invocations"]:
        raise RuntimeError("Inductor did not compile a training graph")
    if precision is not None:
        if (
            precision.skipped_optimizer_steps
            or precision.optimizer_steps != args.warmup + args.steps
        ):
            raise RuntimeError("A training optimizer step was skipped")
        row["optimizer_steps"] = precision.optimizer_steps
    if profile is not None:
        row["layout_profile"] = profile
    synthetic[0].grad = None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=EXPERIMENT)
    parser.add_argument("--output", type=Path, default=Path("longnet-t4-benchmark.json"))
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument("--compare-indexed-layout", action="store_true")
    comparisons.add_argument(
        "--classic-vs-torchscale",
        action="store_true",
        help="compare dense ClassicAttention and TorchScale using the same run",
    )
    args = parser.parse_args()
    if min(args.warmup, args.steps, args.repeats) < 1:
        parser.error("warmup, steps and repeats must be positive")
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (7, 5)
        or "T4" not in torch.cuda.get_device_name()
    ):
        parser.error("requires a Tesla T4")

    experiment = yaml.safe_load(args.experiment.read_text(encoding="utf-8"))
    torch.manual_seed(experiment["schedule"]["seed"])
    torch.set_float32_matmul_precision("highest")
    weights = GPT2(GPT2Config.model_validate(experiment["model"])).state_dict()
    batches = _batches(experiment, args.warmup + args.steps)
    shape = (*batches[0].shape[1:], experiment["model"]["n_embd"])
    x = torch.randn(shape, device="cuda", requires_grad=True)
    upstream = torch.randn(shape, dtype=torch.float16, device="cuda")
    report = {
        "runtime": {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "xformers": version("xformers"),
            "triton": version("triton"),
        },
        "warmup": args.warmup,
        "steps": args.steps,
        "repeats": args.repeats,
        "experiment": experiment,
        "rows": [],
    }
    print(json.dumps(report["runtime"]), flush=True)
    variants = VARIANTS
    if args.classic_vs_torchscale:
        variants = (("classic", False), ("torchscale", False))
    elif args.compare_indexed_layout:
        variants = (*variants, ("cutlass_indexed", False))
    for scope in ("attention", "training"):
        for compiled in (False, True):
            for repeat in range(args.repeats):
                order = variants if repeat % 2 == 0 else reversed(variants)
                for variant in order:
                    # Each fresh runner gets its own Dynamo recompile budget.
                    if compiled:
                        torch.compiler.reset()
                    torch.set_float32_matmul_precision("highest")
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"{scope} compile={compiled} repeat={repeat + 1} {variant}", flush=True)
                    row = _run(
                        experiment, weights, batches, (x, upstream), args, variant, compiled, scope
                    )
                    report["rows"].append(dict(row, repeat=repeat + 1))
                    args.output.write_text(
                        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                    )
                    print(
                        json.dumps(
                            {key: value for key, value in row.items() if key != "layout_profile"}
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
