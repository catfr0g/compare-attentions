"""Prepare private Kaggle kernels for Sorting and the four-task MoBA series."""

import argparse
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

ATTENTIONS = ("moba", "longnet")
SEEDS = (202, 303, 404)
TRAIN_FLOPS = 5_000_000_000_000_000
RUNTIME_REVISION = "37448cd-moba-flops"
PROJECT_WHEEL_SHA256 = "637de872f394dd13ca6fd1a7a7b3d3b925e2e14acc7b8520297f7461e3a3751d"
DISTRIBUTED_SHA256 = "32f7fc6b29f3454b501fb08aece1a7d5f2e66fb214c77fb8cf580d91ebc9877a"
DATASET = "konstantinkornilov/kv-attention-37448cd-smoke"
DATA_ARGS = ("--seed=1337", "--n-train=100000", "--n-val=1000", "--n-test=1000")
# Array hashes from the completed Sorting Classic DDP run, seed 404.
DATA_SHA256 = {
    "train_inputs.npy": "00f204e2c258c8a0c9da73d4098cceaf2b75c8d3135b4b70c85c0ba04476c4d1",
    "train_labels.npy": "8a42b0e8250de8b7c6d257c4f281472429ec272a8b85d02cda91f15076851bd6",
    "val_inputs.npy": "8ac0962fc6a17bf6edb78aca11a77a6e636f553adf329f0fc2f84115ad66d2f3",
    "val_labels.npy": "ca2674ee08c93ca6ce86912b7d79ba4afb69221b4ca67b992b7d5ed76d3d9d0a",
    "test_inputs.npy": "f7b9216607666ef3fdd0dc7d0a5b8db6e779ee2bb88c1e6fbca96dc46c9e6aa4",
    "test_labels.npy": "b6c507f83f3a6fc3e117140fc05a84140572815400b878812c6b43ff4737a7d8",
}
TEST_METRICS = ("generated_answer_exact_match", "generated_position_accuracy", "loss")
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_OUTPUT = Path("/kaggle/working")
KAGGLE_TEMP = Path("/kaggle/temp")
KERNEL_RUN = None
MOBA_DATASET = "konstantinkornilov/sorting-moba-ddp-37448cd-flops-wheel"
MOBA_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
)
MOBA_WHEEL_SHA256 = "6f69cbfbb5691ee12bd723c4ca82ae551cbc0e183fd44504651f752e25471751"
MOBA_TASKS = {
    "sorting": ("sorting", 128, 512, 8, 16, 10069),
    "mqar-k64": ("kv_retrieval", 512, 512, 8192, 64, 1157),
    "tiny-shakespeare": ("tiny_shakespeare_char", 512, 512, 65, 64, 2412),
    "ruler": ("ruler_variable_tracking", 128, 128, 116, 32, 10188),
}
MOBA_SESSION_TASKS = {
    "sorting-mqar": ("sorting", "mqar-k64"),
    "ruler-tiny": ("ruler", "tiny-shakespeare"),
}
MQAR_DATA_CONFIG = {
    "vocab_size": 8192,
    "input_seq_len": 512,
    "num_kv_pairs": 64,
    "power_a": 0.01,
    "n_train": 100_000,
    "n_val": 1000,
    "n_test": 1000,
    "seed": 1337,
}
TINY_DATA_SHA256 = {
    "input.txt": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    "train_inputs.npy": "b3a2037ad072856f65ef994234f723e4e44bc786fffb36665b389b80fa471134",
    "train_labels.npy": "da3feadc30b25ae20e9694dab74b7bb05ecba6cb58ddc06ace55317fd6f6332c",
    "val_inputs.npy": "fbb43342b77ce24f908e6ddd3bf1b87a6fff46c33832288470ffe02121193f8b",
    "val_labels.npy": "2fb2968f57a400e49e34f0fb139d7b317902bd5251131c3c12751f44fb26f630",
    "test_inputs.npy": "e8d4d0096538e9475519eb0975d19277bed5ad988b0d181b6b47686fe235b740",
    "test_labels.npy": "3f44021b44c1f69f1079f18ffc3cbc95099b0057e87d81e8635ecb5c2d31195c",
}
RULER_DATA_SHA256 = {
    "train_inputs.npy": "5c4d140cdd7d4337656fb22a7cc25f20cb1f442c54e0937a994d35e6b564d55e",
    "train_labels.npy": "03da2fca90185ac3c530c1ca3f7a9763ff90dd5f748e3634b8695648a088fa52",
    "val_inputs.npy": "5652ede8f3ccb56a037be5d652e1d1006f10987e02068644672c819800e05f3d",
    "val_labels.npy": "4fea623e665ea942faf7ea023bd1845c98ea8e79238306c734955720e2e7640d",
    "test_inputs.npy": "3014c0e73a80e43b30a18c403ca8ef8c19ec8b84a987e86f1c29d20d7390a7cb",
    "test_labels.npy": "509299c2693e90f2420267e328eac0f6f65517c79d0acd4774e73daf6a60715b",
}
MOBA_TEST_METRICS = {
    "sorting": TEST_METRICS,
    "mqar-k64": ("accuracy", "loss"),
    "tiny-shakespeare": ("bits_per_character", "loss", "accuracy"),
    "ruler": ("generated_chain_exact_match", "generated_position_accuracy", "loss"),
}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def config_for(attention, seed, data, tracker="clearml"):
    model = {
        "attention": attention,
        "vocab_size": 8,
        "block_size": 512,
        "n_layer": 4,
        "n_head": 4,
        "n_embd": 128,
        "bias": True,
        "dropout": 0.0,
    }
    if attention == "moba":
        model.update(moba_block_size=64, moba_top_k=3)
    else:
        model.update(longnet_scales=[[64, 1], [256, 2], [512, 4]])
    return {
        "data": str(data),
        "dataset_task": "sorting",
        "model": model,
        "distributed": True,
        "tracker": tracker,
        "schedule": {
            "train_flops": TRAIN_FLOPS,
            "batch_size": 64,
            "seed": seed,
            "dtype": "float16",
            "compile": True,
            "amp_max_scale": 128.0,
            "val_every_steps": 10069,
            "checkpoint_every_steps": 10069,
            "checkpoint_keep_last": 2,
            "log_every_steps": 25,
            "early_stopping_patience": 0,
        },
        "optim": {"learning_rate": 0.001, "weight_decay": 0.1, "lr_schedule": "constant"},
    }


def moba_config(task, seed, data, tracker):
    dataset_task, _, context, vocab, block, interval = MOBA_TASKS[task]
    config = config_for("moba", seed, data, tracker)
    config["dataset_task"] = dataset_task
    config["model"].update(block_size=context, vocab_size=vocab, moba_block_size=block)
    config["schedule"].update(val_every_steps=interval, checkpoint_every_steps=interval)
    if task == "mqar-k64":
        config["kv"] = {key: value for key, value in MQAR_DATA_CONFIG.items() if key != "seed"} | {
            "dataset_seed": MQAR_DATA_CONFIG["seed"]
        }
    return config


def stage(root, owner, dataset, attention, seeds, tracker="clearml", *, session=None):
    """Write the script and metadata accepted by `kaggle kernels push`."""
    slug = f"sorting-{attention}-ddp-{'-'.join(map(str, seeds))}-{RUNTIME_REVISION}"
    benchmarks = None
    if session is not None:
        benchmarks = MOBA_SESSION_TASKS[session]
        slug = f"moba-{session}-ddp-{'-'.join(map(str, seeds))}-retry1"
    target = root / slug
    target.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).read_text(encoding="utf-8")
    binding = repr((attention, seeds, dataset, tracker, benchmarks))
    code = source.replace("KERNEL_RUN = None\n", f"KERNEL_RUN = {binding}\n", 1)
    (target / "kernel.py").write_text(code, encoding="utf-8")
    runtime = (
        {"docker_image": MOBA_DOCKER_IMAGE, "machine_shape": "NvidiaTeslaT4"}
        if session is not None
        else {}
    )
    save_json(
        target / "kernel-metadata.json",
        {
            "id": f"{owner}/{slug}",
            "title": slug,
            "code_file": "kernel.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_internet": True,
            "enable_gpu": True,
            "dataset_sources": [dataset],
            **runtime,
        },
    )
    return target


def runtime_wheel(dataset):
    paths = [
        path
        for path in KAGGLE_INPUT.rglob("compare_attention-*.whl")
        if dataset.split("/")[1] in path.relative_to(KAGGLE_INPUT).parts[:-1]
        and sha256(path) == PROJECT_WHEEL_SHA256
    ]
    if len(paths) != 1:
        raise RuntimeError(f"Expected one pinned {RUNTIME_REVISION} wheel from {dataset}")
    return paths[0]


def install_runtime(attention, wheel):
    pip = [sys.executable, "-m", "pip", "install", "-q", "--root-user-action=ignore"]
    subprocess.run([*pip, "-r", str(wheel.with_name("requirements.txt"))], check=True)
    subprocess.run([*pip, "--no-deps", str(wheel)], check=True)
    if attention == "moba":
        flash_wheels = list(wheel.parent.glob("flash_attn_turing-*.whl"))
        if len(flash_wheels) != 1 or sha256(flash_wheels[0]) != MOBA_WHEEL_SHA256:
            raise RuntimeError("Expected one patched flash_attn_turing wheel next to project wheel")
        subprocess.run([*pip, "--no-deps", str(flash_wheels[0])], check=True)
    else:
        subprocess.run(
            [
                *pip,
                "--no-deps",
                "--index-url",
                "https://download.pytorch.org/whl/cu130",
                "xformers==0.0.35",
            ],
            check=True,
        )


def check_clearml_credentials(wheel):
    from dotenv import dotenv_values

    for key, value in dotenv_values(wheel.with_name("kaggle-env.env")).items():
        if key.startswith("CLEARML_") and value:
            os.environ.setdefault(key, value)

    required = ("CLEARML_API_HOST", "CLEARML_API_ACCESS_KEY", "CLEARML_API_SECRET_KEY")
    if any(not os.environ.get(key) for key in required):
        from kaggle_secrets import UserSecretsClient

        client = UserSecretsClient()
        for key in (*required, "CLEARML_WEB_HOST", "CLEARML_FILES_HOST"):
            if os.environ.get(key):
                continue
            try:
                value = client.get_secret(key)
            except Exception:
                if key in required:
                    raise RuntimeError(f"Missing Kaggle secret {key}") from None
                continue
            if value:
                os.environ[key] = value

    from clearml import Task

    if Task.is_offline() or any(not os.environ.get(key) for key in required):
        raise RuntimeError("Online ClearML credentials are required")


def configure_runtime():
    import torch

    from compare_attention.train import distributed

    if torch.__version__.split("+")[0] != "2.11.0" or torch.version.cuda != "13.0":
        raise RuntimeError("The staged CUDA extensions require PyTorch 2.11.0 with CUDA 13.0")
    devices = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    if devices != [(7, 5), (7, 5)]:
        raise RuntimeError(f"Expected two Turing GPUs, got compute capabilities {devices}")

    # Match the timeout used by the successful LongNet RULER DDP jobs during cold startup.
    source = Path(distributed.__file__)
    if sha256(source) != DISTRIBUTED_SHA256:
        raise RuntimeError("Unexpected distributed.py in the pinned project wheel")
    source.write_bytes(
        source.read_bytes().replace(
            b"timeout=timedelta(seconds=60),",
            b"timeout=timedelta(seconds=300),",
            1,
        )
    )
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")


def prepare_data(path):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "compare_attention.cli.prepare_sorting",
            "--output",
            str(path),
            *DATA_ARGS,
        ],
        check=True,
    )
    for name, expected in DATA_SHA256.items():
        if sha256(path / name) != expected:
            raise RuntimeError(f"Sorting array differs from the DDP baseline: {name}")


def prepare_moba_data(task, path):
    if task == "sorting":
        prepare_data(path)
        return
    if task == "mqar-k64":
        cli = "prepare_kv_retrieval"
        args = [f"--{key.replace('_', '-')}={value}" for key, value in MQAR_DATA_CONFIG.items()]
        expected = {}
    elif task == "tiny-shakespeare":
        cli, args = "prepare_tiny_shakespeare", ["--context=512"]
        expected = TINY_DATA_SHA256
    else:
        cli = "prepare_tracking"
        args = ["--task=ruler_variable_tracking", "--pad-to-128", *DATA_ARGS]
        expected = RULER_DATA_SHA256
    subprocess.run(
        [sys.executable, "-m", f"compare_attention.cli.{cli}", f"--output={path}", *args],
        check=True,
    )
    from compare_attention.data.store import load_config

    data = load_config(path)
    _, length, _, vocab, _, _ = MOBA_TASKS[task]
    if (data.input_seq_len, data.vocab_size) != (length, vocab):
        raise RuntimeError(f"Unexpected dataset dimensions for {task}")
    if task == "mqar-k64" and data.model_dump() != MQAR_DATA_CONFIG:
        raise RuntimeError("MQAR dataset parameters differ from the Dilated baseline")
    for name, digest in expected.items():
        if sha256(path / name) != digest:
            raise RuntimeError(f"{task} array differs from the Dilated baseline: {name}")


def train(config_path, target, attention, seed, tracker):
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=2",
        "--module",
        "compare_attention.cli.train",
        "--config",
        str(config_path),
        "--distributed",
        "--tracker",
        tracker,
        "--result-dir",
        str(target),
    ]
    env = {key: value for key, value in os.environ.items() if key != "HF_REPO"}
    clearml_url = None
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith("ClearML results page: "):
                clearml_url = line.removeprefix("ClearML results page: ").strip()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    identity = json.loads((target / "run_identity.json").read_text(encoding="utf-8"))
    if (
        identity["status"] != "completed"
        or identity["stop_reason"] != "budget_exhausted"
        or identity["effective_seed"] != seed
        or identity["attention"] != attention
        or identity["distributed"]["world_size"] != 2
        or not (target / "model.pt").is_file()
    ):
        raise RuntimeError(f"Incomplete training for {attention}, seed {seed}")
    if tracker == "clearml" and not clearml_url:
        raise RuntimeError(f"No ClearML task URL for {attention}, seed {seed}")
    return clearml_url


def evaluate(attention, data, output, training, tracker, benchmark="sorting"):
    from compare_attention.data.store import load_config
    from compare_attention.evaluation import evaluate_checkpoint

    metrics_to_report = MOBA_TEST_METRICS[benchmark]
    dataset_config = load_config(data)
    dataset_hashes = {
        name: sha256(data / name) for name in ("meta.json", "test_inputs.npy", "test_labels.npy")
    }
    task = None
    if tracker == "clearml":
        from clearml import Task

        task = Task.init(
            project_name="compare-attention",
            task_name=f"{benchmark} {attention} held-out test",
            task_type=Task.TaskTypes.inference,
            reuse_last_task_id=False,
        )
    try:
        if task is not None:
            task.connect(
                {
                    "attention": attention,
                    "split": "test",
                    "batch_size": 32,
                    "dtype": "float16",
                    "training_tasks": {str(seed): url for seed, (_, url) in training.items()},
                    "data_sha256": dataset_hashes,
                    "benchmark": benchmark,
                }
            )
        results = []
        for seed, (target, url) in training.items():
            report = evaluate_checkpoint(
                target / "model.pt",
                data,
                split="test",
                batch_size=32,
                device="cuda",
                dtype="float16",
            )
            if (
                report["rows"] != dataset_config.n_test
                or report["data"]["sha256"] != dataset_hashes
            ):
                raise RuntimeError(f"Unexpected {benchmark} test split")
            if report.get("generated_rows", report["rows"]) != report["rows"]:
                raise RuntimeError(f"Incomplete {benchmark} generation")
            if benchmark == "sorting" and report["supervised_count"] != 40_000:
                raise RuntimeError("Unexpected Sorting test target count")
            report["training_task_url"] = url
            path = target / "test.json"
            save_json(path, report)
            metrics = {name: report[name] for name in metrics_to_report}
            if task is not None:
                if not task.upload_artifact(f"test-seed-{seed}", path, wait_on_upload=True):
                    raise RuntimeError(f"ClearML test report upload failed for seed {seed}")
                for name, value in metrics.items():
                    task.get_logger().report_scalar(
                        f"{benchmark} test", name, value=value, iteration=seed
                    )
            results.append({"seed": seed, "training_task_url": url, **metrics})
        means = {name: statistics.mean(row[name] for row in results) for name in metrics_to_report}
        sample_stdev = (
            {name: statistics.stdev(row[name] for row in results) for name in metrics_to_report}
            if len(results) > 1
            else {}
        )
        summary = output / "test-summary.json"
        save_json(
            summary,
            {
                "attention": attention,
                "split": "test",
                "runs": results,
                "benchmark": benchmark,
                "means": means,
                "sample_stdev": sample_stdev,
                "clearml_url": task.get_output_log_web_page() if task is not None else None,
            },
        )
        if task is not None and not task.upload_artifact(
            "test-summary", summary, wait_on_upload=True
        ):
            raise RuntimeError("ClearML test summary upload failed")
        print(f"TEST complete for {benchmark}: {summary}", flush=True)
        if task is not None:
            print(f"ClearML test results: {task.get_output_log_web_page()}", flush=True)
    except Exception:
        if task is not None:
            task.mark_failed()
        raise
    finally:
        if task is not None:
            task.close()


def run_benchmark(attention, seeds, tracker, benchmark):
    task = benchmark or "sorting"
    data = KAGGLE_TEMP / f"{task}-data"
    data.parent.mkdir(parents=True, exist_ok=True)
    if benchmark is None:
        prepare_data(data)
    else:
        prepare_moba_data(task, data)
    output = KAGGLE_OUTPUT / f"{task}-{attention}"
    output.mkdir()
    training = {}
    for seed in seeds:
        target = output / f"seed-{seed}"
        config_path = KAGGLE_TEMP / f"{task}-{attention}-seed-{seed}.yaml"
        config = (
            config_for(attention, seed, data, tracker)
            if benchmark is None
            else moba_config(task, seed, data, tracker)
        )
        save_json(config_path, config)
        print(f"{task} {attention} seed={seed} DDP training", flush=True)
        training[seed] = (target, train(config_path, target, attention, seed, tracker))
    evaluate(attention, data, output, training, tracker, task)


def run_kernel(attention, seeds, dataset, tracker, benchmarks=None):
    wheel = runtime_wheel(dataset)
    install_runtime(attention, wheel)
    if tracker == "clearml":
        check_clearml_credentials(wheel)
    configure_runtime()
    for benchmark in benchmarks or (None,):
        run_benchmark(attention, seeds, tracker, benchmark)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle username for the private kernels")
    parser.add_argument("--dataset", help="Private Kaggle dataset with runtime wheels")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--moba-matrix", action="store_true", help="Stage the four MoBA tasks across two sessions"
    )
    parser.add_argument("--attention", choices=ATTENTIONS, nargs="+", default=ATTENTIONS)
    parser.add_argument("--seeds", choices=SEEDS, nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tracker", choices=("clearml",), default="clearml")
    parser.add_argument("--launch", action="store_true", help="Submit the staged kernels to Kaggle")
    args = parser.parse_args()
    args.dataset = args.dataset or (MOBA_DATASET if args.moba_matrix else DATASET)
    args.output = args.output or Path(
        "kaggle/moba-paired-ddp" if args.moba_matrix else "kaggle/sorting-ddp"
    )
    if args.moba_matrix and tuple(args.seeds) != SEEDS:
        parser.error("The MoBA matrix uses seeds 202, 303, 404")
    slug = r"[\w-]+"
    if not re.fullmatch(slug, args.owner) or not re.fullmatch(f"{slug}/{slug}", args.dataset):
        parser.error("Expected --owner USER and --dataset USER/NAME")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.attention)) != len(args.attention):
        parser.error("Specify each seed and attention at most once")
    if args.moba_matrix:
        targets = [
            stage(
                args.output, args.owner, args.dataset, "moba", SEEDS, args.tracker, session=session
            )
            for session in MOBA_SESSION_TASKS
        ]
    else:
        targets = [
            stage(args.output, args.owner, args.dataset, attention, tuple(args.seeds), args.tracker)
            for attention in args.attention
        ]
    for target in targets:
        command = [
            "kaggle",
            "kernels",
            "push",
            "-p",
            str(target),
            "--accelerator",
            "NvidiaTeslaT4",
            "--timeout",
            "32400",
        ]
        print(shlex.join(command), flush=True)
        if args.launch:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    if KERNEL_RUN is None:
        main()
    else:
        run_kernel(*KERNEL_RUN)
