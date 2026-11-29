# MoBA на Tesla T4

Конфиг KV Retrieval использует GPT‑2 с четырьмя слоями и четырьмя головами, шириной 128, контекстом 512 и FP16. MoBA выбирает до трёх блоков по 64 токена, включая текущий. При `head_dim=32` адаптер дополняет векторы до 64 только для вызова CUDA-ядра, сохраняет масштаб softmax `1/√32` и возвращает выход и градиенты шириной 32. Бюджет обучения использует алгоритмические FLOPs MoBA. Время шага включает дополнение и вычисления по ширине 64 в ядре. [Конфиг эксперимента](../experiments/fp16_k8_small/full/moba/seed_42.yaml)

## Сборка расширения

Соберите wheel в Linux с той же версией Python, PyTorch и CUDA, что и в среде обучения. Для предыдущего бенчмарка на Kaggle использовались Python 3.13 и PyTorch `2.11.0+cu130` с CUDA 13.0. Из корня проекта выполните команды ниже в этом окружении.

```bash
repo_root="$PWD"
build_dir="$(mktemp -d)"
git clone https://github.com/ssiu/flash-attention-turing.git "$build_dir/flash-attention-turing"
git -C "$build_dir/flash-attention-turing" checkout --detach 9ef98fcb506bb1e2fe3cece50935e2935bf6b124
git -C "$build_dir/flash-attention-turing" apply "$repo_root/scripts/flash-attention-turing-current-stream.patch"
git -C "$build_dir/flash-attention-turing" submodule update --init --depth 1 csrc/cutlass
python -m pip install ninja setuptools wheel
TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=2 python -m pip wheel --no-build-isolation --no-deps \
  --wheel-dir "$repo_root/dist" "$build_dir/flash-attention-turing"
```

Для проверки CUDA-тестов установите wheel в этом же окружении и скачайте закреплённый эталон MoonshotAI.

```bash
python -m pip install --no-deps dist/flash_attn_turing-*.whl
curl --fail --location \
  https://raw.githubusercontent.com/MoonshotAI/MoBA/b5d58363311d3ca946f1ec444182727c15e338b5/moba/moba_naive.py \
  -o "$build_dir/moba_naive.py"
MOBA_NAIVE_SOURCE="$build_dir/moba_naive.py" python -m pytest -q \
  tests/compare_attention/models/test_moba_turing.py
```

## Запуск обучения

В окружении с установленным wheel подготовьте датасет KV Retrieval и запустите готовый YAML.

```sh
uv run --locked prepare-kv-retrieval --output data/kv_retrieval_k8 --num-kv-pairs 8
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python -m compare_attention.cli.train \
  --config experiments/fp16_k8_small/full/moba/seed_42.yaml \
  --tracker clearml
```

## Запуск на Kaggle

Скачайте собранный wheel в `dist/` локального checkout, если сборка выполнялась на удалённой машине. Launcher загружает wheel расширения вместе с wheel проекта в приватный датасет и устанавливает оба перед подготовкой данных и вызовом `train`.

```bash
uv run --locked python -m compare_attention.kaggle_run \
  --config experiments/fp16_k8_small/full/moba/seed_42.yaml \
  --moba-wheel dist/flash_attn_turing-*.whl \
  --accelerator NvidiaTeslaT4 --slug moba-k8-small-seed42
```
