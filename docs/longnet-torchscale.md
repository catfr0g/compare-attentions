# LongNet с TorchScale на Tesla T4

`attention: longnet` использует раскладку TorchScale и каузальное ядро
xFormers CUTLASS. Требуются CUDA, FP16, `head_dim=32` и нулевой dropout.
Веса смешивания масштабов вычисляются в FP32 без градиента. Для оценки и
возобновления обучения подходят чекпойнты LongNet с меткой
`longnet_backend: torchscale`.
[Алгоритмический бюджет FLOPs](flops-policy.md#longnet).

Раскладка перенесена из TorchScale, коммит
[`4d1e0e82e5adf86dd424f1463192635b73fc8efc`](https://github.com/microsoft/torchscale/blob/4d1e0e82e5adf86dd424f1463192635b73fc8efc/torchscale/component/dilated_attention.py).
Модуль сохраняет уведомление Microsoft и
[MIT-лицензию](../src/compare_attention/models/_longnet_torchscale.LICENSE).
Диагональ выбирает позиции со смещением `head % stride`, в пределах каждого
сегмента. Для каузального ядра padding добавляется в конец групп.
Веса масштабов для реальных запросов определяются через LSE и маску индексов
раскладки. Допустимое `lse=0` сохраняется.

## Воспроизведение на T4

Проверенное окружение Linux x86‑64 из Kaggle использовало Python 3.13,
PyTorch `2.11.0+cu130`, CUDA `13.0`, Triton `3.6.0` и xFormers `0.0.35`
из индекса PyTorch для `cu130`. В окружении с этими версиями PyTorch и CUDA
установите xFormers отдельно. Команды используют уже установленные
зависимости проекта и текущий Python.

```sh
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 xformers==0.0.35
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python -m pytest -q -s \
  tests/compare_attention/models/test_longnet_torchscale.py
```

Для обучения с TorchScale подготовьте датасет KV Retrieval и запустите готовый YAML:

```sh
uv run --locked prepare-kv-retrieval --output data/kv_retrieval_k8 --num-kv-pairs 8
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python -m compare_attention.cli.train \
  --config experiments/fp16_k8_small/full/longnet/seed_42.yaml \
  --tracker clearml
```

Добавьте `--no-compile` для eager.
