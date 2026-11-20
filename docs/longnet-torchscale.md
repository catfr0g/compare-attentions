# LongNet с TorchScale на Tesla T4

`attention: longnet` использует `longnet_backend: torch` по умолчанию.
`longnet_backend: torchscale` включает каузальное ядро xFormers CUTLASS и
требует CUDA, FP16, `head_dim=32` и нулевой dropout.
В PyTorch-бэкенде флаг `longnet_detach_scale_weights: true` отключает градиент
через веса смешивания. TorchScale всегда вычисляет эти веса в FP32 без
градиента. Все варианты используют одни GPT‑2 проекции и одинаковый
[алгоритмический бюджет FLOPs](flops-policy.md#longnet).

Раскладка перенесена из TorchScale, коммит
[`4d1e0e82e5adf86dd424f1463192635b73fc8efc`](https://github.com/microsoft/torchscale/blob/4d1e0e82e5adf86dd424f1463192635b73fc8efc/torchscale/component/dilated_attention.py).
Модуль сохраняет уведомление Microsoft и
[MIT-лицензию](../src/compare_attention/models/_longnet_torchscale.LICENSE).
Диагональ выбирает позиции со смещением `head % stride`, как в исходном
LongNet проекта. Для каузального ядра padding добавляется в конец групп.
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
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 TORCHINDUCTOR_COMPILE_THREADS=2 \
  python scripts/benchmark_longnet.py --profile --compare-indexed-layout
```

Бенчмарк берёт настройки из
[KV Retrieval YAML](../experiments/fp16_k8_small/full/longnet/seed_42.yaml).
Один блок внимания вычисляет forward и backward с теми же проекциями,
упаковкой, восстановлением раскладки и смешиванием. Полный шаг использует
четыре слоя GPT‑2, четыре головы, batch 32, контекст 512, FP16 autocast,
AdamW и масштабы `(64, 1)`, `(256, 2)`, `(512, 4)`. Варианты получают
одинаковые начальные веса и одинаковые батчи. После восьми шагов прогрева
скрипт замеряет 16 шагов, синхронизируя GPU после каждого, и повторяет сравнение
три раза с чередованием порядка. Пиковая память — объём выделенной памяти
PyTorch после сброса счётчика по окончании прогрева. Вызовы CUTLASS forward
и backward зарегистрированы как операторы PyTorch. Inductor видит их в графе
и вызывает xFormers при исполнении. Флаг `--compare-indexed-layout` добавляет
контрольный вариант с исходной индексацией групп PyTorch и тем же CUTLASS.

Для запуска обучения с TorchScale используйте тот же YAML:

```sh
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python -m compare_attention.cli.train \
  --config experiments/fp16_k8_small/full/longnet/seed_42.yaml \
  --longnet-backend torchscale --tracker clearml
```

Добавьте `--no-compile` для eager. Для контрольного запуска с PyTorch используйте
`--longnet-backend torch --longnet-detach-scale-weights`.

## Исходные результаты на T4

В этом прогоне вызовы CUTLASS выполнялись за границами скомпилированных графов.
В таблице приведены медианы трёх медиан времени шага и соответствующая
пропускная способность. Память — наибольший пик среди трёх повторов.
Все 24 обновления оптимизатора в каждом полном прогоне завершились.
[Замеры, профиль и исходный JSON на Kaggle](https://www.kaggle.com/code/konstantinkornilov/compare-longnet-torchscale-t4/output).

| Режим | Вариант | Attention, мс | Attention, МиБ | Шаг GPT‑2, мс | Токенов/с GPT‑2 | Шаг GPT‑2, МиБ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Eager | PyTorch | 16,45 | 281,6 | 100,59 | 162 880 | 2 494,8 |
| Eager | PyTorch с detach | 15,79 | 273,6 | 97,33 | 168 328 | 2 398,8 |
| Eager | TorchScale CUTLASS | 7,58 | 125,5 | 59,47 | 275 495 | 1 966,5 |
| Eager | CUTLASS с индексацией PyTorch | 8,98 | 136,6 | 65,49 | 250 164 | 1 994,7 |
| Inductor | PyTorch | 6,64 | 164,7 | 54,36 | 301 379 | 2 193,0 |
| Inductor | PyTorch с detach | 6,29 | 163,9 | 54,80 | 298 957 | 2 097,0 |
| Inductor | TorchScale CUTLASS | 8,82 | 105,5 | 60,34 | 271 513 | 1 966,2 |
| Inductor | CUTLASS с индексацией PyTorch | 10,23 | 128,6 | 62,86 | 260 661 | 2 006,4 |

В eager TorchScale дал на 69,1% больше токенов/с и на 21,2% меньший пик памяти
полного шага. С Inductor пропускная способность TorchScale была на 9,9% ниже,
а пик памяти на 10,3% меньше. Отключение градиента через смесь в PyTorch
изменило пропускную способность eager на 3,3%. PyTorch сохраняет FP32 для
внутренних matmul, CUTLASS получает FP16. Сравнение включает и это различие.

Во втором профиле eager-блока TorchScale операции `aten::copy_` заняли 2,02 мс
GPU, а CUTLASS forward и backward вместе — 0,78 мс. Исходная индексация
сократила время `copy_` до 1,33 мс, а полный блок и шаг обучения заняли больше
времени в обоих режимах. В `longnet_backend: torchscale` используется раскладка
TorchScale.

На T4 прошли шесть тестов раскладки, причинности и градиентов. Для групп
длины 64 и 128 максимальная абсолютная ошибка относительно FP32 с теми же
округлёнными входами составила 0,00096 для выхода, 0,000001 для LSE и 0,00245
для градиентов Q/K/V. Штатная команда обучения завершила по одному шагу с
валидацией в eager и Inductor. В обоих запусках train loss был 9,0264,
validation loss — 9,0664, бюджет шага — 12 280 922 112 FLOPs. Пропущенных
обновлений не было. Долгосрочное качество KV Retrieval не измерялось.
[Логи короткого обучения](https://www.kaggle.com/code/konstantinkornilov/compare-longnet-torchscale-cli).

## После регистрации CUTLASS в графе

На T4 тесты `torch.library.opcheck` проверили forward и backward с группой из
65 запросов, для которой CUTLASS дополняет LSE. Блок внимания прошёл
`torch.compile(fullgraph=True)` с проверкой выхода и градиентов на неполном
сегменте. При прогреве полного шага GPT‑2 Inductor получил один граф вместо
десяти в исходном прогоне.

Повторный замер использовал тот же YAML и версии окружения. В таблице медианы
трёх повторов. Память — наибольший пик среди повторов.
[Исходные данные повторного замера](https://www.kaggle.com/code/konstantinkornilov/compare-longnet-full-graph-t4/output).

| Режим | Вариант | Attention, мс | Шаг GPT‑2, мс | Токенов/с GPT‑2 | Шаг GPT‑2, МиБ |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | PyTorch | 16,11 | 96,66 | 169 501 | 2 494,8 |
| Eager | PyTorch с detach | 15,41 | 93,76 | 174 739 | 2 398,8 |
| Eager | TorchScale CUTLASS | 6,59 | 55,37 | 295 882 | 1 966,5 |
| Inductor | PyTorch | 6,14 | 53,30 | 307 417 | 2 193,0 |
| Inductor | PyTorch с detach | 6,03 | 52,72 | 310 769 | 2 097,0 |
| Inductor | TorchScale CUTLASS | 3,53 | 40,41 | 405 475 | 1 966,2 |

В повторном замере TorchScale с Inductor дал на 31,9% больше токенов/с
при пике памяти на 10,3% ниже, чем у PyTorch с Inductor. В отдельном
исходном прогоне TorchScale с разрывами графа занимал 60,34 мс на шаг.

## Прямое сравнение с Classic

В более ранних прогонах на T4 Classic с Inductor показал 435–438 тыс.
токенов/с. Для прямого сравнения запустили оба варианта на одной T4 с
одинаковыми начальными весами, батчами KV Retrieval и настройками AdamW.
Команда бенчмарка из раздела воспроизведения принимает
`--classic-vs-torchscale` вместо `--compare-indexed-layout`. В этом прогоне
профилировщик был выключен. Для каждого режима выполнены три повтора
с восемью шагами прогрева и 16 измеряемыми шагами.
[Метрики и сырой JSON в ClearML](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/tasks/239673b511594eecab76f5c15680e78b/output/log).

| Режим | Вариант | Attention, мс | Шаг GPT‑2, мс | Токенов/с GPT‑2 | Шаг GPT‑2, МиБ |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | Classic | 2,88 | 40,65 | 403 092 | 1 898,7 |
| Eager | TorchScale CUTLASS | 8,01 | 55,13 | 297 193 | 1 966,5 |
| Inductor | Classic | 2,56 | 37,20 | 440 473 | 1 898,5 |
| Inductor | TorchScale CUTLASS | 3,84 | 39,24 | 417 566 | 1 966,2 |

При контексте 512 пропускная способность TorchScale ниже на 26,3% в eager
и на 5,2% с Inductor. Пик памяти полного шага выше на 67,75 МиБ в обоих
режимах. Эти замеры характеризуют скорость и память, качество KV Retrieval
при равном бюджете здесь не измерялось.
