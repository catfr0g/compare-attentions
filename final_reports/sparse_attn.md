# Разрежённое внимание в GPT‑2 — LongNet и MoBA

## Основные результаты

| Задача | Тестовая метрика | LongNet | MoBA |
| --- | --- | ---: | ---: |
| MQAR-K64 | Точность по ключам ↑ | 0,039% | 0,182% |
| RULER Variable Tracking | Доля полностью верных цепочек ↑ | **99,60%** | 97,93% |
| Sorting | Доля полностью верных ответов ↑ | **97,83%** | 95,47% |
| Tiny Shakespeare | Бит на символ ↓ | 5,76 | **4,61** |

Значения усреднены по трём seed. На MQAR-K64 точность по ключам у обоих методов осталась ниже 0,2%. На Tiny Shakespeare валидационная ошибка к концу обучения выросла у обоих методов относительно первых замеров. [Тестовые метрики](https://huggingface.co/efficient-nn-team/compare-attentions/blob/dc5d2796d31f751753f363ab426c9074dc9f35ae/comparisons/longnet-moba/test_aggregate.csv)

- **Скорость.** Реализация LongNet на T4 обрабатывала в 2,05–3,74 раза больше токенов в секунду во всех четырёх задачах. Пропускную способность считали для двух GPU по времени обучающих шагов без валидации.
- **Память.** На MQAR-K64 и RULER разница пиков была меньше 2%. На Sorting и Tiny Shakespeare пик у MoBA был выше примерно на 26% и 76% соответственно. Измеряли пиковый объём памяти, выделенной PyTorch на GPU процесса rank 0.

![Пропускная способность обучения и пиковая память LongNet и MoBA](img/sparse_attn/sparse_training_efficiency.png)

## Условия сравнения

- **Модель.** GPT‑2 с заменой каузального внимания на LongNet или MoBA. 4 слоя, 4 головы, ширина 128.
- **Обучение.** 24 запуска на Kaggle (2 механизма × 4 задачи × 3 seed). Использовали seed 202, 303 и 404. На запуск выделяли 5 × 10¹⁵ алгоритмических FLOPs обучения. Глобальный батч 64, AMP FP16, Inductor, DDP на двух Tesla T4. [Расчёт FLOPs](../src/compare_attention/train/flops.py)
- **Контекст и блоки MoBA.** Длина входа / размер блока в токенах — 512/64 для MQAR-K64 и Tiny Shakespeare, 128/32 для RULER, 128/16 для Sorting.

[Журнал проекта в ClearML](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/experiments) · [Сводка по 24 запускам](https://huggingface.co/efficient-nn-team/compare-attentions/blob/dc5d2796d31f751753f363ab426c9074dc9f35ae/comparisons/longnet-moba/summary.csv)

## Механизмы и реализация

- **LongNet** задаёт связи по позициям. Использовали три пары «длина сегмента, шаг» — `(64, 1)`, `(256, 2)`, `(512, 4)`. Адаптировали упаковку TorchScale к смещениям голов и неполным сегментам, добавили смешивание масштабов по log-sum-exp в FP32 и обёртку xFormers CUTLASS для Inductor. [Схема](img/sparse_attn/long_net_pic_one.png) · [Исходник TorchScale](https://github.com/microsoft/torchscale/blob/4d1e0e82e5adf86dd424f1463192635b73fc8efc/torchscale/component/dilated_attention.py) · [Модуль GPT‑2](../src/compare_attention/models/longnet.py) · [Обёртка CUTLASS](../src/compare_attention/models/_longnet_cutlass.py)
- **MoBA** выбирает блоки по содержимому. Токен видит каузальный префикс своего блока и до двух предыдущих блоков, выбранных по сходству запроса со средним ключом блока. Адаптировали маршрутизацию MoonshotAI к FlashAttention для Turing. Входы дополняются с 32 до 64 признаков на голову с сохранением масштаба softmax 1/√32. Для запуска ядра использовали текущий CUDA-поток PyTorch. [Схема](img/sparse_attn/moba_pic_one.png) · [Исходник MoonshotAI](../docs/_moba_moonshot.sources.md) · [Модуль GPT‑2](../src/compare_attention/models/moba.py) · [Расширение для Turing](../docs/moba-turing.md) · [Адаптер](../src/compare_attention/models/_moba_turing.py) · [Патч CUDA-потока](../scripts/flash-attention-turing-current-stream.patch)

## Дополнительные материалы

- [Разброс тестовых метрик по seed](img/sparse_attn/sparse_test_quality.png).
- [Валидационная кросс-энтропия по бюджету FLOPs](img/sparse_attn/sparse_validation_loss.png) · [Манифест журналов](https://huggingface.co/efficient-nn-team/compare-attentions/blob/dc5d2796d31f751753f363ab426c9074dc9f35ae/comparisons/longnet-moba/manifest.csv).
- Пилоты на KV Retrieval с 8 парами ключ–значение и длиной входа 512. [LongNet в ClearML](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/tasks/157f06d375084a3f8fe0b33cd1798dbc/output/log) · [MoBA в ClearML](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/tasks/38b05ed2b6e543abb33d0659b2adf8c4/output/log)
- Время и пиковая память блока внимания и полного шага обучения для LongNet и плотного Classic в eager и Inductor. [Бенчмарк в ClearML](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/tasks/239673b511594eecab76f5c15680e78b/output/log)
