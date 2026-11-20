# Интеграция TorchScale LongNet и сравнение скорости на T4

Добавить в GPT‑2 второй вариант `attention: longnet` на основе реализации Microsoft TorchScale. Исходная реализация в ветке `add-dilated-attention` вычисляет attention сгруппированными PyTorch matmul. Вариант TorchScale использует xFormers CUTLASS на T4, получает выход и `logsumexp` за один forward и вычисляет веса смешивания масштабов под `torch.no_grad()`. [TorchScale DilatedAttention](https://github.com/microsoft/torchscale/blob/main/torchscale/component/dilated_attention.py) · [Адаптер xFormers](https://github.com/microsoft/torchscale/blob/main/torchscale/component/flash_attention.py#L15-L110)

## Реализация

1. **Подключить `longnet_backend: torchscale` к `attention: longnet`.** Перенести из зафиксированного коммита TorchScale упаковку Q/K/V по сегментам и смещениям голов, обратную раскладку и смешивание масштабов. Использовать существующие QKV- и выходную проекции GPT‑2. Сохранить исходное уведомление об авторских правах, MIT-лицензию и ссылку на коммит. [Исходный код](https://github.com/microsoft/torchscale/blob/main/torchscale/component/dilated_attention.py) · [MIT-лицензия](https://github.com/microsoft/torchscale/blob/main/LICENSE)
2. **Адаптировать вызовы xFormers к окружению T4.** Для первого эксперимента использовать FP16, `head_dim=32`, `dropout=0` и каузальную маску. В `autograd.Function` вызвать CUTLASS forward и вернуть `(out, lse)`. В backward передать сохранённые Q/K/V, выход, `lse` и градиент по `out` в CUTLASS для расчёта `dQ`, `dK`, `dV`. Веса смешивания вычислять в FP32 без градиента через `lse`. Зафиксировать совместимые версии PyTorch, CUDA и xFormers после проверки forward и backward на T4 для групп длиной 64 и 128. [API forward/backward](https://github.com/meta-pytorch/MSLK/blob/main/mslk/attention/fmha/__init__.py#L467-L540)
3. **Проверить корректность.** Сверить выходы и градиенты с текущей PyTorch-реализацией при отключённом градиенте через веса смешивания. Проверить причинность, неполный последний сегмент и позиции, отсутствующие на отдельных масштабах. Маску участия запроса строить по индексам раскладки, чтобы корректно обработать допустимый запрос с `lse=0`. [Обратная раскладка TorchScale](https://github.com/microsoft/torchscale/blob/main/torchscale/component/dilated_attention.py#L30-L42)

## Сравнение скорости

Взять конфигурацию LongNet для KV Retrieval из `add-dilated-attention`. Использовать четыре слоя, четыре головы, контекст 512, batch 32, FP16 и масштабы `(64, 1)`, `(256, 2)`, `(512, 4)`.

- **Attention-блок.** Измерить forward и backward вместе с упаковкой, обратной раскладкой и смешиванием масштабов.
- **Шаг обучения GPT‑2.** На одной T4 запустить оба варианта с одинаковыми батчами, начальными весами и настройками. После прогрева измерить медиану времени шага, токены/с и пиковую GPU-память. Измерить eager и `torch.compile` отдельно, исключив время компиляции из замера устойчивой скорости.
- **Контроль backward.** Основное сравнение провести между исходным LongNet и вариантом TorchScale. Дополнительный прогон PyTorch с `detach()` на весах смешивания позволит оценить вклад изменения backward отдельно от перехода на fused-ядро и раскладку TorchScale.

## Эффективность и ограничения

CUTLASS вычисляет attention без материализации отдельных матриц `scores` и `probabilities` в глобальной памяти GPU. При одинаковых масштабах алгоритмические matmul FLOPs совпадают по политике проекта. Потенциальный выигрыш возникает за счёт снижения трафика памяти и объёма промежуточных тензоров. [Политика FLOPs](flops-policy.md)

При контексте 512 у ядра короткие группы по 64–128 токенов. Упаковка и обратная раскладка TorchScale, включая `diag_embed`, могут компенсировать выигрыш fused-ядра. Если профилирование покажет, что раскладка стала узким местом, повторить замер с текущей индексацией групп и тем же CUTLASS. [Раскладка TorchScale](https://github.com/microsoft/torchscale/blob/main/torchscale/component/dilated_attention.py#L14-L48)

Критерий эффективности — воспроизводимый выигрыш по токенам/с или пиковой GPU-памяти на полном шаге обучения. Отключение градиента через веса масштабов меняет обновления `Q` и `K`, поэтому вывод о скорости сам по себе не устанавливает эквивалентность качества KV Retrieval.
