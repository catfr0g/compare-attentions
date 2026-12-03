# Сравнение моделей на валидации и по стоимости обучения

В основном сравнении шесть методов на четырёх задачах. 49 запусков LongNet, MoBA, Window и Window Hybrid взяты из исходной выгрузки. Ещё 23 финальных результата добавлены из ClearML для Classic (обычное плотное внимание) и DeltaNet. Общие параметры — 4 слоя, 4 головы, ширина 128, FP16, компиляция, глобальный батч 64 и целевой бюджет 5 × 10¹⁵ алгоритмических FLOPs обучения. [Сводный CSV со ссылками на запуски ClearML](data/all_runs.csv) · [Скрипт построения графиков](report_gen/plot_all_runs.py)

В среднем каждому seed (202, 303, 404) дан одинаковый вес. Два запуска Window Hybrid на Tiny Shakespeare с seed 202 сначала усреднены между собой. Для Classic на Sorting среднее по seed 303 и 404. У принятого запуска seed 202 последняя точка в доступных метриках ClearML соответствует 2,27 × 10¹⁵ FLOPs, поэтому на графики полного бюджета она не попала. Для RULER DeltaNet seed 303 взята принятая повторная попытка с финальной валидацией. [Sorting Classic 202 в ClearML](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/tasks/0875f579a1f140ea8f34fc61cfb7ba66/output/metrics) · [Приёмка Sorting](../docs/seed202-qualified-launch-bridge.md) · [Отчёт по RULER](../docs/ruler-three-seed-results.md)

## Качество на валидации

![Финальная точность на MQAR-K64, RULER и Sorting и число бит на символ на Tiny Shakespeare](img/all_runs/validation_quality.png)

Точность рассчитана по целевым позициям при подстановке правильных предыдущих токенов. На Tiny Shakespeare качество измеряется в битах на символ. Ромбы показывают среднее, отрезки — минимум и максимум по доступным seed. Шкала своя у каждой задачи.

- **MQAR-K64.** У DeltaNet средняя точность 59,36%, но результаты сильно зависели от seed — 84,95%, 93,04% и 0,078%. У каждого из остальных методов среднее ниже 0,2%.
- **RULER и Sorting.** На RULER у DeltaNet, LongNet и Window средняя точность составила 99,97%, 99,92% и 99,89%. У Classic один seed дал 19,62%. На Sorting все средние попали в диапазон 99,88–99,98%.
- **Tiny Shakespeare.** У Classic наименьшая средняя кросс-энтропия (4,06 бит/символ), далее MoBA (4,28) и Window Hybrid (4,96). У DeltaNet 5,92 бит/символ.

![Финальная валидационная кросс-энтропия шести методов](img/all_runs/validation_loss.png)

## Как менялось качество по ходу обучения

![Качество на валидации в зависимости от накопленных FLOPs](img/all_runs/learning_by_flops.png)

![Качество на валидации в зависимости от числа обработанных токенов](img/all_runs/learning_by_tokens.png)

Показаны 5 158 замеров из 72 прогонов основной серии. Цвет обозначает метод, маркер — seed (круг для 202, квадрат для 303, треугольник для 404). Два прогона Window Hybrid на Tiny Shakespeare с seed 202 показаны отдельными линиями. Журналы `metrics.jsonl` использованы для LongNet, MoBA и оконных методов, скаляры ClearML — для Classic и DeltaNet. Для второй оси накопленные FLOPs переведены во входные токены по стоимости шага каждого прогона. [Замеры валидации](data/validation_history.csv) · [Источники по прогонам](data/all_runs.csv)

- **MQAR-K64.** У DeltaNet рост на seed 202 и 303 впервые заметен на замере около 3,64 × 10¹⁵ FLOPs. Seed 404 на всех замерах остался ниже 0,1%.
- **RULER.** Window Hybrid достигал 100% на всех трёх seed. К концу обучения точность на seed 303 и 404 упала до 63,22% и 65,86%.
- **Tiny Shakespeare.** На каждом из 19 прогонов хотя бы один промежуточный замер дал меньше бит на символ, чем финальный. У Classic минимум по отдельным seed составил 2,33–2,35 бит/символ, финальные значения — 3,89–4,28.

![Вычислительный бюджет первого сохранённого замера с точностью от 99% на RULER и Sorting](img/all_runs/budget_to_target.png)

На RULER все три прогона DeltaNet достигли 99% к первому замеру около 0,50 × 10¹⁵ FLOPs. У Classic порог достигли два seed из трёх. На Sorting все включённые прогоны достигли 99%. Замеры на Sorting проводились с разной частотой, поэтому точки показывают бюджет **первого наблюдения** порога. Например, у Window первый такой замер был при 0,09–0,11 × 10¹⁵ FLOPs, у Classic и DeltaNet — около 0,45 × 10¹⁵ FLOPs.

## Целиком верные ответы на TEST

![Точность по токенам и доля целиком верных ответов LongNet и MoBA на RULER и Sorting](img/all_runs/token_vs_exact_match.png)

На RULER exact match требует правильно сгенерировать всю цепочку, на Sorting — весь отсортированный ответ. Круги показывают точность по токенам с подстановкой правильных предыдущих токенов, ромбы — exact match при генерации со своими предыдущими предсказаниями. Оба замера взяты с одного TEST-сплита для каждой задачи. На Sorting у LongNet и MoBA средняя точность по токенам составила 99,94% и 99,88%, а доля целиком верных ответов — 97,83% и 95,47%. График охватывает LongNet и MoBA, для которых в выгрузке есть обе метрики TEST. [Сводка тестовых оценок](sparse_attn.md#качество-на-тестовых-выборках) · [Exact match Classic и DeltaNet на RULER VAL](../docs/ruler-three-seed-results.md)

## Вычислительная эффективность

![Пропускная способность обучения и пиковая GPU-память по аппаратным группам](img/all_runs/training_efficiency.png)

Пропускная способность относится к глобальному батчу и времени обучающих шагов без валидации. Пик — выделенная PyTorch память на GPU измеряемого процесса (rank 0 для DDP). Аппаратные группы различаются по GPU, локальному батчу (32 и 64) и версии CUDA (13.0 и 12.8). На RULER и Sorting длина входа у всех 128. Настроенный контекст составляет 512 у оконных методов на обеих задачах и у Classic и DeltaNet на Sorting. У остальных запусков на этих двух задачах контекст 128.

- **2 × Tesla T4.** Classic обрабатывал в 3,5–6,2 раза больше токенов в секунду, чем DeltaNet. На MQAR-K64 оба использовали около 2,82 ГиБ. На остальных задачах пик у DeltaNet был примерно вдвое выше. LongNet обрабатывал в 2,05–3,74 раза больше токенов в секунду, чем MoBA.
- **1 × RTX 3060 Laptop.** Window Hybrid был быстрее Window на 4–23% на трёх синтетических задачах и медленнее на 30% на Tiny Shakespeare. Пики памяти у двух методов практически совпали.

![Финальное качество в зависимости от оценочного времени обучающих шагов по аппаратным группам](img/all_runs/quality_over_time.png)

Время в минутах оценено как `steps × train_batch_size × input_seq_len / train_tokens_per_second / 60`. Оно относится к обучающим шагам и исключает валидацию и прочие накладные расходы запуска. Ромбы показывают среднее по seed для обеих осей. Строки соответствуют аппаратным группам.

![Алгоритмические FLOPs на один входной токен](img/all_runs/algorithmic_cost.png)

Стоимость на токен рассчитана как `train_flops / (steps × train_batch_size × input_seq_len)`. По этому учёту у Window наименьшая стоимость на всех четырёх задачах. Для MoBA используется отдельная версия счётчика `algorithmic_matmul_conv_moba_v1`, которая учитывает маршрутизацию и пересчёт QK в обратном проходе. У остальных — `algorithmic_matmul_conv_v2`. [Реализация счётчика](../src/compare_attention/train/flops.py)

## Classic и DeltaNet при меньших бюджетах

![Финальная валидационная точность Classic и Vanilla DeltaNet на трёх задачах](img/all_runs/clearml_validation.png)

В CSV и конфигурациях ClearML Vanilla DeltaNet обозначен как `deltanet`. Этот адаптер использует `fla.layers.delta_net.DeltaNet` с настройками по умолчанию. [Код модели](../src/compare_attention/models/deltanet.py) · [Параметры слоя](../docs/flops-delta.md#поддерживаемый-контракт)

В парной серии ClearML по одному запуску на метод с seed 42. Бюджет на RULER и Sorting — 10¹⁵ FLOPs, на State-Based Recall — 3 × 10¹⁴. На RULER у Vanilla DeltaNet 99,66% против 17,26% у Classic. На Sorting и State-Based Recall разрыв меньше одного процентного пункта. Модель GPU для этих пар в CSV не указана. [Vanilla DeltaNet на RULER](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/tasks/e77547a101e04f9d9772b609daea1fd6/output/metrics) · [Sorting](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/tasks/5e9a847be5d84c5ba580326408bcbbb6/output/metrics) · [State-Based Recall](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/tasks/e8acaa2828c045159a479df4335a2826/output/metrics)

Для Gated DeltaNet в исходном CSV и среди проверенных задач проекта ClearML результатов не нашлось. [Проект compare-attention](https://app.clear.ml/projects/3f4cdf22d51a4efd9002512facf9a1ee/experiments)

Одиночные записи Classic на MQAR-K8 и Permutation-C5, а также pytest, smoke и legacy в сравнительные графики не вошли.
