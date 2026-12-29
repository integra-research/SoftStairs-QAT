# BoundaryStairs · Протокол

PR #8 — 3706778917e33d97b99da6a4e3816b36b120ddde. [BL](../BL/protocol.md) и [EXP-BL-Qwen](../EXP-BL-Qwen/hypothesis.md) — 789041c4c9a556ef7a24840a77ee17457eb2892b.

В экспериментальной ветке [runner](../BL/runner.py) принимает класс адаптера, сохраняет хеши его файлов и время обучения, оценивает hard и soft на одном состоянии и пропускает test у пилотов. План BL и цикл обновления весов сохранены.

[План](run.py) берёт постановку Torch QAT из BL. [Загрузчик](task.py) проверяет SHA-256 весов Qwen2.5-0.5B, трёх массивов токенов и порядок 168 Linear без lm_head. FP32, обучаются только выбранные веса. SlimPajama, 8000 блоков по 512 токенов. C4 en validation, блоки [0,128) для validation и [128,256) для test. Один чекпойнт в конце эпохи по hard validation NLL, затем его загрузка перед test.

[Адаптер](method.py) сохраняет moving min/max по выходному каналу Torch QAT, zero point 0, W2 [−2,1], W4 [−8,7]. AdamW, LR 1e−5, β=(0,9, 0,999), weight decay 0. На вход лестницы подаём clip(w/s), на выходе умножаем на s. Hard — round(w/s) к ближайшему целому с выбором чётного при равенстве расстояний, затем clip и умножение на s. Observer заморожен на обеих оценках одного состояния.

После j обновлений T = 1 − 0,99j/N. Конечная T = 0,01 сохраняет ненулевую температуру контроля. SoftStairs использует SoftStairsQuantizeFunction с normalized=True, частотой и множителем температуры 1. BoundaryStairs использует T(1 − (1 − α)rᵏ), где r — расстояние от середины в единицах половины диапазона, ограниченное единицей. В backward один раз применяем BoundaryStairs.derivative при фиксированной локальной температуре.

- Пилот — первые N=500 блоков, seed 0, W2 и W4, α ∈ {0,25, 0,5}, k ∈ {1, 2}. Полное охлаждение за 500 шагов. Выбираем одну пару по минимуму среднего hard validation NLL двух разрядностей, при равенстве сначала меньшее α, затем k. Сохраняем selection.json до основного запуска. Test не оцениваем.
- Основная серия — N=8000, W2 и W4, seed 0, 1, 2. Для каждой ячейки сначала SoftStairs, затем выбранная BoundaryStairs. NLL в натах на токен, среднее и выборочное стандартное отклонение. Пилоты и незавершённые запуски исключаем.
- В metrics.jsonl пишем loss и T каждого шага. На первом, каждом сотом и последнем шаге берём столбцы 0, 128, … каждой строки. Доля переходов за шаг измерена при одной шкале до и после AdamW. До обновления считаем долю крайних кодов, средние абсолютные ошибки отсечения и округления в кодах и RMS градиента. На validation сохраняем время обучения с диагностикой, целевые токены/с, peak CUDA allocated и байты состояний AdamW. В validation и test поле score относится к hard, soft_score — к soft.

## Воспроизведение

Из корня отдельной копии в softstairs-qat. Для тестов и проверки данных GPU скрыта.

```bash
export PYTHONPATH=/workspace/data/bl/libs OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
py=/workspace/SoftStairs-QAT/.venv/bin/python
CUDA_VISIBLE_DEVICES= "$py" -m pytest -q tests/test_boundary_stairs.py experiments/BoundaryStairs experiments/BL/test_baselines.py
CUDA_VISIBLE_DEVICES= "$py" -m experiments.BoundaryStairs.run plan
CUDA_VISIBLE_DEVICES= "$py" -m experiments.BoundaryStairs.run check-data
```

После завершения 12 запусков BL проверить процессы на GPU 2 хоста и отсутствие другой очереди. В контейнере видна только эта A100 как cuda:0. Проверяем блокировку BL, матрицу и результаты в /workspace/BL-789041c/experiments/EXP-BL-Qwen/artifacts, UUID, доступность ≥40000 МиБ и нулевую загрузку. При ошибке очередь останавливается. Повторный запуск с существующими результатами заблокирован.

```bash
out=experiments/BoundaryStairs/artifacts
mkdir -p "$out"
if "$py" -m experiments.BoundaryStairs.run preflight; then
    nohup "$py" -u -m experiments.BoundaryStairs.run queue >> "$out/queue.log" 2>&1 </dev/null &
    echo $!
fi
```

Вместо ручного запуска можно один раз запустить [ожидание](supervise.py) с PID текущей очереди BL в контейнере. Пока BL работает, процесс раз в минуту проверяет статусы, удерживает только supervisor.lock и не обращается к CUDA. После выхода BL сверяет обе стратегии, разрядности, seed, конфигурации, хеши токенов, слои, 8000 шагов каждого журнала, validation, test и наличие чекпойнтов. При ошибке останавливается. После освобождения GPU повторяет preflight и один раз запускает queue. PID дочерней очереди записывает в supervisor.log.

```bash
out=experiments/BoundaryStairs/artifacts
mkdir -p "$out"
nohup "$py" -u -m experiments.BoundaryStairs.supervise "$bl_pid" >> "$out/supervisor.log" 2>&1 </dev/null &
echo $!
```

## Сверка результатов

[Сборщик](results.py) читает журналы ревизии 6fa69f647e68fa40afe2a4a8f3df48f16e4ea7e6. Запускать из отдельной копии с кодом сборщика после завершения серии. Для BL используется каталог очереди 789041c, для QAR — шесть имён из [таблицы](../BL/qar/results/runs.csv). Пути переопределяются через --bl и --qar.

```bash
export PYTHONPATH=/workspace/data/bl/libs CUDA_VISIBLE_DEVICES=
/workspace/SoftStairs-QAT/.venv/bin/python -m experiments.BoundaryStairs.results \
    /workspace/Boundary-3706778/comparison/experiments/BoundaryStairs/artifacts
```

В pilots остаются восемь запусков без test. Победителя повторно определяем по hard validation NLL и сверяем с selection.json. В runs входят 12 полных запусков двух лестниц и 18 контролей. Неполная матрица, дубликат или расхождение с протоколом прерывает сбор. В summary для каждой разрядности приводим среднее и выборочное стандартное отклонение test NLL. boundary_minus — разности BoundaryStairs − контроль по seed 0, 1, 2. Время BL и QAR восстановлено по скорости и числу целевых токенов, отмечено train_seconds_derived. Поля val_gap и test_gap равны hard − soft. Доля крайних кодов edge_rate объединяет оба края и включает отсечённые веса.

Для 12 полных запусков лестниц флаг --edges добавляет final_edges. Читаем по одному собственному best.pt на CPU. Для каждого веса 168 Linear берём x = w/s до отсечения с сохранённой шкалой строки и нулевой точкой 0. Знаменатель weights — число всех этих весов. below_min и above_max — доли x < qmin и x > qmax. Для d = 0,5 (half) и 1 (one) считаем доли в [qmin, qmin + d] и [qmax − d, qmax] отдельно (min_half, max_half, min_one, max_one). Полушаг входит в целый шаг. Это срез финального чекпойнта. Динамика edge_rate остаётся выборочной и объединяет два края.

Seed 0, 1, 2 — повторные исполнения на фиксированных данных и начальных весах. Выборочное стандартное отклонение описывает разброс между запусками. Эти повторы не являются независимыми выборками данных.
