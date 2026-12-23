# TRS · SGDT

**ResNet-20 · CIFAR-100** · [Все запуски](results/runs.csv) · [Кривые обучения](results/curves.csv) · [Постановка](hypothesis.md)

| Режим | Эпоха | Top-1 на валидации | Top-1 на тесте |
|---|---:|---:|---:|
| W2A2 | 392 | 38,80% | 38,67% |

За 400 эпох с seed 0 средняя доля переходов между уровнями квантования уменьшилась с 0,633% до 0,122%. Входная свёртка и голова остаются в полной точности. Для обучения использованы 45 000 примеров, для валидации 5000, для теста 10 000. Предобучение могло охватывать валидационные изображения.

## Воспроизведение

В `/workspace/data/bl/` нужны `resnet20.pt`, `train.parquet` и `test.parquet`. В `hypothesis.md` заданы `lr=0.1`, `factor=0.005`, `weight_decay=0.0001`. Они имеют приоритет над значениями в `config.json`.

Из корня репозитория в [серверном окружении](../README.md#окружение) можно сверить таблицы с журналами и вывести план без обучения.

```bash
python3 experiments/BL/results.py trs
export PYTHONPATH=/workspace/data/bl/libs
.venv/bin/python experiments/BL/trs/run.py --plan
```

Команда для нового обучения в отдельном каталоге артефактов после настройки окружения

```bash
.venv/bin/python experiments/BL/trs/run.py --device cuda
```

[Модель и данные](task.py) · [Параметры](config.json) · [Метод](method.py) · [Точка входа](run.py) · [Все методы](../README.md)
