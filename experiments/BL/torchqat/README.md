# Torch QAT

**DeiT-S/16 · Food-101** · [Все запуски](results/runs.csv) · [Кривые обучения](results/curves.csv) · [Постановка](hypothesis.md)

| Веса | Эпоха | Top-1 на валидации | Top-1 на тесте |
|---|---:|---:|---:|
| W2 | 10 | 44,26% | 48,57% |
| W4 | 10 | 49,41% | 54,74% |

Квантуются веса Linear и Conv2d, активации остаются в полной точности. Обе модели обучались 15 эпох с seed 0. Для выбора эпохи отложили 50 изображений каждого класса. Тест содержит 25 250 изображений.

## Воспроизведение

В `/workspace/data/` нужны `food-101/` и `deit_small_patch16_224-cd65a155.pth`. Проверка весов и разбиение находятся в [protocol.py](../protocol.py).

Из корня репозитория в [серверном окружении](../README.md#окружение) можно сверить таблицы с журналами и вывести план без обучения.

```bash
python3 experiments/BL/results.py torchqat
export PYTHONPATH=/workspace/data/bl/libs
.venv/bin/python experiments/BL/torchqat/run.py --plan
```

Команда для нового обучения в отдельном каталоге артефактов после настройки окружения

```bash
.venv/bin/python experiments/BL/torchqat/run.py --device cuda
```

[Модель и данные](task.py) · [Параметры](config.json) · [Метод](method.py) · [Точка входа](run.py) · [Все методы](../README.md)
