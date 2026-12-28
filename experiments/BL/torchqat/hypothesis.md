# EXP-TorchQAT

Независимый контроль из серверного протокола LSQ d6df60a. Проверяем, что при weight-only QAT достижим top-1 выше случайного 1/101. Выбор лучшей эпохи по validation, test один раз. Один seed на разрядность. Это локальный сетап, у обёртки TorchWeightQAT нет собственной публикации.

[Бейзлайн](./) · [Протокол](../protocol.md) · [Запуск](run.py)

```baseline-json
{
  "id": "EXP-TorchQAT",
  "model": "DeiT-S/16",
  "dataset": "Food-101",
  "split": "50 validation per class seed 0, official test",
  "metric": "top1 fraction",
  "direction": "max",
  "bits": [
    2,
    4
  ],
  "seeds": [
    0
  ],
  "epochs": 15,
  "batch_size": 64,
  "workers": 4,
  "root": "/workspace/data",
  "methods": {
    "torchqat": {}
  }
}
```
