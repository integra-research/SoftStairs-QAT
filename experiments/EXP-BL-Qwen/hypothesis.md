# EXP-BL-Qwen

При одинаковом бюджете ожидаем меньший test NLL на W4, чем на W2. Более плотная сетка уменьшает ошибку округления весов. Проверяем знак разности W4 − W2 внутри каждой стратегии на парных seed. Сопоставляем полные стратегии по среднему test NLL отдельно для W2 и W4. Разницу между стратегиями нельзя приписать одному оптимизатору.

[Протокол](../BL/protocol.md) · [QAR](../BL/qar/hypothesis.md) · [Отчёт](../BL/report.md)

```baseline-json
{
  "id": "EXP-BL-Qwen",
  "model": "Qwen2.5-0.5B",
  "revision": "Qwen/Qwen2.5-0.5B@060db6499f32faf8b98477b0a26969ef7d8b9987",
  "dataset": "SlimPajama-627B",
  "split": "train shard 0; C4 en validation shard 0 blocks 0:128 and 128:256",
  "metric": "NLL nats/token",
  "direction": "min",
  "epochs": 1,
  "bits": [
    2,
    4
  ],
  "seeds": [
    0,
    1,
    2
  ],
  "methods": {
    "torchqat": {"lr": 0.00001, "weight_decay": 0},
    "resqadam": {}
  },
  "steps": 8000,
  "batch_size": 1,
  "length": 512,
  "only_linear": true,
  "eval_blocks": 128,
  "train_files": [
    "slim.parquet"
  ],
  "root": "/workspace/data/bl",
  "sources": [
    "cerebras-archive/SlimPajama-627B@c60a39f1a37572b826787cb8557bbfddc0656861",
    "allenai/c4@1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
  ]
}
```
