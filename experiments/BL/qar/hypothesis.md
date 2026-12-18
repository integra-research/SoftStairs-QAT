# EXP-QAR

Проверяем достижимость опубликованных значений NLL QAR-γ для каждой разрядности. Отчётная величина — среднее и выборочное стандартное отклонение конечного NLL по трём seed. Ниже лучше. [Приложение B](https://arxiv.org/pdf/2609.21834).
Обучаются только дискретные коды Linear, кроме головы. Расписание half cosine, gamma 16/2. Контекст 512, 8000 обновлений. Один проход без подбора LR, локальное значение 1e-5. Берём начало [архива исходного корпуса](https://huggingface.co/datasets/cerebras-archive/SlimPajama-627B). Конкретные блоки и объём C4 выбраны локально. Поле test обозначает вторую непересекающуюся часть C4 validation. Не считать точной репликацией.

[Бейзлайн](./) · [Протокол](../protocol.md) · [Запуск](run.py)

```baseline-json
{
  "id": "EXP-QAR",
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
    "qar": {}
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
