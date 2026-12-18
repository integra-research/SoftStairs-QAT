# EXP-ResQAdam

Пилот по [ResQAdam, таблица 2 и приложение C](https://arxiv.org/pdf/2611.08924). Проверяем, помещается ли Basic QAT W2A16G128 на одной A100 40 GB при конечном C4 NLL. Успех — все 8000 шагов и конечный NLL. Один seed. Обучаются все параметры. Выбран открытый вариант из статьи. Измеряем байты состояния всех оптимизаторов и пик CUDA, скорость при общей нагрузке справочная.
Ограниченный бюджет 4 096 000 входных токенов вместо 2B, [копия RedPajama](https://huggingface.co/datasets/liang2kl/RedPajama-Data-1T-Sample-Backup), BF16, gradient checkpointing, validation и test — разные фрагменты C4 validation. Без WikiText-2 и подбора LR. Не использовать как полную репликацию. В контейнере добавить /workspace/data/bl/q3libs и /workspace/data/bl/libs в PYTHONPATH.

[Бейзлайн](./) · [Протокол](../protocol.md) · [Запуск](run.py)

```baseline-json
{
  "id": "EXP-ResQAdam",
  "model": "Qwen3-4B-Base",
  "revision": "Qwen/Qwen3-4B-Base@906bfd4b4dc7f14ee4320094d8b41684abff8539",
  "dataset": "RedPajama-Data-1T-Sample",
  "split": "train shard 0; C4 en validation shard 0 blocks 0:128 and 128:256",
  "metric": "NLL nats/token",
  "direction": "min",
  "epochs": 1,
  "bits": [
    2
  ],
  "seeds": [
    0
  ],
  "methods": {
    "resqadam": {}
  },
  "steps": 8000,
  "batch_size": 1,
  "length": 512,
  "only_linear": false,
  "eval_blocks": 128,
  "train_files": [
    "red.parquet"
  ],
  "root": "/workspace/data/bl",
  "sources": [
    "liang2kl/RedPajama-Data-1T-Sample-Backup@c2c1504dcb5887121b04787e36055e32aeb9017c",
    "allenai/c4@1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
  ]
}
```
