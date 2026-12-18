# EXP-TRS

Проверяем, что SGDT при W2A2 даёт обучаемый дискретный классификатор с убывающей частотой переходов. Описательная проверка — сравнить среднюю долю переходов первой и последней эпох, сообщить top-1 при максимуме validation. Один seed для первичного прогона.
[Lee et al., S8](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Lee_Scheduling_Weight_Transitions_ICCV_2025_supplemental.pdf). Косинусное расписание, полная точность у входа и головы. Локальные решения — [FP-веса](https://github.com/chenyaofo/pytorch-cifar-models), выделенная validation, инициализация шкалы активаций из BL, SGD momentum 0.9. Предобучение могло использовать весь train, validation не независима от него.

[Бейзлайн](./) · [Протокол](../protocol.md) · [Запуск](run.py)

```baseline-json
{
  "id": "EXP-TRS",
  "model": "ResNet-20",
  "dataset": "CIFAR-100",
  "split": "45000/5000 stratified seed 0, official test",
  "metric": "top1 fraction",
  "direction": "max",
  "bits": [
    2
  ],
  "seeds": [
    0
  ],
  "epochs": 400,
  "batch_size": 256,
  "workers": 4,
  "root": "/workspace/data/bl",
  "methods": {
    "trs": {
      "lr": 0.1,
      "weight_decay": 0.0001,
      "factor": 0.005,
      "ema": 0.99,
      "momentum": 0.9
    }
  }
}
```
