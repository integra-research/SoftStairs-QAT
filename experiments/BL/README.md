# Бейзлайны SoftStairs-QAT

[Протокол S3–S4](protocol.md) · [Мотивация](../../docs/PROJECT.md)

- [Torch QAT](torchqat/) — независимый стандартный контроль PyTorch.
- [TRS](trs/) — управление частотой переходов, вариант SGDT.
- [QAR-γ](qar/) — стохастическое обновление дискретного кода.
- [ResQAdam](resqadam/) — оптимизатор с компактными моментами и остаточным обновлением.

В каждой папке метода лежат hypothesis.md (постановка и матрица), task.py (модель и данные),
config.json (параметры метода), method.py, run.py и artifacts/ (результаты).
Общий [runner](runner.py) обучает и оценивает модели, [адаптеры](methods.py) подключают к ним методы.
Из корня /workspace/SoftStairs-QAT в контейнере softstairs-qat проверьте план перед запуском.

    export PYTHONPATH=/workspace/data/bl/libs
    .venv/bin/python -m unittest experiments.BL.test_baselines tests.test_qar
    .venv/bin/python experiments/BL/qar/run.py --plan
    .venv/bin/python experiments/BL/torchqat/run.py --smoke
    .venv/bin/python experiments/BL/trs/run.py --device cuda

Для ResQAdam используйте bash experiments/BL/resqadam/queue.sh.
Скрипт добавляет отдельное окружение Qwen3 и проверяет свободную память.

## Совместимость с lsq

[Исходный CLI](run.py) и [протокол классификации](protocol.py) оставлены для старых
потребителей, включая EXP-LSQ. Они сохраняют прежние
аргументы, выбор модели и выходы в BL/artifacts. torch_qat.py реэкспортирует
общую реализацию. Для новых постановок используйте runner и каталоги выше.

    python experiments/BL/run.py --mode torch-qat --bits 2 --smoke --device cpu
