"""Train qar on Qwen2.5-0.5B / SlimPajama-627B as an independent reference.
Run python run.py --device cuda (or --plan). See hypothesis.md for the budget.
Writes NLL nats/token, losses, resource logs, run.json, best.pt and test.json to
./artifacts. No cross-method ranking is performed.
Use --pilot for 500 steps per width at seed 0, keeping the full LR schedule.
Use --plan to inspect the local setup or --smoke for synthetic data.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.BL.runner import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parent.name)
